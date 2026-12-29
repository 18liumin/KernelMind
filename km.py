import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import numpy as np
from plans import TASKS, propose
from codegen import generate

ROOT = Path(__file__).resolve().parent


def cases(seed):
    rng = np.random.default_rng(seed)
    for n in (64,128,256,512):
        x = rng.normal(size=(8,n)).astype('f')
        y = rng.normal(size=x.shape).astype('f')
        x[0] = 0
        x[1] = -3
        x[2] = np.linspace(-75,75,n)
        x[3] *= 1e-6
        x[4] = 100
        x[5,::2] = -20
        x[6] = -110
        yield x,y


def reference(name,x,y):
    a = x.astype('d')
    if name == 'add':
        return a+y
    if name == 'silu':
        return a/(1+np.exp(-a))
    if name == 'reducesum':
        return a.sum(axis=1,keepdims=True)
    if name == 'rmsnorm':
        return a/np.sqrt((a*a).mean(axis=1,keepdims=True)+1e-5)
    if name == 'softmax':
        e = np.exp(a-a.max(axis=1,keepdims=True))
        return e/e.sum(axis=1,keepdims=True)
    raise ValueError(name)


def build(d,backend):
    for f in ('runner.cpp','shim.h','CMakeLists.txt'):
        shutil.copy(ROOT/f,d)
    if backend=='cpu':
        commands = [[os.getenv('CXX','c++'),'-std=c++17','-O2','-DKM_CPU',
                     'kernel.cpp','runner.cpp','-o','run_kernel']]
    else:
        commands = [['cmake','-S','.','-B','build'],['cmake','--build','build']]
    with (d/'build.log').open('w') as log:
        for cmd in commands:
            subprocess.run(cmd,cwd=d,stdout=log,stderr=subprocess.STDOUT,timeout=240,check=True)
    return d/('run_kernel' if backend=='cpu' else 'build/run_kernel')


def verify(exe,name,seed,results,ragged=False):
    for x,y in cases(seed):
        if ragged:
            rows = {64:1,128:3,256:7,512:5}[x.shape[1]]
            x,y = x[-rows:].copy(),y[-rows:].copy()
            x[0] = np.random.default_rng(seed+x.shape[1]).standard_normal(x.shape[1])
        p = subprocess.run([str(exe),*map(str,x.shape)],input=x.tobytes()+y.tobytes(),
                           capture_output=True,timeout=60)
        if p.returncode or len(p.stdout)!=x.nbytes:
            raise ValueError(f'runner rc={p.returncode}, bytes={len(p.stdout)} '+p.stderr.decode(errors='replace')[-500:])
        actual = np.frombuffer(p.stdout,dtype='f').reshape(x.shape)
        ref = reference(name,x,y)
        if name=='reducesum':
            # Internal representation broadcasts the scalar. Verify every lane.
            ref = np.broadcast_to(ref,x.shape)
        err = np.abs(actual-ref)
        tol = (3e-4 if name=='reducesum' else 1e-5)+2e-5*np.abs(ref)
        bad = ~np.isfinite(actual) | (err>tol)
        results.append(dict(shape=list(x.shape),max_abs=float(err.max()) if np.isfinite(err).all() else None,
                            failures=int(bad.sum())))
        if bad.any():
            i,j = np.argwhere(bad)[0]
            raise ValueError(f'{x.shape} [{i},{j}] expected {ref[i,j]}, got {actual[i,j]}')
    return True


def run(name,backend,agent,attempts,seed,root,provider=propose):
    root.mkdir(exist_ok=True,parents=True)
    path = Path(tempfile.mkdtemp(prefix=name+'-',dir=str(root.resolve())))
    history = []
    report = dict(task=name,backend=backend,agent=agent,seed=seed,attempts=history,passed=False)
    for step in range(attempts if agent=='codex' else 1):
        d = path/str(step+1)
        d.mkdir()
        record = dict(cases=[],stage='generate')
        try:
            raw = provider(name,history) if agent!='offline' else json.dumps(TASKS[name][1])
            (d/'response.txt').write_text(raw)
            record['stage']='validate'
            plan = json.loads(raw)
            src = generate(name,plan)
            record['plan']=plan
            (d/'kernel.cpp').write_text(src)
            record['stage']='build'
            exe = build(d,backend)
            record['stage']='verify'
            report['passed']=verify(exe,name,seed,record['cases'])
            record['stage']='passed'
        except (ValueError,RuntimeError,OSError,subprocess.SubprocessError) as e:
            record['error']=str(e)
            if record['stage']=='build' and (d/'build.log').exists():
                record['error']+=' '+(d/'build.log').read_text()[-900:]
        history.append(record)
        (path/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
        print(name,backend,step+1,record['stage'],record.get('error',''),path,flush=True)
        if report['passed'] or record['stage']=='generate':
            break
    return report['passed']


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=[*TASKS,'all'])
    p.add_argument('--agent',choices=['offline','codex'],default='offline')
    p.add_argument('--backend',choices=['cpu','ascend'],default='cpu')
    p.add_argument('--attempts',type=int,choices=range(1,11),default=3)
    p.add_argument('--replay',type=Path,help='read a saved JSON plan instead of calling Codex')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--output',type=Path,default=ROOT/'runs')
    a=p.parse_args()
    if a.backend=='ascend' and not (os.getenv('ASCEND_HOME_PATH') and os.getenv('KM_SOC')):
        p.error('source CANN set_env.sh and set KM_SOC')
    if a.replay:
        if a.task=='all' or a.agent!='offline':
            p.error('replay requires one task and no agent flag')
        raw=a.replay.read_text()
        raise SystemExit(0 if run(a.task,a.backend,'replay',1,a.seed,a.output,lambda *_: raw) else 1)
    ok=[run(t,a.backend,a.agent,a.attempts,a.seed,a.output)
        for t in (TASKS if a.task=='all' else [a.task])]
    raise SystemExit(0 if all(ok) else 1)
