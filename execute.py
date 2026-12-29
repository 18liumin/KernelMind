"""Run a trusted local build from an accepted experiment on your own arrays."""
import json
from pathlib import Path
import subprocess
import numpy as np


def execute(experiment, x, y=None):
    root = Path(experiment).resolve()
    report = json.loads((root/'report.json').read_text())
    if not report['passed']:
        raise ValueError('experiment did not pass validation')
    task = report['task']
    x = np.ascontiguousarray(x,dtype='f')
    if x.ndim != 2 or not (1 <= x.shape[0] <= 1024 and x.shape[1] in (64,128,256,512)):
        raise ValueError('expected [1..1024, 64|128|256|512]')
    if task=='add':
        if y is None or np.shape(y)!=x.shape:
            raise ValueError('add requires a matching y')
        y = np.ascontiguousarray(y,dtype='f')
    else:
        y = np.zeros_like(x)
    work = root/str(len(report['attempts']))
    exe = work/('run_kernel' if report['backend']=='cpu' else 'build/run_kernel')
    data = subprocess.run([str(exe),*map(str,x.shape)],input=x.tobytes()+y.tobytes(),
                          stdout=subprocess.PIPE,timeout=60,check=True).stdout
    out = np.frombuffer(data,dtype='f').reshape(x.shape)
    return out[:,:1].copy() if task=='reducesum' else out.copy()
