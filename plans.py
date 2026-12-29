"""Small SSA language. Each instruction produces one row-sized float32 vector."""
import os
import json
import subprocess
import tempfile
from pathlib import Path

TASKS = {
    'add': ('x+y', [['add','x','y']]),
    'silu': ('x/(1+exp(-x))', [['neg','x'],['exp',0],['plus1',1],['div','x',2]]),
    'reducesum': ('sum(x) over last axis', [['sum','x']]),
    'softmax': ('stable softmax over last axis', [['max','x'],['sub','x',0],['exp',1],['sum',2],['div',2,3]]),
    'rmsnorm': ('x/sqrt(mean(x*x)+1e-5), no scale', [['mul','x','x'],['mean',0],['eps',1],['sqrt',2],['div','x',3]])
}
BINARY = dict(add='Add', sub='Sub', mul='Mul', div='Div')
UNARY = {'max','sum','mean','sqrt','neg','exp','plus1','eps'}


def validate(name, plan):
    if not isinstance(plan, list) or not 1 <= len(plan) <= 12:
        raise ValueError('expected 1..12 instructions')
    for i, inst in enumerate(plan):
        if not isinstance(inst,list) or not inst or not isinstance(inst[0],str):
            raise ValueError('malformed instruction')
        op = inst[0]
        if op not in UNARY | set(BINARY) or len(inst) != (3 if op in BINARY else 2):
            raise ValueError('invalid instruction %d' % i)
        for ref in inst[1:]:
            if ref == 'x' or (name == 'add' and ref == 'y'):
                continue
            if type(ref) is not int or not 0 <= ref < i:
                raise ValueError('bad operand in instruction %d' % i)
    return plan


def propose(name, history):
    prompt = f"""Design a float32 vector kernel for {TASKS[name][0]}. Return ONLY a JSON array
of instructions, no markdown. Each instruction is [opcode, operand, ...].
Operands are "x", {"'y'," if name=='add' else ""} or a zero-based integer referring to a previous
instruction. Binary ops: add sub mul div. Unary: neg exp sqrt plus1 (add 1)
eps (add 1e-5) sum mean max (reductions broadcast across row).
Last instruction returns output. Max 12 steps. No tools. Previous attempts:
{json.dumps(history)[-3000:]}"""
    return ask(prompt)


def ask(prompt):
    with tempfile.TemporaryDirectory() as d:
        out = Path(d)/'answer'
        p = subprocess.run(['codex','exec',*(['-m',os.environ['KM_MODEL']] if os.getenv('KM_MODEL') else []),'--skip-git-repo-check','--ephemeral',
                            '--sandbox','read-only','-o',str(out),'-'],
                           input=prompt,text=True,cwd=d,capture_output=True,timeout=180)
        if p.returncode:
            raise RuntimeError('codex failed: '+p.stderr[-450:])
        return out.read_text().strip()
