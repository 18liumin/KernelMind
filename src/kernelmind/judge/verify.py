import subprocess

import numpy as np

from kernelmind.backends.build import runner_env
from kernelmind.tasks import reference, spec


def cases(seed):
    rng = np.random.default_rng(seed)
    for n in (64, 128, 256, 512):
        x = rng.normal(size=(8, n)).astype("f")
        y = rng.normal(size=x.shape).astype("f")
        x[0] = 0
        x[1] = -3
        x[2] = np.linspace(-75, 75, n)
        x[3] *= 1e-6
        x[4] = 100
        x[5, ::2] = -20
        x[6] = -110
        yield x, y


def verify(exe, name, seed, results, ragged=False):
    for x, y in cases(seed):
        if ragged:
            rows = {64: 1, 128: 3, 256: 7, 512: 5}[x.shape[1]]
            x, y = x[-rows:].copy(), y[-rows:].copy()
            x[0] = np.random.default_rng(seed + x.shape[1]).standard_normal(x.shape[1])
        p = subprocess.run(
            [str(exe), *map(str, x.shape)],
            env=runner_env(exe),
            input=x.tobytes() + y.tobytes(),
            capture_output=True,
            timeout=60,
        )
        if p.returncode or len(p.stdout) != x.nbytes:
            raise ValueError(
                f"runner rc={p.returncode}, bytes={len(p.stdout)} "
                + p.stderr.decode(errors="replace")[-500:]
            )
        actual = np.frombuffer(p.stdout, dtype="f").reshape(x.shape)
        ref = reference(name, x, y)
        if spec(name).row:
            # Internal representation broadcasts the scalar. Verify every lane.
            ref = np.broadcast_to(ref, x.shape)
        err = np.abs(actual - ref)
        tol = spec(name).atol + spec(name).rtol * np.abs(ref)
        bad = ~np.isfinite(actual) | ~np.isfinite(ref) | (err > tol)
        results.append(
            dict(
                shape=list(x.shape),
                max_abs=float(err.max()) if np.isfinite(err).all() else None,
                failures=int(bad.sum()),
            )
        )
        if bad.any():
            i, j = np.argwhere(bad)[0]
            raise ValueError(f"{x.shape} [{i},{j}] expected {ref[i, j]}, got {actual[i, j]}")
    return True
