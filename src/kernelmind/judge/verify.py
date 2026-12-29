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


def swap3(exe, name, seed=0, results=None):
    """Optional A->B->A correctness regression.

    Runs three rounds in one process on the same device buffers: input A,
    a significantly different input B, then A again. Every launch is
    synchronized, and every round's complete output is verified
    independently against the task tolerance, so a kernel that returns a
    stale result on any rewrite is rejected. Timing and the default output
    protocol of the runner are unchanged; this mode is opt-in.
    """
    x, y = next(pair for pair in cases(seed) if pair[0].shape[1] == 512)
    x2 = np.roll(x, 3, axis=1) * np.float32(0.5)
    y2 = -y
    p = subprocess.run(
        [str(exe), *map(str, x.shape), "0", "2"],
        env=runner_env(exe),
        input=x.tobytes() + y.tobytes() + x2.tobytes() + y2.tobytes()
        + x.tobytes() + y.tobytes(),
        capture_output=True,
        timeout=60,
    )
    if p.returncode or len(p.stdout) != 3 * x.nbytes:
        raise ValueError(
            f"runner rc={p.returncode}, bytes={len(p.stdout)} "
            + p.stderr.decode(errors="replace")[-500:]
        )
    rounds = np.frombuffer(p.stdout, dtype="f").reshape(3, *x.shape)
    for i, (rx, ry) in enumerate(((x, y), (x2, y2), (x, y))):
        actual = rounds[i]
        ref = reference(name, rx, ry)
        if spec(name).row:
            ref = np.broadcast_to(ref, actual.shape)
        err = np.abs(actual - ref)
        tol = spec(name).atol + spec(name).rtol * np.abs(ref)
        bad = ~np.isfinite(actual) | ~np.isfinite(ref) | (err > tol)
        if results is not None:
            results.append(
                dict(
                    round=i,
                    shape=list(actual.shape),
                    max_abs=float(err.max()) if np.isfinite(err).all() else None,
                    failures=int(bad.sum()),
                )
            )
        if bad.any():
            r, c = np.argwhere(bad)[0]
            raise ValueError(
                f"{x.shape} A/B/A round {i} [{r},{c}] expected {ref[r, c]}, got {actual[r, c]}"
            )
    return True
