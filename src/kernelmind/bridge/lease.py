"""One cooperative POSIX lock per logical device on the same host."""

import asyncio
import fcntl
import math
import os
import stat
import time
from contextlib import asynccontextmanager
from pathlib import Path


class Busy(Exception):
    pass


def devices(value):
    parts = value.split(",")
    if not all(x.isascii() and x.isdecimal() and str(int(x)) == x for x in parts):
        raise ValueError("expected comma-separated logical device numbers, e.g. 0,1")
    if len(set(parts)) != len(parts):
        raise ValueError("duplicate logical device")
    return tuple(parts)


@asynccontextmanager
async def lease(pool, backend, timeout, directory=None):
    if timeout is not None and (not math.isfinite(timeout) or timeout < 0):
        raise ValueError("invalid lease timeout")
    if backend not in ("cpu", "ascend") or not pool:
        raise ValueError("expected cpu/ascend and at least one device")
    directory = Path(
        directory or os.getenv("KM_LOCK_DIR") or Path.home() / ".cache/kernelmind/locks"
    )
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    pool = devices(",".join(pool))
    deadline = None if timeout is None else time.monotonic() + timeout
    while True:
        for device in pool:
            path = directory / f"{backend}-{device}.lock"
            fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            try:
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    raise ValueError("expected a regular lock file")
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                yield device
                return
            finally:
                os.close(fd)
        remaining = 0.05 if deadline is None else deadline - time.monotonic()
        if remaining <= 0:
            raise Busy("no available device before lease deadline")
        await asyncio.sleep(min(remaining, 0.05))
