"""Run a trusted local job with live logs and process-group cleanup."""

import asyncio
import codecs
import math
import os
import signal
from contextlib import suppress


def toolchain_env(device):
    exact = {
        "PATH",
        "HOME",
        "LANG",
        "LC_ALL",
        "LD_LIBRARY_PATH",
        "DYLD_LIBRARY_PATH",
        "PYTHONPATH",
        "CXX",
        "CC",
        "CMAKE_PREFIX_PATH",
        "VIRTUAL_ENV",
        "KM_TASKS_DIR",
        "KM_WORKLOAD_DIR",
        "KM_SOC",
        "KM_ASCENDC_CMAKE",
        "TMPDIR",
        "SDKROOT",
        "LIBRARY_PATH",
        "CPATH",
        "ASCEND_VISIBLE_DEVICES",
        "ASCEND_RT_VISIBLE_DEVICES",
        "ASCEND_HOME_PATH",
        "ASCEND_OPP_PATH",
        "ASCEND_TOOLKIT_HOME",
        "ASCEND_AICPU_PATH",
        "TOOLCHAIN_HOME",
        "ASCEND_HOME",
        "ASCEND_CUSTOM_OPP_PATH",
        "ASCEND_INSTALL_PATH",
        "ASCEND_DRIVER_PATH",
    }
    env = {k: v for k, v in os.environ.items() if k in exact}
    env.update(KM_DEVICE=device, PYTHONUNBUFFERED="1")
    return env


async def pump(stream, channel, emit):
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    while True:
        data = await stream.read(8192)
        text = decoder.decode(data, final=not data)
        if text:
            emit(channel, text)
        if not data:
            return


async def run_process(argv, cwd, env, timeout, emit):
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("expected a finite positive timeout")
    proc = await asyncio.create_subprocess_exec(
        *argv,
        cwd=cwd,
        env=env,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    readers = [
        asyncio.create_task(pump(proc.stdout, "out", emit)),
        asyncio.create_task(pump(proc.stderr, "err", emit)),
    ]
    done = asyncio.gather(proc.wait(), *readers)
    try:
        # Keep draining both pipes during termination, even on caller cancellation.
        finished, _ = await asyncio.wait([done], timeout=timeout)
        if not finished:
            return 124, True
        return done.result()[0], False
    finally:
        # Descendants may keep pipes or a device open after the direct child exits.
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        await asyncio.gather(done, *readers, return_exceptions=True)
        # A failing output callback may have stopped a reader on a full pipe.
        await asyncio.gather(proc.stdout.read(), proc.stderr.read())
        await proc.wait()
