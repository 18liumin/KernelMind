"""Lease one device and run a trusted program. Use --cpu only for local tests."""

import argparse
import asyncio
import os
import signal
import sys
import time
from pathlib import Path

from kernelmind.backends.doctor import inspect
from kernelmind.bridge.lease import Busy, devices, lease
from kernelmind.bridge.worker import run_process, toolchain_env
from kernelmind.records import save


def output(channel, text):
    stream = sys.stdout if channel == "out" else sys.stderr
    stream.write(text)
    stream.flush()


async def dispatch(args, backend):
    loop = asyncio.get_running_loop()
    current = asyncio.current_task()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, current.cancel)
    start = time.monotonic()
    record = dict(backend=backend, pool=args.devices, status="error", started=time.time())
    try:
        async with lease(args.devices, backend, args.wait) as device:
            record.update(device=device, wait_s=time.monotonic() - start)
            print(f"[KernelMind] {backend} logical device {device}", file=sys.stderr, flush=True)
            code, expired = await run_process(
                args.command, Path.cwd(), toolchain_env(device), args.timeout, output
            )
            record.update(status="timeout" if expired else "exit", exit_code=code)
            return code if code >= 0 else 128 - code
    except Busy:
        record.update(status="busy", exit_code=75)
        return 75
    except asyncio.CancelledError:
        record.update(status="cancelled", exit_code=130)
        return 130
    finally:
        record["elapsed_s"] = time.monotonic() - start
        if args.report:
            save(args.report, record)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--devices", type=devices, default=os.getenv("KM_DEVICES", os.getenv("KM_DEVICE", "0"))
    )
    p.add_argument("--cpu", action="store_true", help="explicit CPU lease simulation")
    p.add_argument("--timeout", type=float, default=900)
    p.add_argument("--wait", type=float, default=60)
    p.add_argument("--report", type=Path)
    p.add_argument("command", nargs=argparse.REMAINDER)
    a = p.parse_args()
    if a.command[:1] == ["--"]:
        a.command = a.command[1:]
    if not a.command:
        p.error("provide a trusted command after --")
    backend = "cpu" if a.cpu else "ascend"
    if not inspect(backend)["ready"]:
        p.error(f"backend not ready: {backend}. Run kernelmind doctor --backend {backend}")
    if a.report:
        a.report.parent.mkdir(exist_ok=True, parents=True)
    return asyncio.run(dispatch(a, backend))
