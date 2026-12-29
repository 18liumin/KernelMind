"""Run KernelMind's trusted submit command through a real KDA ExecRequest."""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from kda.backends.executor import ExecHooks, ExecRequest, GpuExecutor

from kernelmind.bridge.kda import AscendExecutor


async def submit(args):
    backend = "cpu" if args.cpu else "ascend"
    executor = AscendExecutor(args.devices, simulate=args.cpu, python=args.python)
    if not isinstance(executor, GpuExecutor):
        raise TypeError("upstream GpuExecutor interface mismatch")
    workspace = args.source.resolve(strict=True).parent

    def build(paths):
        command = [
            paths.python,
            "-m",
            "kernelmind",
            "submit",
            args.task,
            args.source.name,
            "--backend",
            backend,
            "--output",
            str(args.output.resolve()),
        ]
        if args.confirm:
            command.append("--confirm")
        return command, {}

    request = ExecRequest(
        exec_id="kernelmind-submit",
        work_dir=workspace,
        build_command=build,
        timeout_s=args.timeout,
        lease_timeout_s=args.wait,
    )
    hooks = ExecHooks(
        on_status=lambda s: print(s.phase, s.gpus, file=sys.stderr, flush=True),
        on_output=lambda stream, text: print(
            text, file=sys.stdout if stream == "out" else sys.stderr, end="", flush=True
        ),
    )
    try:
        result = await executor.execute(request, hooks)
        print(
            json.dumps(
                dict(
                    exit_code=result.exit_code,
                    backend=backend,
                    timed_out=result.timed_out,
                    lease_timed_out=result.lease_timed_out,
                    attempts=[a.to_dict() for a in result.attempts],
                )
            )
        )
        return result.exit_code
    finally:
        await executor.aclose()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task")
    p.add_argument("source", type=Path)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--confirm", action="store_true")
    p.add_argument("--devices")
    p.add_argument("--wait", type=float, default=60)
    p.add_argument("--timeout", type=float, default=900)
    p.add_argument("--output", type=Path, default=Path.cwd() / "runs")
    p.add_argument(
        "--python", default=sys.executable, help="worker Python with kernelmind installed"
    )
    raise SystemExit(asyncio.run(submit(p.parse_args())))
