"""Run KernelMind's trusted submit command through a real KDA ExecRequest."""

import argparse
import asyncio
import json
import sys
import tempfile
from pathlib import Path

from kda.backends.executor import ExecHooks, ExecRequest, GpuExecutor

from kernelmind.bridge.kda import AscendExecutor


async def submit(args, resources):
    backend = "cpu" if args.cpu else "ascend"
    executor = AscendExecutor(args.devices, simulate=args.cpu, python=args.python)
    if not isinstance(executor, GpuExecutor):
        raise TypeError("upstream GpuExecutor interface mismatch")
    workspace = args.source.resolve(strict=True).parent

    if args.cell:
        from kda.tasks import build_eval_argv

        from kernelmind.bridge.cell import export

        task = export(args.task, resources / "tasks")
        # Always rebuild judge files from the installed task, outside the agent repo.
        public = args.cell / "repo/dataset/task/contract.json"
        if public.read_bytes() != (task.task_dir / "contract.json").read_bytes():
            raise ValueError("workspace contract differs from installed task")
        (resources / "task").symlink_to(task.task_dir, target_is_directory=True)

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
        if args.cell:
            command = build_eval_argv(
                task.spec,
                python=paths.python,
                resources_root=str(resources),
                candidate_path=str(args.source.resolve()),
            )
            command.extend(["--backend", backend, "--output", str(args.output.resolve())])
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
    p.add_argument("source", nargs="?", type=Path)
    p.add_argument("--cell", type=Path, help="directory created by stage-kda")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--confirm", action="store_true")
    p.add_argument("--devices")
    p.add_argument("--wait", type=float, default=60)
    p.add_argument("--timeout", type=float, default=900)
    p.add_argument("--output", type=Path, default=Path.cwd() / "runs")
    p.add_argument(
        "--python", default=sys.executable, help="worker Python with kernelmind installed"
    )
    args = p.parse_args()
    if bool(args.cell) == bool(args.source):
        p.error("provide either a source path or --cell DIRECTORY")
    if args.cell:
        args.source = args.cell / "repo/solution/kernel.cpp"
        if args.source.is_symlink() or not args.source.is_file():
            p.error("expected a regular solution/kernel.cpp")
    with tempfile.TemporaryDirectory() as tmp:
        raise SystemExit(asyncio.run(submit(args, Path(tmp).resolve())))
