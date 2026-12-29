"""Optional KDA native execution adapter for trusted single-device workloads."""

import asyncio
import os
import sys
import time
from pathlib import Path

from kda.backends.executor import (
    DEFAULT_EXEC_HOOKS,
    MAX_JOB_TIMEOUT_S,
    ExecPaths,
    ExecResult,
    ExecutorCapacityError,
    ExecutorConfigError,
    LeaseAttempt,
    QueueUpdate,
    resolve_exec_command,
)

from kernelmind.backends.doctor import inspect
from kernelmind.bridge.lease import Busy, devices, lease
from kernelmind.bridge.worker import run_process, toolchain_env


class AscendExecutor:
    # Existing KDA BackendKind for host execution. No simulated CUDA provenance.
    backend = "native"
    capacity = 1

    def __init__(self, pool=None, *, simulate=False, directory=None, python=None):
        self.pool = devices(
            pool if pool is not None else os.getenv("KM_DEVICES", os.getenv("KM_DEVICE", "0"))
        )
        self.device_type = "cpu" if simulate else "ascend"
        self.directory = directory
        self.python = python or sys.executable
        self.pending = set()
        self.closed = False

    def runtime_identity(self):
        # No validated CANN/driver cache key yet.
        return None

    async def aclose(self):
        self.closed = True
        tasks = list(self.pending)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def execute(self, request, hooks=DEFAULT_EXEC_HOOKS):
        if self.closed:
            raise ExecutorConfigError("executor has been closed")
        if request.gpus != 1:
            raise ExecutorCapacityError("one logical device per request")
        if (
            request.mounts
            or request.dataset_binding
            or request.datasets
            or request.lock_clock_mhz is not None
            or request.resources_dir is not None
        ):
            raise ExecutorConfigError(
                "mounts, resource views, datasets and clock control are unsupported"
            )
        if not inspect(self.device_type)["ready"]:
            raise ExecutorConfigError("backend prerequisites missing: " + self.device_type)
        work = Path(request.work_dir).resolve(strict=True)
        cwd = (work / request.cwd).resolve()
        if cwd != work and work not in cwd.parents:
            raise ExecutorConfigError("working directory leaves workspace")
        paths = ExecPaths(workspace=str(work), resources=None, python=self.python)
        argv, extra, _ = resolve_exec_command(request, paths)
        if not argv:
            raise ExecutorConfigError("empty command")
        if any(k.startswith(("ASCEND_", "KM_", "CUDA_", "NVIDIA_")) for k in extra):
            raise ExecutorConfigError("device and backend environment are managed by executor")
        cwd.mkdir(parents=True, exist_ok=True)
        task = asyncio.current_task()
        self.pending.add(task)
        try:
            hooks.on_status(QueueUpdate(backend="native", phase="queued"))
            wait = 0 if request.idle_only else request.lease_timeout_s
            async with lease(self.pool, self.device_type, wait, self.directory) as device:
                leased = time.time()
                started = None
                outcome = "error"
                code = None
                try:
                    for phase in ("configuring", "running"):
                        hooks.on_status(
                            QueueUpdate(
                                backend="native",
                                phase=phase,
                                gpus=(device,),
                                note=f"{self.device_type} logical device {device}",
                            )
                        )
                    env = {**toolchain_env(device), **extra, "KM_DEVICE": device}
                    started = time.time()
                    code, expired = await run_process(
                        argv, cwd, env, min(request.timeout_s, MAX_JOB_TIMEOUT_S), hooks.on_output
                    )
                    outcome = "timeout" if expired else "exit"
                except asyncio.CancelledError:
                    outcome = "cancelled"
                    raise
                finally:
                    attempt = LeaseAttempt(leased, (device,), started, time.time(), outcome, code)
                    hooks.on_attempt(attempt)
                return ExecResult(exit_code=code, timed_out=expired, attempts=(attempt,))
        except Busy:
            return ExecResult(exit_code=75, lease_timed_out=True, error_note="lease timed out")
        finally:
            self.pending.discard(task)
