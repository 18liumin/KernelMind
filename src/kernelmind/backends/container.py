"""One disposable local Docker container per CPU correctness check."""

import asyncio
import re
import secrets
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from kernelmind.paths import RUNTIME


class InfrastructureError(RuntimeError):
    pass


class Rejected(RuntimeError):
    pass


async def command(argv, data=b"", limit=4096, timeout=30):
    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )

    async def exchange():
        proc.stdin.write(data)
        proc.stdin.close()
        out = bytearray()
        while True:
            chunk = await proc.stdout.read(65536)
            if not chunk:
                break
            if len(out) + len(chunk) > limit:
                raise Rejected("output limit")
            out.extend(chunk)
        return await proc.wait(), bytes(out)

    try:
        return await asyncio.wait_for(exchange(), timeout)
    finally:
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            while await proc.stdout.read(65536):
                pass
            await proc.wait()


def launch(name, image, folder):
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
        raise InfrastructureError("provide a trusted local image ID (sha256:...)")
    if "," in str(folder):
        raise InfrastructureError("unsupported temporary directory")
    return [
        "docker",
        "run",
        "--detach",
        "--rm",
        "--pull=never",
        "--name",
        name,
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user=65534:65534",
        "--pids-limit=64",
        "--memory=1g",
        "--memory-swap=1g",
        "--cpus=1",
        "--log-driver=none",
        "--ulimit",
        "core=0",
        "--tmpfs",
        "/tmp:rw,exec,nosuid,nodev,size=128m,mode=1777",
        "--mount",
        f"type=bind,src={folder},dst=/input,readonly",
        "--workdir=/tmp",
        "--entrypoint=/bin/sleep",
        image,
        "300",
    ]


class Worker:
    def __init__(self, name):
        self.name = name

    async def execute(self, argv, data=b"", limit=4096, timeout=15):
        try:
            rc, out = await command(
                ["docker", "exec", "-i", self.name, *argv], data, limit, timeout
            )
        except asyncio.TimeoutError:
            raise Rejected("timeout") from None
        if rc:
            if rc in (125, 126, 127):
                raise InfrastructureError("check container and compiler availability")
            raise Rejected("nonzero exit")
        return out

    async def compile(self):
        await self.execute(
            [
                "g++",
                "-std=c++17",
                "-O2",
                "-DKM_CPU",
                "/input/kernel.cpp",
                "/input/runner.cpp",
                "-o",
                "/tmp/run_kernel",
            ],
            timeout=90,
        )

    async def run(self, x, y):
        return await self.execute(
            ["/tmp/run_kernel", *map(str, x.shape)], x.tobytes() + y.tobytes(), x.nbytes
        )


@asynccontextmanager
async def isolated(code, image):
    if not shutil.which("docker"):
        raise InfrastructureError("Docker CLI unavailable, refusing host execution")
    name = "km-" + secrets.token_hex(12)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp).resolve() / "input"
        folder.mkdir()
        folder.chmod(0o755)
        (folder / "kernel.cpp").write_text(code, encoding="utf-8")
        for file in ("runner.cpp", "shim.h"):
            shutil.copyfile(RUNTIME / file, folder / file)
        for file in folder.iterdir():
            file.chmod(0o444)
        argv = launch(name, image, folder)
        started = False
        try:
            rc, _ = await command(argv)
            if rc:
                raise InfrastructureError("container startup failed, check local image and Docker")
            started = True
            yield Worker(name)
        finally:
            rc, _ = await command(["docker", "rm", "-f", name])
            if started and rc:
                raise InfrastructureError(f"verify cleanup of {name}")
