import asyncio
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kernelmind.backends import container
from kernelmind.workflows.propose import propose
from kernelmind.workflows.sandbox import judge, load_proposal

IMAGE = "sha256:" + "a" * 64


class Sandbox(unittest.IsolatedAsyncioTestCase):
    async def test_no_fallback(self):
        with patch.object(container.shutil, "which", return_value=None), patch.object(
            container, "command"
        ) as cmd:
            with self.assertRaises(container.InfrastructureError):
                await judge("add", "unused", IMAGE)
            cmd.assert_not_called()

    async def test_limits(self):
        with self.assertRaises(container.Rejected):
            await container.command([sys.executable, "-c", "print('x'*500000)"], limit=16)
        with self.assertRaises(asyncio.TimeoutError):
            await container.command(
                [sys.executable, "-c", "import time; time.sleep(10)"], timeout=0.1
            )

    async def test_policy_and_cleanup(self):
        with patch.object(container.shutil, "which", return_value="/bin/docker"), patch.object(
            container, "command", return_value=(0, b"")
        ) as cmd:
            with self.assertRaises(RuntimeError):
                async with container.isolated("example", IMAGE):
                    args = cmd.call_args[0][0]
                    self.assertTrue(
                        {
                            "--network=none",
                            "--read-only",
                            "--cap-drop=ALL",
                            "--pull=never",
                            "--user=65534:65534",
                        }.issubset(args)
                    )
                    mount = args[args.index("--mount") + 1]
                    self.assertTrue(mount.endswith(",dst=/input,readonly"))
                    root = Path(mount.split("src=")[1].split(",")[0])
                    self.assertEqual(
                        {p.name for p in root.iterdir()}, {"runner.cpp", "shim.h", "kernel.cpp"}
                    )
                    raise RuntimeError("interrupt")
            self.assertEqual(cmd.call_args[0][0][:3], ["docker", "rm", "-f"])
            self.assertFalse(root.exists())
        with self.assertRaises(container.InfrastructureError):
            container.launch("name", "latest", "/tmp")

    async def test_host_judge(self):
        async def answer(x, y):
            if x.shape[0] == 9:
                return b"passed"
            return (x + y).tobytes()

        with patch.object(container.shutil, "which", return_value="/bin/docker"), patch.object(
            container, "command", return_value=(0, b"")
        ), patch.object(container.Worker, "run", side_effect=answer):
            result = await judge("add", "example", IMAGE)
            self.assertFalse(result["passed"])
            self.assertEqual(result["stage"], "private")
            self.assertNotIn("samples", result)
            self.assertNotIn("error", result)

    def test_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = propose("add", Path(tmp))
            self.assertEqual(load_proposal(root)[0], "add")
            (root / "kernel.cpp").write_text("different")
            with self.assertRaises(ValueError):
                load_proposal(root)

    @unittest.skipUnless(os.getenv("KM_TEST_DOCKER_IMAGE"), "requires local Docker image")
    async def test_real_docker(self):
        with tempfile.TemporaryDirectory() as tmp:
            name, code = load_proposal(propose("add", Path(tmp)))
            image = os.environ["KM_TEST_DOCKER_IMAGE"]
            good = await judge(name, code, image)
            self.assertTrue(good["passed"], good)
            bad = await judge(name, code.replace("Add(", "Sub("), image)
            self.assertEqual(bad["stage"], "verify")
            async with container.isolated(code, image) as worker:
                await worker.execute(
                    [
                        "/bin/sh",
                        "-ec",
                        "test ! -w /input/kernel.cpp && test ! -w / && test ! -e /var/run/docker.sock && test ! -e /input/proposal.json",
                    ]
                )
