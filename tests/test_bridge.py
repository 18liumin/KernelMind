import asyncio
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from kernelmind.bridge.lease import Busy, devices, lease
from kernelmind.bridge.worker import run_process, toolchain_env


class Leases(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)

    async def test_busy_and_second_card(self):
        async with lease(("0",), "cpu", 0, self.root):
            async with lease(("0", "1"), "cpu", 0, self.root) as d:
                self.assertEqual(d, "1")
            with self.assertRaises(Busy):
                async with lease(("0",), "cpu", 0.01, self.root):
                    self.fail()
        async with lease(("0",), "cpu", 0, self.root) as d:
            self.assertEqual(d, "0")

    async def test_cross_process(self):
        cmd = [
            sys.executable,
            "-m",
            "kernelmind",
            "npu-run",
            "--cpu",
            "--devices",
            "0",
            "--report",
            str(self.root / "job.json"),
            "--wait",
            "0.05",
            "--",
            sys.executable,
            "-c",
            'import os;print(os.environ["KM_DEVICE"])',
        ]
        env = dict(os.environ, KM_LOCK_DIR=str(self.root))
        async with lease(("0",), "cpu", 0, self.root):
            p = subprocess.run(cmd, env=env, capture_output=True)
            self.assertEqual(p.returncode, 75, p.stderr)
            self.assertEqual(json.loads((self.root / "job.json").read_text())["status"], "busy")
        p = subprocess.run(cmd, env=env, capture_output=True)
        self.assertEqual(p.stdout.strip(), b"0", p.stderr)

    async def test_timeout_descendant(self):
        marker = self.root / "escaped"
        code = f'import time;time.sleep(.5);open({str(marker)!r},"w").close()'
        parent = f'import subprocess,sys,time;subprocess.Popen([sys.executable,"-c",{code!r}]);time.sleep(5)'
        result = await run_process(
            [sys.executable, "-c", parent], self.root, toolchain_env("2"), 0.2, lambda *_: None
        )
        self.assertEqual(result, (124, True))
        await asyncio.sleep(0.55)
        self.assertFalse(marker.exists())

    def test_pool(self):
        for invalid in ["01", "0,0", "0,-1", "../1", "1,", ""]:
            with self.assertRaises(ValueError):
                devices(invalid)
