import asyncio
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path


@unittest.skipUnless(find_spec("kda") is not None, "optional KDA protocol unavailable")
class Adapter(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from kda.backends import executor

        from kernelmind.bridge.kda import AscendExecutor

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.api = executor
        self.worker = AscendExecutor("3", simulate=True, directory=self.root)
        self.assertIsInstance(self.worker, executor.GpuExecutor)

    async def asyncTearDown(self):
        await self.worker.aclose()

    def request(self, code="pass", **kwargs):
        return self.api.ExecRequest(
            exec_id="test", work_dir=self.root, argv=(sys.executable, "-c", code), **kwargs
        )

    async def test_stream_and_env(self):
        phases = []
        output = []
        attempts = []
        hooks = self.api.ExecHooks(
            on_status=lambda s: phases.append(s.phase),
            on_output=lambda ch, text: output.append(text),
            on_attempt=attempts.append,
        )
        res = await self.worker.execute(
            self.request(
                'import os;print(os.getenv("KM_DEVICE"),os.getenv("EXAMPLE_TOKEN"))',
                env={"EXAMPLE_TOKEN": "no"},
            ),
            hooks,
        )
        self.assertEqual(phases, ["queued", "configuring", "running"])
        self.assertEqual("".join(output).strip(), "3 None")
        self.assertEqual(res.exit_code, 0)
        self.assertEqual(res.attempts, tuple(attempts))

    async def test_cancel_and_close(self):
        ready = asyncio.Event()
        attempts = []
        hooks = self.api.ExecHooks(on_output=lambda *_: ready.set(), on_attempt=attempts.append)
        task = asyncio.create_task(
            self.worker.execute(self.request("import time;print(1);time.sleep(10)"), hooks)
        )
        await asyncio.wait_for(ready.wait(), 4)
        busy = await self.worker.execute(self.request(lease_timeout_s=0.05))
        self.assertTrue(busy.lease_timed_out)
        await self.worker.aclose()
        self.assertTrue(task.cancelled())
        self.assertEqual(attempts[0].outcome, "cancelled")
        with self.assertRaises(self.api.ExecutorConfigError):
            await self.worker.execute(self.request())

    async def test_timeout_and_recovery(self):
        result = await self.worker.execute(self.request("import time;time.sleep(2)", timeout_s=0.1))
        self.assertTrue(result.timed_out)
        self.assertEqual(result.attempts[0].outcome, "timeout")
        self.assertEqual((await self.worker.execute(self.request())).exit_code, 0)

    async def test_invalid_request(self):
        with self.assertRaises(self.api.ExecutorCapacityError):
            await self.worker.execute(self.request(gpus=2))
        with self.assertRaises(self.api.ExecutorConfigError):
            await self.worker.execute(self.request(env={"KM_DEVICE": "77"}))
