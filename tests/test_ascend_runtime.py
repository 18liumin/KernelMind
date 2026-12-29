import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kernelmind.backends.ascend.codegen import generate
from kernelmind.backends.build import build, runner_env
from kernelmind.backends.doctor import inspect
from kernelmind.tasks import REGISTRY


class AscendRuntime(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def test_isolated_library_paths_and_replay(self):
        with patch.dict(os.environ, LD_LIBRARY_PATH="/cann/lib64"), patch("subprocess.run") as run:
            executables = []
            for name in ("baseline", "candidate"):
                d = self.root / name
                (d / "build/lib").mkdir(parents=True)
                (d / "build/lib/libkm_kernel.so").touch()
                executables.append(build(d, "ascend"))
            self.assertIn("-DCMAKE_BUILD_TYPE=Release", run.call_args_list[0][0][0])
            for exe in executables + executables[::-1]:
                self.assertEqual(
                    runner_env(exe)["LD_LIBRARY_PATH"], str(exe.parent / "lib") + ":/cann/lib64"
                )
            self.assertEqual(os.environ["LD_LIBRARY_PATH"], "/cann/lib64")
            self.assertIsNone(runner_env(self.root / "run_kernel"))
            (executables[0].parent / "lib/libkm_kernel.so").unlink()
            with self.assertRaises(FileNotFoundError):
                runner_env(executables[0])

    def test_cann_85(self):
        path = self.root / "aarch64-linux/tikcpp/ascendc_kernel_cmake/ascendc.cmake"
        path.parent.mkdir(parents=True)
        path.touch()
        with patch.dict(os.environ, ASCEND_HOME_PATH=str(self.root), KM_ASCENDC_CMAKE=""), patch(
            "platform.machine", return_value="aarch64"
        ):
            self.assertEqual(inspect("ascend")["checks"]["ascendc"], str(path))
            os.environ["KM_ASCENDC_CMAKE"] = str(self.root / "missing")
            self.assertIsNone(inspect("ascend")["checks"]["ascendc"])

    def test_rmsnorm_cast(self):
        self.assertIn("float(int(n))", generate("rmsnorm", REGISTRY["rmsnorm"].baseline))

    def test_evidence_rejects_another_candidates_library(self):
        import json
        import runpy
        from pathlib import Path

        audit = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools/npu_evidence.py"))[
            "audit"
        ]
        state = dict(
            backend="ascend",
            task="reducesum",
            seed=123,
            repeats=10,
            rows=[dict(stage="passed", id=1, schedule={"blocks": 4}, samples=[1.0] * 7)],
        )
        (self.root / "state.json").write_text(json.dumps(state))
        for i in ("1", "2"):
            folder = self.root / i / "build/lib"
            folder.mkdir(parents=True)
            (folder / "libkm_kernel.so").write_text(i)
        with patch("subprocess.check_output") as ldd:
            ldd.return_value = (
                f"libkm_kernel.so => {self.root}/2/build/lib/libkm_kernel.so (0x1234)"
            )
            with self.assertRaises(ValueError):
                audit(self.root)
            ldd.return_value = ldd.return_value.replace("/2/build", "/1/build")
            self.assertEqual(audit(self.root)["rows"][0]["samples_us"], [1.0] * 7)
