"""Read-only preflight. Does not initialize a device or print the environment."""

import argparse
import importlib.util
import json
import os
import platform
import shutil
import sys
from pathlib import Path


def inspect(backend):
    checks = {
        "python>=3.8": sys.version_info >= (3, 8),
        "numpy": importlib.util.find_spec("numpy") is not None,
        "cxx": shutil.which(os.getenv("CXX", "c++")),
    }
    if backend == "ascend":
        home = Path(os.getenv("ASCEND_HOME_PATH") or "/nonexistent")
        paths = [
            home / sub / "tikcpp/ascendc_kernel_cmake/ascendc.cmake"
            for sub in (platform.machine() + "-linux", "compiler", "tools", "ascendc_devkit")
        ]
        if os.getenv("KM_ASCENDC_CMAKE"):
            paths = [Path(os.environ["KM_ASCENDC_CMAKE"])]
        checks.update(
            linux=platform.system() == "Linux",
            cmake=shutil.which("cmake"),
            soc=os.getenv("KM_SOC"),
            device=os.getenv("KM_DEVICE", "0").isdigit(),
            home=home.is_dir(),
            headers=(home / "include/acl/acl.h").is_file(),
            acl=(home / "lib64/libascendcl.so").is_file(),
            ascendc=next((str(p) for p in paths if p.is_file()), None),
        )
    return dict(
        backend=backend,
        python=platform.python_version(),
        checks=checks,
        optional=dict(codex=shutil.which("codex"), npu_smi=shutil.which("npu-smi")),
        ready=all(checks.values()),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["cpu", "ascend"], default="cpu")
    result = inspect(p.parse_args().backend)
    print(json.dumps(result, indent=2))
    sys.exit(0 if result["ready"] else 1)
