import os
import shutil
import subprocess
from pathlib import Path

from kernelmind.paths import RUNTIME


def build(d, backend):
    for f in ("runner.cpp", "shim.h", "CMakeLists.txt"):
        shutil.copy(RUNTIME / f, d)
    if backend == "cpu":
        commands = [
            [
                os.getenv("CXX", "c++"),
                "-std=c++17",
                "-O2",
                "-DKM_CPU",
                "kernel.cpp",
                "runner.cpp",
                "-o",
                "run_kernel",
            ]
        ]
    else:
        commands = [
            ["cmake", "-S", ".", "-B", "build", "-DCMAKE_BUILD_TYPE=Release"],
            ["cmake", "--build", "build"],
        ]
    with (d / "build.log").open("w") as log:
        for cmd in commands:
            subprocess.run(
                cmd, cwd=d, stdout=log, stderr=subprocess.STDOUT, timeout=240, check=True
            )
    return d / ("run_kernel" if backend == "cpu" else "build/run_kernel")


def runner_env(exe):
    """Bind each Ascend process to its own build, including replay in a fresh shell."""
    build_dir = Path(exe).absolute().parent
    if build_dir.name != "build":
        return None
    lib = build_dir / "lib"
    if not (lib / "libkm_kernel.so").is_file():
        raise FileNotFoundError(f"missing candidate library: {lib / 'libkm_kernel.so'}")
    env = os.environ.copy()
    inherited = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = str(lib) + (os.pathsep + inherited if inherited else "")
    return env
