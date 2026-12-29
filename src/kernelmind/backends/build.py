import os
import shutil
import subprocess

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
        commands = [["cmake", "-S", ".", "-B", "build"], ["cmake", "--build", "build"]]
    with (d / "build.log").open("w") as log:
        for cmd in commands:
            subprocess.run(
                cmd, cwd=d, stdout=log, stderr=subprocess.STDOUT, timeout=240, check=True
            )
    return d / ("run_kernel" if backend == "cpu" else "build/run_kernel")
