"""Materialize only the pinned upstream execution contracts in a private directory."""

import argparse
import subprocess
import tempfile
from pathlib import Path

REVISION = "0fdb470214e5ffe2e299f7b915c5a637dbbbd1ce"
REPOSITORY = "https://github.com/NVlabs/kda.git"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, help="existing KDA git checkout (offline)")
    parser.add_argument("--output", type=Path, default=Path(".upstream/kda-protocol"))
    a = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        repo = a.checkout or Path(tmp)

        def git(*args):
            return subprocess.check_output(["git", "-C", str(repo), *args])

        if not a.checkout:
            git("init", "-q")
            git("fetch", "--depth=1", REPOSITORY, REVISION)
        files = {
            p: git("show", REVISION + ":" + p)
            for p in ("src/kda/backends/executor.py", "src/kda/gpu_clocks.py", "LICENSE")
        }
        a.output.mkdir(parents=True, exist_ok=False)
        for path, data in files.items():
            target = a.output / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        for folder in ("src/kda", "src/kda/backends"):
            (a.output / folder / "__init__.py").touch()
        (a.output / "REVISION").write_text(REVISION + "\n")
        print(a.output.resolve() / "src")


if __name__ == "__main__":
    main()
