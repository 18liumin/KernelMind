"""Keep writable experiment output separate from installed assets."""

import hashlib
from pathlib import Path

ROOT = Path.cwd()
PACKAGE = Path(__file__).resolve().parent
ASSETS = PACKAGE / "assets"
if not ASSETS.is_dir():
    ASSETS = PACKAGE.parents[1]
RUNTIME = ASSETS / "runtimes" / "ascend"


def source_digest():
    from kernelmind.tasks import REGISTRY

    h = hashlib.sha256()
    for base, files in [(PACKAGE, PACKAGE.rglob("*.py")), (RUNTIME, RUNTIME.iterdir())]:
        for f in sorted(files):
            if f.is_file() and "assets" not in f.relative_to(base).parts:
                h.update(str(f.relative_to(base)).encode())
                h.update(f.read_bytes())
    for name, spec in sorted(REGISTRY.items()):
        h.update(name.encode())
        for file in ("task.toml", "baseline.json", "reference.py"):
            h.update((spec.directory / file).read_bytes())
    return h.hexdigest()
