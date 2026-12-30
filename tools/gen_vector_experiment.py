"""Generate the Issue #29 vector-reduction experiment candidates (offline).

Writes three RMSNorm candidates that differ only in the reduction --
``vector`` (explicit WholeReduceSum, experimental) vs ``kahan`` and ``plain``
(scalar controls) -- under the fixed audited schedule from Issue #29:
blocks=4, layout=stride, skip_y=False. The vector candidate is NOT part of
the default search space (selection.space) and is never produced by search,
submit or evaluation; this tool is the only entry point.

Usage:
    python tools/gen_vector_experiment.py --output DIR

Each candidate lands in DIR/<name>/kernel.cpp ready for
kernelmind.backends.build.build(dir, "ascend"). Widths: the vector candidate
supports n in {64,128,256,512} only (kernel guard returns early otherwise,
leaving the runner's NaN-initialised output intact so any unsupported width
fails tolerance checks instead of producing wrong numbers).
"""

import argparse
import json
from pathlib import Path

from kernelmind.backends.ascend.codegen import generate, generate_vector_experiment
from kernelmind.tasks import REGISTRY

CANDIDATES = ("vector", "kahan", "plain")
SCHEDULE = {"blocks": 4, "layout": "stride", "skip_y": False}
WIDTHS = (64, 128, 256, 512)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    plan = REGISTRY["rmsnorm"].baseline
    manifest = {"issue": 29, "task": "rmsnorm", "plan": plan,
                "schedule": {**SCHEDULE, "reduction": None}, "widths": list(WIDTHS)}
    for name in CANDIDATES:
        d = args.output / name
        d.mkdir(parents=True, exist_ok=True)
        if name == "vector":
            # experimental entry: fixed to the rmsnorm baseline plan and the
            # agreed schedule; plain generate() rejects reduction="vector"
            source = generate_vector_experiment(**SCHEDULE)
        else:
            source = generate("rmsnorm", plan, reduction=name, **SCHEDULE)
        (d / "kernel.cpp").write_text(source)
        manifest["schedule"]["reduction"] = name
        (d / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("wrote", ", ".join(CANDIDATES), "to", args.output)


if __name__ == "__main__":
    main()
