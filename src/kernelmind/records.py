"""Experiment persistence and compatibility checks."""

import json
import os
import platform

import numpy as np

from kernelmind.paths import source_digest


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def fingerprint(backend):
    return dict(
        code=source_digest(),
        machine=platform.machine(),
        system=platform.platform(),
        compiler=os.getenv("CXX", "c++"),
        numpy=np.__version__,
        soc=os.getenv("KM_SOC") if backend == "ascend" else None,
        device=os.getenv("KM_DEVICE", "0") if backend == "ascend" else None,
        cmake=os.getenv("KM_ASCENDC_CMAKE") if backend == "ascend" else None,
        cann=os.getenv("ASCEND_HOME_PATH") if backend == "ascend" else None,
    )
