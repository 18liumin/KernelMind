"""Offline helpers for the official aclnn interface matrix (Issue #42).

The data in ``OFFICIAL_MATRIX`` records, for every KernelMind FP32 task, the
matching official CANN aclnn two-segment interface found by read-only
inspection of the local CANN installation (910B4 / CANN 8.5.0, aarch64):
interface name, both segment entry points, dtypes, axes / layout, broadcast
behaviour, outputs, extra byproducts, version and honestly reported gaps.

Nothing in this module executes device code or runs generated binaries. The
checkers only read header text and, when asked, run ``nm -D`` on the official
library to confirm that both segments are exported. The shape / finiteness
validators gate any future official-prototype run, and ``acceleration_ratio``
refuses to produce a speed number when the compared outputs are not
established to be comparable.
"""

import math
import os
import subprocess
from pathlib import Path

# Keys every matrix entry must provide. "gaps" is mandatory and must list
# anything not verified from headers alone; an empty list is allowed but is
# asserted against the ground truth in the tests.
FIELDS = (
    "interface",
    "header",
    "get_workspace_size",
    "execute",
    "dtypes",
    "axes",
    "layout",
    "broadcast",
    "outputs",
    "byproducts",

    "gaps",
)

OFFICIAL_MATRIX = {
    "add": {
        "header": "aclnn_add.h",
        "interface": "aclnnAdd",
        "get_workspace_size": "aclnnAddGetWorkspaceSize",
        "execute": "aclnnAdd",
        "dtypes": "fp32 in / fp32 out (alpha aclScalar fp32)",
        "axes": "elementwise",
        "layout": "ND, row-major contiguous, same shape both inputs",
        "broadcast": "general broadcast per official semantics; equal shapes used for the task",
        "outputs": "out = self + alpha * other, matrix, same shape as inputs",
        "byproducts": [],
        "gaps": [
            "alpha parameter is mandatory even for plain x+y (unit scalar, extra host/device scalar allocation)",
        ],
    },
    "reducesum": {
        "header": "aclnn_reduce_sum.h",
        "interface": "aclnnReduceSum",
        "get_workspace_size": "aclnnReduceSumGetWorkspaceSize",
        "execute": "aclnnReduceSum",
        "dtypes": "fp32 in / fp32 out (dtype arg ACL_FLOAT mandatory)",
        "axes": "last axis via dims IntArray, keepDims selectable",
        "layout": "ND, row-major contiguous input; task shape (rows, cols)",
        "broadcast": "not applicable",
        "outputs": "out = sum over dims of x; keepDims=False -> (rows,), keepDims=True -> (rows, 1); task reference uses (rows, 1)",
        "byproducts": [],
        "gaps": [
            "keepDims layout equivalence to the task's (rows, 1) row output must be confirmed numerically in the follow-up run (not run in this round)",
            "dtype argument semantics beyond ACL_FLOAT not verified from headers",
        ],
    },
    "rmsnorm": {
        "header": "aclnn_rms_norm.h",
        "interface": "aclnnRmsNorm",
        "get_workspace_size": "aclnnRmsNormGetWorkspaceSize",
        "execute": "aclnnRmsNorm",
        "dtypes": "fp32 in / fp32 out (epsilon double)",
        "axes": "last axis reduction, per row",
        "layout": "ND, row-major contiguous x (rows, cols), gamma (cols,)",
        "broadcast": "gamma broadcast over rows, no other broadcast",
        "outputs": "yOut = x * rstd * gamma, rstdOut = 1/sqrt(mean(x*x over last axis) + epsilon), both required",
        "byproducts": [
            "rstdOut (rows floats) is a mandatory extra output even though the task only consumes y",
        ],
        "gaps": [
            "gamma is a required parameter: unit gamma (cols floats, value 1.0) is an extra allocation and fill the task formula does not have",
            "rstdOut is a mandatory byproduct allocation (rows floats)",
            "per-row mean(x*x) accumulation order in the official kernel is unknown from headers; only the follow-up numeric run can bound it",
        ],
    },
    "silu": {
        "header": "aclnn_silu.h",
        "interface": "aclnnSilu",
        "get_workspace_size": "aclnnSiluGetWorkspaceSize",
        "execute": "aclnnSilu",
        "dtypes": "fp32 in / fp32 out",
        "axes": "elementwise",
        "layout": "ND, row-major contiguous, same shape in and out",
        "broadcast": "not applicable",
        "outputs": "out = x / (1 + exp(-x)), matrix",
        "byproducts": [],
        "gaps": [
            "exp implementation details inside the official kernel are unknown from headers; numeric equality is bounded only by the follow-up run",
        ],
    },
    "softmax": {
        "header": "aclnn_softmax.h",
        "interface": "aclnnSoftmax",
        "get_workspace_size": "aclnnSoftmaxGetWorkspaceSize",
        "execute": "aclnnSoftmax",
        "dtypes": "fp32 in / fp32 out",
        "axes": "last axis via dim (int64); negative indexing accepted per official semantics",
        "layout": "ND, row-major contiguous x (rows, cols)",
        "broadcast": "not applicable",
        "outputs": "out = stable softmax over dim, matrix",
        "byproducts": [],
        "gaps": [
            "internal max-subtraction strategy and accumulation order unknown from headers; only the follow-up numeric run can bound them",
        ],
    },
}

VERSION = "CANN 8.5.0 (aarch64-linux)"


def find_cann():
    """Return the CANN toolkit root (…/<arch>-linux) or None, read-only."""
    home = os.environ.get("ASCEND_HOME_PATH")
    candidates = []
    if home:
        candidates.append(Path(home))
    candidates.append(Path("/usr/local/Ascend/ascend-toolkit/latest"))
    for cand in candidates:
        try:
            resolved = cand.resolve(strict=True)
        except OSError:
            continue
        if (resolved / "include" / "aclnnop").is_dir() and (resolved / "lib64").is_dir():
            return resolved
    return None


def header_path(cann_root, task):
    entry = OFFICIAL_MATRIX[task]
    return Path(cann_root) / "include" / "aclnnop" / entry["header"]


def verify_headers(cann_root):
    """Check every task's header declares both segments. Read-only.

    Returns {task: {"header": bool, "get_workspace_size": bool, "execute": bool}}.
    """
    result = {}
    for task, entry in OFFICIAL_MATRIX.items():
        path = header_path(cann_root, task)
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            result[task] = {"header": False, "get_workspace_size": False, "execute": False}
            continue
        result[task] = {
            "header": True,
            "get_workspace_size": entry["get_workspace_size"] + "(" in text,
            "execute": entry["execute"] + "(" in text,
        }
    return result


def verify_symbols(cann_root):
    """Confirm both segments are exported by the official library. Read-only.

    Runs ``nm -D`` against libopapi.so only; the binary under study is never
    executed. Returns {task: {"get_workspace_size": bool, "execute": bool}}
    or None when nm or the library is unavailable.
    """
    lib = Path(cann_root) / "lib64" / "libopapi.so"
    if not lib.is_file():
        return None
    try:
        proc = subprocess.run(
            ["nm", "-D", str(lib)],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    defined = set()
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[1] == "T":
            defined.add(parts[2])
    result = {}
    for task, entry in OFFICIAL_MATRIX.items():
        result[task] = {
            "get_workspace_size": entry["get_workspace_size"] in defined,
            "execute": entry["execute"] in defined,
        }
    return result


def validate_shape(rows, cols):
    """Validate a (rows, cols) task shape before any prototype run."""
    if not isinstance(rows, int) or not isinstance(cols, int):
        raise TypeError("rows and cols must be integers")
    if isinstance(rows, bool) or isinstance(cols, bool):
        raise TypeError("rows and cols must be integers")
    if rows <= 0 or cols <= 0:
        raise ValueError("rows and cols must be positive")
    return (rows, cols)


def all_finite(values):
    """True when every float is finite (no NaN, no infinity)."""
    return all(math.isfinite(v) for v in values)


def acceleration_ratio(baseline_us, official_us, outputs_comparable):
    """Ratio of medians, or None when the outputs are not comparable.

    Refuses to compute any speed number when comparability has not been
    established (error shapes, non-finite outputs, failed checks, missing
    samples) and refuses degenerate or negative timings.
    """
    if not outputs_comparable:
        return None
    if baseline_us is None or official_us is None:
        return None
    for value in (baseline_us, official_us):
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return None
        if not math.isfinite(value) or value <= 0:
            return None
    return baseline_us / official_us
