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


def acceleration_ratio(official_us, candidate_us, outputs_comparable):
    """Per-pair official/candidate ratio, or None when not comparable.

    Follows docs/BENCHMARK.md: only when the full outputs are established
    comparable is the ratio official_us / candidate_us computed (a 10us
    candidate against a 20us official is 2x). ``outputs_comparable`` must be
    the literal True; any other truthy value is rejected. Degenerate,
    negative or non-numeric timings and a non-finite ratio all yield None.
    """
    if outputs_comparable is not True:
        return None
    if official_us is None or candidate_us is None:
        return None
    for value in (official_us, candidate_us):
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return None
        if not math.isfinite(value) or value <= 0:
            return None
    ratio = official_us / candidate_us
    if not math.isfinite(ratio) or ratio <= 0:
        return None
    return ratio


def paired_ratio_median(pairs, outputs_comparable):
    """Median of per-pair official/candidate ratios, never a ratio of medians.

    ``pairs`` is a non-empty sequence of (official_us, candidate_us) pairs
    measured under the same protocol. The median is taken over the per-pair
    ratios; it deliberately differs from median(official)/median(candidate).
    Returns None when comparability is not literally True or any pair is
    degenerate (non-numeric, non-finite, non-positive) or the list is empty.
    """
    if outputs_comparable is not True:
        return None
    if not pairs:
        return None
    ratios = []
    for pair in pairs:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            return None
        ratio = acceleration_ratio(pair[0], pair[1], True)
        if ratio is None:
            return None
        ratios.append(ratio)
    ratios.sort()
    mid = len(ratios) // 2
    if len(ratios) % 2 == 1:
        return ratios[mid]
    return (ratios[mid - 1] + ratios[mid]) / 2.0


TASK_ATOL = 1e-5
TASK_RTOL = 2e-5
EPSILON = 1e-5


def rmsnorm_reference(x):
    """FP64 host reference for the task formula x/sqrt(mean(x*x)+1e-5).

    Returns (y_ref, rstd_ref) as flat lists matching the row-major input.
    """
    cols = len(x[0]) if x else 0
    y_ref = []
    rstd_ref = []
    for row in x:
        acc = 0.0
        for v in row:
            acc += float(v) * float(v)
        rstd = 1.0 / math.sqrt(acc / cols + EPSILON)
        rstd_ref.append(rstd)
        y_ref.extend(float(v) * rstd for v in row)
    return y_ref, rstd_ref


def verify_rmsnorm_reference(x, y, rstd):
    """Offline-testable host verification of official RMSNorm outputs.

    ``x`` is the 2-D input (list of rows), ``y`` the flat row-major main
    output and ``rstd`` the per-row byproduct. Every element of y and rstd
    must be finite (NaN or Inf is a failure even though fabs of NaN never
    updates a max-error accumulator) and must match the FP64 reference within
    the FIXED task contract tolerance atol + rtol*|ref| (TASK_ATOL/TASK_RTOL,
    from tasks/rmsnorm/task.toml). The tolerance cannot be overridden: there
    are no atol/rtol parameters, so a degenerate tolerance (NaN, Inf, a
    negative or boolean value) can never turn a wrong output into ok=True.
    Returns a dict:

        {"ok": bool, "max_abs_y": float, "max_abs_rstd": float,
         "non_finite": int, "tolerance_failures": int}

    A finite but wrong result counts as a tolerance failure; ok is True only
    with zero non-finite and zero tolerance failures.
    """
    atol = TASK_ATOL
    rtol = TASK_RTOL
    rows = len(x)
    cols = len(x[0]) if x else 0
    if rows == 0 or cols == 0:
        raise ValueError("x must be a non-empty 2-D list")
    if len(y) != rows * cols:
        raise ValueError("y length must be exactly rows*cols")
    if len(rstd) != rows:
        raise ValueError("rstd length must be exactly rows")
    y_ref, rstd_ref = rmsnorm_reference(x)
    non_finite = 0
    tolerance_failures = 0
    max_abs_y = 0.0
    max_abs_rstd = 0.0
    for i, v in enumerate(y):
        if not math.isfinite(v):
            non_finite += 1
            continue
        diff = abs(float(v) - y_ref[i])
        if diff > max_abs_y:
            max_abs_y = diff
        if diff > atol + rtol * abs(y_ref[i]):
            tolerance_failures += 1
    for r, v in enumerate(rstd):
        if not math.isfinite(v):
            non_finite += 1
            continue
        diff = abs(float(v) - rstd_ref[r])
        if diff > max_abs_rstd:
            max_abs_rstd = diff
        if diff > atol + rtol * abs(rstd_ref[r]):
            tolerance_failures += 1
    return {
        "ok": non_finite == 0 and tolerance_failures == 0,
        "max_abs_y": max_abs_y,
        "max_abs_rstd": max_abs_rstd,
        "non_finite": non_finite,
        "tolerance_failures": tolerance_failures,
    }


def inputs_distinguishable(x_a, x_b):
    """True when both FP64 references have DISJOINT acceptance intervals.

    A same-buffer retest round must be identifiable from each output alone:
    at least one ``y`` element and at least one ``rstd`` element must satisfy
    ``abs(ref_a - ref_b) > tol(ref_a) + tol(ref_b)`` with the fixed
    ``tol(v) = atol + rtol*abs(v)`` (atol=1e-5, rtol=2e-5). One-sided
    comparison is not enough: overlapping intervals let one output pass
    verification in both rounds (near-identical inputs). Mere negation
    (identical rstd), scale-only inputs (``y`` is scale-invariant up to
    epsilon), near-identical inputs and identical inputs are all rejected.
    Raises ValueError for empty inputs or shape mismatches.
    """
    if not x_a or not x_b or not x_a[0] or not x_b[0]:
        raise ValueError("inputs must be non-empty 2-D lists")
    if len(x_a) != len(x_b) or len(x_a[0]) != len(x_b[0]):
        raise ValueError("inputs must share one shape")
    y_a, rstd_a = rmsnorm_reference(x_a)
    y_b, rstd_b = rmsnorm_reference(x_b)
    y_differs = any(abs(a - b) > (TASK_ATOL + TASK_RTOL * abs(a)) +
                                  (TASK_ATOL + TASK_RTOL * abs(b))
                    for a, b in zip(y_a, y_b))
    rstd_differs = any(abs(a - b) > (TASK_ATOL + TASK_RTOL * abs(a)) +
                                    (TASK_ATOL + TASK_RTOL * abs(b))
                       for a, b in zip(rstd_a, rstd_b))
    return y_differs and rstd_differs

TIMING_PHASES = ("prep_us", "workspace_alloc_us", "event_record_us",
                 "invoke_wall_us", "invoke_event_us", "sync_us",
                 "round_wall_us", "copy_out_us")
TIMING_WARMUP_PHASES = ("warmup_prep_us", "warmup_event_record_us",
                        "warmup_invoke_event_us")


def _plain_int(value):
    """True for a genuine int (bool excluded)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _finite_samples(samples):
    for s in samples:
        if not isinstance(s, (int, float)) or isinstance(s, bool):
            return False
        if s != s or s in (float("inf"), float("-inf")) or s < 0:
            return False
    return True


def validate_timing_group(record):
    """Validate one rmsnorm_timing group record (a dict, one JSON line).

    Issue #50 collection contract, tightened per PR #51 review: metadata
    (group number, input tag, shape, counts, device, SoC, ACL version) must
    be present and well-typed (counts are non-bool ints), the declared
    units must be ``"us"``, every ``TIMING_PHASES`` array must hold exactly
    ``iters`` finite non-negative samples, every ``TIMING_WARMUP_PHASES``
    array must hold exactly ``warmup_iters`` finite non-negative samples,
    and the device event time must contain at least one positive sample
    (an all-zero ``invoke_event_us`` is implausible for a real kernel).
    Returns the record; raises ValueError for anything else.
    """
    if not isinstance(record, dict):
        raise ValueError("timing record must be a dict")
    required_meta = ("group", "input", "rows", "cols", "warmup_iters", "iters",
                     "units", "device", "soc", "acl_version")
    for key in required_meta:
        if key not in record:
            raise ValueError("timing record missing key: %s" % key)
    if not _plain_int(record["group"]) or record["group"] < 0:
        raise ValueError("group must be a non-negative int")
    if not isinstance(record["input"], str) or not record["input"]:
        raise ValueError("input must be a non-empty string")
    if not _plain_int(record["rows"]) or record["rows"] <= 0:
        raise ValueError("rows must be a positive int")
    if not _plain_int(record["cols"]) or record["cols"] <= 0:
        raise ValueError("cols must be a positive int")
    if not _plain_int(record["iters"]) or record["iters"] <= 0:
        raise ValueError("iters must be a positive int")
    if not _plain_int(record["warmup_iters"]) or record["warmup_iters"] < 0:
        raise ValueError("warmup_iters must be a non-negative int")
    if not _plain_int(record["device"]) or record["device"] < 0:
        raise ValueError("device must be a non-negative int")
    if not isinstance(record["soc"], str) or not record["soc"]:
        raise ValueError("soc must be a non-empty string")
    if not isinstance(record["acl_version"], str) or not record["acl_version"]:
        raise ValueError("acl_version must be a non-empty string")
    if record["units"] != "us":
        raise ValueError("timing units must be 'us'")
    for key in TIMING_PHASES + TIMING_WARMUP_PHASES:
        if key not in record:
            raise ValueError("timing record missing key: %s" % key)
    for phase in TIMING_PHASES:
        samples = record[phase]
        if not isinstance(samples, (list, tuple)):
            raise ValueError("phase %s must be a list" % phase)
        if len(samples) != record["iters"]:
            raise ValueError("phase %s has %d samples, expected %d"
                             % (phase, len(samples), record["iters"]))
        if not _finite_samples(samples):
            raise ValueError("phase %s contains an invalid sample "
                             "(non-numeric, non-finite or negative)" % phase)
    for phase in TIMING_WARMUP_PHASES:
        samples = record[phase]
        if not isinstance(samples, (list, tuple)):
            raise ValueError("phase %s must be a list" % phase)
        if len(samples) != record["warmup_iters"]:
            raise ValueError("phase %s has %d samples, expected %d"
                             % (phase, len(samples), record["warmup_iters"]))
        if not _finite_samples(samples):
            raise ValueError("phase %s contains an invalid sample "
                             "(non-numeric, non-finite or negative)" % phase)
    if not any(s > 0 for s in record["invoke_event_us"]):
        raise ValueError("invoke_event_us is all zero: implausible device "
                         "event time for a real kernel")
    return record


def timing_phase_stats(record):
    """Per-phase descriptive stats (min, median, mean, max) over the timed
    samples of a validated group record. Absolute times only, in the
    record's declared units; never a ratio. Raises ValueError on an
    invalid record."""
    validate_timing_group(record)
    stats = {}
    for phase in TIMING_PHASES:
        samples = sorted(float(s) for s in record[phase])
        count = len(samples)
        median = (samples[count // 2] if count % 2
                  else 0.5 * (samples[count // 2 - 1] + samples[count // 2]))
        stats[phase] = {
            "count": count,
            "min": samples[0],
            "median": median,
            "mean": sum(samples) / count,
            "max": samples[-1],
        }
    return stats


def publish_timing_records(records, post_verification_ok):
    """Publish gate mirroring the binary's buffered-output contract.

    Returns the list of validated group records when
    ``post_verification_ok`` is true, and an EMPTY list otherwise: the
    collected record set must never be usable when the post-timing
    swapped-input verification failed (zero valid output on failure).
    Every record is validated regardless; raises ValueError on any invalid
    record.
    """
    validated = [validate_timing_group(r) for r in records]
    return validated if post_verification_ok is True else []


def audit_timing_batch(records, min_groups=5, iters=30):
    """Whole-batch audit across all widths (PR #51 review point 4).

    Requires a non-empty list of group records; every record must carry
    exactly ``iters`` timed iterations; within each (rows, cols) width
    there must be at least ``min_groups`` groups with group numbers exactly
    0..N-1 (no duplicates, no gaps); device id, SoC name and ACL version
    must be identical across the whole batch. Returns the validated
    records grouped per width. Raises ValueError on any violation.
    """
    if not records:
        raise ValueError("batch must contain at least one record")
    validated = [validate_timing_group(r) for r in records]
    devices = {r["device"] for r in validated}
    socs = {r["soc"] for r in validated}
    versions = {r["acl_version"] for r in validated}
    if len(devices) != 1 or len(socs) != 1 or len(versions) != 1:
        raise ValueError("device, soc and acl_version must be identical "
                         "across the batch")
    widths = {}
    for r in validated:
        if r["iters"] != iters:
            raise ValueError("every group must carry exactly %d iterations, "
                             "got %d" % (iters, r["iters"]))
        widths.setdefault((r["rows"], r["cols"]), []).append(r)
    result = []
    for (rows, cols), group_records in sorted(widths.items()):
        numbers = sorted(r["group"] for r in group_records)
        if len(numbers) != len(set(numbers)):
            raise ValueError("duplicate group numbers for width %dx%d"
                             % (rows, cols))
        if numbers != list(range(len(numbers))):
            raise ValueError("group numbers for width %dx%d must be exactly "
                             "0..N-1 without gaps, got %s"
                             % (rows, cols, numbers))
        if len(numbers) < min_groups:
            raise ValueError("width %dx%d has %d groups, at least %d required"
                             % (rows, cols, len(numbers), min_groups))
        result.extend(group_records)
    return result


def audit_timing_matrix(records):
    """Audit the complete M6 run. Use audit_timing_batch for a smoke run."""
    checked = audit_timing_batch(records, min_groups=5, iters=30)
    expected = {(8, width) for width in (64, 128, 256, 512)}
    if {(r["rows"], r["cols"]) for r in checked} != expected:
        raise ValueError("expected exactly 8 rows and widths 64, 128, 256, 512")
    for record in checked:
        if record["input"] != "A" or record["warmup_iters"] != 3:
            raise ValueError("every group requires input A and 3 warmup iterations")
    return checked
