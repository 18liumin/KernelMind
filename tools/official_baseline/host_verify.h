// Host-only verification and strict parsing for the official RMSNorm
// prototype (Issue #42, PR #43 review follow-up). This header has no ACL or
// device dependency and is directly unit-tested by
// tools/official_baseline/host_verify_test.cpp, so the real C++ validation
// path is exercised without any device.
//
// Tolerances are fixed to the rmsnorm task contract (atol=1e-5, rtol=2e-5,
// epsilon=1e-5); callers cannot override them.
//
// All numeric parsing is pure decimal: every character must be an ASCII
// digit, so "-0", " +0", "+1", surrounding spaces, empty strings, non-digits
// and overflowing values are all rejected. Device ids additionally must fit
// int32; shapes must be strictly positive.

#ifndef OFFICIAL_BASELINE_HOST_VERIFY_H_
#define OFFICIAL_BASELINE_HOST_VERIFY_H_

#include <cmath>
#include <cstdint>
#include <cstddef>
#include <limits>
#include <vector>

namespace official_baseline {

constexpr double kAtol = 1e-5;    // tasks/rmsnorm/task.toml atol
constexpr double kRtol = 2e-5;    // tasks/rmsnorm/task.toml rtol
constexpr double kEpsilon = 1e-5; // task formula epsilon

// Parse a pure decimal digit string. Rejects null, empty, any non-digit
// character (signs, spaces, letters) and values above max. Out is untouched
// on failure.
inline bool parse_digits(const char *text, long long max, long long *out) {
    if (text == nullptr || text[0] == '\0') {
        return false;
    }
    long long value = 0;
    for (const char *p = text; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') {
            return false;
        }
        const int digit = *p - '0';
        if (value > (max - digit) / 10) {
            return false;
        }
        value = value * 10 + digit;
    }
    if (value > max) {
        return false;
    }
    *out = value;
    return true;
}

// Strict KM_DEVICE parse: plain decimal digits, no sign, no spaces, bounded
// by INT32_MAX. Returns false for "-0", " +0", "+1", "" and overflow.
inline bool parse_device_id(const char *text, int32_t *out) {
    long long value = 0;
    if (!parse_digits(text, INT32_MAX, &value)) {
        return false;
    }
    *out = static_cast<int32_t>(value);
    return true;
}

// Strict ROWS/COL parse: plain decimal digits, strictly positive.
inline bool parse_positive_count(const char *text, long long *out) {
    long long value = 0;
    if (!parse_digits(text, 1LL << 62, &value) || value <= 0) {
        return false;
    }
    *out = value;
    return true;
}

struct VerifyResult {
    bool ok;
    uint64_t non_finite;
    uint64_t tolerance_failures;
    double max_abs_y;
    double max_abs_rstd;
};

// Device-free host verification of official RMSNorm outputs against the FP64
// reference of the task formula x/sqrt(mean(x*x)+1e-5) with a unit gamma.
// Finiteness is checked before the tolerance comparison, so NaN or Inf in y
// or rstd is recorded as non_finite instead of silently never updating the
// max-error accumulators. Finite elements must satisfy
// |got - ref| <= kAtol + kRtol*|ref|, otherwise they count as
// tolerance_failures. Result.ok is true only with zero failures of either
// kind. Tolerances are the fixed task contract values and cannot be
// overridden.
//
// x has rows*cols elements, y has rows*cols and rstd has rows, all
// row-major, contiguous.
inline VerifyResult host_verify(const float *x, const float *y, const float *rstd,
                                size_t rows, size_t cols) {
    VerifyResult r{true, 0, 0, 0.0, 0.0};
    for (size_t row = 0; row < rows; ++row) {
        double acc = 0.0;
        for (size_t col = 0; col < cols; ++col) {
            const double v = x[row * cols + col];
            acc += v * v;
        }
        const double rstd_ref = 1.0 / std::sqrt(acc / static_cast<double>(cols) + kEpsilon);
        const double got_rstd = rstd[row];
        if (!std::isfinite(got_rstd)) {
            r.non_finite += 1;
            r.ok = false;
        } else {
            const double diff = std::fabs(got_rstd - rstd_ref);
            if (diff > r.max_abs_rstd) {
                r.max_abs_rstd = diff;
            }
            if (diff > kAtol + kRtol * std::fabs(rstd_ref)) {
                r.tolerance_failures += 1;
                r.ok = false;
            }
        }
        for (size_t col = 0; col < cols; ++col) {
            const size_t idx = row * cols + col;
            const double ref = static_cast<double>(x[idx]) * rstd_ref;
            const double got = y[idx];
            if (!std::isfinite(got)) {
                r.non_finite += 1;
                r.ok = false;
                continue;
            }
            const double diff = std::fabs(got - ref);
            if (diff > r.max_abs_y) {
                r.max_abs_y = diff;
            }
            if (diff > kAtol + kRtol * std::fabs(ref)) {
                r.tolerance_failures += 1;
                r.ok = false;
            }
        }
    }
    return r;
}

// Non-finite sentinel pre-filled into BOTH outputs at the start of every
// retest round (Issue #46): an output the kernel did not rewrite can never
// pass the finiteness-first verification.
inline float output_sentinel() {
    return std::numeric_limits<float>::quiet_NaN();
}

// FP64 reference of the task formula x/sqrt(mean(x*x)+kEpsilon) for a flat
// row-major x. Device-free; used for input-distinguishability checks.
inline void rmsnorm_fp64_ref(const float *x, size_t rows, size_t cols,
                             std::vector<double> *y_ref, std::vector<double> *rstd_ref) {
    y_ref->assign(rows * cols, 0.0);
    rstd_ref->assign(rows, 0.0);
    for (size_t row = 0; row < rows; ++row) {
        double acc = 0.0;
        for (size_t col = 0; col < cols; ++col) {
            const double v = x[row * cols + col];
            acc += v * v;
        }
        const double rstd = 1.0 / std::sqrt(acc / static_cast<double>(cols) + kEpsilon);
        (*rstd_ref)[row] = rstd;
        for (size_t col = 0; col < cols; ++col) {
            (*y_ref)[row * cols + col] = static_cast<double>(x[row * cols + col]) * rstd;
        }
    }
}

// True when the two inputs make BOTH FP64 references distinguishable with
// DISJOINT acceptance intervals: at least one y element AND at least one
// rstd element must satisfy |ref_a - ref_b| > tol(ref_a) + tol(ref_b), where
// tol(v) = kAtol + kRtol*|v|. One-sided comparison is not enough: two
// intervals that merely differ can still overlap, so one output would pass
// verification in both rounds (reviewer counterexample: A and A*1.000075 of
// tiny constants). A retest round must be identifiable from each output
// alone, so negation-only inputs (identical rstd), scale-only inputs (y is
// scale-invariant up to epsilon), near-identical inputs (overlapping
// intervals) and identical inputs are all rejected. Checked before any
// device work.
inline bool inputs_distinguishable(const float *a, const float *b, size_t rows, size_t cols) {
    std::vector<double> y_a, rstd_a, y_b, rstd_b;
    rmsnorm_fp64_ref(a, rows, cols, &y_a, &rstd_a);
    rmsnorm_fp64_ref(b, rows, cols, &y_b, &rstd_b);
    bool y_differs = false;
    for (size_t i = 0; i < y_a.size() && !y_differs; ++i) {
        y_differs = std::fabs(y_a[i] - y_b[i]) >
                    (kAtol + kRtol * std::fabs(y_a[i])) + (kAtol + kRtol * std::fabs(y_b[i]));
    }
    bool rstd_differs = false;
    for (size_t r = 0; r < rstd_a.size() && !rstd_differs; ++r) {
        rstd_differs = std::fabs(rstd_a[r] - rstd_b[r]) >
                       (kAtol + kRtol * std::fabs(rstd_a[r])) + (kAtol + kRtol * std::fabs(rstd_b[r]));
    }
    return y_differs && rstd_differs;
}

}  // namespace official_baseline

#endif  // OFFICIAL_BASELINE_HOST_VERIFY_H_
