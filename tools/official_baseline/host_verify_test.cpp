// Host-only unit tests for the real C++ validation path (PR #43 review):
// strict pure-decimal parsing (device id and shapes) and host_verify
// finiteness/tolerance behaviour. No ACL, no device, nothing executed on the
// NPU. Exits non-zero on the first failing assertion.

#include "host_verify.h"

#include <cmath>
#include <cstdio>
#include <cstring>

namespace {

int failures = 0;

void check(bool condition, const char *what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        failures += 1;
    }
}

void check_parse_device(const char *text, bool should_pass, int32_t expected = 0) {
    int32_t got = -1;
    const bool ok = official_baseline::parse_device_id(text, &got);
    if (should_pass) {
        check(ok, text);
        if (ok) {
            check(got == expected, text);
        }
    } else {
        check(!ok, text);
    }
}

void check_parse_positive(const char *text, bool should_pass, long long expected = 0) {
    long long got = -1;
    const bool ok = official_baseline::parse_positive_count(text, &got);
    if (should_pass) {
        check(ok, text);
        if (ok) {
            check(got == expected, text);
        }
    } else {
        check(!ok, text);
    }
}

}  // namespace

int main() {
    // Device parsing: pure decimal only.
    check_parse_device("0", true, 0);
    check_parse_device("1", true, 1);
    check_parse_device("007", true, 7);
    check_parse_device("2147483647", true, 2147483647);
    check_parse_device("-0", false);
    check_parse_device(" +0", false);
    check_parse_device("+1", false);
    check_parse_device("-1", false);
    check_parse_device("", false);
    check_parse_device("1x", false);
    check_parse_device(" 1", false);
    check_parse_device("1 ", false);
    check_parse_device("2147483648", false);           // INT32_MAX + 1
    check_parse_device("99999999999999999999", false); // overflow

    // Shape parsing: positive pure decimal only.
    check_parse_positive("8", true, 8);
    check_parse_positive("512", true, 512);
    check_parse_positive("0", false);
    check_parse_positive("00", false);
    check_parse_positive("-8", false);
    check_parse_positive("+8", false);
    check_parse_positive(" 8", false);
    check_parse_positive("8 ", false);
    check_parse_positive("", false);
    check_parse_positive("abc", false);

    // host_verify on a single row [1.0, 2.0]:
    // acc = 5, rstd_ref = 1/sqrt(2.5 + 1e-5) = 0.6324502...
    const float x[2] = {1.0f, 2.0f};
    const double rstd_ref = 1.0 / std::sqrt(2.5 + official_baseline::kEpsilon);
    const float y_ok[2] = {static_cast<float>(rstd_ref), static_cast<float>(2.0 * rstd_ref)};

    // Normal sample passes.
    {
        const float y[2] = {y_ok[0], y_ok[1]};
        const float rstd[1] = {static_cast<float>(rstd_ref)};
        const official_baseline::VerifyResult r =
            official_baseline::host_verify(x, y, rstd, 1, 2);
        check(r.ok, "normal sample must pass");
        check(r.non_finite == 0, "normal: no non-finite");
        check(r.tolerance_failures == 0, "normal: no tolerance failures");
    }
    // NaN in y is a non-finite failure, never silently tolerated.
    {
        const float y[2] = {std::nanf(""), y_ok[1]};
        const float rstd[1] = {static_cast<float>(rstd_ref)};
        const official_baseline::VerifyResult r =
            official_baseline::host_verify(x, y, rstd, 1, 2);
        check(!r.ok, "NaN y must fail");
        check(r.non_finite == 1, "NaN y: exactly one non-finite");
    }
    // Inf in y is a non-finite failure.
    {
        const float y[2] = {INFINITY, y_ok[1]};
        const float rstd[1] = {static_cast<float>(rstd_ref)};
        const official_baseline::VerifyResult r =
            official_baseline::host_verify(x, y, rstd, 1, 2);
        check(!r.ok, "Inf y must fail");
        check(r.non_finite == 1, "Inf y: exactly one non-finite");
    }
    // Finite but wrong y is a tolerance failure (fabs(NaN) trap avoided).
    {
        const float y[2] = {99.0f, y_ok[1]};
        const float rstd[1] = {static_cast<float>(rstd_ref)};
        const official_baseline::VerifyResult r =
            official_baseline::host_verify(x, y, rstd, 1, 2);
        check(!r.ok, "wrong finite y must fail");
        check(r.non_finite == 0, "wrong finite y: no non-finite");
        check(r.tolerance_failures == 1, "wrong finite y: one tolerance failure");
        check(r.max_abs_y > 90.0, "wrong finite y: max_abs_y recorded");
    }
    // Correct y but wrong rstd fails through the rstd check alone.
    {
        const float y[2] = {y_ok[0], y_ok[1]};
        const float rstd[1] = {static_cast<float>(rstd_ref * 1.5)};
        const official_baseline::VerifyResult r =
            official_baseline::host_verify(x, y, rstd, 1, 2);
        check(!r.ok, "wrong rstd must fail");
        check(r.non_finite == 0, "wrong rstd: no non-finite");
        check(r.tolerance_failures == 1, "wrong rstd: one tolerance failure");
    }
    // NaN in rstd is a non-finite failure.
    {
        const float y[2] = {y_ok[0], y_ok[1]};
        const float rstd[1] = {std::nanf("")};
        const official_baseline::VerifyResult r =
            official_baseline::host_verify(x, y, rstd, 1, 2);
        check(!r.ok, "NaN rstd must fail");
        check(r.non_finite == 1, "NaN rstd: exactly one non-finite");
    }
    // All-zero row: rstd_ref = 1/sqrt(1e-5), y must be zeros.
    {
        const float zero_x[2] = {0.0f, 0.0f};
        const float y[2] = {0.0f, 0.0f};
        const float rstd[1] = {static_cast<float>(1.0 / std::sqrt(official_baseline::kEpsilon))};
        const official_baseline::VerifyResult r =
            official_baseline::host_verify(zero_x, y, rstd, 1, 2);
        check(r.ok, "all-zero row must pass");
    }

    if (failures != 0) {
        std::fprintf(stderr, "host_verify_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("host_verify_test: ok\n");
    return 0;
}
