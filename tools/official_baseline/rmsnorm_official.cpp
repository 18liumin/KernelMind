// Standalone RMSNorm prototype against the official aclnnRmsNorm interface
// (Issue #42). Two-segment call per docs/OFFICIAL_BASELINES.md:
//   aclnnRmsNormGetWorkspaceSize(x, gamma, epsilon, yOut, rstdOut, ...)
//   aclnnRmsNorm(workspace, workspaceSize, executor, stream)
// The KernelMind task is x/sqrt(mean(x*x)+1e-5) with no scale, so the official
// interface is mapped with a unit gamma of cols floats (extra allocation) and
// the mandatory rstdOut byproduct of rows floats. Main-output equality with
// the task formula is NOT full interface equality: gamma and rstd are extra
// work the official interface requires and the task does not.
//
// Host verification (host_verify below) is a device-free function: every
// element of y and rstd must be finite — NaN or Inf is a failure even though
// fabs(NaN) never updates a max-error accumulator — and every finite element
// must match the FP64 reference within atol + rtol*|ref|. Any non-finite
// value or tolerance failure exits non-zero without writing the success
// summary or the output files. Error shapes and non-finite inputs are also
// rejected on the host before any device call.
//
// This round only compiles and link-verifies the binary; it is NOT executed
// on the device.
//
// Usage: rmsnorm_official INPUT.bin ROWS COLS [OUT_Y.bin OUT_RSTD.bin]
// Input: exactly ROWS*COLS little-endian float32, row-major. stdin is not
// used. KM_DEVICE (optional) must be a plain non-negative decimal integer;
// invalid or empty values are errors, not a fallback to card 0.

#include "aclnnop/aclnn_rms_norm.h"

#include <acl/acl_base.h>
#include <acl/acl_rt.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

// Tolerances from the rmsnorm task contract (tasks/rmsnorm/task.toml).
constexpr double kAtol = 1e-5;
constexpr double kRtol = 2e-5;
constexpr double kEpsilon = 1e-5;

void fail(const char *message) {
    std::fprintf(stderr, "error: %s\n", message);
    std::exit(2);
}

uint64_t checked_mul(uint64_t a, uint64_t b) {
    if (a != 0 && b > UINT64_MAX / a) {
        fail("rows*cols overflows");
    }
    return a * b;
}

struct VerifyResult {
    bool ok;
    uint64_t non_finite;
    uint64_t tolerance_failures;
    double max_abs_y;
    double max_abs_rstd;
};

// Device-free host verification, mirrored by the offline-testable python
// helper official_baseline.verify_rmsnorm_reference.
VerifyResult host_verify(const std::vector<float> &x,
                         const std::vector<float> &y,
                         const std::vector<float> &rstd,
                         uint64_t rows, uint64_t cols) {
    VerifyResult r{true, 0, 0, 0.0, 0.0};
    for (uint64_t row = 0; row < rows; ++row) {
        double acc = 0.0;
        for (uint64_t col = 0; col < cols; ++col) {
            const double v = x[static_cast<size_t>(row * cols + col)];
            acc += v * v;
        }
        const double rstd_ref = 1.0 / std::sqrt(acc / static_cast<double>(cols) + kEpsilon);
        const double got_rstd = rstd[static_cast<size_t>(row)];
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
        for (uint64_t col = 0; col < cols; ++col) {
            const size_t idx = static_cast<size_t>(row * cols + col);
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

// Strict KM_DEVICE parse: only a plain non-negative decimal integer is
// accepted; empty or malformed values are errors and never fall back to 0.
int32_t parse_device(const char *text) {
    if (text == nullptr) {
        return 0;  // unset -> documented default card 0
    }
    if (text[0] == '\0') {
        fail("KM_DEVICE must be a non-negative integer when set");
    }
    char *end = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || value < 0 || value > INT32_MAX) {
        fail("KM_DEVICE must be a non-negative integer when set");
    }
    return static_cast<int32_t>(value);
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s INPUT.bin ROWS COLS [OUT_Y.bin OUT_RSTD.bin]\n",
                     argc > 0 ? argv[0] : "rmsnorm_official");
        return 2;
    }
    const char *input_path = argv[1];
    char *rows_end = nullptr;
    char *cols_end = nullptr;
    const long rows_l = std::strtol(argv[2], &rows_end, 10);
    const long cols_l = std::strtol(argv[3], &cols_end, 10);
    if (rows_end == argv[2] || *rows_end != '\0' || cols_end == argv[3] || *cols_end != '\0' ||
        rows_l <= 0 || cols_l <= 0) {
        fail("rows and cols must be positive plain integers");
    }
    const uint64_t rows = static_cast<uint64_t>(rows_l);
    const uint64_t cols = static_cast<uint64_t>(cols_l);
    const uint64_t n = checked_mul(rows, cols);
    if (n > (static_cast<uint64_t>(1) << 32)) {
        fail("input too large for this prototype");
    }

    std::FILE *in = std::fopen(input_path, "rb");
    if (in == nullptr) {
        fail("cannot open input file");
    }
    std::vector<float> x(static_cast<size_t>(n));
    if (std::fread(x.data(), sizeof(float), static_cast<size_t>(n), in) != n) {
        std::fclose(in);
        fail("input file is shorter than rows*cols floats");
    }
    if (std::fgetc(in) != EOF) {
        std::fclose(in);
        fail("input file is longer than rows*cols floats");
    }
    std::fclose(in);
    for (uint64_t i = 0; i < n; ++i) {
        if (!std::isfinite(x[i])) {
            fail("input contains non-finite values");
        }
    }

    const int32_t device_id = parse_device(std::getenv("KM_DEVICE"));
    if (aclInit(nullptr) != ACL_SUCCESS) {
        fail("aclInit failed");
    }
    if (aclrtSetDevice(device_id) != ACL_SUCCESS) {
        fail("aclrtSetDevice failed");
    }
    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) {
        fail("aclrtCreateStream failed");
    }

    void *x_dev = nullptr;
    void *gamma_dev = nullptr;
    void *y_dev = nullptr;
    void *rstd_dev = nullptr;
    if (aclrtMalloc(&x_dev, n * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&gamma_dev, cols * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&y_dev, n * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&rstd_dev, rows * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        fail("aclrtMalloc failed");
    }

    // Unit gamma: the task has no scale, the official interface requires one.
    std::vector<float> gamma(static_cast<size_t>(cols), 1.0f);
    if (aclrtMemcpy(x_dev, n * sizeof(float), x.data(), n * sizeof(float),
                    ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS ||
        aclrtMemcpy(gamma_dev, cols * sizeof(float), gamma.data(), cols * sizeof(float),
                    ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
        fail("aclrtMemcpy host to device failed");
    }

    const std::vector<int64_t> x_dims{static_cast<int64_t>(rows), static_cast<int64_t>(cols)};
    const std::vector<int64_t> x_strides{static_cast<int64_t>(cols), 1};
    const std::vector<int64_t> gamma_dims{static_cast<int64_t>(cols)};
    const std::vector<int64_t> gamma_strides{1};
    const std::vector<int64_t> rstd_dims{static_cast<int64_t>(rows)};
    const std::vector<int64_t> rstd_strides{1};

    // aclCreateTensor(viewDims, viewDimsNum, dataType, stride, offset,
    //                 format, storageDims, storageDimsNum, data).
    // No aclnn operator sample ships on this host (mspti/mstx samples only),
    // so storageDims is passed as the full contiguous row-major storage
    // shape — equal to the view shape — rather than nullptr/0, per the
    // aclTensor(storageShape, originShape, ...) constructor semantics in
    // aclnn/opdev/common_types.h.
    aclTensor *x_tensor = aclCreateTensor(
        x_dims.data(), x_dims.size(), ACL_FLOAT, x_strides.data(), 0,
        ACL_FORMAT_ND, x_dims.data(), x_dims.size(), x_dev);
    aclTensor *gamma_tensor = aclCreateTensor(
        gamma_dims.data(), gamma_dims.size(), ACL_FLOAT, gamma_strides.data(), 0,
        ACL_FORMAT_ND, gamma_dims.data(), gamma_dims.size(), gamma_dev);
    aclTensor *y_tensor = aclCreateTensor(
        x_dims.data(), x_dims.size(), ACL_FLOAT, x_strides.data(), 0,
        ACL_FORMAT_ND, x_dims.data(), x_dims.size(), y_dev);
    aclTensor *rstd_tensor = aclCreateTensor(
        rstd_dims.data(), rstd_dims.size(), ACL_FLOAT, rstd_strides.data(), 0,
        ACL_FORMAT_ND, rstd_dims.data(), rstd_dims.size(), rstd_dev);
    if (x_tensor == nullptr || gamma_tensor == nullptr || y_tensor == nullptr ||
        rstd_tensor == nullptr) {
        fail("aclCreateTensor failed");
    }

    const double epsilon = kEpsilon;
    uint64_t workspace_size = 0;
    aclOpExecutor *executor = nullptr;
    aclnnStatus status = aclnnRmsNormGetWorkspaceSize(
        x_tensor, gamma_tensor, epsilon, y_tensor, rstd_tensor, &workspace_size, &executor);
    if (status != 0) {  // aclnnStatus OK is 0
        fail("aclnnRmsNormGetWorkspaceSize failed");
    }
    void *workspace = nullptr;
    if (workspace_size > 0) {
        if (aclrtMalloc(&workspace, workspace_size, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
            fail("aclrtMalloc workspace failed");
        }
    }
    status = aclnnRmsNorm(workspace, workspace_size, executor, stream);
    if (status != 0) {  // aclnnStatus OK is 0
        fail("aclnnRmsNorm failed");
    }
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) {
        fail("aclrtSynchronizeStream failed");
    }

    std::vector<float> y(static_cast<size_t>(n));
    std::vector<float> rstd(static_cast<size_t>(rows));
    if (aclrtMemcpy(y.data(), n * sizeof(float), y_dev, n * sizeof(float),
                    ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS ||
        aclrtMemcpy(rstd.data(), rows * sizeof(float), rstd_dev, rows * sizeof(float),
                    ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
        fail("aclrtMemcpy device to host failed");
    }

    // Offline host verification: finiteness first (fabs(NaN) never updates a
    // max-error accumulator), then tolerance against the FP64 reference.
    const VerifyResult v = host_verify(x, y, rstd, rows, cols);
    if (!v.ok) {
        std::fprintf(stderr,
                     "verification failed: non_finite=%llu tolerance_failures=%llu\n",
                     static_cast<unsigned long long>(v.non_finite),
                     static_cast<unsigned long long>(v.tolerance_failures));
        return 1;
    }

    if (argc >= 6) {
        std::FILE *out = std::fopen(argv[4], "wb");
        if (out == nullptr || std::fwrite(y.data(), sizeof(float), y.size(), out) != y.size()) {
            fail("cannot write OUT_Y.bin");
        }
        std::fclose(out);
        out = std::fopen(argv[5], "wb");
        if (out == nullptr ||
            std::fwrite(rstd.data(), sizeof(float), rstd.size(), out) != rstd.size()) {
            fail("cannot write OUT_RSTD.bin");
        }
        std::fclose(out);
    }

    std::printf("{\"rows\": %llu, \"cols\": %llu, \"max_abs_y\": %.9g, \"max_abs_rstd\": %.9g}\n",
                static_cast<unsigned long long>(rows), static_cast<unsigned long long>(cols),
                v.max_abs_y, v.max_abs_rstd);

    aclDestroyTensor(x_tensor);
    aclDestroyTensor(gamma_tensor);
    aclDestroyTensor(y_tensor);
    aclDestroyTensor(rstd_tensor);
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    aclrtFree(x_dev);
    aclrtFree(gamma_dev);
    aclrtFree(y_dev);
    aclrtFree(rstd_dev);
    aclrtDestroyStream(stream);
    (void)aclrtResetDevice(device_id);
    (void)aclFinalize();
    return 0;
}
