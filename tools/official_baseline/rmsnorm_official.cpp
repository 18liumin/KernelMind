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
// All host-side validation (strict pure-decimal parsing of KM_DEVICE / ROWS /
// COL, exact input length, input finiteness, and the fixed-tolerance host
// verification of y and rstd against the FP64 reference) lives in the
// ACL-free header host_verify.h and is unit-tested by host_verify_test.cpp,
// so the real C++ validation path is exercised without a device. Verification
// failures exit non-zero before the success summary or output files are
// written.
//
// Usage: rmsnorm_official INPUT.bin ROWS COLS [OUT_Y.bin OUT_RSTD.bin]
// Input: exactly ROWS*COLS little-endian float32, row-major. stdin is not
// used. KM_DEVICE is required and must be a plain decimal card id; unset,
// "-0", " +0", "+1", malformed or out-of-range values are errors, not a
// fallback to card 0.

#include "host_verify.h"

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

void fail(const char *message) {
    std::fprintf(stderr, "error: %s\n", message);
    std::exit(2);
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s INPUT.bin ROWS COLS [OUT_Y.bin OUT_RSTD.bin]\n",
                     argc > 0 ? argv[0] : "rmsnorm_official");
        return 2;
    }
    const char *input_path = argv[1];
    long long rows_ll = 0;
    long long cols_ll = 0;
    if (!official_baseline::parse_positive_count(argv[2], &rows_ll) ||
        !official_baseline::parse_positive_count(argv[3], &cols_ll)) {
        fail("rows and cols must be positive plain decimal integers");
    }
    int32_t device_id = 0;
    if (!official_baseline::parse_device_id(std::getenv("KM_DEVICE"), &device_id)) {
        fail("KM_DEVICE must be a plain decimal card id when set");
    }
    if (rows_ll > (1LL << 31) || cols_ll > (1LL << 31) ||
        static_cast<unsigned long long>(rows_ll) * static_cast<unsigned long long>(cols_ll) >
            (1ULL << 32)) {
        fail("shape too large for this prototype");
    }
    const uint64_t rows = static_cast<uint64_t>(rows_ll);
    const uint64_t cols = static_cast<uint64_t>(cols_ll);
    const uint64_t n = rows * cols;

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

    const double epsilon = official_baseline::kEpsilon;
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

    // Fixed-tolerance host verification from host_verify.h: finiteness first
    // (fabs(NaN) never updates a max-error accumulator), then tolerance
    // against the FP64 reference with the fixed task contract tolerances.
    const official_baseline::VerifyResult v = official_baseline::host_verify(
        x.data(), y.data(), rstd.data(), static_cast<size_t>(rows), static_cast<size_t>(cols));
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
