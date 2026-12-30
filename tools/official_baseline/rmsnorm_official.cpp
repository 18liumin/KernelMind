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
// This round only compiles and link-verifies the binary; it is NOT executed
// on the device. The runner validates shapes and finiteness on the host
// before touching the device: error shapes and non-finite inputs exit with
// non-zero status before any device call and never produce timings.
//
// Usage: rmsnorm_official INPUT.bin ROWS COLS [OUT_Y.bin OUT_RSTD.bin]
// Input: ROWS*COLS little-endian float32, row-major. stdin is not used.

#include "aclnnop/aclnn_rms_norm.h"

#include <acl/acl_base.h>
#include <acl/acl_rt.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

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

}  // namespace

int main(int argc, char **argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s INPUT.bin ROWS COLS [OUT_Y.bin OUT_RSTD.bin]\n",
                     argc > 0 ? argv[0] : "rmsnorm_official");
        return 2;
    }
    const char *input_path = argv[1];
    const long rows_l = std::strtol(argv[2], nullptr, 10);
    const long cols_l = std::strtol(argv[3], nullptr, 10);
    if (rows_l <= 0 || cols_l <= 0) {
        fail("rows and cols must be positive");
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
    std::fclose(in);
    for (uint64_t i = 0; i < n; ++i) {
        if (!std::isfinite(x[i])) {
            fail("input contains non-finite values");
        }
    }

    int32_t device_id = 0;
    const char *env_device = std::getenv("KM_DEVICE");
    if (env_device != nullptr && env_device[0] != '\0') {
        device_id = std::atoi(env_device);
    }
    if (aclInit(nullptr) != ACL_SUCCESS) {
        // A second init in the same process returns an error; tolerate that.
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
    //                 format, storageDims, storageDimsNum, data)
    aclTensor *x_tensor = aclCreateTensor(
        x_dims.data(), x_dims.size(), ACL_FLOAT, x_strides.data(), 0,
        ACL_FORMAT_ND, nullptr, 0, x_dev);
    aclTensor *gamma_tensor = aclCreateTensor(
        gamma_dims.data(), gamma_dims.size(), ACL_FLOAT, gamma_strides.data(), 0,
        ACL_FORMAT_ND, nullptr, 0, gamma_dev);
    aclTensor *y_tensor = aclCreateTensor(
        x_dims.data(), x_dims.size(), ACL_FLOAT, x_strides.data(), 0,
        ACL_FORMAT_ND, nullptr, 0, y_dev);
    aclTensor *rstd_tensor = aclCreateTensor(
        rstd_dims.data(), rstd_dims.size(), ACL_FLOAT, rstd_strides.data(), 0,
        ACL_FORMAT_ND, nullptr, 0, rstd_dev);
    if (x_tensor == nullptr || gamma_tensor == nullptr || y_tensor == nullptr ||
        rstd_tensor == nullptr) {
        fail("aclCreateTensor failed");
    }

    const double epsilon = 1e-5;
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

    // FP64 host reference for the task formula x/sqrt(mean(x*x)+1e-5).
    double max_abs_y = 0.0;
    double max_abs_rstd = 0.0;
    for (uint64_t r = 0; r < rows; ++r) {
        double acc = 0.0;
        for (uint64_t c = 0; c < cols; ++c) {
            const double v = x[static_cast<size_t>(r * cols + c)];
            acc += v * v;
        }
        const double rstd_ref = 1.0 / std::sqrt(acc / static_cast<double>(cols) + epsilon);
        double diff = std::fabs(static_cast<double>(rstd[static_cast<size_t>(r)]) - rstd_ref);
        if (diff > max_abs_rstd) {
            max_abs_rstd = diff;
        }
        for (uint64_t c = 0; c < cols; ++c) {
            const size_t idx = static_cast<size_t>(r * cols + c);
            const double ref = static_cast<double>(x[idx]) * rstd_ref;
            diff = std::fabs(static_cast<double>(y[idx]) - ref);
            if (diff > max_abs_y) {
                max_abs_y = diff;
            }
        }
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
                max_abs_y, max_abs_rstd);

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
