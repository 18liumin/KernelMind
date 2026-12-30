// Same-buffer A/B/A retest mode for the official aclnnRmsNorm prototype
// (Issue #46). Companion to rmsnorm_official, whose single-shot path is kept
// unchanged: one process, one stream, one set of x/gamma/y/rstd device buffers
// reused across the rounds A -> B -> A. Each round rewrites x from the
// round's input, overwrites BOTH outputs with a non-finite sentinel, prepares
// a fresh aclnn executor as the interface requires
// (aclnnRmsNormGetWorkspaceSize every round), launches, synchronizes, and
// verifies both outputs against an FP64 reference of the ACTUAL FP32 input
// with the fixed contract tolerance (host_verify.h). Any failure stops
// immediately, reporting the round number and desensitized error counts. A
// and B must be distinguishable in BOTH references up front; negation-only
// (identical rstd), scale-only (near-identical y) and identical inputs are
// rejected before any device work.
//
// Usage: rmsnorm_retest INPUT_A.bin INPUT_B.bin ROWS COLS [OUT_DIR]
// Both inputs: exactly ROWS*COLS little-endian float32, row-major. OUT_DIR, if
// given, receives y_round{0,1,2}.bin and rstd_round{0,1,2}.bin, one pair per
// round. KM_DEVICE (required) must be a plain decimal card id, same strict
// parsing as the single-shot prototype.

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
    if (argc < 5) {
        std::fprintf(stderr, "usage: %s INPUT_A.bin INPUT_B.bin ROWS COLS [OUT_DIR]\n",
                     argc > 0 ? argv[0] : "rmsnorm_retest");
        return 2;
    }
    const char *input_a_path = argv[1];
    const char *input_b_path = argv[2];
    long long rows_ll = 0;
    long long cols_ll = 0;
    if (!official_baseline::parse_positive_count(argv[3], &rows_ll) ||
        !official_baseline::parse_positive_count(argv[4], &cols_ll)) {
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

    const auto read_input = [&](const char *path, std::vector<float> *out) {
        std::FILE *in = std::fopen(path, "rb");
        if (in == nullptr) {
            fail("cannot open input file");
        }
        out->assign(static_cast<size_t>(n), 0.0f);
        if (std::fread(out->data(), sizeof(float), static_cast<size_t>(n), in) != n) {
            std::fclose(in);
            fail("input file is shorter than rows*cols floats");
        }
        if (std::fgetc(in) != EOF) {
            std::fclose(in);
            fail("input file is longer than rows*cols floats");
        }
        std::fclose(in);
        for (const float v : *out) {
            if (!std::isfinite(v)) {
                fail("input contains non-finite values");
            }
        }
    };

    std::vector<float> xa;
    std::vector<float> xb;
    read_input(input_a_path, &xa);
    read_input(input_b_path, &xb);
    if (!official_baseline::inputs_distinguishable(xa.data(), xb.data(),
                                                   static_cast<size_t>(rows),
                                                   static_cast<size_t>(cols))) {
        fail("A and B must be distinguishable in both the y and the rstd "
             "reference; negation-only, scale-only and identical inputs are "
             "rejected before any device work");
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

    // One set of device buffers reused by every round (Issue #46 protocol).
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
    const std::vector<float> gamma(static_cast<size_t>(cols), 1.0f);
    if (aclrtMemcpy(gamma_dev, cols * sizeof(float), gamma.data(), cols * sizeof(float),
                    ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
        fail("aclrtMemcpy gamma host to device failed");
    }
    // Non-finite sentinels copied over BOTH outputs at the start of every
    // round: an output the kernel did not rewrite can never pass the
    // finiteness-first host verification.
    const std::vector<float> sentinel_y(static_cast<size_t>(n),
                                        official_baseline::output_sentinel());
    const std::vector<float> sentinel_r(static_cast<size_t>(rows),
                                        official_baseline::output_sentinel());

    const std::vector<int64_t> x_dims{static_cast<int64_t>(rows), static_cast<int64_t>(cols)};
    const std::vector<int64_t> x_strides{static_cast<int64_t>(cols), 1};
    const std::vector<int64_t> gamma_dims{static_cast<int64_t>(cols)};
    const std::vector<int64_t> gamma_strides{1};
    const std::vector<int64_t> rstd_dims{static_cast<int64_t>(rows)};
    const std::vector<int64_t> rstd_strides{1};

    // aclCreateTensor(viewDims, viewDimsNum, dataType, stride, offset,
    // format, storageDims, storageDimsNum, data); storageDims is the full
    // contiguous row-major storage shape, as in the single-shot prototype.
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
    // A -> B -> A over the SAME buffers; x is rewritten and both outputs are
    // sentinel-overwritten every round, and the executor is re-prepared every
    // round per the interface (GetWorkspaceSize produces a fresh executor).
    const float *round_inputs[3] = {xa.data(), xb.data(), xa.data()};
    const char *round_names[3] = {"A", "B", "A"};
    void *workspace = nullptr;
    uint64_t workspace_allocated = 0;
    for (int round = 0; round < 3; ++round) {
        const float *x_round = round_inputs[round];
        if (aclrtMemcpy(x_dev, n * sizeof(float), x_round, n * sizeof(float),
                        ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS ||
            aclrtMemcpy(y_dev, n * sizeof(float), sentinel_y.data(), n * sizeof(float),
                        ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS ||
            aclrtMemcpy(rstd_dev, rows * sizeof(float), sentinel_r.data(),
                        rows * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
            fail("aclrtMemcpy host to device failed");
        }
        uint64_t workspace_size = 0;
        aclOpExecutor *executor = nullptr;
        aclnnStatus status = aclnnRmsNormGetWorkspaceSize(
            x_tensor, gamma_tensor, epsilon, y_tensor, rstd_tensor, &workspace_size, &executor);
        if (status != 0) {  // aclnnStatus OK is 0
            std::fprintf(stderr, "error: round %d (%s): workspace size segment failed\n",
                         round, round_names[round]);
            return 1;
        }
        if (workspace_size > workspace_allocated) {
            if (workspace != nullptr) {
                aclrtFree(workspace);
            }
            if (aclrtMalloc(&workspace, workspace_size, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
                fail("aclrtMalloc workspace failed");
            }
            workspace_allocated = workspace_size;
        }
        status = aclnnRmsNorm(workspace, workspace_size, executor, stream);
        if (status != 0) {
            std::fprintf(stderr, "error: round %d (%s): execute segment failed\n",
                         round, round_names[round]);
            return 1;
        }
        if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) {
            std::fprintf(stderr, "error: round %d (%s): synchronize failed\n",
                         round, round_names[round]);
            return 1;
        }
        std::vector<float> y(static_cast<size_t>(n));
        std::vector<float> rstd(static_cast<size_t>(rows));
        if (aclrtMemcpy(y.data(), n * sizeof(float), y_dev, n * sizeof(float),
                        ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS ||
            aclrtMemcpy(rstd.data(), rows * sizeof(float), rstd_dev, rows * sizeof(float),
                        ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
            std::fprintf(stderr, "error: round %d (%s): copy back failed\n",
                         round, round_names[round]);
            return 1;
        }
        const official_baseline::VerifyResult v = official_baseline::host_verify(
            x_round, y.data(), rstd.data(), static_cast<size_t>(rows),
            static_cast<size_t>(cols));
        if (!v.ok) {
            std::fprintf(stderr,
                         "verification failed in round %d (%s): non_finite=%llu "
                         "tolerance_failures=%llu max_abs_y=%.9g max_abs_rstd=%.9g\n",
                         round, round_names[round],
                         static_cast<unsigned long long>(v.non_finite),
                         static_cast<unsigned long long>(v.tolerance_failures),
                         v.max_abs_y, v.max_abs_rstd);
            return 1;
        }
        std::printf("{\"round\": %d, \"input\": \"%s\", \"max_abs_y\": %.9g, "
                    "\"max_abs_rstd\": %.9g}\n",
                    round, round_names[round], v.max_abs_y, v.max_abs_rstd);
        if (argc >= 6) {
            char path[4096];
            if (std::snprintf(path, sizeof(path), "%s/y_round%d.bin", argv[5], round) >=
                static_cast<int>(sizeof(path))) {
                fail("output path too long");
            }
            std::FILE *out = std::fopen(path, "wb");
            if (out == nullptr || std::fwrite(y.data(), sizeof(float), y.size(), out) != y.size()) {
                fail("cannot write y_round output");
            }
            std::fclose(out);
            if (std::snprintf(path, sizeof(path), "%s/rstd_round%d.bin", argv[5], round) >=
                static_cast<int>(sizeof(path))) {
                fail("output path too long");
            }
            out = std::fopen(path, "wb");
            if (out == nullptr ||
                std::fwrite(rstd.data(), sizeof(float), rstd.size(), out) != rstd.size()) {
                fail("cannot write rstd_round output");
            }
            std::fclose(out);
        }
    }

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
