// Absolute timing collection for the official aclnnRmsNorm prototype
// (Issue #50). INDEPENDENT binary: the single-shot rmsnorm_official path and
// the A/B/A rmsnorm_retest path are untouched. This round is compile/link and
// host regression only; device execution awaits review. ABSOLUTE times only:
// no comparison against any single-output implementation, no speedup ratio.
//
// Fixed protocol: official full dual output y+rstd, unit gamma, rows x cols
// FP32 input. A and B are the verified FP32 inputs from the retest protocol;
// the timing input is A, and the input is SWAPPED for the post-timing
// verification round (A verified before any timing, B verified after) so a
// cached or stale result can never be published. Every timed iteration is
// followed by a full FP64 host verification against the ACTUAL FP32 input
// (host_verify.h, fixed contract tolerance, finiteness first). All group
// records are BUFFERED in memory and published to stdout only after the
// post-timing swap verification passes: a failed post-verification leaves
// ZERO valid samples on stdout (non-zero exit).
//
// Executor lifecycle (verified against the official Ascend aclnn
// documentation, CANN 8.5.0 semantics): for a NON-repeatable executor the
// framework automatically creates it in aclnnRmsNormGetWorkspaceSize and
// automatically releases it inside the second-phase aclnnRmsNorm call —
// "无需手动调用本接口释放" (aclDestroyAclOpExecutor). Manual destruction is
// required ONLY for a repeatable executor (aclSetAclOpExecutorRepeatable),
// which this tool does NOT use. Therefore this tool NEVER calls
// aclDestroyAclOpExecutor: doing so on the auto-released non-repeatable
// executor would be a double free. Each iteration is a complete honest
// full-interface round: prepare (auto-create) -> launch (auto-release) ->
// synchronize.
//
// Timing boundaries (both clocks declared per phase, all values in µs):
//   prep_us            host steady_clock around GetWorkspaceSize only
//   workspace_alloc_us host steady_clock around workspace (re)allocation,
//                      0.0 when no allocation was needed; reallocs counted
//   event_record_us    host steady_clock around the two aclrtRecordEvent
//                      calls — the declared overhead of inserting the event
//                      pair into the stream
//   invoke_wall_us     host steady_clock around the async aclnnRmsNorm call:
//                      submission ONLY, explicitly NOT the kernel or sync
//                      latency
//   invoke_event_us    device time: events recorded on the SAME stream
//                      immediately before/after aclnnRmsNorm, elapsed
//                      queried after synchronize (ms * 1000)
//   sync_us            host steady_clock around aclrtSynchronizeStream
//   round_wall_us      CONTINUOUS host wall clock from just before the
//                      invocation to right after the synchronization
//                      completes — the full submit-to-done window, so the
//                      async submission is never mistaken for sync latency
//   copy_out_us        host steady_clock around the D2H copies of y+rstd
// Warmup iterations (fixed count per group) run the identical pipeline and
// are recorded separately; they are never mixed into the timed samples.
//
// Usage: rmsnorm_timing INPUT_A.bin INPUT_B.bin ROWS COLS [GROUPS=5 ITERS=30 OUT_DIR]
// KM_DEVICE (required) selects the explicitly assigned card.
// Each buffered group record is one JSON line with the RAW per-iteration
// sample arrays, the counts, the units, the device id, the SoC name and the
// ACL version; the batch is released to stdout only after the post-timing
// swapped-input verification passes.

#include "host_verify.h"

#include "aclnnop/aclnn_rms_norm.h"

#include <acl/acl_base.h>
#include <acl/acl_base_rt.h>
#include <acl/acl_rt.h>

#include <chrono>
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

double now_us() {
    return std::chrono::duration<double, std::micro>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

void append_samples(std::string *out, const char *name, const std::vector<double> &v,
                    bool last = false) {
    *out += "\"";
    *out += name;
    *out += "\": [";
    char buf[64];
    for (size_t i = 0; i < v.size(); ++i) {
        std::snprintf(buf, sizeof(buf), "%s%.3f", i ? ", " : "", v[i]);
        *out += buf;
    }
    *out += "]";
    if (!last) {
        *out += ", ";
    }
}

bool samples_valid(const std::vector<double> &v) {
    for (const double s : v) {
        if (!std::isfinite(s) || s < 0.0) {
            return false;
        }
    }
    return true;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 5 || argc > 8) {
        std::fprintf(stderr,
                     "usage: %s INPUT_A.bin INPUT_B.bin ROWS COLS [GROUPS=5 ITERS=30 OUT_DIR]\n",
                     argc > 0 ? argv[0] : "rmsnorm_timing");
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
    long long groups_ll = 5;
    long long iters_ll = 30;
    if (argc >= 6 && !official_baseline::parse_positive_count(argv[5], &groups_ll)) {
        fail("groups must be a positive plain decimal integer");
    }
    if (argc >= 7 && !official_baseline::parse_positive_count(argv[6], &iters_ll)) {
        fail("iters must be a positive plain decimal integer");
    }
    int32_t device_id = 0;
    if (!official_baseline::parse_device_id(std::getenv("KM_DEVICE"), &device_id)) {
        fail("KM_DEVICE must be a plain decimal card id when set");
    }
    if (rows_ll > (1LL << 31) || cols_ll > (1LL << 31) || groups_ll > 1000000 ||
        iters_ll > 1000000 ||
        static_cast<unsigned long long>(rows_ll) * static_cast<unsigned long long>(cols_ll) >
            (1ULL << 32)) {
        fail("shape or counts too large for this prototype");
    }
    const uint64_t rows = static_cast<uint64_t>(rows_ll);
    const uint64_t cols = static_cast<uint64_t>(cols_ll);
    const size_t groups = static_cast<size_t>(groups_ll);
    const size_t iters = static_cast<size_t>(iters_ll);
    const size_t warmup = 3;  // fixed warmup iterations per group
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
             "reference before any device work");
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
    aclrtEvent event_start = nullptr;
    aclrtEvent event_end = nullptr;
    if (aclrtCreateEvent(&event_start) != ACL_SUCCESS ||
        aclrtCreateEvent(&event_end) != ACL_SUCCESS) {
        fail("aclrtCreateEvent failed");
    }
    int32_t acl_maj = 0, acl_min = 0, acl_pat = 0;
    if (aclrtGetVersion(&acl_maj, &acl_min, &acl_pat) != ACL_SUCCESS) {
        fail("aclrtGetVersion failed");
    }
    const char *soc_name = aclrtGetSocName();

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

    const std::vector<float> gamma(static_cast<size_t>(cols), 1.0f);
    if (aclrtMemcpy(gamma_dev, cols * sizeof(float), gamma.data(), cols * sizeof(float),
                    ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
        fail("aclrtMemcpy gamma host to device failed");
    }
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
    void *workspace = nullptr;
    uint64_t workspace_allocated = 0;

    // One full verified round: sentinels over both outputs, fresh executor,
    // launch, sync, copy back, FP64 verify. The non-repeatable executor is
    // auto-released inside the launch call per the Ascend aclnn lifecycle
    // (this tool never destroys it manually). Reused before the timing
    // (input A) and after the timing (input B, the swap check).
    const auto verified_round = [&](const float *x_host, const char *stage) -> int {
        if (aclrtMemcpy(x_dev, n * sizeof(float), x_host, n * sizeof(float),
                        ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS ||
            aclrtMemcpy(y_dev, n * sizeof(float), sentinel_y.data(), n * sizeof(float),
                        ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS ||
            aclrtMemcpy(rstd_dev, rows * sizeof(float), sentinel_r.data(),
                        rows * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
            fail("aclrtMemcpy host to device failed");
        }
        uint64_t ws_size = 0;
        aclOpExecutor *exec = nullptr;
        if (aclnnRmsNormGetWorkspaceSize(x_tensor, gamma_tensor, epsilon, y_tensor,
                                         rstd_tensor, &ws_size, &exec) != 0) {
            return 1;
        }
        if (ws_size > workspace_allocated) {
            if (workspace != nullptr) {
                aclrtFree(workspace);
            }
            if (aclrtMalloc(&workspace, ws_size, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
                fail("aclrtMalloc workspace failed");
            }
            workspace_allocated = ws_size;
        }
        if (aclnnRmsNorm(workspace, ws_size, exec, stream) != 0) {
            return 1;
        }
        if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) {
            return 1;
        }
        std::vector<float> y(static_cast<size_t>(n));
        std::vector<float> rstd(static_cast<size_t>(rows));
        if (aclrtMemcpy(y.data(), n * sizeof(float), y_dev, n * sizeof(float),
                        ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS ||
            aclrtMemcpy(rstd.data(), rows * sizeof(float), rstd_dev, rows * sizeof(float),
                        ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
            return 1;
        }
        const official_baseline::VerifyResult v = official_baseline::host_verify(
            x_host, y.data(), rstd.data(), static_cast<size_t>(rows),
            static_cast<size_t>(cols));
        if (!v.ok) {
            std::fprintf(stderr,
                         "verification failed at stage %s: non_finite=%llu "
                         "tolerance_failures=%llu max_abs_y=%.9g max_abs_rstd=%.9g\n",
                         stage, static_cast<unsigned long long>(v.non_finite),
                         static_cast<unsigned long long>(v.tolerance_failures),
                         v.max_abs_y, v.max_abs_rstd);
            return 1;
        }
        return 0;
    };

    if (verified_round(xa.data(), "pre-timing input A") != 0) {
        std::fprintf(stderr, "error: pre-timing verification with input A failed\n");
        return 1;
    }

    // Timed section. x holds A (rewritten by the pre-timing round). Group
    // records are buffered and only published after the post-timing swapped
    // verification passes, so a failed post-check leaves zero valid samples.
    if (aclrtMemcpy(x_dev, n * sizeof(float), xa.data(), n * sizeof(float),
                    ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS ||
        aclrtMemcpy(y_dev, n * sizeof(float), sentinel_y.data(), n * sizeof(float),
                    ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS ||
        aclrtMemcpy(rstd_dev, rows * sizeof(float), sentinel_r.data(),
                    rows * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
        fail("aclrtMemcpy timed setup failed");
    }

    std::vector<std::string> records;
    records.reserve(groups);
    for (size_t g = 0; g < groups; ++g) {
        std::vector<double> prep(warmup + iters, 0.0);
        std::vector<double> ws_alloc(warmup + iters, 0.0);
        std::vector<double> event_record(warmup + iters, 0.0);
        std::vector<double> invoke_wall(warmup + iters, 0.0);
        std::vector<double> invoke_event(warmup + iters, 0.0);
        std::vector<double> sync(warmup + iters, 0.0);
        std::vector<double> round_wall(warmup + iters, 0.0);
        std::vector<double> copy_out(warmup + iters, 0.0);
        // Warmup runs the identical pipeline first; its samples are kept in
        // the same arrays and SPLIT OFF into warmup_* before reporting.
        size_t reallocs = 0;
        std::vector<float> y(static_cast<size_t>(n));
        std::vector<float> rstd(static_cast<size_t>(rows));
        for (size_t it = 0; it < warmup + iters; ++it) {
            double t0 = now_us();
            uint64_t ws_size = 0;
            aclOpExecutor *exec = nullptr;
            if (aclnnRmsNormGetWorkspaceSize(x_tensor, gamma_tensor, epsilon, y_tensor,
                                             rstd_tensor, &ws_size, &exec) != 0) {
                std::fprintf(stderr, "error: group %zu iter %zu: prepare failed\n", g, it);
                return 1;
            }
            prep[it] = now_us() - t0;
            if (ws_size > workspace_allocated) {
                t0 = now_us();
                if (workspace != nullptr) {
                    aclrtFree(workspace);
                }
                if (aclrtMalloc(&workspace, ws_size, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
                    fail("aclrtMalloc workspace failed");
                }
                workspace_allocated = ws_size;
                ws_alloc[it] = now_us() - t0;
                ++reallocs;
            }
            // round_wall covers the CONTINUOUS window from just before the
            // start event is inserted to right after the synchronization
            // completes; invoke_wall below is the async submission only.
            const double round_t0 = now_us();
            t0 = now_us();
            if (aclrtRecordEvent(event_start, stream) != ACL_SUCCESS) {
                fail("aclrtRecordEvent start failed");
            }
            const double rec_start_us = now_us() - t0;
            t0 = now_us();
            if (aclnnRmsNorm(workspace, ws_size, exec, stream) != 0) {
                std::fprintf(stderr, "error: group %zu iter %zu: execute failed\n", g, it);
                return 1;
            }
            invoke_wall[it] = now_us() - t0;
            t0 = now_us();
            if (aclrtRecordEvent(event_end, stream) != ACL_SUCCESS) {
                fail("aclrtRecordEvent end failed");
            }
            event_record[it] = rec_start_us + (now_us() - t0);
            t0 = now_us();
            if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) {
                std::fprintf(stderr, "error: group %zu iter %zu: synchronize failed\n", g, it);
                return 1;
            }
            sync[it] = now_us() - t0;
            round_wall[it] = now_us() - round_t0;
            float event_ms = 0.0f;
            if (aclrtEventElapsedTime(&event_ms, event_start, event_end) != ACL_SUCCESS) {
                fail("aclrtEventElapsedTime failed");
            }
            invoke_event[it] = static_cast<double>(event_ms) * 1000.0;
            t0 = now_us();
            if (aclrtMemcpy(y.data(), n * sizeof(float), y_dev, n * sizeof(float),
                            ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS ||
                aclrtMemcpy(rstd.data(), rows * sizeof(float), rstd_dev, rows * sizeof(float),
                            ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
                std::fprintf(stderr, "error: group %zu iter %zu: copy back failed\n", g, it);
                return 1;
            }
            copy_out[it] = now_us() - t0;
            // Every timed iteration is verified; a failure forbids publishing
            // ANY valid sample of this run.
            const official_baseline::VerifyResult v = official_baseline::host_verify(
                xa.data(), y.data(), rstd.data(), static_cast<size_t>(rows),
                static_cast<size_t>(cols));
            if (!v.ok) {
                std::fprintf(stderr,
                             "verification failed: group %zu iter %zu: non_finite=%llu "
                             "tolerance_failures=%llu max_abs_y=%.9g max_abs_rstd=%.9g; "
                             "no valid samples published\n",
                             g, it, static_cast<unsigned long long>(v.non_finite),
                             static_cast<unsigned long long>(v.tolerance_failures),
                             v.max_abs_y, v.max_abs_rstd);
                return 1;
            }
        }
        const bool ok = samples_valid(prep) && samples_valid(ws_alloc) &&
                        samples_valid(event_record) && samples_valid(invoke_wall) &&
                        samples_valid(invoke_event) && samples_valid(sync) &&
                        samples_valid(round_wall) && samples_valid(copy_out);
        if (!ok) {
            std::fprintf(stderr, "error: group %zu contains a non-finite or negative "
                                 "sample; no valid samples published\n",
                         g);
            return 1;
        }
        auto split = [](const std::vector<double> &src, size_t from) {
            return std::vector<double>(src.begin() + static_cast<long>(from), src.end());
        };
        std::vector<double> w_prep = split(prep, warmup);
        std::vector<double> w_ws = split(ws_alloc, warmup);
        std::vector<double> w_ev = split(event_record, warmup);
        std::vector<double> w_wall = split(invoke_wall, warmup);
        std::vector<double> w_event = split(invoke_event, warmup);
        std::vector<double> w_sync = split(sync, warmup);
        std::vector<double> w_round = split(round_wall, warmup);
        std::vector<double> w_copy = split(copy_out, warmup);
        std::string out = "{\"group\": ";
        char head[768];
        std::snprintf(head, sizeof(head),
                      "%zu, \"input\": \"A\", \"rows\": %llu, \"cols\": %llu, "
                      "\"warmup_iters\": %zu, \"iters\": %zu, \"units\": \"us\", "
                      "\"device\": %d, \"soc\": \"%s\", \"acl_version\": \"%d.%d.%d\", "
                      "\"workspace_reallocs\": %zu, \"timing_boundaries\": "
                      "\"prep=GetWorkspaceSize (executor auto-created; auto-released "
                      "inside aclnnRmsNorm per Ascend aclnn lifecycle, never destroyed "
                      "manually); workspace_alloc=grow only; event_record=event pair "
                      "insertion overhead; invoke_wall=async submission only, NOT sync "
                      "latency; invoke_event=same-stream device events around the "
                      "launch; sync=SynchronizeStream; round_wall=continuous submit "
                      "through synchronization complete; copy_out=D2H y+rstd\", ",
                      g, static_cast<unsigned long long>(rows),
                      static_cast<unsigned long long>(cols), warmup, iters,
                      static_cast<int>(device_id),
                      soc_name != nullptr ? soc_name : "", static_cast<int>(acl_maj),
                      static_cast<int>(acl_min), static_cast<int>(acl_pat), reallocs);
        out += head;
        append_samples(&out, "warmup_prep_us",
                       std::vector<double>(prep.begin(), prep.begin() + static_cast<long>(warmup)));
        append_samples(&out, "warmup_event_record_us",
                       std::vector<double>(event_record.begin(),
                                           event_record.begin() + static_cast<long>(warmup)));
        append_samples(&out, "warmup_invoke_event_us",
                       std::vector<double>(invoke_event.begin(),
                                           invoke_event.begin() + static_cast<long>(warmup)));
        append_samples(&out, "prep_us", w_prep);
        append_samples(&out, "workspace_alloc_us", w_ws);
        append_samples(&out, "event_record_us", w_ev);
        append_samples(&out, "invoke_wall_us", w_wall);
        append_samples(&out, "invoke_event_us", w_event);
        append_samples(&out, "sync_us", w_sync);
        append_samples(&out, "round_wall_us", w_round);
        append_samples(&out, "copy_out_us", w_copy, /*last=*/true);
        out += "}\n";
        records.push_back(out);
        if (argc >= 8) {
            char path[4096];
            if (std::snprintf(path, sizeof(path), "%s/y_group%zu.bin", argv[7], g) >=
                static_cast<int>(sizeof(path))) {
                fail("output path too long");
            }
            std::FILE *o = std::fopen(path, "wb");
            if (o == nullptr || std::fwrite(y.data(), sizeof(float), y.size(), o) != y.size()) {
                fail("cannot write y_group output");
            }
            std::fclose(o);
            if (std::snprintf(path, sizeof(path), "%s/rstd_group%zu.bin", argv[7], g) >=
                static_cast<int>(sizeof(path))) {
                fail("output path too long");
            }
            o = std::fopen(path, "wb");
            if (o == nullptr ||
                std::fwrite(rstd.data(), sizeof(float), rstd.size(), o) != rstd.size()) {
                fail("cannot write rstd_group output");
            }
            std::fclose(o);
        }
    }

    // Post-timing swap check: same buffers and x rewritten to input B; the
    // result must verify against B's FP64 reference. The buffered records
    // are published ONLY after this passes: a failed post-check leaves zero
    // valid samples on stdout and a non-zero exit.
    if (verified_round(xb.data(), "post-timing swapped input B") != 0) {
        std::fprintf(stderr,
                     "error: post-timing verification with swapped input B failed; "
                     "%zu buffered group records discarded, zero valid samples published\n",
                     records.size());
        return 1;
    }
    for (const std::string &r : records) {
        std::fputs(r.c_str(), stdout);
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
    aclrtDestroyEvent(event_start);
    aclrtDestroyEvent(event_end);
    aclrtDestroyStream(stream);
    (void)aclrtResetDevice(device_id);
    (void)aclFinalize();
    return 0;
}
