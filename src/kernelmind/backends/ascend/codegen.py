from kernelmind.agents.plans import BINARY, validate
from kernelmind.tasks import REGISTRY, spec

HEADER = r"""
#ifdef KM_CPU
#include "shim.h"
#else
#include "kernel_operator.h"
#endif
using namespace AscendC;
extern "C" __global__ __aicore__ void km_op(GM_ADDR xptr, GM_ADDR yptr, GM_ADDR zptr,
                                            uint32_t rows, uint32_t n) {
    GlobalTensor<float> gx, gy, gz;
    gx.SetGlobalBuffer((__gm__ float*)xptr, rows*n);
    gy.SetGlobalBuffer((__gm__ float*)yptr, rows*n);
    gz.SetGlobalBuffer((__gm__ float*)zptr, rows*n);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, SLOTS * n * sizeof(float));
    auto mem = buf.Get<float>();
    auto x = mem[0];
    auto y = mem[n];
#ifdef KM_CPU
    for (uint32_t core=0; core<KM_BLOCKS; ++core) {
#else
    {
    uint32_t core = GetBlockIdx();
#endif
    ROW_LOOP {
        DataCopy(x, gx[r*n], n);
        DataCopy(y, gy[r*n], n);
        PipeBarrier<PIPE_ALL>();
"""
FOOTER = """
        DataCopy(gz[r*n], RESULT, n);
        PipeBarrier<PIPE_ALL>();
    }
    }
}
#ifndef KM_CPU
extern "C" void km_launch(void* stream, uint8_t* x, uint8_t* y, uint8_t* z,
                          uint32_t rows, uint32_t n) {
    km_op<<<KM_BLOCKS, nullptr, stream>>>(x,y,z,rows,n);
}
#endif
"""

WIDTH_GUARD = """    // experimental vector reduction supports the four audited widths only
    if (n != 64 && n != 128 && n != 256 && n != 512) return;"""

# WholeReduceSum (CANN 8.5.0 asc/include/basic_api/kernel_operator_vec_reduce_intf.h)
# lowers to the vcadd vector-reduction instruction on Ascend910B
# (asc/impl/basic_api/dav_c220/kernel_operator_vec_reduce_impl.h). The int32_t
# "mask count" overload is a bit-mask on 910B with shift UB for counts > 128
# (asc/impl/basic_api/utils/kernel_utils_struct_param.h), so the explicit
# uint64_t mask[2] overload is used. vcadd reduces at most 64 fp32 elements
# per repeat (CANN built-in ops: norm_common/reduce_common.h
# ELEM_PER_REP_FP32 = 64), therefore:
#   mask[0] = all 64 low element bits, mask[1] = 0 (no valid fp32 element bits
#   above 64; a set high word does NOT extend an fp32 reduction),
#   repeatTime = n / 64 (n in {64,128,256,512} -> 1..8, within the 0..255 range
#   check in kernel_operator_vec_reduce_intf_impl.h),
#   srcRepStride unit = 32B -> 8 (8 blocks of 32B = 64 fp32 per repeat),
#   srcBlkStride = 1, dstRepStride unit = 4B -> 1 (one float per repeat),
#   dst and src must not overlap (dst reuses the mean slot).
# vcadd retires on PIPE_V while the scalar combine reads dst via GetValue, so a
# V->S event sync (set_flag/wait_flag with an event from
# GetTPipePtr()->FetchEventID(HardEvent::V_S), the same pattern CANN's built-in
# reduce_common.h uses before src_local.GetValue(0)) is emitted before the
# first scalar read. The per-op PipeBarrier<PIPE_ALL> emitted after every op
# below covers the later in-place reuse of the dst slot by Duplicate.
VECTOR_MEAN = """const int32_t krep{i} = (int32_t)(n / 64);
        const uint64_t kmask{i}[2] = {{~0ULL, 0ULL}};
        WholeReduceSum({dst}, {a}, kmask{i}, krep{i}, 1, 1, 8);
        event_t kev{i} = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        set_flag(PIPE_V, PIPE_S, kev{i});
        wait_flag(PIPE_V, PIPE_S, kev{i});
        float s{i} = 0.0f;
        for (int32_t q = 0; q < krep{i}; ++q) {{
            s{i} += {dst}.GetValue(q);
        }}
        Duplicate({dst}, s{i}/float(int(n)), n);"""


# agreed experimental schedule from Issue #29 / PR #30 review
VECTOR_SCHEDULE = (4, "stride", False)


def generate_vector_experiment(blocks=4, layout="stride", skip_y=False):
    """Experimental WholeReduceSum mean candidate (Issue #29, PR #30 review).

    The *only* entry point that can produce a vector-reduction kernel: fixed to
    the rmsnorm baseline plan (no external plan is accepted) and to the agreed
    schedule blocks=4/stride/skip_y=False. The vector mode of the private
    emitter (_emit) is a boolean that only this function passes, so no
    reduction string value -- and no schedule loaded from JSON via replay,
    search, submit or evaluation -- can reach it (second PR #30 review).
    """
    name = "rmsnorm"
    if (blocks, layout, skip_y) != VECTOR_SCHEDULE:
        raise ValueError(
            "vector experiment is fixed to the agreed schedule blocks=4/stride/skip_y=False"
        )
    plan = REGISTRY[name].baseline
    return _emit(name, plan, blocks, layout, None, skip_y, vector=True)


def generate(name, plan, blocks=1, layout="stride", reduction="kahan", skip_y=False):
    """Reduction accepts only "kahan"/"plain".

    The experimental vector candidate deliberately has NO reduction-string
    spelling: every string (including "vector" and "vector-experiment") is
    rejected here, and the vector mode of the private emitter is a boolean
    that only generate_vector_experiment passes.
    """
    return _emit(name, plan, blocks, layout, reduction, skip_y, vector=False)


def _emit(name, plan, blocks, layout, reduction, skip_y, vector):
    validate(name, plan)
    if type(blocks) is not int or blocks not in (1, 2, 4, 8) or layout not in ("stride", "range"):
        raise ValueError("unsupported block schedule")
    if type(skip_y) is not bool or (skip_y and spec(name).binary):
        raise ValueError("invalid reduction or input layout")
    if vector:
        # internal experimental path: reachable only via generate_vector_experiment,
        # which passes the private vector boolean (never a reduction string)
        if any(i[0] in ("sum", "max") for i in plan):
            raise ValueError("vector reduction only supports mean (Issue #29, rmsnorm)")
    elif reduction not in ("kahan", "plain"):
        if reduction == "vector":
            raise ValueError(
                'vector reduction is experiment-only; use codegen.generate_vector_experiment (Issue #29)'
            )
        raise ValueError("invalid reduction or input layout")
    loop = (
        "for(uint32_t r=core; r<rows; r+=KM_BLOCKS)"
        if layout == "stride"
        else "for(uint32_t r=rows*core/KM_BLOCKS; r<rows*(core+1)/KM_BLOCKS; ++r)"
    )
    header = HEADER.replace("SLOTS", str(len(plan) + 2)).replace("ROW_LOOP", loop)
    if skip_y:
        header = header.replace("DataCopy(y, gy[r*n], n);", "")
    if vector:
        header = header.replace("auto y = mem[n];", "auto y = mem[n];\n" + WIDTH_GUARD)
    lines = [f"#define KM_BLOCKS {blocks}\n" + header]
    for i, (op, *refs) in enumerate(plan):
        dst = "v%d" % i
        args = ["v%d" % a if type(a) is int else a for a in refs]
        a = args[0]
        lines.append(f"auto {dst} = mem[{i + 2}*n];")
        if op in BINARY:
            code = f"{BINARY[op]}({dst}, {a}, {args[1]}, n);"
        elif op in ("exp", "sqrt"):
            code = f"{op.title()}({dst}, {a}, n);"
        elif op in ("neg", "plus1", "eps"):
            fn, k = {"neg": ("Muls", "-1.0f"), "plus1": ("Adds", "1.0f"), "eps": ("Adds", "1e-5f")}[
                op
            ]
            code = f"{fn}({dst}, {a}, {k}, n);"
        elif op == "mean" and vector:
            code = VECTOR_MEAN.format(i=i, dst=dst, a=a)
        else:
            acc = f"s{i}"
            init = f"{a}.GetValue(0)" if op == "max" else "0.0f"
            update = (
                f"{acc} = {acc} > t ? {acc} : t;"
                if op == "max"
                else f"float adj = t - corr{i}; float total = {acc} + adj; "
                f"corr{i} = (total - {acc}) - adj; {acc} = total;"
            )
            if reduction == "plain" and op != "max":
                update = f"{acc} += t;"
            val = acc + "/float(int(n))" if op == "mean" else acc
            code = f"""float {acc} = {init}; float corr{i} = 0.0f;
        for (uint32_t j=0; j<n; ++j) {{
            float t = {a}.GetValue(j);
            {update}
        }}
        Duplicate({dst}, {val}, n);"""
        lines.extend([code, "PipeBarrier<PIPE_ALL>();"])
    return lines[0] + "        " + "\n        ".join(lines[1:]) + FOOTER.replace("RESULT", dst)
