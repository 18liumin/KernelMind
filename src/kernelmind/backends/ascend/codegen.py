from kernelmind.agents.plans import BINARY, validate
from kernelmind.tasks import spec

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
# lower to the vcadd vector-reduction instruction on Ascend910B
# (asc/impl/basic_api/dav_c220/kernel_operator_vec_reduce_impl.h). The int32_t
# "mask count" overload is a bit-mask on 910B with shift UB for counts > 128
# (asc/impl/basic_api/utils/kernel_utils_struct_param.h), so the explicit
# uint64_t mask[2] overload is used with 128 fp32 elements per repeat:
#   mask[0] = low 64 element bits, mask[1] = high 64 element bits,
#   repeatTime = ceil(n / 128), srcRepStride unit = 32B (=8 fp32) -> 16,
#   dstRepStride unit = 4B (one float per repeat), dst and src must not overlap.
VECTOR_MEAN = """const int32_t krep{i} = (int32_t)((n + 127) / 128);
        const uint64_t kmask{i}[2] = {{~0ULL, n >= 128 ? ~0ULL : 0ULL}};
        WholeReduceSum({dst}, {a}, kmask{i}, krep{i}, 1, 1, 16);
        float s{i} = 0.0f;
        for (int32_t q = 0; q < krep{i}; ++q) {{
            s{i} += {dst}.GetValue(q);
        }}
        Duplicate({dst}, s{i}/float(int(n)), n);"""


def generate(name, plan, blocks=1, layout="stride", reduction="kahan", skip_y=False):
    validate(name, plan)
    if type(blocks) is not int or blocks not in (1, 2, 4, 8) or layout not in ("stride", "range"):
        raise ValueError("unsupported block schedule")
    if type(skip_y) is not bool or (skip_y and spec(name).binary):
        raise ValueError("invalid reduction or input layout")
    if reduction == "vector":
        if any(i[0] in ("sum", "max") for i in plan):
            raise ValueError("vector reduction only supports mean (Issue #29, rmsnorm)")
    elif reduction not in ("kahan", "plain"):
        raise ValueError("invalid reduction or input layout")
    loop = (
        "for(uint32_t r=core; r<rows; r+=KM_BLOCKS)"
        if layout == "stride"
        else "for(uint32_t r=rows*core/KM_BLOCKS; r<rows*(core+1)/KM_BLOCKS; ++r)"
    )
    header = HEADER.replace("SLOTS", str(len(plan) + 2)).replace("ROW_LOOP", loop)
    if skip_y:
        header = header.replace("DataCopy(y, gy[r*n], n);", "")
    if reduction == "vector":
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
        elif op == "mean" and reduction == "vector":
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
