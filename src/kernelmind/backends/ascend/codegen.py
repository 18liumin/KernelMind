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


def generate(name, plan, blocks=1, layout="stride", reduction="kahan", skip_y=False):
    validate(name, plan)
    if type(blocks) is not int or blocks not in (1, 2, 4, 8) or layout not in ("stride", "range"):
        raise ValueError("unsupported block schedule")
    if (
        reduction not in ("kahan", "plain")
        or type(skip_y) is not bool
        or (skip_y and spec(name).binary)
    ):
        raise ValueError("invalid reduction or input layout")
    loop = (
        "for(uint32_t r=core; r<rows; r+=KM_BLOCKS)"
        if layout == "stride"
        else "for(uint32_t r=rows*core/KM_BLOCKS; r<rows*(core+1)/KM_BLOCKS; ++r)"
    )
    header = HEADER.replace("SLOTS", str(len(plan) + 2)).replace("ROW_LOOP", loop)
    if skip_y:
        header = header.replace("DataCopy(y, gy[r*n], n);", "")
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
