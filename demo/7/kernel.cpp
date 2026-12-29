#define KM_BLOCKS 8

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
    pipe.InitBuffer(buf, 3 * n * sizeof(float));
    auto mem = buf.Get<float>();
    auto x = mem[0];
    auto y = mem[n];
#ifdef KM_CPU
    for (uint32_t core=0; core<KM_BLOCKS; ++core) {
#else
    {
    uint32_t core = GetBlockIdx();
#endif
    for(uint32_t r=rows*core/KM_BLOCKS; r<rows*(core+1)/KM_BLOCKS; ++r) {
        DataCopy(x, gx[r*n], n);
        DataCopy(y, gy[r*n], n);
        PipeBarrier<PIPE_ALL>();
        auto v0 = mem[2*n];
        float s0 = 0.0f; float corr0 = 0.0f;
        for (uint32_t j=0; j<n; ++j) {
            float t = x.GetValue(j);
            float adj = t - corr0; float total = s0 + adj; corr0 = (total - s0) - adj; s0 = total;
        }
        Duplicate(v0, s0, n);
        PipeBarrier<PIPE_ALL>();
        DataCopy(gz[r*n], v0, n);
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
