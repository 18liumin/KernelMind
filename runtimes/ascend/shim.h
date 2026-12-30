#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#define __global__
#define __aicore__
#define __gm__
#define GM_ADDR uint8_t *
namespace AscendC {
enum { PIPE_ALL, PIPE_V, PIPE_S };
using event_t = int;
enum class HardEvent { V_S };
struct PipePtrStub {
  int FetchEventID(HardEvent) { return 0; }
};
inline PipePtrStub *GetTPipePtr() {
  static PipePtrStub p;
  return &p;
}
inline void set_flag(int, int, int) {}
inline void wait_flag(int, int, int) {}
template <int> void PipeBarrier() {}
enum class QuePosition { VECCALC };
template <class T> struct Tensor {
  T *p;
  Tensor operator[](unsigned i) const { return {p + i}; }
  T GetValue(unsigned i) const { return p[i]; }
  void SetGlobalBuffer(T *a, unsigned) { p = a; }
};
template <class T> using GlobalTensor = Tensor<T>;
template <QuePosition> struct TBuf {
  std::vector<float> data;
  template <class T> Tensor<T> Get() { return {data.data()}; }
};
struct TPipe {
  template <class B> void InitBuffer(B &b, unsigned bytes) {
    b.data.resize(bytes / 4);
  }
};
using V = Tensor<float>;
void DataCopy(V z, V a, unsigned n) { std::copy_n(a.p, n, z.p); }
void Duplicate(V z, float k, unsigned n) { std::fill_n(z.p, n, k); }
#define BIN(fn, op)                                                            \
  void fn(V z, V a, V b, unsigned n) {                                         \
    for (unsigned i = 0; i < n; ++i)                                           \
      z.p[i] = a.p[i] op b.p[i];                                               \
  }
BIN(Add, +)
BIN(Sub, -)
BIN(Mul, *)
BIN(Div, /)
void Adds(V z, V a, float k, unsigned n) {
  for (unsigned i = 0; i < n; ++i)
    z.p[i] = a.p[i] + k;
}
void Muls(V z, V a, float k, unsigned n) {
  for (unsigned i = 0; i < n; ++i)
    z.p[i] = a.p[i] * k;
}
void Exp(V z, V a, unsigned n) {
  for (unsigned i = 0; i < n; ++i)
    z.p[i] = std::exp(a.p[i]);
}
void Sqrt(V z, V a, unsigned n) {
  for (unsigned i = 0; i < n; ++i)
    z.p[i] = std::sqrt(a.p[i]);
}
template <class T>
void WholeReduceSum(T z, T a, const std::uint64_t *mask, int rep, int, int,
                    int srcRepStride) {
  // mirrors vcadd on NPU for fp32: each repeat reduces only the elements
  // selected by the low 64 mask bits (mask[0]). The high word mask[1] has no
  // valid fp32 element bits (ELEM_PER_REP_FP32 = 64, CANN norm_common/
  // reduce_common.h) and is ignored -- summing both words would mask an
  // illegal >64-per-repeat call. srcRepStride unit is 32B (8 fp32).
  int per = 0;
  for (int b = 0; b < 64; ++b)
    per += (int)((mask[0] >> b) & 1ULL);
  unsigned stride = (unsigned)srcRepStride * 8u; // 32B units -> fp32
  for (int r = 0; r < rep; ++r) {
    float s = 0;
    for (int i = 0; i < per; ++i)
      s += a.p[(unsigned)r * stride + (unsigned)i];
    z.p[r] = s;
  }
}
} // namespace AscendC
