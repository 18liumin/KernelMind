#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>
#ifdef KM_CPU
extern "C" void km_op(uint8_t *, uint8_t *, uint8_t *, uint32_t, uint32_t);
#else
#include "acl/acl.h"
extern "C" void km_launch(void *, uint8_t *, uint8_t *, uint8_t *, uint32_t,
                          uint32_t);
#define CHECK(call)                                                            \
  do {                                                                         \
    auto rc = (call);                                                          \
    if (rc) {                                                                  \
      fprintf(stderr, "%s: %d\n", #call, int(rc));                             \
      return 3;                                                                \
    }                                                                          \
  } while (0)
#endif
int main(int argc, char **argv) {
  if (argc != 3 && argc != 4 && argc != 5)
    return 1;
  int repeats = argc >= 4 ? atoi(argv[3]) : 0;
  if (repeats < 0 || repeats > 1000)
    return 1;
  // Optional extra input rewrites inside the same process and the same
  // device buffers. Default protocol is unchanged: one rewrite when timing
  // is requested, none otherwise. Each launch is synchronized before the
  // buffer is rewritten, and every round's output is written in full,
  // so callers can verify each round independently.
  int swaps = argc == 5 ? atoi(argv[4]) : (repeats > 0 ? 1 : 0);
  if (swaps < 0 || swaps > 2)
    return 1;
  unsigned rows = atoi(argv[1]), n = atoi(argv[2]);
  if (!rows || rows > 1024 || !n || n > 512 || n % 64)
    return 1;
  unsigned bytes = rows * n * sizeof(float);
  std::vector<float> a(rows * n), b(rows * n),
      c(rows * n, std::numeric_limits<float>::quiet_NaN());
  if (fread(a.data(), 1, bytes, stdin) != bytes ||
      fread(b.data(), 1, bytes, stdin) != bytes)
    return 2;
#ifdef KM_CPU
  auto launch = [&]() {
    km_op((uint8_t *)a.data(), (uint8_t *)b.data(), (uint8_t *)c.data(), rows,
          n);
    return 0;
  };
#else
  aclrtStream stream;
  CHECK(aclInit(nullptr));
  int device = getenv("KM_DEVICE") ? atoi(getenv("KM_DEVICE")) : 0;
  CHECK(aclrtSetDevice(device));
  CHECK(aclrtCreateStream(&stream));
  void *x, *y, *z;
  for (auto ptr : {&x, &y, &z})
    CHECK(aclrtMalloc(ptr, bytes, ACL_MEM_MALLOC_NORMAL_ONLY));
  CHECK(aclrtMemcpy(x, bytes, a.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
  CHECK(aclrtMemcpy(y, bytes, b.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
  CHECK(aclrtMemcpy(z, bytes, c.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
  auto launch = [&]() {
    km_launch(stream, (uint8_t *)x, (uint8_t *)y, (uint8_t *)z, rows, n);
    CHECK(aclrtSynchronizeStream(stream));
    return 0;
  };
#endif
  if (launch())
    return 3;
  if (repeats) {
    for (int batch = 0; batch < 7; ++batch) {
      auto begin = std::chrono::steady_clock::now();
      for (int i = 0; i < repeats; ++i)
        if (launch())
          return 3;
      auto elapsed = std::chrono::steady_clock::now() - begin;
      fprintf(stderr, "KM_US %.9f\n",
              std::chrono::duration<double, std::micro>(elapsed).count() /
                  repeats);
    }
  }
#ifndef KM_CPU
  CHECK(aclrtMemcpy(c.data(), bytes, z, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
#endif
  for (int round = 0; round < swaps; ++round) {
    if (fwrite(c.data(), 1, bytes, stdout) != bytes)
      return 4;
    if (fread(a.data(), 1, bytes, stdin) != bytes ||
        fread(b.data(), 1, bytes, stdin) != bytes)
      return 2;
#ifndef KM_CPU
    CHECK(aclrtMemcpy(x, bytes, a.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(y, bytes, b.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
#endif
    if (launch())
      return 3;
#ifndef KM_CPU
    CHECK(aclrtMemcpy(c.data(), bytes, z, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
#endif
  }
#ifndef KM_CPU
  CHECK(aclrtFree(x));
  CHECK(aclrtFree(y));
  CHECK(aclrtFree(z));
  CHECK(aclrtDestroyStream(stream));
  CHECK(aclrtResetDevice(device));
  CHECK(aclFinalize());
#endif
  return fwrite(c.data(), 1, bytes, stdout) == bytes ? 0 : 4;
}
