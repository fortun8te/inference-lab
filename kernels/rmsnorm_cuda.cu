// SPDX-License-Identifier: MIT
// rmsnorm_cuda.cu -- standalone CUDA RMSNorm harness (single compilation unit).
//
// One-op RMSNorm: for each row x[0..hidden), y[i] = x[i] * rsqrt(mean(x^2) + eps) * w[i].
// I/O is fp32. Two device kernels live in this one translation unit:
//   reference -- scalar loads, shared-memory tree reduction, one block per row.
//   candidate -- float4-vectorized loads/stores when hidden % 4 == 0 (scalar path
//                otherwise), same block layout. Edit only the candidate kernel
//                in your local scratch checkout to trial a new variant.
// The CPU oracle below is independent: plain sequential loops, double-precision
// accumulation, no code shared with the device kernels.
//
// Binary interface (adapter.py drives this; humans may too):
//   rmsnorm_cuda --variant reference|candidate --phase gate|bench
// gate  prints one JSON line {"stages":[bool,bool,bool,bool,bool]} on stdout
//       (smoke, shapes, adversarial, determinism, tails); exit nonzero if any
//       stage is false or on any error. Diagnostics go to stderr.
// bench prints {"durations_ns":[30 positive integers],"bytes_moved":int}
//       after 5 untimed warmup launches; each duration is one launch bracketed
//       by CUDA events (device timestamps, not wall clock).
// Build: nvcc -O3 -std=c++17 -o rmsnorm_cuda rmsnorm_cuda.cu

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr float kEps = 1e-6f;
constexpr int kBlock = 256;
constexpr int kBenchRows = 8192;
constexpr int kBenchHidden = 4096;
constexpr int kWarmups = 5;
constexpr int kTimed = 30;
// Gate tolerance for fp32 kernels versus the double-precision oracle.
constexpr double kAtol = 1e-3;
constexpr double kRtol = 1e-3;

bool CudaOk(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "rmsnorm_cuda: %s: %s\n", what, cudaGetErrorString(e));
    return false;
  }
  return true;
}

// Deterministic splitmix64 generator. Same algorithm in the Metal host and in
// adapter-side documentation; no library rand() anywhere.
struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed) {}
  uint32_t NextU32() {
    s += 0x9e3779b97f4a7c15ULL;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return static_cast<uint32_t>((z ^ (z >> 31)) >> 32);
  }
  // Uniform in [-2, 2).
  float NextFloat() {
    const double u = static_cast<double>(NextU32() >> 8) * (1.0 / 16777216.0);
    return static_cast<float>(u * 4.0 - 2.0);
  }
};

std::vector<float> RandomVector(size_t n, uint64_t seed, float scale = 1.0f) {
  Rng rng(seed);
  std::vector<float> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = rng.NextFloat() * scale;
  return v;
}

// Independent CPU oracle: sequential double-precision loops, RMSNorm formula
// applied literally. Deliberately shares no helper with the device kernels.
void RmsNormOracle(const float* x, const float* w, float* y, int rows, int hidden) {
  for (int r = 0; r < rows; ++r) {
    const float* xr = x + static_cast<size_t>(r) * hidden;
    float* yr = y + static_cast<size_t>(r) * hidden;
    double ss = 0.0;
    for (int i = 0; i < hidden; ++i) {
      const double v = static_cast<double>(xr[i]);
      ss += v * v;
    }
    const double inv = 1.0 / std::sqrt(ss / static_cast<double>(hidden) +
                                       static_cast<double>(kEps));
    for (int i = 0; i < hidden; ++i) {
      yr[i] = static_cast<float>(static_cast<double>(xr[i]) * inv *
                                 static_cast<double>(w[i]));
    }
  }
}

bool MatchesOracle(const std::vector<float>& got, const std::vector<float>& want) {
  if (got.size() != want.size()) return false;
  for (size_t i = 0; i < got.size(); ++i) {
    const double g = static_cast<double>(got[i]);
    const double w = static_cast<double>(want[i]);
    if (!std::isfinite(g)) return false;
    if (std::fabs(g - w) > kAtol + kRtol * std::fabs(w)) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Device kernels. One thread block per row; blockDim.x == kBlock.
// ---------------------------------------------------------------------------

__global__ void RmsNormReference(const float* __restrict__ x,
                                 const float* __restrict__ w,
                                 float* __restrict__ y, int hidden, float eps) {
  __shared__ float sdata[kBlock];
  const float* xr = x + static_cast<size_t>(blockIdx.x) * hidden;
  float* yr = y + static_cast<size_t>(blockIdx.x) * hidden;
  float sum = 0.0f;
  for (int i = threadIdx.x; i < hidden; i += kBlock) {
    const float v = xr[i];
    sum += v * v;
  }
  sdata[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = kBlock / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) sdata[threadIdx.x] += sdata[threadIdx.x + stride];
    __syncthreads();
  }
  const float inv = rsqrtf(sdata[0] / static_cast<float>(hidden) + eps);
  for (int i = threadIdx.x; i < hidden; i += kBlock) {
    yr[i] = xr[i] * inv * w[i];
  }
}

constexpr int kCandidateThreads = 256;
// Candidate: float4 main path when hidden % 4 == 0 (harness allocations are
// 256-byte aligned and row stride stays 16-byte aligned in that case), full
// scalar path otherwise. Both paths cover the tail exactly.
__global__ void RmsNormCandidate(const float* __restrict__ x,
                                 const float* __restrict__ w,
                                 float* __restrict__ y, int hidden, float eps) {
  __shared__ float sdata[kCandidateThreads];
  const float* xr = x + static_cast<size_t>(blockIdx.x) * hidden;
  float* yr = y + static_cast<size_t>(blockIdx.x) * hidden;
  const bool vec = (hidden % 4 == 0);
  float sum = 0.0f;
  if (vec) {
    const float4* x4 = reinterpret_cast<const float4*>(xr);
    const int n4 = hidden / 4;
    for (int i = threadIdx.x; i < n4; i += kCandidateThreads) {
      const float4 v = x4[i];
      sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
  } else {
    for (int i = threadIdx.x; i < hidden; i += kCandidateThreads) {
      const float v = xr[i];
      sum += v * v;
    }
  }
  sdata[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = kCandidateThreads / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) sdata[threadIdx.x] += sdata[threadIdx.x + stride];
    __syncthreads();
  }
  const float inv = rsqrtf(sdata[0] / static_cast<float>(hidden) + eps);
  if (vec) {
    const float4* x4 = reinterpret_cast<const float4*>(xr);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    float4* y4 = reinterpret_cast<float4*>(yr);
    const int n4 = hidden / 4;
    for (int i = threadIdx.x; i < n4; i += kCandidateThreads) {
      const float4 v = x4[i];
      const float4 ww = w4[i];
      y4[i] = make_float4(v.x * inv * ww.x, v.y * inv * ww.y,
                          v.z * inv * ww.z, v.w * inv * ww.w);
    }
  } else {
    for (int i = threadIdx.x; i < hidden; i += kCandidateThreads) {
      yr[i] = xr[i] * inv * w[i];
    }
  }
}

enum class Variant { kReference, kCandidate };

struct DevBuf {
  float* p = nullptr;
  ~DevBuf() { if (p != nullptr) cudaFree(p); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  DevBuf() = default;
};

bool AllocCopy(DevBuf* buf, const std::vector<float>& host) {
  const size_t bytes = host.size() * sizeof(float);
  if (!CudaOk(cudaMalloc(&buf->p, bytes), "cudaMalloc")) return false;
  if (!host.empty() &&
      !CudaOk(cudaMemcpy(buf->p, host.data(), bytes, cudaMemcpyHostToDevice),
              "cudaMemcpy H2D")) {
    return false;
  }
  return true;
}

void Launch(Variant variant, const float* x, const float* w, float* y,
            int rows, int hidden) {
  if (variant == Variant::kReference) {
    RmsNormReference<<<rows, kBlock>>>(x, w, y, hidden, kEps);
  } else {
    RmsNormCandidate<<<rows, kCandidateThreads>>>(x, w, y, hidden, kEps);
  }
}

// One full device run: allocate, copy in, launch, copy out. False on error.
bool RunOnce(Variant variant, const std::vector<float>& x,
             const std::vector<float>& w, int rows, int hidden,
             std::vector<float>* y) {
  y->assign(static_cast<size_t>(rows) * hidden, 0.0f);
  DevBuf dx, dw, dy;
  if (!AllocCopy(&dx, x) || !AllocCopy(&dw, w)) return false;
  if (!CudaOk(cudaMalloc(&dy.p, y->size() * sizeof(float)), "cudaMalloc")) {
    return false;
  }
  Launch(variant, dx.p, dw.p, dy.p, rows, hidden);
  if (!CudaOk(cudaDeviceSynchronize(), "launch/sync")) return false;
  return CudaOk(cudaMemcpy(y->data(), dy.p, y->size() * sizeof(float),
                           cudaMemcpyDeviceToHost),
                "cudaMemcpy D2H");
}

// Run the candidate-under-test against the CPU oracle for one shape.
bool CheckShape(Variant variant, int rows, int hidden, uint64_t seed) {
  const std::vector<float> x =
      RandomVector(static_cast<size_t>(rows) * hidden, seed);
  const std::vector<float> w = RandomVector(static_cast<size_t>(hidden), seed ^ 0x51ab);
  std::vector<float> want(static_cast<size_t>(rows) * hidden), got;
  RmsNormOracle(x.data(), w.data(), want.data(), rows, hidden);
  if (!RunOnce(variant, x, w, rows, hidden, &got)) return false;
  return MatchesOracle(got, want);
}

// ---------------------------------------------------------------------------
// Gate stages 1-3.
// ---------------------------------------------------------------------------

bool StageSmoke(Variant variant) { return CheckShape(variant, 4, 64, 1); }

bool StageShapes(Variant variant) {
  static const int kShapes[8][2] = {
      {1, 512}, {4, 1024}, {16, 2048}, {128, 4096},
      {1024, 8192}, {64, 768}, {128, 1536}, {2048, 256}};
  for (int i = 0; i < 8; ++i) {
    if (!CheckShape(variant, kShapes[i][0], kShapes[i][1],
                    static_cast<uint64_t>(100 + i))) {
      std::fprintf(stderr, "rmsnorm_cuda: shapes stage failed at %dx%d\n",
                   kShapes[i][0], kShapes[i][1]);
      return false;
    }
  }
  return true;
}

bool StageAdversarial(Variant variant) {
  constexpr int rows = 8;
  constexpr int hidden = 1024;
  std::vector<float> x(static_cast<size_t>(rows) * hidden, 0.0f);
  std::vector<float> w = RandomVector(hidden, 777);
  for (int i = 0; i < hidden; i += 97) w[i] = 0.0f;   // zero weights
  w[5] = 10.0f;                                        // large weight
  w[6] = -3.0f;                                        // negative weight
  auto row = [&](int r) { return &x[static_cast<size_t>(r) * hidden]; };
  // Row 0: all zeros -> outputs must be exactly zero (0 * rsqrt(eps) * w).
  // Row 1: huge alternating magnitudes.
  for (int i = 0; i < hidden; ++i) row(1)[i] = (i % 2 == 0) ? 1e4f : -1e4f;
  // Row 2: tiny values; mean-of-squares is eps-dominated.
  for (int i = 0; i < hidden; ++i) row(2)[i] = 1e-7f;
  // Row 3: single spike on a small background.
  for (int i = 0; i < hidden; ++i) row(3)[i] = 0.01f;
  row(3)[0] = 1e3f;
  // Row 4: constant row.
  for (int i = 0; i < hidden; ++i) row(4)[i] = 3.14f;
  // Row 5: large-scale random. Row 6: tiny-scale random. Row 7: sign pairs.
  const std::vector<float> big = RandomVector(hidden, 5001, 100.0f);
  const std::vector<float> tiny = RandomVector(hidden, 6006, 1e-6f);
  for (int i = 0; i < hidden; ++i) {
    row(5)[i] = big[i];
    row(6)[i] = tiny[i];
    row(7)[i] = (i % 2 == 0) ? 1.0f : -1.0f;
  }
  std::vector<float> want(static_cast<size_t>(rows) * hidden), got;
  RmsNormOracle(x.data(), w.data(), want.data(), rows, hidden);
  if (!RunOnce(variant, x, w, rows, hidden, &got)) return false;
  for (float v : got) {
    if (!std::isfinite(v)) return false;
  }
  return MatchesOracle(got, want);
}

// ---------------------------------------------------------------------------
// Gate stages 4-5.
// ---------------------------------------------------------------------------

// Determinism: three launches on identical input must be bitwise identical.
bool StageDeterminism(Variant variant) {
  constexpr int rows = 64;
  constexpr int hidden = 2048;
  const std::vector<float> x =
      RandomVector(static_cast<size_t>(rows) * hidden, 4242);
  const std::vector<float> w = RandomVector(hidden, 4343);
  std::vector<float> a, b, c;
  if (!RunOnce(variant, x, w, rows, hidden, &a)) return false;
  if (!RunOnce(variant, x, w, rows, hidden, &b)) return false;
  if (!RunOnce(variant, x, w, rows, hidden, &c)) return false;
  const size_t bytes = a.size() * sizeof(float);
  return std::memcmp(a.data(), b.data(), bytes) == 0 &&
         std::memcmp(b.data(), c.data(), bytes) == 0;
}

// Tails: hidden sizes that are not multiples of 4 (or of the block size).
// Every element, including the final partial group, must match the oracle.
bool StageTails(Variant variant) {
  static const int kHiddens[] = {1, 2, 3, 5, 17, 100, 127, 1023};
  for (int h : kHiddens) {
    if (!CheckShape(variant, 9, h, static_cast<uint64_t>(9000 + h))) {
      std::fprintf(stderr, "rmsnorm_cuda: tails stage failed at hidden=%d\n", h);
      return false;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Bench: 5 warmups, then 30 device-timestamped launches (CUDA events).
// bytes_moved counts logical fp32 traffic: read x (rows*hidden*4), read w
// once (hidden*4), write y (rows*hidden*4). Cache reuse is not subtracted.
// ---------------------------------------------------------------------------

bool RunBench(Variant variant, std::vector<long long>* durations_ns,
              long long* bytes_moved) {
  const int rows = kBenchRows;
  const int hidden = kBenchHidden;
  const std::vector<float> x =
      RandomVector(static_cast<size_t>(rows) * hidden, 99);
  const std::vector<float> w = RandomVector(hidden, 98);
  DevBuf dx, dw, dy;
  if (!AllocCopy(&dx, x) || !AllocCopy(&dw, w)) return false;
  if (!CudaOk(cudaMalloc(&dy.p, x.size() * sizeof(float)), "cudaMalloc")) {
    return false;
  }
  cudaEvent_t start = nullptr, stop = nullptr;
  if (!CudaOk(cudaEventCreate(&start), "cudaEventCreate") ||
      !CudaOk(cudaEventCreate(&stop), "cudaEventCreate")) {
    return false;
  }
  struct EventGuard {
    cudaEvent_t e;
    ~EventGuard() { if (e != nullptr) cudaEventDestroy(e); }
  };
  EventGuard gs{start}, ge{stop};

  for (int i = 0; i < kWarmups; ++i) {
    Launch(variant, dx.p, dw.p, dy.p, rows, hidden);
    if (!CudaOk(cudaDeviceSynchronize(), "warmup launch")) return false;
  }
  // One correctness spot-check on the bench inputs before timing.
  {
    std::vector<float> got(x.size()), want(x.size());
    if (!CudaOk(cudaMemcpy(got.data(), dy.p, got.size() * sizeof(float),
                            cudaMemcpyDeviceToHost), "bench warmup copy")) {
      return false;
    }
    RmsNormOracle(x.data(), w.data(), want.data(), rows, hidden);
    if (!MatchesOracle(got, want)) {
      std::fprintf(stderr, "rmsnorm_cuda: bench inputs failed oracle check\n");
      return false;
    }
  }
  durations_ns->clear();
  for (int i = 0; i < kTimed; ++i) {
    if (!CudaOk(cudaEventRecord(start, nullptr), "event record")) return false;
    Launch(variant, dx.p, dw.p, dy.p, rows, hidden);
    if (!CudaOk(cudaEventRecord(stop, nullptr), "event record")) return false;
    if (!CudaOk(cudaEventSynchronize(stop), "event sync")) return false;
    float ms = 0.0f;
    if (!CudaOk(cudaEventElapsedTime(&ms, start, stop), "event elapsed")) {
      return false;
    }
    const long long ns = std::llround(static_cast<double>(ms) * 1e6);
    if (ns <= 0) {
      std::fprintf(stderr, "rmsnorm_cuda: non-positive duration %lld ns\n", ns);
      return false;
    }
    durations_ns->push_back(ns);
  }
  *bytes_moved = 2LL * rows * hidden * 4LL + static_cast<long long>(hidden) * 4LL;
  return static_cast<int>(durations_ns->size()) == kTimed;
}

bool ParseVariant(const std::string& s, Variant* out) {
  if (s == "reference") { *out = Variant::kReference; return true; }
  if (s == "candidate") { *out = Variant::kCandidate; return true; }
  return false;
}

std::string BoolJson(bool v) { return v ? "true" : "false"; }

}  // namespace

int main(int argc, char** argv) {
  std::string variant_arg, phase_arg;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--variant" && i + 1 < argc) {
      variant_arg = argv[++i];
    } else if (a == "--phase" && i + 1 < argc) {
      phase_arg = argv[++i];
    } else {
      std::fprintf(stderr,
                   "usage: rmsnorm_cuda --variant reference|candidate "
                   "--phase gate|bench\n");
      return 2;
    }
  }
  Variant variant;
  if (!ParseVariant(variant_arg, &variant) ||
      (phase_arg != "gate" && phase_arg != "bench")) {
    std::fprintf(stderr,
                 "usage: rmsnorm_cuda --variant reference|candidate "
                 "--phase gate|bench\n");
    return 2;
  }
  if (!CudaOk(cudaSetDevice(0), "cudaSetDevice")) return 1;

  if (phase_arg == "gate") {
    // Short-circuit immediately on failure the gate.
    const bool s1 = StageSmoke(variant);
    const bool s2 = s1 && StageShapes(variant);
    const bool s3 = s2 && StageAdversarial(variant);
    const bool s4 = s3 && StageDeterminism(variant);
    const bool s5 = s4 && StageTails(variant);
    const bool stages[5] = {s1, s2, s3, s4, s5};
    std::printf("{\"stages\": [%s, %s, %s, %s, %s]}\n", BoolJson(s1).c_str(),
                BoolJson(s2).c_str(), BoolJson(s3).c_str(),
                BoolJson(s4).c_str(), BoolJson(s5).c_str());
    std::fflush(stdout);
    for (bool s : stages) {
      if (!s) return 1;
    }
    return 0;
  }

  std::vector<long long> durations;
  long long bytes = 0;
  if (!RunBench(variant, &durations, &bytes)) return 1;
  std::printf("{\"durations_ns\": [");
  for (size_t i = 0; i < durations.size(); ++i) {
    std::printf("%s%lld", i == 0 ? "" : ", ", durations[i]);
  }
  std::printf("], \"bytes_moved\": %lld}\n", bytes);
  std::fflush(stdout);
  return 0;
}
