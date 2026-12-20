// SPDX-License-Identifier: MIT
// rmsnorm_metal.mm -- standalone Metal RMSNorm harness (single compilation unit).
//
// One-op RMSNorm: for each row x[0..hidden), y[i] = x[i] * rsqrt(mean(x^2) + eps) * w[i].
// I/O is fp32. This one file holds the embedded Metal shader (two kernels),
// the host harness, and an independent CPU oracle (sequential double loops,
// no code shared with the device kernels):
//   reference -- scalar loads, threadgroup tree reduction, one threadgroup/row.
//   candidate -- float4-vectorized loads/stores when hidden % 4 == 0 (scalar
//                path otherwise), simd_sum reduction. Edit only the candidate
//                kernel in your local scratch checkout to trial a variant.
//
// Binary interface (adapter.py drives this; humans may too):
//   rmsnorm_metal --variant reference|candidate --phase gate|bench
// gate  prints one JSON line {"stages":[bool,bool,bool,bool,bool]} on stdout
//       (smoke, shapes, adversarial, determinism, tails); exit nonzero if any
//       stage is false or on any error. Diagnostics go to stderr.
// bench prints {"durations_ns":[30 positive integers],"bytes_moved":int}
//       after 5 untimed warmup launches; each duration brackets one launch
//       with MTLCounterSampleBuffer timestamp samples (device timestamps,
//       not wall clock). Unsupported counter sampling fails nonzero.
// Build: clang++ -O2 -std=c++17 -framework Foundation -framework Metal \
//          -o rmsnorm_metal rmsnorm_metal.mm

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr float kEps = 1e-6f;
constexpr uint32_t kCandidateThreads = 256;
constexpr uint32_t kThreads = 256;  // must match TG in the shader below
constexpr int kBenchRows = 8192;
constexpr int kBenchHidden = 4096;
constexpr int kWarmups = 5;
constexpr int kTimed = 30;
constexpr double kAtol = 1e-3;
constexpr double kRtol = 1e-3;

// Deterministic splitmix64 generator (same spec as rmsnorm_cuda.cu).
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

// Embedded Metal shader. BEGIN-SHADER / END-SHADER markers let the Makefile
// extract and compile-check this text standalone with `xcrun metal`.
// BEGIN-SHADER
const char* kShaderSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

constant uint TG = 256;  // threadgroup size; host dispatch must match

kernel void rmsnorm_ref(device const float* x [[buffer(0)]],
                        device const float* w [[buffer(1)]],
                        device float* y [[buffer(2)]],
                        constant uint& hidden [[buffer(3)]],
                        constant float& eps [[buffer(4)]],
                        uint2 tgpg [[threadgroup_position_in_grid]],
                        uint2 tpig [[thread_position_in_threadgroup]]) {
  threadgroup float sdata[256];
  const uint row = tgpg.x;
  const uint tid = tpig.x;
  const uint base = row * hidden;
  float sum = 0.0f;
  for (uint i = tid; i < hidden; i += TG) {
    const float v = x[base + i];
    sum += v * v;
  }
  sdata[tid] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = TG / 2; stride > 0; stride >>= 1) {
    if (tid < stride) sdata[tid] += sdata[tid + stride];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float inv = rsqrt(sdata[0] / float(hidden) + eps);
  for (uint i = tid; i < hidden; i += TG) {
    y[base + i] = x[base + i] * inv * w[i];
  }
}

constant uint CTG = 256;
// Candidate: float4 main path when hidden % 4 == 0 (host buffers are
// page-aligned and row stride stays 16-byte aligned in that case), full
// scalar path otherwise. Reduction via simd_sum plus one threadgroup hop.
kernel void rmsnorm_cand(device const float* x [[buffer(0)]],
                         device const float* w [[buffer(1)]],
                         device float* y [[buffer(2)]],
                         constant uint& hidden [[buffer(3)]],
                         constant float& eps [[buffer(4)]],
                         uint2 tgpg [[threadgroup_position_in_grid]],
                         uint2 tpig [[thread_position_in_threadgroup]]) {
  threadgroup float red[8];
  threadgroup float invbuf = 0.0;  // written by sg0 lane0 before the barrier
  const uint row = tgpg.x;
  const uint tid = tpig.x;
  const uint base = row * hidden;
  // Apple simdgroups are 32 lanes wide; derive lane/group from tid so the
  // shader needs no simdgroup-index builtins.
  const uint lane = tid & 31;
  const uint sg = tid >> 5;
  const bool vec = (hidden % 4 == 0);
  float partial = 0.0f;
  if (vec) {
    device const float4* x4 = reinterpret_cast<device const float4*>(x + base);
    const uint n4 = hidden / 4;
    for (uint i = tid; i < n4; i += CTG) {
      const float4 v = x4[i];
      partial += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
  } else {
    for (uint i = tid; i < hidden; i += CTG) {
      const float v = x[base + i];
      partial += v * v;
    }
  }
  partial = simd_sum(partial);
  if (lane == 0) red[sg] = partial;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float v = (lane < CTG / 32) ? red[lane] : 0.0f;
    v = simd_sum(v);
    if (lane == 0) invbuf = rsqrt(v / float(hidden) + eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = invbuf;
  if (vec) {
    device const float4* x4 = reinterpret_cast<device const float4*>(x + base);
    device const float4* w4 = reinterpret_cast<device const float4*>(w);
    device float4* y4 = reinterpret_cast<device float4*>(y + base);
    const uint n4 = hidden / 4;
    for (uint i = tid; i < n4; i += CTG) {
      const float4 v = x4[i];
      const float4 ww = w4[i];
      y4[i] = float4(v.x * inv * ww.x, v.y * inv * ww.y,
                     v.z * inv * ww.z, v.w * inv * ww.w);
    }
  } else {
    for (uint i = tid; i < hidden; i += CTG) {
      y[base + i] = x[base + i] * inv * w[i];
    }
  }
}
)METAL";
// END-SHADER

enum class Variant { kReference, kCandidate };

bool ParseVariant(const std::string& s, Variant* out) {
  if (s == "reference") { *out = Variant::kReference; return true; }
  if (s == "candidate") { *out = Variant::kCandidate; return true; }
  return false;
}

std::string BoolJson(bool v) { return v ? "true" : "false"; }

// Owns the Metal device, queue, pipelines, and reusable scalar buffers.
struct Runner {
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLComputePipelineState> refPipe = nil;
  id<MTLComputePipelineState> candPipe = nil;
  id<MTLBuffer> hiddenBuf = nil;
  id<MTLBuffer> epsBuf = nil;
  id<MTLCounterSampleBuffer> counterBuf = nil;

  bool Init() {
    device = MTLCreateSystemDefaultDevice();
    if (device == nil) {
      std::fprintf(stderr, "rmsnorm_metal: no Metal device available\n");
      return false;
    }
    queue = [device newCommandQueue];
    if (queue == nil) {
      std::fprintf(stderr, "rmsnorm_metal: command queue creation failed\n");
      return false;
    }
    NSError* err = nil;
    NSString* src = [NSString stringWithUTF8String:kShaderSource];
    id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
    if (lib == nil) {
      std::fprintf(stderr, "rmsnorm_metal: shader compile failed: %s\n",
                   err != nil ? [[err localizedDescription] UTF8String] : "?");
      return false;
    }
    refPipe = MakePipe(lib, @"rmsnorm_ref");
    candPipe = MakePipe(lib, @"rmsnorm_cand");
    if (refPipe == nil || candPipe == nil) return false;
    hiddenBuf = [device newBufferWithLength:sizeof(uint32_t)
                                     options:MTLResourceStorageModeShared];
    epsBuf = [device newBufferWithLength:sizeof(float)
                                  options:MTLResourceStorageModeShared];
    if (hiddenBuf == nil || epsBuf == nil) {
      std::fprintf(stderr, "rmsnorm_metal: scalar buffer allocation failed\n");
      return false;
    }
    return true;
  }

  id<MTLComputePipelineState> MakePipe(id<MTLLibrary> lib, NSString* name) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
      std::fprintf(stderr, "rmsnorm_metal: kernel %s not found\n",
                   [name UTF8String]);
      return nil;
    }
    NSError* err = nil;
    id<MTLComputePipelineState> pipe =
        [device newComputePipelineStateWithFunction:fn error:&err];
    if (pipe == nil) {
      std::fprintf(stderr, "rmsnorm_metal: pipeline for %s failed: %s\n",
                   [name UTF8String],
                   err != nil ? [[err localizedDescription] UTF8String] : "?");
    }
    return pipe;
  }

  id<MTLComputePipelineState> Pipe(Variant v) {
    return v == Variant::kReference ? refPipe : candPipe;
  }

  id<MTLBuffer> MakeBuffer(const std::vector<float>& host) {
    const NSUInteger bytes = host.size() * sizeof(float);
    id<MTLBuffer> buf = [device newBufferWithLength:bytes
                                             options:MTLResourceStorageModeShared];
    if (buf != nil && bytes > 0) {
      std::memcpy([buf contents], host.data(), bytes);
    }
    return buf;
  }
};

// Encode one dispatch into cmd. When samples != nil, bracket the dispatch
// with timestamp counter samples at indices 0 and 1.
void EncodeDispatch(Runner* r, id<MTLCommandBuffer> cmd, Variant variant,
                    id<MTLBuffer> x, id<MTLBuffer> w, id<MTLBuffer> y,
                    int rows, int hidden, id<MTLCounterSampleBuffer> samples) {
  const uint32_t h = static_cast<uint32_t>(hidden);
  std::memcpy([r->hiddenBuf contents], &h, sizeof(h));
  std::memcpy([r->epsBuf contents], &kEps, sizeof(kEps));
  id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
  [enc setComputePipelineState:r->Pipe(variant)];
  [enc setBuffer:x offset:0 atIndex:0];
  [enc setBuffer:w offset:0 atIndex:1];
  [enc setBuffer:y offset:0 atIndex:2];
  [enc setBuffer:r->hiddenBuf offset:0 atIndex:3];
  [enc setBuffer:r->epsBuf offset:0 atIndex:4];
  if (samples != nil) {
    [enc sampleCountersInBuffer:samples atSampleIndex:0 withBarrier:YES];
  }
  [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1)
      threadsPerThreadgroup:MTLSizeMake(variant == Variant::kReference ? kThreads : kCandidateThreads, 1, 1)];
  if (samples != nil) {
    [enc sampleCountersInBuffer:samples atSampleIndex:1 withBarrier:YES];
  }
  [enc endEncoding];
}

bool CommitWait(Runner* r, id<MTLCommandBuffer> cmd) {
  [cmd commit];
  [cmd waitUntilCompleted];
  if (cmd.error != nil) {
    std::fprintf(stderr, "rmsnorm_metal: command buffer failed: %s\n",
                 [[cmd.error localizedDescription] UTF8String]);
    return false;
  }
  (void)r;
  return true;
}

// One full device run: allocate buffers, dispatch, copy out. False on error.
bool RunOnce(Runner* r, Variant variant, const std::vector<float>& x,
             const std::vector<float>& w, int rows, int hidden,
             std::vector<float>* y) {
  y->assign(static_cast<size_t>(rows) * hidden, 0.0f);
  id<MTLBuffer> xb = r->MakeBuffer(x);
  id<MTLBuffer> wb = r->MakeBuffer(w);
  id<MTLBuffer> yb =
      [r->device newBufferWithLength:y->size() * sizeof(float)
                              options:MTLResourceStorageModeShared];
  if (xb == nil || wb == nil || yb == nil) {
    std::fprintf(stderr, "rmsnorm_metal: buffer allocation failed\n");
    return false;
  }
  id<MTLCommandBuffer> cmd = [r->queue commandBuffer];
  EncodeDispatch(r, cmd, variant, xb, wb, yb, rows, hidden, nil);
  if (!CommitWait(r, cmd)) return false;
  std::memcpy(y->data(), [yb contents], y->size() * sizeof(float));
  return true;
}

// Run the variant under test against the CPU oracle for one shape.
bool CheckShape(Runner* r, Variant variant, int rows, int hidden,
                uint64_t seed) {
  const std::vector<float> x =
      RandomVector(static_cast<size_t>(rows) * hidden, seed);
  const std::vector<float> w = RandomVector(static_cast<size_t>(hidden), seed ^ 0x51ab);
  std::vector<float> want(static_cast<size_t>(rows) * hidden), got;
  RmsNormOracle(x.data(), w.data(), want.data(), rows, hidden);
  if (!RunOnce(r, variant, x, w, rows, hidden, &got)) return false;
  return MatchesOracle(got, want);
}

// ---------------------------------------------------------------------------
// Gate stages 1-3 (same shapes and seeds as rmsnorm_cuda.cu).
// ---------------------------------------------------------------------------

bool StageSmoke(Runner* r, Variant v) { return CheckShape(r, v, 4, 64, 1); }

bool StageShapes(Runner* r, Variant v) {
  static const int kShapes[8][2] = {
      {1, 512}, {4, 1024}, {16, 2048}, {128, 4096},
      {1024, 8192}, {64, 768}, {128, 1536}, {2048, 256}};
  for (int i = 0; i < 8; ++i) {
    if (!CheckShape(r, v, kShapes[i][0], kShapes[i][1],
                    static_cast<uint64_t>(100 + i))) {
      std::fprintf(stderr, "rmsnorm_metal: shapes stage failed at %dx%d\n",
                   kShapes[i][0], kShapes[i][1]);
      return false;
    }
  }
  return true;
}

bool StageAdversarial(Runner* r, Variant v) {
  constexpr int rows = 8;
  constexpr int hidden = 1024;
  std::vector<float> x(static_cast<size_t>(rows) * hidden, 0.0f);
  std::vector<float> w = RandomVector(hidden, 777);
  for (int i = 0; i < hidden; i += 97) w[i] = 0.0f;
  w[5] = 10.0f;
  w[6] = -3.0f;
  auto row = [&](int rr) { return &x[static_cast<size_t>(rr) * hidden]; };
  for (int i = 0; i < hidden; ++i) row(1)[i] = (i % 2 == 0) ? 1e4f : -1e4f;
  for (int i = 0; i < hidden; ++i) row(2)[i] = 1e-7f;
  for (int i = 0; i < hidden; ++i) row(3)[i] = 0.01f;
  row(3)[0] = 1e3f;
  for (int i = 0; i < hidden; ++i) row(4)[i] = 3.14f;
  const std::vector<float> big = RandomVector(hidden, 5001, 100.0f);
  const std::vector<float> tiny = RandomVector(hidden, 6006, 1e-6f);
  for (int i = 0; i < hidden; ++i) {
    row(5)[i] = big[i];
    row(6)[i] = tiny[i];
    row(7)[i] = (i % 2 == 0) ? 1.0f : -1.0f;
  }
  std::vector<float> want(static_cast<size_t>(rows) * hidden), got;
  RmsNormOracle(x.data(), w.data(), want.data(), rows, hidden);
  if (!RunOnce(r, v, x, w, rows, hidden, &got)) return false;
  for (float val : got) {
    if (!std::isfinite(val)) return false;
  }
  return MatchesOracle(got, want);
}

// ---------------------------------------------------------------------------
// Gate stages 4-5.
// ---------------------------------------------------------------------------

bool StageDeterminism(Runner* r, Variant v) {
  constexpr int rows = 64;
  constexpr int hidden = 2048;
  const std::vector<float> x =
      RandomVector(static_cast<size_t>(rows) * hidden, 4242);
  const std::vector<float> w = RandomVector(hidden, 4343);
  std::vector<float> a, b, c;
  if (!RunOnce(r, v, x, w, rows, hidden, &a)) return false;
  if (!RunOnce(r, v, x, w, rows, hidden, &b)) return false;
  if (!RunOnce(r, v, x, w, rows, hidden, &c)) return false;
  const size_t bytes = a.size() * sizeof(float);
  return std::memcmp(a.data(), b.data(), bytes) == 0 &&
         std::memcmp(b.data(), c.data(), bytes) == 0;
}

bool StageTails(Runner* r, Variant v) {
  static const int kHiddens[] = {1, 2, 3, 5, 17, 100, 127, 1023};
  for (int h : kHiddens) {
    if (!CheckShape(r, v, 9, h, static_cast<uint64_t>(9000 + h))) {
      std::fprintf(stderr, "rmsnorm_metal: tails stage failed at hidden=%d\n", h);
      return false;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Bench: 5 warmups, then 30 launches bracketed by timestamp counter samples
// (device timestamps in nanoseconds). bytes_moved counts logical fp32
// traffic: read x (rows*hidden*4), read w once (hidden*4), write y
// (rows*hidden*4). Cache reuse is not subtracted.
// ---------------------------------------------------------------------------

bool InitCounters(Runner* r) {
  id<MTLCounterSet> timestamp_set = nil;
  for (id<MTLCounterSet> set in r->device.counterSets) {
    if ([set.name isEqualToString:MTLCommonCounterSetTimestamp]) {
      timestamp_set = set;
      break;
    }
  }
  if (timestamp_set == nil) {
    std::fprintf(stderr,
                 "rmsnorm_metal: no timestamp counter set on this device\n");
    return false;
  }
  MTLCounterSampleBufferDescriptor* desc =
      [[MTLCounterSampleBufferDescriptor alloc] init];
  desc.counterSet = timestamp_set;
  desc.sampleCount = 2;
  desc.storageMode = MTLStorageModeShared;  // required for resolveCounterRange
  NSError* err = nil;
  r->counterBuf = [r->device newCounterSampleBufferWithDescriptor:desc
                                                            error:&err];
  if (r->counterBuf == nil) {
    std::fprintf(stderr,
                 "rmsnorm_metal: timestamp counter buffer unavailable: %s\n",
                 err != nil ? [[err localizedDescription] UTF8String] : "?");
    return false;
  }
  return true;
}

bool RunBench(Runner* r, Variant variant, std::vector<long long>* durations_ns,
              long long* bytes_moved) {
  const int rows = kBenchRows;
  const int hidden = kBenchHidden;
  if (!InitCounters(r)) return false;
  const std::vector<float> x =
      RandomVector(static_cast<size_t>(rows) * hidden, 99);
  const std::vector<float> w = RandomVector(hidden, 98);
  id<MTLBuffer> xb = r->MakeBuffer(x);
  id<MTLBuffer> wb = r->MakeBuffer(w);
  id<MTLBuffer> yb =
      [r->device newBufferWithLength:x.size() * sizeof(float)
                              options:MTLResourceStorageModeShared];
  if (xb == nil || wb == nil || yb == nil) {
    std::fprintf(stderr, "rmsnorm_metal: buffer allocation failed\n");
    return false;
  }
  for (int i = 0; i < kWarmups; ++i) {
    id<MTLCommandBuffer> cmd = [r->queue commandBuffer];
    EncodeDispatch(r, cmd, variant, xb, wb, yb, rows, hidden, nil);
    if (!CommitWait(r, cmd)) return false;
  }
  {  // One correctness spot-check on the bench inputs before timing.
    std::vector<float> got(x.size()), want(x.size());
    std::memcpy(got.data(), [yb contents], got.size() * sizeof(float));
    RmsNormOracle(x.data(), w.data(), want.data(), rows, hidden);
    if (!MatchesOracle(got, want)) {
      std::fprintf(stderr, "rmsnorm_metal: bench inputs failed oracle check\n");
      return false;
    }
  }
  durations_ns->clear();
  for (int i = 0; i < kTimed; ++i) {
    id<MTLCommandBuffer> cmd = [r->queue commandBuffer];
    EncodeDispatch(r, cmd, variant, xb, wb, yb, rows, hidden, r->counterBuf);
    if (!CommitWait(r, cmd)) return false;
    NSData* resolved = [r->counterBuf resolveCounterRange:NSMakeRange(0, 2)];
    if (resolved == nil ||
        resolved.length < 2 * sizeof(MTLCounterResultTimestamp)) {
      std::fprintf(stderr, "rmsnorm_metal: counter resolve failed\n");
      return false;
    }
    // Timestamp counter set: one MTLCounterResultTimestamp (nanoseconds)
    // per sample, in sample order.
    MTLCounterResultTimestamp stamps[2];
    std::memcpy(stamps, resolved.bytes, sizeof(stamps));
    const uint64_t t0 = stamps[0].timestamp;
    const uint64_t t1 = stamps[1].timestamp;
    if (t1 <= t0) {
      std::fprintf(stderr, "rmsnorm_metal: non-positive duration\n");
      return false;
    }
    durations_ns->push_back(static_cast<long long>(t1 - t0));
  }
  *bytes_moved = 2LL * rows * hidden * 4LL + static_cast<long long>(hidden) * 4LL;
  return static_cast<int>(durations_ns->size()) == kTimed;
}

}  // namespace

int main(int argc, char** argv) {
  @autoreleasepool {
    std::string variant_arg, phase_arg;
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      if (a == "--variant" && i + 1 < argc) {
        variant_arg = argv[++i];
      } else if (a == "--phase" && i + 1 < argc) {
        phase_arg = argv[++i];
      } else {
        std::fprintf(stderr,
                     "usage: rmsnorm_metal --variant reference|candidate "
                     "--phase gate|bench\n");
        return 2;
      }
    }
    Variant variant;
    if (!ParseVariant(variant_arg, &variant) ||
        (phase_arg != "gate" && phase_arg != "bench")) {
      std::fprintf(stderr,
                   "usage: rmsnorm_metal --variant reference|candidate "
                   "--phase gate|bench\n");
      return 2;
    }
    Runner runner;
    if (!runner.Init()) return 1;

    if (phase_arg == "gate") {
      // Short-circuit immediately on failure.
      const bool s1 = StageSmoke(&runner, variant);
      const bool s2 = s1 && StageShapes(&runner, variant);
      const bool s3 = s2 && StageAdversarial(&runner, variant);
      const bool s4 = s3 && StageDeterminism(&runner, variant);
      const bool s5 = s4 && StageTails(&runner, variant);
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
    if (!RunBench(&runner, variant, &durations, &bytes)) return 1;
    std::printf("{\"durations_ns\": [");
    for (size_t i = 0; i < durations.size(); ++i) {
      std::printf("%s%lld", i == 0 ? "" : ", ", durations[i]);
    }
    std::printf("], \"bytes_moved\": %lld}\n", bytes);
    std::fflush(stdout);
    return 0;
  }
}
