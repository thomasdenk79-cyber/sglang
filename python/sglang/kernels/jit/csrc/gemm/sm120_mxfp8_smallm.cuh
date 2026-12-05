#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

using namespace device;

// Small-M MXFP8 (W8A8, UE8M0 per-32 block scales) dense GEMM for SM120 decode:
//   y[M, N] = (x_fp8[M, K] * sx) @ (w_fp8[N, K] * sw)^T, bf16 out.
//
// Swap-AB: weight rows feed the 16-row A operand of
// mma.sync.kind::mxf8f6f4.block_scale m16n8k32, tokens feed the 8-column B
// operand, so a decode batch of M <= kMT tokens costs ceil(M/8) MMAs per
// 16x32 weight block instead of a 128-row CUTLASS tile. Each warp owns 16
// weight rows; kWK warps of a CTA split K. With kWK == 1 every output is
// accumulated over K in the same sequential k32 order as the CUTLASS kernel.
//
// Operands are staged through a kStages cp.async ring of 128-byte K chunks
// (XOR-swizzled 16B columns, read back with ldmatrix). Scales are staged in
// the same ring as 4-byte words (4 k-blocks per row per chunk).

constexpr uint32_t kKT = 128;           // bytes of K per warp per stage
constexpr uint32_t kKBPerChunk = kKT / 32;  // k32 blocks per chunk

SGL_DEVICE void mx_cp_async_16(uint32_t dst, const void* src, uint32_t src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes) : "memory");
}

SGL_DEVICE void mx_cp_async_4(uint32_t dst, const void* src, uint32_t src_bytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes) : "memory");
}

SGL_DEVICE void mx_cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
SGL_DEVICE void mx_cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

SGL_DEVICE void mx_ldmatrix_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

SGL_DEVICE void mx_mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "h"((uint16_t)0), "h"((uint16_t)0),
        "r"(sb), "h"((uint16_t)0), "h"((uint16_t)0));
}

// smem byte offset of 16B column c of row r in a row of kRowBytes (>= 128).
template <uint32_t kRowBytes>
SGL_DEVICE uint32_t mx_swz(uint32_t r, uint32_t c) {
  return r * kRowBytes + ((c ^ (r & 7)) << 4);
}

template <uint32_t kWN, uint32_t kWK, uint32_t kMT, uint32_t kStages>
struct Mxfp8SmallMCfg {
  static constexpr uint32_t kWarps = kWN * kWK;
  static constexpr uint32_t kThreads = kWarps * 32;
  static constexpr uint32_t kRows = 16 * kWN;          // weight rows per CTA
  static constexpr uint32_t kRowBytes = kKT * kWK;     // K bytes per stage
  static constexpr uint32_t kNT = kMT / 8;             // token tiles
  static constexpr uint32_t kWBytes = kRows * kRowBytes;
  static constexpr uint32_t kXBytes = kMT * kRowBytes;
  static constexpr uint32_t kSWBytes = kRows * kWK * 4;
  static constexpr uint32_t kSXBytes = kMT * kWK * 4;
  static constexpr uint32_t kStageBytes = kWBytes + kXBytes + kSWBytes + kSXBytes;
  static constexpr uint32_t kRedBytes = kWK > 1 ? (kWK - 1) * kWN * 32 * kNT * 4 * 4 : 0;
  static constexpr uint32_t kPipeBytes = kStages * kStageBytes;
  static constexpr uint32_t kSmemBytes = kPipeBytes > kRedBytes ? kPipeBytes : kRedBytes;
  static_assert(kMT % 8 == 0 && kMT <= 128, "token tile");
  static_assert(kStages >= 2, "stages");
};

template <uint32_t kWN, uint32_t kWK, uint32_t kMT, uint32_t kStages>
__global__ void __launch_bounds__(kWN * kWK * 32) sm120_mxfp8_smallm_kernel(
    bf16_t* __restrict__ out,
    const uint8_t* __restrict__ x,
    const uint8_t* __restrict__ sx,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ sw,
    uint32_t M,
    uint32_t N,
    uint32_t K) {
  using Cfg = Mxfp8SmallMCfg<kWN, kWK, kMT, kStages>;
  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid / 32;
  const uint32_t lane = tid % 32;
  const uint32_t wn = warp / kWK;
  const uint32_t wk = warp % kWK;
  const uint32_t n0 = blockIdx.x * Cfg::kRows;
  const uint32_t KB = K / 32;
  const uint32_t iters = K / Cfg::kRowBytes;

  auto load_stage = [&](uint32_t it, uint32_t slot) {
    const uint32_t st = smem_base + slot * Cfg::kStageBytes;
    const uint32_t k0 = it * Cfg::kRowBytes;
    constexpr uint32_t kCols = Cfg::kRowBytes / 16;
    for (uint32_t i = tid; i < Cfg::kRows * kCols; i += Cfg::kThreads) {
      const uint32_t r = i / kCols, c = i % kCols;
      mx_cp_async_16(st + mx_swz<Cfg::kRowBytes>(r, c), w + size_t(n0 + r) * K + k0 + c * 16, 16);
    }
    const uint32_t xs = st + Cfg::kWBytes;
    for (uint32_t i = tid; i < kMT * kCols; i += Cfg::kThreads) {
      const uint32_t r = i / kCols, c = i % kCols;
      const bool ok = r < M;
      mx_cp_async_16(xs + mx_swz<Cfg::kRowBytes>(r, c), x + size_t(ok ? r : 0) * K + k0 + c * 16, ok ? 16 : 0);
    }
    const uint32_t kb0 = k0 / 32;
    const uint32_t sws = xs + Cfg::kXBytes;
    for (uint32_t i = tid; i < Cfg::kRows * kWK; i += Cfg::kThreads) {
      const uint32_t r = i / kWK, q = i % kWK;
      mx_cp_async_4(sws + i * 4, sw + size_t(n0 + r) * KB + kb0 + q * kKBPerChunk, 4);
    }
    const uint32_t sxs = sws + Cfg::kSWBytes;
    for (uint32_t i = tid; i < kMT * kWK; i += Cfg::kThreads) {
      const uint32_t r = i / kWK, q = i % kWK;
      const bool ok = r < M;
      mx_cp_async_4(sxs + i * 4, sx + size_t(ok ? r : 0) * KB + kb0 + q * kKBPerChunk, ok ? 4 : 0);
    }
  };

  float acc[Cfg::kNT][4];
#pragma unroll
  for (uint32_t t = 0; t < Cfg::kNT; ++t) {
    acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.0f;
  }
  const uint32_t ntiles = (M + 7) / 8;

#pragma unroll
  for (uint32_t s = 0; s < kStages - 1; ++s) {
    if (s < iters) load_stage(s, s);
    mx_cp_async_commit();
  }

  // A-scale row of this lane (see SFALayout of SM120_16x8x32_TN_VS), B-scale token.
  const uint32_t a_row = wn * 16 + (lane & 1) * 8 + (lane >> 2);
  const uint32_t b_tok = lane >> 2;
  // ldmatrix row/column of this lane: matrices {rows 0-7, rows 8-15} x {col 2j, 2j+1}.
  const uint32_t lm_row = (lane & 7) + ((lane >> 3) & 1) * 8;
  const uint32_t lm_col = lane >> 4;

  for (uint32_t it = 0; it < iters; ++it) {
    mx_cp_async_wait<kStages - 2>();
    __syncthreads();
    {
      const uint32_t nxt = it + kStages - 1;
      if (nxt < iters) load_stage(nxt, nxt % kStages);
      mx_cp_async_commit();
    }
    const uint32_t slot = it % kStages;
    const uint32_t st = smem_base + slot * Cfg::kStageBytes;
    const uint32_t xs = st + Cfg::kWBytes;
    const uint8_t* sws = smem + slot * Cfg::kStageBytes + Cfg::kWBytes + Cfg::kXBytes;
    const uint8_t* sxs = sws + Cfg::kSWBytes;
    const uint32_t sa4 = *reinterpret_cast<const uint32_t*>(sws + (a_row * kWK + wk) * 4);
    const uint32_t c0 = wk * (kKT / 16);
#pragma unroll
    for (uint32_t j = 0; j < kKBPerChunk; ++j) {
      uint32_t a[4];
      // lanes 0-15 -> col 2j, lanes 16-31 -> col 2j+1; rows (lane&15).
      mx_ldmatrix_x4(st + mx_swz<Cfg::kRowBytes>(wn * 16 + lm_row, c0 + 2 * j + lm_col), a[0], a[1], a[2], a[3]);
      const uint32_t sa = (sa4 >> (8 * j)) & 0xff;
#pragma unroll
      for (uint32_t t = 0; t < Cfg::kNT; t += 2) {
        if (t < ntiles) {
          // matrices: (tile t, col 2j), (tile t, col 2j+1), (tile t+1, col 2j), (tile t+1, col 2j+1)
          const uint32_t tt = t + (lane >> 4);
          const uint32_t xr = tt * 8 + (lane & 7);
          const uint32_t xc = c0 + 2 * j + ((lane >> 3) & 1);
          uint32_t b[4];
          if (t + 1 < Cfg::kNT) {
            mx_ldmatrix_x4(xs + mx_swz<Cfg::kRowBytes>(xr, xc), b[0], b[1], b[2], b[3]);
          } else {
            mx_ldmatrix_x4(xs + mx_swz<Cfg::kRowBytes>(t * 8 + (lane & 7), xc), b[0], b[1], b[2], b[3]);
          }
          const uint32_t sb4 = *reinterpret_cast<const uint32_t*>(sxs + ((t * 8 + b_tok) * kWK + wk) * 4);
          mx_mma(acc[t], a, b[0], b[1], sa, (sb4 >> (8 * j)) & 0xff);
          if (t + 1 < Cfg::kNT && t + 1 < ntiles) {
            const uint32_t sb4n = *reinterpret_cast<const uint32_t*>(sxs + (((t + 1) * 8 + b_tok) * kWK + wk) * 4);
            mx_mma(acc[t + 1], a, b[2], b[3], sa, (sb4n >> (8 * j)) & 0xff);
          }
        }
      }
    }
  }

  if constexpr (kWK > 1) {
    mx_cp_async_wait<0>();
    __syncthreads();
    float* red = reinterpret_cast<float*>(smem);
    if (wk > 0) {
      float* dst = red + (((wk - 1) * kWN + wn) * 32 + lane) * Cfg::kNT * 4;
#pragma unroll
      for (uint32_t t = 0; t < Cfg::kNT; ++t)
#pragma unroll
        for (uint32_t e = 0; e < 4; ++e) dst[t * 4 + e] = acc[t][e];
    }
    __syncthreads();
    if (wk > 0) return;
#pragma unroll 1
    for (uint32_t q = 1; q < kWK; ++q) {
      const float* src = red + (((q - 1) * kWN + wn) * 32 + lane) * Cfg::kNT * 4;
#pragma unroll
      for (uint32_t t = 0; t < Cfg::kNT; ++t)
#pragma unroll
        for (uint32_t e = 0; e < 4; ++e) acc[t][e] += src[t * 4 + e];
    }
  }

  const uint32_t row = n0 + wn * 16 + (lane >> 2);
#pragma unroll
  for (uint32_t t = 0; t < Cfg::kNT; ++t) {
    const uint32_t tok = t * 8 + (lane & 3) * 2;
#pragma unroll
    for (uint32_t e = 0; e < 4; ++e) {
      const uint32_t m = tok + (e & 1);
      const uint32_t n = row + (e >> 1) * 8;
      if (m < M) out[size_t(m) * N + n] = cast<bf16_t>(acc[t][e]);
    }
  }
}

template <uint32_t kWN, uint32_t kWK, uint32_t kMT, uint32_t kStages>
struct Sm120Mxfp8SmallMKernel {
  using Cfg = Mxfp8SmallMCfg<kWN, kWK, kMT, kStages>;

  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView sx,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView sw,
      const tvm::ffi::TensorView out) {
    using namespace host;

    auto M = SymbolicSize{"num_tokens"};
    auto N = SymbolicSize{"n"};
    auto K = SymbolicSize{"k"};
    auto KB = SymbolicSize{"k_blocks"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, K}).with_dtype<fp8_e4m3_t>().with_device(device).verify(x);
    TensorMatcher({M, KB}).with_dtype<uint8_t>().with_device(device).verify(sx);
    TensorMatcher({N, K}).with_dtype<fp8_e4m3_t>().with_device(device).verify(w);
    TensorMatcher({N, KB}).with_dtype<uint8_t>().with_device(device).verify(sw);
    TensorMatcher({M, N}).with_dtype<bf16_t>().with_device(device).verify(out);
    const auto m = static_cast<uint32_t>(M.unwrap());
    const auto n = static_cast<uint32_t>(N.unwrap());
    const auto k = static_cast<uint32_t>(K.unwrap());
    RuntimeCheck(KB.unwrap() * 32 == k, "scale columns must be K/32");
    RuntimeCheck(m >= 1 && m <= kMT, "M exceeds token tile");
    RuntimeCheck(n % Cfg::kRows == 0, "N must be a multiple of the CTA row tile");
    RuntimeCheck(k % Cfg::kRowBytes == 0, "K must be a multiple of the stage K");

    auto kernel = sm120_mxfp8_smallm_kernel<kWN, kWK, kMT, kStages>;
    if constexpr (Cfg::kSmemBytes > 48u * 1024u) {
      static bool attr_set = [&] {
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Cfg::kSmemBytes);
        return true;
      }();
      (void)attr_set;
    }
    LaunchKernel(n / Cfg::kRows, Cfg::kThreads, device.unwrap(), Cfg::kSmemBytes)(
        kernel,
        static_cast<bf16_t*>(out.data_ptr()),
        static_cast<const uint8_t*>(x.data_ptr()),
        static_cast<const uint8_t*>(sx.data_ptr()),
        static_cast<const uint8_t*>(w.data_ptr()),
        static_cast<const uint8_t*>(sw.data_ptr()),
        m,
        n,
        k);
  }
};

}  // namespace sglang
