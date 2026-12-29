"""NVIDIA GPU backend: parallel loops become CUDA kernels run through CuPy.

Kernels are compiled by CuPy's ``RawKernel`` (NVRTC), so the only requirements
are a CUDA-capable GPU, its driver, and the ``cupy`` package matching the
installed CUDA version - no ``nvcc`` and no build step.

Setting ``PARAKEET_CUDA_SIMULATE=1`` swaps the GPU for a *simulator* that
compiles the very same kernel source with the host C++ compiler and executes
its thread grid on the CPU.  It exists so the code generator can be tested on
machines without NVIDIA hardware; it is not a way to run CUDA code fast.
"""

from __future__ import annotations

import ctypes
import math
import os
import re
import shutil
import struct
import sys
import threading
import time

import numpy as np

from ..compilation import cache_worker_initializer, cuda_preparation, record_cache_event
from ..config import config
from ..errors import BackendUnavailable, InternalError
from ..ndtypes import BufType, ScalarType
from ..syntax import ir
from ..target import TargetProfile, cuda_arch_capabilities
from . import runtime_c, toolchain
from .cfamily import CFamilyEmitter, Unsupported, defined_vars
from .cuda_rt import (
  MAX_BUFS,
  MAX_SCALARS,
  MAX_TILED_DIMS,
  MAX_TMA_OPS,
  MAX_VARIANTS,
  ParakeetCuKDesc,
  try_load_native_cuda_rt,
)
from .device import (
  SYNTHETIC_BASE,
  BoundPins,
  DeviceArray,
  DeviceBase,
  DeviceHook,
  DevicePlanner,
  KernelPlan,
  NativeDeviceBuffer,
  _Resident,
  ctype_of,
  make_runtime_error,
  merge_regions,
  spec_uid,
  untouched_regions,
)
from .gpu_schedule import GilbertLutCache, GilbertLutEntry, cuda_sm_occupancy_limits, select_tiled_variant_py
from .kernel_lower_collectives import (
  generate_column_reduce_cuda_kernel,
  generate_warp_reduce_cuda_kernel,
)
from .kernel_lower_monoidal import generate_monoidal_gpu_kernel
from .kernel_lower_tiled import (
  BLOCK_THREADS,
  generate_tiled_gpu_kernel,
)
from .ptx import bundle_ptx_module, default_ptx_version_for_arch, emit_ptx_entry_body, verify_ptx

BLOCK = 256

_SPLITK_REDUCE_CUDA = (
  'extern "C" __global__ void parakeet_splitk_reduce_f32('
  "float* __restrict__ dst, const float* __restrict__ ws, long long numel, long long sk) {\n"
  "  long long i = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;\n"
  "  if (i >= numel) return;\n"
  "  float acc = ws[i];\n"
  "  for (long long s = 1; s < sk; ++s) acc += ws[s * numel + i];\n"
  "  dst[i] = acc;\n"
  "}\n"
)

_RADIX_ARGSORT_CUDA = r"""
#ifndef PARAKEET_CUDA_SIMULATE
template <typename T>
__device__ __forceinline__ T parakeet_radix_shfl_down(T v, int delta) {
  return __shfl_down_sync(0xffffffffu, v, delta);
}
template <typename T>
__device__ __forceinline__ T parakeet_radix_shfl_up(T v, int delta) {
  return __shfl_up_sync(0xffffffffu, v, delta);
}
#else
template <typename T>
__device__ __forceinline__ T parakeet_radix_shfl_down(T v, int delta) {
  return parakeet_shfl_down(v, delta);
}
template <typename T>
__device__ __forceinline__ T parakeet_radix_shfl_up(T v, int delta) {
  return parakeet_shfl_up(v, delta);
}
#endif

__device__ __forceinline__ unsigned long long parakeet_cu_radix_key(
    const unsigned char* base, long long idx, int dtype) {
  switch (dtype) {
    case 0: return base[idx] ? 1ULL : 0ULL;
    case 1: return (unsigned long long)((unsigned char)(base[idx] ^ 0x80u));
    case 2: return (unsigned long long)base[idx];
    case 3: return (unsigned long long)((unsigned short)(((const unsigned short*)base)[idx] ^ 0x8000u));
    case 4: return (unsigned long long)((const unsigned short*)base)[idx];
    case 5: return (unsigned long long)(((const unsigned int*)base)[idx] ^ 0x80000000u);
    case 6: return (unsigned long long)((const unsigned int*)base)[idx];
    case 7: return ((const unsigned long long*)base)[idx] ^ 0x8000000000000000ULL;
    case 8: return ((const unsigned long long*)base)[idx];
    case 9: {
      unsigned int u = ((const unsigned int*)base)[idx];
      if (u == 0x80000000u) u = 0u;
      if ((u & 0x7fffffffu) > 0x7f800000u) return 0xffffffffULL;
      return (unsigned long long)(u ^ ((u & 0x80000000u) ? 0xffffffffu : 0x80000000u));
    }
    case 11: {
      unsigned short u = ((const unsigned short*)base)[idx];
      if (u == 0x8000u) u = 0u;
      if ((u & 0x7fffu) > 0x7c00u) return 0xffffULL;
      return (unsigned long long)(unsigned short)(u ^ ((u & 0x8000u) ? 0xffffu : 0x8000u));
    }
    case 12: {
      unsigned short u = ((const unsigned short*)base)[idx];
      if (u == 0x8000u) u = 0u;
      if ((u & 0x7fffu) > 0x7f80u) return 0xffffULL;
      return (unsigned long long)(unsigned short)(u ^ ((u & 0x8000u) ? 0xffffu : 0x8000u));
    }
    default: {
      unsigned long long u = ((const unsigned long long*)base)[idx];
      if (u == 0x8000000000000000ULL) u = 0ULL;
      if ((u & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL) return 0xffffffffffffffffULL;
      return u ^ ((u & 0x8000000000000000ULL) ? 0xffffffffffffffffULL : 0x8000000000000000ULL);
    }
  }
}

extern "C" __global__ void parakeet_cu_radix_init(
    const unsigned char* __restrict__ data,
    long long data_off,
    long long data_stride,
    int dtype,
    unsigned int n,
    unsigned long long* __restrict__ keys_out,
    unsigned long long* __restrict__ diff_out) {
  __shared__ unsigned long long s_ref;
  __shared__ unsigned long long s_warp[8];
  unsigned int tid = threadIdx.x;
  if (tid == 0u) {
    s_ref = parakeet_cu_radix_key(data, data_off, dtype);
  }
  __syncthreads();
  unsigned long long ref = s_ref;
  unsigned int base = blockIdx.x * 2048u;
  unsigned long long d = 0ULL;
  #pragma unroll
  for (unsigned int j = 0u; j < 8u; ++j) {
    unsigned int i = base + j * 256u + tid;
    if (i < n) {
      unsigned long long k = parakeet_cu_radix_key(data, data_off + (long long)i * data_stride, dtype);
      keys_out[i] = k;
      d |= (k ^ ref);
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    d |= parakeet_radix_shfl_down(d, off);
  }
  if ((tid & 31u) == 0u) s_warp[tid >> 5] = d;
  __syncthreads();
  if (tid < 32u) {
    unsigned long long wd = (tid < 8u) ? s_warp[tid] : 0ULL;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      wd |= parakeet_radix_shfl_down(wd, off);
    }
    if (tid == 0u && wd != 0ULL) atomicOr(diff_out, wd);
  }
}

extern "C" __global__ void parakeet_cu_radix_iota(long long* __restrict__ out, unsigned int n) {
  unsigned int base = blockIdx.x * 2048u;
  unsigned int tid = threadIdx.x;
  #pragma unroll
  for (unsigned int j = 0u; j < 8u; ++j) {
    unsigned int i = base + j * 256u + tid;
    if (i < n) out[i] = (long long)i;
  }
}

extern "C" __global__ void parakeet_cu_radix_hist8(
    const unsigned long long* __restrict__ keys_in,
    unsigned int n,
    unsigned int shift,
    unsigned int nblocks,
    unsigned int* __restrict__ hist_out) {
  __shared__ unsigned int s_hist[4][256];
  unsigned int tid = threadIdx.x;
  unsigned int bank = tid & 3u;
  s_hist[0][tid] = 0u;
  s_hist[1][tid] = 0u;
  s_hist[2][tid] = 0u;
  s_hist[3][tid] = 0u;
  __syncthreads();
  unsigned int base = blockIdx.x * 2048u;
  #pragma unroll
  for (unsigned int j = 0u; j < 8u; ++j) {
    unsigned int i = base + j * 256u + tid;
    if (i < n) {
      unsigned int d = (unsigned int)((keys_in[i] >> shift) & 255u);
      atomicAdd(&s_hist[bank][d], 1u);
    }
  }
  __syncthreads();
  unsigned int tot = s_hist[0][tid] + s_hist[1][tid] + s_hist[2][tid] + s_hist[3][tid];
  hist_out[tid * nblocks + blockIdx.x] = tot;
}

extern "C" __global__ void parakeet_cu_scan_blk(
    unsigned int* __restrict__ data,
    unsigned int len,
    unsigned int* __restrict__ block_sums) {
  __shared__ unsigned int s_warp[8];
  unsigned int tid = threadIdx.x;
  unsigned int warp = tid >> 5;
  unsigned int lane = tid & 31u;
  unsigned int tbase = blockIdx.x * 1024u + tid * 4u;
  unsigned int v0 = (tbase < len) ? data[tbase] : 0u;
  unsigned int v1 = (tbase + 1u < len) ? data[tbase + 1u] : 0u;
  unsigned int v2 = (tbase + 2u < len) ? data[tbase + 2u] : 0u;
  unsigned int v3 = (tbase + 3u < len) ? data[tbase + 3u] : 0u;
  unsigned int tot = v0 + v1 + v2 + v3;
  unsigned int x = tot;
  #pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    unsigned int y = parakeet_radix_shfl_up(x, off);
    if (lane >= (unsigned int)off) x += y;
  }
  if (lane == 31u) s_warp[warp] = x;
  __syncthreads();
  if (warp == 0u) {
    unsigned int w_orig = (lane < 8u) ? s_warp[lane] : 0u;
    unsigned int w = w_orig;
    #pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
      unsigned int y = parakeet_radix_shfl_up(w, off);
      if (lane >= (unsigned int)off) w += y;
    }
    if (lane == 7u && block_sums != 0) block_sums[blockIdx.x] = w;
    if (lane < 8u) s_warp[lane] = w - w_orig;
  }
  __syncthreads();
  unsigned int p = (x - tot) + s_warp[warp];
  if (tbase < len) data[tbase] = p;
  if (tbase + 1u < len) data[tbase + 1u] = p + v0;
  if (tbase + 2u < len) data[tbase + 2u] = p + v0 + v1;
  if (tbase + 3u < len) data[tbase + 3u] = p + v0 + v1 + v2;
}

extern "C" __global__ void parakeet_cu_scan_add(
    unsigned int* __restrict__ data,
    unsigned int len,
    const unsigned int* __restrict__ block_offsets) {
  unsigned int off_v = block_offsets[blockIdx.x];
  unsigned int bbase = blockIdx.x * 1024u;
  unsigned int tid = threadIdx.x;
  #pragma unroll
  for (unsigned int j = 0u; j < 4u; ++j) {
    unsigned int i = bbase + j * 256u + tid;
    if (i < len) data[i] += off_v;
  }
}

union ParakeetRadixAux {
  unsigned int idx[2048];
  unsigned short tbase[16][257];
};

extern "C" __global__ void parakeet_cu_radix_scatter8(
    const unsigned long long* __restrict__ keys_in,
    unsigned long long* __restrict__ keys_out,
    const unsigned int* __restrict__ idx_in,
    unsigned int* __restrict__ idx_out,
    long long* __restrict__ final_out,
    const unsigned int* __restrict__ hist_offsets,
    unsigned int n,
    unsigned int shift,
    unsigned int nblocks,
    int is_first,
    int is_last) {
  __shared__ unsigned long long s_keys[2048];
  __shared__ unsigned int s_packed[2048];
  __shared__ ParakeetRadixAux u_aux;
  __shared__ unsigned int s_nib_tot[16];
  __shared__ unsigned int s_nib_off[16];
  __shared__ unsigned int s_digit_start[256];
  __shared__ unsigned int s_global_off[256];

  unsigned int tid = threadIdx.x;
  unsigned int base = blockIdx.x * 2048u;
  unsigned int count = (base < n) ? ((n - base < 2048u) ? (n - base) : 2048u) : 0u;
  unsigned int row = tid >> 4;
  unsigned int lane16 = tid & 15u;

  #pragma unroll
  for (unsigned int j = 0u; j < 8u; ++j) {
    unsigned int lp = j * 256u + tid;
    if (lp < count) {
      unsigned long long k = keys_in[base + lp];
      unsigned int d = (unsigned int)((k >> shift) & 255u);
      if (!is_last) s_keys[lp] = k;
      s_packed[lp] = (d << 12) | lp;
    }
  }
  __syncthreads();

  #pragma unroll
  for (int sub = 0; sub < 2; ++sub) {
    unsigned int nib_shift = (sub == 0) ? 12u : 16u;
    unsigned int p[8];
    unsigned short cnt[16];
    #pragma unroll
    for (int b = 0; b < 16; ++b) cnt[b] = 0u;
    #pragma unroll
    for (unsigned int r = 0u; r < 8u; ++r) {
      unsigned int idx = tid * 8u + r;
      if (idx < count) {
        unsigned int pv = s_packed[idx];
        p[r] = pv;
        cnt[(pv >> nib_shift) & 15u]++;
      } else {
        p[r] = 0xFFFFFFFFu;
      }
    }
    #pragma unroll
    for (int b = 0; b < 16; ++b) u_aux.tbase[b][tid] = cnt[b];
    __syncthreads();

    unsigned int sum16 = 0u;
    unsigned int col0 = lane16 * 16u;
    #pragma unroll
    for (unsigned int k = 0u; k < 16u; ++k) sum16 += (unsigned int)u_aux.tbase[row][col0 + k];
    unsigned int x16 = sum16;
    #pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
      unsigned int y16 = parakeet_radix_shfl_up(x16, off);
      if (lane16 >= (unsigned int)off) x16 += y16;
    }
    unsigned int prefix16 = x16 - sum16;
    if (lane16 == 15u) s_nib_tot[row] = x16;
    __syncthreads();

    if (tid < 32u) {
      unsigned int v = (tid < 16u) ? s_nib_tot[tid] : 0u;
      unsigned int xv = v;
      #pragma unroll
      for (int off = 1; off < 16; off <<= 1) {
        unsigned int yv = parakeet_radix_shfl_up(xv, off);
        if (tid >= (unsigned int)off) xv += yv;
      }
      if (tid < 16u) s_nib_off[tid] = xv - v;
    }
    __syncthreads();

    unsigned short running = (unsigned short)(s_nib_off[row] + prefix16);
    #pragma unroll
    for (unsigned int k = 0u; k < 16u; ++k) {
      unsigned short c = u_aux.tbase[row][col0 + k];
      u_aux.tbase[row][col0 + k] = running;
      running = (unsigned short)(running + c);
    }
    __syncthreads();

    unsigned short base_off[16];
    #pragma unroll
    for (int b = 0; b < 16; ++b) base_off[b] = u_aux.tbase[b][tid];
    #pragma unroll
    for (unsigned int r = 0u; r < 8u; ++r) {
      unsigned int pv = p[r];
      if (pv != 0xFFFFFFFFu) {
        unsigned int nib = (pv >> nib_shift) & 15u;
        s_packed[base_off[nib]++] = pv;
      }
    }
    __syncthreads();
  }

  s_global_off[tid] = hist_offsets[tid * nblocks + blockIdx.x];
  #pragma unroll
  for (unsigned int j = 0u; j < 8u; ++j) {
    unsigned int rank = j * 256u + tid;
    if (rank < count) {
      unsigned int d = (s_packed[rank] >> 12) & 255u;
      if (rank == 0u || (((s_packed[rank - 1u] >> 12) & 255u) != d)) {
        s_digit_start[d] = rank;
      }
      if (!is_first) {
        u_aux.idx[rank] = idx_in[base + rank];
      }
    }
  }
  __syncthreads();

  #pragma unroll
  for (unsigned int j = 0u; j < 8u; ++j) {
    unsigned int rank = j * 256u + tid;
    if (rank < count) {
      unsigned int pv = s_packed[rank];
      unsigned int d = (pv >> 12) & 255u;
      unsigned int lp = pv & 2047u;
      unsigned int dst = s_global_off[d] + (rank - s_digit_start[d]);
      unsigned int orig_i = is_first ? (base + lp) : u_aux.idx[lp];
      if (is_last) {
        final_out[dst] = (long long)orig_i;
      } else {
        keys_out[dst] = s_keys[lp];
        idx_out[dst] = orig_i;
      }
    }
  }
}
"""

_RADIX_ARGSORT_FN_NAMES = (
  "parakeet_cu_radix_init",
  "parakeet_cu_radix_iota",
  "parakeet_cu_radix_hist8",
  "parakeet_cu_scan_blk",
  "parakeet_cu_scan_add",
  "parakeet_cu_radix_scatter8",
)


def _cu_fn_ptr(fn) -> int:
  if fn is None:
    return 0
  fn_ptr = getattr(fn, "ptr", None)
  if fn_ptr is None:
    kern = getattr(fn, "kernel", None)
    if kern is None and hasattr(fn, "compile"):
      fn.compile()
      kern = getattr(fn, "kernel", None)
    fn_ptr = getattr(kern, "ptr", None) if kern is not None else None
  return int(fn_ptr) if fn_ptr else 0


_CUDA_TYPES = {
    "bool": "bool", "int8": "signed char", "int16": "short", "int32": "int", "int64": "long long",
    "uint8": "unsigned char", "uint16": "unsigned short", "uint32": "unsigned int",
    "uint64": "unsigned long long", "float32": "float", "float64": "double",
    "float16": "unsigned short", "bfloat16": "unsigned short",
}  # fmt: skip

_CUDA_PRELUDE_HEAD = r"""
#define int8_t signed char
#define int16_t short
#define int32_t int
#define int64_t long long
#define uint8_t unsigned char
#define uint16_t unsigned short
#define uint32_t unsigned int
#define uint64_t unsigned long long
#undef INT64_C
#undef UINT64_C
#undef INT64_MIN
#define INT64_C(x) (x##LL)
#define UINT64_C(x) (x##ULL)
#define INT64_MIN (-9223372036854775807LL - 1LL)
#undef INFINITY
#undef NAN
#define INFINITY (1e300 * 1e300)
#define NAN (INFINITY - INFINITY)
#define PARAKEET_INLINE __device__ __forceinline__
#ifdef PARAKEET_CUDA_SIMULATE
#define PARAKEET_LINALG_FN static
#else
#define PARAKEET_LINALG_FN __device__ static
#endif
#define PARAKEET_LINALG_PTR
"""

_CUDA_PRELUDE_FLOORDIV = r"""
/* Dynamic extents commonly fit in 32 bits. Keep signed Python floor
   semantics for negative values and the entire 64-bit domain. */
PARAKEET_INLINE int64_t parakeet_cuda_floordiv(int64_t a, int64_t b) {
  if (b > 0) {
    uint64_t d = (uint64_t)b;
#ifdef __CUDA_ARCH__
    if ((d & (d - 1)) == 0) return a >> (__ffsll((long long)d) - 1);
#elif defined(_MSC_VER) && !defined(__clang__)
    if ((d & (d - 1)) == 0) { int s = 0; uint64_t t = d; while ((t & 1u) == 0u) { t >>= 1; s++; } return a >> s; }
#else
    if ((d & (d - 1)) == 0) return a >> __builtin_ctzll((unsigned long long)d);
#endif
    if (((uint64_t)a | d) <= 0xffffffffULL) return (uint32_t)a / (uint32_t)d;
  }
  return parakeet_floordiv_int64(a, b);
}
PARAKEET_INLINE int64_t parakeet_cuda_mod(int64_t a, int64_t b) {
  if (b > 0) {
    uint64_t d = (uint64_t)b;
    if ((d & (d - 1)) == 0) return (int64_t)((uint64_t)a & (d - 1));
    if (((uint64_t)a | d) <= 0xffffffffULL) return (uint32_t)a % (uint32_t)d;
  }
  return parakeet_mod_int64(a, b);
}
#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
PARAKEET_INLINE float parakeet_tanhf(float x) {
  float y;
  asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
#else
PARAKEET_INLINE float parakeet_tanhf(float x) { return tanhf(x); }
#endif
"""

_CUDA_PRELUDE_FAIL_AND_MACROS = r"""
__device__ void parakeet_fail(int* flag, long long* info, int id, long long a0, long long a1, long long a2, long long a3) {
  if (atomicCAS(flag, 0, id + 1) == 0) {
    info[0] = a0; info[1] = a1; info[2] = a2; info[3] = a3;
  }
}
#ifndef PARAKEET_CUDA_SIMULATE
#define PARAKEET_EXTERN_SMEM(name) extern __shared__ __align__(16) float name[]
#define PARAKEET_EXTERN_SMEM_ALIGNED(name, align_bytes) extern __shared__ __align__(align_bytes) float name[]
#define PARAKEET_LAUNCH_BOUNDS(t, b) __launch_bounds__(t, b)
#endif
"""

_CUDA_PRELUDE_SHFL_ATOMIC = r"""
#ifndef PARAKEET_CUDA_SIMULATE
template <typename T>
__device__ __forceinline__ T parakeet_shfl_down(T v, int delta) {
  return __shfl_down_sync(0xffffffffu, v, delta);
}
__device__ __forceinline__ bool parakeet_shfl_down(bool v, int delta) {
  return __shfl_down_sync(0xffffffffu, (int)v, delta) != 0;
}
__device__ __forceinline__ int8_t parakeet_shfl_down(int8_t v, int delta) {
  return (int8_t)__shfl_down_sync(0xffffffffu, (int)v, delta);
}
__device__ __forceinline__ uint8_t parakeet_shfl_down(uint8_t v, int delta) {
  return (uint8_t)__shfl_down_sync(0xffffffffu, (int)v, delta);
}
__device__ __forceinline__ int16_t parakeet_shfl_down(int16_t v, int delta) {
  return (int16_t)__shfl_down_sync(0xffffffffu, (int)v, delta);
}
__device__ __forceinline__ uint16_t parakeet_shfl_down(uint16_t v, int delta) {
  return (uint16_t)__shfl_down_sync(0xffffffffu, (int)v, delta);
}
__device__ __forceinline__ unsigned int parakeet_popc32(unsigned int x) {
  return (unsigned int)__popc(x);
}
template <typename T>
__device__ __forceinline__ T parakeet_shfl_up(T v, int delta) {
  return __shfl_up_sync(0xffffffffu, v, delta);
}
__device__ __forceinline__ bool parakeet_shfl_up(bool v, int delta) {
  return __shfl_up_sync(0xffffffffu, (int)v, delta) != 0;
}
__device__ __forceinline__ int8_t parakeet_shfl_up(int8_t v, int delta) {
  return (int8_t)__shfl_up_sync(0xffffffffu, (int)v, delta);
}
__device__ __forceinline__ uint8_t parakeet_shfl_up(uint8_t v, int delta) {
  return (uint8_t)__shfl_up_sync(0xffffffffu, (int)v, delta);
}
__device__ __forceinline__ int16_t parakeet_shfl_up(int16_t v, int delta) {
  return (int16_t)__shfl_up_sync(0xffffffffu, (int)v, delta);
}
__device__ __forceinline__ uint16_t parakeet_shfl_up(uint16_t v, int delta) {
  return (uint16_t)__shfl_up_sync(0xffffffffu, (int)v, delta);
}
template <typename T>
__device__ __forceinline__ T parakeet_shfl_xor(T v, int lane_mask) {
  return __shfl_xor_sync(0xffffffffu, v, lane_mask);
}
template <typename T>
__device__ __forceinline__ T parakeet_shfl_bcast(T v, int src_lane) {
  return __shfl_sync(0xffffffffu, v, src_lane);
}
__device__ __forceinline__ bool parakeet_shfl_bcast(bool v, int src_lane) {
  return __shfl_sync(0xffffffffu, (int)v, src_lane) != 0;
}
__device__ __forceinline__ int8_t parakeet_shfl_bcast(int8_t v, int src_lane) {
  return (int8_t)__shfl_sync(0xffffffffu, (int)v, src_lane);
}
__device__ __forceinline__ uint8_t parakeet_shfl_bcast(uint8_t v, int src_lane) {
  return (uint8_t)__shfl_sync(0xffffffffu, (int)v, src_lane);
}
__device__ __forceinline__ int16_t parakeet_shfl_bcast(int16_t v, int src_lane) {
  return (int16_t)__shfl_sync(0xffffffffu, (int)v, src_lane);
}
__device__ __forceinline__ uint16_t parakeet_shfl_bcast(uint16_t v, int src_lane) {
  return (uint16_t)__shfl_sync(0xffffffffu, (int)v, src_lane);
}
__device__ __forceinline__ int parakeet_atomic_load_acquire(int* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  int r;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(r) : "l"(p) : "memory");
  return r;
#else
  int r = atomicAdd(p, 0);
  __threadfence();
  return r;
#endif
}
__device__ __forceinline__ void parakeet_atomic_store_release(int* p, int v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
  __threadfence();
  atomicExch(p, v);
#endif
}
template <typename T>
__device__ __forceinline__ T parakeet_load_coherent(const T* p) {
  return *(const volatile T*)p;
}
__device__ __forceinline__ unsigned int parakeet_ballot_sync(int pred) {
  return __ballot_sync(0xffffffffu, pred);
}
__device__ __forceinline__ int parakeet_syncthreads_or(int pred) {
  return __syncthreads_or(pred);
}
__device__ __forceinline__ int parakeet_syncthreads_and(int pred) {
  return __syncthreads_and(pred);
}
__device__ __forceinline__ float parakeet_exp2_approx_f32(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
#endif
"""

_CUDA_PRELUDE_MMA_CPASYNC = r"""
#ifndef PARAKEET_CUDA_SIMULATE
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void parakeet_cp_async_16(void* smem_ptr, const void* gmem_ptr) {
  unsigned int s;
  asm("{\n .reg .u64 smem64;\n cvta.to.shared.u64 smem64, %1;\n cvt.u32.u64 %0, smem64;\n}\n" : "=r"(s) : "l"(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem_ptr) : "memory");
}
__device__ __forceinline__ void parakeet_cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
__device__ __forceinline__ void parakeet_cp_async_wait() {
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}
__device__ __forceinline__ void parakeet_cp_async_wait_1() {
  asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void parakeet_cp_async_wait_n() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
template <>
__device__ __forceinline__ void parakeet_cp_async_wait_n<0>() {
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}
template <>
__device__ __forceinline__ void parakeet_cp_async_wait_n<1>() {
  asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}
template <>
__device__ __forceinline__ void parakeet_cp_async_wait_n<2>() {
  asm volatile("cp.async.wait_group 2;\n" ::: "memory");
}
template <>
__device__ __forceinline__ void parakeet_cp_async_wait_n<3>() {
  asm volatile("cp.async.wait_group 3;\n" ::: "memory");
}
template <>
__device__ __forceinline__ void parakeet_cp_async_wait_n<4>() {
  asm volatile("cp.async.wait_group 4;\n" ::: "memory");
}
template <>
__device__ __forceinline__ void parakeet_cp_async_wait_n<5>() {
  asm volatile("cp.async.wait_group 5;\n" ::: "memory");
}
template <>
__device__ __forceinline__ void parakeet_cp_async_wait_n<6>() {
  asm volatile("cp.async.wait_group 6;\n" ::: "memory");
}
template <>
__device__ __forceinline__ void parakeet_cp_async_wait_n<7>() {
  asm volatile("cp.async.wait_group 7;\n" ::: "memory");
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ void parakeet_mbarrier_init(unsigned long long* mbar, unsigned int count) {
  unsigned int s;
  asm("{\n .reg .u64 smem64;\n cvta.to.shared.u64 smem64, %1;\n cvt.u32.u64 %0, smem64;\n}\n" : "=r"(s) : "l"(mbar));
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(s), "r"(count) : "memory");
}
__device__ __forceinline__ void parakeet_mbarrier_arrive_cp_async(unsigned long long* mbar) {
  unsigned int s;
  asm("{\n .reg .u64 smem64;\n cvta.to.shared.u64 smem64, %1;\n cvt.u32.u64 %0, smem64;\n}\n" : "=r"(s) : "l"(mbar));
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(s) : "memory");
}
__device__ __forceinline__ void parakeet_mbarrier_inval(unsigned long long* mbar) {
  unsigned int s;
  asm("{\n .reg .u64 smem64;\n cvta.to.shared.u64 smem64, %1;\n cvt.u32.u64 %0, smem64;\n}\n" : "=r"(s) : "l"(mbar));
  asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n" :: "r"(s) : "memory");
}
__device__ __forceinline__ void parakeet_mbarrier_wait(unsigned long long* mbar, unsigned int phase) {
  unsigned int s;
  asm("{\n .reg .u64 smem64;\n cvta.to.shared.u64 smem64, %1;\n cvt.u32.u64 %0, smem64;\n}\n" : "=r"(s) : "l"(mbar));
  asm volatile(
    "{\n"
    "  .reg .pred p;\n"
    "  LAB_WAIT_%=:\n"
    "  mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
    "  @!p bra LAB_WAIT_%=;\n"
    "}\n"
    :: "r"(s), "r"(phase) : "memory");
}
#else
__device__ __forceinline__ void parakeet_mbarrier_init(unsigned long long* mbar, unsigned int count) {
  (void)count;
  *mbar = 0ULL;
}
__device__ __forceinline__ void parakeet_mbarrier_arrive_cp_async(unsigned long long* mbar) {
  (void)mbar;
  parakeet_cp_async_commit();
}
__device__ __forceinline__ void parakeet_mbarrier_inval(unsigned long long* mbar) {
  (void)mbar;
}
__device__ __forceinline__ void parakeet_mbarrier_wait(unsigned long long* mbar, unsigned int phase) {
  (void)mbar;
  (void)phase;
  parakeet_cp_async_wait();
}
#endif
__device__ __forceinline__ unsigned int parakeet_f32_to_tf32(float v) {
  unsigned int r;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(v));
  return r;
}
__device__ __forceinline__ float parakeet_round_tf32_f32(float v) {
  return __uint_as_float(parakeet_f32_to_tf32(v));
}
__device__ __forceinline__ unsigned int parakeet_u32_to_tf32(unsigned int u) {
  unsigned int r;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "r"(u));
  return r;
}
__device__ __forceinline__ void parakeet_mma_m16n8k8_tf32(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    float c0, float c1, float c2, float c3) {
  asm volatile(
    "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
    : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
      "r"(b0), "r"(b1),
      "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}
__device__ __forceinline__ void parakeet_mma_16x16x8_row_row(
    float c[8], const float* a_ptr, int a_ldm, const float* b_ptr, int b_ldm) {
  const int lane = (int)(threadIdx.x & 31u);
  const int grp = lane >> 2;
  const int tid = lane & 3;
  const unsigned int a0 = parakeet_f32_to_tf32(a_ptr[grp * a_ldm + tid]);
  const unsigned int a1 = parakeet_f32_to_tf32(a_ptr[(grp + 8) * a_ldm + tid]);
  const unsigned int a2 = parakeet_f32_to_tf32(a_ptr[grp * a_ldm + (tid + 4)]);
  const unsigned int a3 = parakeet_f32_to_tf32(a_ptr[(grp + 8) * a_ldm + (tid + 4)]);
  const unsigned int b00 = parakeet_f32_to_tf32(b_ptr[tid * b_ldm + grp]);
  const unsigned int b01 = parakeet_f32_to_tf32(b_ptr[(tid + 4) * b_ldm + grp]);
  const unsigned int b10 = parakeet_f32_to_tf32(b_ptr[tid * b_ldm + (grp + 8)]);
  const unsigned int b11 = parakeet_f32_to_tf32(b_ptr[(tid + 4) * b_ldm + (grp + 8)]);
  parakeet_mma_m16n8k8_tf32(c[0], c[1], c[2], c[3], a0, a1, a2, a3, b00, b01, c[0], c[1], c[2], c[3]);
  parakeet_mma_m16n8k8_tf32(c[4], c[5], c[6], c[7], a0, a1, a2, a3, b10, b11, c[4], c[5], c[6], c[7]);
}
__device__ __forceinline__ void parakeet_mma_16x16x8_store(float* dst, const float c[8], int ldm) {
  const int lane = (int)(threadIdx.x & 31u);
  const int grp = lane >> 2;
  const int col = (lane & 3) * 2;
  dst[grp * ldm + col] = c[0];
  dst[grp * ldm + col + 1] = c[1];
  dst[(grp + 8) * ldm + col] = c[2];
  dst[(grp + 8) * ldm + col + 1] = c[3];
  dst[grp * ldm + col + 8] = c[4];
  dst[grp * ldm + col + 9] = c[5];
  dst[(grp + 8) * ldm + col + 8] = c[6];
  dst[(grp + 8) * ldm + col + 9] = c[7];
}
#else
__device__ __forceinline__ void parakeet_cp_async_16(void* smem_ptr, const void* gmem_ptr) {
  *(float4*)smem_ptr = *(const float4*)gmem_ptr;
}
__device__ __forceinline__ void parakeet_cp_async_commit() {}
__device__ __forceinline__ void parakeet_cp_async_wait() {}
__device__ __forceinline__ void parakeet_cp_async_wait_1() {}
template <int N>
__device__ __forceinline__ void parakeet_cp_async_wait_n() {}
__device__ __forceinline__ void parakeet_mbarrier_init(unsigned long long* mbar, unsigned int count) {
  (void)count;
  *mbar = 0ULL;
}
__device__ __forceinline__ void parakeet_mbarrier_inval(unsigned long long* mbar) {
  (void)mbar;
}
__device__ __forceinline__ void parakeet_mbarrier_arrive_cp_async(unsigned long long* mbar) {
  (void)mbar;
}
__device__ __forceinline__ void parakeet_mbarrier_wait(unsigned long long* mbar, unsigned int phase) {
  (void)mbar;
  (void)phase;
}
__device__ __forceinline__ unsigned int parakeet_f32_to_tf32(float v) { return __float_as_uint(v); }
__device__ __forceinline__ float parakeet_round_tf32_f32(float v) { return v; }
__device__ __forceinline__ unsigned int parakeet_u32_to_tf32(unsigned int u) { return u; }
__device__ __forceinline__ void parakeet_mma_m16n8k8_tf32(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int, unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int,
    float c0, float c1, float c2, float c3) {
  d0 = c0; d1 = c1; d2 = c2; d3 = c3;
}
__device__ __forceinline__ void parakeet_mma_16x16x8_row_row(float[8], const float*, int, const float*, int) {}
__device__ __forceinline__ void parakeet_mma_16x16x8_store(float*, const float[8], int) {}
#endif
__device__ __forceinline__ void parakeet_store_u32_to_u16(unsigned short* dst, unsigned int packed) {
  *(unsigned int*)dst = packed;
}
__device__ __forceinline__ void parakeet_copy_16b(void* dst, const void* src) {
  *(uint4*)dst = *(const uint4*)src;
}
__device__ __forceinline__ void parakeet_copy_u16(unsigned short* dst, const unsigned short* src, long long count) {
  for (long long i = 0; i < count; ++i) dst[i] = src[i];
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ unsigned int parakeet_cvta_shared_u32(const void* smem_ptr) {
  unsigned int s;
  asm("{\n .reg .u64 smem64;\n cvta.to.shared.u64 smem64, %1;\n cvt.u32.u64 %0, smem64;\n}\n" : "=r"(s) : "l"(smem_ptr));
  return s;
}
__device__ __forceinline__ void parakeet_stmatrix_m8n8_x4(
    unsigned int smem_addr, unsigned int r0, unsigned int r1, unsigned int r2, unsigned int r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1, %2, %3, %4};\n"
               :: "r"(smem_addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ void parakeet_stmatrix_m8n8_x4_trans(
    unsigned int smem_addr, unsigned int r0, unsigned int r1, unsigned int r2, unsigned int r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16 [%0], {%1, %2, %3, %4};\n"
               :: "r"(smem_addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ void parakeet_stmatrix_m8n8_x2(
    unsigned int smem_addr, unsigned int r0, unsigned int r1) {
  asm volatile("stmatrix.sync.aligned.m8n8.x2.shared::cta.b16 [%0], {%1, %2};\n"
               :: "r"(smem_addr), "r"(r0), "r"(r1) : "memory");
}
__device__ __forceinline__ void parakeet_stmatrix_m8n8_x2_trans(
    unsigned int smem_addr, unsigned int r0, unsigned int r1) {
  asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared::cta.b16 [%0], {%1, %2};\n"
               :: "r"(smem_addr), "r"(r0), "r"(r1) : "memory");
}
__device__ __forceinline__ void parakeet_fence_proxy_async_shared() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
__device__ __forceinline__ void parakeet_cp_async_bulk_s2g(void* gmem_ptr, const void* smem_ptr, unsigned int nbytes) {
  unsigned int s = parakeet_cvta_shared_u32(smem_ptr);
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\n" :: "l"(gmem_ptr), "r"(s), "r"(nbytes) : "memory");
}
__device__ __forceinline__ void parakeet_cp_async_bulk_commit_group() {
  asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void parakeet_cp_async_bulk_wait_group_read() {
  asm volatile("cp.async.bulk.wait_group.read %0;\n" :: "n"(N) : "memory");
}
#else
__device__ __forceinline__ unsigned int parakeet_cvta_shared_u32(const void*) { return 0u; }
__device__ __forceinline__ void parakeet_stmatrix_m8n8_x4(
    unsigned int, unsigned int, unsigned int, unsigned int, unsigned int) {}
__device__ __forceinline__ void parakeet_stmatrix_m8n8_x4_trans(
    unsigned int, unsigned int, unsigned int, unsigned int, unsigned int) {}
__device__ __forceinline__ void parakeet_stmatrix_m8n8_x2(unsigned int, unsigned int, unsigned int) {}
__device__ __forceinline__ void parakeet_stmatrix_m8n8_x2_trans(unsigned int, unsigned int, unsigned int) {}
__device__ __forceinline__ void parakeet_fence_proxy_async_shared() {}
__device__ __forceinline__ void parakeet_cp_async_bulk_s2g(void* gmem_ptr, const void* smem_ptr, unsigned int nbytes) {
  const unsigned int nvec = nbytes >> 4;
  uint4* dst = (uint4*)gmem_ptr;
  const uint4* src = (const uint4*)smem_ptr;
  for (unsigned int i = 0; i < nvec; ++i) dst[i] = src[i];
}
__device__ __forceinline__ void parakeet_cp_async_bulk_commit_group() {}
template <int N>
__device__ __forceinline__ void parakeet_cp_async_bulk_wait_group_read() {}
#endif
__device__ __forceinline__ void parakeet_bar_sync(int bar_id, int count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("bar.sync %0, %1;\n" :: "r"(bar_id), "r"(count) : "memory");
#else
  (void)bar_id;
  (void)count;
  __syncthreads();
#endif
}
#endif
"""

_CUDA_PRELUDE_MBARRIER_SYNC = r"""
#ifndef PARAKEET_CUDA_SIMULATE
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ void parakeet_mbarrier_arrive(unsigned long long* mbar) {
  unsigned int s;
  asm("{\n .reg .u64 smem64;\n cvta.to.shared.u64 smem64, %1;\n cvt.u32.u64 %0, smem64;\n}\n" : "=r"(s) : "l"(mbar));
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(s) : "memory");
}
__device__ __forceinline__ int parakeet_elect_one_sync() {
  unsigned int pred = 0u;
  asm volatile(
    "{\n"
    "  .reg .pred p;\n"
    "  elect.sync _|p, 0xffffffff;\n"
    "  selp.u32 %0, 1, 0, p;\n"
    "}\n"
    : "=r"(pred));
  return (int)pred;
}
#else
__device__ __forceinline__ void parakeet_mbarrier_arrive(unsigned long long* mbar) { (void)mbar; }
__device__ __forceinline__ int parakeet_elect_one_sync() { return (int)((threadIdx.x & 31u) == 0u); }
#endif
#endif
"""

_CUDA_PRELUDE_TMA_CLUSTER = r"""
#ifndef PARAKEET_CUDA_SIMULATE
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ void parakeet_tma_prefetch_desc(const void* tmap) {
  asm volatile("prefetch.tensormap [%0];\n" :: "l"(tmap));
}
__device__ __forceinline__ void parakeet_mbarrier_expect_tx(unsigned long long* mbar, unsigned int tx_bytes) {
  unsigned int s;
  asm("{\n .reg .u64 smem64;\n cvta.to.shared.u64 smem64, %1;\n cvt.u32.u64 %0, smem64;\n}\n" : "=r"(s) : "l"(mbar));
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(s), "r"(tx_bytes) : "memory");
}
__device__ __forceinline__ void parakeet_fence_mbarrier_init_cluster() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void parakeet_mbarrier_arrive_cluster(unsigned long long* mbar, unsigned int dst_cta_rank) {
  unsigned int s;
  asm("{\n .reg .u64 smem64;\n cvta.to.shared.u64 smem64, %1;\n cvt.u32.u64 %0, smem64;\n}\n" : "=r"(s) : "l"(mbar));
  asm volatile(
    "{\n"
    "  .reg .u32 rem_addr;\n"
    "  mapa.shared::cluster.u32 rem_addr, %0, %1;\n"
    "  mbarrier.arrive.release.cluster.shared::cluster.b64 _, [rem_addr];\n"
    "}\n"
    :: "r"(s), "r"(dst_cta_rank) : "memory");
}
__device__ __forceinline__ void parakeet_tma_load_2d(
    void* smem, const void* tmap, int c0, int c1, unsigned long long* mbar) {
  unsigned int dst_s, bar_s;
  asm("{\n .reg .u64 smem64;\n cvta.to.shared.u64 smem64, %1;\n cvt.u32.u64 %0, smem64;\n}\n" : "=r"(dst_s) : "l"(smem));
  asm("{\n .reg .u64 smem64;\n cvta.to.shared.u64 smem64, %1;\n cvt.u32.u64 %0, smem64;\n}\n" : "=r"(bar_s) : "l"(mbar));
  asm volatile(
    "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
    "[%0], [%1, {%2, %3}], [%4];\n"
    :: "r"(dst_s), "l"(tmap), "r"(c0), "r"(c1), "r"(bar_s) : "memory");
}
__device__ __forceinline__ void parakeet_tma_load_2d_mcast(
    void* smem, const void* tmap, int c0, int c1, unsigned long long* mbar, unsigned short cta_mask) {
  unsigned int dst_s, bar_s;
  asm("{\n .reg .u64 smem64;\n cvta.to.shared.u64 smem64, %1;\n cvt.u32.u64 %0, smem64;\n}\n" : "=r"(dst_s) : "l"(smem));
  asm("{\n .reg .u64 smem64;\n cvta.to.shared.u64 smem64, %1;\n cvt.u32.u64 %0, smem64;\n}\n" : "=r"(bar_s) : "l"(mbar));
  asm volatile(
    "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster "
    "[%0], [%1, {%2, %3}], [%4], %5;\n"
    :: "r"(dst_s), "l"(tmap), "r"(c0), "r"(c1), "r"(bar_s), "h"(cta_mask) : "memory");
}
template <int N>
__device__ __forceinline__ void parakeet_setmaxnreg_dec() {
#if __CUDA_ARCH__ < 1200
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N));
#endif
}
template <int N>
__device__ __forceinline__ void parakeet_setmaxnreg_inc() {
#if __CUDA_ARCH__ < 1200
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N));
#endif
}
__device__ __forceinline__ unsigned int parakeet_cluster_rank() {
  unsigned int r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
  return r;
}
__device__ __forceinline__ void parakeet_cluster_sync() {
  asm volatile("barrier.cluster.arrive;\n barrier.cluster.wait;\n" ::: "memory");
}
#else
__device__ __forceinline__ void parakeet_tma_prefetch_desc(const void* tmap) { (void)tmap; }
__device__ __forceinline__ void parakeet_mbarrier_expect_tx(unsigned long long* mbar, unsigned int tx_bytes) {
  (void)mbar;
  (void)tx_bytes;
}
__device__ __forceinline__ void parakeet_fence_mbarrier_init_cluster() {}
__device__ __forceinline__ void parakeet_mbarrier_arrive_cluster(unsigned long long* mbar, unsigned int dst_cta_rank) {
  (void)mbar;
  (void)dst_cta_rank;
}
__device__ __forceinline__ void parakeet_tma_load_2d(
    void* smem, const void* tmap, int c0, int c1, unsigned long long* mbar) {
  (void)smem;
  (void)tmap;
  (void)c0;
  (void)c1;
  (void)mbar;
}
__device__ __forceinline__ void parakeet_tma_load_2d_mcast(
    void* smem, const void* tmap, int c0, int c1, unsigned long long* mbar, unsigned short cta_mask) {
  (void)smem;
  (void)tmap;
  (void)c0;
  (void)c1;
  (void)mbar;
  (void)cta_mask;
}
template <int N>
__device__ __forceinline__ void parakeet_setmaxnreg_dec() {}
template <int N>
__device__ __forceinline__ void parakeet_setmaxnreg_inc() {}
__device__ __forceinline__ unsigned int parakeet_cluster_rank() { return 0u; }
__device__ __forceinline__ void parakeet_cluster_sync() { __syncthreads(); }
#endif
#endif
"""

_CUDA_PRELUDE_MODERN_MMA = r"""
#ifndef PARAKEET_CUDA_SIMULATE
__device__ __forceinline__ unsigned int parakeet_smem_ptr_to_u32(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  unsigned int s;
  asm("{\n .reg .u64 smem64;\n cvta.to.shared.u64 smem64, %1;\n cvt.u32.u64 %0, smem64;\n}\n"
      : "=r"(s) : "l"(ptr));
  return s;
#else
  return (unsigned int)((unsigned long long)ptr & 0x3FFFFULL);
#endif
}
__device__ __forceinline__ unsigned long long parakeet_make_smem_desc(
    unsigned int smem_addr,
    unsigned int lbo_bytes,
    unsigned int sbo_bytes,
    unsigned int swizzle_mode,
    unsigned int version = 0u,
    unsigned int base_offset = 0u) {
  unsigned long long d = 0ULL;
  d |= (unsigned long long)((smem_addr >> 4) & 0x3FFFu);
  d |= (unsigned long long)((lbo_bytes >> 4) & 0x3FFFu) << 16;
  d |= (unsigned long long)((sbo_bytes >> 4) & 0x3FFFu) << 32;
  d |= (unsigned long long)(version & 0x7u) << 46;
  d |= (unsigned long long)(base_offset & 0x7u) << 49;
  if (swizzle_mode == 4u) {
    d |= (1ULL << 61);
  } else {
    d |= (unsigned long long)(swizzle_mode & 0x3u) << 62;
  }
  return d;
}
#endif
"""

_CUDA_PRELUDE_SECTIONS: tuple[str, ...] = (
  runtime_c.HELPERS_INT,
  runtime_c.HELPERS_BITOPS,
  runtime_c.HELPERS_FLOAT_DEF,
  runtime_c.HELPERS_F32,
  runtime_c.HELPERS_F64,
  runtime_c.HELPERS_RNG,
  runtime_c.HELPERS_RNG_F64,
  runtime_c.HELPER_SVD_F32,
  runtime_c.HELPER_SVD_F64,
  runtime_c.HELPER_EIGH_F32,
  runtime_c.HELPER_EIGH_F64,
  _CUDA_PRELUDE_FLOORDIV,
  _CUDA_PRELUDE_SHFL_ATOMIC,
  _CUDA_PRELUDE_MMA_CPASYNC,
  _CUDA_PRELUDE_MBARRIER_SYNC,
  _CUDA_PRELUDE_TMA_CLUSTER,
  _CUDA_PRELUDE_MODERN_MMA,
)

PRELUDE = (
  _CUDA_PRELUDE_HEAD
  + runtime_c.HELPERS_INT
  + runtime_c.HELPERS_BITOPS
  + runtime_c.HELPERS_FLOAT_DEF
  + runtime_c.HELPERS_F32
  + runtime_c.HELPERS_F64
  + runtime_c.HELPERS_RNG
  + runtime_c.HELPERS_RNG_F64
  + runtime_c.HELPER_SVD_F32
  + runtime_c.HELPER_SVD_F64
  + runtime_c.HELPER_EIGH_F32
  + runtime_c.HELPER_EIGH_F64
  + _CUDA_PRELUDE_FLOORDIV
  + _CUDA_PRELUDE_FAIL_AND_MACROS
  + _CUDA_PRELUDE_SHFL_ATOMIC
  + _CUDA_PRELUDE_MMA_CPASYNC
  + _CUDA_PRELUDE_MBARRIER_SYNC
  + _CUDA_PRELUDE_TMA_CLUSTER
  + _CUDA_PRELUDE_MODERN_MMA
)

_PK_IDENT_RE = re.compile(r"\b(?:parakeet_[a-zA-Z0-9_]+|PARAKEET_[A-Z0-9_]+)\b")


def _extract_cuda_section_defs(sections: tuple[str, ...]) -> tuple[frozenset[str], ...]:
  """Collect every symbol defined (directly or via ``##`` token-pasting macros)
  in each optional section of ``PRELUDE``."""
  macro_defs: dict[str, tuple[list[str], str]] = {}
  for sec in sections:
    lines = sec.splitlines()
    i = 0
    while i < len(lines):
      m = re.match(r"^\s*#define\s+([A-Za-z_][A-Za-z0-9_]*)\(([^)]*)\)(.*)$", lines[i])
      if m:
        mparams = [p.strip() for p in m.group(2).split(",") if p.strip()]
        parts = [m.group(3)]
        while parts[-1].rstrip().endswith("\\") and i + 1 < len(lines):
          parts[-1] = parts[-1].rstrip()[:-1]
          i += 1
          parts.append(lines[i])
        macro_defs[m.group(1)] = (mparams, "\n".join(parts))
      i += 1

  def _expand_macro(mname: str, args: list[str], depth: int = 0) -> str:
    if depth > 4 or mname not in macro_defs:
      return ""
    params, body = macro_defs[mname]
    if len(params) != len(args):
      return ""
    expanded = body
    for p, a in zip(params, args):
      expanded = re.sub(rf"##\s*\b{re.escape(p)}\b", a, expanded)
      expanded = re.sub(rf"\b{re.escape(p)}\b\s*##", a, expanded)
      expanded = re.sub(rf"\b{re.escape(p)}\b", a, expanded)
    nested = [expanded]
    for nm, nargs_s in re.findall(r"\b(PARAKEET_DEF_[A-Z0-9_]+)\(([^)]*)\)", expanded):
      nested.append(_expand_macro(nm, [a.strip() for a in nargs_s.split(",")], depth + 1))
    return "\n".join(nested)

  def _find_defs(text: str) -> set[str]:
    out: set[str] = set()
    for m in re.finditer(r"^\s*#define\s+(parakeet_[a-zA-Z0-9_]+|PARAKEET_[A-Z0-9_]+)\b", text, re.M):
      out.add(m.group(1))
    for m in re.finditer(r"\b(?:struct|typedef[^\n;]*)\s+(parakeet_[a-zA-Z0-9_]+)\b", text):
      out.add(m.group(1))
    for m in re.finditer(
      r"(?:PARAKEET_INLINE|PARAKEET_[A-Z0-9_]+_FN|__device__|static)[^\n;]*\b(parakeet_[a-zA-Z0-9_]+)\s*\(",
      text,
    ):
      out.add(m.group(1))
    return out

  result: list[frozenset[str]] = []
  for sec in sections:
    defs = _find_defs(sec)
    non_def_lines: list[str] = []
    in_def = False
    for line in sec.splitlines():
      if not in_def and line.lstrip().startswith("#define"):
        in_def = line.rstrip().endswith("\\")
        continue
      if in_def:
        in_def = line.rstrip().endswith("\\")
        continue
      non_def_lines.append(line)
    non_define = "\n".join(non_def_lines)
    for mname, args_s in re.findall(r"\b(PARAKEET_DEF_[A-Z0-9_]+)\(([^)]*)\)", non_define):
      defs |= _find_defs(_expand_macro(mname, [a.strip() for a in args_s.split(",")]))
    result.append(frozenset(defs))
  return tuple(result)


_SECTION_DEFS: tuple[frozenset[str], ...] = _extract_cuda_section_defs(_CUDA_PRELUDE_SECTIONS)
_SECTION_TOKENS: tuple[frozenset[str], ...] = tuple(
  frozenset(_PK_IDENT_RE.findall(sec)) for sec in _CUDA_PRELUDE_SECTIONS
)
_DEF_TO_SECTIONS: dict[str, list[int]] = {}
for _si, _sdefs in enumerate(_SECTION_DEFS):
  for _sym in _sdefs:
    _DEF_TO_SECTIONS.setdefault(_sym, []).append(_si)


def _trim_cuda_prelude(code: str) -> str:
  """Drop unreferenced optional sections of ``PRELUDE`` right before NVRTC/NVCC
  compilation using exact transitive identifier dependencies."""
  if not code.startswith(PRELUDE):
    return code
  body = code[len(PRELUDE) :]
  needed: set[int] = set()
  queue = list(set(_PK_IDENT_RE.findall(body)))
  seen_syms = set(queue)
  while queue:
    sym = queue.pop()
    for si in _DEF_TO_SECTIONS.get(sym, ()):
      if si not in needed:
        needed.add(si)
        for tok in _SECTION_TOKENS[si]:
          if tok not in seen_syms:
            seen_syms.add(tok)
            queue.append(tok)
  parts = [_CUDA_PRELUDE_HEAD]
  for si, sec in enumerate(_CUDA_PRELUDE_SECTIONS):
    if sec is _CUDA_PRELUDE_SHFL_ATOMIC:
      parts.append(_CUDA_PRELUDE_FAIL_AND_MACROS)
    if si in needed:
      parts.append(sec)
  parts.append(body)
  return "".join(parts)


# Stand-ins for the CUDA runtime so a kernel can be compiled as ordinary C++.
_SIM_LOCK = threading.Lock()

SIM_SHIM = r"""
#define PARAKEET_CUDA_SIMULATE 1
#include <atomic>
#include <cmath>
#include <cstring>
using std::isnan; using std::isinf; using std::isfinite; using std::signbit;
#define __device__ static
#define __global__
#define __launch_bounds__(...)
#define __forceinline__ inline
struct parakeet_dim3 { unsigned int x, y, z; };
/* not thread_local: a process may load thousands of kernels, and there are only a few
   hundred thread-local slots.  The simulator runs one launch at a time instead. */
static parakeet_dim3 gridDim, blockIdx, blockDim, threadIdx;
template <typename T>
static inline T atomicCAS(T* p, T compare, T value) {
  T old = *p;
  if (old == compare) *p = value;
  return old;
}
template <typename T>
static inline T atomicAdd(T* p, T value) {
  T old = *p;
  *p = old + value;
  return old;
}
template <typename T>
static inline T atomicMin(T* p, T value) {
  T old = *p;
  if (value < old) *p = value;
  return old;
}
template <typename T>
static inline T atomicMax(T* p, T value) {
  T old = *p;
  if (value > old) *p = value;
  return old;
}
template <typename T>
static inline T atomicAnd(T* p, T value) {
  T old = *p;
  *p = old & value;
  return old;
}
template <typename T>
static inline T atomicOr(T* p, T value) {
  T old = *p;
  *p = old | value;
  return old;
}
template <typename T>
static inline T atomicXor(T* p, T value) {
  T old = *p;
  *p = old ^ value;
  return old;
}
template <typename T>
static inline T atomicExch(T* p, T value) {
  T old = *p;
  *p = value;
  return old;
}
static inline void __threadfence() {}
static inline int parakeet_atomic_load_acquire(int* p) { return *p; }
static inline void parakeet_atomic_store_release(int* p, int v) { *p = v; }
template <typename T>
static inline T parakeet_load_coherent(const T* p) { return *p; }
static inline long long min(long long a, long long b) { return a < b ? a : b; }
"""

SIM_SHIM_TILED = r"""
#define PARAKEET_CUDA_SIMULATE 1
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>
using std::isnan; using std::isinf; using std::isfinite; using std::signbit;
#define __device__ static
#define __global__
#define __launch_bounds__(...)
#define __forceinline__ inline
#define __shared__ static
#define __align__(n) alignas(n)
#define PARAKEET_EXTERN_SMEM(name) alignas(16) static float name[65536]
#define PARAKEET_EXTERN_SMEM_ALIGNED(name, align_bytes) alignas(align_bytes) static float name[65536]
#define PARAKEET_LAUNCH_BOUNDS(t, b)
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
struct uint4 { unsigned int x, y, z, w; };
static inline float2 make_float2(float x, float y) { return {x, y}; }
static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
static inline float parakeet_exp2_approx_f32(float x) { return std::exp2(x); }
struct parakeet_dim3 { unsigned int x, y, z; };
static parakeet_dim3 gridDim, blockIdx, blockDim;
static thread_local parakeet_dim3 threadIdx;
static std::mutex parakeet_atomic_mtx;
template <typename T>
static inline T atomicCAS(T* p, T compare, T value) {
  std::lock_guard<std::mutex> lk(parakeet_atomic_mtx);
  T old = *p;
  if (old == compare) *p = value;
  return old;
}
template <typename T>
static inline T atomicAdd(T* p, T value) {
  std::lock_guard<std::mutex> lk(parakeet_atomic_mtx);
  T old = *p;
  *p = old + value;
  return old;
}
template <typename T>
static inline T atomicMin(T* p, T value) {
  std::lock_guard<std::mutex> lk(parakeet_atomic_mtx);
  T old = *p;
  if (value < old) *p = value;
  return old;
}
template <typename T>
static inline T atomicMax(T* p, T value) {
  std::lock_guard<std::mutex> lk(parakeet_atomic_mtx);
  T old = *p;
  if (value > old) *p = value;
  return old;
}
template <typename T>
static inline T atomicAnd(T* p, T value) {
  std::lock_guard<std::mutex> lk(parakeet_atomic_mtx);
  T old = *p;
  *p = old & value;
  return old;
}
template <typename T>
static inline T atomicOr(T* p, T value) {
  std::lock_guard<std::mutex> lk(parakeet_atomic_mtx);
  T old = *p;
  *p = old | value;
  return old;
}
template <typename T>
static inline T atomicXor(T* p, T value) {
  std::lock_guard<std::mutex> lk(parakeet_atomic_mtx);
  T old = *p;
  *p = old ^ value;
  return old;
}
struct parakeet_sim_barrier_t {
  std::mutex m;
  std::condition_variable cv;
  long long total = 0, count = 0, gen = 0;
  void init(long long n) { total = n; count = 0; gen = 0; }
  void wait() {
    std::unique_lock<std::mutex> lk(m);
    long long g = gen;
    if (++count == total) {
      count = 0;
      ++gen;
      cv.notify_all();
    } else {
      cv.wait(lk, [&] { return gen != g; });
    }
  }
  void wait_count(long long n) {
    if (n <= 1) return;
    std::unique_lock<std::mutex> lk(m);
    long long g = gen;
    if (++count == n) {
      count = 0;
      ++gen;
      cv.notify_all();
    } else {
      cv.wait(lk, [&] { return gen != g; });
    }
  }
};
static parakeet_sim_barrier_t parakeet_sim_barrier;
static parakeet_sim_barrier_t parakeet_sim_warp_barriers[32];
static parakeet_sim_barrier_t parakeet_sim_named_barriers[16];
static inline void __syncthreads() { parakeet_sim_barrier.wait(); }
static inline void parakeet_bar_sync(int bar_id, int count) {
  parakeet_sim_named_barriers[bar_id & 15].wait_count((long long)count);
}
static inline void __syncwarp(unsigned int mask = 0xffffffffu) {
  (void)mask;
  parakeet_sim_warp_barriers[(threadIdx.x >> 5) & 31].wait();
}
static inline unsigned int parakeet_ballot_sync(int pred) {
  static unsigned int parakeet_ballot_buf[32][32];
  int w = (int)((threadIdx.x >> 5) & 31u);
  int l = (int)(threadIdx.x & 31u);
  parakeet_ballot_buf[w][l] = pred ? (1u << l) : 0u;
  __syncwarp();
  unsigned int mask = 0u;
  for (int i = 0; i < 32; ++i) mask |= parakeet_ballot_buf[w][i];
  __syncwarp();
  return mask;
}
static inline unsigned int parakeet_popc32(unsigned int x) {
  x = x - ((x >> 1) & 0x55555555u);
  x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
  return (((x + (x >> 4)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24;
}
static inline int parakeet_syncthreads_or(int pred) {
  static int parakeet_or_val;
  if (threadIdx.x == 0) parakeet_or_val = 0;
  __syncthreads();
  if (pred) atomicOr(&parakeet_or_val, 1);
  __syncthreads();
  int out = parakeet_or_val;
  __syncthreads();
  return out;
}
static inline int parakeet_syncthreads_and(int pred) {
  static int parakeet_and_val;
  if (threadIdx.x == 0) parakeet_and_val = 1;
  __syncthreads();
  if (!pred) atomicAnd(&parakeet_and_val, 0);
  __syncthreads();
  int out = parakeet_and_val;
  __syncthreads();
  return out;
}
template <typename T>
static inline T parakeet_shfl_down(T v, int delta) {
  static T parakeet_shfl_buf[32][32];
  int w = (int)((threadIdx.x >> 5) & 31u);
  int l = (int)(threadIdx.x & 31u);
  parakeet_shfl_buf[w][l] = v;
  __syncwarp();
  T res = (l + delta < 32) ? parakeet_shfl_buf[w][l + delta] : v;
  __syncwarp();
  return res;
}
template <typename T>
static inline T parakeet_shfl_up(T v, int delta) {
  static T parakeet_shfl_up_buf[32][32];
  int w = (int)((threadIdx.x >> 5) & 31u);
  int l = (int)(threadIdx.x & 31u);
  parakeet_shfl_up_buf[w][l] = v;
  __syncwarp();
  T res = (l >= delta) ? parakeet_shfl_up_buf[w][l - delta] : v;
  __syncwarp();
  return res;
}
static inline void __threadfence() { std::atomic_thread_fence(std::memory_order_seq_cst); }
template <typename T>
static inline T atomicExch(T* p, T value) {
  std::lock_guard<std::mutex> lk(parakeet_atomic_mtx);
  T old = *p;
  *p = value;
  return old;
}
static inline int parakeet_atomic_load_acquire(int* p) {
  std::lock_guard<std::mutex> lk(parakeet_atomic_mtx);
  return *p;
}
static inline void parakeet_atomic_store_release(int* p, int v) {
  std::lock_guard<std::mutex> lk(parakeet_atomic_mtx);
  *p = v;
}
template <typename T>
static inline T parakeet_load_coherent(const T* p) {
  std::lock_guard<std::mutex> lk(parakeet_atomic_mtx);
  return *p;
}
template <typename T>
static inline T parakeet_shfl_xor(T v, int lane_mask) {
  static T parakeet_shfl_buf[32][32];
  int w = (int)((threadIdx.x >> 5) & 31u), l = (int)(threadIdx.x & 31u);
  __syncwarp();
  parakeet_shfl_buf[w][l] = v;
  __syncwarp();
  T res = parakeet_shfl_buf[w][(l ^ lane_mask) & 31];
  __syncwarp();
  return res;
}
template <typename T>
static inline T parakeet_shfl_bcast(T v, int src_lane) {
  static T parakeet_bcast_buf[32][32];
  int w = (int)((threadIdx.x >> 5) & 31u);
  int l = (int)(threadIdx.x & 31u);
  parakeet_bcast_buf[w][l] = v;
  __syncwarp();
  T res = parakeet_bcast_buf[w][src_lane & 31];
  __syncwarp();
  return res;
}
static inline void parakeet_cp_async_16(void* smem_ptr, const void* gmem_ptr) {
  std::memcpy(smem_ptr, gmem_ptr, 16);
}
static inline void parakeet_cp_async_commit() {}
static inline void parakeet_cp_async_wait() {}
static inline void parakeet_cp_async_wait_1() {}
template <int N>
static inline void parakeet_cp_async_wait_n() {}
struct ParakeetSimMbar {
  unsigned int init_count = 1u;
  unsigned int pending = 1u;
  unsigned int tx_pending = 0u;
  unsigned int phase = 0u;
};
struct ParakeetSimTmaDesc {
  const uint8_t* base;
  int64_t dim0;
  int64_t dim1;
  int64_t stride1_bytes;
  int32_t elem_bytes;
  int32_t box0;
  int32_t box1;
  int32_t swizzle_enum;
  int32_t elem_stride0;
  int32_t elem_stride1;
};
static std::mutex parakeet_sim_mbar_mtx;
static std::condition_variable parakeet_sim_mbar_cv;
static std::unordered_map<const void*, ParakeetSimMbar> parakeet_sim_mbars;
static inline void parakeet_sim_mbar_maybe_flip(ParakeetSimMbar& st) {
  if (st.pending == 0u && st.tx_pending == 0u) {
    st.phase ^= 1u;
    st.pending = st.init_count;
    parakeet_sim_mbar_cv.notify_all();
  }
}
static inline void parakeet_mbarrier_init(unsigned long long* mbar, unsigned int count) {
  std::lock_guard<std::mutex> lk(parakeet_sim_mbar_mtx);
  ParakeetSimMbar st;
  st.init_count = count > 0u ? count : 1u;
  st.pending = st.init_count;
  st.tx_pending = 0u;
  st.phase = 0u;
  parakeet_sim_mbars[(const void*)mbar] = st;
  *mbar = 1ULL;
}
static inline void parakeet_mbarrier_inval(unsigned long long* mbar) {
  std::lock_guard<std::mutex> lk(parakeet_sim_mbar_mtx);
  parakeet_sim_mbars.erase((const void*)mbar);
  *mbar = 0ULL;
  parakeet_sim_mbar_cv.notify_all();
}
static inline void parakeet_mbarrier_arrive(unsigned long long* mbar) {
  std::lock_guard<std::mutex> lk(parakeet_sim_mbar_mtx);
  auto it = parakeet_sim_mbars.find((const void*)mbar);
  if (it != parakeet_sim_mbars.end()) {
    if (it->second.pending > 0u) --it->second.pending;
    parakeet_sim_mbar_maybe_flip(it->second);
  }
}
static inline void parakeet_mbarrier_arrive_cp_async(unsigned long long* mbar) {
  parakeet_mbarrier_arrive(mbar);
}
static inline void parakeet_mbarrier_wait(unsigned long long* mbar, unsigned int phase) {
  std::unique_lock<std::mutex> lk(parakeet_sim_mbar_mtx);
  parakeet_sim_mbar_cv.wait(lk, [&]() {
    auto it = parakeet_sim_mbars.find((const void*)mbar);
    return it == parakeet_sim_mbars.end() || it->second.phase != phase;
  });
}
static inline void parakeet_tma_prefetch_desc(const void* tmap) { (void)tmap; }
static inline void parakeet_mbarrier_expect_tx(unsigned long long* mbar, unsigned int tx_bytes) {
  std::lock_guard<std::mutex> lk(parakeet_sim_mbar_mtx);
  auto it = parakeet_sim_mbars.find((const void*)mbar);
  if (it != parakeet_sim_mbars.end()) {
    it->second.tx_pending += tx_bytes;
    if (it->second.pending > 0u) --it->second.pending;
    parakeet_sim_mbar_maybe_flip(it->second);
  }
}
static inline void parakeet_fence_mbarrier_init_cluster() {}
static inline void parakeet_mbarrier_arrive_cluster(unsigned long long* mbar, unsigned int dst_cta_rank) {
  (void)mbar;
  (void)dst_cta_rank;
}
static inline void parakeet_tma_load_2d(
    void* smem, const void* tmap, int c0, int c1, unsigned long long* mbar) {
  if (tmap && smem) {
    const ParakeetSimTmaDesc* d = (const ParakeetSimTmaDesc*)tmap;
    uint8_t* dst = (uint8_t*)smem;
    const int eb = d->elem_bytes;
    const int b0 = d->box0;
    const int b1 = d->box1;
    const int row_bytes = b0 * eb;
    const int es0 = d->elem_stride0 > 0 ? d->elem_stride0 : 1;
    const int es1 = d->elem_stride1 > 0 ? d->elem_stride1 : 1;
    for (int r = 0; r < b1; ++r) {
      const int64_t gr = (int64_t)c1 + (int64_t)r * (int64_t)es1;
      for (int c = 0; c < b0; ++c) {
        const int64_t gc = (int64_t)c0 + (int64_t)c * (int64_t)es0;
        int bc = c * eb;
        if (d->swizzle_enum == 1) bc ^= (((r >> 2) & 1) << 4);
        else if (d->swizzle_enum == 2) bc ^= (((r >> 1) & 3) << 4);
        else if (d->swizzle_enum == 3) bc ^= ((r & 7) << 4);
        else if (d->swizzle_enum == 4) bc ^= ((r & 3) << 5);
        uint8_t* out_p = dst + (size_t)r * (size_t)row_bytes + (size_t)bc;
        if (d->base && gr >= 0 && gr < d->dim1 && gc >= 0 && gc < d->dim0) {
          std::memcpy(out_p, d->base + gr * d->stride1_bytes + gc * eb, (size_t)eb);
        } else {
          std::memset(out_p, 0, (size_t)eb);
        }
      }
    }
    const unsigned int tx = (unsigned int)(row_bytes * b1);
    std::lock_guard<std::mutex> lk(parakeet_sim_mbar_mtx);
    auto it = parakeet_sim_mbars.find((const void*)mbar);
    if (it != parakeet_sim_mbars.end()) {
      it->second.tx_pending = (it->second.tx_pending >= tx) ? (it->second.tx_pending - tx) : 0u;
      parakeet_sim_mbar_maybe_flip(it->second);
    }
  }
}
static inline void parakeet_tma_load_2d_mcast(
    void* smem, const void* tmap, int c0, int c1, unsigned long long* mbar, unsigned short cta_mask) {
  (void)cta_mask;
  parakeet_tma_load_2d(smem, tmap, c0, c1, mbar);
}
template <int N>
static inline void parakeet_setmaxnreg_dec() {}
template <int N>
static inline void parakeet_setmaxnreg_inc() {}
static inline unsigned int parakeet_cluster_rank() { return 0u; }
static inline void parakeet_cluster_sync() { __syncthreads(); }
static inline int parakeet_elect_one_sync() { return (int)((threadIdx.x & 31u) == 0u); }
static inline unsigned int parakeet_smem_ptr_to_u32(const void* ptr) {
  return (unsigned int)((unsigned long long)ptr & 0x3FFFFULL);
}
static inline unsigned long long parakeet_make_smem_desc(
    unsigned int smem_addr,
    unsigned int lbo_bytes,
    unsigned int sbo_bytes,
    unsigned int swizzle_mode,
    unsigned int version = 0u,
    unsigned int base_offset = 0u) {
  unsigned long long d = 0ULL;
  d |= (unsigned long long)((smem_addr >> 4) & 0x3FFFu);
  d |= (unsigned long long)((lbo_bytes >> 4) & 0x3FFFu) << 16;
  d |= (unsigned long long)((sbo_bytes >> 4) & 0x3FFFu) << 32;
  d |= (unsigned long long)(version & 0x7u) << 46;
  d |= (unsigned long long)(base_offset & 0x7u) << 49;
  if (swizzle_mode == 4u) {
    d |= (1ULL << 61);
  } else {
    d |= (unsigned long long)(swizzle_mode & 0x3u) << 62;
  }
  return d;
}
static inline void parakeet_store_u32_to_u16(unsigned short* dst, unsigned int packed) {
  std::memcpy(dst, &packed, sizeof(unsigned int));
}
static inline void parakeet_copy_16b(void* dst, const void* src) {
  std::memcpy(dst, src, 16);
}
static inline void parakeet_copy_u16(unsigned short* dst, const unsigned short* src, long long count) {
  if (count > 0) std::memcpy(dst, src, (size_t)count * sizeof(unsigned short));
}
static inline unsigned int parakeet_cvta_shared_u32(const void*) { return 0u; }
static inline void parakeet_stmatrix_m8n8_x4(
    unsigned int, unsigned int, unsigned int, unsigned int, unsigned int) {}
static inline void parakeet_stmatrix_m8n8_x4_trans(
    unsigned int, unsigned int, unsigned int, unsigned int, unsigned int) {}
static inline void parakeet_stmatrix_m8n8_x2(unsigned int, unsigned int, unsigned int) {}
static inline void parakeet_stmatrix_m8n8_x2_trans(unsigned int, unsigned int, unsigned int) {}
static inline void parakeet_fence_proxy_async_shared() {}
static inline void parakeet_cp_async_bulk_s2g(void* gmem_ptr, const void* smem_ptr, unsigned int nbytes) {
  std::memcpy(gmem_ptr, smem_ptr, (size_t)nbytes);
}
static inline void parakeet_cp_async_bulk_commit_group() {}
template <int N>
static inline void parakeet_cp_async_bulk_wait_group_read() {}
static inline long long min(long long a, long long b) { return a < b ? a : b; }
static inline unsigned int parakeet_f32_to_tf32(float v) {
  unsigned int u;
  std::memcpy(&u, &v, 4);
  return u;
}
static inline float parakeet_round_tf32_f32(float v) { return v; }
static inline unsigned int parakeet_u32_to_tf32(unsigned int u) { return u; }
static inline void parakeet_mma_m16n8k8_tf32(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    float c0, float c1, float c2, float c3) {
  static float sm_a[32][16][8];
  static float sm_b[32][8][8];
  int w = (int)((threadIdx.x >> 5) & 31u);
  int lane = (int)(threadIdx.x & 31u);
  int grp = lane >> 2;
  int tid = lane & 3;
  float fa0, fa1, fa2, fa3, fb0, fb1;
  std::memcpy(&fa0, &a0, 4); std::memcpy(&fa1, &a1, 4);
  std::memcpy(&fa2, &a2, 4); std::memcpy(&fa3, &a3, 4);
  std::memcpy(&fb0, &b0, 4); std::memcpy(&fb1, &b1, 4);
  sm_a[w][grp][tid] = fa0;
  sm_a[w][grp + 8][tid] = fa1;
  sm_a[w][grp][tid + 4] = fa2;
  sm_a[w][grp + 8][tid + 4] = fa3;
  sm_b[w][tid][grp] = fb0;
  sm_b[w][tid + 4][grp] = fb1;
  __syncwarp();
  float r0 = c0, r1 = c1, r2 = c2, r3 = c3;
  for (int k = 0; k < 8; ++k) {
    r0 += sm_a[w][grp][k]     * sm_b[w][k][tid * 2];
    r1 += sm_a[w][grp][k]     * sm_b[w][k][tid * 2 + 1];
    r2 += sm_a[w][grp + 8][k] * sm_b[w][k][tid * 2];
    r3 += sm_a[w][grp + 8][k] * sm_b[w][k][tid * 2 + 1];
  }
  __syncwarp();
  d0 = r0; d1 = r1; d2 = r2; d3 = r3;
}
static inline void parakeet_mma_16x16x8_row_row(
    float c[8], const float* a_ptr, int a_ldm, const float* b_ptr, int b_ldm) {
  const int lane = (int)(threadIdx.x & 31u);
  const int grp = lane >> 2;
  const int tid = lane & 3;
  const unsigned int a0 = parakeet_f32_to_tf32(a_ptr[grp * a_ldm + tid]);
  const unsigned int a1 = parakeet_f32_to_tf32(a_ptr[(grp + 8) * a_ldm + tid]);
  const unsigned int a2 = parakeet_f32_to_tf32(a_ptr[grp * a_ldm + (tid + 4)]);
  const unsigned int a3 = parakeet_f32_to_tf32(a_ptr[(grp + 8) * a_ldm + (tid + 4)]);
  const unsigned int b00 = parakeet_f32_to_tf32(b_ptr[tid * b_ldm + grp]);
  const unsigned int b01 = parakeet_f32_to_tf32(b_ptr[(tid + 4) * b_ldm + grp]);
  const unsigned int b10 = parakeet_f32_to_tf32(b_ptr[tid * b_ldm + (grp + 8)]);
  const unsigned int b11 = parakeet_f32_to_tf32(b_ptr[(tid + 4) * b_ldm + (grp + 8)]);
  parakeet_mma_m16n8k8_tf32(c[0], c[1], c[2], c[3], a0, a1, a2, a3, b00, b01, c[0], c[1], c[2], c[3]);
  parakeet_mma_m16n8k8_tf32(c[4], c[5], c[6], c[7], a0, a1, a2, a3, b10, b11, c[4], c[5], c[6], c[7]);
}
static inline void parakeet_mma_16x16x8_store(float* dst, const float c[8], int ldm) {
  const int lane = (int)(threadIdx.x & 31u);
  const int grp = lane >> 2;
  const int col = (lane & 3) * 2;
  dst[grp * ldm + col] = c[0];
  dst[grp * ldm + col + 1] = c[1];
  dst[(grp + 8) * ldm + col] = c[2];
  dst[(grp + 8) * ldm + col + 1] = c[3];
  dst[grp * ldm + col + 8] = c[4];
  dst[grp * ldm + col + 9] = c[5];
  dst[(grp + 8) * ldm + col + 8] = c[6];
  dst[(grp + 8) * ldm + col + 9] = c[7];
}
"""


_KERNEL_MARKER = 'extern "C" __global__ void parakeet_kernel('
_KERNEL_ENTRY_RE = re.compile(
  r'(extern\s+"C"\s+__global__\s+(?:(?:PARAKEET_LAUNCH_BOUNDS|__launch_bounds__)\s*\([^)]*\)\s+)?void\s+)parakeet_kernel\s*\('
)
_PRELUDE_IDENTIFIERS = frozenset(re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b", PRELUDE))
_UID_TOKEN_RE = re.compile(r"\b[a-zA-Z_][a-zA-Z0-9_]*_\d+(?:_d)?\b")


def _materialize_variant_source(v: dict) -> str:
  src = v.get("source")
  if src is None:
    fn = v.get("source_fn")
    if fn is not None:
      src = fn()
      v["source"] = src
      v.pop("source_fn", None)
  return src or ""


def _canonicalize_cuda_kernel(source: str) -> str:
  """Alpha-canonicalize IR variable UIDs inside a CUDA kernel body so structurally
  identical kernels across layers or tensors share one compiled NVRTC binary."""
  m = _KERNEL_ENTRY_RE.search(source)
  if m is None:
    return source
  pos = m.start()
  head = source[:pos]
  body = source[pos:]
  mapping: dict[str, str] = {}

  def _repl(mt: re.Match[str]) -> str:
    tok = mt.group(0)
    if tok in _PRELUDE_IDENTIFIERS:
      return tok
    out = mapping.get(tok)
    if out is None:
      out = f"parakeet_u{len(mapping)}"
      mapping[tok] = out
    return out

  return head + _UID_TOKEN_RE.sub(_repl, body)


class CudaEmitter(CFamilyEmitter):
  def __init__(self, *, approx_math: bool = False):
    super().__init__()
    self.approx_math = approx_math
    self._check_goto: str | None = None
    self._check_fail_flag: str | None = None

  def ctype(self, t: ScalarType) -> str:
    return _CUDA_TYPES[t.name]

  def float_prim(self, op: str, a: list[str], t: ScalarType) -> str:
    if op == "tanh" and t.name == "float32" and self.approx_math:
      return f"parakeet_tanhf({a[0]})"
    return super().float_prim(op, a, t)

  def int_prim(self, op, a, t, ct):
    if op in ("floordiv", "mod") and t.name == "int64":
      return f"parakeet_cuda_{op}({a[0]}, {a[1]})"
    return super().int_prim(op, a, t, ct)

  def int_literal(self, v: int, t: ScalarType) -> str:
    if t.name == "int64":
      if v == -(2**63):
        return "INT64_MIN"
      return f"{v}LL"
    if t.name == "uint64":
      return f"{v % 2**64}ULL"
    return f"(({self.ctype(t)}){v})"

  _DEVICE_LINALG_RTCALLS = frozenset({"svd_tall_f32", "svd_tall_f64", "eigh_jacobi_f32", "eigh_jacobi_f64"})

  def rtcall(self, e: ir.RtCall) -> str:
    if e.name in self._DEVICE_LINALG_RTCALLS:
      largs = ", ".join(
        self.data(a) if isinstance(a, ir.Var) and isinstance(a.type, BufType) else self.expr(a) for a in e.args
      )
      return f"parakeet_{e.name}({largs})"
    if not e.pure:
      raise Unsupported(f"the runtime function '{e.name}' is not available on the GPU")
    return f"parakeet_{e.name}({', '.join(self.expr(a) for a in e.args)})"

  def check(self, s: ir.Check, out: list[str], pad: str) -> None:
    eid = self.error_id(s.err)
    args = [f"(long long)({self.expr(a)})" for a in s.args[:4]]
    args += ["0LL"] * (4 - len(args))
    if self._check_goto is not None:
      flag_set = f" {self._check_fail_flag} = true;" if self._check_fail_flag else ""
      tail = f"{flag_set} goto {self._check_goto};"
    else:
      tail = " return;"
    out.append(
      f"{pad}if (!({self.expr(s.cond)})) {{ parakeet_fail(parakeet_flag, parakeet_info, {eid}, {', '.join(args)});{tail} }}"
    )

  def atomic_store(self, s: ir.Store, ct: str, value: str, out: list[str], pad: str) -> None:
    from .kernel_lower_collectives import emit_cuda_atomic_store

    if emit_cuda_atomic_store(self, s, ct, value, out, pad):
      return
    super().atomic_store(s, ct, value, out, pad)

  def release(self, v: ir.Var, out: list[str], pad: str) -> None:
    raise Unsupported("it allocates temporary arrays inside the loop")

  def alloc(self, s: ir.Alloc, out: list[str], pad: str) -> None:
    if s.stack and isinstance(s.count, ir.Const) and 1 <= int(s.count.value) <= 4096:
      if s.zero:
        z = "false" if s.var.type.elt.kind == "b" else "0"
        out.append(f"{pad}for (int _zi = 0; _zi < {int(s.count.value)}; _zi++) {s.var.name}_d[_zi] = {z};")
      return
    raise Unsupported("it allocates temporary arrays inside the loop")

  def assign_buf(self, s: ir.Assign, out: list[str], pad: str) -> None:
    raise Unsupported("it selects between arrays at run time inside the loop")

  def incref(self, s: ir.Incref, out: list[str], pad: str) -> None:
    raise Unsupported("it keeps references to temporary arrays inside the loop")


def match_grid_stride_map(loop: ir.ParLoop) -> tuple[str, ir.Var, ir.Var | None, ir.Expr | None, list] | None:
  """Recognize pure map ``ParLoop`` bodies safe to emit as coalesced grid-stride loops.

  Returns:
  - ``("flat", flat_var, None, None, inner_body)`` for ``for flat_i in [start, stop): body``
  - ``("chunk", j_var, row_var, inner_w, inner_body)`` for the ``Loops.chunk`` ``While``+``ForRange`` pattern
  """
  if loop.kind != "map":
    return None
  stmts = [s for s in loop.body if not isinstance(s, ir.ReleaseScope)]
  forbidden = {loop.chunk.uid, loop.start.uid, loop.stop.uid}

  def _uses_any(blk: list, uids: set[int]) -> bool:
    for s in ir.walk_stmts(blk):
      for e in ir.stmt_exprs(s):
        for x in ir.walk_expr(e):
          if isinstance(x, ir.Var) and x.uid in uids:
            return True
    return False

  if len(stmts) == 1 and isinstance(stmts[0], ir.ForRange):
    fr = stmts[0]
    if (
      fr.start is loop.start
      and fr.stop is loop.stop
      and isinstance(fr.step, ir.Const)
      and fr.step.value == 1
      and not _uses_any(fr.body, forbidden)
    ):
      return ("flat", fr.var, None, None, fr.body)
    return None

  if len(stmts) == 2 and isinstance(stmts[0], ir.Assign) and isinstance(stmts[1], ir.While):
    s0, s1 = stmts
    flat_v = s0.var
    if s0.value is not loop.start:
      return None
    wbody = s1.body
    if len(wbody) < 6:
      return None
    st_brk, st_row, st_j0, st_j1 = wbody[0], wbody[1], wbody[2], wbody[3]
    row_prep = wbody[4:-2]
    st_for, st_adv = wbody[-2], wbody[-1]
    if not (
      isinstance(st_brk, ir.If)
      and not st_brk.orelse
      and len(st_brk.then) == 1
      and isinstance(st_brk.then[0], ir.Break)
      and isinstance(st_brk.cond, ir.Prim)
      and st_brk.cond.op == "ge"
      and st_brk.cond.args[0] is flat_v
      and st_brk.cond.args[1] is loop.stop
    ):
      return None
    if not (
      isinstance(st_row, ir.Assign)
      and isinstance(st_row.value, ir.Prim)
      and st_row.value.op == "floordiv"
      and st_row.value.args[0] is flat_v
    ):
      return None
    if not (isinstance(st_j0, ir.Assign) and isinstance(st_j1, ir.Assign) and isinstance(st_for, ir.ForRange)):
      return None
    if not all(isinstance(s, (ir.Assign, ir.Comment)) for s in row_prep):
      return None
    if not (
      st_for.start is st_j0.var
      and st_for.stop is st_j1.var
      and isinstance(st_for.step, ir.Const)
      and st_for.step.value == 1
    ):
      return None
    if not (isinstance(st_adv, ir.Assign) and st_adv.var is flat_v):
      return None
    extra_forb = forbidden | {flat_v.uid, st_j0.var.uid, st_j1.var.uid}
    if _uses_any(row_prep, extra_forb | {st_for.var.uid}) or _uses_any(st_for.body, extra_forb):
      return None
    return ("chunk", st_for.var, st_row.var, st_row.value.args[1], [*row_prep, *st_for.body])
  return None


def _all_written_disjoint(
  bufs: list[ir.Var],
  written: set[int] | frozenset[int],
  fresh_bufs: frozenset[int],
  distinct: frozenset[tuple[int, int]] = frozenset(),
  tracked_aliased: frozenset[int] = frozenset(),
) -> bool:
  """Return True if every written buffer in ``bufs`` is provably disjoint from every other buffer in ``bufs``."""
  if not written:
    return False
  if written.issubset(fresh_bufs):
    return True
  buf_uids = [v.uid for v in bufs]
  for w in written:
    if w in fresh_bufs:
      continue
    mw = w if w in tracked_aliased else -1
    for u in buf_uids:
      if u == w or u in fresh_bufs:
        continue
      mu = u if u in tracked_aliased else -1
      if mu == mw:
        return False
      if ((mu, mw) if mu < mw else (mw, mu)) not in distinct:
        return False
  return True


def _apply_cuda_restrict(
  plan: KernelPlan,
  fresh_bufs: frozenset[int],
  distinct: frozenset[tuple[int, int]] = frozenset(),
  tracked_aliased: frozenset[int] = frozenset(),
) -> KernelPlan:
  """Add ``__restrict__`` to buffer pointer params when all written buffers are provably disjoint."""
  if not _all_written_disjoint(plan.bufs, plan.written, fresh_bufs, distinct, tracked_aliased):
    return plan
  em = CudaEmitter()
  repls = [
    (
      f"{em.ctype(v.type.elt)}* {v.name}_d",
      f"{em.ctype(v.type.elt)}* __restrict__ {v.name}_d"
      if v.uid in plan.written
      else f"const {em.ctype(v.type.elt)}* __restrict__ {v.name}_d",
    )
    for v in plan.bufs
  ]

  def _patch_src(src: str) -> str:
    m = _KERNEL_ENTRY_RE.search(src)
    if m is None:
      return src
    pos = m.start()
    end = src.find(") {", pos)
    if end < 0:
      return src
    hdr = src[pos:end]
    for old, new in repls:
      hdr = hdr.replace(old, new)
    return src[:pos] + hdr + src[end:]

  if plan.has_source:
    plan.source = _patch_src(plan.source)
  elif plan._source_fn is not None:
    orig_pfn = plan._source_fn
    plan._source_fn = lambda _f=orig_pfn, _p=_patch_src: _p(_f())
  tiled_meta = plan.extra.get("tiled")
  if isinstance(tiled_meta, dict):
    for v in tiled_meta.get("variants") or ():
      if isinstance(v, dict):
        if isinstance(v.get("source"), str):
          v["source"] = _patch_src(v["source"])
        elif callable(v.get("source_fn")):
          orig_fn = v["source_fn"]
          v["source_fn"] = lambda _f=orig_fn, _p=_patch_src: _p(_f())
  plan.extra["disjoint_ro"] = True
  return plan


class CudaPlanner(DevicePlanner):
  name = "CUDA"

  @property
  def supports_device_argsort(self) -> bool:
    return getattr(self.device, "_native", None) is not None and not getattr(self.device, "simulated", True)

  def generate(self, loop: ir.ParLoop, free: list[ir.Var]) -> KernelPlan:
    approx_math = bool(self.profile and self.profile.tensor_cores)
    em = CudaEmitter(approx_math=approx_math)

    distinct = self.parloop_distinct.get(id(loop), frozenset())
    tracked_aliased = self.tracked_aliased_bufs

    def _finish(plan: KernelPlan) -> KernelPlan:
      if approx_math:
        plan.extra["approx_math"] = True
      return _apply_cuda_restrict(plan, self.fresh_bufs, distinct, tracked_aliased)

    if loop.monoidal_tile is not None:
      mon_plan = generate_monoidal_gpu_kernel(loop, free, "cuda", em, PRELUDE, profile=self.profile)
      if mon_plan is not None:
        return _finish(mon_plan)
    if loop.column_reduce is not None:
      return _finish(generate_column_reduce_cuda_kernel(loop, free, em, PRELUDE))
    if loop.block_resident is not None:
      from .kernel_lower_coop import generate_block_resident_cuda_kernel

      br_plan = generate_block_resident_cuda_kernel(loop, free, em, PRELUDE, target=self.profile)
      if br_plan is not None:
        return _finish(br_plan)
    if loop.chained_scan is not None:
      from .kernel_lower_collectives import generate_chained_scan_cuda_kernel

      cs_plan = generate_chained_scan_cuda_kernel(loop, free, em, PRELUDE, target=self.profile)
      if cs_plan is not None:
        return _finish(cs_plan)
    if loop.block_reduce is not None:
      from .kernel_lower_collectives import generate_block_reduce_cuda_kernel

      bred_plan = generate_block_reduce_cuda_kernel(loop, free, em, PRELUDE, target=self.profile)
      if bred_plan is not None:
        return _finish(bred_plan)
    if loop.block_filter is not None:
      from .kernel_lower_collectives import generate_block_filter_cuda_kernel

      bflt_plan = generate_block_filter_cuda_kernel(loop, free, em, PRELUDE, target=self.profile)
      if bflt_plan is not None:
        return _finish(bflt_plan)
    if loop.warp_reduce is not None:
      wr_plan = generate_warp_reduce_cuda_kernel(loop, free, em, PRELUDE)
      if wr_plan is not None:
        return _finish(wr_plan)
    if loop.shared_tile is not None:
      allow_blas = bool(config.blas and config.vendor_libs)
      tiled_plan = generate_tiled_gpu_kernel(
        loop,
        free,
        "cuda",
        em,
        PRELUDE,
        profile=self.profile,
        allow_blas=allow_blas,
        warp_specialized=None,
      )
      if tiled_plan is not None:
        if allow_blas:
          from .dense_layout import attach_low_precision_gemm

          attach_low_precision_gemm(
            tiled_plan,
            tensor_cores=approx_math,
            blas=allow_blas,
            profile=self.profile,
          )
        return _finish(tiled_plan)
    defined = defined_vars(loop.body, into_parloops=True)
    scalars = [v for v in free if not isinstance(v.type, BufType)]
    bufs = [v for v in free if isinstance(v.type, BufType)]
    written = {s.buf.uid for s in ir.walk_stmts(loop.body) if isinstance(s, ir.Store)}
    for s in ir.walk_stmts(loop.body):
      for e in ir.stmt_exprs(s):
        for x in ir.walk_expr(e):
          if isinstance(x, ir.RtCall) and not x.pure:
            for a in x.args:
              if isinstance(a, ir.Var) and isinstance(a.type, BufType):
                written.add(a.uid)
    written_set = {v.uid for v in bufs if v.uid in written}
    disjoint_ro = _all_written_disjoint(bufs, written_set, self.fresh_bufs, distinct, tracked_aliased)
    from .kernel_lower_collectives import generate_row_scatter_cuda_kernel

    rs_plan = generate_row_scatter_cuda_kernel(
      loop,
      free,
      em,
      PRELUDE,
      disjoint_ro=disjoint_ro,
      written_set=written_set,
      sm_count=0 if self.profile is None else self.profile.num_compute_units,
      target=self.profile,
    )
    if rs_plan is not None:
      return _finish(rs_plan)
    if loop.block_scatter is not None:
      from .kernel_lower_collectives import generate_block_scatter_cuda_kernel

      bsc_plan = generate_block_scatter_cuda_kernel(loop, free, em, PRELUDE, target=self.profile)
      if bsc_plan is not None:
        return _finish(bsc_plan)
    gs = match_grid_stride_map(loop)
    stack_bufs = {
      s.var.uid: int(s.count.value)
      for s in ir.walk_stmts(loop.body)
      if isinstance(s, ir.Alloc) and s.stack and isinstance(s.count, ir.Const) and 1 <= int(s.count.value) <= 4096
    }
    if gs is not None:
      gs_kind, gs_iv, gs_row, gs_w, gs_inner = gs
      if loop.split_slice_rows and gs_kind == "chunk" and isinstance(gs_w, ir.Var) and gs_w in scalars:
        from .kernel_lower_coop import generate_warp_slices_cuda_kernel

        ws_plan = generate_warp_slices_cuda_kernel(
          loop,
          gs_iv=gs_iv,
          gs_row=gs_row,
          gs_w=gs_w,
          gs_inner=gs_inner,
          scalars=scalars,
          bufs=bufs,
          written_set=written_set,
          disjoint_ro=disjoint_ro,
          stack_bufs=stack_bufs,
          em=em,
          prelude=PRELUDE,
          approx_math=approx_math,
          target=self.profile,
        )
        if ws_plan is not None:
          return ws_plan

    from ..ndtypes import Int64
    from .kernel_emit_cuda import emit_cuda_kernel_plan
    from .kernel_ir import (
      AssignStmt,
      BufferArg,
      ErrorFlagArg,
      GridStrideLoop,
      IRStmtBlock,
      KernelFn,
      KernelParam,
      KernelStmt,
      LaunchContract,
      ReturnGuard,
      ScalarArg,
      ScalarDecl,
    )

    kparams: list[KernelParam] = [
      ScalarArg("parakeet_total", Int64, is_runtime_extent=True),
      ScalarArg("parakeet_csize", Int64, is_runtime_extent=True),
      *(ScalarArg(v.name, v.type, var=v) for v in scalars),
      ErrorFlagArg("parakeet_error", flag_name="parakeet_flag", info_name="parakeet_info"),
      *(
        BufferArg(
          v.name,
          v.type.elt,
          var=v,
          written=(v.uid in written_set),
          restrict=disjoint_ro,
          const=(disjoint_ro and v.uid not in written_set),
        )
        for v in bufs
      ),
    ]
    kparams_t = tuple(kparams)
    local_decls: list[KernelStmt] = []
    stack_buf_decls: list[tuple[ir.Var, int]] = []
    kbody: list[KernelStmt] = []
    if gs is not None:
      gs_kind, gs_iv, gs_row, gs_w, gs_inner = gs
      gs_defined = defined_vars(gs_inner, into_parloops=True)
      skip_uids = {loop.chunk.uid, loop.start.uid, loop.stop.uid, gs_iv.uid}
      if gs_row is not None:
        skip_uids.add(gs_row.uid)
      for _uid, v in sorted(gs_defined.items()):
        if v.uid in skip_uids:
          continue
        if isinstance(v.type, BufType):
          if v.uid in stack_bufs:
            stack_buf_decls.append((v, stack_bufs[v.uid]))
            continue
          raise Unsupported("it creates arrays inside the loop")
        local_decls.append(ScalarDecl(v))
      kbody.append(
        GridStrideLoop(
          kind=gs_kind,  # type: ignore[arg-type]
          iv=gs_iv,
          total_expr="parakeet_total",
          row_var=gs_row,
          width_expr=gs_w,
          body=(IRStmtBlock(tuple(gs_inner)),),
        )
      )
    else:
      kbody.extend(
        (
          AssignStmt(
            loop.chunk.name, "(long long)blockIdx.x * blockDim.x + threadIdx.x", decl_type="long long", const=True
          ),
          AssignStmt(loop.start.name, f"{loop.chunk.name} * parakeet_csize", decl_type="long long", const=True),
          ReturnGuard(f"{loop.start.name} >= parakeet_total"),
          AssignStmt(
            loop.stop.name,
            f"min({loop.start.name} + parakeet_csize, parakeet_total)",
            decl_type="long long",
            const=True,
          ),
        )
      )
      for _uid, v in sorted(defined.items()):
        if v is loop.chunk or v is loop.start or v is loop.stop:
          continue
        if isinstance(v.type, BufType):
          if v.uid in stack_bufs:
            stack_buf_decls.append((v, stack_bufs[v.uid]))
            continue
          raise Unsupported("it creates arrays inside the loop")
        kbody.append(ScalarDecl(v))
      kbody.append(IRStmtBlock(tuple(loop.body)))

    kfn = KernelFn(
      name="parakeet_kernel",
      params=kparams_t,
      body=tuple(kbody),
      launch_contract=LaunchContract.from_params(kparams_t, threads_per_block=256),
      target=self.profile,
      local_decls=tuple(local_decls),
      stack_bufs=tuple(stack_buf_decls),
      zero_trip_guarded=True,
      use_launch_bounds=False,
    )
    extra: dict = {}
    if approx_math:
      extra["approx_math"] = True
    if disjoint_ro:
      extra["disjoint_ro"] = True
    if gs is not None:
      extra["grid_stride"] = True
    return emit_cuda_kernel_plan(
      loop,
      kfn,
      em,
      PRELUDE,
      scalars=scalars,
      bufs=bufs,
      written=written_set,
      extra=extra,
      verify=True,
    )

  def plan_iterative_megakernel(
    self, for_loop: ir.ForRange, free: list[ir.Var], *, allow_megakernel: bool | None = None
  ):
    """Attempt Phase 2 persistent iterative megakernel lowering on verified KernelIR."""
    from .kernel_lower_megakernel import lower_iterative_megakernel_ir

    approx_math = bool(self.profile and self.profile.tensor_cores)
    return lower_iterative_megakernel_ir(
      for_loop,
      free,
      CudaEmitter(approx_math=approx_math),
      PRELUDE,
      profile=self.profile,
      allow_megakernel=allow_megakernel,
    )

  def plan_task_tape_megakernel(
    self,
    stages: list[ir.ParLoop],
    free: list[ir.Var],
    *,
    allow_megakernel: bool | None = None,
    resident_scratch_bytes: int = 0,
  ):
    """Attempt Phase 3 fine-grained task-tape megakernel lowering on verified KernelIR."""
    from .kernel_lower_megakernel import lower_task_tape_megakernel_ir

    approx_math = bool(self.profile and self.profile.tensor_cores)
    return lower_task_tape_megakernel_ir(
      stages,
      free,
      CudaEmitter(approx_math=approx_math),
      PRELUDE,
      profile=self.profile,
      allow_megakernel=allow_megakernel,
      resident_scratch_bytes=resident_scratch_bytes,
    )


# ---------------------------------------------------------------------------
# drivers
# ---------------------------------------------------------------------------


class _CudaBinaryCache:
  """Persistent on-disk CUBIN/PTX cache stored inside a ``toolchain`` cache namespace.

  Defaults to ``toolchain.user_cache_dir() / "cuda_cubin"`` for user modules; pass
  ``cache_root=toolchain.core_cache_dir`` (or a :class:`~pathlib.Path`) for core
  GPU binaries stored under ``PARAKEET_CACHE_DIR/core/cuda_cubin/``.

  Keyed by ``(arch_tag, compiler_tag, sha256(source))`` with atomic
  ``tmp -> os.replace`` writes so repeated runs across processes skip NVRTC.
  """

  def __init__(self, arch_tag: str, compiler_tag: str, cache_root=None) -> None:
    self.arch_tag = arch_tag
    self.compiler_tag = compiler_tag
    self._cache_root = cache_root
    self.hits = 0
    self.misses = 0
    self.last_error: str | None = None

  def _dir(self):
    if self._cache_root is not None:
      root = self._cache_root() if callable(self._cache_root) else self._cache_root
    else:
      root = toolchain.user_cache_dir()
    d = root / "cuda_cubin"
    d.mkdir(parents=True, exist_ok=True)
    return d

  def key_for(self, code: str) -> str:
    import hashlib

    h = hashlib.sha256(f"{self.arch_tag}|{self.compiler_tag}|v1|{code}".encode()).hexdigest()[:24]
    return f"{self.arch_tag}_{h}"

  def get(self, key: str) -> bytes | None:
    path = self._dir() / f"{key}.cubin"
    try:
      data = path.read_bytes()
      if data:
        self.hits += 1
        record_cache_event("binary_hit")
        return data
    except OSError:
      pass
    self.misses += 1
    record_cache_event("binary_miss")
    return None

  def put(self, key: str, data: bytes) -> None:
    if not data:
      return
    d = self._dir()
    dst = d / f"{key}.cubin"
    if dst.exists():
      return
    tmp = d / f".{key}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
      tmp.write_bytes(data)
      os.replace(tmp, dst)
    except OSError:
      try:
        tmp.unlink(missing_ok=True)
      except OSError:
        pass


class CuPyDriver:
  """Runs kernels on a real GPU through CuPy."""

  name = "cupy"

  def __init__(self) -> None:
    try:
      import cupy
    except ImportError as e:
      raise BackendUnavailable(
        "the CUDA backend needs CuPy, which is not installed. Install the wheel matching your "
        'CUDA version, e.g.: pip install "parakeet[cuda12]"  (or: pip install cupy-cuda12x)'
      ) from e
    try:
      count = cupy.cuda.runtime.getDeviceCount()
    except Exception as e:  # noqa: BLE001 - CuPy raises many different errors here
      raise BackendUnavailable(
        f"CuPy is installed but CUDA could not be initialised ({type(e).__name__}: {e}). "
        "Check that an NVIDIA driver is installed and that the CuPy wheel matches your CUDA version."
      ) from e
    if count < 1:
      raise BackendUnavailable("CuPy is installed but no CUDA device was found on this machine")
    self.cp = cupy
    self._compiled_cache: dict[str, tuple[object, bool]] = {}
    self._loaded_modules: list[object] = []
    self._cache_lock = threading.Lock()
    self.profile = self._query_profile(cupy, count)
    self.device_name = self.profile.name
    arch_tag = self.profile.nvrtc_arch(accelerated=False) or "sm_70"
    nvrtc_tag = self._nvrtc_version_tag(cupy)
    self._binary_cache = _CudaBinaryCache(arch_tag, nvrtc_tag)
    self._core_binary_cache = _CudaBinaryCache(arch_tag, nvrtc_tag, cache_root=toolchain.core_cache_dir)
    self._nvcc_path = shutil.which("nvcc")
    self._nvcc_cache = _CudaBinaryCache(arch_tag, self._nvcc_version_tag(self._nvcc_path))
    self._ptx_arch = self.profile.ptx_target or arch_tag
    self._ptx_version = self.profile.ptx_version or default_ptx_version_for_arch(self._ptx_arch)
    self.ptx_compiled_count = 0
    self.nvrtc_compiled_count = 0
    self.nvcc_compiled_count = 0
    self.last_ptx_error: str | None = None
    self.last_nvcc_error: str | None = None
    self._splitk_reduce_pair: tuple[object, int] | None = None
    self._radix_argsort_fns: tuple[dict[str, object], tuple[int, ...]] | None = None

  def get_radix_argsort_fns(self, spec=None) -> tuple[dict[str, object], tuple[int, ...]]:
    """Compile (once) and return the 6 pure-CUDA radix argsort kernels and their CUfunction handles."""
    cached = self._radix_argsort_fns
    if cached is not None:
      return cached
    with cuda_preparation(spec):
      binary = self._compile_nvrtc_binary(_RADIX_ARGSORT_CUDA, cache=self._core_binary_cache)
      if binary is not None:
        mod = self._load_binary_module(binary)
      else:
        mod = self.cp.RawModule(code=_RADIX_ARGSORT_CUDA)
        mod.compile()
        with self._cache_lock:
          self._loaded_modules.append(mod)
      fns = {name: mod.get_function(name) for name in _RADIX_ARGSORT_FN_NAMES}
      ptrs = tuple(_cu_fn_ptr(fns[name]) for name in _RADIX_ARGSORT_FN_NAMES)
      pair = (fns, ptrs)
      with self._cache_lock:
        if self._radix_argsort_fns is None:
          self._radix_argsort_fns = pair
        return self._radix_argsort_fns

  def get_splitk_reduce_fn(self, spec=None) -> tuple[object | None, int]:
    """Compile (once) and return the shared lock-free Split-K reduction kernel."""
    pair = self._splitk_reduce_pair
    if pair is not None:
      return pair
    with cuda_preparation(spec):
      return self._compile_splitk_reduce_fn()

  def _compile_splitk_reduce_fn(self):
    binary = self._compile_nvrtc_binary(_SPLITK_REDUCE_CUDA, cache=self._core_binary_cache)
    if binary is not None:
      mod = self._load_binary_module(binary)
      fn = mod.get_function("parakeet_splitk_reduce_f32")
    else:
      fn = self.cp.RawKernel(_SPLITK_REDUCE_CUDA, "parakeet_splitk_reduce_f32")
      fn.compile()
    pair = (fn, _cu_fn_ptr(fn))
    with self._cache_lock:
      if self._splitk_reduce_pair is None:
        self._splitk_reduce_pair = pair
      return self._splitk_reduce_pair

  def splitk_reduce(self, dst_dev, ws_dev, numel: int, sk: int, spec=None) -> None:
    fn, _ = self.get_splitk_reduce_fn(spec)
    grid = (numel + 255) // 256
    fn((grid,), (256,), (dst_dev, ws_dev, np.int64(numel), np.int64(sk)))

  @staticmethod
  def _nvcc_version_tag(nvcc_path: str | None) -> str:
    if not nvcc_path:
      return "nvcc_none"
    try:
      import subprocess

      out = subprocess.run([nvcc_path, "--version"], capture_output=True, text=True, timeout=10, check=False).stdout
      m = re.search(r"release\s+(\d+\.\d+)", out)
      return f"nvcc_{m.group(1).replace('.', '_')}" if m else "nvcc_unknown"
    except Exception:  # noqa: BLE001
      return "nvcc_unknown"

  def _effective_compiler(self) -> str:
    mode = str(config.cuda_compiler).strip().lower()
    return mode if mode in ("nvrtc", "ptx", "nvcc") else "nvrtc"

  def _target_arch(self, *, accelerated: bool = False) -> str | None:
    prof = getattr(self, "profile", None)
    if prof is None:
      return None
    nvrtc_arch_fn = getattr(prof, "nvrtc_arch", None)
    if callable(nvrtc_arch_fn):
      return nvrtc_arch_fn(accelerated=accelerated)
    cc = getattr(prof, "compute_capability", (0, 0))
    maj, minor = cc
    if maj <= 0:
      return None
    suffix = "a" if (accelerated and cc >= (9, 0)) else ""
    return f"sm_{maj}{minor}{suffix}"

  @staticmethod
  def _ptx_fallback_targets(arch: str, version: str) -> list[tuple[str, str]]:
    """Ordered ``(arch, version)`` candidates: native target first, then portable fallbacks."""
    out: list[tuple[str, str]] = []

    def _add(a: str, v: str) -> None:
      pair = (a, v)
      if pair not in out:
        out.append(pair)

    _add(arch, version)
    m = re.match(r"^sm_(\d+)(a?)$", arch.strip().lower())
    if m is not None:
      sm = int(m.group(1))
      if m.group(2):
        # Try lower PTX ISA version on the same arch-accelerated target before stripping 'a'
        if sm == 100:
          _add("sm_100a", "8.6")
        elif sm == 90:
          _add("sm_90a", "8.0")
        _add(f"sm_{sm}", version)
      if sm >= 100:
        # sm_120 requires PTX >= 8.7 and sm_103 requires PTX >= 8.8; only sm_100 supports PTX 8.6.
        if sm == 100:
          _add("sm_100", "8.6")
        _add("sm_90", "8.4")
        _add("sm_90", "8.0")
        _add("sm_90", "7.8")
        _add("sm_80", "7.8")
        _add("sm_80", "7.5")
        _add("sm_80", "7.0")
      elif sm >= 90:
        _add("sm_90", "8.0")
        _add("sm_90", "7.8")
        _add("sm_80", "7.8")
        _add("sm_80", "7.5")
        _add("sm_80", "7.0")
      elif sm >= 80:
        _add("sm_80", "7.8")
        _add("sm_80", "7.5")
        _add("sm_80", "7.0")
      elif sm >= 70:
        _add(f"sm_{sm}", "7.5")
        _add(f"sm_{sm}", "7.0")
    return out

  @staticmethod
  def _nvrtc_arch_candidates(arch_sm: str | None, *, use_cubin: bool) -> list[tuple[str | None, bool]]:
    """Ordered ``(arch_flag, get_cubin)`` attempts for NVRTC with graceful older-NVRTC fallback.

    Same-major targets (e.g. ``sm_100a`` and ``sm_100`` on SM100) may emit CUBIN directly;
    cross-major fallbacks (e.g. ``compute_90``, ``compute_80`` on an SM100 GPU) MUST emit
    PTX only because NVIDIA CUBINs are not binary-compatible across major SM generations.
    """
    if arch_sm is None:
      return [(None, False)]
    out: list[tuple[str | None, bool]] = []

    def _add(flag: str, cubin: bool) -> None:
      pair = (flag, cubin)
      if pair not in out:
        out.append(pair)

    def _add_same_major(sm_name: str) -> None:
      if use_cubin:
        _add(sm_name, True)
      _add(sm_name.replace("sm_", "compute_", 1), False)

    def _add_ptx_fallback(sm_name: str) -> None:
      _add(sm_name.replace("sm_", "compute_", 1), False)

    _add_same_major(arch_sm)
    m = re.match(r"^sm_(\d+)(a?)$", arch_sm.strip().lower())
    if m is not None:
      sm = int(m.group(1))
      if m.group(2):
        _add_same_major(f"sm_{sm}")
      if sm >= 100:
        _add_ptx_fallback("sm_90")
        _add_ptx_fallback("sm_80")
      elif sm >= 90:
        _add_ptx_fallback("sm_80")
    return out

  def _compile_nvcc_binary(self, code: str, *, arch_accelerated: bool = False) -> bytes | None:
    """Compile zero-header CUDA C++ with ``nvcc --cubin -O3`` (or ``--ptx`` on cross-major
    fallbacks) and cache on disk."""
    if not self._nvcc_path:
      self.last_nvcc_error = "nvcc executable not found on PATH"
      return None
    arch = self._target_arch(accelerated=arch_accelerated) or "sm_70"
    key = self._nvcc_cache.key_for(f"arch={arch}:{code}")
    cached = self._nvcc_cache.get(key)
    if cached is not None:
      return cached
    try:
      import subprocess
      import tempfile
      from pathlib import Path

      # Each entry is (mode_flag, arch_flag, is_ptx): cross-major fallbacks must be PTX-only.
      arch_attempts: list[tuple[str, str, bool]] = [("--cubin", arch, False)]
      m = re.match(r"^sm_(\d+)(a?)$", arch)
      if m is not None:
        sm = int(m.group(1))
        if m.group(2):
          arch_attempts.append(("--cubin", f"sm_{sm}", False))
        if sm >= 100:
          arch_attempts.append(("--ptx", "compute_90", True))
          arch_attempts.append(("--ptx", "compute_80", True))
        elif sm >= 90:
          arch_attempts.append(("--ptx", "compute_80", True))

      trimmed = _trim_cuda_prelude(code)
      src_candidates = (trimmed, code) if trimmed != code else (code,)

      with tempfile.TemporaryDirectory(prefix="parakeet_nvcc_") as td:
        src = Path(td) / "parakeet_kernel.cu"
        binary: bytes | None = None
        for cand_src in src_candidates:
          src.write_text(cand_src, encoding="utf-8")
          for mode_flag, cand_arch, is_ptx in arch_attempts:
            out = Path(td) / ("parakeet_kernel.ptx" if is_ptx else "parakeet_kernel.cubin")
            proc = subprocess.run(
              [self._nvcc_path, mode_flag, "-O3", f"-arch={cand_arch}", "-w", str(src), "-o", str(out)],
              capture_output=True,
              text=True,
              timeout=180,
              check=False,
            )
            if proc.returncode == 0 and out.exists():
              raw = out.read_bytes()
              binary = raw + b"\x00" if (is_ptx and not raw.endswith(b"\x00")) else raw
              break
            err_txt = (proc.stderr or proc.stdout or f"nvcc exit {proc.returncode}")[:800]
            self.last_nvcc_error = err_txt
            low = err_txt.lower()
            is_arch_err = any(
              tok in low
              for tok in (
                "gpu-architecture",
                "gpu architecture",
                "unsupported gpu",
                "is not defined for option",
                "unknown value",
                "value 'sm_",
                "value 'compute_",
              )
            )
            if not is_arch_err:
              break
          if binary is not None:
            break
        if binary is None:
          return None
      self._nvcc_cache.put(key, binary)
      return binary
    except Exception as e:  # noqa: BLE001
      self.last_nvcc_error = f"{type(e).__name__}: {e}"
      return None

  def _load_ptx_entries(self, entry_bodies: list[str], entry_names: list[str]):
    """Validate and load a batched PTX module directly via CUDA driver JIT."""
    lock = getattr(self, "_cache_lock", None)
    if lock is not None:
      with lock:
        arch = getattr(self, "_ptx_arch", "sm_80")
        version = getattr(self, "_ptx_version", None) or default_ptx_version_for_arch(arch)
    else:
      arch = getattr(self, "_ptx_arch", "sm_80")
      version = getattr(self, "_ptx_version", None) or default_ptx_version_for_arch(arch)
    last_err: Exception | None = None
    saw_version_or_arch_err = False
    for cand_arch, cand_ver in self._ptx_fallback_targets(arch, version):
      ptx_text = bundle_ptx_module(entry_bodies, arch=cand_arch, version=cand_ver)
      try:
        verify_ptx(ptx_text)
      except Exception as e:  # noqa: BLE001
        last_err = e
        continue
      try:
        mod = self._load_binary_module(ptx_text.encode("utf-8") + b"\x00")
        fns = [mod.get_function(name) for name in entry_names]
        if saw_version_or_arch_err and (cand_arch != arch or cand_ver != version):
          if lock is not None:
            with lock:
              self._ptx_arch = cand_arch
              self._ptx_version = cand_ver
          else:
            self._ptx_arch = cand_arch
            self._ptx_version = cand_ver
        return fns
      except Exception as e:  # noqa: BLE001
        last_err = e
        msg = str(e).lower()
        if any(
          tok in msg for tok in ("unsupported_ptx", "unsupported ptx", "version", "target", "architecture", "ptx")
        ):
          saw_version_or_arch_err = True
          continue
        break
    if last_err is not None:
      self.last_ptx_error = f"{type(last_err).__name__}: {last_err}"
    return None

  @staticmethod
  def _nvrtc_version_tag(cupy) -> str:
    try:
      ver = cupy.cuda.nvrtc.getVersion()
      return f"nvrtc_{ver[0]}_{ver[1]}"
    except Exception:  # noqa: BLE001
      return f"cupy_{getattr(cupy, '__version__', 'unknown')}"

  def _compile_nvrtc_binary(
    self,
    code: str,
    *,
    approx_math: bool = False,
    arch_accelerated: bool = False,
    cache: _CudaBinaryCache | None = None,
  ) -> bytes | None:
    """Compile zero-header CUDA C++ directly through ``cupy.cuda.nvrtc`` to
    CUBIN (or PTX fallback), caching the compiled binary persistently on disk."""
    bcache = cache if cache is not None else self._binary_cache
    arch_sm = self._target_arch(accelerated=arch_accelerated)
    target_tag = arch_sm or "default"
    key = bcache.key_for(f"arch={target_tag}:am{int(approx_math)}:{code}")
    cached = bcache.get(key)
    if cached is not None:
      return cached
    try:
      nvrtc = self.cp.cuda.nvrtc
      trimmed = _trim_cuda_prelude(code)
      extra_math = ["-prec-div=false", "-prec-sqrt=false", "-ftz=true"] if approx_math else []
      candidates = (trimmed, code) if trimmed != code else (code,)
      use_cubin = arch_sm is not None and hasattr(nvrtc, "getCUBIN")
      arch_attempts = self._nvrtc_arch_candidates(arch_sm, use_cubin=use_cubin)
      binary = None
      working_arch_idx = 0
      for src_idx, cand_src in enumerate(candidates):
        start_idx = working_arch_idx if src_idx > 0 else 0
        for a_idx in range(start_idx, len(arch_attempts)):
          cand_arch, want_cubin = arch_attempts[a_idx]
          prog = nvrtc.createProgram(cand_src, "parakeet_kernel.cu", [], [])
          try:
            opts = [f"--gpu-architecture={cand_arch}", *extra_math] if cand_arch is not None else list(extra_math)
            nvrtc.compileProgram(prog, opts)
            binary = nvrtc.getCUBIN(prog) if want_cubin else nvrtc.getPTX(prog)
            if isinstance(binary, str):
              binary = binary.encode("utf-8")
            break
          except Exception as exc:  # noqa: BLE001
            err_msg = str(exc).lower()
            is_arch_err = any(
              tok in err_msg
              for tok in (
                "invalid_option",
                "gpu-architecture",
                "gpu architecture",
                "unsupported gpu",
                "is not defined for option",
                "unknown value",
                "value 'sm_",
                "value 'compute_",
              )
            )
            if is_arch_err:
              working_arch_idx = a_idx + 1
              continue
            # Non-architecture compile error (e.g. missing prelude helper): stop retrying older arches
            # on trimmed source and retry untrimmed source once at this same arch.
            working_arch_idx = a_idx
            break
          finally:
            nvrtc.destroyProgram(prog)
        if binary is not None:
          break
      if binary is None:
        return None
      bcache.put(key, binary)
      return binary
    except Exception as e:  # noqa: BLE001
      bcache.last_error = f"{type(e).__name__}: {e}"
      return None

  def _load_binary_module(self, binary: bytes):
    mod = self.cp.cuda.Module()
    mod.load(binary)
    with self._cache_lock:
      self._loaded_modules.append(mod)
    return mod

  @staticmethod
  def _query_profile(cupy, count: int) -> TargetProfile:
    name = f"CUDA device 0 of {count}"
    sm_count = 0
    warp = 32
    smem = 48 * 1024
    smem_optin = 0
    reg_file_bytes = 0
    l2 = 0
    max_threads = 1024
    integrated = False
    cc = (0, 0)
    try:
      props = cupy.cuda.runtime.getDeviceProperties(0)
      raw_name = props.get("name", b"")
      if raw_name:
        name = raw_name.decode("utf-8", errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
      maj, minor = int(props.get("major", 0)), int(props.get("minor", 0))
      if maj > 0:
        cc = (maj, minor)
    except Exception:  # noqa: BLE001
      pass
    try:
      dev = cupy.cuda.Device(0)
      attrs = dev.attributes
      sm_count = int(attrs.get("MultiProcessorCount", 0))
      warp = int(attrs.get("WarpSize", 32)) or 32
      smem = int(attrs.get("MaxSharedMemoryPerBlock", 48 * 1024)) or 48 * 1024
      smem_optin = int(attrs.get("MaxSharedMemoryPerBlockOptin", 0))
      if smem_optin > smem:
        smem = smem_optin
      max_regs = int(attrs.get("MaxRegistersPerMultiprocessor", 0))
      if max_regs > 0:
        reg_file_bytes = max_regs * 4
      l2 = int(attrs.get("L2CacheSize", 0))
      max_threads = int(attrs.get("MaxThreadsPerBlock", 1024)) or 1024
      integrated = bool(attrs.get("Integrated", 0))
      if cc == (0, 0):
        cc_str = str(getattr(dev, "compute_capability", "") or "")
        if len(cc_str) >= 2 and cc_str.isdigit():
          cc = (int(cc_str[:-1]), int(cc_str[-1]))
        else:
          cc = (int(attrs.get("ComputeCapabilityMajor", 0)), int(attrs.get("ComputeCapabilityMinor", 0)))
    except Exception:  # noqa: BLE001
      pass
    caps = cuda_arch_capabilities(cc, optin_smem=smem_optin)
    if reg_file_bytes > 0:
      caps["register_file_bytes_per_sm"] = reg_file_bytes
    return TargetProfile(
      kind="cuda",
      name=name,
      num_compute_units=sm_count,
      vector_width=warp,
      l1_bytes=smem,
      l2_bytes=l2,
      tile_bytes=config.tile_bytes,
      shared_mem_bytes=smem,
      max_threads_per_block=max_threads,
      unified_memory=integrated,
      supports_float64=True,
      compute_capability=cc,
      prefer_interchange=False,
      **caps,
    )

  def _cached_kernel(self, key: str, plan: KernelPlan | None = None):
    """Restore the launch convention together with the function, including duplicates."""
    entry = self._compiled_cache.get(key)
    if entry is None:
      return None
    if len(entry) >= 3:
      kernel, direct_ptx, ptx_dyn_smem = entry[0], entry[1], entry[2]
    else:
      kernel, direct_ptx, ptx_dyn_smem = entry[0], entry[1], None
    if plan is not None:
      # Direct PTX uses an unsplit grid even when the CUDA source supports Split-K.
      plan.extra["compiled_by_ptx"] = direct_ptx
      if direct_ptx and ptx_dyn_smem is not None:
        tm = plan.extra.get("tiled")
        if isinstance(tm, dict):
          tm["ptx_dynamic_smem_bytes"] = int(ptx_dyn_smem)
    return kernel

  def compile(
    self,
    plan: KernelPlan,
    *,
    allow_ptx: bool = True,
    source: str | None = None,
    arch_accelerated: bool | None = None,
  ):
    mode = self._effective_compiler()
    canon = _canonicalize_cuda_kernel(plan.source if source is None else source)
    am = 1 if plan.extra.get("approx_math") else 0
    tiled_extra = plan.extra.get("tiled")
    aa_flag = bool(
      (plan.extra.get("arch_accelerated") or (isinstance(tiled_extra, dict) and tiled_extra.get("arch_accelerated")))
      if arch_accelerated is None
      else arch_accelerated
    )
    cache_key = f"{mode}:{am}:{int(aa_flag)}:{canon}"
    with self._cache_lock:
      cached = self._cached_kernel(cache_key, plan if source is None else None)
    if cached is not None:
      record_cache_event("kernel_hit")
      smem = _plan_dynamic_smem(plan)
      if smem > 0:
        self._set_func_max_smem(cached, smem)
      return cached
    if mode == "ptx" and allow_ptx and source is None:
      with self._cache_lock:
        ptx_arch = self._ptx_arch
      ptx_body = emit_ptx_entry_body(plan, entry_name="parakeet_kernel", arch=ptx_arch)
      if ptx_body is not None:
        loaded = self._load_ptx_entries([ptx_body], ["parakeet_kernel"])
        if loaded is not None:
          kernel = loaded[0]
          plan.extra["compiled_by_ptx"] = True
          smem = _plan_dynamic_smem(plan)
          if smem > 0:
            self._set_func_max_smem(kernel, smem)
          tm = plan.extra.get("tiled")
          ptx_dyn = (
            int(tm["ptx_dynamic_smem_bytes"]) if (isinstance(tm, dict) and "ptx_dynamic_smem_bytes" in tm) else None
          )
          with self._cache_lock:
            self._compiled_cache[cache_key] = (kernel, True, ptx_dyn)
            self.ptx_compiled_count += 1
          return kernel
    if mode == "nvcc":
      binary = self._compile_nvcc_binary(canon, arch_accelerated=True) if aa_flag else self._compile_nvcc_binary(canon)
      if binary is not None:
        mod = self._load_binary_module(binary)
        kernel = mod.get_function("parakeet_kernel")
        with self._cache_lock:
          self._compiled_cache[cache_key] = (kernel, False)
          self.nvcc_compiled_count += 1
        return kernel
    am_bool = bool(plan.extra.get("approx_math"))
    binary = (
      self._compile_nvrtc_binary(canon, approx_math=am_bool, arch_accelerated=True)
      if aa_flag
      else self._compile_nvrtc_binary(canon, approx_math=am_bool)
    )
    if binary is not None:
      mod = self._load_binary_module(binary)
      kernel = mod.get_function("parakeet_kernel")
    else:
      arch_sm = self._target_arch(accelerated=True) if aa_flag else None
      if arch_sm:
        try:
          kernel = self.cp.RawKernel(canon, "parakeet_kernel", options=(f"--gpu-architecture={arch_sm}",))
          kernel.compile()
        except Exception:  # noqa: BLE001
          kernel = self.cp.RawKernel(canon, "parakeet_kernel")
          kernel.compile()
      else:
        kernel = self.cp.RawKernel(canon, "parakeet_kernel")
        kernel.compile()  # surface compilation problems here, not at first launch
    with self._cache_lock:
      self._compiled_cache[cache_key] = (kernel, False)
      self.nvrtc_compiled_count += 1
    return kernel

  def compile_variant(self, plan: KernelPlan, var_idx: int):
    """Compile a single deferred tiled variant (``var_idx == -2`` compiles
    ``non_cluster_fallback``, other ``var_idx < 0`` compiles ``plan`` itself)
    on demand, reusing the alpha-canonical memory and disk binary cache."""
    mode = self._effective_compiler()
    tiled_meta = plan.extra.get("tiled") or {}
    if var_idx == -2:
      fb = tiled_meta.get("non_cluster_fallback")
      if fb is None:
        return None
      if fb.get("compiled") is not None:
        return fb["compiled"]
      fb_src = _materialize_variant_source(fb)
      if not fb_src:
        return None
      fb["compiled"] = self.compile(plan, source=fb_src, arch_accelerated=bool(fb.get("arch_accelerated", False)))
      return fb["compiled"]
    if var_idx < 0:
      if plan.compiled is None:
        plan.compiled = self.compile(plan)
      return plan.compiled
    variants = tiled_meta.get("variants") or ()
    if var_idx >= len(variants):
      if plan.compiled is None:
        plan.compiled = self.compile(plan)
      return plan.compiled
    v = variants[var_idx]
    if v.get("compiled") is not None:
      if var_idx == 0 and plan.compiled is None:
        plan.compiled = v["compiled"]
      return v["compiled"]
    vsrc = _materialize_variant_source(v)
    am = bool(plan.extra.get("approx_math"))
    aa_flag = bool(
      v.get("arch_accelerated") or plan.extra.get("arch_accelerated") or tiled_meta.get("arch_accelerated")
    )
    vcanon = _canonicalize_cuda_kernel(vsrc)
    vkey = f"{mode}:{int(am)}:{int(aa_flag)}:{vcanon}"
    with self._cache_lock:
      cached = self._cached_kernel(vkey)
    if cached is not None:
      record_cache_event("kernel_hit")
      v["compiled"] = cached
      if var_idx == 0 and plan.compiled is None:
        plan.compiled = cached
      return cached
    binary = None
    used_kind = "nvrtc"
    if mode == "nvcc":
      binary = (
        self._compile_nvcc_binary(vcanon, arch_accelerated=True) if aa_flag else self._compile_nvcc_binary(vcanon)
      )
      if binary is not None:
        used_kind = "nvcc"
    if binary is None:
      binary = (
        self._compile_nvrtc_binary(vcanon, approx_math=am, arch_accelerated=True)
        if aa_flag
        else self._compile_nvrtc_binary(vcanon, approx_math=am)
      )
    if binary is not None:
      mod = self._load_binary_module(binary)
      fn = mod.get_function("parakeet_kernel")
    else:
      fn = self.cp.RawKernel(vcanon, "parakeet_kernel")
      fn.compile()
    with self._cache_lock:
      self._compiled_cache[vkey] = (fn, False)
      if used_kind == "nvcc":
        self.nvcc_compiled_count += 1
      else:
        self.nvrtc_compiled_count += 1
    v["compiled"] = fn
    if var_idx == 0 and plan.compiled is None:
      plan.compiled = fn
    return fn

  def compile_module(
    self,
    plans: list[KernelPlan],
    *,
    defer_cublas: bool = False,
    defer_variants: bool = False,
    shape_hints: dict[str, int] | None = None,
    sm_count: int = 0,
    profile: TargetProfile | None = None,
  ) -> None:
    """Compile all alpha-unique uncompiled CUDA kernels of a module.

    Depending on ``config.cuda_compiler`` (``"ptx"``, ``"nvrtc"``, ``"nvcc"``):
    - ``"ptx"``: emits eligible kernels directly to PTX 7.8 in a single driver
      JIT load and routes remaining kernels through headerless NVRTC chunks.
    - ``"nvrtc"``: compiles all chunks via headerless NVRTC + CUBIN disk cache.
    - ``"nvcc"``: compiles chunks via ``nvcc --cubin -O3`` + CUBIN disk cache
      (falling back to NVRTC if ``nvcc`` is unavailable).

    When ``defer_cublas`` is True, dense GEMM plans eligible for ``cuBLASLt``
    skip eager compilation (compiling lazily on demand only if ``cuBLASLt``
    declines a runtime shape/alignment). When ``defer_variants`` is True,
    non-``cuBLASLt`` multi-variant plans precompile only their single predicted
    winning tile configuration in parallel across the thread pool, keeping all
    other tile configurations deferred until runtime wave selection needs them.
    """
    import hashlib

    mode = self._effective_compiler()
    # Each todo entry is (plan_or_none, canonical_src, cache_key, approx_math, arch_accelerated)
    todo: list[tuple[KernelPlan | None, str, str, bool, bool]] = []
    seen_keys: set[str] = set()
    plan_keys: list[tuple[KernelPlan, str]] = []
    var_keys: list[tuple[dict, str]] = []
    for p in plans:
      tiled_meta = p.extra.get("tiled")
      variants = (tiled_meta.get("variants") or ()) if isinstance(tiled_meta, dict) else ()
      is_cublas = bool(defer_cublas and isinstance(tiled_meta, dict) and "gemm_storage" in tiled_meta)
      has_multi_vars = bool(defer_variants and len(variants) >= 2)
      am_flag = bool(p.extra.get("approx_math"))
      aa_flag = bool(
        p.extra.get("arch_accelerated") or (isinstance(tiled_meta, dict) and tiled_meta.get("arch_accelerated"))
      )
      am = 1 if am_flag else 0

      if is_cublas:
        if p.compiled is None and p.has_source:
          canon = _canonicalize_cuda_kernel(p.source)
          ckey = f"{mode}:{am}:{int(aa_flag)}:{canon}"
          cached = self._cached_kernel(ckey, p)
          if cached is not None:
            record_cache_event("kernel_hit")
            p.compiled = cached
        continue

      if has_multi_vars:
        # Predict and precompile ONLY the single winning variant in parallel;
        # leave all other tile configs untouched/lazy (compiled via -10 if ever chosen).
        eff_profile = profile if profile is not None else getattr(self, "profile", None)
        l2_bytes = int(eff_profile.l2_bytes) if eff_profile is not None else 0
        smem_per_sm = int(eff_profile.shared_mem_bytes) if eff_profile is not None else 0
        regs_per_sm, max_threads_per_sm = cuda_sm_occupancy_limits(eff_profile)
        best_idx = _predict_winning_variant(
          p,
          shape_hints,
          sm_count,
          l2_bytes=l2_bytes,
          smem_per_sm=smem_per_sm,
          regs_per_sm=regs_per_sm,
          max_threads_per_sm=max_threads_per_sm,
        )
        v = variants[best_idx]
        if v.get("compiled") is None:
          vsrc = _materialize_variant_source(v)
          vcanon = _canonicalize_cuda_kernel(vsrc)
          v_aa = bool(v.get("arch_accelerated") or aa_flag)
          vkey = f"{mode}:{am}:{int(v_aa)}:{vcanon}"
          var_keys.append((v, vkey))
          if best_idx == 0 and p.compiled is None:
            plan_keys.append((p, vkey))
          vcached = self._cached_kernel(vkey)
          if vcached is not None:
            record_cache_event("kernel_hit")
            v["compiled"] = vcached
            if best_idx == 0 and p.compiled is None:
              p.compiled = vcached
          elif vkey not in seen_keys:
            seen_keys.add(vkey)
            todo.append((None, vcanon, vkey, am_flag, v_aa))
        elif best_idx == 0 and p.compiled is None:
          p.compiled = v["compiled"]
        continue

      if p.compiled is None:
        canon = _canonicalize_cuda_kernel(p.source)
        ckey = f"{mode}:{am}:{int(aa_flag)}:{canon}"
        cached = self._cached_kernel(ckey, p)
        if cached is not None:
          record_cache_event("kernel_hit")
          p.compiled = cached
        else:
          plan_keys.append((p, ckey))
          if ckey not in seen_keys:
            seen_keys.add(ckey)
            todo.append((p, canon, ckey, am_flag, aa_flag))
      if tiled_meta is not None:
        for v in variants:
          if v.get("compiled") is not None:
            continue
          vsrc = _materialize_variant_source(v)
          vcanon = _canonicalize_cuda_kernel(vsrc)
          v_aa = bool(v.get("arch_accelerated") or aa_flag)
          vkey = f"{mode}:{am}:{int(v_aa)}:{vcanon}"
          var_keys.append((v, vkey))
          vcached = self._cached_kernel(vkey)
          if vcached is not None:
            record_cache_event("kernel_hit")
            v["compiled"] = vcached
          elif vkey not in seen_keys:
            seen_keys.add(vkey)
            todo.append((None, vcanon, vkey, am_flag, v_aa))

    def _assign_all() -> None:
      for p, ckey in plan_keys:
        if p.compiled is None:
          p.compiled = self._cached_kernel(ckey, p)
      for v, vkey in var_keys:
        if v.get("compiled") is None:
          v["compiled"] = self._cached_kernel(vkey)

    if not todo:
      _assign_all()
      return

    # 1. Direct PTX batch for all PTX-eligible kernels (single driver JIT load)
    ptx_todo: list[tuple[KernelPlan, str, str, bool, bool, str, str]] = []
    c_todo: list[tuple[KernelPlan | None, str, str, bool, bool]] = []
    if mode == "ptx":
      with self._cache_lock:
        ptx_arch = self._ptx_arch
      for idx, (p, canon, ckey, am_flag, aa_flag) in enumerate(todo):
        if p is not None:
          ename = f"parakeet_ptx_{idx}"
          body = emit_ptx_entry_body(p, entry_name=ename, arch=ptx_arch)
          if body is not None:
            ptx_todo.append((p, canon, ckey, am_flag, aa_flag, ename, body))
            continue
        c_todo.append((p, canon, ckey, am_flag, aa_flag))
    else:
      c_todo = list(todo)

    if ptx_todo:
      loaded = self._load_ptx_entries([b for _, _, _, _, _, _, b in ptx_todo], [n for _, _, _, _, _, n, _ in ptx_todo])
      if loaded is not None:
        for (p_ptx, _, _, _, _, _, _), fn in zip(ptx_todo, loaded):
          p_ptx.extra["compiled_by_ptx"] = True
          smem = _plan_dynamic_smem(p_ptx)
          if smem > 0:
            self._set_func_max_smem(fn, smem)
        with self._cache_lock:
          for (p_ptx, _, ckey, _, _, _, _), fn in zip(ptx_todo, loaded):
            tm = p_ptx.extra.get("tiled")
            ptx_dyn = (
              int(tm["ptx_dynamic_smem_bytes"]) if (isinstance(tm, dict) and "ptx_dynamic_smem_bytes" in tm) else None
            )
            self._compiled_cache[ckey] = (fn, True, ptx_dyn)
          self.ptx_compiled_count += len(ptx_todo)
      else:
        c_todo.extend((p, canon, ckey, am_flag, aa_flag) for p, canon, ckey, am_flag, aa_flag, _, _ in ptx_todo)

    if not c_todo:
      _assign_all()
      return

    def _body_len(canon: str) -> int:
      return len(canon) - (len(PRELUDE) if canon.startswith(PRELUDE) else 0)

    def _compile_single_pair(
      canon: str, ckey: str, *, approx_math: bool, arch_accelerated: bool
    ) -> tuple[str, list[tuple[str, object]]]:
      binary = None
      used_kind = "nvrtc"
      if mode == "nvcc":
        binary = (
          self._compile_nvcc_binary(canon, arch_accelerated=True)
          if arch_accelerated
          else self._compile_nvcc_binary(canon)
        )
        if binary is not None:
          used_kind = "nvcc"
      if binary is None:
        binary = (
          self._compile_nvrtc_binary(canon, approx_math=approx_math, arch_accelerated=True)
          if arch_accelerated
          else self._compile_nvrtc_binary(canon, approx_math=approx_math)
        )
      if binary is not None:
        mod = self._load_binary_module(binary)
        fn = mod.get_function("parakeet_kernel")
      else:
        fn = self.cp.RawKernel(canon, "parakeet_kernel")
        fn.compile()
      return used_kind, [(ckey, fn)]

    def _build_chunk(
      chunk: list[tuple[KernelPlan | None, str, str, bool, bool]], approx_math: bool, arch_accelerated: bool
    ) -> tuple[str, list[tuple[str, object]]]:
      if len(chunk) == 1:
        _, canon, ckey, _, _ = chunk[0]
        return _compile_single_pair(canon, ckey, approx_math=approx_math, arch_accelerated=arch_accelerated)
      parts: list[str] = [PRELUDE]
      for idx, (_, canon, _, _, _) in enumerate(chunk):
        start = len(PRELUDE) if canon.startswith(PRELUDE) else 0
        m_ent = _KERNEL_ENTRY_RE.search(canon, start)
        assert m_ent is not None
        tail = canon[m_ent.start() :]
        parts.append(_KERNEL_ENTRY_RE.sub(rf"\1parakeet_k{idx}(", tail, count=1))
      code = "\n".join(parts)
      used_kind = "nvrtc"
      binary = None
      if mode == "nvcc":
        binary = (
          self._compile_nvcc_binary(code, arch_accelerated=True)
          if arch_accelerated
          else self._compile_nvcc_binary(code)
        )
        if binary is not None:
          used_kind = "nvcc"
      if binary is None:
        binary = (
          self._compile_nvrtc_binary(code, approx_math=approx_math, arch_accelerated=True)
          if arch_accelerated
          else self._compile_nvrtc_binary(code, approx_math=approx_math)
        )
      if binary is not None:
        mod = self._load_binary_module(binary)
      else:
        mod = self.cp.RawModule(code=code)
        mod.compile()
      return used_kind, [(ckey, mod.get_function(f"parakeet_k{idx}")) for idx, (_, _, ckey, _, _) in enumerate(chunk)]

    # Partition into single-kernel tasks (standalone sources with top-level helper
    # declarations or heavy >=10 KiB kernels like FlashAttention / WMMA / SVD) and
    # batched small-kernel chunks. Isolating heavy kernels avoids serializing two
    # slow NVRTC compiles in one chunk and preserves per-kernel CUBIN cache keys.
    max_workers = min(os.cpu_count() or 1, 8)
    heavy_threshold = 10_000
    chunk_specs: list[tuple[int, list[tuple[KernelPlan | None, str, str, bool, bool]], bool, bool]] = []
    light_by_flags: dict[tuple[bool, bool], list[tuple[KernelPlan | None, str, str, bool, bool]]] = {
      (False, False): [],
      (True, False): [],
      (False, True): [],
      (True, True): [],
    }
    for item in c_todo:
      _, canon, _, am_flag, aa_flag = item
      start = len(PRELUDE) if canon.startswith(PRELUDE) else 0
      m_ent = _KERNEL_ENTRY_RE.search(canon, start)
      blen = len(canon) - start
      can_batch = len(c_todo) > 1 and m_ent is not None and not canon[start : m_ent.start()].strip()
      if not can_batch or blen >= heavy_threshold:
        chunk_specs.append((blen, [item], am_flag, aa_flag))
      else:
        light_by_flags[(am_flag, aa_flag)].append(item)

    for (am_flag, aa_flag), group in light_by_flags.items():
      if not group:
        continue
      sorted_grp = sorted(group, key=lambda item: hashlib.sha256(item[1].encode()).hexdigest())
      n_w = min(max(1, (len(sorted_grp) + 5) // 6), max_workers)
      for i in range(n_w):
        c = sorted_grp[i::n_w]
        if c:
          chunk_specs.append((sum(_body_len(it[1]) for it in c), c, am_flag, aa_flag))

    # LPT order: start the heaviest NVRTC jobs first so light chunks complete in their shadow.
    chunk_specs.sort(key=lambda spec: -spec[0])

    if len(chunk_specs) <= 1:
      chunk_outs = [_build_chunk(chunk_specs[0][1], chunk_specs[0][2], chunk_specs[0][3])] if chunk_specs else []
    else:
      from concurrent.futures import ThreadPoolExecutor

      dev_id = int(self.cp.cuda.runtime.getDevice())

      def _worker(spec: tuple[int, list[tuple[KernelPlan | None, str, str, bool, bool]], bool, bool]):
        with self.cp.cuda.Device(dev_id):
          return _build_chunk(spec[1], spec[2], spec[3])

      with ThreadPoolExecutor(
        max_workers=min(len(chunk_specs), max_workers), initializer=cache_worker_initializer()
      ) as pool:
        chunk_outs = list(pool.map(_worker, chunk_specs))

    with self._cache_lock:
      for used_kind, pairs in chunk_outs:
        for ckey, fn in pairs:
          self._compiled_cache[ckey] = (fn, False)
        if used_kind == "nvcc":
          self.nvcc_compiled_count += len(pairs)
        else:
          self.nvrtc_compiled_count += len(pairs)
      _assign_all()

  def _alloc_with_oom_retry(self, alloc_fn):
    try:
      return alloc_fn()
    except Exception as exc:
      oom_cls = getattr(getattr(self.cp.cuda, "memory", None), "OutOfMemoryError", None)
      if oom_cls is None or not isinstance(exc, oom_cls):
        raise
      release_cached_cuda_arenas(allow_active=True)
      try:
        self.cp.get_default_memory_pool().free_all_blocks()
      except Exception:  # noqa: BLE001
        pass
      return alloc_fn()

  def to_device(self, host: np.ndarray):
    return self._alloc_with_oom_retry(lambda: self.cp.asarray(host))

  def zeros(self, n: int, dtype):
    return self._alloc_with_oom_retry(lambda: self.cp.zeros(n, dtype=dtype))

  def empty(self, nbytes: int):
    return self._alloc_with_oom_retry(lambda: self.cp.empty(nbytes, dtype=np.uint8))

  def _set_func_max_smem(self, kernel, smem: int) -> None:
    """Configure CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES (8) for opt-in >48 KiB SMEM."""
    if smem <= 0:
      return
    fn_ptr = _cu_fn_ptr(kernel)
    lock = getattr(self, "_cache_lock", None)
    if lock is not None:
      with lock:
        cfg = getattr(self, "_smem_configured", None)
        if cfg is None:
          cfg = {}
          self._smem_configured = cfg
        if fn_ptr and cfg.get(fn_ptr, 0) >= smem:
          return
    else:
      cfg = getattr(self, "_smem_configured", None)
      if cfg is None:
        cfg = {}
        self._smem_configured = cfg
      if fn_ptr and cfg.get(fn_ptr, 0) >= smem:
        return
    ok = False
    if fn_ptr:
      # 1. CuPy driver API directly (works on cupy.cuda.function.Function & RawKernel)
      drv_mod = getattr(self.cp.cuda, "driver", None)
      fsa = getattr(drv_mod, "funcSetAttribute", None) if drv_mod is not None else None
      if fsa is not None:
        try:
          fsa(fn_ptr, 8, int(smem))
          ok = True
        except Exception:  # noqa: BLE001
          ok = False
      # 2. Native CUDA dispatch runtime (calls cuFuncSetAttribute via libcuda.so.1)
      if not ok:
        native = getattr(self, "_native_rt", None)
        if native is None:
          native = try_load_native_cuda_rt()
          self._native_rt = native
        if native is not None:
          rc = int(native.lib.parakeet_cu_set_func_max_smem(fn_ptr, int(smem)))
          if rc == 0:
            ok = True
    # 3. RawKernel property fallback
    if not ok and hasattr(kernel, "max_dynamic_shared_size_bytes"):
      kernel.max_dynamic_shared_size_bytes = int(smem)
      ok = True
    if ok and fn_ptr:
      if lock is not None:
        with lock:
          cfg[fn_ptr] = int(smem)
      else:
        cfg[fn_ptr] = int(smem)

  def launch(
    self,
    kernel,
    plan: KernelPlan,
    n: int,
    args: list,
    *,
    block_threads: int | None = None,
    shared_mem: int = 0,
    grid_3d: tuple[int, int, int] | None = None,
    cluster_dim: tuple[int, int, int] | None = None,
    native_rt=None,
  ) -> None:
    tiled_meta = plan.extra.get("tiled")
    if tiled_meta is not None:
      thr = int(block_threads if block_threads is not None else tiled_meta.get("threads", BLOCK_THREADS))
      smem = int(shared_mem if shared_mem > 0 else _plan_dynamic_smem(plan))
      if smem > 0:
        self._set_func_max_smem(kernel, smem)
      if cluster_dim is not None and any(int(c) > 1 for c in cluster_dim):
        cx, cy, cz = (int(cluster_dim[0]), int(cluster_dim[1]), int(cluster_dim[2]))
        gx, gy, gz = grid_3d if grid_3d is not None else (int(n), 1, 1)
        fn_ptr = _cu_fn_ptr(kernel)
        if native_rt is None or not native_rt.has_cluster_launch or not fn_ptr:
          raise RuntimeError("Cluster launch requested without cuLaunchKernelEx support")
        keep = []
        kargs = (ctypes.c_void_p * len(args))()
        for i, a in enumerate(args):
          if hasattr(a, "data") and hasattr(a.data, "ptr"):
            box = ctypes.c_uint64(int(a.data.ptr))
            keep.append(box)
            kargs[i] = ctypes.addressof(box)
          elif isinstance(a, np.generic):
            arr_box = np.array([a])
            keep.append(arr_box)
            kargs[i] = arr_box.ctypes.data
          elif isinstance(a, bool):
            box = ctypes.c_bool(a)
            keep.append(box)
            kargs[i] = ctypes.addressof(box)
          elif isinstance(a, float):
            sc_idx = i - 2
            if 0 <= sc_idx < len(plan.scalars) and plan.scalars[sc_idx].type.bits == 32:
              box = ctypes.c_float(a)
            else:
              box = ctypes.c_double(a)
            keep.append(box)
            kargs[i] = ctypes.addressof(box)
          else:
            box = ctypes.c_int64(int(a))
            keep.append(box)
            kargs[i] = ctypes.addressof(box)
        stream_ptr = int(self.cp.cuda.get_current_stream().ptr)
        rc = int(
          native_rt.lib.parakeet_cu_launch_cluster_ex_py(
            ctypes.c_void_p(int(fn_ptr)), gx, gy, gz, thr, smem, ctypes.c_void_p(stream_ptr), kargs, cx, cy, cz
          )
        )
        if rc != 0:
          raise RuntimeError(f"cuLaunchKernelEx cluster launch failed (rc={rc})")
        return
      kernel((n,), (thr,), tuple(args), shared_mem=smem)
      return
    grid = (n + BLOCK - 1) // BLOCK
    kernel((grid,), (BLOCK,), tuple(args))

  def to_host(self, dev, host: np.ndarray) -> None:
    dev.get(out=host)  # straight into the host's memory, no intermediate array

  def to_host_slice(self, dev, dev_off: int, host: np.ndarray) -> None:
    n = int(host.nbytes)
    dev.view(self.cp.uint8).ravel()[dev_off : dev_off + n].get(out=host)

  def read(self, dev) -> np.ndarray:
    return self.cp.asnumpy(dev)


class SimulatorDriver:
  """Compiles CUDA kernels as C++ and runs their thread grid on the CPU."""

  name = "simulator"
  device_name = "CUDA simulator (CPU)"

  def __init__(self) -> None:
    tc = toolchain.get_toolchain()
    if tc.kind == "msvc" or os.name == "nt":
      raise BackendUnavailable("the CUDA simulator is only available on POSIX systems with GCC or Clang")
    self.cxx = self._find_cxx(tc)
    self.profile = TargetProfile(
      kind="cuda",
      name=self.device_name,
      num_compute_units=4,
      vector_width=32,
      l1_bytes=48 * 1024,
      l2_bytes=4 * 1024 * 1024,
      tile_bytes=config.tile_bytes,
      shared_mem_bytes=163 * 1024,
      max_threads_per_block=1024,
      unified_memory=False,
      supports_float64=True,
      compute_capability=(8, 0),
      prefer_interchange=False,
      **cuda_arch_capabilities((8, 0), optin_smem=163 * 1024),
    )

  @staticmethod
  def _find_cxx(tc) -> str:
    cc = tc.cc[0]
    base = os.path.basename(cc)
    guesses = []
    if "clang" in base:
      guesses.append(cc.replace("clang", "clang++"))
    if "gcc" in base:
      guesses.append(cc.replace("gcc", "g++"))
    guesses += ["c++", "g++", "clang++"]
    for g in guesses:
      path = shutil.which(g) or (g if os.path.exists(g) else None)
      if path:
        return path
    raise BackendUnavailable("the CUDA simulator needs a C++ compiler (c++, g++ or clang++) on PATH")

  def compile(self, plan: KernelPlan, source: str | None = None, *, tma_params: tuple[str, ...] | None = None):
    em = CudaEmitter()
    casts = ["*(long long*)a[0]", "*(long long*)a[1]"]
    k = 2
    for v in plan.scalars:
      casts.append(f"*({em.ctype(v.type)}*)a[{k}]")
      k += 1
    casts += [f"(int*)a[{k}]", f"(long long*)a[{k + 1}]"]
    k += 2
    for v in plan.bufs:
      casts.append(f"({em.ctype(v.type.elt)}*)a[{k}]")
      k += 1
    tiled_m = plan.extra.get("tiled")
    if (
      isinstance(tiled_m, dict)
      and source is None
      and (tiled_m.get("has_work_counter") or tiled_m.get("persistent_mode") == 2)
    ):
      casts.append(f"(unsigned int*)a[{k}]")
      k += 1
    if tma_params is None:
      tma_params = tuple((tiled_m or {}).get("tma_descriptor_params") or ()) if source is None else ()
    for _ in tma_params:
      casts.append(f"(const void*)a[{k}]")
      k += 1
    src_body = plan.source if source is None else source
    if plan.extra.get("tiled") is not None:
      trampoline = (
        '\nextern "C" __attribute__((visibility("default"))) '
        "void parakeet_sim_launch(long long grid, long long block, void** a) {\n"
        "  if (grid <= 0 || block <= 0) return;\n"
        "  gridDim.x = (unsigned int)grid;\n"
        "  blockDim.x = (unsigned int)block;\n"
        "  parakeet_sim_barrier.init(block);\n"
        "  for (int w = 0; w < 32; ++w) parakeet_sim_warp_barriers[w].init(block >= 32 ? 32 : block);\n"
        "  for (int nb = 0; nb < 16; ++nb) parakeet_sim_named_barriers[nb].init(0);\n"
        "  std::vector<std::thread> threads;\n"
        "  threads.reserve((size_t)block);\n"
        "  for (long long t = 0; t < block; t++) {\n"
        "    threads.emplace_back([&, t]() {\n"
        "      threadIdx.x = (unsigned int)t;\n"
        "      for (long long b = 0; b < grid; b++) {\n"
        "        parakeet_sim_barrier.wait();\n"
        "        if (t == 0) blockIdx.x = (unsigned int)b;\n"
        "        parakeet_sim_barrier.wait();\n"
        f"        parakeet_kernel({', '.join(casts)});\n"
        "        parakeet_sim_barrier.wait();\n"
        "      }\n"
        "    });\n"
        "  }\n"
        "  for (auto& th : threads) th.join();\n"
        "}\n"
      )
      source_full = SIM_SHIM_TILED + src_body + trampoline
    else:
      trampoline = (
        '\nextern "C" __attribute__((visibility("default"))) '
        "void parakeet_sim_launch(long long grid, long long block, void** a) {\n"
        "  for (long long b = 0; b < grid; b++) {\n"
        "    for (long long t = 0; t < block; t++) {\n"
        "      gridDim.x = (unsigned int)grid; blockIdx.x = (unsigned int)b; blockDim.x = (unsigned int)block; threadIdx.x = (unsigned int)t;\n"
        f"      parakeet_kernel({', '.join(casts)});\n"
        "    }\n  }\n}\n"
      )
      source_full = SIM_SHIM + src_body + trampoline
    path = self._build(source_full, threaded=plan.extra.get("tiled") is not None)
    lib = toolchain.load(path)
    lib.parakeet_sim_launch.restype = None
    lib.parakeet_sim_launch.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    return lib

  def splitk_reduce(self, dst_dev: np.ndarray, ws_dev: np.ndarray, numel: int, sk: int, spec=None) -> None:
    ws_f = ws_dev.view(np.float32)[: sk * numel].reshape(sk, numel)
    dst_f = dst_dev.view(np.float32)[:numel]
    acc = ws_f[0].copy()
    for s in range(1, sk):
      acc += ws_f[s]
    dst_f[...] = acc

  def _build(self, source: str, threaded: bool = False):
    import hashlib
    import subprocess
    import tempfile
    from pathlib import Path

    tc = toolchain.get_toolchain()
    digest = hashlib.sha256((source + self.cxx).encode()).hexdigest()[:24]
    cdir = toolchain.user_cache_dir()
    out = cdir / f"parakeet_cudasim_{digest}{tc.ext}"
    if out.exists():
      return out
    with tempfile.TemporaryDirectory(prefix="parakeet_build_", dir=cdir) as d:
      src = Path(d) / "kernel.cpp"
      src.write_text(source)
      tmp = Path(d) / out.name
      cmd = [self.cxx, "-O1", "-std=c++14", "-fwrapv", "-w", "-shared", "-fPIC"]
      if threaded:
        cmd.append("-pthread")
      cmd += [str(src), "-o", str(tmp)]
      proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False)
      if proc.returncode != 0:
        kept = cdir / f"failed_{digest}.cpp"
        shutil.copyfile(src, kept)
        raise InternalError(
          "a generated CUDA kernel is not valid C++ (a Parakeet bug - please report it).\n"
          f"  source kept at: {kept}\n" + "\n".join(proc.stderr.splitlines()[:30])
        )
      try:
        os.link(tmp, out)
      except FileExistsError:
        pass
      except OSError:
        if not out.exists():
          try:
            os.replace(tmp, out)
          except OSError:
            if not out.exists():
              raise
    return out

  def to_device(self, host: np.ndarray):
    return host.copy()  # a separate "device" copy, like a real GPU

  def zeros(self, n: int, dtype):
    return np.zeros(n, dtype=dtype)

  def empty(self, nbytes: int):
    return np.full(nbytes, 0xA5, dtype=np.uint8)  # recognisable garbage: nothing may rely on it

  def launch(
    self,
    kernel,
    plan: KernelPlan,
    n: int,
    args: list,
    *,
    block_threads: int | None = None,
    shared_mem: int = 0,
    grid_3d: tuple[int, int, int] | None = None,
    cluster_dim: tuple[int, int, int] | None = None,
    native_rt=None,
  ) -> None:
    _ = (shared_mem, grid_3d, native_rt)
    if cluster_dim is not None and any(int(c) > 1 for c in cluster_dim):
      raise RuntimeError("SimulatorDriver cannot execute multi-CTA cluster launches; select non_cluster_fallback")
    tiled_meta = plan.extra.get("tiled")
    if tiled_meta is not None:
      thr = int(block_threads if block_threads is not None else tiled_meta.get("threads", BLOCK_THREADS))
      grid, block = n, thr
    else:
      grid, block = (n + BLOCK - 1) // BLOCK, BLOCK
    keep = []
    ptrs = (ctypes.c_void_p * len(args))()
    for i, a in enumerate(args):
      if a is None:
        ptrs[i] = 0
      elif isinstance(a, np.ndarray):
        ptrs[i] = a.ctypes.data
      elif isinstance(a, ctypes.Structure):
        keep.append(a)
        ptrs[i] = ctypes.addressof(a)
      else:
        box = np.array([a])
        keep.append(box)
        ptrs[i] = box.ctypes.data
    n_expected = 2 + len(plan.scalars) + 2 + len(plan.bufs)
    if len(args) < n_expected:
      raise ValueError(f"SimulatorDriver.launch received {len(args)} args, expected at least {n_expected}")
    with _SIM_LOCK:
      kernel.parakeet_sim_launch(grid, block, ptrs)

  def to_host(self, dev, host: np.ndarray) -> None:
    host[...] = dev

  def to_host_slice(self, dev, dev_off: int, host: np.ndarray) -> None:
    n = int(host.nbytes)
    host[...] = dev.view(np.uint8).ravel()[dev_off : dev_off + n]

  def read(self, dev) -> np.ndarray:
    return dev


class _SimTmaDesc(ctypes.Structure):
  """Matches ``struct ParakeetSimTmaDesc`` in ``SIM_SHIM_TILED`` field-for-field."""

  _fields_ = [
    ("base", ctypes.c_void_p),
    ("dim0", ctypes.c_int64),
    ("dim1", ctypes.c_int64),
    ("stride1_bytes", ctypes.c_int64),
    ("elem_bytes", ctypes.c_int32),
    ("box0", ctypes.c_int32),
    ("box1", ctypes.c_int32),
    ("swizzle_enum", ctypes.c_int32),
    ("elem_stride0", ctypes.c_int32),
    ("elem_stride1", ctypes.c_int32),
  ]


class _PkBuf(ctypes.Structure):
  _fields_ = [
    ("data", ctypes.c_void_p),
    ("nbytes", ctypes.c_int64),
    ("refcount", ctypes.c_int64),
    ("flags", ctypes.c_int64),
  ]


_STRUCT_FMT = {
  "bool": "?", "int8": "b", "int16": "h", "int32": "i", "int64": "q",
  "uint8": "B", "uint16": "H", "uint32": "I", "uint64": "Q",
  "float32": "f", "float64": "d",
}  # fmt: skip

_PKBUF_UNPACK = struct.Struct("<Qq8xq").unpack_from
_UNPACK_P = struct.Struct("<Q").unpack_from


def _build_fast_meta(plan: KernelPlan):
  """Precompute byte offsets into ``plan.host_struct`` for fast kernel dispatch."""
  cls = plan.host_struct
  ctx_size = ctypes.sizeof(cls)
  scalars = []
  for v in plan.scalars:
    off = getattr(cls, v.name).offset
    scalars.append((off, struct.Struct("<" + _STRUCT_FMT[v.type.name]).unpack_from, v.type.dtype.type))
  buf_offsets = tuple(getattr(cls, v.name).offset for v in plan.bufs)
  written_mask = tuple(v.uid in plan.written for v in plan.bufs)
  tiled_meta = plan.extra.get("tiled")
  tiled_spec = None
  if tiled_meta is not None:
    dims = []
    for kind, val in tiled_meta["shape"]:
      if kind == "c":
        dims.append((0, val))
      else:
        dims.append((1, getattr(cls, val).offset))
    sk_meta = tiled_meta.get("split_k") or (
      None if plan.extra.get("compiled_by_ptx") else tiled_meta.get("simt_split_k")
    )
    sk_spec = None
    if sk_meta is not None:
      k_kind, k_val = sk_meta["k_dim"]
      sk_spec = (
        0 if k_kind == "c" else 1,
        k_val if k_kind == "c" else getattr(cls, k_val).offset,
        sk_meta["out_buf_idx"],
        int(sk_meta.get("out_buf_mask", 0)),
      )
    tiled_spec = (tiled_meta["bm"], tiled_meta["bn"], tuple(dims), sk_spec)
  return (ctx_size, tuple(scalars), buf_offsets, written_mask, tiled_spec, plan.loop.kind == "map")


def _resolve_spec_shape_hints(spec, arrays=()) -> dict[str, int]:
  """Resolve SSA integer variable names to concrete dimension sizes for ``spec``.

  Combines actual runtime ``arrays`` shapes (when provided) with specialization
  ``dim_samples`` and propagates pure integer expressions across ``fn.body`` and
  outlined ``fn.subfunctions`` so ``compile_module`` can predict the single
  winning WMMA tile variant before launch.
  """
  fn = getattr(spec, "function", None)
  if fn is None:
    return {}
  vals: dict[str, int] = {}

  root_uids: dict[int, int] = {uid: int(v) for uid, v in getattr(fn, "dim_samples", {}).items()}
  if arrays:
    arr_params = [entry[-1] for entry in getattr(spec, "plan", ()) if entry and entry[0] != "s"]
    if len(arr_params) == len(arrays):
      for ap, arr in zip(arr_params, arrays):
        sh = getattr(arr, "shape", None)
        if sh is not None and len(sh) == len(ap.shape):
          for v, dim_sz in zip(ap.shape, sh):
            root_uids[v.uid] = int(dim_sz)

  def _eval_int(e: ir.Expr, uids: dict[int, int]) -> int | None:
    if isinstance(e, ir.Const) and isinstance(e.value, (int, np.integer)) and not isinstance(e.value, bool):
      return int(e.value)
    if isinstance(e, ir.Var):
      v = uids.get(e.uid)
      return v if v is not None else vals.get(e.name)
    if isinstance(e, ir.Cast):
      return _eval_int(e.arg, uids)
    if isinstance(e, ir.Prim):
      xs = [_eval_int(a, uids) for a in e.args]
      if any(x is None for x in xs):
        return None
      op = e.op
      if op == "mul":
        return xs[0] * xs[1]  # type: ignore[operator]
      if op == "add":
        return xs[0] + xs[1]  # type: ignore[operator]
      if op == "sub":
        return xs[0] - xs[1]  # type: ignore[operator]
      if op == "floordiv" and xs[1]:
        return xs[0] // xs[1]  # type: ignore[operator]
      if op == "mod" and xs[1]:
        return xs[0] % xs[1]  # type: ignore[operator]
      if op == "max":
        return max(xs[0], xs[1])  # type: ignore[type-var]
      if op == "min":
        return min(xs[0], xs[1])  # type: ignore[type-var]
    return None

  sub_uids: list[dict[int, int]] = [
    {uid: int(v) for uid, v in getattr(sf, "dim_samples", {}).items()} for sf in getattr(fn, "subfunctions", ())
  ]

  def _walk_fn(cur_fn: ir.Function, uids: dict[int, int]) -> None:
    for p in cur_fn.params:
      if isinstance(p, ir.ArrayParam):
        for v in p.shape:
          if v.uid in uids:
            vals[v.name] = uids[v.uid]
      elif isinstance(p, ir.Var) and p.uid in uids:
        vals[p.name] = uids[p.uid]
    for st in cur_fn.body:
      if isinstance(st, ir.Assign) and not isinstance(st.var.type, BufType) and st.var.type.kind in "iu":
        v = _eval_int(st.value, uids)
        if v is not None:
          uids[st.var.uid] = v
          vals[st.var.name] = v
      elif isinstance(st, ir.CallSub) and 0 <= st.sub_idx < len(sub_uids):
        sf = fn.subfunctions[st.sub_idx]
        sf_u = sub_uids[st.sub_idx]
        for sp_p, arg in zip(sf.params, st.args):
          if isinstance(sp_p, ir.Var) and not isinstance(sp_p.type, BufType):
            av = _eval_int(arg, uids)
            if av is not None:
              sf_u.setdefault(sp_p.uid, av)
              vals.setdefault(sp_p.name, av)

  _walk_fn(fn, root_uids)
  for sf, sf_u in zip(getattr(fn, "subfunctions", ()), sub_uids):
    _walk_fn(sf, sf_u)
  return vals


def _predict_winning_variant(
  plan: KernelPlan,
  shape_hints: dict[str, int] | None,
  sm_count: int,
  *,
  has_lockfree_reduce: bool = True,
  l2_bytes: int = 0,
  smem_per_sm: int = 0,
  regs_per_sm: int = 0,
  max_threads_per_sm: int = 0,
) -> int:
  """Predict the winning tiled variant index matching ``parakeet_select_tiled_variant``."""
  tiled_meta = plan.extra.get("tiled")
  if not isinstance(tiled_meta, dict):
    return 0
  variants = tiled_meta.get("variants") or ()
  if len(variants) <= 1 or not shape_hints:
    return 0
  shape_meta = tiled_meta.get("shape") or ()
  if len(shape_meta) < 2:
    return 0
  dims: list[int] = []
  for kind, val in shape_meta:
    d = int(val) if kind == "c" else shape_hints.get(val)
    if d is None or d <= 0:
      return 0
    dims.append(d)
  batch = math.prod(dims[:-2]) if len(dims) > 2 else 1
  m_dim, n_dim = dims[-2], dims[-1]
  k_dim = 0
  sk_meta = tiled_meta.get("split_k") or tiled_meta.get("simt_split_k")
  sk_buf_ok = False
  lf_buf_ok = False
  if isinstance(sk_meta, dict) and "k_dim" in sk_meta:
    kk, kv = sk_meta["k_dim"]
    k_val = int(kv) if kk == "c" else shape_hints.get(kv)
    if k_val is not None and k_val > 0:
      k_dim = k_val
      ob = int(sk_meta.get("out_buf_idx", -1))
      sk_buf_ok = ob >= 0 or ob == -2
      lf_buf_ok = ob >= 0 and has_lockfree_reduce

  best_idx, _, _, _, _, _ = select_tiled_variant_py(
    variants,
    sm_count=sm_count,
    batch=batch,
    m_dim=m_dim,
    n_dim=n_dim,
    k_dim=k_dim,
    sk_buf_ok=sk_buf_ok,
    lf_buf_ok=lf_buf_ok,
    l2_bytes=l2_bytes,
    smem_per_sm=smem_per_sm,
    regs_per_sm=regs_per_sm,
    max_threads_per_sm=max_threads_per_sm,
    elem_bytes=int(tiled_meta.get("elem_bytes", 4)),
    persistent_mode=0 if plan.extra.get("compiled_by_ptx") else int(tiled_meta.get("persistent_mode", 0)),
  )
  return best_idx


def _plan_dynamic_smem(plan: KernelPlan) -> int:
  """Return dynamic shared-memory bytes matching whichever backend compiled ``plan``."""
  tm = plan.extra.get("tiled")
  if not isinstance(tm, dict):
    return 0
  if plan.extra.get("compiled_by_ptx") and "ptx_dynamic_smem_bytes" in tm:
    return int(tm["ptx_dynamic_smem_bytes"])
  return int(tm.get("dynamic_smem_bytes", 0))


def _is_deferrable_plan(p: KernelPlan) -> bool:
  tiled_meta = p.extra.get("tiled")
  if not isinstance(tiled_meta, dict):
    return False
  return "gemm_storage" in tiled_meta or len(tiled_meta.get("variants") or ()) >= 2


def _build_native_descs(spec) -> tuple[ctypes.Array, int] | None:
  """Build a C ``ParakeetCuKDesc[]`` array for every kernel of ``spec.module`` once
  all eager device kernels have been compiled.  Deferred ``cuBLASLt`` GEMM and
  multi-variant WMMA entries are populated with ``cu_fn = 0`` / ``var_fn = 0``
  and compiled lazily on first actual selection via control hook ``-10``."""
  kernels = spec.module.kernels
  n = len(kernels)
  if n == 0:
    if getattr(spec.module, "has_argsort", False):
      return (ParakeetCuKDesc * 1)(), 0
    return None
  for k in kernels:
    p = k.device
    if p is not None and p.compiled is None and not _is_deferrable_plan(p):
      return None
  arr = (ParakeetCuKDesc * n)()
  for idx, k in enumerate(kernels):
    p = k.device
    d = arr[idx]
    if p is None or p.failed:
      d.cpu_only = 1
      continue
    if p.host_struct is None:
      continue
    if p.compiled is None and not _is_deferrable_plan(p):
      continue
    if len(p.scalars) > MAX_SCALARS or len(p.bufs) > MAX_BUFS:
      continue
    fn_ptr = _cu_fn_ptr(p.compiled) if p.compiled is not None else 0
    if not fn_ptr and not _is_deferrable_plan(p):
      continue
    cls = p.host_struct
    d.cu_fn = int(fn_ptr or 0)
    d.is_map = 2 if p.extra.get("grid_stride") else (1 if p.loop.kind == "map" else 0)
    d.has_errors = 1 if p.errors else 0
    tiled_meta = p.extra.get("tiled")
    if tiled_meta is not None:
      shape = tiled_meta["shape"]
      tma_ops = tiled_meta.get("tma_operands") or ()
      if len(shape) > MAX_TILED_DIMS or len(tma_ops) > MAX_TMA_OPS:
        d.cu_fn = 0
        continue
      d.is_tiled = 1
      d.block_threads = int(tiled_meta.get("threads", BLOCK_THREADS))
      d.dynamic_smem_bytes = _plan_dynamic_smem(p)
      d.static_smem_bytes = int(tiled_meta.get("static_smem_bytes", 0))
      d.regs_per_thread = int(tiled_meta.get("regs_per_thread", 0))
      d.elem_bytes = int(tiled_meta.get("elem_bytes", 4))
      d.persistent_mode = 0 if p.extra.get("compiled_by_ptx") else int(tiled_meta.get("persistent_mode", 0))
      d.has_work_counter = 1 if (d.persistent_mode == 2 or tiled_meta.get("has_work_counter")) else 0
      if d.dynamic_smem_bytes > 0 and p.compiled is not None:
        try:
          p.compiled.max_dynamic_shared_size_bytes = d.dynamic_smem_bytes
        except Exception:  # noqa: BLE001
          pass
      d.bm = int(tiled_meta["bm"])
      d.bn = int(tiled_meta["bn"])
      d.bk = int(tiled_meta.get("bk", 16))
      d.n_dims = len(shape)
      for di, (kind, val) in enumerate(shape):
        if kind == "c":
          d.dim_is_var[di] = 0
          d.dim_val[di] = int(val)
        else:
          d.dim_is_var[di] = 1
          d.dim_val[di] = int(getattr(cls, val).offset)
      sk_meta = tiled_meta.get("split_k") or (
        None if p.extra.get("compiled_by_ptx") else tiled_meta.get("simt_split_k")
      )
      if sk_meta is not None:
        d.split_k_enabled = 1
        k_kind, k_val = sk_meta["k_dim"]
        if k_kind == "c":
          d.split_k_dim_is_var = 0
          d.split_k_dim_val = int(k_val)
        else:
          d.split_k_dim_is_var = 1
          d.split_k_dim_val = int(getattr(cls, k_val).offset)
        d.split_k_out_buf = int(sk_meta["out_buf_idx"])
        d.split_k_out_mask = int(sk_meta.get("out_buf_mask", 0))
      dense = tiled_meta.get("dense_gemm")
      if dense is not None:
        operands, layouts = dense
        d.dense_gemm = {"float32": 1, "float16": 2, "bfloat16": 3, "float32_exact": 4}[
          tiled_meta.get("gemm_storage", "float32")
        ]
        if "gemm_k" in tiled_meta:
          kind, extent = tiled_meta["gemm_k"]
          d.split_k_dim_is_var = int(kind == "v")
          d.split_k_dim_val = int(getattr(cls, extent).offset if kind == "v" else extent)
        for operand, (buf_idx, layout) in enumerate(zip(operands, layouts, strict=True)):
          d.gemm_bufs[operand] = buf_idx
          for component, (kind, value) in enumerate(layout):
            slot = (MAX_TILED_DIMS + 1) * operand + component
            scale, factors = (1, (value,)) if kind == "v" else value if kind == "product" else (value, ())
            d.gemm_layout[slot] = scale
            d.gemm_dynamic[slot] = len(factors)
            for j, name in enumerate(factors):
              d.gemm_factors[slot][j] = getattr(cls, name).offset
        gemm_bias = tiled_meta.get("gemm_bias")
        if gemm_bias is not None:
          bias_buf_idx, bias_terms = gemm_bias
          d.gemm_has_bias = 1
          d.gemm_bias_buf = bias_buf_idx
          for component, (kind, value) in enumerate(bias_terms):
            scale, factors = (1, (value,)) if kind == "v" else value if kind == "product" else (value, ())
            d.gemm_bias_layout[component] = scale
            d.gemm_bias_dynamic[component] = len(factors)
            for j, name in enumerate(factors):
              d.gemm_bias_factors[component][j] = getattr(cls, name).offset
        gemm_res = tiled_meta.get("gemm_res")
        if gemm_res is not None:
          res_buf_idx, (rkind, rval) = gemm_res
          d.gemm_has_res = 1
          d.gemm_res_buf = res_buf_idx
          rscale, rfactors = (1, (rval,)) if rkind == "v" else rval if rkind == "product" else (rval, ())
          d.gemm_res_off = rscale
          d.gemm_res_dynamic = len(rfactors)
          for j, name in enumerate(rfactors):
            d.gemm_res_factors[j] = getattr(cls, name).offset
      multi = tiled_meta.get("multi_gemm")
      if multi is not None and dense is None:
        m_mode, m_subs = multi
        d.dense_gemm = {"float32": 1, "float16": 2, "bfloat16": 3, "float32_exact": 4}[
          tiled_meta.get("gemm_storage", "float32")
        ]
        if "gemm_k" in tiled_meta:
          kind, extent = tiled_meta["gemm_k"]
          d.split_k_dim_is_var = int(kind == "v")
          d.split_k_dim_val = int(getattr(cls, extent).offset if kind == "v" else extent)
        d.multi_gemm_mode = 1 if m_mode == "split_n" else 2
        d.n_multi_gemm = len(m_subs)
        for s_idx, (s_bufs, s_layouts, (dkind, dval)) in enumerate(m_subs):
          sub = d.multi_gemm[s_idx]
          if dkind == "rem":
            sub.dim_is_var = 2
            sub.dim_val = 0
          elif dkind == "v":
            sub.dim_is_var = 1
            sub.dim_val = int(getattr(cls, dval).offset)
          else:
            sub.dim_is_var = 0
            sub.dim_val = int(dval)
          for operand, (buf_idx, layout) in enumerate(zip(s_bufs, s_layouts, strict=True)):
            sub.bufs[operand] = buf_idx
            for component, (kind, value) in enumerate(layout):
              slot = (MAX_TILED_DIMS + 1) * operand + component
              scale, factors = (1, (value,)) if kind == "v" else value if kind == "product" else (value, ())
              sub.layout[slot] = scale
              sub.dynamic[slot] = len(factors)
              for j, name in enumerate(factors):
                sub.factors[slot][j] = getattr(cls, name).offset
      variants = tiled_meta.get("variants", ())
      nv = 0
      for v in variants[:MAX_VARIANTS]:
        vptr = _cu_fn_ptr(v.get("compiled")) if v.get("compiled") is not None else 0
        d.var_fn[nv] = int(vptr or 0)
        d.var_bm[nv] = int(v["bm"])
        d.var_bn[nv] = int(v["bn"])
        d.var_bk[nv] = int(v.get("bk", 16))
        d.var_threads[nv] = int(v["threads"])
        vsmem = int(v.get("dynamic_smem_bytes", 0))
        d.var_smem[nv] = vsmem
        d.var_static_smem[nv] = int(v.get("static_smem_bytes", 0))
        d.var_regs_per_thread[nv] = int(v.get("regs_per_thread", 0))
        if vsmem > 0 and v.get("compiled") is not None:
          try:
            v["compiled"].max_dynamic_shared_size_bytes = vsmem
          except Exception:  # noqa: BLE001
            pass
        nv += 1
      d.n_variants = nv
      launch_cluster = tiled_meta.get("launch_cluster")
      if isinstance(launch_cluster, (tuple, list)) and len(launch_cluster) == 3:
        d.cluster_x = int(launch_cluster[0])
        d.cluster_y = int(launch_cluster[1])
        d.cluster_z = int(launch_cluster[2])
      fb_meta = tiled_meta.get("non_cluster_fallback")
      if isinstance(fb_meta, dict):
        fb_ptr = _cu_fn_ptr(fb_meta.get("compiled")) if fb_meta.get("compiled") is not None else 0
        d.non_cluster_fn = int(fb_ptr or 0)
        d.non_cluster_threads = int(fb_meta.get("threads", BLOCK_THREADS))
        d.non_cluster_smem = int(fb_meta.get("dynamic_smem_bytes", 0))
        d.non_cluster_bm = int(fb_meta.get("bm", d.bm))
        d.non_cluster_bn = int(fb_meta.get("bn", d.bn))
      d.n_tma_ops = len(tma_ops)
      for ti, op in enumerate(tma_ops):
        td = d.tma_ops[ti]
        td.buf_idx = int(op["buf_idx"])
        td.dtype_enum = int(op["dtype_enum"])
        td.elem_bytes = int(op["elem_bytes"])
        td.swizzle_enum = int(op["swizzle_enum"])
        td.box0 = int(op["box0"])
        td.box1 = int(op["box1"])
        d0_k, d0_v = op["dim0"]
        td.dim0_is_var = 1 if d0_k == "v" else 0
        td.dim0_val = int(getattr(cls, d0_v).offset if d0_k == "v" else d0_v)
        d1_k, d1_v = op["dim1"]
        td.dim1_is_var = 1 if d1_k == "v" else 0
        td.dim1_val = int(getattr(cls, d1_v).offset if d1_k == "v" else d1_v)
        st_k, st_v = op["stride1"]
        td.stride_is_var = 1 if st_k == "v" else 0
        td.stride_val = int(getattr(cls, st_v).offset if st_k == "v" else st_v)
        off_k, off_v = op.get("offset", ("c", 0))
        td.offset_is_var = 1 if off_k == "v" else 0
        td.offset_val = int(getattr(cls, off_v).offset if off_k == "v" else off_v)
        es = op.get("elem_strides", (1, 1))
        td.elem_stride0 = int(es[0])
        td.elem_stride1 = int(es[1]) if len(es) > 1 else 1
    else:
      d.is_tiled = 0
      d.block_threads = BLOCK
      d.n_variants = 0
    d.n_scalars = len(p.scalars)
    for si, v in enumerate(p.scalars):
      d.scalar_offsets[si] = int(getattr(cls, v.name).offset)
      d.scalar_sizes[si] = ctypes.sizeof(ctype_of(v.type))
    d.n_bufs = len(p.bufs)
    for bi, v in enumerate(p.bufs):
      d.buf_offsets[bi] = int(getattr(cls, v.name).offset)
      d.buf_written[bi] = 1 if v.uid in p.written else 0
  return arr, n


class CudaDevice(DeviceBase):
  name = "cuda"
  _instance: CudaDevice | None = None
  _lock = threading.Lock()

  @classmethod
  def get(cls) -> CudaDevice:
    simulate = os.environ.get("PARAKEET_CUDA_SIMULATE", "").strip().lower() not in ("", "0", "false", "no")
    with cls._lock:
      if (
        cls._instance is not None
        and getattr(cls._instance, "_from_env_sim", False)
        and cls._instance.simulated != simulate
      ):
        cls._instance = None
      if cls._instance is None:
        cls._instance = cls()
      return cls._instance

  def __init__(self) -> None:
    simulate = os.environ.get("PARAKEET_CUDA_SIMULATE", "").strip().lower() not in ("", "0", "false", "no")
    self.driver = SimulatorDriver() if simulate else CuPyDriver()
    self.device_name = self.driver.device_name
    self.profile = self.driver.profile
    self.simulated = simulate
    self._from_env_sim = True
    self._err_cap = 256
    self._cuda_graphs_enabled = os.environ.get("PARAKEET_CUDA_GRAPHS", "1").strip().lower() not in (
      "",
      "0",
      "false",
      "no",
    )
    self._native = None if simulate else try_load_native_cuda_rt()
    self.arena_hits = 0
    self.graph_launches = 0
    self.graph_param_updates = 0
    self.dag_parallel_nodes = 0
    self.splitk_lockfree_launches = 0
    self.static_persistent_launches = 0
    self.dynamic_atomic_launches = 0
    self.vendor_calls = 0
    self.lt_calls = 0
    self._last_phase1_stats = (0, 0, 0, 0)
    self._last_dag_parallel_nodes = 0
    self._tma_dev_bufs: dict = {}
    self._gilbert_luts = GilbertLutCache(
      upload_device_fn=self._upload_gilbert_lut_on_device,
      device_id_fn=self._current_device_id,
      sync_device_fn=self._sync_device_before_gilbert_free,
      invalidate_graphs_fn=self._invalidate_graphs_for_gilbert,
      is_capturing_fn=self._is_graph_capturing,
      is_active_fn=self._is_device_active,
    )
    super().__init__()
    self._py_callback_addr = self.callback_address
    if self._native is not None:
      self._native.lib.parakeet_cu_set_fallback(self._py_callback_addr)
      self.callback_address = self._native.dispatch_address

  @property
  def has_cluster_launch(self) -> bool:
    """Return True if the active native CUDA driver exposes ``cuLaunchKernelEx``."""
    return self._native is not None and self._native.has_cluster_launch

  @property
  def has_tma(self) -> bool:
    """Return True if the active native CUDA driver exposes ``cuTensorMapEncodeTiled``."""
    return self._native is not None and self._native.has_tma

  def _current_device_id(self) -> int:
    if not self.simulated:
      cp = getattr(self.driver, "cp", None)
      if cp is not None:
        try:
          return int(cp.cuda.runtime.getDevice())
        except Exception:  # noqa: BLE001
          pass
    if self._native is not None:
      try:
        return int(self._native.current_device())
      except Exception:  # noqa: BLE001
        pass
    return 0

  def _is_device_active(self) -> bool:
    if self._state.stack:
      return True
    if self._native is not None and self._native.is_active():
      return True
    return False

  def _is_graph_capturing(self) -> bool:
    if self._native is not None and self._native.is_capturing():
      return True
    if not self.simulated:
      cp = getattr(self.driver, "cp", None)
      if cp is not None:
        try:
          stream = cp.cuda.get_current_stream()
          if getattr(stream, "is_capturing", False):
            return True
          is_cap = getattr(cp.cuda.runtime, "streamIsCapturing", None)
          if is_cap is not None and int(is_cap(stream.ptr)) != 0:
            return True
        except Exception:  # noqa: BLE001
          pass
    return False

  def _sync_device_before_gilbert_free(self, device_id: int) -> None:
    if self._is_graph_capturing():
      raise RuntimeError("cannot synchronize CUDA device during active graph capture")
    if self._native is not None:
      self._native._sync_before_gilbert_free()
    if not self.simulated:
      cp = getattr(self.driver, "cp", None)
      if cp is not None:
        with cp.cuda.Device(int(device_id)):
          cp.cuda.runtime.deviceSynchronize()

  def _invalidate_graphs_for_gilbert(self) -> None:
    if self._native is not None:
      self._native.invalidate_graphs()

  def _upload_gilbert_lut(self, host_lut: np.ndarray):
    return self._upload_gilbert_lut_on_device(host_lut, self._current_device_id())

  def _upload_gilbert_lut_on_device(self, host_lut: np.ndarray, device_id: int):
    if self._is_graph_capturing():
      raise RuntimeError(
        "Cannot allocate and upload a new Gilbert LUT during active CUDA graph capture; "
        "warm the LUT cache before entering capture"
      )
    arr = np.ascontiguousarray(host_lut, dtype=np.int32)
    if not self.simulated:
      cp = getattr(self.driver, "cp", None)
      if cp is not None:
        with cp.cuda.Device(int(device_id)):
          dev = self.driver.to_device(arr)
          # Synchronize upload stream before publishing the cached pointer so
          # any other stream on this device can safely read the LUT immediately.
          cp.cuda.get_current_stream().synchronize()
          return dev
    return self.driver.to_device(arr)

  def get_gilbert_lut(
    self,
    grid_m: int,
    grid_n: int,
    *,
    cluster_m: int = 1,
    cluster_n: int = 1,
    device_id: int | None = None,
  ) -> GilbertLutEntry:
    """Return a cached packed ``int32`` Gilbert cluster LUT uploaded once per device and shape key."""
    return self._gilbert_luts.get_or_upload(
      grid_m, grid_n, cluster_m=cluster_m, cluster_n=cluster_n, device_id=device_id
    )

  def gilbert_lut_stats(self) -> dict[str, int]:
    """Return cache hit/miss/upload/byte counters for Gilbert LUT device tables."""
    return self._gilbert_luts.stats()

  def clear_gilbert_luts(self, *, allow_active: bool = False, device_id: int | None = None) -> int:
    """Clear cached Gilbert LUT device tables; return freed byte count."""
    return self._gilbert_luts.clear(allow_active=allow_active, device_id=device_id)

  def release_cached_arenas(self, *, allow_active: bool = False) -> int:
    """Release idle cached GPU scratch arenas, Split-K workspaces, freelist blocks,
    and CuPy memory pool blocks so subsequent workloads are not starved of VRAM."""
    freed = 0
    tma_bufs = getattr(self, "_tma_dev_bufs", None)
    if tma_bufs and (allow_active or not self._state.stack):
      if not self.simulated:
        try:
          self.sync()
        except Exception:  # noqa: BLE001
          pass
      tma_bufs.clear()
    if self._native is not None and (allow_active or not self._state.stack):
      freed += self._native.release_cached_arenas(allow_active=allow_active)
    if len(self._gilbert_luts) or self._gilbert_luts.pending_deferred_count:
      freed += self._gilbert_luts.clear(allow_active=allow_active)
    if (allow_active or not self._state.stack) and not self._is_graph_capturing():
      wc_bufs = getattr(self._state, "work_counter_bufs", None)
      if wc_bufs:
        sync_ok = True
        if not self.simulated:
          cp = getattr(self.driver, "cp", None)
          if cp is not None:
            for dev_id in {int(k[0]) for k in wc_bufs}:
              try:
                with cp.cuda.Device(dev_id):
                  cp.cuda.runtime.deviceSynchronize()
              except Exception:  # noqa: BLE001
                sync_ok = False
                break
        if sync_ok and self._native is not None:
          try:
            self._native.lib.parakeet_cu_sync_streams()
          except Exception:  # noqa: BLE001
            sync_ok = False
        if sync_ok:
          wc_bufs.clear()
    if not self.simulated and (allow_active or not self._state.stack):
      cp = getattr(self.driver, "cp", None)
      if cp is not None:
        try:
          pool = cp.get_default_memory_pool()
          idle = max(int(pool.total_bytes()) - int(pool.used_bytes()), 0)
          pool.free_all_blocks()
          freed += idle
        except Exception:  # noqa: BLE001
          pass
    return freed

  def allocator_stats(self) -> dict[str, int]:
    """Return allocator-level byte counters separating Parakeet's native CUDA pool
    (arena, freelist, Split-K workspace, cuBLASLt workspace) from CuPy's memory pool."""
    stats = (
      self._native.pool_stats()
      if self._native is not None
      else {
        "parakeet_arena_bytes": 0,
        "parakeet_freelist_bytes": 0,
        "parakeet_splitk_ws_bytes": 0,
        "parakeet_cublaslt_ws_bytes": 0,
        "parakeet_evicted_bytes_total": 0,
        "parakeet_eviction_count": 0,
      }
    )
    cupy_used = 0
    cupy_total = 0
    if not self.simulated:
      cp = getattr(self.driver, "cp", None)
      if cp is not None:
        try:
          pool = cp.get_default_memory_pool()
          cupy_used = int(pool.used_bytes())
          cupy_total = int(pool.total_bytes())
        except Exception:  # noqa: BLE001
          pass
    stats["cupy_used_bytes"] = cupy_used
    stats["cupy_total_bytes"] = cupy_total
    return stats

  def _err_bufs(self):
    """Per-host-thread GPU error flag/info buffers so concurrent threads never collide."""
    bufs = getattr(self._state, "err_bufs", None)
    if bufs is None:
      bufs = (
        self.driver.zeros(1, np.int32),
        self.driver.zeros(4, np.int64),
        self.driver.zeros(self._err_cap, np.int32),
        self.driver.zeros(self._err_cap * 4, np.int64),
      )
      self._state.err_bufs = bufs
    return bufs

  def _current_stream_ptr(self) -> int:
    if self._native is not None:
      s = int(self._native.get_compute_stream())
      if s:
        return s
    if not self.simulated:
      cp = getattr(self.driver, "cp", None)
      if cp is not None:
        try:
          return int(cp.cuda.get_current_stream().ptr)
        except Exception:  # noqa: BLE001
          pass
    return 0

  def _work_counter_buf(self):
    """Per-host-thread, per-(device, stream) reusable 4-byte uint32 counter for dynamic atomic work-stealing."""
    bufs = getattr(self._state, "work_counter_bufs", None)
    if bufs is None:
      bufs = {}
      self._state.work_counter_bufs = bufs
    key = (self._current_device_id(), self._current_stream_ptr())
    buf = bufs.get(key)
    if buf is None:
      buf = self.driver.zeros(1, np.uint32)
      bufs[key] = buf
    return buf

  def _ensure_radix_argsort_fns(self) -> bool:
    if self._native is None or self.simulated:
      return False
    try:
      spec = self._state.stack[-1].spec if self._state.stack else None
      _, ptrs = self.driver.get_radix_argsort_fns(spec)
      if all(ptrs):
        self._native.lib.parakeet_cu_set_argsort_fns(*ptrs)
        return True
    except Exception as exc:  # noqa: BLE001
      self._last_argsort_error = exc
    self._native.lib.parakeet_cu_set_argsort_fns(0, 0, 0, 0, 0, 0)
    return False

  def _run_py_radix_argsort(self, req_addr: int, n: int, dtype: int) -> int:
    if self.simulated or n < 1 or n > 2_000_000_000:
      return 1
    data_ptr, out_ptr, data_off, data_stride, out_off = struct.unpack_from(
      "<QQqqq", (ctypes.c_char * 40).from_address(req_addr)
    )
    if not data_ptr or not out_ptr or out_off < 0:
      return 1
    data_pk = _PkBuf.from_address(data_ptr)
    out_pk = _PkBuf.from_address(out_ptr)
    if not data_pk.data or data_pk.nbytes <= 0 or not out_pk.data or out_pk.nbytes < (out_off + n) * 8:
      return 1
    item = 1 if dtype <= 2 else (2 if dtype <= 4 or dtype in (11, 12) else (4 if dtype <= 6 or dtype == 9 else 8))
    max_elems = data_pk.nbytes // item
    end_idx = data_off + (n - 1) * data_stride
    if data_off < 0 or data_off >= max_elems or end_idx < 0 or end_idx >= max_elems:
      return 1
    in_addr, out_addr = int(data_pk.data), int(out_pk.data)
    if in_addr == out_addr:
      return 1
    cp = self.driver.cp
    spec = self._state.stack[-1].spec if self._state.stack else None
    fns, _ = self.driver.get_radix_argsort_fns(spec)
    pks = [data_pk, out_pk]
    regions, where = merge_regions([(in_addr, data_pk.nbytes), (out_addr, out_pk.nbytes)])
    devs = self.acquire(regions, {where[1][0]}, [False] * len(regions), untouched_regions(pks, where, len(regions)))
    if data_pk.flags & 14:
      ctypes.c_int64.from_address(data_ptr + 24).value = data_pk.flags & ~14
    if out_pk.flags & 14:
      ctypes.c_int64.from_address(out_ptr + 24).value = out_pk.flags & ~14
    in_dev = devs[where[0][0]][where[0][1] :] if where[0][1] else devs[where[0][0]]
    out_dev = devs[where[1][0]][where[1][1] :] if where[1][1] else devs[where[1][0]]
    out_eff = out_dev[out_off * 8 :] if out_off else out_dev
    if n == 1:
      out_eff[:8].fill(0)
      self.launches += 1
      return 0
    nblocks = (n + 2047) // 2048
    hist_len = 256 * nblocks
    g1 = (hist_len + 1023) // 1024
    g2 = (g1 + 1023) // 1024 if g1 > 1 else 0
    if g2 > 1024:
      return 1
    d_ka = cp.empty(n, dtype=cp.uint64)
    d_diff = cp.zeros(1, dtype=cp.uint64)
    fns["parakeet_cu_radix_init"](
      (nblocks,),
      (256,),
      (in_dev, np.int64(data_off), np.int64(data_stride), np.int32(dtype), np.uint32(n), d_ka, d_diff),
    )
    diff_mask = int(d_diff.get()[0])
    active = [b for b in range(item) if (diff_mask >> (b * 8)) & 0xFF]
    if not active:
      fns["parakeet_cu_radix_iota"]((nblocks,), (256,), (out_eff, np.uint32(n)))
      self.launches += 1
      return 0
    d_hist = cp.empty(hist_len, dtype=cp.uint32)
    d_s1 = cp.empty(g1, dtype=cp.uint32) if g1 > 1 else None
    d_s2 = cp.empty(g2, dtype=cp.uint32) if g2 > 1 else None
    d_kb = cp.empty(n, dtype=cp.uint64) if len(active) >= 2 else d_ka
    d_ia = cp.empty(n, dtype=cp.uint32) if len(active) >= 2 else cp.empty(1, dtype=cp.uint32)
    d_ib = cp.empty(n, dtype=cp.uint32) if len(active) >= 3 else d_ia
    ksrc, kdst = d_ka, d_kb
    isrc, idst = d_ib, d_ia
    null_ptr = np.uint64(0)
    for ap, byte_idx in enumerate(active):
      shift = np.uint32(byte_idx * 8)
      is_first = np.int32(1 if ap == 0 else 0)
      is_last = np.int32(1 if ap == len(active) - 1 else 0)
      fns["parakeet_cu_radix_hist8"]((nblocks,), (256,), (ksrc, np.uint32(n), shift, np.uint32(nblocks), d_hist))
      if g1 <= 1:
        fns["parakeet_cu_scan_blk"]((1,), (256,), (d_hist, np.uint32(hist_len), null_ptr))
      else:
        fns["parakeet_cu_scan_blk"]((g1,), (256,), (d_hist, np.uint32(hist_len), d_s1))
        if g2 <= 1:
          fns["parakeet_cu_scan_blk"]((1,), (256,), (d_s1, np.uint32(g1), null_ptr))
        else:
          fns["parakeet_cu_scan_blk"]((g2,), (256,), (d_s1, np.uint32(g1), d_s2))
          fns["parakeet_cu_scan_blk"]((1,), (256,), (d_s2, np.uint32(g2), null_ptr))
          fns["parakeet_cu_scan_add"]((g2,), (256,), (d_s1, np.uint32(g1), d_s2))
        fns["parakeet_cu_scan_add"]((g1,), (256,), (d_hist, np.uint32(hist_len), d_s1))
      fns["parakeet_cu_radix_scatter8"](
        (nblocks,),
        (256,),
        (ksrc, kdst, isrc, idst, out_eff, d_hist, np.uint32(n), shift, np.uint32(nblocks), is_first, is_last),
      )
      ksrc, kdst = kdst, ksrc
      isrc, idst = idst, isrc
    self.launches += 1
    return 0

  def _launch(self, kernel, ctx_addr, total, nchunks):
    if kernel == DeviceHook.SELECT_VARIANT:
      # On-demand compilation of a single winning WMMA tile variant (or cuBLASLt fallback kernel)
      try:
        if not self._state.stack:
          return 1
        spec = self._state.stack[-1].spec
        target_k = int(ctx_addr or 0)
        var_idx = int(total)
        kernels = spec.module.kernels
        if target_k < 0 or target_k >= len(kernels):
          return 1
        plan = kernels[target_k].device
        if plan is None:
          return 1
        with cuda_preparation(spec):
          fn = self.driver.compile_variant(plan, var_idx)
        fn_ptr = _cu_fn_ptr(fn)
        if not fn_ptr:
          return 1
        descs_pair = getattr(spec.module, "_cu_descs", None)
        if descs_pair is not None:
          descs_arr, n_k = descs_pair
          set_smem = self._native.lib.parakeet_cu_set_func_max_smem if self._native is not None else None
          for ki in range(n_k):
            if kernels[ki].device is plan:
              kd = descs_arr[ki]
              if var_idx == -2:
                kd.non_cluster_fn = int(fn_ptr)
                if set_smem is not None and kd.non_cluster_smem > 0:
                  set_smem(int(fn_ptr), int(kd.non_cluster_smem))
              elif var_idx >= 0 and var_idx < kd.n_variants:
                kd.var_fn[var_idx] = int(fn_ptr)
                if var_idx == 0 and not kd.cu_fn:
                  kd.cu_fn = int(fn_ptr)
                if set_smem is not None and kd.var_smem[var_idx] > 0:
                  set_smem(int(fn_ptr), int(kd.var_smem[var_idx]))
              else:
                kd.cu_fn = int(fn_ptr)
                if set_smem is not None and kd.dynamic_smem_bytes > 0:
                  set_smem(int(fn_ptr), int(kd.dynamic_smem_bytes))
        return 0
      except BaseException as exc:  # noqa: BLE001
        if self._state.stack:
          self._state.stack[-1].pending = self._state.stack[-1].pending or exc
        return 1
    if kernel == DeviceHook.LAZY_FALLBACK:
      rc = super()._launch(kernel, ctx_addr, total, nchunks)
      if rc == 0 and self._state.stack:
        spec = self._state.stack[-1].spec
        descs_pair = getattr(spec.module, "_cu_descs", None)
        ptrs = getattr(spec.module, "_lazy_fallback_ptrs", None)
        sk = int(total)
        if descs_pair is not None and ptrs is not None and sk in ptrs and 0 <= sk < descs_pair[1]:
          descs_pair[0][sk].cpu_fallback_fn = int(ptrs[sk])
      return rc
    if kernel == DeviceHook.RADIX_ARGSORT:
      if not ctx_addr:
        self._ensure_radix_argsort_fns()
        return 0
      if not self.simulated:
        try:
          return self._run_py_radix_argsort(ctx_addr, total, nchunks)
        except BaseException as exc:  # noqa: BLE001
          if self._state.stack:
            self._state.stack[-1].pending = self._state.stack[-1].pending or exc
          return 1
      return 1
    if kernel != DeviceHook.HANDOFF_TEMP:
      return super()._launch(kernel, ctx_addr, total, nchunks)
    # The native dispatcher is handing off a live, possibly arena-backed
    # temporary. Take an independent device copy before native pool reuse.
    try:
      cp = self.driver.cp
      result = self.driver.empty(nchunks)
      stream = cp.cuda.get_current_stream()
      cp.cuda.runtime.memcpyAsync(result.data.ptr, total, nchunks, cp.cuda.runtime.memcpyDeviceToDevice, stream.ptr)
      stream.synchronize()
      entry = _Resident(ctx_addr, nchunks, result)
      entry.dirty = True
      self._state.cache[ctx_addr] = entry
      return 0
    except BaseException as exc:
      self._state.stack[-1].pending = exc
      return -1

  @staticmethod
  def _spec_uid(spec) -> int:
    return spec_uid(spec)

  @classmethod
  def _call_key(cls, spec, arrays, pinned=None, ctrl_scalars=()) -> int:
    if isinstance(pinned, BoundPins):
      return pinned.key_for(ctrl_scalars)
    key_sig = (spec_uid(spec), len(pinned) if pinned else 0, tuple((a.shape, a.strides) for a in arrays))
    if ctrl_scalars:
      key_sig = (key_sig, ctrl_scalars)
    return (hash(key_sig) & 0xFFFFFFFFFFFFFFFF) or 1

  @property
  def _last_call_key(self) -> int:
    return getattr(self._state, "last_call_key", 0)

  _streaming_active_fn = None

  @classmethod
  def _is_budget_mode(cls) -> bool:
    mb = config.memory_budget
    if config.vram_budget_bytes > 0 or (isinstance(mb, int) and mb > 0):
      return True
    fn = cls._streaming_active_fn
    if fn is None:
      from ..transforms.memory_budget import is_streaming_active

      fn = cls._streaming_active_fn = is_streaming_active
    return fn()

  def begin_call(self, spec, arrays, pinned=None, ctrl_scalars=()):
    budget_mode = self._is_budget_mode()
    if self._native is not None and not self._state.stack and getattr(spec.module, "_cu_descs", None) is None:
      plans = [k.device for k in spec.module.kernels if k.device is not None]
      has_argsort = getattr(spec.module, "has_argsort", False)
      if any(
        p.compiled is None
        and (
          budget_mode
          or has_argsort
          or "gemm_storage" in (p.extra.get("tiled") or {})
          or len((p.extra.get("tiled") or {}).get("variants") or ()) >= 2
        )
        for p in plans
      ):
        # The native dispatcher needs compiled descriptors on the first call too
        # (and under vram_budget_bytes > 0 this avoids a cold-start CuPy pool spill on chunk 0).
        # Prepare before pinning to keep the call stack intact on compiler errors.
        with cuda_preparation(spec):
          if isinstance(self.driver, CuPyDriver):
            self.driver.compile_module(
              plans,
              defer_cublas=bool(config.blas),
              defer_variants=True,
              shape_hints=_resolve_spec_shape_hints(spec, arrays),
              sm_count=int(self.profile.num_compute_units),
              profile=self.profile,
            )
          else:
            self.driver.compile_module(plans)
    token = super().begin_call(spec, arrays, pinned, ctrl_scalars)
    if len(self._state.stack) == 1 and (self._native is not None or self.simulated):
      call_key = self._call_key(spec, arrays, pinned, ctrl_scalars)
      self._state.last_call_key = call_key
    else:
      call_key = 0
    if self._native is not None and len(self._state.stack) == 1:
      descs = getattr(spec.module, "_cu_descs", None)
      if descs is None:
        descs = _build_native_descs(spec)
        if descs is not None:
          descs_arr_new, n_k_new = descs
          set_smem = self._native.lib.parakeet_cu_set_func_max_smem
          for ki in range(n_k_new):
            kd = descs_arr_new[ki]
            if kd.cu_fn and kd.dynamic_smem_bytes > 0:
              set_smem(kd.cu_fn, int(kd.dynamic_smem_bytes))
            for vi in range(kd.n_variants):
              if kd.var_fn[vi] and kd.var_smem[vi] > 0:
                set_smem(kd.var_fn[vi], int(kd.var_smem[vi]))
          spec.module._cu_descs = descs
      if descs is not None:
        descs_arr, n_kernels = descs
        torch_mod = sys.modules.get("parakeet.torch")
        if torch_mod is not None and getattr(torch_mod._STREAM_STATE, "depth", 0) > 0:
          stream_ptr = torch_mod._STREAM_STATE.ptr
        else:
          stream_ptr = int(self.driver.cp.cuda.get_current_stream().ptr)
        flag_buf, info_buf, err_flags, err_infos = self._err_bufs()
        lib = self._native.lib
        graph_enabled = (
          1 if (not budget_mode and self._cuda_graphs_enabled and getattr(spec.module, "graph_safe", False)) else 0
        )
        _, sk_fn_ptr = self.driver.get_splitk_reduce_fn(spec)
        pin_das = []
        pin_fields = None
        pin_dirty = None
        n_pin_batch = 0
        if isinstance(pinned, BoundPins) and pinned:
          pin_das = pinned.arrays
          pin_fields = pinned.native_addresses()
          pin_dirty = bytes(da._dirty for da in pin_das)
          n_pin_batch = len(pin_das)
        elif pinned:
          n_p = len(pinned)
          st = self._state
          pbuf = getattr(st, "pin_batch_buf", None)
          if pbuf is None or pbuf[0] < n_p:
            cap = max(n_p, 64)
            pbuf = (cap, (ctypes.c_uint64 * (cap * 3))())
            st.pin_batch_buf = pbuf
          fields = pbuf[1]
          dirty_b = bytearray(n_p)
          off = 0
          for pin_idx, (da, _writes) in enumerate(pinned):
            buf = da._dev_buf
            ptr = buf.ptr if isinstance(buf, NativeDeviceBuffer) else int(da.ensure_device().data.ptr)
            fields[off] = da._addr
            fields[off + 1] = ptr
            fields[off + 2] = da._nbytes
            off += 3
            if da._dirty:
              dirty_b[pin_idx] = 1
            pin_das.append(da)
          pin_fields = fields
          pin_dirty = bytes(dirty_b)
          n_pin_batch = n_p
        lib.parakeet_cu_begin_call_fast(
          stream_ptr,
          int(self.profile.num_compute_units),
          self._py_callback_addr,
          ctypes.addressof(descs_arr),
          n_kernels,
          int(flag_buf.data.ptr),
          int(info_buf.data.ptr),
          int(err_flags.data.ptr),
          int(err_infos.data.ptr),
          self._err_cap,
          call_key,
          graph_enabled,
          sk_fn_ptr or 0,
          1 if budget_mode else 0,
          pin_fields,
          pin_dirty,
          n_pin_batch,
        )
        regs_per_sm, max_threads_per_sm = cuda_sm_occupancy_limits(self.profile)
        lib.parakeet_cu_set_hw_profile(
          int(self.profile.l2_bytes),
          int(self.profile.shared_mem_bytes),
          regs_per_sm,
          max_threads_per_sm,
        )
        self._state.native_token = token
        self._state.native_pinned = pin_das
        self._state.native_descs = descs_arr
    return token

  def promote(self, arr: np.ndarray) -> DeviceArray:
    return self._promote_fast(arr, arr.ctypes.data)

  def _promote_fast(self, arr: np.ndarray, addr: int) -> DeviceArray:
    if self._native is not None and getattr(self._state, "native_token", None) is not None:
      if arr.flags.c_contiguous:
        nbytes = arr.nbytes
        output = getattr(self._state, "output_descriptor", None)
        if output is None:
          fields = ctypes.c_uint64(), ctypes.c_int64(), ctypes.c_int32(), ctypes.c_void_p(), ctypes.c_uint64()
          output = self._state.output_descriptor = fields, tuple(ctypes.byref(v) for v in fields)
        fields, args = output
        if self._native.lib.parakeet_cu_take_output(addr, nbytes, *args):
          dptr, cap, dirty, ctx, generation = fields
          owner = self._native.make_owner(dptr.value, cap.value, ctx.value, generation.value)
          return DeviceArray(arr, self, owner, dirty=bool(dirty.value), _addr=addr, _nbytes=nbytes, _c_contig=True)
    return super()._promote_fast(arr, addr)

  def _promote_dev_only(
    self, synth_addr: int, shape: tuple[int, ...], strides: tuple[int, ...], dtype: np.dtype, nbytes: int
  ) -> DeviceArray:
    """Promote a zero-host-alloc ``PARAKEET_DEV_ONLY`` output directly to a lazy ``DeviceArray``."""
    if self._native is not None and getattr(self._state, "native_token", None) is not None:
      output = getattr(self._state, "output_descriptor", None)
      if output is None:
        fields = ctypes.c_uint64(), ctypes.c_int64(), ctypes.c_int32(), ctypes.c_void_p(), ctypes.c_uint64()
        output = self._state.output_descriptor = fields, tuple(ctypes.byref(v) for v in fields)
      fields, args = output
      if self._native.lib.parakeet_cu_take_output(synth_addr, nbytes, *args):
        dptr, cap, dirty, ctx, generation = fields
        owner = self._native.make_owner(dptr.value, cap.value, ctx.value, generation.value)
        return DeviceArray._from_device_only(self, owner, shape, strides, dtype, nbytes, dirty=bool(dirty.value))
    return super()._promote_dev_only(synth_addr, shape, strides, dtype, nbytes)

  def _end_call_bufs(self, n_pin: int):
    """Per-host-thread reusable ctypes output buffers for native ``end_call``."""
    st = self._state
    bufs = getattr(st, "end_call_bufs", None)
    need = max(n_pin, 1)
    if bufs is None:
      cap = max(need, 64)
      out_dirty = (ctypes.c_int32 * cap)()
      out_inval = (ctypes.c_int32 * cap)()
      out_stats = (ctypes.c_int64 * 16)()
      p1_stats = (ctypes.c_int64 * 4)()
      out_err_count = ctypes.c_int32(0)
      out_err_count_ref = ctypes.byref(out_err_count)
      out_err_kernels = (ctypes.c_int32 * self._err_cap)()
      bufs = [cap, out_dirty, out_inval, out_stats, p1_stats, out_err_count, out_err_count_ref, out_err_kernels]
      st.end_call_bufs = bufs
    elif need > bufs[0]:
      cap = max(need, bufs[0] * 2)
      bufs[0] = cap
      bufs[1] = (ctypes.c_int32 * cap)()
      bufs[2] = (ctypes.c_int32 * cap)()
    bufs[5].value = 0
    return bufs

  def end_call(self, token):
    if getattr(self._state, "native_token", None) is token:
      self._state.native_token = None
      pin_das = self._state.native_pinned
      self._state.native_pinned = ()
      self._state.native_descs = None
      n_pin = len(pin_das)
      _, out_dirty, out_inval, out_stats, _p1_stats, out_err_count, out_err_count_ref, out_err_kernels = (
        self._end_call_bufs(n_pin)
      )
      self._native.lib.parakeet_cu_end_call_fast(
        out_dirty, out_inval, n_pin, out_stats, out_err_count_ref, out_err_kernels
      )
      a_hits = int(out_stats[7])
      g_lnch = int(out_stats[8])
      g_pupd = int(out_stats[9])
      sk_lf = int(out_stats[10])
      dag_par = int(out_stats[13])
      self.vendor_calls += int(out_stats[11])
      self.lt_calls += int(out_stats[12])
      self.dag_parallel_nodes += dag_par
      self._last_dag_parallel_nodes = dag_par
      self.arena_hits += a_hits
      self.graph_launches += g_lnch
      self.graph_param_updates += g_pupd
      self.splitk_lockfree_launches += sk_lf
      self._last_phase1_stats = (a_hits, g_lnch, g_pupd, sk_lf)
      py_used = bool(out_stats[3])
      self._last_native_fallback = (int(out_stats[4]), int(out_stats[5]), int(out_stats[6]))
      for i, da in enumerate(pin_das):
        if py_used:
          if out_dirty[i]:
            da._dirty = True
        else:
          da._dirty = bool(out_dirty[i])
        if out_inval[i]:
          da._dev_buf = None
      self.launches += int(out_stats[0])
      self.uploads += int(out_stats[1])
      self.downloads += int(out_stats[2])
      self.upload_bytes += int(out_stats[14])
      self.download_bytes += int(out_stats[15])
      n_err = int(out_err_count.value)
      if n_err > 0:
        ks = token.spec.module.kernels
        for slot in range(n_err):
          p = ks[int(out_err_kernels[slot])].device
          if p is not None:
            self._state.pending_checks.append((slot, p))
    return super().end_call(token)

  def _check_pending_errors(self) -> None:
    pending = self._state.pending_checks
    if self._native is not None and getattr(self._state, "native_token", None) is not None and self._state.stack:
      out_err_kernels = self._end_call_bufs(1)[7]
      n_c_err = int(self._native.lib.parakeet_cu_drain_pending_errs(out_err_kernels, self._err_cap))
      if n_c_err > 0:
        ks = self._state.stack[-1].spec.module.kernels
        for slot in range(n_c_err):
          p = ks[int(out_err_kernels[slot])].device
          if p is not None:
            pending.append((slot, p))
    if not pending:
      return
    n = len(pending)
    items = list(pending)
    pending.clear()
    _, _, err_flags, err_infos = self._err_bufs()
    flags = np.array(self.driver.read(err_flags[:n]), copy=True)
    if flags.any():
      err_flags[:n].fill(0)
      for slot, plan in items:
        code = int(flags[slot])
        if code:
          info = self.driver.read(err_infos[slot * 4 : slot * 4 + 4])
          raise make_runtime_error(plan.errors[code - 1], [int(x) for x in info])

  def flush(self, mid_call: bool = True) -> None:
    self._check_pending_errors()
    super().flush(mid_call=mid_call)

  def sync_buf(self, addr: int, nbytes: int, write: bool = False) -> None:
    if self._state.pending_checks:
      self._check_pending_errors()
    super().sync_buf(addr, nbytes, write=write)

  def read_elem(self, ctx_addr: int) -> bool:
    if self._state.pending_checks:
      self._check_pending_errors()
    return super().read_elem(ctx_addr)

  def download_slice(self, dev, dev_off: int, dst_addr: int, nbytes: int) -> bool:
    if not hasattr(self.driver, "to_host_slice"):
      return False
    self.driver.to_host_slice(dev, dev_off, self._host(dst_addr, nbytes))
    return True

  def planner(self, profile: TargetProfile | None = None) -> CudaPlanner:
    return CudaPlanner(self, profile or self.profile)

  @staticmethod
  def _host(addr: int, nbytes: int):
    return np.frombuffer((ctypes.c_char * nbytes).from_address(addr), dtype=np.uint8)

  def upload(self, addr: int, nbytes: int, external: bool, untouched: int = 0):
    if nbytes <= 0:
      return self.driver.to_device(np.zeros(16, dtype=np.uint8))
    if untouched == 4:
      return self.driver.zeros(nbytes, np.uint8)
    if untouched == 2:
      return self.driver.empty(nbytes)
    if addr >= SYNTHETIC_BASE:
      raise RuntimeError("device-only scratch has no resident copy")
    return self.driver.to_device(self._host(addr, nbytes))

  def download(self, dev, addr: int, nbytes: int) -> None:
    self.driver.to_host(dev, self._host(addr, nbytes))

  def run(self, plan: KernelPlan, ctx_addr: int, total: int, nchunks: int) -> None:
    drv = self.driver
    if plan.compiled is None and not _is_deferrable_plan(plan):
      spec = self._state.stack[-1].spec if self._state.stack else None
      with cuda_preparation(spec):
        if hasattr(drv, "compile_module") and spec is not None:
          mod_plans = [k.device for k in spec.module.kernels if k.device is not None]
          if isinstance(drv, CuPyDriver):
            drv.compile_module(
              mod_plans,
              defer_cublas=False,
              defer_variants=True,
              shape_hints=_resolve_spec_shape_hints(spec),
              sm_count=int(self.profile.num_compute_units),
              profile=self.profile,
            )
          else:
            drv.compile_module(mod_plans)
        if plan.compiled is None:
          plan.compiled = drv.compile(plan)
    fast = plan.extra.get("_fast")
    if fast is None:
      fast = plan.extra["_fast"] = _build_fast_meta(plan)
    ctx_size, scalar_specs, buf_offsets, written_mask, tiled_spec, is_map = fast
    raw_ctx = ctypes.string_at(ctx_addr, ctx_size)

    # Fast path for disjoint buffers (avoids sorting / merge_regions on 99.9% of launches!)
    n_bufs = len(buf_offsets)
    parakeet_ptrs = [_UNPACK_P(raw_ctx, off)[0] for off in buf_offsets]
    infos = [_PKBUF_UNPACK(ctypes.string_at(ptr, 32)) for ptr in parakeet_ptrs]
    disjoint = True
    for i in range(n_bufs):
      a0, s0, fl0 = infos[i]
      if s0 <= 0:
        disjoint = False
        break
      dev0 = (fl0 & 16) != 0
      e0 = a0 + s0
      for j in range(i + 1, n_bufs):
        a1, s1, fl1 = infos[j]
        dev1 = (fl1 & 16) != 0
        if dev0 or dev1:
          if a0 == a1:
            disjoint = False
            break
        elif a0 < a1 + s1 and a1 < e0:
          disjoint = False
          break
      if not disjoint:
        break

    split_k_out_idx = -1
    split_k_out_mask = 0
    split_k_val = 1
    split_k_lockfree = False
    split_k_numel = 0
    split_k_exact_bytes = 0
    persistent_mode = 0
    tiled_meta: dict = {}
    launch_kernel = plan.compiled
    launch_threads: int | None = None
    launch_smem = 0
    tiled_m = 0
    tiled_n = 0
    tiled_batch = 1
    tiled_nb_m = 0
    tiled_nb_n = 0
    using_primary_tiled = False

    if tiled_spec is not None:
      bm, bn, dim_specs, sk_spec = tiled_spec
      dims = [val if kind == 0 else struct.unpack_from("<q", raw_ctx, val)[0] for kind, val in dim_specs]
      if any(d <= 0 for d in dims):
        return
      batch = math.prod(dims[:-2]) if len(dims) > 2 else 1
      m_dim, n_dim = dims[-2], dims[-1]
      k_dim = 0
      ob_idx = -1
      ob_mask = 0
      ob_nbytes = 0
      ob_flags = 0
      if sk_spec is not None:
        k_kind, k_val, ob_idx, ob_mask = sk_spec
        k_dim = k_val if k_kind == 0 else struct.unpack_from("<q", raw_ctx, k_val)[0]
        if 0 <= ob_idx < n_bufs:
          _, ob_nbytes, ob_flags = infos[ob_idx]
        elif ob_idx == -2 and ob_mask:
          all_fresh = True
          for b_i in range(min(n_bufs, 64)):
            if ob_mask & (1 << b_i):
              _, bn_i, bf_i = infos[b_i]
              ob_nbytes += bn_i
              if not (bf_i & 6):
                all_fresh = False
          ob_flags = 2 if all_fresh else 0
      exact_bytes = batch * m_dim * n_dim * 4
      sm_count = int(self.profile.num_compute_units)
      tiled_meta = plan.extra.get("tiled") or {}
      variants = tiled_meta.get("variants") or ()
      persistent_mode = 0 if plan.extra.get("compiled_by_ptx") else int(tiled_meta.get("persistent_mode", 0))
      sk_buf_ok = (
        disjoint
        and sk_spec is not None
        and ((0 <= ob_idx < n_bufs) or (ob_idx == -2 and ob_mask != 0))
        and ((ob_flags & 6) or ob_nbytes == exact_bytes)
      )
      lf_buf_ok = (
        disjoint
        and sk_spec is not None
        and 0 <= ob_idx < n_bufs
        and ob_nbytes == exact_bytes
        and hasattr(drv, "splitk_reduce")
      )

      cand_list = (
        variants
        if variants
        else (
          {
            "bm": bm,
            "bn": bn,
            "bk": int(tiled_meta.get("bk", 16)),
            "threads": int(tiled_meta.get("threads", BLOCK_THREADS)),
            "dynamic_smem_bytes": _plan_dynamic_smem(plan),
            "static_smem_bytes": int(tiled_meta.get("static_smem_bytes", 0)),
            "regs_per_thread": int(tiled_meta.get("regs_per_thread", 0)),
            "source": plan.source,
            "compiled": plan.compiled,
          },
        )
      )
      regs_per_sm, max_threads_per_sm = cuda_sm_occupancy_limits(self.profile)
      best_idx, best_grid, best_sk, best_lf, _, best_use_work_ctr = select_tiled_variant_py(
        cand_list,
        sm_count=sm_count,
        batch=batch,
        m_dim=m_dim,
        n_dim=n_dim,
        k_dim=k_dim,
        sk_buf_ok=sk_buf_ok,
        lf_buf_ok=lf_buf_ok,
        l2_bytes=int(self.profile.l2_bytes),
        smem_per_sm=int(self.profile.shared_mem_bytes),
        regs_per_sm=regs_per_sm,
        max_threads_per_sm=max_threads_per_sm,
        elem_bytes=int(tiled_meta.get("elem_bytes", 4)),
        persistent_mode=persistent_mode,
      )
      best_v = cand_list[best_idx] if (0 <= best_idx < len(cand_list) and best_grid > 0) else None

      if best_v is None or best_grid <= 0:
        return
      if best_v.get("compiled") is None:
        vsrc = _materialize_variant_source(best_v) or plan.source
        if vsrc == plan.source and plan.compiled is not None:
          best_v["compiled"] = plan.compiled
        else:
          with cuda_preparation(self._state.stack[-1].spec if self._state.stack else None):
            v_aa = bool(best_v.get("arch_accelerated") or plan.extra.get("arch_accelerated"))
            if isinstance(drv, SimulatorDriver):
              is_prim_var = (not variants) or (best_v is variants[0])
              v_tma = tuple((plan.extra.get("tiled") or {}).get("tma_descriptor_params") or ()) if is_prim_var else ()
              best_v["compiled"] = (
                drv.compile(plan, source=vsrc, tma_params=v_tma) if v_tma else drv.compile(plan, source=vsrc)
              )
            elif v_aa and isinstance(drv, CuPyDriver):
              best_v["compiled"] = drv.compile(plan, source=vsrc, arch_accelerated=True)
            else:
              best_v["compiled"] = drv.compile(plan, source=vsrc)
            if vsrc == plan.source and plan.compiled is None:
              plan.compiled = best_v["compiled"]
      launch_kernel = best_v["compiled"]
      launch_threads = int(best_v["threads"])
      launch_smem = int(best_v.get("dynamic_smem_bytes", 0))
      tiled_m = m_dim
      tiled_n = n_dim
      tiled_batch = batch
      eff_bm = int(best_v["bm"])
      eff_bn = int(best_v["bn"])
      tiled_nb_m = (m_dim + eff_bm - 1) // eff_bm
      tiled_nb_n = (n_dim + eff_bn - 1) // eff_bn
      using_primary_tiled = (not variants) or (best_v is variants[0])
      n = best_grid
      csize = 1
      if best_sk > 1:
        split_k_val = best_sk
        split_k_out_idx = ob_idx
        split_k_out_mask = ob_mask
        split_k_lockfree = best_lf
        split_k_numel = batch * m_dim * n_dim
        split_k_exact_bytes = exact_bytes
    else:
      if plan.extra.get("grid_stride"):
        n = min((total + 3) // 4 if total >= 131072 else total, 1 << 24)
      elif is_map:
        n = min(total, 1 << 24)  # one GPU thread per element when possible
      else:
        n = nchunks
      csize = -(-total // n)
      n = -(-total // csize)
    args: list = [np.int64(total), np.int64(csize)]
    for off, unpack, np_type in scalar_specs:
      args.append(np_type(unpack(raw_ctx, off)[0]))
    flag_buf, info_buf, err_flags, err_infos = self._err_bufs()
    if plan.errors:
      pending = self._state.pending_checks
      if len(pending) >= self._err_cap:
        self._check_pending_errors()
      slot = len(pending)
      flag = err_flags[slot : slot + 1]
      info = err_infos[slot * 4 : slot * 4 + 4]
      pending.append((slot, plan))
    else:
      flag = flag_buf
      info = info_buf
    args += [flag, info]

    if disjoint:
      pinned = self._state.pinned
      cache = self._state.cache
      for i in range(n_bufs):
        addr, nbytes, flags = infos[i]
        w = written_mask[i]
        if flags & 14:
          ctypes.c_int64.from_address(parakeet_ptrs[i] + 24).value = flags & ~14
        da = pinned.get((addr, nbytes))
        if da is not None:
          dev_buf = da.ensure_device()
          if w:
            da._dirty = True
          args.append(dev_buf)
          continue
        hit = cache.get(addr)
        if hit is not None and hit.nbytes == nbytes:
          if w:
            hit.dirty = True
          args.append(hit.dev)
          continue
        unt = 4 if (flags & 4) else (2 if ((flags & 2) or (flags & 16)) else 0)
        if unt and hit is None:
          # Brand-new parakeet_alloc or PARAKEET_DEV_ONLY buffer: guaranteed disjoint from live pinned & cached buffers
          dev_buf = self.upload(addr, nbytes, False, unt)
          res = cache[addr] = _Resident(addr, nbytes, dev_buf)
          res.dirty = w or (unt == 4)
          args.append(dev_buf)
          continue
        # Slow acquire for cache miss (handles overlap with cached/pinned regions cleanly)
        devs = self.acquire([(addr, nbytes)], {0} if w else set(), [False], [unt])
        args.append(devs[0])
    else:
      pks = [_PkBuf.from_address(ptr) for ptr in parakeet_ptrs]
      regions, where = merge_regions([(pk.data or 0, pk.nbytes) for pk in pks])
      written = {r for w, (r, _) in zip(written_mask, where) if w}
      devs = self.acquire(regions, written, [False] * len(regions), untouched_regions(pks, where, len(regions)))
      for r, off in where:
        args.append(devs[r][off:] if off else devs[r])

    lf_orig_out = None
    lf_ws = None
    if disjoint and split_k_val > 1 and 0 <= split_k_out_idx < n_bufs:
      out_arg_idx = len(args) - n_bufs + split_k_out_idx
      if split_k_lockfree:
        lf_orig_out = args[out_arg_idx]
        lf_ws = drv.empty(split_k_val * split_k_exact_bytes)
        args[out_arg_idx] = lf_ws
        args[1] = np.int64(-split_k_val)
      else:
        _, ob_nbytes, ob_flags = infos[split_k_out_idx]
        if (ob_flags & 6) or ob_nbytes == split_k_exact_bytes:
          out_dev = args[out_arg_idx]
          if not (ob_flags & 4):
            out_dev.fill(0)
          args[1] = np.int64(split_k_val)
    elif disjoint and split_k_val > 1 and split_k_out_idx == -2 and split_k_out_mask:
      for b_i in range(min(n_bufs, 64)):
        if split_k_out_mask & (1 << b_i):
          _, _, bf_i = infos[b_i]
          if not (bf_i & 4):
            args[len(args) - n_bufs + b_i].fill(0)
      args[1] = np.int64(split_k_val)

    _work_ctr_keep = None
    tiled_meta = plan.extra.get("tiled") or {}
    has_work_ctr = bool(tiled_meta.get("has_work_counter") or persistent_mode == 2)
    if tiled_spec is not None and has_work_ctr:
      if persistent_mode == 2 and split_k_val == 1 and best_use_work_ctr:
        _work_ctr_keep = self._work_counter_buf()
        _work_ctr_keep.fill(0)
        args.append(_work_ctr_keep)
        self.dynamic_atomic_launches += 1
      else:
        args.append(None if self.simulated else np.uint64(0))
        if split_k_val == 1 and persistent_mode > 0:
          self.static_persistent_launches += 1
    elif tiled_spec is not None and split_k_val == 1 and persistent_mode == 1:
      self.static_persistent_launches += 1

    launch_cluster_dim: tuple[int, int, int] | None = None
    launch_grid_3d: tuple[int, int, int] | None = None
    if using_primary_tiled:
      lc = tiled_meta.get("launch_cluster")
      cx, cy, cz = (
        (int(lc[0]), int(lc[1]), int(lc[2])) if (isinstance(lc, (tuple, list)) and len(lc) == 3) else (1, 1, 1)
      )
      tma_operands = tiled_meta.get("tma_operands") or ()
      need_cluster = cx > 1 or cy > 1 or cz > 1
      need_tma = len(tma_operands) > 0
      if need_cluster or need_tma:
        can_cluster = (
          (not self.simulated)
          and self.has_cluster_launch
          and split_k_val == 1
          and tiled_nb_m > 0
          and tiled_nb_n > 0
          and tiled_batch > 0
          and (tiled_nb_m % cx) == 0
          and (tiled_nb_n % cy) == 0
          and (tiled_batch % cz) == 0
        )
        tma_args: list = []
        tma_ok = True
        if need_tma:
          tma_sk_ok = (split_k_val == 1) or ((not need_cluster) and (tiled_meta.get("split_k") is not None))
          if (not tma_sk_ok) or (need_cluster and not can_cluster):
            tma_ok = False
          else:
            scalar_idx = {v.name: 2 + si for si, v in enumerate(plan.scalars)}
            buf_arg_base = len(args) - n_bufs - (1 if (tiled_spec is not None and has_work_ctr) else 0)

            def _resolve_tma_val(spec_pair):
              knd, val = spec_pair
              return int(args[scalar_idx[val]]) if knd == "v" else int(val)

            for op in tma_operands:
              bi = int(op["buf_idx"])
              if bi < 0 or bi >= n_bufs:
                tma_ok = False
                break
              eb = int(op["elem_bytes"])
              d0 = _resolve_tma_val(op["dim0"])
              d1 = _resolve_tma_val(op["dim1"])
              st1 = _resolve_tma_val(op["stride1"])
              off_e = _resolve_tma_val(op.get("offset", ("c", 0)))
              es = tuple(int(x) for x in op.get("elem_strides", (1, 1)))
              if d0 <= 0 or d1 <= 0 or st1 <= 0 or off_e < 0 or eb <= 0:
                tma_ok = False
                break
              stride_b = st1 * eb
              if stride_b < 16 or (stride_b & 15) != 0:
                tma_ok = False
                break
              buf_dev = args[buf_arg_base + bi]
              if self.simulated:
                base_ptr = int(buf_dev.ctypes.data) + off_e * eb
                if base_ptr <= 0 or (base_ptr & 15) != 0:
                  tma_ok = False
                  break
                tma_args.append(
                  _SimTmaDesc(
                    base=base_ptr,
                    dim0=d0,
                    dim1=d1,
                    stride1_bytes=stride_b,
                    elem_bytes=eb,
                    box0=int(op["box0"]),
                    box1=int(op["box1"]),
                    swizzle_enum=int(op["swizzle_enum"]),
                    elem_stride0=es[0],
                    elem_stride1=es[1] if len(es) > 1 else 1,
                  )
                )
              else:
                if not self.has_tma or self._native is None or not hasattr(buf_dev, "data"):
                  tma_ok = False
                  break
                base_ptr = int(buf_dev.data.ptr) + off_e * eb
                desc = self._native.tensor_map_cache.get_or_encode(
                  base_ptr,
                  (d0, d1),
                  (stride_b,),
                  op["dtype"],
                  (int(op["box0"]), int(op["box1"])),
                  op["swizzle"],
                  element_strides=es,
                )
                if desc is None:
                  tma_ok = False
                  break
                dev_tmap = self._tma_dev_bufs.get(desc.key)
                if dev_tmap is None:
                  dev_tmap = drv.to_device(np.frombuffer(desc.to_bytes(), dtype=np.uint8).copy())
                  if len(self._tma_dev_bufs) >= 256:
                    self.sync()
                    self._tma_dev_bufs.clear()
                  self._tma_dev_bufs[desc.key] = dev_tmap
                tma_args.append(dev_tmap)
        if (need_cluster and not can_cluster) or (need_tma and not tma_ok):
          fb = tiled_meta.get("non_cluster_fallback")
          if fb is None:
            raise RuntimeError(
              "Cluster- or TMA-dependent CUDA kernel requires non_cluster_fallback when "
              "cluster launch or TMA tensor-map encoding is unavailable"
            )
          if fb.get("compiled") is None:
            fb_src = _materialize_variant_source(fb)
            if not fb_src:
              raise RuntimeError("non_cluster_fallback kernel source is empty")
            with cuda_preparation(self._state.stack[-1].spec if self._state.stack else None):
              fb_aa = bool(fb.get("arch_accelerated", False))
              fb["compiled"] = (
                drv.compile(plan, source=fb_src)
                if isinstance(drv, SimulatorDriver)
                else drv.compile(plan, source=fb_src, arch_accelerated=fb_aa)
              )
          launch_kernel = fb["compiled"]
          launch_threads = int(fb["threads"])
          launch_smem = int(fb.get("dynamic_smem_bytes", 0))
          fb_bm = int(fb.get("bm", tiled_meta.get("bm", 1)))
          fb_bn = int(fb.get("bn", tiled_meta.get("bn", 1)))
          n = tiled_batch * ((tiled_m + fb_bm - 1) // fb_bm) * ((tiled_n + fb_bn - 1) // fb_bn) * split_k_val
          launch_cluster_dim = None
          launch_grid_3d = None
        else:
          args.extend(tma_args)
          if need_cluster:
            launch_cluster_dim = (cx, cy, cz)
            launch_grid_3d = (tiled_nb_m, tiled_nb_n, tiled_batch)

    if launch_cluster_dim is not None:
      drv.launch(
        launch_kernel,
        plan,
        n,
        args,
        block_threads=launch_threads,
        shared_mem=launch_smem,
        grid_3d=launch_grid_3d,
        cluster_dim=launch_cluster_dim,
        native_rt=self._native,
      )
    else:
      drv.launch(launch_kernel, plan, n, args, block_threads=launch_threads, shared_mem=launch_smem)
    if lf_orig_out is not None and lf_ws is not None:
      spec = self._state.stack[-1].spec if self._state.stack else None
      drv.splitk_reduce(lf_orig_out, lf_ws, split_k_numel, split_k_val, spec)
      self.splitk_lockfree_launches += 1


def release_cached_cuda_arenas(*, allow_active: bool = False) -> int:
  """Release idle cached CUDA arenas and memory pool blocks if the CUDA device is active."""
  dev = CudaDevice._instance
  if dev is None:
    return 0
  return dev.release_cached_arenas(allow_active=allow_active)


def cuda_allocator_stats() -> dict[str, int]:
  """Return allocator-level CUDA byte counters, or zeros if CUDA is inactive."""
  dev = CudaDevice._instance
  if dev is None:
    return {
      "parakeet_arena_bytes": 0,
      "parakeet_freelist_bytes": 0,
      "parakeet_splitk_ws_bytes": 0,
      "parakeet_cublaslt_ws_bytes": 0,
      "parakeet_evicted_bytes_total": 0,
      "parakeet_eviction_count": 0,
      "cupy_used_bytes": 0,
      "cupy_total_bytes": 0,
    }
  return dev.allocator_stats()


_cuda_mem_info_override = None
_cached_total_vram: int | None = None
_cached_mem_info_by_ctx: dict[tuple[str, int], tuple[int, int, float]] = {}


def _cupy_context_key(cp) -> tuple[str, int] | None:
  try:
    drv = getattr(cp.cuda, "driver", None)
    ctx_fn = getattr(drv, "ctxGetCurrent", None) if drv is not None else None
    if ctx_fn is not None:
      ctx = int(ctx_fn())
      if ctx:
        return ("cupy_ctx", ctx)
  except Exception:  # noqa: BLE001
    pass
  try:
    rt = getattr(cp.cuda, "runtime", None)
    get_dev = getattr(rt, "getDevice", None) if rt is not None else None
    if get_dev is not None:
      return ("cupy_dev", int(get_dev()))
  except Exception:  # noqa: BLE001
    pass
  return None


def _current_cuda_context_key() -> tuple[str, int] | None:
  """Return a key scoped to the active CUDA context/device, or None if unavailable."""
  dev = CudaDevice._instance
  if dev is not None:
    if dev.simulated:
      return None
    if dev._native is not None:
      ctx_fn = getattr(dev._native, "current_context_key", None)
      if ctx_fn is not None:
        try:
          key = ctx_fn()
          if key is not None:
            return key
        except Exception:  # noqa: BLE001
          pass
    cp = getattr(dev.driver, "cp", None)
    if cp is not None:
      return _cupy_context_key(cp)
    return None
  if os.environ.get("PARAKEET_CUDA_SIMULATE", "").strip().lower() in ("1", "true", "yes", "on"):
    return None
  try:
    import cupy as cp  # type: ignore[import-not-found]

    return _cupy_context_key(cp)
  except Exception:  # noqa: BLE001
    return None


def _store_cached_mem_info(free_b: int, total_b: int) -> None:
  global _cached_total_vram
  _cached_total_vram = int(total_b)
  ctx_key = _current_cuda_context_key()
  if ctx_key is not None:
    if len(_cached_mem_info_by_ctx) >= 32 and ctx_key not in _cached_mem_info_by_ctx:
      _cached_mem_info_by_ctx.clear()
    _cached_mem_info_by_ctx[ctx_key] = (int(free_b), int(total_b), time.monotonic())


def override_cuda_mem_info(fn):
  """Context manager overriding ``query_cuda_mem_info()`` for deterministic tests."""
  import contextlib

  @contextlib.contextmanager
  def _ctx():
    global _cuda_mem_info_override, _cached_total_vram, _cached_mem_info_by_ctx
    prev = (_cuda_mem_info_override, _cached_total_vram, dict(_cached_mem_info_by_ctx))
    _cuda_mem_info_override = fn
    _cached_total_vram = None
    _cached_mem_info_by_ctx = {}
    try:
      yield
    finally:
      _cuda_mem_info_override, _cached_total_vram, _cached_mem_info_by_ctx = prev

  return _ctx()


def query_cuda_mem_info() -> tuple[int, int] | None:
  """Return live ``(free_bytes, total_bytes)`` for the active CUDA device, or None."""
  global _cached_total_vram
  if _cuda_mem_info_override is not None:
    res = _cuda_mem_info_override()
    if res is not None:
      _cached_total_vram = int(res[1])
    return res
  dev = CudaDevice._instance
  if dev is not None:
    if dev.simulated:
      return None
    if dev._native is not None:
      info = dev._native.mem_info()
      if info is not None:
        _store_cached_mem_info(int(info[0]), int(info[1]))
        return info
    cp = getattr(dev.driver, "cp", None)
    if cp is not None:
      try:
        free_b, total_b = cp.cuda.runtime.memGetInfo()
        if total_b > 0:
          _store_cached_mem_info(int(free_b), int(total_b))
          return int(free_b), int(total_b)
      except Exception:  # noqa: BLE001
        pass
    return None
  # Before CudaDevice is instantiated (e.g. cold call with oversized host arrays):
  # query CuPy directly if real CUDA is enabled (skip in simulator mode).
  if os.environ.get("PARAKEET_CUDA_SIMULATE", "").strip().lower() in ("1", "true", "yes", "on"):
    return None
  try:
    import cupy as cp  # type: ignore[import-not-found]

    free_b, total_b = cp.cuda.runtime.memGetInfo()
    if total_b > 0:
      _store_cached_mem_info(int(free_b), int(total_b))
      return int(free_b), int(total_b)
  except Exception:  # noqa: BLE001
    pass
  return None


def query_cuda_mem_info_fast(required_bytes: int | None = None, *, ttl_s: float = 0.05) -> tuple[int, int] | None:
  """Return ``(free_bytes, total_bytes)``, reusing a recent ``cuMemGetInfo``
  reading for the active CUDA context (within ``ttl_s``) when ``required_bytes``
  has >= 4x headroom below recent free VRAM so sub-millisecond warm CUDA calls
  avoid a ~250 us ioctl.

  Always queries live ``cuMemGetInfo`` on large calls (>25% of free VRAM), after
  ``ttl_s``, on cold calls, when the active CUDA context changes or cannot be
  identified, or whenever ``override_cuda_mem_info`` is active.
  """
  if _cuda_mem_info_override is None and required_bytes is not None:
    ctx_key = _current_cuda_context_key()
    if ctx_key is not None:
      entry = _cached_mem_info_by_ctx.get(ctx_key)
      if entry is not None:
        free_b, total_b, ts = entry
        if total_b > 0 and required_bytes <= (free_b >> 2) and (time.monotonic() - ts) < ttl_s:
          return free_b, total_b
  return query_cuda_mem_info()


def cached_cuda_total_vram() -> int | None:
  """Return cached total CUDA VRAM in bytes (0 syscalls on warm calls), or None."""
  if _cuda_mem_info_override is not None:
    res = _cuda_mem_info_override()
    return None if res is None else int(res[1])
  ctx_key = _current_cuda_context_key()
  if ctx_key is not None:
    entry = _cached_mem_info_by_ctx.get(ctx_key)
    if entry is not None:
      return entry[1]
  return _cached_total_vram


def cuda_overlap_available() -> bool:
  """Return True if 2-stream CUDA H2D/Compute/D2H overlap is enabled and supported."""
  if not config.cuda_overlap:
    return False
  dev = CudaDevice._instance
  if dev is None or dev.simulated or dev._native is None:
    return False
  return dev._native.overlap_available()


def create_two_stream_pipeline(
  *,
  pinned_pool=None,
  max_pinned_bytes: int = 256 * 1024 * 1024,
  device: CudaDevice | None = None,
  native_rt=None,
):
  """Create a :class:`TwoStreamChunkPipeline` wired to the active native CUDA runtime.

  Returns ``None`` if ``config.cuda_overlap`` is disabled or native overlap
  driver primitives are unavailable.
  """
  if not config.cuda_overlap:
    return None
  dev = device if device is not None else CudaDevice._instance
  rt = native_rt if native_rt is not None else (dev._native if dev is not None and not dev.simulated else None)
  if rt is None or not rt.overlap_available():
    return None
  from .cuda_overlap import TwoStreamChunkPipeline

  return TwoStreamChunkPipeline(
    rt,
    pinned_pool=pinned_pool,
    max_pinned_bytes=max_pinned_bytes,
    device=dev,
  )


_ = ctype_of
