"""The C runtime that is prepended to every generated module.

It is deliberately tiny and dependency-free: reference-counted buffers, error
reporting, NumPy-compatible integer/float helpers, a counter-based random
number generator and four interchangeable ways of running chunks in parallel
(serial, OpenMP, Grand Central Dispatch, POSIX threads).
"""

from __future__ import annotations

PAGE = 16384  # allocation granularity for large buffers (a multiple of every page size we target)

# ia[0..7]: nthreads, grain, parfor fn, device fn, gpu_min, rng key, device chunks, reserved
HEADER_SLOTS = 12


# ---------------------------------------------------------------------------
# Scalar helpers shared (as text) by the C, Metal and CUDA code generators.
# ---------------------------------------------------------------------------

HELPERS_INT = r"""
#define PARAKEET_DEF_INT_EXTREMA(T, N) \
  PARAKEET_INLINE T parakeet_min_##N(T a, T b) { return a < b ? a : b; } \
  PARAKEET_INLINE T parakeet_max_##N(T a, T b) { return a > b ? a : b; }

#define PARAKEET_DEF_SIGNED(T, N, UT, BITS) \
  PARAKEET_DEF_INT_EXTREMA(T, N) \
  PARAKEET_INLINE T parakeet_floordiv_##N(T a, T b) { \
    if (b == 0) return 0; \
    if (b == (T)-1) return (T)(0 - (UT)a); \
    T q = (T)(a / b); \
    if ((a % b != 0) && ((a < 0) != (b < 0))) q = (T)(q - 1); \
    return q; } \
  PARAKEET_INLINE T parakeet_mod_##N(T a, T b) { \
    if (b == 0 || b == (T)-1) return 0; \
    T r = (T)(a % b); \
    if (r != 0 && ((r < 0) != (b < 0))) r = (T)(r + b); \
    return r; } \
  PARAKEET_INLINE T parakeet_cmod_##N(T a, T b) { \
    if (b == 0 || b == (T)-1) return 0; \
    return (T)(a % b); } \
  PARAKEET_INLINE T parakeet_ipow_##N(T a, T b) { \
    UT r = 1, base = (UT)a; \
    if (b < 0) return (T)(a == 1 ? 1 : (a == (T)-1 ? ((b & 1) ? -1 : 1) : 0)); \
    while (b) { if (b & 1) r = (UT)(r * base); base = (UT)(base * base); b = (T)(b >> 1); } \
    return (T)r; } \
  PARAKEET_INLINE T parakeet_shl_##N(T a, T b) { \
    return (b < 0 || b >= BITS) ? (T)0 : (T)((UT)a << b); } \
  PARAKEET_INLINE T parakeet_shr_##N(T a, T b) { \
    return (b < 0 || b >= BITS) ? (T)(a < 0 ? -1 : 0) : (T)(a >> b); }

#define PARAKEET_DEF_UNSIGNED(T, N, BITS) \
  PARAKEET_DEF_INT_EXTREMA(T, N) \
  PARAKEET_INLINE T parakeet_floordiv_##N(T a, T b) { return b == 0 ? (T)0 : (T)(a / b); } \
  PARAKEET_INLINE T parakeet_mod_##N(T a, T b) { return b == 0 ? (T)0 : (T)(a % b); } \
  PARAKEET_INLINE T parakeet_cmod_##N(T a, T b) { return b == 0 ? (T)0 : (T)(a % b); } \
  PARAKEET_INLINE T parakeet_ipow_##N(T a, T b) { \
    T r = 1; \
    while (b) { if (b & 1) r = (T)(r * a); a = (T)(a * a); b = (T)(b >> 1); } \
    return r; } \
  PARAKEET_INLINE T parakeet_shl_##N(T a, T b) { return (b >= BITS) ? (T)0 : (T)(a << b); } \
  PARAKEET_INLINE T parakeet_shr_##N(T a, T b) { return (b >= BITS) ? (T)0 : (T)(a >> b); }

PARAKEET_DEF_SIGNED(int8_t, int8, uint8_t, 8)
PARAKEET_DEF_SIGNED(int16_t, int16, uint16_t, 16)
PARAKEET_DEF_SIGNED(int32_t, int32, uint32_t, 32)
PARAKEET_DEF_SIGNED(int64_t, int64, uint64_t, 64)
PARAKEET_DEF_UNSIGNED(uint8_t, uint8, 8)
PARAKEET_DEF_UNSIGNED(uint16_t, uint16, 16)
PARAKEET_DEF_UNSIGNED(uint32_t, uint32, 32)
PARAKEET_DEF_UNSIGNED(uint64_t, uint64, 64)
"""

HELPERS_BITOPS = r"""
#if defined(__METAL_VERSION__)
PARAKEET_INLINE int32_t parakeet_popcount_u32(uint32_t x) { return (int32_t)popcount(x); }
PARAKEET_INLINE int32_t parakeet_popcount_u64(uint64_t x) {
  return (int32_t)(popcount((uint32_t)x) + popcount((uint32_t)(x >> 32)));
}
PARAKEET_INLINE int32_t parakeet_clz_u32(uint32_t x) { return (int32_t)clz(x); }
PARAKEET_INLINE int32_t parakeet_clz_u64(uint64_t x) {
  uint32_t hi = (uint32_t)(x >> 32);
  return hi ? (int32_t)clz(hi) : (32 + (int32_t)clz((uint32_t)x));
}
PARAKEET_INLINE int32_t parakeet_ctz_u32(uint32_t x) { return (int32_t)ctz(x); }
PARAKEET_INLINE int32_t parakeet_ctz_u64(uint64_t x) {
  uint32_t lo = (uint32_t)x;
  return lo ? (int32_t)ctz(lo) : (32 + (int32_t)ctz((uint32_t)(x >> 32)));
}
PARAKEET_INLINE float parakeet_bf16_to_f32(uint16_t h) { return as_type<float>(((uint32_t)h) << 16); }
PARAKEET_INLINE uint16_t parakeet_f32_to_bf16(float f) {
  uint32_t u = as_type<uint32_t>(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
  return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
#elif defined(__CUDA_ARCH__)
PARAKEET_INLINE int32_t parakeet_popcount_u32(uint32_t x) { return __popc(x); }
PARAKEET_INLINE int32_t parakeet_popcount_u64(uint64_t x) { return __popcll(x); }
PARAKEET_INLINE int32_t parakeet_clz_u32(uint32_t x) { return __clz((int)x); }
PARAKEET_INLINE int32_t parakeet_clz_u64(uint64_t x) { return __clzll((long long)x); }
PARAKEET_INLINE int32_t parakeet_ctz_u32(uint32_t x) { return x == 0 ? 32 : (__ffs((int)x) - 1); }
PARAKEET_INLINE int32_t parakeet_ctz_u64(uint64_t x) { return x == 0 ? 64 : (__ffsll((long long)x) - 1); }
PARAKEET_INLINE float parakeet_bf16_to_f32(uint16_t h) { return __uint_as_float(((uint32_t)h) << 16); }
PARAKEET_INLINE uint16_t parakeet_f32_to_bf16(float f) {
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
  return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
#elif defined(_MSC_VER) && !defined(__clang__)
PARAKEET_INLINE int32_t parakeet_popcount_u32(uint32_t x) {
  x = x - ((x >> 1) & 0x55555555u);
  x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
  return (int32_t)((((x + (x >> 4)) & 0x0f0f0f0fu) * 0x01010101u) >> 24);
}
PARAKEET_INLINE int32_t parakeet_popcount_u64(uint64_t x) {
  return parakeet_popcount_u32((uint32_t)x) + parakeet_popcount_u32((uint32_t)(x >> 32));
}
PARAKEET_INLINE int32_t parakeet_clz_u32(uint32_t x) {
  int32_t n = 32;
  if (x >= 0x10000u) { n -= 16; x >>= 16; }
  if (x >= 0x100u) { n -= 8; x >>= 8; }
  if (x >= 0x10u) { n -= 4; x >>= 4; }
  if (x >= 0x4u) { n -= 2; x >>= 2; }
  if (x >= 0x2u) { n -= 1; x >>= 1; }
  return n - (int32_t)x;
}
PARAKEET_INLINE int32_t parakeet_clz_u64(uint64_t x) {
  uint32_t hi = (uint32_t)(x >> 32);
  return hi ? parakeet_clz_u32(hi) : (32 + parakeet_clz_u32((uint32_t)x));
}
PARAKEET_INLINE int32_t parakeet_ctz_u32(uint32_t x) {
  if (x == 0) return 32;
  int32_t n = 0;
  if ((x & 0x0000ffffu) == 0) { n += 16; x >>= 16; }
  if ((x & 0x000000ffu) == 0) { n += 8; x >>= 8; }
  if ((x & 0x0000000fu) == 0) { n += 4; x >>= 4; }
  if ((x & 0x00000003u) == 0) { n += 2; x >>= 2; }
  if ((x & 0x00000001u) == 0) { n += 1; }
  return n;
}
PARAKEET_INLINE int32_t parakeet_ctz_u64(uint64_t x) {
  uint32_t lo = (uint32_t)x;
  return lo ? parakeet_ctz_u32(lo) : (32 + parakeet_ctz_u32((uint32_t)(x >> 32)));
}
PARAKEET_INLINE float parakeet_bf16_to_f32(uint16_t h) {
  uint32_t u = ((uint32_t)h) << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}
PARAKEET_INLINE uint16_t parakeet_f32_to_bf16(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
  return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
#else
PARAKEET_INLINE int32_t parakeet_popcount_u32(uint32_t x) { return (int32_t)__builtin_popcount(x); }
PARAKEET_INLINE int32_t parakeet_popcount_u64(uint64_t x) { return (int32_t)__builtin_popcountll((unsigned long long)x); }
PARAKEET_INLINE int32_t parakeet_clz_u32(uint32_t x) { return x == 0 ? 32 : (int32_t)__builtin_clz(x); }
PARAKEET_INLINE int32_t parakeet_clz_u64(uint64_t x) { return x == 0 ? 64 : (int32_t)__builtin_clzll((unsigned long long)x); }
PARAKEET_INLINE int32_t parakeet_ctz_u32(uint32_t x) { return x == 0 ? 32 : (int32_t)__builtin_ctz(x); }
PARAKEET_INLINE int32_t parakeet_ctz_u64(uint64_t x) { return x == 0 ? 64 : (int32_t)__builtin_ctzll((unsigned long long)x); }
PARAKEET_INLINE float parakeet_bf16_to_f32(uint16_t h) {
  uint32_t u = ((uint32_t)h) << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}
PARAKEET_INLINE uint16_t parakeet_f32_to_bf16(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
  return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
#endif

/* Binary16 uses raw storage at the ABI. The portable path rounds ties to even. */
PARAKEET_INLINE float parakeet_f16_to_f32(uint16_t h) {
#if defined(__METAL_VERSION__)
  return (float)as_type<half>(h);
#elif defined(__CUDA_ARCH__)
  float result;
  asm("cvt.f32.f16 %0, %1;" : "=f"(result) : "h"(h));
  return result;
#elif !defined(__cplusplus) && defined(__FLT16_MANT_DIG__) && (defined(__F16C__) || defined(__aarch64__))
  _Float16 f16;
  memcpy(&f16, &h, sizeof(f16));
  return (float)f16;
#else
  uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 31u, frac = h & 1023u, bits;
  if (exp == 0 && frac != 0) {
    int shift = parakeet_clz_u32(frac) - 21;
    bits = ((uint32_t)(113 - shift) << 23) | ((frac << (shift + 13)) & 0x7fffffu);
  } else {
    bits = ((exp == 31 ? 255u : exp == 0 ? 0u : exp + 112u) << 23) | (frac << 13);
  }
  bits |= sign;
  float result;
  memcpy(&result, &bits, sizeof(result));
  return result;
#endif
}

PARAKEET_INLINE uint16_t parakeet_f32_to_f16(float value) {
#if defined(__METAL_VERSION__)
  return as_type<ushort>((half)value);
#elif defined(__CUDA_ARCH__)
  uint16_t result;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(result) : "f"(value));
  return result;
#elif !defined(__cplusplus) && defined(__FLT16_MANT_DIG__) && (defined(__F16C__) || defined(__aarch64__))
  _Float16 f16 = (_Float16)value;
  uint16_t result;
  memcpy(&result, &f16, sizeof(result));
  return result;
#else
  uint32_t bits;
  memcpy(&bits, &value, sizeof(bits));
  uint32_t sign = (bits >> 16) & 0x8000u, frac = bits & 0x7fffffu;
  int exp = (int)((bits >> 23) & 255u) - 127;
  if (exp == 128 && frac) return (uint16_t)(sign | 0x7e00u | (frac >> 13));
  if (exp > 15) return (uint16_t)(sign | 0x7c00u);
  if (exp < -25) return (uint16_t)sign;
  int shift = 13 + (exp < -14 ? -14 - exp : 0);
  uint32_t mant = 0x800000u | frac;
  uint32_t rounded = (mant + ((1u << (shift-1)) - 1u) + ((mant >> shift) & 1u)) >> shift;
  return (uint16_t)(sign | ((exp >= -14 ? (uint32_t)(exp + 14) << 10 : 0u) + rounded));
#endif
}

#if !defined(__METAL_VERSION__)
PARAKEET_INLINE uint16_t parakeet_f64_to_low(double value, int mant_bits, int bias) {
  uint64_t bits;
#if defined(__CUDA_ARCH__)
  bits = (uint64_t)__double_as_longlong(value);
#else
  memcpy(&bits, &value, sizeof(bits));
#endif
  uint32_t sign = (uint32_t)(bits >> 48) & 0x8000u;
  uint64_t frac = bits & ((UINT64_C(1) << 52) - 1);
  uint32_t inf = (uint32_t)(2*bias+1) << mant_bits;
  int exp = (int)((bits >> 52) & 2047u) - 1023;
  if (exp == 1024 && frac) return (uint16_t)(sign | inf | (1u << (mant_bits-1)) | (frac >> (52-mant_bits)));
  if (exp > bias) return (uint16_t)(sign | inf);
  int shift = 52 - mant_bits + (exp < 1-bias ? 1-bias-exp : 0);
  if (shift > 53) return (uint16_t)sign;
  uint64_t mant = (UINT64_C(1) << 52) | frac;
  uint64_t rounded = (mant + ((UINT64_C(1) << (shift-1)) - 1) + ((mant >> shift) & 1u)) >> shift;
  return (uint16_t)(sign | ((exp >= 1-bias ? (uint32_t)(exp+bias-1) << mant_bits : 0u) + rounded));
}
#endif

PARAKEET_INLINE uint8_t parakeet_bswap_u8(uint8_t x) { return x; }
PARAKEET_INLINE uint16_t parakeet_bswap_u16(uint16_t x) { return (uint16_t)((x >> 8) | (x << 8)); }
PARAKEET_INLINE uint32_t parakeet_bswap_u32(uint32_t x) {
  return ((x & 0x000000ffu) << 24) | ((x & 0x0000ff00u) << 8) |
         ((x & 0x00ff0000u) >> 8)  | ((x & 0xff000000u) >> 24);
}
PARAKEET_INLINE uint64_t parakeet_bswap_u64(uint64_t x) {
  return ((uint64_t)parakeet_bswap_u32((uint32_t)x) << 32) | (uint64_t)parakeet_bswap_u32((uint32_t)(x >> 32));
}

#define PARAKEET_DEF_BITOPS_SMALL(T, N, UT, BITS, BSWAP) \
  PARAKEET_INLINE int32_t parakeet_popcount_##N(T x) { return parakeet_popcount_u32((uint32_t)(UT)x); } \
  PARAKEET_INLINE int32_t parakeet_clz_##N(T x) { UT u = (UT)x; return u == 0 ? BITS : (parakeet_clz_u32((uint32_t)u) - (32 - BITS)); } \
  PARAKEET_INLINE int32_t parakeet_ctz_##N(T x) { UT u = (UT)x; return u == 0 ? BITS : parakeet_ctz_u32((uint32_t)u); } \
  PARAKEET_INLINE T parakeet_rotl_##N(T x, int32_t k) { \
    uint32_t r = ((uint32_t)k) & (BITS - 1); UT u = (UT)x; \
    return (T)(r == 0 ? u : (UT)((u << r) | (u >> (BITS - r)))); } \
  PARAKEET_INLINE T parakeet_rotr_##N(T x, int32_t k) { \
    uint32_t r = ((uint32_t)k) & (BITS - 1); UT u = (UT)x; \
    return (T)(r == 0 ? u : (UT)((u >> r) | (u << (BITS - r)))); } \
  PARAKEET_INLINE T parakeet_bswap_##N(T x) { return (T)BSWAP((UT)x); }

#define PARAKEET_DEF_BITOPS_64(T, N, UT) \
  PARAKEET_INLINE int32_t parakeet_popcount_##N(T x) { return parakeet_popcount_u64((UT)x); } \
  PARAKEET_INLINE int32_t parakeet_clz_##N(T x) { return parakeet_clz_u64((UT)x); } \
  PARAKEET_INLINE int32_t parakeet_ctz_##N(T x) { return parakeet_ctz_u64((UT)x); } \
  PARAKEET_INLINE T parakeet_rotl_##N(T x, int32_t k) { \
    uint32_t r = ((uint32_t)k) & 63u; UT u = (UT)x; \
    return (T)(r == 0 ? u : (UT)((u << r) | (u >> (64u - r)))); } \
  PARAKEET_INLINE T parakeet_rotr_##N(T x, int32_t k) { \
    uint32_t r = ((uint32_t)k) & 63u; UT u = (UT)x; \
    return (T)(r == 0 ? u : (UT)((u >> r) | (u << (64u - r)))); } \
  PARAKEET_INLINE T parakeet_bswap_##N(T x) { return (T)parakeet_bswap_u64((UT)x); }

PARAKEET_DEF_BITOPS_SMALL(int8_t, int8, uint8_t, 8, parakeet_bswap_u8)
PARAKEET_DEF_BITOPS_SMALL(uint8_t, uint8, uint8_t, 8, parakeet_bswap_u8)
PARAKEET_DEF_BITOPS_SMALL(int16_t, int16, uint16_t, 16, parakeet_bswap_u16)
PARAKEET_DEF_BITOPS_SMALL(uint16_t, uint16, uint16_t, 16, parakeet_bswap_u16)
PARAKEET_DEF_BITOPS_SMALL(int32_t, int32, uint32_t, 32, parakeet_bswap_u32)
PARAKEET_DEF_BITOPS_SMALL(uint32_t, uint32, uint32_t, 32, parakeet_bswap_u32)
PARAKEET_DEF_BITOPS_64(int64_t, int64, uint64_t)
PARAKEET_DEF_BITOPS_64(uint64_t, uint64, uint64_t)
"""

HELPERS_FLOAT_DEF = r"""
#define PARAKEET_DEF_FLOAT(T, N, FMOD, FLOOR, COPYSIGN) \
  PARAKEET_INLINE T parakeet_min_##N(T a, T b) { return (a != a) ? a : ((b != b) ? b : (a < b ? a : b)); } \
  PARAKEET_INLINE T parakeet_max_##N(T a, T b) { return (a != a) ? a : ((b != b) ? b : (a > b ? a : b)); } \
  PARAKEET_INLINE T parakeet_mod_##N(T a, T b) { \
    T m; \
    if (b == 0) return FMOD(a, b); \
    m = FMOD(a, b); \
    if (m != 0) { if ((b < 0) != (m < 0)) m += b; } else { m = COPYSIGN((T)0, b); } \
    return m; } \
  PARAKEET_INLINE T parakeet_floordiv_##N(T a, T b) { \
    T m, d, f; \
    if (b == 0) return a / b; \
    m = FMOD(a, b); \
    d = (a - m) / b; \
    if (m != 0 && ((b < 0) != (m < 0))) d -= (T)1; \
    if (d != 0) { f = FLOOR(d); if (d - f > (T)0.5) f += (T)1; return f; } \
    return COPYSIGN((T)0, a / b); }
"""

HELPERS_F32 = r"""
PARAKEET_DEF_FLOAT(float, float32, fmodf, floorf, copysignf)
PARAKEET_INLINE int64_t parakeet_f2i64f(float x) {
  return (x >= -9223372036854775808.0f && x < 9223372036854775808.0f) ? (int64_t)x : INT64_MIN;
}
PARAKEET_INLINE uint64_t parakeet_f2u64f(float x) {
  return (x >= 0.0f && x < 18446744073709551616.0f) ? (uint64_t)x : (uint64_t)parakeet_f2i64f(x);
}
#if !defined(__CUDA_ARCH__) && !defined(__METAL_VERSION__)
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__FMA__) || defined(__aarch64__) || defined(__ARM_FEATURE_FMA))
#define PARAKEET_FMAF(a, b, c) __builtin_fmaf((a), (b), (c))
#define PARAKEET_FMA(a, b, c) __builtin_fma((a), (b), (c))
#else
#define PARAKEET_FMAF(a, b, c) ((a) * (b) + (c))
#define PARAKEET_FMA(a, b, c) ((a) * (b) + (c))
#endif
/* Branchless, auto-vectorizable IEEE float32 transcendentals (<= 2 ULP over
   full float32 range including subnormals, underflow, overflow, +-inf, NaN). */
PARAKEET_INLINE float parakeet_simd_expf(float x) {
  /* Clamp via ordered >=/<= so NaN maps to -104.0f (strictly UB-free for (int32_t)
     across all 2^32 float32 bit patterns) without duplicating (x == x) and blocking GCC
     auto-vectorization; the final (x == x) select preserves exact NaN propagation. */
  float xc = (x >= -104.0f) ? x : -104.0f;
  xc = (xc <= 89.0f) ? xc : 89.0f;
  float z = xc * 1.44269504088896341f;
  int32_t k = (int32_t)(z + (z >= 0.0f ? 0.5f : -0.5f));
  float kf = (float)k;
  float r = PARAKEET_FMAF(kf, -1.4286068203094172e-6f, PARAKEET_FMAF(kf, -0.693145751953125f, xc));
  float p = 0.0001984127f;
  p = PARAKEET_FMAF(p, r, 0.0013888889f);
  p = PARAKEET_FMAF(p, r, 0.0083333338f);
  p = PARAKEET_FMAF(p, r, 0.0416666679f);
  p = PARAKEET_FMAF(p, r, 0.1666666716f);
  p = PARAKEET_FMAF(p, r, 0.5f);
  p = PARAKEET_FMAF(p, r, 1.0f);
  p = PARAKEET_FMAF(p, r, 1.0f);
  int32_t k1 = k >> 1;
  int32_t k2 = k - k1;
  uint32_t u1 = (uint32_t)(k1 + 127) << 23;
  uint32_t u2 = (uint32_t)(k2 + 127) << 23;
  float s1, s2;
  memcpy(&s1, &u1, 4);
  memcpy(&s2, &u2, 4);
  float res = (p * s1) * s2;
  res = (x <= -103.972076416015625f) ? 0.0f : res;
  res = (x >= 88.72283935546875f) ? (float)INFINITY : res;
  return (x == x) ? res : x;
}
/* Non-positive float32 exp for shifted log-sum-exp (x <= 0, block sum >= 1.0):
   single-scale 2^k reconstruction (1 ULP max error on [-87, 0], exact 0 below -87). */
PARAKEET_INLINE float parakeet_simd_expf_nonpos(float x) {
  /* Clamp via ordered >=/<= so NaN maps to -87.0f (strictly UB-free for (int32_t)
     across all float32 bit patterns); final (x == x) select preserves NaN propagation. */
  float xc = (x >= -87.0f) ? x : -87.0f;
  xc = (xc <= 0.0f) ? xc : 0.0f;
  float z = xc * 1.44269504088896341f;
  int32_t k = (int32_t)(z - 0.5f);
  float kf = (float)k;
  float r = PARAKEET_FMAF(kf, -1.4286068203094172e-6f, PARAKEET_FMAF(kf, -0.693145751953125f, xc));
  float p = 0.0001984127f;
  p = PARAKEET_FMAF(p, r, 0.0013888889f);
  p = PARAKEET_FMAF(p, r, 0.0083333338f);
  p = PARAKEET_FMAF(p, r, 0.0416666679f);
  p = PARAKEET_FMAF(p, r, 0.1666666716f);
  p = PARAKEET_FMAF(p, r, 0.5f);
  p = PARAKEET_FMAF(p, r, 1.0f);
  p = PARAKEET_FMAF(p, r, 1.0f);
  uint32_t u = (uint32_t)(k + 127) << 23;
  float s;
  memcpy(&s, &u, 4);
  float res = p * s;
  res = (x <= -87.0f) ? 0.0f : res;
  return (x == x) ? res : x;
}
PARAKEET_INLINE float parakeet_simd_tanhf(float x) {
  float ax = fabsf(x);
  float ac = ax > 9.010913848876953f ? 9.010913848876953f : ax;
  float z = ac * ac;
  float num = ac * (135135.0f + z * (17325.0f + z * (378.0f + z)));
  float den = 135135.0f + z * (62370.0f + z * (3150.0f + 28.0f * z));
  float y_lo = num / den;
  float e = parakeet_simd_expf(-2.0f * ac);
  float y_hi = (1.0f - e) / (1.0f + e);
  float y = (ax < 0.7f) ? y_lo : ((ax >= 9.010913848876953f) ? 1.0f : y_hi);
  return (x == x) ? copysignf(y, x) : x;
}
PARAKEET_INLINE float parakeet_simd_logf(float x) {
  int sub = ((x > 0.0f) & (x < 1.1754943508222875e-38f));
  float xs = sub ? (x * 16777216.0f) : x;
  uint32_t u;
  memcpy(&u, &xs, 4);
  int32_t e = (int32_t)((u >> 23) & 0xffu) - 127 - (sub ? 24 : 0);
  uint32_t mu = (u & 0x007fffffu) | 0x3f800000u;
  float m;
  memcpy(&m, &mu, 4);
  int hi = (m >= 1.4142135623730951f);
  m = hi ? (m * 0.5f) : m;
  e += hi ? 1 : 0;
  float t = (m - 1.0f) / (m + 1.0f);
  float t2 = t * t;
  float poly = 0.0909090936f;
  poly = poly * t2 + 0.111111112f;
  poly = poly * t2 + 0.142857149f;
  poly = poly * t2 + 0.200000003f;
  poly = poly * t2 + 0.333333343f;
  poly = poly * t2 + 1.0f;
  float ef = (float)e;
  float res = (2.0f * t * poly + ef * 1.428606765330187045e-6f) + ef * 0.693145751953125f;
  res = (x == 0.0f) ? (float)(-INFINITY) : res;
  res = (x < 0.0f) ? (float)NAN : res;
  res = (x == (float)INFINITY) ? (float)INFINITY : res;
  return (x == x) ? res : x;
}
/* Branchless, auto-vectorizable IEEE float64 transcendentals (<= 2 ULP over
   full float64 range including subnormals, underflow, overflow, +-inf, NaN). */
PARAKEET_INLINE double parakeet_simd_exp(double x) {
  /* Ordered >=/<= clamp maps NaN to -745.0 so (int64_t) is strictly UB-free;
     the final (x == x) select preserves exact NaN propagation. */
  double xc = (x >= -745.0) ? x : -745.0;
  xc = (xc <= 710.0) ? xc : 710.0;
  double z = xc * 1.44269504088896340736;
  int64_t k = (int64_t)(z + (z >= 0.0 ? 0.5 : -0.5));
  double kd = (double)k;
  /* LN2_HI has 42 significant bits (11 trailing zero bits), so kd * LN2_HI is exact
     for all |k| <= 2048 even when hardware FMA is unavailable. */
  double r = PARAKEET_FMA(kd, -1.90821492927058770002e-10, PARAKEET_FMA(kd, -0.69314718036912381649, xc));
  double r2 = r * r;
  double c01 = PARAKEET_FMA(r, 1.0, 1.0);
  double c23 = PARAKEET_FMA(r, 1.66666666666666657415e-1, 0.5);
  double c45 = PARAKEET_FMA(r, 8.33333333333333321769e-3, 4.16666666666666643537e-2);
  double c67 = PARAKEET_FMA(r, 1.98412698412698412525e-4, 1.38888888888888894193e-3);
  double c89 = PARAKEET_FMA(r, 2.75573192239858925107e-6, 2.48015873015873015656e-5);
  double c1011 = PARAKEET_FMA(r, 2.50521083854417202242e-8, 2.75573192239858882745e-7);
  double c1213 = PARAKEET_FMA(r, 1.60590438368216133405e-10, 2.08767569878681001868e-9);
  double r4 = r2 * r2;
  double p03 = PARAKEET_FMA(r2, c23, c01);
  double p47 = PARAKEET_FMA(r2, c67, c45);
  double p811 = PARAKEET_FMA(r2, c1011, c89);
  double p813 = PARAKEET_FMA(r4, c1213, p811);
  double p413 = PARAKEET_FMA(r4, p813, p47);
  double p = PARAKEET_FMA(r4, p413, p03);
  int64_t k1 = k >> 1;
  int64_t k2 = k - k1;
  uint64_t u1 = (uint64_t)(k1 + 1023) << 52;
  uint64_t u2 = (uint64_t)(k2 + 1023) << 52;
  double s1, s2;
  memcpy(&s1, &u1, 8);
  memcpy(&s2, &u2, 8);
  double res = (p * s1) * s2;
  res = (x <= -745.1332191019412) ? 0.0 : res;
  res = (x > 709.782712893384) ? (double)INFINITY : res;
  return (x == x) ? res : x;
}
PARAKEET_INLINE double parakeet_simd_tanh(double x) {
  double ax = fabs(x);
  double ac = (ax <= 20.0) ? ax : 20.0;
  double z = ac * ac;
  double num_r = PARAKEET_FMA(z, PARAKEET_FMA(z, PARAKEET_FMA(z, 44.0, 12870.0), 810810.0), 11486475.0);
  double den_r = PARAKEET_FMA(
    z, PARAKEET_FMA(z, PARAKEET_FMA(z, PARAKEET_FMA(z, 45.0, 13860.0), 945945.0), 16216200.0), 34459425.0);
  double y_lo = PARAKEET_FMA(-ac * z, num_r / den_r, ac);
  double e = parakeet_simd_exp(-2.0 * ac);
  double y_hi = PARAKEET_FMA(-2.0, e / (1.0 + e), 1.0);
  double y = (ax < 0.5) ? y_lo : ((ax >= 20.0) ? 1.0 : y_hi);
  return (x == x) ? copysign(y, x) : x;
}
PARAKEET_INLINE double parakeet_simd_log(double x) {
  int sub = ((x > 0.0) & (x < 2.2250738585072014e-308));
  double xs = sub ? (x * 18014398509481984.0) : x;
  uint64_t u;
  memcpy(&u, &xs, 8);
  int64_t e = (int64_t)((u >> 52) & 0x7ffu) - 1023 - (sub ? 54 : 0);
  uint64_t mu = (u & 0x000fffffffffffffull) | 0x3ff0000000000000ull;
  double m;
  memcpy(&m, &mu, 8);
  int hi = (m >= 1.4142135623730951);
  m = hi ? (m * 0.5) : m;
  e += hi ? 1 : 0;
  double t = (m - 1.0) / (m + 1.0);
  double t2 = t * t;
  double t4 = t2 * t2;
  double p1 = PARAKEET_FMA(t2, 0.2, 0.33333333333333333333);
  double p2 = PARAKEET_FMA(t2, 0.11111111111111111111, 0.14285714285714285714);
  double p3 = PARAKEET_FMA(t2, 0.07692307692307692308, 0.09090909090909090909);
  double p4 = PARAKEET_FMA(t2, 0.05882352941176470588, 0.06666666666666666667);
  double p5 = PARAKEET_FMA(t2, 0.04761904761904761905, 0.05263157894736842105);
  double q1 = PARAKEET_FMA(t4, p2, p1);
  double q2 = PARAKEET_FMA(t4, p4, p3);
  double t8 = t4 * t4;
  double poly = PARAKEET_FMA(t8, PARAKEET_FMA(t8, p5, q2), q1);
  double ed = (double)e;
  double two_t = 2.0 * t;
  double res = PARAKEET_FMA(
    ed, 0.69314718036912381649, two_t + PARAKEET_FMA(two_t * t2, poly, ed * 1.90821492927058770002e-10));
  res = (x == 0.0) ? (double)(-INFINITY) : res;
  res = (x < 0.0) ? (double)NAN : res;
  res = (x == (double)INFINITY) ? (double)INFINITY : res;
  return (x == x) ? res : x;
}
PARAKEET_INLINE float parakeet_block_max_f32(const float* x, int64_t n) {
#if defined(__GNUC__) && !defined(__clang__)
  float res = (float)-INFINITY;
  uint32_t any_nan = 0;
  #pragma omp simd reduction(max:res) reduction(|:any_nan)
  for (int64_t i = 0; i < n; ++i) {
    float v = x[i];
    res = (v > res) ? v : res;
    any_nan |= (uint32_t)(v != v);
  }
  return any_nan ? (float)NAN : res;
#else
  float m[8] = {
    (float)-INFINITY, (float)-INFINITY, (float)-INFINITY, (float)-INFINITY,
    (float)-INFINITY, (float)-INFINITY, (float)-INFINITY, (float)-INFINITY
  };
  uint32_t nanv[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  int64_t i = 0;
  for (; i + 8 <= n; i += 8) {
    for (int k = 0; k < 8; ++k) {
      float v = x[i + k];
      m[k] = (v > m[k]) ? v : m[k];
      nanv[k] |= (uint32_t)(v != v);
    }
  }
  float res = (float)-INFINITY;
  uint32_t any_nan = 0;
  for (int k = 0; k < 8; ++k) {
    if (m[k] > res) res = m[k];
    any_nan |= nanv[k];
  }
  for (; i < n; ++i) {
    float v = x[i];
    if (v > res) res = v;
    any_nan |= (uint32_t)(v != v);
  }
  return any_nan ? (float)NAN : res;
#endif
}
#endif
"""

HELPERS_F64 = r"""
PARAKEET_DEF_FLOAT(double, float64, fmod, floor, copysign)
PARAKEET_INLINE int64_t parakeet_f2i64(double x) {
  return (x >= -9223372036854775808.0 && x < 9223372036854775808.0) ? (int64_t)x : INT64_MIN;
}
PARAKEET_INLINE uint64_t parakeet_f2u64(double x) {
  return (x >= 0.0 && x < 18446744073709551616.0) ? (uint64_t)x : (uint64_t)parakeet_f2i64(x);
}
#if !defined(__CUDA_ARCH__) && !defined(__METAL_VERSION__)
PARAKEET_INLINE double parakeet_block_max_f64(const double* x, int64_t n) {
#if defined(__GNUC__) && !defined(__clang__)
  double res = (double)-INFINITY;
  uint64_t any_nan = 0;
  #pragma omp simd reduction(max:res) reduction(|:any_nan)
  for (int64_t i = 0; i < n; ++i) {
    double v = x[i];
    res = (v > res) ? v : res;
    any_nan |= (uint64_t)(v != v);
  }
  return any_nan ? (double)NAN : res;
#else
  double m[4] = {(double)-INFINITY, (double)-INFINITY, (double)-INFINITY, (double)-INFINITY};
  uint64_t nanv[4] = {0, 0, 0, 0};
  int64_t i = 0;
  for (; i + 4 <= n; i += 4) {
    for (int k = 0; k < 4; ++k) {
      double v = x[i + k];
      m[k] = (v > m[k]) ? v : m[k];
      nanv[k] |= (uint64_t)(v != v);
    }
  }
  double res = (double)-INFINITY;
  uint64_t any_nan = 0;
  for (int k = 0; k < 4; ++k) {
    if (m[k] > res) res = m[k];
    any_nan |= nanv[k];
  }
  for (; i < n; ++i) {
    double v = x[i];
    if (v > res) res = v;
    any_nan |= (uint64_t)(v != v);
  }
  return any_nan ? (double)NAN : res;
#endif
}
#endif
"""

HELPERS_RNG = r"""
/* ---- counter-based random numbers (splitmix64 finaliser) ----------------- */

PARAKEET_INLINE uint64_t parakeet_mix64(uint64_t z) {
  z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
  z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
  return z ^ (z >> 31);
}
PARAKEET_INLINE uint64_t parakeet_rand_u64(int64_t key, int64_t i) {
  return parakeet_mix64(parakeet_mix64((uint64_t)key) + (uint64_t)i * UINT64_C(0x9e3779b97f4a7c15));
}
PARAKEET_INLINE float parakeet_rand_f32(int64_t key, int64_t i) {
  return (float)(parakeet_rand_u64(key, i) >> 40) * (1.0f / 16777216.0f);
}
PARAKEET_INLINE int64_t parakeet_rand_int(int64_t key, int64_t i, int64_t lo, int64_t hi) {
  uint64_t span = (uint64_t)hi - (uint64_t)lo;
  if (span == 0) return lo;
  return (int64_t)((uint64_t)lo + parakeet_rand_u64(key, i) % span);
}
"""

HELPERS_RNG_F64 = r"""
PARAKEET_INLINE double parakeet_rand_f64(int64_t key, int64_t i) {
  return (double)(parakeet_rand_u64(key, i) >> 11) * (1.0 / 9007199254740992.0);
}
"""

_RNG_KEY = r"""
#if defined(PARAKEET_WORKER_UNIT)
PARAKEET_SUPPORT_FN int64_t parakeet_rng_key(parakeet_call* rt);
#else
PARAKEET_SUPPORT_FN int64_t parakeet_rng_key(parakeet_call* rt) {
  int64_t n = parakeet_atomic_add(&rt->rng_counter, 1);
  return (int64_t)parakeet_mix64(rt->rng_key + (uint64_t)n * UINT64_C(0xd1342543de82ef95));
}
#endif
"""


def _make_svd_helper(suffix: str, real: str, sqrt_fn: str, fabs_fn: str, eps: str) -> str:
  return f"""
PARAKEET_LINALG_FN int64_t parakeet_svd_tall_{suffix}(
    PARAKEET_LINALG_PTR {real}* B, int64_t b_off, int64_t b_st,
    PARAKEET_LINALG_PTR {real}* V, int64_t v_off, int64_t v_st,
    PARAKEET_LINALG_PTR {real}* S, int64_t s_off, int64_t s_st,
    PARAKEET_LINALG_PTR {real}* U, int64_t u_off, int64_t u_st,
    PARAKEET_LINALG_PTR {real}* cand, int64_t c_off, int64_t c_st,
    int64_t m, int64_t n, int64_t u_cols, int64_t compute_uv) {{
  const {real} eps = ({real}){eps};
  const {real} zero = ({real})0.0;
  const {real} one = ({real})1.0;
  const {real} two = ({real})2.0;
  if (compute_uv) {{
    for (int64_t i = 0; i < n; i++) {{
      for (int64_t j = 0; j < n; j++) {{
        V[v_off + (i * n + j) * v_st] = (i == j) ? one : zero;
      }}
    }}
  }}
  for (int64_t sweep = 0; sweep < 60; sweep++) {{
    int converged = 1;
    for (int64_t p = 0; p < n; p++) {{
      for (int64_t q = p + 1; q < n; q++) {{
        {real} alpha = zero, beta = zero, gamma = zero;
        for (int64_t i = 0; i < m; i++) {{
          {real} bp = B[b_off + (i * n + p) * b_st];
          {real} bq = B[b_off + (i * n + q) * b_st];
          alpha += bp * bp;
          beta += bq * bq;
          gamma += bp * bq;
        }}
        {real} denom = {sqrt_fn}(alpha * beta);
        if (denom == zero || {fabs_fn}(gamma) <= eps * denom) continue;
        converged = 0;
        {real} zeta = (beta - alpha) / (two * gamma);
        {real} root = {sqrt_fn}(one + zeta * zeta);
        {real} t = (zeta >= zero) ? (one / (zeta + root)) : ((-one) / (-zeta + root));
        {real} c = one / {sqrt_fn}(one + t * t);
        {real} s = c * t;
        for (int64_t i = 0; i < m; i++) {{
          int64_t ip = b_off + (i * n + p) * b_st;
          int64_t iq = b_off + (i * n + q) * b_st;
          {real} bp = B[ip], bq = B[iq];
          B[ip] = c * bp - s * bq;
          B[iq] = s * bp + c * bq;
        }}
        if (compute_uv) {{
          for (int64_t i = 0; i < n; i++) {{
            int64_t ip = v_off + (i * n + p) * v_st;
            int64_t iq = v_off + (i * n + q) * v_st;
            {real} vp = V[ip], vq = V[iq];
            V[ip] = c * vp - s * vq;
            V[iq] = s * vp + c * vq;
          }}
        }}
      }}
    }}
    if (converged) break;
  }}
  for (int64_t j = 0; j < n; j++) {{
    {real} nsq = zero;
    for (int64_t i = 0; i < m; i++) {{
      {real} v = B[b_off + (i * n + j) * b_st];
      nsq += v * v;
    }}
    S[s_off + j * s_st] = {sqrt_fn}(nsq);
  }}
  for (int64_t i = 0; i < n; i++) {{
    int64_t best = i;
    for (int64_t j = i + 1; j < n; j++) {{
      if (S[s_off + j * s_st] > S[s_off + best * s_st]) best = j;
    }}
    if (best != i) {{
      {real} ts = S[s_off + i * s_st];
      S[s_off + i * s_st] = S[s_off + best * s_st];
      S[s_off + best * s_st] = ts;
      if (compute_uv) {{
        for (int64_t r = 0; r < m; r++) {{
          int64_t ri = b_off + (r * n + i) * b_st;
          int64_t rb = b_off + (r * n + best) * b_st;
          {real} tb = B[ri]; B[ri] = B[rb]; B[rb] = tb;
        }}
        for (int64_t r = 0; r < n; r++) {{
          int64_t ri = v_off + (r * n + i) * v_st;
          int64_t rb = v_off + (r * n + best) * v_st;
          {real} tv = V[ri]; V[ri] = V[rb]; V[rb] = tv;
        }}
      }}
    }}
  }}
  if (!compute_uv) return 1;
  for (int64_t i = 0; i < m * u_cols; i++) U[u_off + i * u_st] = zero;
  {real} tol = eps * (n > 0 ? S[s_off] : one);
  int64_t n_valid = 0;
  for (int64_t j = 0; j < n; j++) {{
    {real} sj = S[s_off + j * s_st];
    if (sj > tol) {{
      {real} inv_s = one / sj;
      for (int64_t i = 0; i < m; i++) {{
        U[u_off + (i * u_cols + j) * u_st] = B[b_off + (i * n + j) * b_st] * inv_s;
      }}
      n_valid = j + 1;
    }}
  }}
  for (int64_t col = n_valid; col < u_cols; col++) {{
    int64_t best_e = 0;
    {real} best_norm = -one;
    for (int64_t e = 0; e < m; e++) {{
      for (int64_t i = 0; i < m; i++) cand[c_off + i * c_st] = (i == e) ? one : zero;
      for (int64_t prev = 0; prev < col; prev++) {{
        {real} dot = zero;
        for (int64_t i = 0; i < m; i++) dot += U[u_off + (i * u_cols + prev) * u_st] * cand[c_off + i * c_st];
        for (int64_t i = 0; i < m; i++) cand[c_off + i * c_st] -= dot * U[u_off + (i * u_cols + prev) * u_st];
      }}
      {real} nsq = zero;
      for (int64_t i = 0; i < m; i++) {{ {real} cv = cand[c_off + i * c_st]; nsq += cv * cv; }}
      if (nsq > best_norm) {{ best_norm = nsq; best_e = e; }}
    }}
    for (int64_t i = 0; i < m; i++) cand[c_off + i * c_st] = (i == best_e) ? one : zero;
    for (int64_t pass = 0; pass < 2; pass++) {{
      for (int64_t prev = 0; prev < col; prev++) {{
        {real} dot = zero;
        for (int64_t i = 0; i < m; i++) dot += U[u_off + (i * u_cols + prev) * u_st] * cand[c_off + i * c_st];
        for (int64_t i = 0; i < m; i++) cand[c_off + i * c_st] -= dot * U[u_off + (i * u_cols + prev) * u_st];
      }}
    }}
    {real} nsq = zero;
    for (int64_t i = 0; i < m; i++) {{ {real} cv = cand[c_off + i * c_st]; nsq += cv * cv; }}
    {real} inv_n = (nsq > zero) ? (one / {sqrt_fn}(nsq)) : zero;
    for (int64_t i = 0; i < m; i++) U[u_off + (i * u_cols + col) * u_st] = cand[c_off + i * c_st] * inv_n;
  }}
  for (int64_t i = 0; i < n; i++) {{
    for (int64_t j = i + 1; j < n; j++) {{
      int64_t ij = v_off + (i * n + j) * v_st;
      int64_t ji = v_off + (j * n + i) * v_st;
      {real} tv = V[ij]; V[ij] = V[ji]; V[ji] = tv;
    }}
  }}
  return 1;
}}
"""


def _make_eigh_helper(suffix: str, real: str, sqrt_fn: str, fabs_fn: str, eps: str) -> str:
  return f"""
PARAKEET_LINALG_FN int64_t parakeet_eigh_jacobi_{suffix}(
    PARAKEET_LINALG_PTR {real}* A, int64_t a_off, int64_t a_st,
    PARAKEET_LINALG_PTR {real}* V, int64_t v_off, int64_t v_st,
    PARAKEET_LINALG_PTR {real}* w, int64_t w_off, int64_t w_st,
    int64_t n, int64_t use_upper) {{
  const {real} eps = ({real}){eps};
  const {real} zero = ({real})0.0;
  const {real} one = ({real})1.0;
  const {real} two = ({real})2.0;
  for (int64_t i = 0; i < n; i++) {{
    for (int64_t j = i + 1; j < n; j++) {{
      {real} val = use_upper ? A[a_off + (i * n + j) * a_st] : A[a_off + (j * n + i) * a_st];
      A[a_off + (i * n + j) * a_st] = val;
      A[a_off + (j * n + i) * a_st] = val;
    }}
  }}
  for (int64_t i = 0; i < n; i++) {{
    for (int64_t j = 0; j < n; j++) {{
      V[v_off + (i * n + j) * v_st] = (i == j) ? one : zero;
    }}
  }}
  for (int64_t sweep = 0; sweep < 60; sweep++) {{
    {real} max_off = zero;
    for (int64_t p = 0; p < n; p++) {{
      for (int64_t q = p + 1; q < n; q++) {{
        {real} apq = {fabs_fn}(A[a_off + (p * n + q) * a_st]);
        if (apq > max_off) max_off = apq;
      }}
    }}
    if (max_off <= eps) break;
    for (int64_t p = 0; p < n; p++) {{
      for (int64_t q = p + 1; q < n; q++) {{
        {real} apq = A[a_off + (p * n + q) * a_st];
        if ({fabs_fn}(apq) <= eps * ({real})0.1) continue;
        {real} app = A[a_off + (p * n + p) * a_st];
        {real} aqq = A[a_off + (q * n + q) * a_st];
        {real} tau = (aqq - app) / (two * apq);
        {real} root = {sqrt_fn}(one + tau * tau);
        {real} t = (tau >= zero) ? (one / (tau + root)) : ((-one) / (-tau + root));
        {real} c = one / {sqrt_fn}(one + t * t);
        {real} s = t * c;
        A[a_off + (p * n + p) * a_st] = app - t * apq;
        A[a_off + (q * n + q) * a_st] = aqq + t * apq;
        A[a_off + (p * n + q) * a_st] = zero;
        A[a_off + (q * n + p) * a_st] = zero;
        for (int64_t r = 0; r < n; r++) {{
          if (r != p && r != q) {{
            {real} arp = A[a_off + (r * n + p) * a_st];
            {real} arq = A[a_off + (r * n + q) * a_st];
            {real} nrp = c * arp - s * arq;
            {real} nrq = s * arp + c * arq;
            A[a_off + (r * n + p) * a_st] = nrp;
            A[a_off + (p * n + r) * a_st] = nrp;
            A[a_off + (r * n + q) * a_st] = nrq;
            A[a_off + (q * n + r) * a_st] = nrq;
          }}
        }}
        for (int64_t r = 0; r < n; r++) {{
          int64_t rp = v_off + (r * n + p) * v_st;
          int64_t rq = v_off + (r * n + q) * v_st;
          {real} vrp = V[rp], vrq = V[rq];
          V[rp] = c * vrp - s * vrq;
          V[rq] = s * vrp + c * vrq;
        }}
      }}
    }}
  }}
  for (int64_t i = 0; i < n; i++) w[w_off + i * w_st] = A[a_off + (i * n + i) * a_st];
  for (int64_t i = 0; i < n; i++) {{
    int64_t best = i;
    for (int64_t j = i + 1; j < n; j++) {{
      if (w[w_off + j * w_st] < w[w_off + best * w_st]) best = j;
    }}
    if (best != i) {{
      {real} tw = w[w_off + i * w_st];
      w[w_off + i * w_st] = w[w_off + best * w_st];
      w[w_off + best * w_st] = tw;
      for (int64_t r = 0; r < n; r++) {{
        int64_t ri = v_off + (r * n + i) * v_st;
        int64_t rb = v_off + (r * n + best) * v_st;
        {real} tv = V[ri]; V[ri] = V[rb]; V[rb] = tv;
      }}
    }}
  }}
  return 1;
}}
"""


HELPER_SVD_F32 = _make_svd_helper("f32", "float", "sqrtf", "fabsf", "1e-6f")
HELPER_SVD_F64 = _make_svd_helper("f64", "double", "sqrt", "fabs", "1e-14")
HELPER_EIGH_F32 = _make_eigh_helper("f32", "float", "sqrtf", "fabsf", "1e-7f")
HELPER_EIGH_F64 = _make_eigh_helper("f64", "double", "sqrt", "fabs", "1e-15")

_PRELUDE_TEMPLATE = r"""
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#if defined(PARAKEET_WORKER_UNIT) && !defined(PARAKEET_ENTRY_UNIT) && !defined(_MSC_VER)
/* Trim <stdlib.h>, <string.h>, and <math.h> from PARAKEET_WORKER_UNIT PCHs on GCC/Clang:
   workers and loop-free entries only use memcpy/memset and C99 float/double libm calls,
   shrinking serialized PCH ASTs and cold-header parse times across every module. */
extern void* memcpy(void*, const void*, size_t);
extern void* memset(void*, int, size_t);
#define INFINITY (__builtin_inff())
#define NAN (__builtin_nanf(""))
#define isnan(x) __builtin_isnan(x)
#define isinf(x) __builtin_isinf(x)
#define isfinite(x) __builtin_isfinite(x)
#define signbit(x) __builtin_signbit(x)
#define PARAKEET_DECL_MATH1(F) extern double F(double); extern float F##f(float);
#define PARAKEET_DECL_MATH2(F) extern double F(double, double); extern float F##f(float, float);
PARAKEET_DECL_MATH1(sqrt) PARAKEET_DECL_MATH1(fabs) PARAKEET_DECL_MATH1(exp) PARAKEET_DECL_MATH1(exp2)
PARAKEET_DECL_MATH1(expm1) PARAKEET_DECL_MATH1(log) PARAKEET_DECL_MATH1(log10) PARAKEET_DECL_MATH1(log2)
PARAKEET_DECL_MATH1(log1p) PARAKEET_DECL_MATH1(sin) PARAKEET_DECL_MATH1(cos) PARAKEET_DECL_MATH1(tan)
PARAKEET_DECL_MATH1(asin) PARAKEET_DECL_MATH1(acos) PARAKEET_DECL_MATH1(atan) PARAKEET_DECL_MATH1(sinh)
PARAKEET_DECL_MATH1(cosh) PARAKEET_DECL_MATH1(tanh) PARAKEET_DECL_MATH1(asinh) PARAKEET_DECL_MATH1(acosh)
PARAKEET_DECL_MATH1(atanh) PARAKEET_DECL_MATH1(floor) PARAKEET_DECL_MATH1(ceil) PARAKEET_DECL_MATH1(trunc)
PARAKEET_DECL_MATH1(rint) PARAKEET_DECL_MATH1(round) PARAKEET_DECL_MATH1(cbrt) PARAKEET_DECL_MATH1(erf)
PARAKEET_DECL_MATH1(erfc) PARAKEET_DECL_MATH1(lgamma) PARAKEET_DECL_MATH1(tgamma)
PARAKEET_DECL_MATH2(pow) PARAKEET_DECL_MATH2(fmod) PARAKEET_DECL_MATH2(atan2) PARAKEET_DECL_MATH2(hypot)
PARAKEET_DECL_MATH2(copysign)
extern double fma(double, double, double);
extern float fmaf(float, float, float);
#undef PARAKEET_DECL_MATH1
#undef PARAKEET_DECL_MATH2
#else
#include <stdlib.h>
#include <string.h>
#include <math.h>
#endif

#if defined(_MSC_VER) && !defined(__clang__)
  #include <intrin.h>
  #include <malloc.h>
  #define PARAKEET_EXPORT __declspec(dllexport)
  #define PARAKEET_INLINE static __forceinline
  #define PARAKEET_OUTLINE static __declspec(noinline)
  #define PARAKEET_UNLIKELY(x) (x)
  #define PARAKEET_RESTRICT __restrict
  PARAKEET_INLINE int64_t parakeet_atomic_add(volatile int64_t* p, int64_t v) {
    return _InterlockedExchangeAdd64((volatile __int64*)p, v) + v;
  }
  PARAKEET_INLINE bool parakeet_atomic_cas(volatile int32_t* p, int32_t expect, int32_t val) {
    return _InterlockedCompareExchange((volatile long*)p, (long)val, (long)expect) == (long)expect;
  }
  PARAKEET_INLINE void parakeet_atomic_add_float32(float* p, float v) {
    int32_t old_i, new_i;
    float old_f, new_f;
    do {
      old_i = *(volatile int32_t*)p;
      memcpy(&old_f, &old_i, 4);
      new_f = old_f + v;
      memcpy(&new_i, &new_f, 4);
    } while (_InterlockedCompareExchange((volatile long*)p, (long)new_i, (long)old_i) != (long)old_i);
  }
  PARAKEET_INLINE void parakeet_atomic_add_float64(double* p, double v) {
    int64_t old_i, new_i;
    double old_f, new_f;
    do {
      old_i = *(volatile int64_t*)p;
      memcpy(&old_f, &old_i, 8);
      new_f = old_f + v;
      memcpy(&new_i, &new_f, 8);
    } while (_InterlockedCompareExchange64((volatile __int64*)p, (__int64)new_i, (__int64)old_i) != (__int64)old_i);
  }
  PARAKEET_INLINE void parakeet_atomic_add_int64(int64_t* p, int64_t v) { _InterlockedExchangeAdd64((volatile __int64*)p, (__int64)v); }
  PARAKEET_INLINE void parakeet_atomic_add_uint64(uint64_t* p, uint64_t v) { _InterlockedExchangeAdd64((volatile __int64*)p, (__int64)v); }
  PARAKEET_INLINE void parakeet_atomic_add_int32(int32_t* p, int32_t v) { _InterlockedExchangeAdd((volatile long*)p, (long)v); }
  PARAKEET_INLINE void parakeet_atomic_add_uint32(uint32_t* p, uint32_t v) { _InterlockedExchangeAdd((volatile long*)p, (long)v); }
#else
  #if defined(_WIN32)
    #include <malloc.h>
    #define PARAKEET_EXPORT __declspec(dllexport)
  #else
    #define PARAKEET_EXPORT __attribute__((visibility("default")))
  #endif
  #define PARAKEET_INLINE static inline __attribute__((always_inline, unused))
  /* called from very many places in generated code: inlining them there only
     makes the C compiler slow */
  #define PARAKEET_OUTLINE static __attribute__((noinline, unused))
  #define PARAKEET_UNLIKELY(x) __builtin_expect(!!(x), 0)
  #define PARAKEET_RESTRICT __restrict__
  PARAKEET_INLINE int64_t parakeet_atomic_add(volatile int64_t* p, int64_t v) { return __sync_add_and_fetch(p, v); }
  PARAKEET_INLINE bool parakeet_atomic_cas(volatile int32_t* p, int32_t expect, int32_t val) {
    return __sync_bool_compare_and_swap(p, expect, val);
  }
  PARAKEET_INLINE void parakeet_atomic_add_float32(float* p, float v) {
    uint32_t old_i = __atomic_load_n((uint32_t*)p, __ATOMIC_RELAXED), new_i;
    float old_f, new_f;
    do {
      memcpy(&old_f, &old_i, 4);
      new_f = old_f + v;
      memcpy(&new_i, &new_f, 4);
    } while (!__atomic_compare_exchange_n((uint32_t*)p, &old_i, new_i, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
  }
  PARAKEET_INLINE void parakeet_atomic_add_float64(double* p, double v) {
    uint64_t old_i = __atomic_load_n((uint64_t*)p, __ATOMIC_RELAXED), new_i;
    double old_f, new_f;
    do {
      memcpy(&old_f, &old_i, 8);
      new_f = old_f + v;
      memcpy(&new_i, &new_f, 8);
    } while (!__atomic_compare_exchange_n((uint64_t*)p, &old_i, new_i, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
  }
  PARAKEET_INLINE void parakeet_atomic_add_int64(int64_t* p, int64_t v) { __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
  PARAKEET_INLINE void parakeet_atomic_add_uint64(uint64_t* p, uint64_t v) { __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
  PARAKEET_INLINE void parakeet_atomic_add_int32(int32_t* p, int32_t v) { __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
  PARAKEET_INLINE void parakeet_atomic_add_uint32(uint32_t* p, uint32_t v) { __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
#endif

#ifndef INFINITY
  #define INFINITY (1e300 * 1e300)
#endif
#ifndef NAN
  #define NAN (INFINITY - INFINITY)
#endif

/* ---- buffers ------------------------------------------------------------ */

#define PARAKEET_EXTERNAL 1
/* what the host has put into a buffer it allocated: nothing yet (the contents
   do not matter) or zeros.  A device need not copy such a buffer over. */
#define PARAKEET_FRESH 2
#define PARAKEET_ZEROED 4
#define PARAKEET_LAZY_ZERO 8
#define PARAKEET_DEV_ONLY 16
#define PARAKEET_STACK_HDR 32
#define PARAKEET_UNTOUCHED (PARAKEET_FRESH | PARAKEET_ZEROED)
#define PARAKEET_PAGE 16384

typedef struct parakeet_buf {
  void* data;
  int64_t nbytes;
  volatile int64_t refcount;
  int64_t flags;
} parakeet_buf;

typedef struct parakeet_call {
  volatile int32_t err_code;
  int32_t err_id;
  int64_t err_args[4];
  int64_t nthreads;
  int64_t grain;
  int64_t gpu_min;
  int64_t device_chunks;
  void* parfor;
  void* device;
  uint64_t rng_key;
  volatile int64_t rng_counter;
  int64_t dev_live; /* arrays are on the device: flush before the host touches array memory */
  int64_t dev_out_ok; /* caller will promote PARAKEET_DEV_ONLY outputs directly to DeviceArray */
  int64_t dev_seq;  /* monotonic counter for unique synthetic PARAKEET_DEV_ONLY keys */
  int64_t blas;     /* bit 0: there is one; bit 1: it takes 64-bit integers */
  void* gemm[2];    /* cblas_sgemm, cblas_dgemm */
  void* blas_ctrl;  /* optional void*[2] = {get_num_threads, set_num_threads} */
} parakeet_call;

#define PARAKEET_ERR_MEMORY (-1)

#if defined(PARAKEET_ENTRY_UNIT) || defined(PARAKEET_WORKER_UNIT)
#define PARAKEET_SUPPORT_FN __attribute__((visibility("hidden")))
#else
#define PARAKEET_SUPPORT_FN PARAKEET_OUTLINE
#endif

#if defined(PARAKEET_WORKER_UNIT)
PARAKEET_SUPPORT_FN void parakeet_fail(parakeet_call* rt, int32_t id, int64_t a0, int64_t a1, int64_t a2, int64_t a3);
#else
PARAKEET_SUPPORT_FN void parakeet_fail(parakeet_call* rt, int32_t id, int64_t a0, int64_t a1, int64_t a2, int64_t a3) {
  if (parakeet_atomic_cas(&rt->err_code, 0, 1)) {
    rt->err_id = id;
    rt->err_args[0] = a0; rt->err_args[1] = a1; rt->err_args[2] = a2; rt->err_args[3] = a3;
  }
}
#endif

/* A split CPU build still has just one pool, lock and destructor per module. */
#if defined(PARAKEET_WORKER_UNIT)
__attribute__((visibility("hidden"))) void* parakeet_cpu_pool_alloc(size_t align, size_t size);
__attribute__((visibility("hidden"))) void parakeet_cpu_pool_free(void* p, size_t size);
#else
#if defined(PARAKEET_ENTRY_UNIT)
#define PARAKEET_POOL_LINKAGE __attribute__((visibility("hidden")))
#else
#define PARAKEET_POOL_LINKAGE static
#endif

static void* parakeet_aligned_alloc(size_t align, size_t size) {
#if defined(_WIN32)
  return _aligned_malloc(size, align);
#else
  void* p = NULL;
  if (posix_memalign(&p, align, size) != 0) return NULL;
  return p;
#endif
}

static void parakeet_aligned_free(void* p) {
#if defined(_WIN32)
  _aligned_free(p);
#else
  free(p);
#endif
}

/* Thread-safe slab cache for large page-aligned host buffers (>= 64 KiB).
   Avoids repeated OS mmap/munmap, page-fault storms, and TLB shootdowns across
   worker cores on iterative workloads while staying bounded by PARAKEET_CPU_POOL_MB. */
#define PARAKEET_POOL_MAX_SLOTS 64
#define PARAKEET_POOL_MIN_BYTES 65536
#define PARAKEET_POOL_MAX_ITEM  ((size_t)128 * 1024 * 1024)
#define PARAKEET_POOL_DEFAULT_CAP ((size_t)512 * 1024 * 1024)
static volatile int32_t parakeet_pool_lock_v = 0;
static void* parakeet_pool_ptrs[PARAKEET_POOL_MAX_SLOTS];
static size_t parakeet_pool_sizes[PARAKEET_POOL_MAX_SLOTS];
static int parakeet_pool_count = 0;
static size_t parakeet_pool_bytes = 0;
static int parakeet_pool_cap_init = 0;
static size_t parakeet_pool_cap = PARAKEET_POOL_DEFAULT_CAP;
static uint64_t parakeet_pool_hits = 0;

PARAKEET_INLINE void parakeet_pool_acquire(void) {
#if defined(_MSC_VER) && !defined(__clang__)
  while (_InterlockedExchange((volatile long*)&parakeet_pool_lock_v, 1) != 0) {}
#else
  while (__atomic_exchange_n(&parakeet_pool_lock_v, 1, __ATOMIC_ACQUIRE) != 0) {}
#endif
}

PARAKEET_INLINE void parakeet_pool_release(void) {
#if defined(_MSC_VER) && !defined(__clang__)
  _InterlockedExchange((volatile long*)&parakeet_pool_lock_v, 0);
#else
  __atomic_store_n(&parakeet_pool_lock_v, 0, __ATOMIC_RELEASE);
#endif
}

static size_t parakeet_pool_read_cap_locked(void) {
  if (!parakeet_pool_cap_init) {
    parakeet_pool_cap_init = 1;
#if defined(_MSC_VER)
    char* env_buf = NULL;
    size_t env_len = 0;
    if (_dupenv_s(&env_buf, &env_len, "PARAKEET_CPU_POOL_MB") == 0 && env_buf) {
      char* endp = NULL;
      unsigned long long mb = strtoull(env_buf, &endp, 10);
      if (endp != env_buf) parakeet_pool_cap = (size_t)mb * 1024 * 1024;
      free(env_buf);
    }
#else
    const char* env_v = getenv("PARAKEET_CPU_POOL_MB");
    if (env_v && env_v[0] != '\0') {
      char* endp = NULL;
      unsigned long long mb = strtoull(env_v, &endp, 10);
      if (endp != env_v) parakeet_pool_cap = (size_t)mb * 1024 * 1024;
    }
#endif
  }
  return parakeet_pool_cap;
}

PARAKEET_EXPORT void parakeet_cpu_pool_clear(void) {
  void* to_free[PARAKEET_POOL_MAX_SLOTS];
  int n = 0;
  parakeet_pool_acquire();
  n = parakeet_pool_count;
  for (int i = 0; i < n; ++i) to_free[i] = parakeet_pool_ptrs[i];
  parakeet_pool_count = 0;
  parakeet_pool_bytes = 0;
  parakeet_pool_release();
  for (int i = 0; i < n; ++i) parakeet_aligned_free(to_free[i]);
}

PARAKEET_EXPORT void parakeet_cpu_pool_stats(int64_t* out3) {
  parakeet_pool_acquire();
  out3[0] = (int64_t)parakeet_pool_count;
  out3[1] = (int64_t)parakeet_pool_bytes;
  out3[2] = (int64_t)parakeet_pool_hits;
  parakeet_pool_release();
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((destructor))
static void parakeet_cpu_pool_fini(void) {
  parakeet_cpu_pool_clear();
}
#endif

PARAKEET_POOL_LINKAGE void* parakeet_cpu_pool_alloc(size_t align, size_t size) {
  if (align == PARAKEET_PAGE && size >= PARAKEET_POOL_MIN_BYTES && size <= PARAKEET_POOL_MAX_ITEM) {
    void* hit = NULL;
    parakeet_pool_acquire();
    for (int i = parakeet_pool_count - 1; i >= 0; --i) {
      if (parakeet_pool_sizes[i] == size) {
        hit = parakeet_pool_ptrs[i];
        int last = --parakeet_pool_count;
        if (i != last) {
          parakeet_pool_ptrs[i] = parakeet_pool_ptrs[last];
          parakeet_pool_sizes[i] = parakeet_pool_sizes[last];
        }
        parakeet_pool_bytes -= size;
        parakeet_pool_hits++;
        break;
      }
    }
    parakeet_pool_release();
    if (hit) return hit;
  }
  void* p = parakeet_aligned_alloc(align, size);
  if (!p) {
    parakeet_cpu_pool_clear();
    p = parakeet_aligned_alloc(align, size);
  }
  return p;
}

PARAKEET_POOL_LINKAGE void parakeet_cpu_pool_free(void* p, size_t size) {
  if (!p) return;
  if (size < PARAKEET_POOL_MIN_BYTES || size > PARAKEET_POOL_MAX_ITEM || (size & (PARAKEET_PAGE - 1)) != 0) {
    parakeet_aligned_free(p);
    return;
  }
  void* evicted[PARAKEET_POOL_MAX_SLOTS];
  int n_evict = 0;
  int stored = 0;
  parakeet_pool_acquire();
  size_t cap = parakeet_pool_read_cap_locked();
  if (cap >= size) {
    while (parakeet_pool_count >= PARAKEET_POOL_MAX_SLOTS || parakeet_pool_bytes + size > cap) {
      if (parakeet_pool_count == 0) break;
      evicted[n_evict++] = parakeet_pool_ptrs[0];
      parakeet_pool_bytes -= parakeet_pool_sizes[0];
      parakeet_pool_count--;
      for (int i = 0; i < parakeet_pool_count; ++i) {
        parakeet_pool_ptrs[i] = parakeet_pool_ptrs[i + 1];
        parakeet_pool_sizes[i] = parakeet_pool_sizes[i + 1];
      }
    }
    if (parakeet_pool_count < PARAKEET_POOL_MAX_SLOTS && parakeet_pool_bytes + size <= cap) {
      parakeet_pool_ptrs[parakeet_pool_count] = p;
      parakeet_pool_sizes[parakeet_pool_count] = size;
      parakeet_pool_count++;
      parakeet_pool_bytes += size;
      stored = 1;
    }
  }
  parakeet_pool_release();
  for (int i = 0; i < n_evict; ++i) parakeet_aligned_free(evicted[i]);
  if (!stored) parakeet_aligned_free(p);
}
#endif

#if defined(PARAKEET_WORKER_UNIT)
PARAKEET_SUPPORT_FN parakeet_buf* parakeet_alloc(parakeet_call* rt, int64_t count, int64_t itemsize, int zero);
PARAKEET_SUPPORT_FN parakeet_buf* parakeet_alloc_dev_slot(parakeet_call* rt, parakeet_buf* b, int64_t count, int64_t itemsize, int zero, int32_t slot_id, int allow_dev);
PARAKEET_SUPPORT_FN parakeet_buf* parakeet_alloc_dev_heap(parakeet_call* rt, int64_t count, int64_t itemsize, int zero, int32_t slot_id, int allow_dev);
PARAKEET_SUPPORT_FN parakeet_buf* parakeet_alloc_dev_out(parakeet_call* rt, int64_t count, int64_t itemsize, int zero);
PARAKEET_SUPPORT_FN void parakeet_ensure_zero(parakeet_buf* b);
PARAKEET_INLINE void parakeet_incref(parakeet_buf* b) {
  if (b) parakeet_atomic_add(&b->refcount, 1);
}
PARAKEET_SUPPORT_FN void parakeet_drop(parakeet_buf* b);
PARAKEET_SUPPORT_FN void parakeet_release(parakeet_buf** pb);
typedef int32_t (*parakeet_device_fn_early)(int32_t kernel, void* ctx, int64_t total, int64_t nchunks);
PARAKEET_SUPPORT_FN int parakeet_ensure_host(parakeet_call* rt, parakeet_buf* b);
PARAKEET_SUPPORT_FN void parakeet_export(parakeet_call* rt, parakeet_buf* b, parakeet_buf** exts, int n_ext, int64_t* io);
#else
typedef struct { char* ptr; size_t size; size_t csize; } parakeet_zero_ctx;
static void parakeet_zero_body(void* ctx_, int64_t chunk) {
  parakeet_zero_ctx* ctx = (parakeet_zero_ctx*)ctx_;
  size_t start = (size_t)chunk * ctx->csize;
  if (start >= ctx->size) return;
  size_t stop = start + ctx->csize;
  if (stop > ctx->size) stop = ctx->size;
  memset(ctx->ptr + start, 0, stop - start);
}

PARAKEET_SUPPORT_FN parakeet_buf* parakeet_alloc(parakeet_call* rt, int64_t count, int64_t itemsize, int zero) {
  if (PARAKEET_UNLIKELY(rt->err_code)) return NULL;
  if (count < 0 || (itemsize > 0 && count > INT64_C(0x7fffffffffff) / itemsize)) {
    parakeet_fail(rt, PARAKEET_ERR_MEMORY, count, itemsize, 0, 0);
    return NULL;
  }
  int64_t nbytes = count * itemsize;
  size_t size = (size_t)(nbytes > 0 ? nbytes : 1);
  size_t align = 64;
  if (size >= PARAKEET_PAGE) { align = PARAKEET_PAGE; size = (size + PARAKEET_PAGE - 1) / PARAKEET_PAGE * PARAKEET_PAGE; }
  else { size = (size + 63) / 64 * 64; }
  parakeet_buf* b = (parakeet_buf*)malloc(sizeof(parakeet_buf));
  void* data = b ? parakeet_cpu_pool_alloc(align, size) : NULL;
  if (!b || !data) {
    free(b);
    parakeet_fail(rt, PARAKEET_ERR_MEMORY, count, itemsize, 0, 0);
    return NULL;
  }
  if (zero && !rt->device) {
    if (size >= (size_t)(2u << 20) && rt->nthreads > 1 && rt->parfor) {
      int64_t nchunks = (int64_t)(size / (size_t)(256u << 10));
      if (nchunks > rt->nthreads) nchunks = rt->nthreads;
      if (nchunks > 1) {
        size_t csize = (((size + (size_t)nchunks - 1u) / (size_t)nchunks) + 63u) & ~(size_t)63u;
        parakeet_zero_ctx zc = { (char*)data, size, csize };
        ((void (*)(void (*)(void*, int64_t), void*, int64_t, int64_t))rt->parfor)(parakeet_zero_body, &zc, nchunks, rt->nthreads);
      } else {
        memset(data, 0, size);
      }
    } else {
      memset(data, 0, size);
    }
  }
  b->data = data;
  b->nbytes = (int64_t)size;
  b->refcount = 1;
  b->flags = zero ? (rt->device ? (PARAKEET_ZEROED | PARAKEET_LAZY_ZERO) : PARAKEET_ZEROED) : PARAKEET_FRESH;
  return b;
}

PARAKEET_SUPPORT_FN parakeet_buf* parakeet_alloc_dev_slot(parakeet_call* rt, parakeet_buf* b, int64_t count, int64_t itemsize, int zero, int32_t slot_id, int allow_dev) {
  if (allow_dev && rt->device) {
    if (count < 0 || (itemsize > 0 && count > INT64_C(0x7fffffffffff) / itemsize)) {
      parakeet_fail(rt, PARAKEET_ERR_MEMORY, count, itemsize, 0, 0);
      return NULL;
    }
    int64_t nbytes = count * itemsize;
    size_t size = (size_t)(nbytes > 0 ? nbytes : 1);
    if (size >= PARAKEET_PAGE) { size = (size + PARAKEET_PAGE - 1) / PARAKEET_PAGE * PARAKEET_PAGE; }
    else { size = (size + 63) / 64 * 64; }
    uint64_t seq = (uint64_t)(++rt->dev_seq) & UINT64_C(0xFFFFFF);
    uint64_t synth = UINT64_C(0xD000000000000000) | ((uint64_t)(uint32_t)slot_id << 24) | seq;
    b->data = (void*)(uintptr_t)synth;
    b->nbytes = (int64_t)size;
    b->refcount = 1;
    b->flags = PARAKEET_DEV_ONLY | PARAKEET_STACK_HDR | (zero ? (PARAKEET_ZEROED | PARAKEET_LAZY_ZERO) : PARAKEET_FRESH);
    return b;
  }
  return parakeet_alloc(rt, count, itemsize, zero);
}

PARAKEET_SUPPORT_FN parakeet_buf* parakeet_alloc_dev_heap(parakeet_call* rt, int64_t count, int64_t itemsize, int zero, int32_t slot_id, int allow_dev) {
  if (allow_dev && rt->device) {
    if (PARAKEET_UNLIKELY(rt->err_code)) return NULL;
    if (count < 0 || (itemsize > 0 && count > INT64_C(0x7fffffffffff) / itemsize)) {
      parakeet_fail(rt, PARAKEET_ERR_MEMORY, count, itemsize, 0, 0);
      return NULL;
    }
    int64_t nbytes = count * itemsize;
    size_t size = (size_t)(nbytes > 0 ? nbytes : 1);
    if (size >= PARAKEET_PAGE) { size = (size + PARAKEET_PAGE - 1) / PARAKEET_PAGE * PARAKEET_PAGE; }
    else { size = (size + 63) / 64 * 64; }
    parakeet_buf* b = (parakeet_buf*)malloc(sizeof(parakeet_buf));
    if (!b) {
      parakeet_fail(rt, PARAKEET_ERR_MEMORY, count, itemsize, 0, 0);
      return NULL;
    }
    uint64_t seq = (uint64_t)(++rt->dev_seq) & UINT64_C(0xFFFFFF);
    uint64_t synth = UINT64_C(0xD000000000000000) | ((uint64_t)(uint32_t)slot_id << 24) | seq;
    b->data = (void*)(uintptr_t)synth;
    b->nbytes = (int64_t)size;
    b->refcount = 1;
    b->flags = PARAKEET_DEV_ONLY | (zero ? (PARAKEET_ZEROED | PARAKEET_LAZY_ZERO) : PARAKEET_FRESH);
    return b;
  }
  return parakeet_alloc(rt, count, itemsize, zero);
}

PARAKEET_SUPPORT_FN parakeet_buf* parakeet_alloc_dev_out(parakeet_call* rt, int64_t count, int64_t itemsize, int zero) {
  if (rt->device && rt->dev_out_ok && count > 0) {
    if (itemsize > 0 && count > INT64_C(0x7fffffffffff) / itemsize) {
      parakeet_fail(rt, PARAKEET_ERR_MEMORY, count, itemsize, 0, 0);
      return NULL;
    }
    int64_t nbytes = count * itemsize;
    size_t size = (size_t)(nbytes > 0 ? nbytes : 1);
    if (size >= PARAKEET_PAGE) { size = (size + PARAKEET_PAGE - 1) / PARAKEET_PAGE * PARAKEET_PAGE; }
    else { size = (size + 63) / 64 * 64; }
    parakeet_buf* b = (parakeet_buf*)malloc(sizeof(parakeet_buf));
    if (!b) {
      parakeet_fail(rt, PARAKEET_ERR_MEMORY, count, itemsize, 0, 0);
      return NULL;
    }
    /* Non-arena synthetic slot (0xFFFFFF >= PARAKEET_MAX_SLOTS) so CUDA allocates from
       the device pool and transfers ownership directly to DeviceArray with zero host mmap/munmap. */
    uint64_t seq = (uint64_t)(++rt->dev_seq) & UINT64_C(0xFFFFFF);
    uint64_t synth = UINT64_C(0xD000000000000000) | (UINT64_C(0xFFFFFF) << 24) | seq;
    b->data = (void*)(uintptr_t)synth;
    b->nbytes = (int64_t)size;
    b->refcount = 1;
    b->flags = PARAKEET_DEV_ONLY | (zero ? (PARAKEET_ZEROED | PARAKEET_LAZY_ZERO) : PARAKEET_FRESH);
    return b;
  }
  return parakeet_alloc(rt, count, itemsize, zero);
}

PARAKEET_SUPPORT_FN void parakeet_ensure_zero(parakeet_buf* b) {
  if (b && (b->flags & PARAKEET_LAZY_ZERO)) {
    if (b->data && !(b->flags & PARAKEET_DEV_ONLY) && b->nbytes > 0) memset(b->data, 0, (size_t)b->nbytes);
    b->flags &= ~PARAKEET_LAZY_ZERO;
  }
}

PARAKEET_INLINE void parakeet_incref(parakeet_buf* b) {
  if (b) parakeet_atomic_add(&b->refcount, 1);
}

PARAKEET_SUPPORT_FN void parakeet_drop(parakeet_buf* b) {
  if (b && parakeet_atomic_add(&b->refcount, -1) == 0 && !(b->flags & PARAKEET_EXTERNAL)) {
    if (!(b->flags & PARAKEET_DEV_ONLY)) parakeet_cpu_pool_free(b->data, (size_t)(b->nbytes > 0 ? b->nbytes : 0));
    if (!(b->flags & PARAKEET_STACK_HDR)) free(b);
  }
}

PARAKEET_SUPPORT_FN void parakeet_release(parakeet_buf** pb) {
  parakeet_buf* b = *pb;
  if (b) { *pb = NULL; parakeet_drop(b); }
}

/* Called from Python when the last NumPy view of a result goes away. */
PARAKEET_EXPORT void parakeet_decref(void* b) { parakeet_drop((parakeet_buf*)b); }

typedef int32_t (*parakeet_device_fn_early)(int32_t kernel, void* ctx, int64_t total, int64_t nchunks);

PARAKEET_SUPPORT_FN int parakeet_ensure_host(parakeet_call* rt, parakeet_buf* b) {
  if (!b || !(b->flags & PARAKEET_DEV_ONLY)) return 1;
  size_t size = (size_t)(b->nbytes > 0 ? b->nbytes : 1);
  size_t align = size >= PARAKEET_PAGE ? PARAKEET_PAGE : 64;
  void* data = parakeet_cpu_pool_alloc(align, size);
  if (!data) {
    parakeet_fail(rt, PARAKEET_ERR_MEMORY, b->nbytes, 1, 0, 0);
    return 0;
  }
  void* old_synth = b->data;
  b->data = data;
  b->flags &= ~PARAKEET_DEV_ONLY;
  if (rt->device) {
    ((parakeet_device_fn_early)rt->device)(-5, old_synth, (int64_t)(uintptr_t)data, b->nbytes);
  }
  if (b->flags & PARAKEET_LAZY_ZERO) parakeet_ensure_zero(b);
  return 1;
}

PARAKEET_SUPPORT_FN void parakeet_export(parakeet_call* rt, parakeet_buf* b, parakeet_buf** exts, int n_ext, int64_t* io) {
  int k;
  if (!b) b = parakeet_alloc(rt, 0, 1, 0);
  if (PARAKEET_UNLIKELY(b && (b->flags & PARAKEET_DEV_ONLY))) {
    if (rt->dev_out_ok && !(b->flags & (PARAKEET_EXTERNAL | PARAKEET_STACK_HDR))) {
      io[0] = 2;
      io[1] = (int64_t)(intptr_t)b;
      io[2] = (int64_t)(intptr_t)b->data;
      return;
    }
    parakeet_ensure_host(rt, b);
  }
  if (PARAKEET_UNLIKELY(b && (b->flags & PARAKEET_LAZY_ZERO))) parakeet_ensure_zero(b);
  for (k = 0; k < n_ext; k++) {
    if (b == exts[k]) { io[0] = 1; io[1] = k; io[2] = (int64_t)(intptr_t)b->data; return; }
  }
  io[0] = 0;
  io[1] = (int64_t)(intptr_t)b;
  io[2] = b ? (int64_t)(intptr_t)b->data : 0;
}
#endif

/* ---- scalar helpers ----------------------------------------------------- */
@@HELPERS@@

/* ---- chunked parallel loops --------------------------------------------- */

typedef void (*parakeet_body_fn)(void* ctx, int64_t chunk);
typedef void (*parakeet_parfor_fn)(parakeet_body_fn fn, void* ctx, int64_t nchunks, int64_t nthreads);
typedef int (*parakeet_blas_get_nt_fn)(void);
typedef void (*parakeet_blas_set_nt_fn)(int);

#if defined(PARAKEET_WORKER_UNIT)
PARAKEET_SUPPORT_FN int64_t parakeet_num_chunks(parakeet_call* rt, int64_t total, int reduce, int64_t cost, int on_device);
PARAKEET_SUPPORT_FN void parakeet_blas_single_thread_enter(parakeet_call* rt);
PARAKEET_SUPPORT_FN void parakeet_blas_single_thread_exit(parakeet_call* rt);
#else
PARAKEET_SUPPORT_FN int64_t parakeet_num_chunks(parakeet_call* rt, int64_t total, int reduce, int64_t cost, int on_device) {
  int64_t want, size;
  if (total <= 0) return 0;
  if (on_device && rt->device && total >= rt->gpu_min) {
    if (reduce && cost > 0 && total <= 512) return 1;
    want = rt->device_chunks > 0 ? rt->device_chunks : 4096;
  } else if (cost <= 0) {
    int64_t grain = rt->grain > 0 ? rt->grain : 1;
    int64_t inner = -cost;
    if (rt->nthreads <= 1) {
      want = 1;
    } else if (grain >= 1024 && inner > 0) {
      int64_t serial_grain = grain * 4;
      int64_t thread_grain = grain * 8;
      if (total <= serial_grain / inner) {
        want = 1;
      } else if (inner >= thread_grain) {
        /* Heavy per-iteration work (e.g. Mandelbrot rows, sequence alignment):
           oversubscribe 4x for dynamic load balancing across skewed iterations. */
        want = rt->nthreads * 4;
      } else {
        int64_t per_thread = thread_grain / inner;
        int64_t tw = total / per_thread;
        if (tw <= 1) {
          want = 1;
        } else if (tw <= rt->nthreads) {
          want = tw;
        } else if (tw >= rt->nthreads * 4) {
          want = rt->nthreads * 4;
        } else {
          want = rt->nthreads;
        }
      }
      if (want > total) want = total;
    } else {
      want = rt->nthreads * 4;
      if (want > total) want = total;
    }
  } else {
    int64_t grain = rt->grain > 0 ? rt->grain : 1;
    /* A positive cost weights flat maps. Keep the same maximum number
       of workers and round up without multiplying the iteration count. */
    grain = 1 + (grain - 1) / cost;
    want = rt->nthreads <= 1 ? 1 : rt->nthreads;
    if (want > total / grain) want = total / grain;
  }
  (void)reduce;
  if (want < 1) want = 1;
  if (want > total) want = total;
  size = (total + want - 1) / want;
  return (total + size - 1) / size;
}

/* Refcounted process-wide single-thread BLAS scope (ctrl = {get_fn, set_fn, lock, depth, saved_nt}). */
PARAKEET_SUPPORT_FN void parakeet_blas_single_thread_enter(parakeet_call* rt) {
  int64_t* ctrl = (int64_t*)rt->blas_ctrl;
  if (!ctrl || !ctrl[0] || !ctrl[1]) return;
  volatile int32_t* lk = (volatile int32_t*)&ctrl[2];
  while (!parakeet_atomic_cas(lk, 0, 1)) {}
  if (ctrl[3] == 0) {
    int prev = ((parakeet_blas_get_nt_fn)(intptr_t)ctrl[0])();
    ctrl[4] = (int64_t)prev;
    if (prev != 1) ((parakeet_blas_set_nt_fn)(intptr_t)ctrl[1])(1);
  }
  ctrl[3] += 1;
  parakeet_atomic_cas(lk, 1, 0);
}

PARAKEET_SUPPORT_FN void parakeet_blas_single_thread_exit(parakeet_call* rt) {
  int64_t* ctrl = (int64_t*)rt->blas_ctrl;
  if (!ctrl || !ctrl[0] || !ctrl[1]) return;
  volatile int32_t* lk = (volatile int32_t*)&ctrl[2];
  while (!parakeet_atomic_cas(lk, 0, 1)) {}
  if (ctrl[3] > 0) {
    ctrl[3] -= 1;
    if (ctrl[3] == 0 && ctrl[4] > 1) {
      ((parakeet_blas_set_nt_fn)(intptr_t)ctrl[1])((int)ctrl[4]);
    }
  }
  parakeet_atomic_cas(lk, 1, 0);
}
#endif

/* Always declare the hidden dense/micro GEMM ABI in worker/PCH headers so GEMM
   and non-GEMM modules share a single PCH and canonical worker object cache.
   Emit the definitions only in PARAKEET_GEMM_UNIT (incremental parakeet_gemm.o),
   explicit PARAKEET_POOL_GEMM, or standalone non-split builds. */
#if defined(PARAKEET_WORKER_UNIT) && !defined(PARAKEET_GEMM_UNIT)
__attribute__((visibility("hidden"))) int64_t parakeet_micro_gemm_acc(parakeet_call* rt, int64_t dbl, parakeet_buf* c, int64_t c_off, int64_t ldc, int64_t beta_one,
                                           parakeet_buf* a, int64_t a_off, int64_t lda, int64_t ta,
                                           parakeet_buf* b, int64_t b_off, int64_t ldb, int64_t tb,
                                           int64_t m, int64_t n, int64_t k);
__attribute__((visibility("hidden"))) int64_t parakeet_gemm(parakeet_call* rt, int64_t dbl, parakeet_buf* c, int64_t c_off, parakeet_buf* a, int64_t a_off,
                           int64_t lda, int64_t ta, parakeet_buf* b, int64_t b_off, int64_t ldb, int64_t tb,
                           int64_t m, int64_t n, int64_t k);
__attribute__((visibility("hidden"))) int64_t parakeet_gemm_acc(parakeet_call* rt, int64_t dbl, parakeet_buf* c, int64_t c_off, int64_t ldc, int64_t beta_one,
                                     parakeet_buf* a, int64_t a_off, int64_t lda, int64_t ta,
                                     parakeet_buf* b, int64_t b_off, int64_t ldb, int64_t tb,
                                     int64_t m, int64_t n, int64_t k);
#elif defined(PARAKEET_GEMM_UNIT) || defined(PARAKEET_POOL_GEMM) || (!defined(PARAKEET_WORKER_UNIT) && !defined(PARAKEET_ENTRY_UNIT))
/* C = op(A) op(B) through the BLAS found at run time: C is m x n and
   contiguous, A and B are row-major with leading dimensions lda and ldb,
   taken transposed when ta / tb are set. */
#define PARAKEET_GEMM_TYPES(NAME, INT, REAL) \
  typedef void (*NAME)(int, int, int, INT, INT, INT, REAL, const REAL*, INT, const REAL*, INT, REAL, REAL*, INT);
PARAKEET_GEMM_TYPES(parakeet_sgemm32, int, float)
PARAKEET_GEMM_TYPES(parakeet_sgemm64, int64_t, float)
PARAKEET_GEMM_TYPES(parakeet_dgemm32, int, double)
PARAKEET_GEMM_TYPES(parakeet_dgemm64, int64_t, double)

PARAKEET_INLINE void parakeet_gemm_call(void* fn, int64_t blas_flags, int64_t dbl,
                                        void* cp, int64_t ldc,
                                        const void* ap, int64_t lda, int64_t ta,
                                        const void* bp, int64_t ldb, int64_t tb,
                                        int64_t m, int64_t n, int64_t k) {
  if (dbl) {
    if (blas_flags & 2) ((parakeet_dgemm64)fn)(101, ta ? 112 : 111, tb ? 112 : 111, m, n, k, 1.0, (const double*)ap, lda, (const double*)bp, ldb, 0.0, (double*)cp, ldc);
    else ((parakeet_dgemm32)fn)(101, ta ? 112 : 111, tb ? 112 : 111, (int)m, (int)n, (int)k, 1.0, (const double*)ap, (int)lda, (const double*)bp, (int)ldb, 0.0, (double*)cp, (int)ldc);
  } else {
    if (blas_flags & 2) ((parakeet_sgemm64)fn)(101, ta ? 112 : 111, tb ? 112 : 111, m, n, k, 1.0f, (const float*)ap, lda, (const float*)bp, ldb, 0.0f, (float*)cp, ldc);
    else ((parakeet_sgemm32)fn)(101, ta ? 112 : 111, tb ? 112 : 111, (int)m, (int)n, (int)k, 1.0f, (const float*)ap, (int)lda, (const float*)bp, (int)ldb, 0.0f, (float*)cp, (int)ldc);
  }
}

typedef struct {
  void* fn;
  int64_t blas_flags, dbl, item;
  char* cp;
  const char* ap;
  const char* bp;
  int64_t lda, ta, ldb, tb, m, n, k;
  int64_t tm, tn, mb, nb;
} parakeet_gemm_ctx;

static void parakeet_gemm_tile_fn(void* ctx_, int64_t chunk) {
  parakeet_gemm_ctx* g = (parakeet_gemm_ctx*)ctx_;
  int64_t bi = chunk / g->tn;
  int64_t bj = chunk % g->tn;
  int64_t r0 = bi * g->mb;
  int64_t r1 = r0 + g->mb;
  if (r1 > g->m) r1 = g->m;
  int64_t c0 = bj * g->nb;
  int64_t c1 = c0 + g->nb;
  if (c1 > g->n) c1 = g->n;
  int64_t mr = r1 - r0, nc = c1 - c0;
  if (mr <= 0 || nc <= 0) return;
  char* cp = g->cp + (r0 * g->n + c0) * g->item;
  const char* ap = g->ap + (g->ta ? r0 : r0 * g->lda) * g->item;
  const char* bp = g->bp + (g->tb ? c0 * g->ldb : c0) * g->item;
  parakeet_gemm_call(g->fn, g->blas_flags, g->dbl, cp, g->n, ap, g->lda, g->ta, bp, g->ldb, g->tb, mr, nc, g->k);
}

#if defined(PARAKEET_POOL_GEMM) || defined(PARAKEET_GEMM_UNIT)
__attribute__((visibility("hidden")))
#else
PARAKEET_OUTLINE
#endif
int64_t parakeet_micro_gemm_acc(parakeet_call* rt, int64_t dbl, parakeet_buf* c, int64_t c_off, int64_t ldc, int64_t beta_one,
                                           parakeet_buf* a, int64_t a_off, int64_t lda, int64_t ta,
                                           parakeet_buf* b, int64_t b_off, int64_t ldb, int64_t tb,
                                           int64_t m, int64_t n, int64_t k);

/* Parallel SIMD matrix-vector kernels for n == 1 or m == 1 with a unit-stride
   vector operand. Vendor cblas_sgemm/dgemm with M=1 or N=1 packs panels or drops
   to a slow single-thread fallback on OpenBLAS/Accelerate; these 4-way unrolled
   row-dot and L1-column-tiled AXPY kernels saturate memory bandwidth directly on
   Parakeet's own thread pool with zero BLAS lock overhead. */
#if defined(__clang__) || defined(__GNUC__)
#define PARAKEET_SIMD_DOT1 _Pragma("omp simd reduction(+:s0)")
#define PARAKEET_SIMD_AXPY _Pragma("omp simd")
#else
#define PARAKEET_SIMD_DOT1
#define PARAKEET_SIMD_AXPY
#endif

#define PARAKEET_DEF_GEMV(T, SFX) \
static void parakeet_gemv_dot_##SFX( \
    T* PARAKEET_RESTRICT out, const T* PARAKEET_RESTRICT mat, int64_t ldm, \
    const T* PARAKEET_RESTRICT vec, int64_t r0, int64_t r1, int64_t k) { \
  for (int64_t i = r0; i < r1; ++i) { \
    const T* ai = mat + i * ldm; \
    T s0 = (T)0; \
    PARAKEET_SIMD_DOT1 \
    for (int64_t p = 0; p < k; ++p) s0 += ai[p] * vec[p]; \
    out[i] = s0; \
  } \
} \
static void parakeet_gemv_axpy_##SFX( \
    T* PARAKEET_RESTRICT out, const T* PARAKEET_RESTRICT mat, int64_t ldm, \
    const T* PARAKEET_RESTRICT vec, int64_t c0, int64_t c1, int64_t k) { \
  for (int64_t j0 = c0; j0 < c1; j0 += 128) { \
    int64_t len = c1 - j0; \
    if (len > 128) len = 128; \
    T* PARAKEET_RESTRICT cj = out + j0; \
    for (int64_t j = 0; j < len; ++j) cj[j] = (T)0; \
    for (int64_t p = 0; p < k; ++p) { \
      T vp = vec[p]; \
      const T* rp = mat + p * ldm + j0; \
      PARAKEET_SIMD_AXPY \
      for (int64_t j = 0; j < len; ++j) cj[j] += vp * rp[j]; \
    } \
  } \
}

PARAKEET_DEF_GEMV(float, f32)
PARAKEET_DEF_GEMV(double, f64)

typedef struct {
  char* out;
  const char* mat;
  const char* vec;
  int64_t ldm, out_len, k, block, dbl, is_axpy;
} parakeet_gemv_ctx;

static void parakeet_gemv_chunk_fn(void* ctx_, int64_t chunk) {
  parakeet_gemv_ctx* g = (parakeet_gemv_ctx*)ctx_;
  int64_t lo = chunk * g->block;
  int64_t hi = lo + g->block;
  if (hi > g->out_len) hi = g->out_len;
  if (lo >= hi) return;
  if (g->dbl) {
    if (g->is_axpy)
      parakeet_gemv_axpy_f64((double*)g->out, (const double*)g->mat, g->ldm, (const double*)g->vec, lo, hi, g->k);
    else
      parakeet_gemv_dot_f64((double*)g->out, (const double*)g->mat, g->ldm, (const double*)g->vec, lo, hi, g->k);
  } else {
    if (g->is_axpy)
      parakeet_gemv_axpy_f32((float*)g->out, (const float*)g->mat, g->ldm, (const float*)g->vec, lo, hi, g->k);
    else
      parakeet_gemv_dot_f32((float*)g->out, (const float*)g->mat, g->ldm, (const float*)g->vec, lo, hi, g->k);
  }
}

static void parakeet_gemv_dispatch(parakeet_call* rt, int64_t dbl, char* cp,
                                   const char* ap, int64_t lda, int64_t ta,
                                   const char* bp, int64_t ldb, int64_t tb,
                                   int64_t m, int64_t n, int64_t k) {
  parakeet_gemv_ctx g;
  g.out = cp;
  if (n == 1 && (tb || ldb == 1)) {
    g.mat = ap; g.vec = bp; g.ldm = lda; g.out_len = m; g.is_axpy = (ta != 0);
  } else {
    g.mat = bp; g.vec = ap; g.ldm = ldb; g.out_len = n; g.is_axpy = (tb == 0);
  }
  g.k = k; g.dbl = dbl;
  double flops = (double)g.out_len * (double)k;
  double unit = dbl ? 32768.0 : 65536.0;
  int64_t want = (rt->nthreads > 1 && rt->parfor && flops >= unit * 2.0) ? (int64_t)(flops / unit) : 1;
  if (want > rt->nthreads) want = rt->nthreads;
  /* Align chunks to 32 elements (128B f32 / 256B f64) to avoid cache-line false sharing. */
  int64_t max_chunks = (g.out_len + 31) / 32;
  if (want > max_chunks) want = max_chunks;
  if (want <= 1) {
    g.block = g.out_len;
    parakeet_gemv_chunk_fn(&g, 0);
    return;
  }
  /* Use 4x dynamic work-stealing chunks (aligned to 32 elements = 128B f32 / 256B f64)
     to avoid cache-line false sharing AND prevent P/E-core or preemption tail stragglers. */
  int64_t target_chunks = want * 4;
  if (target_chunks > max_chunks) target_chunks = max_chunks;
  int64_t blk = (((g.out_len + target_chunks - 1) / target_chunks) + 31) & ~INT64_C(31);
  if (blk < 32) blk = 32;
  g.block = blk;
  int64_t nchunks = (g.out_len + blk - 1) / blk;
  ((parakeet_parfor_fn)rt->parfor)(parakeet_gemv_chunk_fn, &g, nchunks, want);
}

/* Share compiled GEMM dispatch with the caller via a hidden symbol. */
#if defined(PARAKEET_POOL_GEMM) || defined(PARAKEET_GEMM_UNIT)
__attribute__((visibility("hidden")))
#else
PARAKEET_OUTLINE
#endif
int64_t parakeet_gemm(parakeet_call* rt, int64_t dbl, parakeet_buf* c, int64_t c_off, parakeet_buf* a, int64_t a_off,
                           int64_t lda, int64_t ta, parakeet_buf* b, int64_t b_off, int64_t ldb, int64_t tb,
                           int64_t m, int64_t n, int64_t k)
{
  parakeet_ensure_zero(c); parakeet_ensure_zero(a); parakeet_ensure_zero(b);
  int64_t item = dbl ? 8 : 4;
  int64_t a_cols = ta ? m : k, b_cols = tb ? k : n;
  void* fn = rt->gemm[dbl ? 1 : 0];
  char* cp = (char*)c->data + c_off * item;
  if (m <= 0 || n <= 0) return 1;
  if (k <= 0) { memset(cp, 0, (size_t)(m * n * item)); return 1; }
  if (lda < a_cols) lda = a_cols;
  if (ldb < b_cols) ldb = b_cols;
  const char* ap = (const char*)a->data + a_off * item;
  const char* bp = (const char*)b->data + b_off * item;
  double flops = (double)m * (double)n * (double)k;
  /* Matrix-vector products (n == 1 or m == 1) with a unit-stride vector operand:
     use the parallel SIMD GEMV kernel directly instead of cblas_sgemm/dgemm(N=1/M=1). */
  if (c != a && c != b &&
      ((n == 1 && (tb || ldb == 1)) || (m == 1 && (!ta || lda == 1)))) {
    parakeet_gemv_dispatch(rt, dbl, cp, ap, lda, ta, bp, ldb, tb, m, n, k);
    return 1;
  }
  /* Tiny GEMMs (e.g. 3x3 cell transforms or small coordinate projections):
     run the compiled register-blocked micro-kernel inline without BLAS
     dispatch or thread-pool lock overhead. */
  if (cp != ap && cp != bp && flops <= 16384.0 &&
      ((m <= 64 && n <= 64 && k <= 64) || n <= 4 || k <= 4 || m <= 4)) {
    return parakeet_micro_gemm_acc(rt, dbl, c, c_off, n, 0, a, a_off, lda, ta, b, b_off, ldb, tb, m, n, k);
  }
  int64_t* ctrl = (int64_t*)rt->blas_ctrl;
  if (ctrl && ctrl[0] && ctrl[1] && rt->nthreads > 1 && rt->parfor) {
    /* For a standalone product, use an existing pool of the requested size.
       Keep the process-wide thread setting stable for the entire call. An
       active worker scope always takes the single-thread panel path below. */
    volatile int32_t* lk = (volatile int32_t*)&ctrl[2];
    if (parakeet_atomic_cas(lk, 0, 1)) {
      if (ctrl[3] == 0 && ((parakeet_blas_get_nt_fn)(intptr_t)ctrl[0])() == rt->nthreads) {
        parakeet_gemm_call(fn, rt->blas, dbl, cp, n, ap, lda, ta, bp, ldb, tb, m, n, k);
        parakeet_atomic_cas(lk, 1, 0);
        return 1;
      }
      parakeet_atomic_cas(lk, 1, 0);
    }
    /* Drive single-threaded BLAS microkernels from Parakeet's own thread pool to eliminate
       OpenBLAS/OpenMP pool thrashing and oversubscription on small/medium GEMMs. */
    parakeet_blas_single_thread_enter(rt);
    double unit = (n == 1 || m == 1) ? (dbl ? 65536.0 : 131072.0) : (dbl ? 250000.0 : 500000.0);
    int64_t want = (flops < unit * 2.0) ? 1 : (int64_t)(flops / unit);
    if (want > rt->nthreads) want = rt->nthreads;
    int64_t best_tm = 1, best_tn = 1;
    if (want > 1) {
      int64_t max_tm = m >= 16 ? (m / 16) : 1;
      int64_t max_tn = n >= 16 ? (n / 16) : 1;
      if (m >= want * 32) {
        best_tm = want;
        best_tn = 1;
      } else if (n >= want * 64 && m < 32) {
        best_tm = 1;
        best_tn = want <= max_tn ? want : max_tn;
      } else if (max_tm * max_tn > 1) {
        int64_t best_tiles = 1;
        int64_t best_perim = m + n + 1;
        for (int64_t tm = 1; tm <= want && tm <= max_tm; ++tm) {
          int64_t tn = want / tm;
          if (tn < 1) tn = 1;
          if (tn > max_tn) tn = max_tn;
          int64_t tiles = tm * tn;
          int64_t perim = (m + tm - 1) / tm + (n + tn - 1) / tn;
          if (tiles > best_tiles || (tiles == best_tiles && perim < best_perim)) {
            best_tiles = tiles;
            best_tm = tm;
            best_tn = tn;
            best_perim = perim;
          }
        }
      }
    }
    int64_t mb = (m + best_tm - 1) / best_tm;
    int64_t nb = best_tn > 1 ? ((((n + best_tn - 1) / best_tn) + 15) & ~INT64_C(15)) : n;
    if (nb < 16 && best_tn > 1) nb = 16;
    int64_t tm = (m + mb - 1) / mb;
    int64_t tn = (n + nb - 1) / nb;
    if (tm * tn > 1) {
      parakeet_gemm_ctx g;
      g.fn = fn; g.blas_flags = rt->blas; g.dbl = dbl; g.item = item;
      g.cp = cp; g.ap = ap; g.bp = bp;
      g.lda = lda; g.ta = ta; g.ldb = ldb; g.tb = tb;
      g.m = m; g.n = n; g.k = k;
      g.tm = tm; g.tn = tn; g.mb = mb; g.nb = nb;
      ((parakeet_parfor_fn)rt->parfor)(parakeet_gemm_tile_fn, &g, tm * tn, want);
    } else {
      parakeet_gemm_call(fn, rt->blas, dbl, cp, n, ap, lda, ta, bp, ldb, tb, m, n, k);
    }
    parakeet_blas_single_thread_exit(rt);
    return 1;
  }
  parakeet_gemm_call(fn, rt->blas, dbl, cp, n, ap, lda, ta, bp, ldb, tb, m, n, k);
  return 1;
}

/* Pure compiled register-blocked micro-GEMM fallback for C = op(A) op(B) + beta * C.
   Used when BLAS is disabled (blas=False) or unavailable inside tiled CPU kernels. */
#define PARAKEET_DEF_MICRO_GEMM(T, SFX) \
static void parakeet_micro_gemm_##SFX( \
    T* c, int64_t ldc, int64_t beta_one, \
    const T* a, int64_t lda, int64_t ta, \
    const T* b, int64_t ldb, int64_t tb, \
    int64_t m, int64_t n, int64_t k) { \
  if (!beta_one) { \
    for (int64_t i = 0; i < m; i++) { \
      T* ci = c + i * ldc; \
      for (int64_t j = 0; j < n; j++) ci[j] = (T)0; \
    } \
  } \
  if (ta == 0 && tb == 1) { \
    /* C[i, j] += dot(A[i, :], B[j, :]) : 4x4 register-blocked dot micro-kernel */ \
    int64_t i = 0; \
    for (; i + 4 <= m; i += 4) { \
      const T* a0 = a + (i + 0) * lda; \
      const T* a1 = a + (i + 1) * lda; \
      const T* a2 = a + (i + 2) * lda; \
      const T* a3 = a + (i + 3) * lda; \
      int64_t j = 0; \
      for (; j + 4 <= n; j += 4) { \
        const T* b0 = b + (j + 0) * ldb; \
        const T* b1 = b + (j + 1) * ldb; \
        const T* b2 = b + (j + 2) * ldb; \
        const T* b3 = b + (j + 3) * ldb; \
        T s00 = 0, s01 = 0, s02 = 0, s03 = 0; \
        T s10 = 0, s11 = 0, s12 = 0, s13 = 0; \
        T s20 = 0, s21 = 0, s22 = 0, s23 = 0; \
        T s30 = 0, s31 = 0, s32 = 0, s33 = 0; \
        for (int64_t p = 0; p < k; p++) { \
          T av0 = a0[p], av1 = a1[p], av2 = a2[p], av3 = a3[p]; \
          T bv0 = b0[p], bv1 = b1[p], bv2 = b2[p], bv3 = b3[p]; \
          s00 += av0 * bv0; s01 += av0 * bv1; s02 += av0 * bv2; s03 += av0 * bv3; \
          s10 += av1 * bv0; s11 += av1 * bv1; s12 += av1 * bv2; s13 += av1 * bv3; \
          s20 += av2 * bv0; s21 += av2 * bv1; s22 += av2 * bv2; s23 += av2 * bv3; \
          s30 += av3 * bv0; s31 += av3 * bv1; s32 += av3 * bv2; s33 += av3 * bv3; \
        } \
        c[(i + 0) * ldc + j + 0] += s00; c[(i + 0) * ldc + j + 1] += s01; \
        c[(i + 0) * ldc + j + 2] += s02; c[(i + 0) * ldc + j + 3] += s03; \
        c[(i + 1) * ldc + j + 0] += s10; c[(i + 1) * ldc + j + 1] += s11; \
        c[(i + 1) * ldc + j + 2] += s12; c[(i + 1) * ldc + j + 3] += s13; \
        c[(i + 2) * ldc + j + 0] += s20; c[(i + 2) * ldc + j + 1] += s21; \
        c[(i + 2) * ldc + j + 2] += s22; c[(i + 2) * ldc + j + 3] += s23; \
        c[(i + 3) * ldc + j + 0] += s30; c[(i + 3) * ldc + j + 1] += s31; \
        c[(i + 3) * ldc + j + 2] += s32; c[(i + 3) * ldc + j + 3] += s33; \
      } \
      for (; j < n; j++) { \
        const T* bj = b + j * ldb; \
        T s0 = 0, s1 = 0, s2 = 0, s3 = 0; \
        for (int64_t p = 0; p < k; p++) { \
          T bv = bj[p]; s0 += a0[p] * bv; s1 += a1[p] * bv; s2 += a2[p] * bv; s3 += a3[p] * bv; \
        } \
        c[(i + 0) * ldc + j] += s0; c[(i + 1) * ldc + j] += s1; \
        c[(i + 2) * ldc + j] += s2; c[(i + 3) * ldc + j] += s3; \
      } \
    } \
    for (; i < m; i++) { \
      const T* ai = a + i * lda; \
      for (int64_t j = 0; j < n; j++) { \
        const T* bj = b + j * ldb; \
        T s = 0; \
        for (int64_t p = 0; p < k; p++) s += ai[p] * bj[p]; \
        c[i * ldc + j] += s; \
      } \
    } \
  } else if (ta == 0 && tb == 0) { \
    /* C[i, j] += sum_p A[i, p] * B[p, j] : 4-row stride-1 SIMD streaming */ \
    int64_t i = 0; \
    for (; i + 4 <= m; i += 4) { \
      T* c0 = c + (i + 0) * ldc; T* c1 = c + (i + 1) * ldc; \
      T* c2 = c + (i + 2) * ldc; T* c3 = c + (i + 3) * ldc; \
      const T* a0 = a + (i + 0) * lda; const T* a1 = a + (i + 1) * lda; \
      const T* a2 = a + (i + 2) * lda; const T* a3 = a + (i + 3) * lda; \
      for (int64_t p = 0; p < k; p++) { \
        T av0 = a0[p], av1 = a1[p], av2 = a2[p], av3 = a3[p]; \
        const T* bp = b + p * ldb; \
        for (int64_t j = 0; j < n; j++) { \
          T bv = bp[j]; \
          c0[j] += av0 * bv; c1[j] += av1 * bv; c2[j] += av2 * bv; c3[j] += av3 * bv; \
        } \
      } \
    } \
    for (; i < m; i++) { \
      T* ci = c + i * ldc; \
      const T* ai = a + i * lda; \
      for (int64_t p = 0; p < k; p++) { \
        T av = ai[p]; \
        const T* bp = b + p * ldb; \
        for (int64_t j = 0; j < n; j++) ci[j] += av * bp[j]; \
      } \
    } \
  } else if (ta == 1 && tb == 0) { \
    /* C[i, j] += sum_p A[p, i] * B[p, j] : 4-row stride-1 SIMD streaming */ \
    int64_t i = 0; \
    for (; i + 4 <= m; i += 4) { \
      T* c0 = c + (i + 0) * ldc; T* c1 = c + (i + 1) * ldc; \
      T* c2 = c + (i + 2) * ldc; T* c3 = c + (i + 3) * ldc; \
      for (int64_t p = 0; p < k; p++) { \
        const T* ap = a + p * lda + i; \
        T av0 = ap[0], av1 = ap[1], av2 = ap[2], av3 = ap[3]; \
        const T* bp = b + p * ldb; \
        for (int64_t j = 0; j < n; j++) { \
          T bv = bp[j]; \
          c0[j] += av0 * bv; c1[j] += av1 * bv; c2[j] += av2 * bv; c3[j] += av3 * bv; \
        } \
      } \
    } \
    for (; i < m; i++) { \
      T* ci = c + i * ldc; \
      for (int64_t p = 0; p < k; p++) { \
        T av = a[p * lda + i]; \
        const T* bp = b + p * ldb; \
        for (int64_t j = 0; j < n; j++) ci[j] += av * bp[j]; \
      } \
    } \
  } else { \
    for (int64_t i = 0; i < m; i++) { \
      for (int64_t j = 0; j < n; j++) { \
        T s = 0; \
        for (int64_t p = 0; p < k; p++) s += a[p * lda + i] * b[j * ldb + p]; \
        c[i * ldc + j] += s; \
      } \
    } \
  } \
}

PARAKEET_DEF_MICRO_GEMM(float, f32)
PARAKEET_DEF_MICRO_GEMM(double, f64)

#if defined(PARAKEET_POOL_GEMM) || defined(PARAKEET_GEMM_UNIT)
__attribute__((visibility("hidden")))
#else
PARAKEET_OUTLINE
#endif
int64_t parakeet_micro_gemm_acc(parakeet_call* rt, int64_t dbl, parakeet_buf* c, int64_t c_off, int64_t ldc, int64_t beta_one,
                                           parakeet_buf* a, int64_t a_off, int64_t lda, int64_t ta,
                                           parakeet_buf* b, int64_t b_off, int64_t ldb, int64_t tb,
                                           int64_t m, int64_t n, int64_t k) {
  (void)rt;
  if (PARAKEET_UNLIKELY(c->flags & PARAKEET_LAZY_ZERO)) parakeet_ensure_zero(c);
  if (PARAKEET_UNLIKELY(a->flags & PARAKEET_LAZY_ZERO)) parakeet_ensure_zero(a);
  if (PARAKEET_UNLIKELY(b->flags & PARAKEET_LAZY_ZERO)) parakeet_ensure_zero(b);
  int64_t item = dbl ? 8 : 4;
  int64_t a_cols = ta ? m : k, b_cols = tb ? k : n;
  char* cp = (char*)c->data + c_off * item;
  if (m <= 0 || n <= 0) return 1;
  if (ldc < n) ldc = n;
  if (k <= 0) {
    if (!beta_one) {
      if (ldc == n) {
        memset(cp, 0, (size_t)(m * n * item));
      } else {
        for (int64_t r = 0; r < m; r++) memset(cp + r * ldc * item, 0, (size_t)(n * item));
      }
    }
    return 1;
  }
  if (lda < a_cols) lda = a_cols;
  if (ldb < b_cols) ldb = b_cols;
  if (dbl) {
    parakeet_micro_gemm_f64((double*)cp, ldc, beta_one, (const double*)a->data + a_off, lda, ta,
                            (const double*)b->data + b_off, ldb, tb, m, n, k);
  } else {
    parakeet_micro_gemm_f32((float*)cp, ldc, beta_one, (const float*)a->data + a_off, lda, ta,
                            (const float*)b->data + b_off, ldb, tb, m, n, k);
  }
  return 1;
}

/* C = op(A) op(B) + (beta_one ? 1 : 0) * C, with explicit leading dimension ldc.
   Safe to call concurrently from worker threads once captured buffers are
   zero-materialized before parakeet_parallel_for. */
#if defined(PARAKEET_POOL_GEMM) || defined(PARAKEET_GEMM_UNIT)
__attribute__((visibility("hidden")))
#else
PARAKEET_OUTLINE
#endif
int64_t parakeet_gemm_acc(parakeet_call* rt, int64_t dbl, parakeet_buf* c, int64_t c_off, int64_t ldc, int64_t beta_one,
                                     parakeet_buf* a, int64_t a_off, int64_t lda, int64_t ta,
                                     parakeet_buf* b, int64_t b_off, int64_t ldb, int64_t tb,
                                     int64_t m, int64_t n, int64_t k) {
  if (!rt->blas || !rt->gemm[dbl ? 1 : 0] ||
      (m > 0 && n > 0 && k > 0 && m <= 64 && n <= 64 && k <= 64 && m * n * k < INT64_C(8192))) {
    return parakeet_micro_gemm_acc(rt, dbl, c, c_off, ldc, beta_one, a, a_off, lda, ta, b, b_off, ldb, tb, m, n, k);
  }
  if (PARAKEET_UNLIKELY(c->flags & PARAKEET_LAZY_ZERO)) parakeet_ensure_zero(c);
  if (PARAKEET_UNLIKELY(a->flags & PARAKEET_LAZY_ZERO)) parakeet_ensure_zero(a);
  if (PARAKEET_UNLIKELY(b->flags & PARAKEET_LAZY_ZERO)) parakeet_ensure_zero(b);
  int64_t item = dbl ? 8 : 4;
  int64_t a_cols = ta ? m : k, b_cols = tb ? k : n;
  void* fn = rt->gemm[dbl ? 1 : 0];
  char* cp = (char*)c->data + c_off * item;
  if (m <= 0 || n <= 0) return 1;
  if (ldc < n) ldc = n;
  if (k <= 0) {
    if (!beta_one) {
      if (ldc == n) {
        memset(cp, 0, (size_t)(m * n * item));
      } else {
        for (int64_t r = 0; r < m; r++) memset(cp + r * ldc * item, 0, (size_t)(n * item));
      }
    }
    return 1;
  }
  if (lda < a_cols) lda = a_cols;
  if (ldb < b_cols) ldb = b_cols;
  if (dbl) {
    const double* ap = (const double*)a->data + a_off; const double* bp = (const double*)b->data + b_off;
    double beta = beta_one ? 1.0 : 0.0;
    if (rt->blas & 2) ((parakeet_dgemm64)fn)(101, ta ? 112 : 111, tb ? 112 : 111, m, n, k, 1.0, ap, lda, bp, ldb, beta, (double*)cp, ldc);
    else ((parakeet_dgemm32)fn)(101, ta ? 112 : 111, tb ? 112 : 111, (int)m, (int)n, (int)k, 1.0, ap, (int)lda, bp, (int)ldb, beta, (double*)cp, (int)ldc);
  } else {
    const float* ap = (const float*)a->data + a_off; const float* bp = (const float*)b->data + b_off;
    float beta = beta_one ? 1.0f : 0.0f;
    if (rt->blas & 2) ((parakeet_sgemm64)fn)(101, ta ? 112 : 111, tb ? 112 : 111, m, n, k, 1.0f, ap, lda, bp, ldb, beta, (float*)cp, ldc);
    else ((parakeet_sgemm32)fn)(101, ta ? 112 : 111, tb ? 112 : 111, (int)m, (int)n, (int)k, 1.0f, ap, (int)lda, bp, (int)ldb, beta, (float*)cp, (int)ldc);
  }
  return 1;
}
#endif

/* Return 1 iff every element of the (m x n) matrix slice in b is finite (no NaN or +/-inf). */
#if defined(PARAKEET_WORKER_UNIT)
__attribute__((visibility("hidden"))) int64_t parakeet_mat_all_finite(parakeet_call* rt, int64_t dbl, parakeet_buf* b, int64_t off, int64_t ld,
                                           int64_t trans, int64_t m, int64_t n);
#else
#if defined(PARAKEET_ENTRY_UNIT)
__attribute__((visibility("hidden")))
#else
PARAKEET_OUTLINE
#endif
int64_t parakeet_mat_all_finite(parakeet_call* rt, int64_t dbl, parakeet_buf* b, int64_t off, int64_t ld,
                                           int64_t trans, int64_t m, int64_t n) {
  (void)rt;
  int64_t rows = trans ? n : m, cols = trans ? m : n;
  if (rows <= 0 || cols <= 0) return 1;
  if (ld < cols) ld = cols;
  if (PARAKEET_UNLIKELY(b && (b->flags & PARAKEET_LAZY_ZERO))) return 1;
  if (dbl) {
    const double* p = (const double*)b->data + off;
    uint64_t bad = 0;
    if (ld == cols) {
      int64_t total = rows * cols;
      for (int64_t i = 0; i < total; i++) {
        uint64_t u;
        memcpy(&u, &p[i], sizeof(u));
        bad |= (uint64_t)((u & UINT64_C(0x7ff0000000000000)) == UINT64_C(0x7ff0000000000000));
      }
    } else {
      for (int64_t r = 0; r < rows; r++) {
        const double* rp = p + r * ld;
        for (int64_t c = 0; c < cols; c++) {
          uint64_t u;
          memcpy(&u, &rp[c], sizeof(u));
          bad |= (uint64_t)((u & UINT64_C(0x7ff0000000000000)) == UINT64_C(0x7ff0000000000000));
        }
      }
    }
    return bad == 0 ? 1 : 0;
  } else {
    const float* p = (const float*)b->data + off;
    uint32_t bad = 0;
    if (ld == cols) {
      int64_t total = rows * cols;
      for (int64_t i = 0; i < total; i++) {
        uint32_t u;
        memcpy(&u, &p[i], sizeof(u));
        bad |= (uint32_t)((u & 0x7f800000u) == 0x7f800000u);
      }
    } else {
      for (int64_t r = 0; r < rows; r++) {
        const float* rp = p + r * ld;
        for (int64_t c = 0; c < cols; c++) {
          uint32_t u;
          memcpy(&u, &rp[c], sizeof(u));
          bad |= (uint32_t)((u & 0x7f800000u) == 0x7f800000u);
        }
      }
    }
    return bad == 0 ? 1 : 0;
  }
}
#endif

PARAKEET_INLINE int64_t parakeet_num_threads(parakeet_call* rt) { return rt->nthreads > 1 && rt->parfor ? rt->nthreads : 1; }

/* A loop goes to the device when the work in it is worth the launch: its
   size times the inner iterations each element is estimated to need. */
PARAKEET_INLINE int64_t parakeet_device_min(parakeet_call* rt, int64_t work) {
  /* ...and when the loop is wide enough: a device runs one slow thread per
     element, so a few dozen elements cannot use it however heavy each is. */
  if (rt->gpu_min <= 0) return 0;
  int64_t width = rt->gpu_min < 1024 ? rt->gpu_min : 1024;
  int64_t need;
  if (work < 1) work = 1;
  need = work >= rt->gpu_min ? 1 : (rt->gpu_min + work - 1) / work;
  return need > width ? need : width;
}

PARAKEET_INLINE int64_t parakeet_device_min_coop(parakeet_call* rt, int64_t work) {
  /* Cooperative GPU plans (shared_tile, monoidal_tile, warp_reduce,
     column_reduce, block_resident, chained_scan) parallelize across inner
     tile/reduction/lane dimensions too, so total work >= gpu_min suffices
     without the 1-thread-per-outer-element width floor. */
  if (rt->gpu_min <= 0) return 0;
  if (work < 1) work = 1;
  return work >= rt->gpu_min ? 1 : (rt->gpu_min + work - 1) / work;
}

/* ---- hooks supplied by the Python side on every call --------------------- */

typedef int32_t (*parakeet_device_fn)(int32_t kernel, void* ctx, int64_t total, int64_t nchunks);

/* Arrays stay on the device between the loops of one call.  Before host code
   reads or writes array memory it brings the host copies up to date; before
   it frees a buffer it tells the device to drop its copy. */
#if defined(PARAKEET_WORKER_UNIT)
PARAKEET_SUPPORT_FN void parakeet_dev_flush(parakeet_call* rt);
PARAKEET_SUPPORT_FN void parakeet_dev_forget(parakeet_call* rt, parakeet_buf* b);
PARAKEET_SUPPORT_FN void parakeet_dev_release(parakeet_call* rt, parakeet_buf** pb);
PARAKEET_SUPPORT_FN void parakeet_release_n(parakeet_buf*** pbs, int n);
PARAKEET_SUPPORT_FN void parakeet_dev_release_n(parakeet_call* rt, parakeet_buf*** pbs, int n);
PARAKEET_SUPPORT_FN void parakeet_dev_submit(parakeet_call* rt);
PARAKEET_SUPPORT_FN void parakeet_dev_sync_buf(parakeet_call* rt, parakeet_buf* b, int write);
PARAKEET_SUPPORT_FN int parakeet_dev_read_elem(parakeet_call* rt, parakeet_buf* b, int64_t byte_off, void* dst, int64_t nbytes);
#else
typedef struct {
  void* buf_data;
  int64_t byte_off;
  void* dst;
  int64_t nbytes;
} parakeet_read_elem_req;

PARAKEET_SUPPORT_FN void parakeet_dev_flush(parakeet_call* rt) {
  rt->dev_live = 0;
  if (rt->device && ((parakeet_device_fn)rt->device)(-1, rt, 0, 0) != 0) {
    if (!rt->err_code) { rt->err_id = -2; rt->err_code = 1; }
  }
}
PARAKEET_SUPPORT_FN void parakeet_dev_forget(parakeet_call* rt, parakeet_buf* b) {
  if (b && b->refcount == 1 && !(b->flags & PARAKEET_EXTERNAL) && rt->device) ((parakeet_device_fn)rt->device)(-2, b->data, 0, 0);
}
PARAKEET_SUPPORT_FN void parakeet_dev_release(parakeet_call* rt, parakeet_buf** pb) {
  parakeet_buf* b = *pb;
  if (b) {
    if (PARAKEET_UNLIKELY(rt->dev_live)) parakeet_dev_forget(rt, b);
    *pb = NULL;
    parakeet_drop(b);
  }
}
PARAKEET_SUPPORT_FN void parakeet_release_n(parakeet_buf*** pbs, int n) {
  for (int i = 0; i < n; ++i) parakeet_release(pbs[i]);
}
PARAKEET_SUPPORT_FN void parakeet_dev_release_n(parakeet_call* rt, parakeet_buf*** pbs, int n) {
  for (int i = 0; i < n; ++i) parakeet_dev_release(rt, pbs[i]);
}
PARAKEET_SUPPORT_FN void parakeet_dev_submit(parakeet_call* rt) {
  if (rt->device) ((parakeet_device_fn)rt->device)(-7, NULL, 0, 0);
}
PARAKEET_SUPPORT_FN void parakeet_dev_sync_buf(parakeet_call* rt, parakeet_buf* b, int write) {
  if (b && b->data && b->nbytes > 0 && rt->device) {
    if (((parakeet_device_fn)rt->device)(write ? -4 : -3, b->data, b->nbytes, 0) != 0) {
      if (!rt->err_code) { rt->err_id = -2; rt->err_code = 1; }
    }
  }
}
PARAKEET_SUPPORT_FN int parakeet_dev_read_elem(parakeet_call* rt, parakeet_buf* b, int64_t byte_off, void* dst, int64_t nbytes) {
  if (PARAKEET_UNLIKELY(!b || !b->data || byte_off < 0 || nbytes <= 0 || byte_off + nbytes > b->nbytes)) return 1;
  if (PARAKEET_UNLIKELY(rt->dev_live || (b->flags & PARAKEET_DEV_ONLY))) {
    if (rt->device) {
      parakeet_read_elem_req req = { b->data, byte_off, dst, nbytes };
      if (((parakeet_device_fn)rt->device)(-11, &req, byte_off, nbytes) == 0) return 0;
    }
    return 1;
  }
  if (PARAKEET_UNLIKELY(b->flags & PARAKEET_LAZY_ZERO)) {
    memset(dst, 0, (size_t)nbytes);
    return 0;
  }
  memcpy(dst, (const char*)b->data + byte_off, (size_t)nbytes);
  return 0;
}
#endif
#define PARAKEET_DEV_SYNC(rt) do { if (PARAKEET_UNLIKELY((rt)->dev_live)) parakeet_dev_flush(rt); } while (0)
#define PARAKEET_DEV_SYNC_READ(rt, b) do { if (PARAKEET_UNLIKELY((b) && ((b)->flags & PARAKEET_DEV_ONLY))) parakeet_ensure_host(rt, b); if (PARAKEET_UNLIKELY((rt)->dev_live)) parakeet_dev_sync_buf(rt, b, 0); if (PARAKEET_UNLIKELY((b) && ((b)->flags & PARAKEET_LAZY_ZERO))) parakeet_ensure_zero(b); } while (0)
#define PARAKEET_DEV_SYNC_WRITE(rt, b) do { if (PARAKEET_UNLIKELY((b) && ((b)->flags & PARAKEET_DEV_ONLY))) parakeet_ensure_host(rt, b); if (PARAKEET_UNLIKELY((rt)->dev_live)) parakeet_dev_sync_buf(rt, b, 1); if (PARAKEET_UNLIKELY((b) && ((b)->flags & PARAKEET_LAZY_ZERO))) parakeet_ensure_zero(b); } while (0)

/* ---- stable parallel 8-bit LSD radix argsort (CPU + GPU -8 hook) --------- */

typedef struct parakeet_argsort_dev_req {
  parakeet_buf* data_b;
  parakeet_buf* out_b;
  int64_t data_off;
  int64_t data_stride;
  int64_t out_off;
} parakeet_argsort_dev_req;

#if defined(PARAKEET_WORKER_UNIT)
__attribute__((visibility("hidden"))) int64_t parakeet_argsort(parakeet_call* rt, int64_t dtype, int64_t n, parakeet_buf* data_b, int64_t data_off,
                              int64_t data_stride, parakeet_buf* out_b, int64_t out_off);
#else
/* dtype tag: 0=bool, 1=i8, 2=u8, 3=i16, 4=u16, 5=i32, 6=u32, 7=i64, 8=u64, 9=f32, 10=f64, 11=f16, 12=bf16 */
PARAKEET_INLINE uint64_t parakeet_radix_key(const void* base, int64_t idx, int64_t dtype) {
  switch (dtype) {
    case 0: return (uint64_t)((const uint8_t*)base)[idx] ? 1u : 0u;
    case 1: return (uint64_t)((uint8_t)(((const uint8_t*)base)[idx] ^ 0x80u));
    case 2: return (uint64_t)((const uint8_t*)base)[idx];
    case 3: return (uint64_t)((uint16_t)(((const uint16_t*)base)[idx] ^ 0x8000u));
    case 4: return (uint64_t)((const uint16_t*)base)[idx];
    case 5: return (uint64_t)(((const uint32_t*)base)[idx] ^ 0x80000000u);
    case 6: return (uint64_t)((const uint32_t*)base)[idx];
    case 7: return ((const uint64_t*)base)[idx] ^ UINT64_C(0x8000000000000000);
    case 8: return ((const uint64_t*)base)[idx];
    case 9: {
      uint32_t u = ((const uint32_t*)base)[idx];
      if (u == 0x80000000u) u = 0u;
      if ((u & 0x7fffffffu) > 0x7f800000u) return UINT64_C(0xffffffff);
      return (uint64_t)(u ^ ((u & 0x80000000u) ? 0xffffffffu : 0x80000000u));
    }
    case 11: {
      uint16_t u = ((const uint16_t*)base)[idx];
      if (u == 0x8000u) u = 0u;
      if ((u & 0x7fffu) > 0x7c00u) return UINT64_C(0xffff);
      return (uint64_t)(uint16_t)(u ^ ((u & 0x8000u) ? 0xffffu : 0x8000u));
    }
    case 12: {
      uint16_t u = ((const uint16_t*)base)[idx];
      if (u == 0x8000u) u = 0u;
      if ((u & 0x7fffu) > 0x7f80u) return UINT64_C(0xffff);
      return (uint64_t)(uint16_t)(u ^ ((u & 0x8000u) ? 0xffffu : 0x8000u));
    }
    default: {
      uint64_t u = ((const uint64_t*)base)[idx];
      if (u == UINT64_C(0x8000000000000000)) u = 0u;
      if ((u & UINT64_C(0x7fffffffffffffff)) > UINT64_C(0x7ff0000000000000)) return UINT64_C(0xffffffffffffffff);
      return u ^ ((u & UINT64_C(0x8000000000000000)) ? UINT64_C(0xffffffffffffffff) : UINT64_C(0x8000000000000000));
    }
  }
}

PARAKEET_INLINE int parakeet_radix_bytes(int64_t dtype) {
  if (dtype <= 2) return 1;
  if (dtype <= 4 || dtype == 11 || dtype == 12) return 2;
  if (dtype <= 6 || dtype == 9) return 4;
  return 8;
}

typedef struct parakeet_radix_init_ctx {
  const char* base;
  int64_t data_stride;
  int64_t dtype;
  uint64_t* keys_out;
  uint64_t ref;
  uint64_t* chunk_diffs;
  int64_t n;
  int64_t nchunks;
} parakeet_radix_init_ctx;

static void parakeet_radix_init_fn(void* raw, int64_t c) {
  parakeet_radix_init_ctx* ctx = (parakeet_radix_init_ctx*)raw;
  int64_t size = (ctx->n + ctx->nchunks - 1) / ctx->nchunks;
  int64_t st = c * size, sp = st + size;
  if (sp > ctx->n) sp = ctx->n;
  uint64_t ref = ctx->ref;
  uint64_t diff = 0;
  const char* base = ctx->base;
  int64_t stride = ctx->data_stride;
  int64_t dtype = ctx->dtype;
  uint64_t* out = ctx->keys_out;
  if (stride == 1) {
    if (dtype == 8) {
      const uint64_t* src = (const uint64_t*)base;
      for (int64_t i = st; i < sp; i++) { uint64_t k = src[i]; out[i] = k; diff |= (k ^ ref); }
    } else if (dtype == 7) {
      const uint64_t* src = (const uint64_t*)base;
      for (int64_t i = st; i < sp; i++) { uint64_t k = src[i] ^ UINT64_C(0x8000000000000000); out[i] = k; diff |= (k ^ ref); }
    } else if (dtype == 6) {
      const uint32_t* src = (const uint32_t*)base;
      for (int64_t i = st; i < sp; i++) { uint64_t k = (uint64_t)src[i]; out[i] = k; diff |= (k ^ ref); }
    } else if (dtype == 5) {
      const uint32_t* src = (const uint32_t*)base;
      for (int64_t i = st; i < sp; i++) { uint64_t k = (uint64_t)(src[i] ^ 0x80000000u); out[i] = k; diff |= (k ^ ref); }
    } else {
      for (int64_t i = st; i < sp; i++) { uint64_t k = parakeet_radix_key(base, i, dtype); out[i] = k; diff |= (k ^ ref); }
    }
  } else {
    for (int64_t i = st; i < sp; i++) {
      uint64_t k = parakeet_radix_key(base, i * stride, dtype);
      out[i] = k;
      diff |= (k ^ ref);
    }
  }
  ctx->chunk_diffs[c] = diff;
}

typedef struct parakeet_radix_iota_ctx {
  int64_t* out;
  int64_t n;
  int64_t nchunks;
} parakeet_radix_iota_ctx;

static void parakeet_radix_iota_fn(void* raw, int64_t c) {
  parakeet_radix_iota_ctx* ctx = (parakeet_radix_iota_ctx*)raw;
  int64_t size = (ctx->n + ctx->nchunks - 1) / ctx->nchunks;
  int64_t st = c * size, sp = st + size;
  if (sp > ctx->n) sp = ctx->n;
  int64_t* out = ctx->out;
  for (int64_t i = st; i < sp; i++) out[i] = i;
}

typedef struct parakeet_radix_ctx {
  const uint64_t* keys_in;
  uint64_t* keys_out;
  const int64_t* idx_in;
  int64_t* idx_out;
  int64_t* hists;
  int64_t n;
  int64_t nchunks;
  int shift;
  int is_first;
  int is_last;
} parakeet_radix_ctx;

static void parakeet_radix_hist_fn(void* raw, int64_t c) {
  parakeet_radix_ctx* ctx = (parakeet_radix_ctx*)raw;
  int64_t size = (ctx->n + ctx->nchunks - 1) / ctx->nchunks;
  int64_t st = c * size, sp = st + size;
  if (sp > ctx->n) sp = ctx->n;
  int64_t* h = ctx->hists + c * 256;
  memset(h, 0, 256 * sizeof(int64_t));
  int sh = ctx->shift;
  const uint64_t* kin = ctx->keys_in;
  for (int64_t i = st; i < sp; i++) h[(kin[i] >> sh) & 255u]++;
}

static void parakeet_radix_scatter_fn(void* raw, int64_t c) {
  parakeet_radix_ctx* ctx = (parakeet_radix_ctx*)raw;
  int64_t size = (ctx->n + ctx->nchunks - 1) / ctx->nchunks;
  int64_t st = c * size, sp = st + size;
  if (sp > ctx->n) sp = ctx->n;
  int64_t* h = ctx->hists + c * 256;
  int sh = ctx->shift;
  const uint64_t* kin = ctx->keys_in;
  int64_t* iout = ctx->idx_out;
  if (ctx->is_first && ctx->is_last) {
    for (int64_t i = st; i < sp; i++) {
      int64_t pos = h[(kin[i] >> sh) & 255u]++;
      iout[pos] = i;
    }
  } else if (ctx->is_first) {
    uint64_t* kout = ctx->keys_out;
    for (int64_t i = st; i < sp; i++) {
      uint64_t k = kin[i];
      int64_t pos = h[(k >> sh) & 255u]++;
      kout[pos] = k;
      iout[pos] = i;
    }
  } else if (ctx->is_last) {
    const int64_t* iin = ctx->idx_in;
    for (int64_t i = st; i < sp; i++) {
      int64_t pos = h[(kin[i] >> sh) & 255u]++;
      iout[pos] = iin[i];
    }
  } else {
    uint64_t* kout = ctx->keys_out;
    const int64_t* iin = ctx->idx_in;
    for (int64_t i = st; i < sp; i++) {
      uint64_t k = kin[i];
      int64_t pos = h[(k >> sh) & 255u]++;
      kout[pos] = k;
      iout[pos] = iin[i];
    }
  }
}

#if defined(PARAKEET_ENTRY_UNIT)
__attribute__((visibility("hidden")))
#else
PARAKEET_OUTLINE
#endif
int64_t parakeet_argsort(parakeet_call* rt, int64_t dtype, int64_t n, parakeet_buf* data_b, int64_t data_off,
                              int64_t data_stride, parakeet_buf* out_b, int64_t out_off) {
  if (n <= 0) return 1;
  if (rt->device) {
    parakeet_argsort_dev_req req = { data_b, out_b, data_off, data_stride, out_off };
    if (((parakeet_device_fn)rt->device)(-8, &req, n, dtype) == 0) {
      rt->dev_live = 1;
      out_b->flags &= ~(PARAKEET_UNTOUCHED | PARAKEET_LAZY_ZERO);
      return 1;
    }
    if (n > 1) { PARAKEET_DEV_SYNC_READ(rt, data_b); }
    PARAKEET_DEV_SYNC_WRITE(rt, out_b);
    out_b->flags &= ~PARAKEET_UNTOUCHED;
  } else {
    parakeet_ensure_zero(data_b);
    parakeet_ensure_zero(out_b);
  }
  int64_t* out = (int64_t*)out_b->data + out_off;
  if (n == 1) { out[0] = 0; return 1; }
  int item = parakeet_radix_bytes(dtype);
  const char* base = (const char*)data_b->data + data_off * item;
  if (n <= 64) {
    /* Stable insertion sort for tiny arrays (zero heap allocations) */
    uint64_t ks[64];
    for (int64_t i = 0; i < n; i++) {
      ks[i] = parakeet_radix_key(base, i * data_stride, dtype);
      out[i] = i;
    }
    for (int64_t i = 1; i < n; i++) {
      uint64_t kv = ks[i];
      int64_t iv = out[i];
      int64_t j = i - 1;
      while (j >= 0 && ks[j] > kv) {
        ks[j + 1] = ks[j];
        out[j + 1] = out[j];
        j--;
      }
      ks[j + 1] = kv;
      out[j + 1] = iv;
    }
    return 1;
  }
  size_t k_bytes = (size_t)n * sizeof(uint64_t);
  size_t k_align = k_bytes >= PARAKEET_PAGE ? PARAKEET_PAGE : 64;
  if (k_bytes >= PARAKEET_PAGE) {
    k_bytes = (k_bytes + PARAKEET_PAGE - 1) & ~(size_t)(PARAKEET_PAGE - 1);
  } else {
    k_bytes = (k_bytes + 63) & ~(size_t)63;
  }
  uint64_t* ka = (uint64_t*)parakeet_cpu_pool_alloc(k_align, k_bytes);
  if (!ka) {
    parakeet_fail(rt, PARAKEET_ERR_MEMORY, n, 8, 0, 0);
    return 0;
  }
  int64_t max_c = n / 8192;
  if (max_c > rt->nthreads) max_c = rt->nthreads;
  if (max_c > 64) max_c = 64;
  int64_t nchunks = (n >= 16384 && rt->nthreads > 1 && rt->parfor && max_c > 1) ? max_c : 1;
  uint64_t chunk_diffs[64];
  uint64_t ref = parakeet_radix_key(base, 0, dtype);
  parakeet_radix_init_ctx ictx = { base, data_stride, dtype, ka, ref, chunk_diffs, n, nchunks };
  if (nchunks == 1) {
    parakeet_radix_init_fn(&ictx, 0);
  } else {
    ((void (*)(parakeet_body_fn, void*, int64_t, int64_t))rt->parfor)(parakeet_radix_init_fn, &ictx, nchunks, rt->nthreads);
  }
  uint64_t diff_mask = 0;
  for (int64_t c = 0; c < nchunks; c++) diff_mask |= chunk_diffs[c];
  int nbytes = parakeet_radix_bytes(dtype);
  int active_passes[8];
  int n_active = 0;
  for (int pass = 0; pass < nbytes; pass++) {
    if ((diff_mask >> (pass * 8)) & UINT64_C(255)) {
      active_passes[n_active++] = pass;
    }
  }
  if (n_active == 0) {
    parakeet_radix_iota_ctx zctx = { out, n, nchunks };
    if (nchunks == 1) {
      parakeet_radix_iota_fn(&zctx, 0);
    } else {
      ((void (*)(parakeet_body_fn, void*, int64_t, int64_t))rt->parfor)(parakeet_radix_iota_fn, &zctx, nchunks, rt->nthreads);
    }
    parakeet_cpu_pool_free(ka, k_bytes);
    return 1;
  }
  uint64_t* kb = NULL;
  int64_t* tmp_idx = NULL;
  if (n_active >= 2) {
    kb = (uint64_t*)parakeet_cpu_pool_alloc(k_align, k_bytes);
    tmp_idx = (int64_t*)parakeet_cpu_pool_alloc(k_align, k_bytes);
    if (!kb || !tmp_idx) {
      parakeet_cpu_pool_free(ka, k_bytes);
      parakeet_cpu_pool_free(kb, k_bytes);
      parakeet_cpu_pool_free(tmp_idx, k_bytes);
      parakeet_fail(rt, PARAKEET_ERR_MEMORY, n, 16, 0, 0);
      return 0;
    }
  }
  int64_t stack_hists[256];
  size_t h_bytes = 0;
  int64_t* hists = stack_hists;
  if (nchunks > 1) {
    h_bytes = (size_t)(nchunks * 256) * sizeof(int64_t);
    size_t h_align = h_bytes >= PARAKEET_PAGE ? PARAKEET_PAGE : 64;
    if (h_bytes >= PARAKEET_PAGE) {
      h_bytes = (h_bytes + PARAKEET_PAGE - 1) & ~(size_t)(PARAKEET_PAGE - 1);
    } else {
      h_bytes = (h_bytes + 63) & ~(size_t)63;
    }
    hists = (int64_t*)parakeet_cpu_pool_alloc(h_align, h_bytes);
    if (!hists) {
      parakeet_cpu_pool_free(ka, k_bytes);
      parakeet_cpu_pool_free(kb, k_bytes);
      parakeet_cpu_pool_free(tmp_idx, k_bytes);
      parakeet_fail(rt, PARAKEET_ERR_MEMORY, nchunks * 256, 8, 0, 0);
      return 0;
    }
  }
  uint64_t* ksrc = ka;
  uint64_t* kdst = kb;
  int64_t* isrc = (n_active & 1) ? tmp_idx : out;
  int64_t* idst = (n_active & 1) ? out : tmp_idx;
  for (int ap = 0; ap < n_active; ap++) {
    int sh = active_passes[ap] * 8;
    int is_first = (ap == 0);
    int is_last = (ap == n_active - 1);
    parakeet_radix_ctx ctx = { ksrc, kdst, isrc, idst, hists, n, nchunks, sh, is_first, is_last };
    if (nchunks == 1) {
      parakeet_radix_hist_fn(&ctx, 0);
      int64_t sum = 0;
      for (int b = 0; b < 256; b++) { int64_t t = hists[b]; hists[b] = sum; sum += t; }
      parakeet_radix_scatter_fn(&ctx, 0);
    } else {
      ((void (*)(parakeet_body_fn, void*, int64_t, int64_t))rt->parfor)(parakeet_radix_hist_fn, &ctx, nchunks, rt->nthreads);
      int64_t sum = 0;
      for (int b = 0; b < 256; b++) {
        for (int64_t c = 0; c < nchunks; c++) {
          int64_t t = hists[c * 256 + b];
          hists[c * 256 + b] = sum;
          sum += t;
        }
      }
      ((void (*)(parakeet_body_fn, void*, int64_t, int64_t))rt->parfor)(parakeet_radix_scatter_fn, &ctx, nchunks, rt->nthreads);
    }
    uint64_t* tk = ksrc; ksrc = kdst; kdst = tk;
    int64_t* ti = isrc; isrc = idst; idst = ti;
  }
  if (h_bytes > 0) parakeet_cpu_pool_free(hists, h_bytes);
  parakeet_cpu_pool_free(ka, k_bytes);
  if (kb) parakeet_cpu_pool_free(kb, k_bytes);
  if (tmp_idx) parakeet_cpu_pool_free(tmp_idx, k_bytes);
  return 1;
}
#endif

/* ---- Tier-1 @core_op out-of-line invocation ABI ------------------------- */
typedef int32_t (*parakeet_core_op_entry_fn)(
    const int64_t* ia, const double* fa, int64_t* io, double* fo, int64_t* eo);

#if defined(PARAKEET_WORKER_UNIT)
PARAKEET_SUPPORT_FN int64_t parakeet_core_op_pack_buf(
    parakeet_call* rt, parakeet_buf* ia_buf, int64_t slot, parakeet_buf* src);
PARAKEET_SUPPORT_FN int64_t parakeet_core_op_invoke(
    parakeet_call* rt, int64_t fn_addr, parakeet_buf* ia_buf, parakeet_buf* fa_buf,
    parakeet_buf* io_buf, parakeet_buf* fo_buf, parakeet_buf* eo_buf);
PARAKEET_SUPPORT_FN parakeet_buf* parakeet_core_op_take_buf(
    parakeet_call* rt, parakeet_buf* io_buf, int64_t o_pos, int64_t rank, int64_t itemsize);
#else
PARAKEET_SUPPORT_FN int64_t parakeet_core_op_pack_buf(
    parakeet_call* rt, parakeet_buf* ia_buf, int64_t slot, parakeet_buf* src) {
  if (PARAKEET_UNLIKELY(rt->err_code)) return 1;
  if (PARAKEET_UNLIKELY(src && (src->flags & PARAKEET_DEV_ONLY))) parakeet_ensure_host(rt, src);
  if (PARAKEET_UNLIKELY(rt->dev_live)) parakeet_dev_sync_buf(rt, src, 0);
  if (PARAKEET_UNLIKELY(src && (src->flags & PARAKEET_LAZY_ZERO))) parakeet_ensure_zero(src);
  int64_t* ia = (int64_t*)ia_buf->data;
  ia[slot] = (int64_t)(intptr_t)(src ? src->data : NULL);
  ia[slot + 1] = src ? src->nbytes : 0;
  return 0;
}

PARAKEET_SUPPORT_FN int64_t parakeet_core_op_invoke(
    parakeet_call* rt, int64_t fn_addr, parakeet_buf* ia_buf, parakeet_buf* fa_buf,
    parakeet_buf* io_buf, parakeet_buf* fo_buf, parakeet_buf* eo_buf) {
  if (PARAKEET_UNLIKELY(rt->err_code)) return 1;
  if (PARAKEET_UNLIKELY(eo_buf && (eo_buf->flags & PARAKEET_DEV_ONLY))) parakeet_ensure_host(rt, eo_buf);
  if (eo_buf) eo_buf->flags &= ~(PARAKEET_UNTOUCHED | PARAKEET_LAZY_ZERO);
  int64_t* eo = (eo_buf && eo_buf->data && eo_buf->nbytes >= (int64_t)(5 * sizeof(int64_t)))
      ? (int64_t*)eo_buf->data : NULL;
  int64_t eo_local[5] = { 0, 0, 0, 0, 0 };
  int64_t* eo_dst = eo ? eo : eo_local;
  eo_dst[0] = 0; eo_dst[1] = 0; eo_dst[2] = 0; eo_dst[3] = 0; eo_dst[4] = 0;
  if (PARAKEET_UNLIKELY(!fn_addr)) {
    eo_dst[0] = PARAKEET_ERR_MEMORY;
    parakeet_fail(rt, PARAKEET_ERR_MEMORY, 0, 0, 0, 0);
    return 1;
  }
  int64_t* ia = (int64_t*)ia_buf->data;
  const double* fa = fa_buf ? (const double*)fa_buf->data : NULL;
  int64_t* io = io_buf ? (int64_t*)io_buf->data : NULL;
  double* fo = fo_buf ? (double*)fo_buf->data : NULL;
  ia[0] = rt->nthreads;
  ia[1] = rt->grain;
  ia[2] = (int64_t)(intptr_t)rt->parfor;
  ia[3] = (int64_t)(intptr_t)rt->device;
  ia[4] = rt->gpu_min;
  ia[5] = (int64_t)rt->rng_key;
  ia[6] = rt->device_chunks;
  ia[7] = rt->blas;
  ia[8] = (int64_t)(intptr_t)rt->gemm[0];
  ia[9] = (int64_t)(intptr_t)rt->gemm[1];
  ia[10] = 0;
  ia[11] = (int64_t)(intptr_t)rt->blas_ctrl;
  parakeet_core_op_entry_fn fn = (parakeet_core_op_entry_fn)(intptr_t)fn_addr;
  int32_t rc = fn(ia, fa, io, fo, eo_dst);
  if (PARAKEET_UNLIKELY(rc != 0)) {
    if (eo_dst[0] == PARAKEET_ERR_MEMORY) {
      parakeet_fail(rt, PARAKEET_ERR_MEMORY, eo_dst[1], eo_dst[2], 0, 0);
    }
    return (int64_t)rc;
  }
  return 0;
}

PARAKEET_SUPPORT_FN parakeet_buf* parakeet_core_op_take_buf(
    parakeet_call* rt, parakeet_buf* io_buf, int64_t o_pos, int64_t rank, int64_t itemsize) {
  if (PARAKEET_UNLIKELY(rt->err_code)) return NULL;
  const int64_t* io = (const int64_t*)io_buf->data;
  int64_t kind = io[o_pos + 0];
  if (kind == 0) {
    parakeet_buf* b = (parakeet_buf*)(intptr_t)io[o_pos + 1];
    if (b) {
      if (PARAKEET_UNLIKELY(b->flags & PARAKEET_LAZY_ZERO)) parakeet_ensure_zero(b);
      return b;
    }
  }
  const void* data_ptr = (const void*)(intptr_t)io[o_pos + 2];
  int64_t off = io[o_pos + 3];
  int64_t lo = off, hi = off;
  int64_t empty = 0;
  for (int64_t d = 0; d < rank; ++d) {
    int64_t dim = io[o_pos + 4 + d];
    int64_t st = io[o_pos + 4 + rank + d];
    if (dim <= 0) { empty = 1; break; }
    int64_t span = (dim - 1) * st;
    if (span < 0) lo += span;
    else hi += span;
  }
  int64_t count = empty ? 0 : (hi + 1);
  if (count < 0) count = 0;
  parakeet_buf* copy = parakeet_alloc(rt, count, itemsize > 0 ? itemsize : 1, 0);
  if (copy && data_ptr && count > 0 && itemsize > 0) {
    memcpy(copy->data, data_ptr, (size_t)(count * itemsize));
  }
  return copy;
}
#endif

/* ---- outlined linear algebra Jacobi cores (SVD & symmetric eigh) --------- */
#if defined(PARAKEET_WORKER_UNIT) && !defined(PARAKEET_LINALG_UNIT)
__attribute__((visibility("hidden"))) int64_t parakeet_svd_tall_f32(
    float* B, int64_t b_off, int64_t b_st, float* V, int64_t v_off, int64_t v_st,
    float* S, int64_t s_off, int64_t s_st, float* U, int64_t u_off, int64_t u_st,
    float* cand, int64_t c_off, int64_t c_st, int64_t m, int64_t n, int64_t u_cols, int64_t compute_uv);
__attribute__((visibility("hidden"))) int64_t parakeet_svd_tall_f64(
    double* B, int64_t b_off, int64_t b_st, double* V, int64_t v_off, int64_t v_st,
    double* S, int64_t s_off, int64_t s_st, double* U, int64_t u_off, int64_t u_st,
    double* cand, int64_t c_off, int64_t c_st, int64_t m, int64_t n, int64_t u_cols, int64_t compute_uv);
__attribute__((visibility("hidden"))) int64_t parakeet_eigh_jacobi_f32(
    float* A, int64_t a_off, int64_t a_st, float* V, int64_t v_off, int64_t v_st,
    float* w, int64_t w_off, int64_t w_st, int64_t n, int64_t use_upper);
__attribute__((visibility("hidden"))) int64_t parakeet_eigh_jacobi_f64(
    double* A, int64_t a_off, int64_t a_st, double* V, int64_t v_off, int64_t v_st,
    double* w, int64_t w_off, int64_t w_st, int64_t n, int64_t use_upper);
#elif defined(PARAKEET_LINALG_UNIT) || (!defined(PARAKEET_WORKER_UNIT) && !defined(PARAKEET_ENTRY_UNIT))
#define PARAKEET_LINALG_FN PARAKEET_SUPPORT_FN
#define PARAKEET_LINALG_PTR
@@LINALG_HELPERS@@
#undef PARAKEET_LINALG_FN
#undef PARAKEET_LINALG_PTR
#endif

#if defined(PARAKEET_WORKER_UNIT)
PARAKEET_SUPPORT_FN void parakeet_parallel_for(parakeet_call* rt, parakeet_body_fn fn, void* ctx, int64_t nchunks);
#else
PARAKEET_SUPPORT_FN void parakeet_parallel_for(parakeet_call* rt, parakeet_body_fn fn, void* ctx, int64_t nchunks) {
  int64_t c;
  if (PARAKEET_UNLIKELY(rt->err_code)) return;
  if (nchunks > 1 && rt->nthreads > 1 && rt->parfor) {
    ((parakeet_parfor_fn)rt->parfor)(fn, ctx, nchunks, rt->nthreads);
    return;
  }
  for (c = 0; c < nchunks; c++) fn(ctx, c);
}
#endif
"""

PRELUDE = _PRELUDE_TEMPLATE.replace(
  "@@HELPERS@@",
  "\n".join(
    [HELPERS_INT, HELPERS_BITOPS, HELPERS_FLOAT_DEF, HELPERS_F32, HELPERS_F64, HELPERS_RNG, HELPERS_RNG_F64, _RNG_KEY]
  ),
).replace(
  "@@LINALG_HELPERS@@",
  "\n".join([HELPER_SVD_F32, HELPER_SVD_F64, HELPER_EIGH_F32, HELPER_EIGH_F64]),
)


# ---------------------------------------------------------------------------
# The shared runtime library: one per process and threading strategy.  Modules
# receive a pointer to ``parakeet_rt_parallel_for`` on every call, so compiled code
# never links against a threading runtime itself.
# ---------------------------------------------------------------------------

RUNTIME = r"""
#include <stdint.h>
#include <stddef.h>
#include <string.h>

#if defined(_WIN32)
  #define PARAKEET_EXPORT __declspec(dllexport)
#else
  #define PARAKEET_EXPORT __attribute__((visibility("default")))
#endif

typedef void (*parakeet_body_fn)(void* ctx, int64_t chunk);
typedef void (*parakeet_parfor_fn)(parakeet_body_fn fn, void* ctx, int64_t nchunks, int64_t nthreads);
typedef int (*parakeet_blas_get_nt_fn)(void);
typedef void (*parakeet_blas_set_nt_fn)(int);

static void parakeet_serial(parakeet_body_fn fn, void* ctx, int64_t nchunks) {
  int64_t c;
  for (c = 0; c < nchunks; c++) fn(ctx, c);
}

#if PARAKEET_PAR == 1  /* ---------------- OpenMP ---------------- */
#include <omp.h>
PARAKEET_EXPORT void parakeet_rt_parallel_for(parakeet_body_fn fn, void* ctx, int64_t nchunks, int64_t nthreads) {
  long long c;
  int team = nthreads > 1000000 ? 1000000 : (int)nthreads;
  if (nchunks <= 1 || team <= 1 || omp_in_parallel()) { parakeet_serial(fn, ctx, nchunks); return; }
  if (nchunks <= (int64_t)team) {
    #pragma omp parallel num_threads(team)
    {
      int64_t tid = (int64_t)omp_get_thread_num();
      int64_t nt_actual = (int64_t)omp_get_num_threads();
      int64_t cc;
      for (cc = tid; cc < nchunks; cc += nt_actual) fn(ctx, cc);
    }
  } else {
    #pragma omp parallel for schedule(dynamic, 1) num_threads(team)
    for (c = 0; c < nchunks; c++) fn(ctx, (int64_t)c);
  }
}
PARAKEET_EXPORT const char* parakeet_rt_name(void) { return "openmp"; }

#elif PARAKEET_PAR == 2  /* ---------------- Grand Central Dispatch ---------------- */
#include <dispatch/dispatch.h>
typedef struct { parakeet_body_fn fn; void* ctx; } parakeet_gcd_job;
static void parakeet_gcd_tramp(void* job_, size_t i) {
  parakeet_gcd_job* job = (parakeet_gcd_job*)job_;
  job->fn(job->ctx, (int64_t)i);
}
PARAKEET_EXPORT void parakeet_rt_parallel_for(parakeet_body_fn fn, void* ctx, int64_t nchunks, int64_t nthreads) {
  parakeet_gcd_job job;
  if (nchunks <= 1 || nthreads <= 1) { parakeet_serial(fn, ctx, nchunks); return; }
  job.fn = fn; job.ctx = ctx;
  dispatch_apply_f((size_t)nchunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &job, parakeet_gcd_tramp);
}
PARAKEET_EXPORT const char* parakeet_rt_name(void) { return "gcd"; }

#elif PARAKEET_PAR == 3  /* ---------------- persistent pthread pool ---------------- */
#include <pthread.h>
#include <sched.h>
#define PARAKEET_MAX_THREADS 512
#if defined(__aarch64__) || defined(__arm__)
  #define PARAKEET_POOL_SPIN 65536
  #define PARAKEET_POOL_YIELD_START 4096
  #define PARAKEET_POOL_YIELD_MASK 511
#else
  #define PARAKEET_POOL_SPIN 32768
  #define PARAKEET_POOL_YIELD_START 4096
  #define PARAKEET_POOL_YIELD_MASK 511
#endif

static inline void parakeet_cpu_relax(void) {
#if defined(__x86_64__) || defined(__i386__)
  __asm__ __volatile__("pause" ::: "memory");
#elif defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  __asm__ __volatile__("" ::: "memory");
#endif
}

typedef struct {
  parakeet_body_fn fn;
  void* ctx;
  volatile int64_t next;
  int64_t nchunks;
  int static_mode;
} parakeet_job;

static pthread_mutex_t pool_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t pool_owner = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t pool_wake = PTHREAD_COND_INITIALIZER;
static pthread_cond_t pool_idle = PTHREAD_COND_INITIALIZER;
static uint64_t pool_gen_host = 0;
static uint64_t pool_init_gen[PARAKEET_MAX_THREADS + 1];
static int pool_threads = 0, pool_atfork = 0;
static __thread int parakeet_in_worker = 0;

/* Separate hot atomics onto distinct 64-byte cache lines to eliminate false sharing
   between job dispatch (pool_state/pool_job), completion join (pool_running),
   and sleep tracking (pool_sleep_mask/pool_sleep_hi). */
static struct {
  parakeet_job* job;
  uint64_t state; /* (gen << 16) | active_helpers */
  char _pad[64 - sizeof(parakeet_job*) - sizeof(uint64_t)];
} pool_disp = { NULL, 0, {0} };

static struct {
  int running;
  int main_sleeping;
  char _pad[64 - 2 * sizeof(int)];
} pool_done = { 0, 0, {0} };

static struct {
  uint64_t mask; /* bit (wid - 1) set while worker wid (1..64) is asleep */
  int hi;        /* sleeper count for wid > 64 */
  char _pad[64 - sizeof(uint64_t) - sizeof(int)];
} pool_sleep = { 0, 0, {0} };

static void parakeet_run_chunks(parakeet_job* job) {
  for (;;) {
    int64_t c = __atomic_fetch_add(&job->next, 1, __ATOMIC_RELAXED);
    if (c >= job->nchunks) break;
    job->fn(job->ctx, c);
  }
}

static void* parakeet_worker(void* arg) {
  int wid = (int)(intptr_t)arg;
  uint64_t wbit = (wid >= 1 && wid <= 64) ? (UINT64_C(1) << (wid - 1)) : 0;
  uint64_t seen = pool_init_gen[wid];
  parakeet_in_worker = 1;
  for (;;) {
    uint64_t g = seen;
    int have_job = 0;
    int spins = 0;
    for (;;) {
      uint64_t st = __atomic_load_n(&pool_disp.state, __ATOMIC_ACQUIRE);
      g = st >> 16;
      if (g != seen) {
        int act = (int)(st & 0xFFFFu);
        if (wid <= act) { have_job = 1; break; }
        seen = g;
      }
      if (++spins >= PARAKEET_POOL_SPIN) break;
      if (spins >= PARAKEET_POOL_YIELD_START && (spins & PARAKEET_POOL_YIELD_MASK) == 0) {
        sched_yield();
      } else {
        parakeet_cpu_relax();
      }
    }
    if (!have_job) {
      pthread_mutex_lock(&pool_mu);
      if (wbit) __atomic_or_fetch(&pool_sleep.mask, wbit, __ATOMIC_SEQ_CST);
      else __atomic_add_fetch(&pool_sleep.hi, 1, __ATOMIC_SEQ_CST);
      for (;;) {
        uint64_t st = __atomic_load_n(&pool_disp.state, __ATOMIC_SEQ_CST);
        g = st >> 16;
        if (g != seen) {
          int act = (int)(st & 0xFFFFu);
          if (wid <= act) break;
          seen = g;
        }
        pthread_cond_wait(&pool_wake, &pool_mu);
      }
      if (wbit) __atomic_and_fetch(&pool_sleep.mask, ~wbit, __ATOMIC_RELAXED);
      else __atomic_sub_fetch(&pool_sleep.hi, 1, __ATOMIC_RELAXED);
      pthread_mutex_unlock(&pool_mu);
    }
    seen = g;
    {
      parakeet_job* job = __atomic_load_n(&pool_disp.job, __ATOMIC_RELAXED);
      if (job->static_mode) {
        if (wid < job->nchunks) job->fn(job->ctx, (int64_t)wid);
      } else {
        parakeet_run_chunks(job);
      }
    }
    if (__atomic_sub_fetch(&pool_done.running, 1, __ATOMIC_SEQ_CST) == 0) {
      if (__atomic_load_n(&pool_done.main_sleeping, __ATOMIC_SEQ_CST) != 0) {
        pthread_mutex_lock(&pool_mu);
        pthread_cond_broadcast(&pool_idle);
        pthread_mutex_unlock(&pool_mu);
      }
    }
  }
  return NULL;
}

static void parakeet_after_fork_child(void) {
  /* worker threads do not survive fork(): start from a clean pool */
  pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
  pthread_cond_t cv = PTHREAD_COND_INITIALIZER;
  memcpy(&pool_mu, &mu, sizeof(mu));
  memcpy(&pool_owner, &mu, sizeof(mu));
  memcpy(&pool_wake, &cv, sizeof(cv));
  memcpy(&pool_idle, &cv, sizeof(cv));
  pool_disp.job = NULL;
  pool_disp.state = 0;
  pool_gen_host = 0;
  pool_done.running = pool_done.main_sleeping = 0;
  pool_sleep.mask = 0;
  pool_sleep.hi = 0;
  pool_threads = 0;
  parakeet_in_worker = 0;
}

PARAKEET_EXPORT void parakeet_rt_parallel_for(parakeet_body_fn fn, void* ctx, int64_t nchunks, int64_t nthreads) {
  parakeet_job job;
  int helpers;
  if (nchunks <= 1 || nthreads <= 1 || parakeet_in_worker || pthread_mutex_trylock(&pool_owner) != 0) {
    parakeet_serial(fn, ctx, nchunks);
    return;
  }
  job.fn = fn; job.ctx = ctx; job.next = 0; job.nchunks = nchunks;
  helpers = (int)((nthreads < nchunks ? nthreads : nchunks) - 1);
  if (helpers > PARAKEET_MAX_THREADS) helpers = PARAKEET_MAX_THREADS;
  if (!pool_atfork || pool_threads < helpers) {
    pthread_mutex_lock(&pool_mu);
    if (!pool_atfork) { pool_atfork = 1; pthread_atfork(NULL, NULL, parakeet_after_fork_child); }
    while (pool_threads < helpers) {
      pthread_t t;
      pthread_attr_t attr;
      int wid = pool_threads + 1;
      pool_init_gen[wid] = pool_gen_host;
      pthread_attr_init(&attr);
      pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
#if defined(__APPLE__)
      pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INITIATED, 0);
#endif
      if (pthread_create(&t, &attr, parakeet_worker, (void*)(intptr_t)wid) != 0) { pthread_attr_destroy(&attr); break; }
      pthread_attr_destroy(&attr);
      pool_threads++;
    }
    pthread_mutex_unlock(&pool_mu);
  }
  if (helpers > pool_threads) helpers = pool_threads;
  job.static_mode = (nchunks <= (int64_t)helpers + 1);
  if (helpers > 0) {
    uint64_t need_mask = (helpers >= 64) ? ~UINT64_C(0) : ((UINT64_C(1) << helpers) - 1u);
    int need_wake;
    __atomic_store_n(&pool_disp.job, &job, __ATOMIC_RELAXED);
    __atomic_store_n(&pool_done.running, helpers, __ATOMIC_RELAXED);
    pool_gen_host++;
    __atomic_store_n(&pool_disp.state, (pool_gen_host << 16) | (uint64_t)(uint16_t)helpers, __ATOMIC_SEQ_CST);
    need_wake = ((__atomic_load_n(&pool_sleep.mask, __ATOMIC_SEQ_CST) & need_mask) != 0)
                || (helpers > 64 && __atomic_load_n(&pool_sleep.hi, __ATOMIC_SEQ_CST) > 0);
    if (need_wake) {
      pthread_mutex_lock(&pool_mu);
      pthread_cond_broadcast(&pool_wake);
      pthread_mutex_unlock(&pool_mu);
    }
  }

  if (job.static_mode) {
    job.fn(job.ctx, 0);
  } else {
    parakeet_run_chunks(&job);
  }

  if (helpers > 0) {
    int spins = 0;
    while (__atomic_load_n(&pool_done.running, __ATOMIC_ACQUIRE) > 0) {
      if (++spins >= PARAKEET_POOL_SPIN) {
        pthread_mutex_lock(&pool_mu);
        __atomic_store_n(&pool_done.main_sleeping, 1, __ATOMIC_SEQ_CST);
        while (__atomic_load_n(&pool_done.running, __ATOMIC_SEQ_CST) > 0) {
          pthread_cond_wait(&pool_idle, &pool_mu);
        }
        __atomic_store_n(&pool_done.main_sleeping, 0, __ATOMIC_RELAXED);
        pthread_mutex_unlock(&pool_mu);
        break;
      }
      if (spins >= PARAKEET_POOL_YIELD_START && (spins & PARAKEET_POOL_YIELD_MASK) == 0) {
        sched_yield();
      } else {
        parakeet_cpu_relax();
      }
    }
  }
  pthread_mutex_unlock(&pool_owner);
}
PARAKEET_EXPORT const char* parakeet_rt_name(void) { return "threads"; }

#else  /* ---------------- serial ---------------- */
PARAKEET_EXPORT void parakeet_rt_parallel_for(parakeet_body_fn fn, void* ctx, int64_t nchunks, int64_t nthreads) {
  (void)nthreads;
  parakeet_serial(fn, ctx, nchunks);
}
PARAKEET_EXPORT const char* parakeet_rt_name(void) { return "serial"; }
#endif

/* self-test used when probing which strategies work on this machine */
static volatile int64_t parakeet_probe_hits = 0;
static void parakeet_probe_body(void* ctx, int64_t chunk) {
  (void)ctx; (void)chunk;
#if defined(_MSC_VER) && !defined(__clang__)
  _InterlockedExchangeAdd64((volatile __int64*)&parakeet_probe_hits, 1);
#else
  __sync_add_and_fetch(&parakeet_probe_hits, 1);
#endif
}
PARAKEET_EXPORT int32_t parakeet_rt_probe(void) {
  parakeet_probe_hits = 0;
  parakeet_rt_parallel_for(parakeet_probe_body, NULL, 64, 4);
  return parakeet_probe_hits == 64 ? 0 : 1;
}
"""

PAR_MODES = {"serial": 0, "openmp": 1, "gcd": 2, "threads": 3}
