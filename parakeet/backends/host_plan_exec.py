"""Precompiled C Host Plan Executor (``parakeet_host_plan_exec`` in ``PARAKEET_CACHE_DIR/core/``) (#763).

Hoists loop-free host orchestration (buffer allocation/release, bounds checks,
scalar shape/stride arithmetic, nested ``CallSub`` subplans, and standalone
CPU worker / CUDA kernel / dense BLAS callback dispatch) into a flat command
buffer interpreted by one precompiled C shared library cached in
``PARAKEET_CACHE_DIR/core/``.

Dispatch modes
--------------
* **Automatic loop-free CPU JIT dispatch** (:class:`HostPlanModule`):
  :meth:`parakeet.api.Backend.build` compiles eligible loop-free, zero-``ParLoop``
  CPU specializations directly to a :class:`HostPlanModule` implementing the
  exact :class:`~parakeet.backends.c.CModule` ABI with 0 host ``gcc``/``ld``
  invocations once the executor library is cached in ``core/``.
* **Standalone ``HostPlan`` execution** (:func:`compile_host_plan`,
  :meth:`HostPlan.run`): executes loop-free host plans directly, including
  ``ParLoop`` worker/CUDA launch callbacks and per-chunk symbolic ``n_c``
  dispatch from :meth:`~parakeet.runtime.engine.ExecutionEngine.run_host_plan_chunked`.
* **Exact exception & memory-safety parity**: failed ``OP_CHECK_BOUNDS`` or
  allocation ops release every plan-owned buffer allocated prior to failure and
  report exact ``(err_id, arg0..arg3)`` tuples decoded to identical Python
  exceptions.
* **Clean dynamic fallback**: functions containing host-side ``ForRange`` /
  ``While`` loops, GPU device kernels, or unsupported statements/types return
  ``None`` from :func:`compile_host_plan` (or decline :class:`HostPlanModule`)
  so :class:`~parakeet.backends.c.CModule` handles them seamlessly.
"""

from __future__ import annotations

import ctypes
import hashlib
import operator
import sys
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..config import config
from ..ndtypes import BufType, ScalarType
from ..syntax import ir
from . import runtime_c, toolchain
from .device import make_runtime_error

# ---------------------------------------------------------------------------
# Bytecode Opcodes & Fixed-Size C ABI Structs
# ---------------------------------------------------------------------------

OP_NOP = 0
OP_CONST_I64 = 1
OP_CONST_F64 = 2
OP_MOV_I64 = 3
OP_MOV_F64 = 4
OP_BINOP_I64 = 5
OP_BINOP_F64 = 6
OP_CMP_I64 = 7
OP_CMP_F64 = 8
OP_UNOP = 9
OP_SELECT_I64 = 10
OP_SELECT_F64 = 11
OP_CHECK_BOUNDS = 12
OP_ALLOC_BUF = 13
OP_RELEASE_BUF = 14
OP_INCREF_BUF = 15
OP_CALL_WORKER = 16
OP_LAUNCH_CUDA = 17
OP_CALL_BLAS = 18
OP_CALL_SUBPLAN = 19
OP_RETURN = 20
OP_MOV_BUF = 21
OP_BINOP_F32 = 22

# Sub-opcodes for BINOP_I64 / BINOP_F64 / BINOP_F32
SUB_ADD = 0
SUB_SUB = 1
SUB_MUL = 2
SUB_DIV = 3
SUB_MOD = 4
SUB_MIN = 5
SUB_MAX = 6
SUB_AND = 7
SUB_OR = 8
SUB_XOR = 9
SUB_SHL = 10
SUB_SHR = 11
SUB_FLOORDIV = 12
SUB_LAND = 13
SUB_LOR = 14

# Sub-opcodes for CMP_I64 / CMP_F64
CMP_EQ = 0
CMP_NE = 1
CMP_LT = 2
CMP_LE = 3
CMP_GT = 4
CMP_GE = 5

# Sub-opcodes for UNOP
UN_NEG_I64 = 0
UN_NEG_F64 = 1
UN_NOT = 2
UN_I64_TO_F64 = 3
UN_F64_TO_I64 = 4
UN_TRUNC_BOOL = 5
UN_TRUNC_I8 = 6
UN_TRUNC_I16 = 7
UN_TRUNC_I32 = 8
UN_TRUNC_U8 = 9
UN_TRUNC_U16 = 10
UN_TRUNC_U32 = 11
UN_ROUND_F32 = 12
UN_I64_TO_F32 = 13
UN_F64_TO_BOOL = 14
UN_NEG_F32 = 15
UN_ABS_I64 = 16
UN_ABS_F64 = 17
UN_ABS_F32 = 18
UN_INVERT_I64 = 19

# Sub-opcodes for MOV_BUF
MOV_BUF_MOVE = 0
MOV_BUF_COPY_REF = 1

_INT_BINOP_MAP = {
  "add": SUB_ADD,
  "sub": SUB_SUB,
  "mul": SUB_MUL,
  "idiv": SUB_FLOORDIV,
  "floordiv": SUB_FLOORDIV,
  "mod": SUB_MOD,
  "min": SUB_MIN,
  "max": SUB_MAX,
  "bitand": SUB_AND,
  "bitor": SUB_OR,
  "xor": SUB_XOR,
  "bitxor": SUB_XOR,
}
_INT64_SHIFT_MAP = {
  "shl": SUB_SHL,
  "lshift": SUB_SHL,
  "shr": SUB_SHR,
  "rshift": SUB_SHR,
}
_FLOAT_BINOP_MAP = {
  "add": SUB_ADD,
  "sub": SUB_SUB,
  "mul": SUB_MUL,
  "div": SUB_DIV,
  "floordiv": SUB_FLOORDIV,
  "mod": SUB_MOD,
  "min": SUB_MIN,
  "max": SUB_MAX,
}
_CMP_MAP = {"eq": CMP_EQ, "ne": CMP_NE, "lt": CMP_LT, "le": CMP_LE, "gt": CMP_GT, "ge": CMP_GE}

_TRUNC_SUBOP_BY_NAME = {
  "bool": UN_TRUNC_BOOL,
  "int8": UN_TRUNC_I8,
  "int16": UN_TRUNC_I16,
  "int32": UN_TRUNC_I32,
  "uint8": UN_TRUNC_U8,
  "uint16": UN_TRUNC_U16,
  "uint32": UN_TRUNC_U32,
}
_SUPPORTED_SCALAR_NAMES = frozenset(
  {"bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "float32", "float64"}
)

_OP_NAMES = {
  OP_NOP: "NOP",
  OP_CONST_I64: "CONST_I64",
  OP_CONST_F64: "CONST_F64",
  OP_MOV_I64: "MOV_I64",
  OP_MOV_F64: "MOV_F64",
  OP_BINOP_I64: "BINOP_I64",
  OP_BINOP_F64: "BINOP_F64",
  OP_CMP_I64: "CMP_I64",
  OP_CMP_F64: "CMP_F64",
  OP_UNOP: "UNOP",
  OP_SELECT_I64: "SELECT_I64",
  OP_SELECT_F64: "SELECT_F64",
  OP_CHECK_BOUNDS: "CHECK_BOUNDS",
  OP_ALLOC_BUF: "ALLOC_BUF",
  OP_RELEASE_BUF: "RELEASE_BUF",
  OP_INCREF_BUF: "INCREF_BUF",
  OP_CALL_WORKER: "CALL_WORKER",
  OP_LAUNCH_CUDA: "LAUNCH_CUDA",
  OP_CALL_BLAS: "CALL_BLAS",
  OP_CALL_SUBPLAN: "CALL_SUBPLAN",
  OP_RETURN: "RETURN",
  OP_MOV_BUF: "MOV_BUF",
  OP_BINOP_F32: "BINOP_F32",
}

MAX_INLINE_ARGS = 16
MAX_CALLBACK_ARGS = 64
_CALLBACK_EXCEPTION_RC = -10
_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1


def _is_supported_scalar_type(t: Any) -> bool:
  return isinstance(t, ScalarType) and t.name in _SUPPORTED_SCALAR_NAMES


def _normalize_const_int(val: int, t: ScalarType) -> int:
  name = t.name
  if name == "bool":
    return 1 if val else 0
  if name == "int8":
    return ctypes.c_int8(val).value
  if name == "int16":
    return ctypes.c_int16(val).value
  if name == "int32":
    return ctypes.c_int32(val).value
  if name == "int64":
    return ctypes.c_int64(val).value
  if name == "uint8":
    return ctypes.c_uint8(val).value
  if name == "uint16":
    return ctypes.c_uint16(val).value
  if name == "uint32":
    return ctypes.c_uint32(val).value
  raise ValueError(f"unsupported integer scalar type {t!r}")


class ParakeetExecOp(ctypes.Structure):
  _fields_ = [
    ("opcode", ctypes.c_uint16),
    ("subop", ctypes.c_uint16),
    ("dst", ctypes.c_int32),
    ("a", ctypes.c_int32),
    ("b", ctypes.c_int32),
    ("c", ctypes.c_int32),
    ("aux", ctypes.c_int32),
    ("imm_i64", ctypes.c_int64),
    ("imm_f64", ctypes.c_double),
    ("arg_offset", ctypes.c_int32),
    ("n_args", ctypes.c_int32),
    ("ptr", ctypes.c_void_p),
  ]


class ParakeetExecBuf(ctypes.Structure):
  _fields_ = [
    ("data", ctypes.c_void_p),
    ("nbytes", ctypes.c_int64),
    ("refcnt", ctypes.c_int32),
    ("owned", ctypes.c_int32),
    ("hdr", ctypes.c_void_p),
    ("ext_idx", ctypes.c_int32),
    ("pad", ctypes.c_int32),
  ]


class ParakeetExecError(ctypes.Structure):
  _fields_ = [
    ("err_id", ctypes.c_int32),
    ("pad", ctypes.c_int32),
    ("args", ctypes.c_int64 * 4),
  ]


WORKER_CB_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p)
CUDA_LAUNCH_CB_T = ctypes.CFUNCTYPE(
  ctypes.c_int32,
  ctypes.c_int32,
  ctypes.c_int64,
  ctypes.c_int64,
  ctypes.c_int64,
  ctypes.c_void_p,
  ctypes.c_int32,
  ctypes.c_void_p,
)
BLAS_CB_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p)


class ParakeetExecCallbacks(ctypes.Structure):
  _fields_ = [
    ("worker_cb", ctypes.c_void_p),
    ("cuda_launch_cb", ctypes.c_void_p),
    ("blas_cb", ctypes.c_void_p),
    ("user_ctx", ctypes.c_void_p),
  ]


class ParakeetExecPlanC(ctypes.Structure):
  _fields_ = [
    ("ops", ctypes.c_void_p),
    ("n_ops", ctypes.c_int32),
    ("n_i_slots", ctypes.c_int32),
    ("n_f_slots", ctypes.c_int32),
    ("n_b_slots", ctypes.c_int32),
    ("arg_pool", ctypes.c_void_p),
    ("arg_kinds", ctypes.c_void_p),
    ("subplans", ctypes.c_void_p),
    ("n_subplans", ctypes.c_int32),
    ("n_outs", ctypes.c_int32),
    ("out_slots", ctypes.c_void_p),
    ("out_kinds", ctypes.c_void_p),
  ]


class ParakeetExecAbiPlanC(ctypes.Structure):
  _fields_ = [
    ("plan", ctypes.c_void_p),
    ("in_i_src", ctypes.c_void_p),
    ("in_i_dst", ctypes.c_void_p),
    ("n_in_i", ctypes.c_int32),
    ("n_in_f", ctypes.c_int32),
    ("in_f_src", ctypes.c_void_p),
    ("in_f_dst", ctypes.c_void_p),
    ("in_b_ia_pos", ctypes.c_void_p),
    ("in_b_dst", ctypes.c_void_p),
    ("n_in_b", ctypes.c_int32),
    ("n_out_i", ctypes.c_int32),
    ("out_i_src", ctypes.c_void_p),
    ("out_i_dst", ctypes.c_void_p),
    ("out_f_src", ctypes.c_void_p),
    ("out_f_dst", ctypes.c_void_p),
    ("n_out_f", ctypes.c_int32),
    ("n_out_b", ctypes.c_int32),
    ("out_b_src", ctypes.c_void_p),
    ("out_b_io_pos", ctypes.c_void_p),
  ]


# Arg kind tags in arg_kinds[] and out_kinds[]
ARG_I64 = 0
ARG_F64 = 1
ARG_BUF = 2

HOST_PLAN_EXEC_C_SOURCE = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define PARAKEET_EXEC_EXPORT __declspec(dllexport)
#include <malloc.h>
static void* exec_aligned_alloc(size_t nbytes, int zero) {
  size_t sz = nbytes > 0 ? nbytes : 64;
  void* p = _aligned_malloc(sz, 64);
  if (p && zero) memset(p, 0, sz);
  return p;
}
static void exec_aligned_free(void* p) { if (p) _aligned_free(p); }
#else
#define PARAKEET_EXEC_EXPORT __attribute__((visibility("default")))
static void* exec_aligned_alloc(size_t nbytes, int zero) {
  size_t sz = nbytes > 0 ? nbytes : 64;
  void* p = NULL;
  if (posix_memalign(&p, 64, sz) != 0) return NULL;
  if (p && zero) memset(p, 0, sz);
  return p;
}
static void exec_aligned_free(void* p) { free(p); }
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
static inline int64_t exec_atomic_inc(volatile int64_t* p) { return _InterlockedIncrement64(p); }
static inline int64_t exec_atomic_dec(volatile int64_t* p) { return _InterlockedDecrement64(p); }
#else
static inline int64_t exec_atomic_inc(volatile int64_t* p) { return __atomic_add_fetch(p, 1, __ATOMIC_RELAXED); }
static inline int64_t exec_atomic_dec(volatile int64_t* p) { return __atomic_sub_fetch(p, 1, __ATOMIC_ACQ_REL); }
#endif

typedef struct {
  void* data;
  int64_t nbytes;
  volatile int64_t refcnt;
} parakeet_exec_heap_buf_t;

static inline parakeet_exec_heap_buf_t* exec_alloc_heap_buf(int64_t nbytes, int zero) {
  parakeet_exec_heap_buf_t* h = (parakeet_exec_heap_buf_t*)malloc(sizeof(parakeet_exec_heap_buf_t));
  if (!h) return NULL;
  void* p = exec_aligned_alloc((size_t)(nbytes > 0 ? nbytes : 0), zero);
  if (!p) {
    free(h);
    return NULL;
  }
  h->data = p;
  h->nbytes = nbytes;
  h->refcnt = 1;
  return h;
}

static inline int64_t exec_incref_buf(parakeet_exec_heap_buf_t* h) {
  if (!h) return 0;
  return exec_atomic_inc(&h->refcnt);
}

static inline void exec_decref_buf(parakeet_exec_heap_buf_t* h) {
  if (!h) return;
  if (exec_atomic_dec(&h->refcnt) == 0) {
    if (h->data) exec_aligned_free(h->data);
    free(h);
  }
}

typedef struct {
  uint16_t opcode;
  uint16_t subop;
  int32_t dst;
  int32_t a;
  int32_t b;
  int32_t c;
  int32_t aux;
  int64_t imm_i64;
  double imm_f64;
  int32_t arg_offset;
  int32_t n_args;
  void* ptr;
} parakeet_exec_op_t;

typedef struct {
  void* data;
  int64_t nbytes;
  int32_t refcnt;
  int32_t owned;
  void* hdr;
  int32_t ext_idx;
  int32_t pad;
} parakeet_exec_buf_t;

typedef struct {
  int32_t err_id;
  int32_t pad;
  int64_t args[4];
} parakeet_exec_error_t;

typedef int32_t (*worker_cb_t)(int32_t worker_id, void** arg_ptrs, int32_t n_args, void* user_ctx);
typedef int32_t (*cuda_launch_cb_t)(
    int32_t k_id, int64_t grid, int64_t block, int64_t smem, void** arg_ptrs, int32_t n_args, void* user_ctx);
typedef int32_t (*blas_cb_t)(int32_t blas_id, void** arg_ptrs, int32_t n_args, void* user_ctx);
typedef int32_t (*direct_worker_fn_t)(void** arg_ptrs);

typedef struct {
  void* worker_cb;
  void* cuda_launch_cb;
  void* blas_cb;
  void* user_ctx;
} parakeet_exec_callbacks_t;

typedef struct parakeet_exec_plan_s {
  const parakeet_exec_op_t* ops;
  int32_t n_ops;
  int32_t n_i_slots;
  int32_t n_f_slots;
  int32_t n_b_slots;
  const int32_t* arg_pool;
  const uint8_t* arg_kinds;
  const struct parakeet_exec_plan_s* const* subplans;
  int32_t n_subplans;
  int32_t n_outs;
  const int32_t* out_slots;
  const uint8_t* out_kinds;
} parakeet_exec_plan_t;

typedef struct {
  const parakeet_exec_plan_t* plan;
  const int32_t* in_i_src;
  const int32_t* in_i_dst;
  int32_t n_in_i;
  int32_t n_in_f;
  const int32_t* in_f_src;
  const int32_t* in_f_dst;
  const int32_t* in_b_ia_pos;
  const int32_t* in_b_dst;
  int32_t n_in_b;
  int32_t n_out_i;
  const int32_t* out_i_src;
  const int32_t* out_i_dst;
  const int32_t* out_f_src;
  const int32_t* out_f_dst;
  int32_t n_out_f;
  int32_t n_out_b;
  const int32_t* out_b_src;
  const int32_t* out_b_io_pos;
} parakeet_exec_abi_t;

static inline int64_t exec_floordiv_i64(int64_t a, int64_t b) {
  if (b == 0) return 0;
  if (b == -1) return (int64_t)(0 - (uint64_t)a);
  int64_t q = a / b;
  if ((a % b != 0) && ((a < 0) != (b < 0))) q -= 1;
  return q;
}

static inline int64_t exec_floormod_i64(int64_t a, int64_t b) {
  if (b == 0 || b == -1) return 0;
  int64_t r = a % b;
  if (r != 0 && ((r < 0) != (b < 0))) r += b;
  return r;
}

static inline int64_t exec_shl_i64(int64_t a, int64_t b) {
  return (b < 0 || b >= 64) ? 0 : (int64_t)((uint64_t)a << b);
}

static inline int64_t exec_shr_i64(int64_t a, int64_t b) {
  return (b < 0 || b >= 64) ? (a < 0 ? -1 : 0) : (a >> b);
}

static inline int64_t exec_f2i64(double x) {
  return (x >= -9223372036854775808.0 && x < 9223372036854775808.0) ? (int64_t)x : INT64_MIN;
}

static inline double exec_min_f64(double a, double b) {
  return (a != a) ? a : ((b != b) ? b : (a < b ? a : b));
}

static inline double exec_max_f64(double a, double b) {
  return (a != a) ? a : ((b != b) ? b : (a > b ? a : b));
}

static inline double exec_mod_f64(double a, double b) {
  if (b == 0.0) return fmod(a, b);
  double m = fmod(a, b);
  if (m != 0.0) {
    if ((b < 0.0) != (m < 0.0)) m += b;
  } else {
    m = copysign(0.0, b);
  }
  return m;
}

static inline double exec_floordiv_f64(double a, double b) {
  if (b == 0.0) return a / b;
  double m = fmod(a, b);
  double d = (a - m) / b;
  if (m != 0.0 && ((b < 0.0) != (m < 0.0))) d -= 1.0;
  if (d != 0.0) {
    double f = floor(d);
    if (d - f > 0.5) f += 1.0;
    return f;
  }
  return copysign(0.0, a / b);
}

static inline float exec_min_f32(float a, float b) {
  return (a != a) ? a : ((b != b) ? b : (a < b ? a : b));
}

static inline float exec_max_f32(float a, float b) {
  return (a != a) ? a : ((b != b) ? b : (a > b ? a : b));
}

static inline float exec_mod_f32(float a, float b) {
  if (b == 0.0f) return fmodf(a, b);
  float m = fmodf(a, b);
  if (m != 0.0f) {
    if ((b < 0.0f) != (m < 0.0f)) m += b;
  } else {
    m = copysignf(0.0f, b);
  }
  return m;
}

static inline float exec_floordiv_f32(float a, float b) {
  if (b == 0.0f) return a / b;
  float m = fmodf(a, b);
  float d = (a - m) / b;
  if (m != 0.0f && ((b < 0.0f) != (m < 0.0f))) d -= 1.0f;
  if (d != 0.0f) {
    float f = floorf(d);
    if (d - f > 0.5f) f += 1.0f;
    return f;
  }
  return copysignf(0.0f, a / b);
}

static void exec_cleanup_owned(parakeet_exec_buf_t* b_slots, int32_t n_b_slots) {
  for (int32_t i = 0; i < n_b_slots; ++i) {
    if (b_slots[i].owned) {
      if (b_slots[i].hdr) {
        exec_decref_buf((parakeet_exec_heap_buf_t*)b_slots[i].hdr);
      } else if (b_slots[i].data) {
        exec_aligned_free(b_slots[i].data);
      }
      b_slots[i].data = NULL;
      b_slots[i].nbytes = 0;
      b_slots[i].refcnt = 0;
      b_slots[i].owned = 0;
      b_slots[i].hdr = NULL;
      b_slots[i].ext_idx = -1;
    }
  }
}

PARAKEET_EXEC_EXPORT int32_t parakeet_exec_run(
    const parakeet_exec_plan_t* plan,
    int64_t* i_slots,
    double* f_slots,
    parakeet_exec_buf_t* b_slots,
    const parakeet_exec_callbacks_t* cbs,
    parakeet_exec_error_t* err_out) {
  if (!plan || !plan->ops) return -1;
  const int32_t n_ops = plan->n_ops;
  void* tmp_ptrs[64];

  for (int32_t pc = 0; pc < n_ops; ++pc) {
    const parakeet_exec_op_t* op = &plan->ops[pc];
    switch (op->opcode) {
      case 0: /* NOP */
        break;
      case 1: /* CONST_I64 */
        i_slots[op->dst] = op->imm_i64;
        break;
      case 2: /* CONST_F64 */
        f_slots[op->dst] = op->imm_f64;
        break;
      case 3: /* MOV_I64 */
        i_slots[op->dst] = i_slots[op->a];
        break;
      case 4: /* MOV_F64 */
        f_slots[op->dst] = f_slots[op->a];
        break;
      case 5: { /* BINOP_I64 */
        int64_t x = i_slots[op->a];
        int64_t y = i_slots[op->b];
        int64_t r = 0;
        switch (op->subop) {
          case 0: r = (int64_t)((uint64_t)x + (uint64_t)y); break;
          case 1: r = (int64_t)((uint64_t)x - (uint64_t)y); break;
          case 2: r = (int64_t)((uint64_t)x * (uint64_t)y); break;
          case 4: r = exec_floormod_i64(x, y); break;
          case 5: r = x < y ? x : y; break;
          case 6: r = x > y ? x : y; break;
          case 7: r = x & y; break;
          case 8: r = x | y; break;
          case 9: r = x ^ y; break;
          case 10: r = exec_shl_i64(x, y); break;
          case 11: r = exec_shr_i64(x, y); break;
          case 12: r = exec_floordiv_i64(x, y); break;
          case 13: r = (x != 0 && y != 0) ? 1 : 0; break;
          case 14: r = (x != 0 || y != 0) ? 1 : 0; break;
          default:
            exec_cleanup_owned(b_slots, plan->n_b_slots);
            return -7;
        }
        i_slots[op->dst] = r;
        break;
      }
      case 6: { /* BINOP_F64 */
        double x = f_slots[op->a];
        double y = f_slots[op->b];
        double r = 0.0;
        switch (op->subop) {
          case 0: r = x + y; break;
          case 1: r = x - y; break;
          case 2: r = x * y; break;
          case 3: r = x / y; break;
          case 4: r = exec_mod_f64(x, y); break;
          case 5: r = exec_min_f64(x, y); break;
          case 6: r = exec_max_f64(x, y); break;
          case 12: r = exec_floordiv_f64(x, y); break;
          default:
            exec_cleanup_owned(b_slots, plan->n_b_slots);
            return -7;
        }
        f_slots[op->dst] = r;
        break;
      }
      case 22: { /* BINOP_F32 */
        float x = (float)f_slots[op->a];
        float y = (float)f_slots[op->b];
        float r = 0.0f;
        switch (op->subop) {
          case 0: r = x + y; break;
          case 1: r = x - y; break;
          case 2: r = x * y; break;
          case 3: r = x / y; break;
          case 4: r = exec_mod_f32(x, y); break;
          case 5: r = exec_min_f32(x, y); break;
          case 6: r = exec_max_f32(x, y); break;
          case 12: r = exec_floordiv_f32(x, y); break;
          default:
            exec_cleanup_owned(b_slots, plan->n_b_slots);
            return -7;
        }
        f_slots[op->dst] = (double)r;
        break;
      }
      case 7: { /* CMP_I64 */
        int64_t x = i_slots[op->a];
        int64_t y = i_slots[op->b];
        int64_t r = 0;
        switch (op->subop) {
          case 0: r = (x == y); break;
          case 1: r = (x != y); break;
          case 2: r = (x < y); break;
          case 3: r = (x <= y); break;
          case 4: r = (x > y); break;
          case 5: r = (x >= y); break;
          default:
            exec_cleanup_owned(b_slots, plan->n_b_slots);
            return -7;
        }
        i_slots[op->dst] = r;
        break;
      }
      case 8: { /* CMP_F64 */
        double x = f_slots[op->a];
        double y = f_slots[op->b];
        int64_t r = 0;
        switch (op->subop) {
          case 0: r = (x == y); break;
          case 1: r = (x != y); break;
          case 2: r = (x < y); break;
          case 3: r = (x <= y); break;
          case 4: r = (x > y); break;
          case 5: r = (x >= y); break;
          default:
            exec_cleanup_owned(b_slots, plan->n_b_slots);
            return -7;
        }
        i_slots[op->dst] = r;
        break;
      }
      case 9: { /* UNOP */
        switch (op->subop) {
          case 0: i_slots[op->dst] = (int64_t)(0 - (uint64_t)i_slots[op->a]); break;
          case 1: f_slots[op->dst] = -f_slots[op->a]; break;
          case 2: i_slots[op->dst] = (i_slots[op->a] == 0) ? 1 : 0; break;
          case 3: f_slots[op->dst] = (double)i_slots[op->a]; break;
          case 4: i_slots[op->dst] = exec_f2i64(f_slots[op->a]); break;
          case 5: i_slots[op->dst] = (i_slots[op->a] != 0) ? 1 : 0; break;
          case 6: i_slots[op->dst] = (int64_t)(int8_t)i_slots[op->a]; break;
          case 7: i_slots[op->dst] = (int64_t)(int16_t)i_slots[op->a]; break;
          case 8: i_slots[op->dst] = (int64_t)(int32_t)i_slots[op->a]; break;
          case 9: i_slots[op->dst] = (int64_t)(uint8_t)i_slots[op->a]; break;
          case 10: i_slots[op->dst] = (int64_t)(uint16_t)i_slots[op->a]; break;
          case 11: i_slots[op->dst] = (int64_t)(uint32_t)i_slots[op->a]; break;
          case 12: f_slots[op->dst] = (double)(float)f_slots[op->a]; break;
          case 13: f_slots[op->dst] = (double)(float)i_slots[op->a]; break;
          case 14: i_slots[op->dst] = (f_slots[op->a] != 0.0) ? 1 : 0; break;
          case 15: f_slots[op->dst] = (double)(-(float)f_slots[op->a]); break;
          case 16: {
            int64_t x = i_slots[op->a];
            i_slots[op->dst] = x < 0 ? (int64_t)(0 - (uint64_t)x) : x;
            break;
          }
          case 17: f_slots[op->dst] = fabs(f_slots[op->a]); break;
          case 18: f_slots[op->dst] = (double)fabsf((float)f_slots[op->a]); break;
          case 19: i_slots[op->dst] = ~i_slots[op->a]; break;
          default:
            exec_cleanup_owned(b_slots, plan->n_b_slots);
            return -7;
        }
        break;
      }
      case 10: /* SELECT_I64 */
        i_slots[op->dst] = i_slots[op->c] ? i_slots[op->a] : i_slots[op->b];
        break;
      case 11: /* SELECT_F64 */
        f_slots[op->dst] = i_slots[op->c] ? f_slots[op->a] : f_slots[op->b];
        break;
      case 12: { /* CHECK_BOUNDS */
        if (i_slots[op->a] == 0) {
          if (err_out) {
            err_out->err_id = op->aux;
            for (int k = 0; k < 4; ++k) {
              if (k < op->n_args) {
                int32_t s = plan->arg_pool[op->arg_offset + k];
                err_out->args[k] = i_slots[s];
              } else {
                err_out->args[k] = 0;
              }
            }
          }
          exec_cleanup_owned(b_slots, plan->n_b_slots);
          return op->aux > 0 ? op->aux : 1;
        }
        break;
      }
      case 13: { /* ALLOC_BUF: a = count slot, imm_i64 = elem_bytes, subop = zero_flag */
        int64_t cnt = i_slots[op->a];
        int64_t eb = op->imm_i64;
        if (cnt < 0 || (eb > 0 && cnt > INT64_C(0x7fffffffffff) / eb)) {
          if (err_out) {
            err_out->err_id = -1;
            err_out->args[0] = cnt;
            err_out->args[1] = eb;
            err_out->args[2] = 0;
            err_out->args[3] = 0;
          }
          exec_cleanup_owned(b_slots, plan->n_b_slots);
          return -2;
        }
        int64_t nb = cnt * eb;
        parakeet_exec_heap_buf_t* h = exec_alloc_heap_buf(nb, op->subop != 0);
        if (!h) {
          if (err_out) {
            err_out->err_id = -1;
            err_out->args[0] = cnt;
            err_out->args[1] = eb;
            err_out->args[2] = 0;
            err_out->args[3] = 0;
          }
          exec_cleanup_owned(b_slots, plan->n_b_slots);
          return -2;
        }
        b_slots[op->dst].data = h->data;
        b_slots[op->dst].nbytes = nb;
        b_slots[op->dst].refcnt = 1;
        b_slots[op->dst].owned = 1;
        b_slots[op->dst].hdr = (void*)h;
        b_slots[op->dst].ext_idx = -1;
        b_slots[op->dst].pad = 0;
        break;
      }
      case 14: { /* RELEASE_BUF */
        parakeet_exec_buf_t* bf = &b_slots[op->a];
        if (bf->owned) {
          if (bf->hdr) {
            exec_decref_buf((parakeet_exec_heap_buf_t*)bf->hdr);
          } else if (bf->data) {
            exec_aligned_free(bf->data);
          }
        }
        bf->data = NULL;
        bf->nbytes = 0;
        bf->refcnt = 0;
        bf->owned = 0;
        bf->hdr = NULL;
        bf->ext_idx = -1;
        break;
      }
      case 15: { /* INCREF_BUF */
        parakeet_exec_buf_t* bf = &b_slots[op->a];
        if (bf->hdr) {
          int64_t rc_now = exec_incref_buf((parakeet_exec_heap_buf_t*)bf->hdr);
          bf->refcnt = (int32_t)rc_now;
        }
        break;
      }
      case 16: { /* CALL_WORKER */
        if (op->n_args > 64) {
          exec_cleanup_owned(b_slots, plan->n_b_slots);
          return -8;
        }
        int32_t na = op->n_args;
        for (int32_t k = 0; k < na; ++k) {
          int32_t s = plan->arg_pool[op->arg_offset + k];
          uint8_t kd = plan->arg_kinds[op->arg_offset + k];
          if (kd == 0) tmp_ptrs[k] = (void*)&i_slots[s];
          else if (kd == 1) tmp_ptrs[k] = (void*)&f_slots[s];
          else tmp_ptrs[k] = b_slots[s].data;
        }
        int32_t rc = 0;
        if (op->ptr) {
          rc = ((direct_worker_fn_t)op->ptr)(tmp_ptrs);
        } else if (cbs && cbs->worker_cb) {
          rc = ((worker_cb_t)cbs->worker_cb)(op->aux, tmp_ptrs, na, cbs->user_ctx);
        } else {
          exec_cleanup_owned(b_slots, plan->n_b_slots);
          return -3;
        }
        if (rc != 0) {
          exec_cleanup_owned(b_slots, plan->n_b_slots);
          return rc;
        }
        break;
      }
      case 17: { /* LAUNCH_CUDA: a = grid_slot, b = block_slot, c = smem_slot, aux = k_id */
        if (!cbs || !cbs->cuda_launch_cb) {
          exec_cleanup_owned(b_slots, plan->n_b_slots);
          return -4;
        }
        if (op->n_args > 64) {
          exec_cleanup_owned(b_slots, plan->n_b_slots);
          return -8;
        }
        int32_t na = op->n_args;
        for (int32_t k = 0; k < na; ++k) {
          int32_t s = plan->arg_pool[op->arg_offset + k];
          uint8_t kd = plan->arg_kinds[op->arg_offset + k];
          if (kd == 0) tmp_ptrs[k] = (void*)&i_slots[s];
          else if (kd == 1) tmp_ptrs[k] = (void*)&f_slots[s];
          else tmp_ptrs[k] = b_slots[s].data;
        }
        int64_t grid = (op->a >= 0) ? i_slots[op->a] : op->imm_i64;
        int64_t blk = (op->b >= 0) ? i_slots[op->b] : 256;
        int64_t smem = (op->c >= 0) ? i_slots[op->c] : 0;
        int32_t rc = ((cuda_launch_cb_t)cbs->cuda_launch_cb)(
            op->aux, grid, blk, smem, tmp_ptrs, na, cbs->user_ctx);
        if (rc != 0) {
          exec_cleanup_owned(b_slots, plan->n_b_slots);
          return rc;
        }
        break;
      }
      case 18: { /* CALL_BLAS */
        if (!cbs || !cbs->blas_cb) {
          exec_cleanup_owned(b_slots, plan->n_b_slots);
          return -5;
        }
        if (op->n_args > 64) {
          exec_cleanup_owned(b_slots, plan->n_b_slots);
          return -8;
        }
        int32_t na = op->n_args;
        for (int32_t k = 0; k < na; ++k) {
          int32_t s = plan->arg_pool[op->arg_offset + k];
          uint8_t kd = plan->arg_kinds[op->arg_offset + k];
          if (kd == 0) tmp_ptrs[k] = (void*)&i_slots[s];
          else if (kd == 1) tmp_ptrs[k] = (void*)&f_slots[s];
          else tmp_ptrs[k] = b_slots[s].data;
        }
        int32_t rc = ((blas_cb_t)cbs->blas_cb)(op->aux, tmp_ptrs, na, cbs->user_ctx);
        if (rc != 0) {
          exec_cleanup_owned(b_slots, plan->n_b_slots);
          return rc;
        }
        break;
      }
      case 19: { /* CALL_SUBPLAN: aux = subplan index, arg_pool = [in_slots..., out_slots...] */
        if (op->aux < 0 || op->aux >= plan->n_subplans || !plan->subplans) {
          exec_cleanup_owned(b_slots, plan->n_b_slots);
          return -6;
        }
        const parakeet_exec_plan_t* sub = plan->subplans[op->aux];
        int64_t sub_i_stack[128];
        double sub_f_stack[64];
        parakeet_exec_buf_t sub_b_stack[64];
        int64_t* sub_i = sub_i_stack;
        double* sub_f = sub_f_stack;
        parakeet_exec_buf_t* sub_b = sub_b_stack;
        int alloc_i = 0, alloc_f = 0, alloc_b = 0;
        if (sub->n_i_slots > 128) {
          sub_i = (int64_t*)calloc((size_t)sub->n_i_slots, sizeof(int64_t));
          alloc_i = 1;
        } else {
          memset(sub_i_stack, 0, (size_t)(sub->n_i_slots > 0 ? sub->n_i_slots : 1) * sizeof(int64_t));
        }
        if (sub->n_f_slots > 64) {
          sub_f = (double*)calloc((size_t)sub->n_f_slots, sizeof(double));
          alloc_f = 1;
        } else {
          memset(sub_f_stack, 0, (size_t)(sub->n_f_slots > 0 ? sub->n_f_slots : 1) * sizeof(double));
        }
        if (sub->n_b_slots > 64) {
          sub_b = (parakeet_exec_buf_t*)calloc((size_t)sub->n_b_slots, sizeof(parakeet_exec_buf_t));
          alloc_b = 1;
        } else {
          memset(sub_b_stack, 0, (size_t)(sub->n_b_slots > 0 ? sub->n_b_slots : 1) * sizeof(parakeet_exec_buf_t));
        }
        if (!sub_i || !sub_f || !sub_b) {
          if (alloc_i) free(sub_i);
          if (alloc_f) free(sub_f);
          if (alloc_b) free(sub_b);
          exec_cleanup_owned(b_slots, plan->n_b_slots);
          return -2;
        }
        for (int32_t j = 0; j < sub->n_b_slots; ++j) sub_b[j].ext_idx = -1;
        int32_t n_in = op->a;
        int32_t n_out = op->b;
        int32_t si = 0, sf = 0, sb = 0;
        for (int32_t k = 0; k < n_in; ++k) {
          int32_t s = plan->arg_pool[op->arg_offset + k];
          uint8_t kd = plan->arg_kinds[op->arg_offset + k];
          if (kd == 0 && si < sub->n_i_slots) sub_i[si++] = i_slots[s];
          else if (kd == 1 && sf < sub->n_f_slots) sub_f[sf++] = f_slots[s];
          else if (kd == 2 && sb < sub->n_b_slots) {
            sub_b[sb] = b_slots[s];
            sub_b[sb].owned = 0;
            sb++;
          }
        }
        int32_t rc = parakeet_exec_run(sub, sub_i, sub_f, sub_b, cbs, err_out);
        if (rc != 0) {
          if (alloc_i) free(sub_i);
          if (alloc_f) free(sub_f);
          if (alloc_b) free(sub_b);
          exec_cleanup_owned(b_slots, plan->n_b_slots);
          return rc;
        }
        if (n_out != sub->n_outs || (n_out > 0 && (!sub->out_slots || !sub->out_kinds))) {
          exec_cleanup_owned(sub_b, sub->n_b_slots);
          if (alloc_i) free(sub_i);
          if (alloc_f) free(sub_f);
          if (alloc_b) free(sub_b);
          exec_cleanup_owned(b_slots, plan->n_b_slots);
          return -9;
        }
        for (int32_t k = 0; k < n_out; ++k) {
          int32_t dst_s = plan->arg_pool[op->arg_offset + n_in + k];
          uint8_t dst_kd = plan->arg_kinds[op->arg_offset + n_in + k];
          int32_t src_s = sub->out_slots[k];
          uint8_t src_kd = sub->out_kinds[k];
          if (dst_kd != src_kd) {
            exec_cleanup_owned(sub_b, sub->n_b_slots);
            if (alloc_i) free(sub_i);
            if (alloc_f) free(sub_f);
            if (alloc_b) free(sub_b);
            exec_cleanup_owned(b_slots, plan->n_b_slots);
            return -9;
          }
          if (dst_kd == 0) {
            i_slots[dst_s] = sub_i[src_s];
          } else if (dst_kd == 1) {
            f_slots[dst_s] = sub_f[src_s];
          } else {
            b_slots[dst_s] = sub_b[src_s];
            sub_b[src_s].owned = 0;
          }
        }
        exec_cleanup_owned(sub_b, sub->n_b_slots);
        if (alloc_i) free(sub_i);
        if (alloc_f) free(sub_f);
        if (alloc_b) free(sub_b);
        break;
      }
      case 20: /* RETURN */
        return 0;
      case 21: /* MOV_BUF: subop 0 = MOVE ownership, subop 1 = COPY_REF */
        b_slots[op->dst] = b_slots[op->a];
        if (op->subop == 1) {
          b_slots[op->dst].owned = (b_slots[op->a].hdr != NULL) ? 1 : 0;
        } else if (op->dst != op->a) {
          b_slots[op->a].owned = 0;
        }
        break;
      default:
        exec_cleanup_owned(b_slots, plan->n_b_slots);
        return -7;
    }
  }
  return 0;
}

PARAKEET_EXEC_EXPORT int32_t parakeet_exec_run_abi(
    const parakeet_exec_abi_t* abi,
    const int64_t* ia,
    const double* fa,
    int64_t* io,
    double* fo,
    int64_t* eo) {
  if (!abi || !abi->plan) {
    if (eo) { eo[0] = -1; eo[1] = 0; eo[2] = 0; eo[3] = 0; eo[4] = 0; }
    return 1;
  }
  const parakeet_exec_plan_t* plan = abi->plan;
  int64_t i_stack[128];
  double f_stack[64];
  parakeet_exec_buf_t b_stack[64];
  int64_t* i_slots = i_stack;
  double* f_slots = f_stack;
  parakeet_exec_buf_t* b_slots = b_stack;
  int alloc_i = 0, alloc_f = 0, alloc_b = 0;

  if (plan->n_i_slots > 128) {
    i_slots = (int64_t*)calloc((size_t)plan->n_i_slots, sizeof(int64_t));
    alloc_i = 1;
  } else {
    memset(i_stack, 0, (size_t)(plan->n_i_slots > 0 ? plan->n_i_slots : 1) * sizeof(int64_t));
  }
  if (plan->n_f_slots > 64) {
    f_slots = (double*)calloc((size_t)plan->n_f_slots, sizeof(double));
    alloc_f = 1;
  } else {
    memset(f_stack, 0, (size_t)(plan->n_f_slots > 0 ? plan->n_f_slots : 1) * sizeof(double));
  }
  if (plan->n_b_slots > 64) {
    b_slots = (parakeet_exec_buf_t*)calloc((size_t)plan->n_b_slots, sizeof(parakeet_exec_buf_t));
    alloc_b = 1;
  } else {
    memset(b_stack, 0, (size_t)(plan->n_b_slots > 0 ? plan->n_b_slots : 1) * sizeof(parakeet_exec_buf_t));
  }
  if (!i_slots || !f_slots || !b_slots) {
    if (alloc_i) free(i_slots);
    if (alloc_f) free(f_slots);
    if (alloc_b) free(b_slots);
    if (eo) { eo[0] = -1; eo[1] = 0; eo[2] = 0; eo[3] = 0; eo[4] = 0; }
    return 1;
  }
  for (int32_t j = 0; j < plan->n_b_slots; ++j) b_slots[j].ext_idx = -1;

  for (int32_t k = 0; k < abi->n_in_i; ++k) {
    i_slots[abi->in_i_dst[k]] = ia[abi->in_i_src[k]];
  }
  for (int32_t k = 0; k < abi->n_in_f; ++k) {
    f_slots[abi->in_f_dst[k]] = fa[abi->in_f_src[k]];
  }
  for (int32_t k = 0; k < abi->n_in_b; ++k) {
    int32_t pos = abi->in_b_ia_pos[k];
    int32_t dst = abi->in_b_dst[k];
    b_slots[dst].data = (void*)(intptr_t)ia[pos];
    b_slots[dst].nbytes = ia[pos + 1];
    b_slots[dst].refcnt = 1;
    b_slots[dst].owned = 0;
    b_slots[dst].hdr = NULL;
    b_slots[dst].ext_idx = k;
    b_slots[dst].pad = 0;
  }

  parakeet_exec_error_t err;
  memset(&err, 0, sizeof(err));
  int32_t rc = parakeet_exec_run(plan, i_slots, f_slots, b_slots, NULL, &err);
  if (rc != 0) {
    if (eo) {
      if (err.err_id < 0) {
        eo[0] = -1;
        eo[1] = err.args[0];
        eo[2] = err.args[1];
        eo[3] = 0;
        eo[4] = 0;
      } else if (err.err_id > 0) {
        eo[0] = (int64_t)(err.err_id - 1);
        eo[1] = err.args[0];
        eo[2] = err.args[1];
        eo[3] = err.args[2];
        eo[4] = err.args[3];
      } else {
        eo[0] = -1;
        eo[1] = 0;
        eo[2] = 0;
        eo[3] = 0;
        eo[4] = 0;
      }
    }
    if (alloc_i) free(i_slots);
    if (alloc_f) free(f_slots);
    if (alloc_b) free(b_slots);
    return 1;
  }

  for (int32_t k = 0; k < abi->n_out_i; ++k) {
    io[abi->out_i_dst[k]] = i_slots[abi->out_i_src[k]];
  }
  for (int32_t k = 0; k < abi->n_out_f; ++k) {
    fo[abi->out_f_dst[k]] = f_slots[abi->out_f_src[k]];
  }
  for (int32_t k = 0; k < abi->n_out_b; ++k) {
    int32_t bs = abi->out_b_src[k];
    int32_t pos = abi->out_b_io_pos[k];
    if (b_slots[bs].ext_idx >= 0) {
      io[pos] = 1;
      io[pos + 1] = (int64_t)b_slots[bs].ext_idx;
      io[pos + 2] = (int64_t)(intptr_t)b_slots[bs].data;
    } else if (b_slots[bs].hdr != NULL) {
      io[pos] = 0;
      io[pos + 1] = (int64_t)(intptr_t)b_slots[bs].hdr;
      io[pos + 2] = (int64_t)(intptr_t)b_slots[bs].data;
      b_slots[bs].owned = 0;
    } else {
      parakeet_exec_heap_buf_t* empty_h = exec_alloc_heap_buf(0, 0);
      if (!empty_h) {
        exec_cleanup_owned(b_slots, plan->n_b_slots);
        if (alloc_i) free(i_slots);
        if (alloc_f) free(f_slots);
        if (alloc_b) free(b_slots);
        if (eo) { eo[0] = -1; eo[1] = 0; eo[2] = 1; eo[3] = 0; eo[4] = 0; }
        return 1;
      }
      io[pos] = 0;
      io[pos + 1] = (int64_t)(intptr_t)empty_h;
      io[pos + 2] = (int64_t)(intptr_t)empty_h->data;
    }
  }

  exec_cleanup_owned(b_slots, plan->n_b_slots);
  if (alloc_i) free(i_slots);
  if (alloc_f) free(f_slots);
  if (alloc_b) free(b_slots);
  return 0;
}

PARAKEET_EXEC_EXPORT int32_t parakeet_exec_abi_version(void) { return 1; }
PARAKEET_EXEC_EXPORT int32_t parakeet_exec_op_sizeof(void) { return (int32_t)sizeof(parakeet_exec_op_t); }
PARAKEET_EXEC_EXPORT int32_t parakeet_exec_buf_sizeof(void) { return (int32_t)sizeof(parakeet_exec_buf_t); }
PARAKEET_EXEC_EXPORT int32_t parakeet_exec_plan_sizeof(void) { return (int32_t)sizeof(parakeet_exec_plan_t); }
PARAKEET_EXEC_EXPORT int32_t parakeet_exec_abi_sizeof(void) { return (int32_t)sizeof(parakeet_exec_abi_t); }
PARAKEET_EXEC_EXPORT void parakeet_exec_free_buf(void* p) { exec_aligned_free(p); }
PARAKEET_EXEC_EXPORT void parakeet_exec_decref_buf(void* hdr) { exec_decref_buf((parakeet_exec_heap_buf_t*)hdr); }
"""

_EXEC_LIB_LOCK = threading.Lock()
_EXEC_LIBS: dict[tuple[str, str], tuple[ctypes.CDLL, Path]] = {}


def _core_exec_dir() -> Path:
  """Return ``PARAKEET_CACHE_DIR/core/`` (using ``toolchain.core_cache_dir`` when available)."""
  fn = getattr(toolchain, "core_cache_dir", None)
  if callable(fn):
    d = Path(fn())
  else:
    d = Path(toolchain.cache_dir()) / "core"
  d.mkdir(parents=True, exist_ok=True)
  return d


def _executor_cache_key(tc: toolchain.Toolchain) -> str:
  return hashlib.sha256("\0".join([HOST_PLAN_EXEC_C_SOURCE, toolchain.toolchain_fingerprint(tc)]).encode()).hexdigest()[
    :24
  ]


def load_host_plan_executor(*, force_rebuild: bool = False) -> tuple[ctypes.CDLL, Path]:
  """Load (compiling once on first use) ``parakeet_host_plan_exec`` from ``PARAKEET_CACHE_DIR/core/``."""
  cdir = _core_exec_dir()
  tc = toolchain.get_toolchain()
  key = _executor_cache_key(tc)
  cache_id = (str(cdir.resolve()), key)
  ext = getattr(tc, "ext", ".so")
  so_path = cdir / f"parakeet_host_plan_exec_{key}{ext}"

  with _EXEC_LIB_LOCK:
    if not force_rebuild:
      hit = _EXEC_LIBS.get(cache_id)
      if hit is not None and hit[1].exists():
        return hit[0], cdir / hit[1].name

    if force_rebuild and so_path.exists():
      so_path.unlink(missing_ok=True)

    if not so_path.exists():
      try:
        built = Path(
          toolchain.compile_shared(
            HOST_PLAN_EXEC_C_SOURCE,
            tag="host_plan_exec",
            namespace="core",
            output_path=so_path,
          )
        )
      except TypeError:
        built = Path(toolchain.compile_shared(HOST_PLAN_EXEC_C_SOURCE, tag=f"host_plan_exec_{key}"))
        if built != so_path:
          tmp_so = cdir / f".tmp_parakeet_host_plan_exec_{key}_{threading.get_ident()}{ext}"
          tmp_so.write_bytes(built.read_bytes())
          try:
            tmp_so.replace(so_path)
          except OSError:
            tmp_so.unlink(missing_ok=True)
            if not so_path.exists():
              raise
        built = so_path
      so_path = built

    lib = toolchain.load(so_path)
    lib.parakeet_exec_run.restype = ctypes.c_int32
    lib.parakeet_exec_run.argtypes = [
      ctypes.POINTER(ParakeetExecPlanC),
      ctypes.POINTER(ctypes.c_int64),
      ctypes.POINTER(ctypes.c_double),
      ctypes.POINTER(ParakeetExecBuf),
      ctypes.POINTER(ParakeetExecCallbacks),
      ctypes.POINTER(ParakeetExecError),
    ]
    lib.parakeet_exec_run_abi.restype = ctypes.c_int32
    lib.parakeet_exec_run_abi.argtypes = [
      ctypes.POINTER(ParakeetExecAbiPlanC),
      ctypes.c_void_p,
      ctypes.c_void_p,
      ctypes.c_void_p,
      ctypes.c_void_p,
      ctypes.c_void_p,
    ]
    lib.parakeet_exec_abi_version.restype = ctypes.c_int32
    lib.parakeet_exec_abi_version.argtypes = []
    lib.parakeet_exec_op_sizeof.restype = ctypes.c_int32
    lib.parakeet_exec_op_sizeof.argtypes = []
    lib.parakeet_exec_buf_sizeof.restype = ctypes.c_int32
    lib.parakeet_exec_buf_sizeof.argtypes = []
    lib.parakeet_exec_plan_sizeof.restype = ctypes.c_int32
    lib.parakeet_exec_plan_sizeof.argtypes = []
    lib.parakeet_exec_abi_sizeof.restype = ctypes.c_int32
    lib.parakeet_exec_abi_sizeof.argtypes = []
    lib.parakeet_exec_free_buf.restype = None
    lib.parakeet_exec_free_buf.argtypes = [ctypes.c_void_p]
    lib.parakeet_exec_decref_buf.restype = None
    lib.parakeet_exec_decref_buf.argtypes = [ctypes.c_void_p]
    assert lib.parakeet_exec_op_sizeof() == ctypes.sizeof(ParakeetExecOp)
    assert lib.parakeet_exec_buf_sizeof() == ctypes.sizeof(ParakeetExecBuf)
    assert lib.parakeet_exec_plan_sizeof() == ctypes.sizeof(ParakeetExecPlanC)
    assert lib.parakeet_exec_abi_sizeof() == ctypes.sizeof(ParakeetExecAbiPlanC)
    _EXEC_LIBS[cache_id] = (lib, so_path)
    return lib, so_path


def _reset_host_plan_executor_cache(*, unload: bool = False) -> None:
  with _EXEC_LIB_LOCK:
    items = list(_EXEC_LIBS.values())
    _EXEC_LIBS.clear()
  if unload and sys.platform == "win32":
    kernel32 = getattr(getattr(ctypes, "windll", None), "kernel32", None)
    if kernel32 is not None:
      free_lib = kernel32.FreeLibrary
      free_lib.argtypes = [ctypes.c_void_p]
      free_lib.restype = ctypes.c_int
      for lib, _ in items:
        handle = getattr(lib, "_handle", None)
        if handle:
          try:
            free_lib(ctypes.c_void_p(handle))
          except Exception:
            pass


# ---------------------------------------------------------------------------
# Python IR -> Flat HostPlan Bytecode Compiler & Runtime Runner
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArrayResultDesc:
  """Runtime slot descriptor for one ``ir.ArrayResult`` returned by a :class:`HostPlan`."""

  buf_slot: int
  offset_slot: int
  shape_slots: tuple[int, ...]
  stride_slots: tuple[int, ...]
  elt: ScalarType


def _reconstruct_array_result(
  bf: ParakeetExecBuf,
  desc: ArrayResultDesc,
  i_slots: Any,
) -> np.ndarray:
  np_dt = np.dtype(desc.elt.dtype)
  itemsize = np_dt.itemsize
  offset = int(i_slots[desc.offset_slot])
  shape = tuple(int(i_slots[s]) for s in desc.shape_slots)
  elem_strides = tuple(int(i_slots[s]) for s in desc.stride_slots)
  if any(d < 0 for d in shape):
    raise ValueError(f"negative dimension in ArrayResult shape {shape}")
  if any(d == 0 for d in shape):
    return np.empty(shape, dtype=np_dt)
  min_idx = offset
  max_idx = offset
  for d, st in zip(shape, elem_strides, strict=True):
    span = (d - 1) * st
    if span < 0:
      min_idx += span
    else:
      max_idx += span
  nbytes = int(bf.nbytes)
  if not bf.data or min_idx < 0 or (max_idx + 1) * itemsize > nbytes:
    raise ValueError(
      f"ArrayResult view (offset={offset}, shape={shape}, strides={elem_strides}, itemsize={itemsize}) "
      f"is out of bounds for backing buffer of {nbytes} bytes"
    )
  byte_strides = tuple(st * itemsize for st in elem_strides)
  base_u8 = np.ctypeslib.as_array((ctypes.c_uint8 * nbytes).from_address(int(bf.data)))
  view = np.ndarray(
    shape=shape,
    dtype=np_dt,
    buffer=base_u8,
    offset=offset * itemsize,
    strides=byte_strides,
  )
  return np.array(view, copy=True)


@dataclass
class _CallbackBoundary:
  """Per-invocation exception boundary shared by all native ctypes callbacks in ``HostPlan.run``."""

  plan_name: str
  first_exc: BaseException | None = None

  def invoke(self, fn: Callable[[], Any]) -> int:
    if self.first_exc is not None:
      return _CALLBACK_EXCEPTION_RC
    try:
      raw_rc = fn()
      rc_val = operator.index(raw_rc)
      if rc_val < _INT32_MIN or rc_val > _INT32_MAX:
        raise OverflowError(f"HostPlan `{self.plan_name}` callback status {rc_val} out of int32 range")
      return rc_val
    except BaseException as exc:  # noqa: BLE001 - capture every Python exception before returning to C
      if self.first_exc is None:
        self.first_exc = exc
      return _CALLBACK_EXCEPTION_RC


def _decode_arg_ptrs(arg_ptrs: Any, n: int) -> list[int]:
  if n == 0:
    return []
  if not arg_ptrs:
    raise ValueError("HostPlan callback received NULL arg_ptrs for nonzero argument count")
  ptrs = ctypes.cast(arg_ptrs, ctypes.POINTER(ctypes.c_void_p))
  return [int(ptrs[i] or 0) for i in range(n)]


@dataclass
class HostPlan:
  """Compiled loop-free host command buffer executable via ``parakeet_host_plan_exec`` with 0 gcc calls."""

  name: str
  ops: list[ParakeetExecOp]
  arg_pool: list[int]
  arg_kinds: list[int]
  n_i_slots: int
  n_f_slots: int
  n_b_slots: int
  param_slots: list[tuple[str, int, int, ScalarType | None]]  # (name, kind, slot, elt_type)
  result_slots: list[tuple[int, int, ScalarType | None]]  # (kind, slot, elt_type)
  errors: list[ir.ErrorInfo]
  subplans: list[HostPlan] = field(default_factory=list)
  kernel_specs: list[dict[str, Any]] = field(default_factory=list)
  result_descs: list[ArrayResultDesc | None] = field(default_factory=list)
  var_slots: dict[int, tuple[int, int]] = field(default_factory=dict, repr=False)
  _c_plan: ParakeetExecPlanC | None = field(default=None, repr=False)
  _keepalive: list[Any] = field(default_factory=list, repr=False)
  _kernel_dispatches: list[tuple[str, int, int, tuple[int, ...]]] = field(default_factory=list, repr=False)

  @property
  def has_kernels(self) -> bool:
    return any(op.opcode in (OP_CALL_WORKER, OP_LAUNCH_CUDA, OP_CALL_BLAS) for op in self.ops) or any(
      sp.has_kernels for sp in self.subplans
    )

  def _validate_kernel_dispatches(self, dispatches: Sequence[tuple[str, int, int, tuple[int, ...]]]) -> None:
    specs = self.kernel_specs
    n_specs = len(specs)
    for owner, kid, na, kinds in dispatches:
      if not (0 <= kid < n_specs):
        raise ValueError(
          f"HostPlan `{self.name}` (in `{owner}`): unknown kernel id {kid} (registered kernels: {n_specs})"
        )
      spec = specs[kid]
      spec_id = spec.get("id", kid)
      if int(spec_id) != kid:
        raise ValueError(f"HostPlan `{self.name}` (in `{owner}`): kernel descriptor id mismatch ({spec_id} != {kid})")
      expected_na = int(spec["n_args"])
      if expected_na != na:
        raise ValueError(
          f"HostPlan `{self.name}` (in `{owner}`): kernel {kid} arg count mismatch "
          f"(op has {na}, descriptor has {expected_na})"
        )
      spec_kinds = spec.get("arg_kinds")
      if spec_kinds is not None and tuple(int(k) for k in spec_kinds) != kinds:
        raise ValueError(
          f"HostPlan `{self.name}` (in `{owner}`): kernel {kid} arg layout mismatch "
          f"(op has {kinds}, descriptor has {tuple(int(k) for k in spec_kinds)})"
        )

  def _collect_and_validate_dispatches(self) -> list[tuple[str, int, int, tuple[int, ...]]]:
    dispatches: list[tuple[str, int, int, tuple[int, ...]]] = []
    visited: set[int] = set()

    def _walk(plan: HostPlan) -> None:
      pid = id(plan)
      if pid in visited:
        return
      visited.add(pid)
      n_pool = len(plan.arg_pool)
      n_kinds = len(plan.arg_kinds)

      def _check_arg_slice(pc: int, label: str, off: int, na: int) -> tuple[int, ...]:
        if na < 0 or na > MAX_CALLBACK_ARGS:
          raise ValueError(f"HostPlan `{self.name}` (in `{plan.name}` op {pc}): invalid {label} arg count {na}")
        if off < 0 or off + na > n_pool or off + na > n_kinds:
          raise ValueError(
            f"HostPlan `{self.name}` (in `{plan.name}` op {pc}): {label} arg slice [{off}:{off + na}] out of bounds"
          )
        kinds_list: list[int] = []
        for k in range(na):
          kd = int(plan.arg_kinds[off + k])
          sl = int(plan.arg_pool[off + k])
          if kd == ARG_I64:
            limit = plan.n_i_slots
          elif kd == ARG_F64:
            limit = plan.n_f_slots
          elif kd == ARG_BUF:
            limit = plan.n_b_slots
          else:
            raise ValueError(f"HostPlan `{self.name}` (in `{plan.name}` op {pc}): invalid {label} arg kind {kd}")
          if sl < 0 or sl >= limit:
            raise ValueError(
              f"HostPlan `{self.name}` (in `{plan.name}` op {pc}): {label} arg slot {sl} out of bounds (limit {limit})"
            )
          kinds_list.append(kd)
        return tuple(kinds_list)

      for pc, op in enumerate(plan.ops):
        opc = int(op.opcode)
        if opc in (OP_CALL_WORKER, OP_LAUNCH_CUDA):
          na = int(op.n_args)
          off = int(op.arg_offset)
          kinds = _check_arg_slice(pc, "kernel", off, na)
          if opc == OP_CALL_WORKER and op.ptr:
            continue
          kid = int(op.aux)
          dispatches.append((plan.name, kid, na, kinds))
        elif opc == OP_CALL_BLAS:
          _check_arg_slice(pc, "BLAS", int(op.arg_offset), int(op.n_args))
        elif opc == OP_CALL_SUBPLAN:
          sidx = int(op.aux)
          if not (0 <= sidx < len(plan.subplans)):
            raise ValueError(f"HostPlan `{self.name}` (in `{plan.name}` op {pc}): unknown subplan index {sidx}")
          _walk(plan.subplans[sidx])
      for sp in plan.subplans:
        _walk(sp)

    _walk(self)
    self._validate_kernel_dispatches(dispatches)
    return dispatches

  def _validate_kernel_call(self, kid: int, na: int) -> int:
    if not (0 <= kid < len(self.kernel_specs)):
      raise ValueError(
        f"HostPlan `{self.name}`: unknown kernel id {kid} (registered kernels: {len(self.kernel_specs)})"
      )
    spec = self.kernel_specs[kid]
    spec_id = spec.get("id", kid)
    if int(spec_id) != kid:
      raise ValueError(f"HostPlan `{self.name}`: kernel descriptor id mismatch ({spec_id} != {kid})")
    expected_na = int(spec["n_args"])
    if na != expected_na:
      raise ValueError(
        f"HostPlan `{self.name}`: kernel {kid} arg count mismatch (runtime {na} != descriptor {expected_na})"
      )
    if na < 0 or na > MAX_CALLBACK_ARGS:
      raise ValueError(f"HostPlan `{self.name}`: kernel {kid} invalid arg count {na}")
    return expected_na

  def disassemble(self) -> str:
    lines = [
      f"/* HostPlan `{self.name}` ({len(self.ops)} ops, "
      f"i_slots={self.n_i_slots}, f_slots={self.n_f_slots}, b_slots={self.n_b_slots}) */"
    ]
    for pc, op in enumerate(self.ops):
      oname = _OP_NAMES.get(op.opcode, f"OP_{op.opcode}")
      lines.append(
        f"  {pc:4d}: {oname} sub={op.subop} dst={op.dst} a={op.a} b={op.b} c={op.c} "
        f"aux={op.aux} imm_i={op.imm_i64} imm_f={op.imm_f64}"
      )
    return "\n".join(lines) + "\n"

  def _materialize_c_plan(self, *, validate: bool = True) -> ParakeetExecPlanC:
    if self._c_plan is not None:
      if validate and self._kernel_dispatches:
        self._validate_kernel_dispatches(self._kernel_dispatches)
      return self._c_plan
    dispatches = self._collect_and_validate_dispatches() if validate else []
    ops_arr = (ParakeetExecOp * max(1, len(self.ops)))(*self.ops)
    ap_arr = (ctypes.c_int32 * max(1, len(self.arg_pool)))(*self.arg_pool)
    ak_arr = (ctypes.c_uint8 * max(1, len(self.arg_kinds)))(*self.arg_kinds)
    sub_c_plans = [sp._materialize_c_plan(validate=False) for sp in self.subplans]
    sub_ptrs = (ctypes.c_void_p * max(1, len(sub_c_plans)))(*(ctypes.addressof(sc) for sc in sub_c_plans))
    out_slots_list = [slot for _, slot, _ in self.result_slots]
    out_kinds_list = [kind for kind, _, _ in self.result_slots]
    out_slots_arr = (ctypes.c_int32 * max(1, len(out_slots_list)))(*out_slots_list)
    out_kinds_arr = (ctypes.c_uint8 * max(1, len(out_kinds_list)))(*out_kinds_list)
    c_plan = ParakeetExecPlanC(
      ops=ctypes.addressof(ops_arr),
      n_ops=len(self.ops),
      n_i_slots=self.n_i_slots,
      n_f_slots=self.n_f_slots,
      n_b_slots=self.n_b_slots,
      arg_pool=ctypes.addressof(ap_arr),
      arg_kinds=ctypes.addressof(ak_arr),
      subplans=ctypes.addressof(sub_ptrs) if sub_c_plans else 0,
      n_subplans=len(sub_c_plans),
      n_outs=len(self.result_slots),
      out_slots=ctypes.addressof(out_slots_arr) if out_slots_list else 0,
      out_kinds=ctypes.addressof(out_kinds_arr) if out_kinds_list else 0,
    )
    self._keepalive = [ops_arr, ap_arr, ak_arr, sub_c_plans, sub_ptrs, out_slots_arr, out_kinds_arr]
    self._kernel_dispatches = dispatches
    self._c_plan = c_plan
    return c_plan

  def run(
    self,
    args: Sequence[Any],
    *,
    worker_cb: Callable[[int, list[int]], int] | None = None,
    cuda_launch_cb: Callable[[int, int, int, int, list[int]], int] | None = None,
    blas_cb: Callable[[int, list[int]], int] | None = None,
    chunk_len: int | None = None,
  ) -> tuple[Any, ...]:
    """Execute this host plan inside ``parakeet_host_plan_exec`` (0 ms gcc, <2 us native dispatch)."""
    lib, _ = load_host_plan_executor()
    c_plan = self._materialize_c_plan(validate=True)
    i_slots = (ctypes.c_int64 * max(1, self.n_i_slots))()
    f_slots = (ctypes.c_double * max(1, self.n_f_slots))()
    b_slots = (ParakeetExecBuf * max(1, self.n_b_slots))()
    for j in range(max(1, self.n_b_slots)):
      b_slots[j].ext_idx = -1
    keep_arrs: list[np.ndarray] = []

    if len(args) != len(self.param_slots):
      raise TypeError(f"{self.name}: expected {len(self.param_slots)} args, got {len(args)}")
    for val, (pname, kind, slot, _elt) in zip(args, self.param_slots, strict=True):
      if kind == ARG_I64:
        is_chunk_param = pname == "n_c" or pname.startswith("n_c_")
        i_slots[slot] = int(chunk_len if (chunk_len is not None and is_chunk_param) else val)
      elif kind == ARG_F64:
        f_slots[slot] = float(val)
      else:
        arr = np.ascontiguousarray(val)
        keep_arrs.append(arr)
        b_slots[slot] = ParakeetExecBuf(
          data=arr.ctypes.data, nbytes=arr.nbytes, refcnt=1, owned=0, hdr=0, ext_idx=-1, pad=0
        )

    boundary = _CallbackBoundary(self.name)
    cb_refs: list[Any] = []
    w_ptr = 0
    cu_ptr = 0
    bl_ptr = 0
    if worker_cb is not None:

      @WORKER_CB_T
      def _wcb(wid, arg_ptrs, na, _ctx):
        def _call():
          kid = int(wid)
          n = self._validate_kernel_call(kid, int(na))
          return worker_cb(kid, _decode_arg_ptrs(arg_ptrs, n))

        return boundary.invoke(_call)

      cb_refs.append(_wcb)
      w_ptr = ctypes.cast(_wcb, ctypes.c_void_p).value or 0
    if cuda_launch_cb is not None:

      @CUDA_LAUNCH_CB_T
      def _cucb(kid, grid, blk, smem, arg_ptrs, na, _ctx):
        def _call():
          k = int(kid)
          n = self._validate_kernel_call(k, int(na))
          return cuda_launch_cb(k, int(grid), int(blk), int(smem), _decode_arg_ptrs(arg_ptrs, n))

        return boundary.invoke(_call)

      cb_refs.append(_cucb)
      cu_ptr = ctypes.cast(_cucb, ctypes.c_void_p).value or 0
    if blas_cb is not None:

      @BLAS_CB_T
      def _blcb(bid, arg_ptrs, na, _ctx):
        def _call():
          n = int(na)
          if n < 0 or n > MAX_CALLBACK_ARGS:
            raise ValueError(f"HostPlan `{self.name}`: invalid BLAS arg count {n}")
          return blas_cb(int(bid), _decode_arg_ptrs(arg_ptrs, n))

        return boundary.invoke(_call)

      cb_refs.append(_blcb)
      bl_ptr = ctypes.cast(_blcb, ctypes.c_void_p).value or 0

    cbs = ParakeetExecCallbacks(worker_cb=w_ptr, cuda_launch_cb=cu_ptr, blas_cb=bl_ptr, user_ctx=0)
    err = ParakeetExecError()
    outs: list[Any] = []
    try:
      rc = lib.parakeet_exec_run(ctypes.byref(c_plan), i_slots, f_slots, b_slots, ctypes.byref(cbs), ctypes.byref(err))
      if boundary.first_exc is not None:
        exc = boundary.first_exc
        boundary.first_exc = None
        raise exc
      if rc != 0:
        eid = int(err.err_id)
        if eid < 0:
          raise MemoryError(
            f"{self.name}: could not allocate an array of {int(err.args[0])} elements of {int(err.args[1])} bytes"
          )
        if 1 <= eid <= len(self.errors):
          einfo = self.errors[eid - 1]
          raise make_runtime_error(einfo, [int(err.args[k]) for k in range(4)])
        raise RuntimeError(f"HostPlan `{self.name}` execution failed with rc={rc}")

      descs = self.result_descs if len(self.result_descs) == len(self.result_slots) else [None] * len(self.result_slots)
      for (kind, slot, elt), desc in zip(self.result_slots, descs, strict=True):
        if kind == ARG_I64:
          outs.append(int(i_slots[slot]))
        elif kind == ARG_F64:
          outs.append(float(f_slots[slot]))
        elif desc is not None:
          outs.append(_reconstruct_array_result(b_slots[desc.buf_slot], desc, i_slots))
        else:
          bf = b_slots[slot]
          np_dt = np.dtype(elt.dtype) if elt is not None else np.dtype(np.float32)
          n_el = max(0, int(bf.nbytes) // max(1, np_dt.itemsize))
          out_arr = np.empty(n_el, dtype=np_dt)
          if bf.data and n_el > 0:
            ctypes.memmove(out_arr.ctypes.data, bf.data, n_el * np_dt.itemsize)
          outs.append(out_arr)
    finally:
      for slot_idx in range(self.n_b_slots):
        bf = b_slots[slot_idx]
        if bf.owned:
          if bf.hdr:
            lib.parakeet_exec_decref_buf(bf.hdr)
          elif bf.data:
            lib.parakeet_exec_free_buf(bf.data)
          b_slots[slot_idx].data = None
          b_slots[slot_idx].hdr = None
          b_slots[slot_idx].owned = 0
    return tuple(outs)


class _HostPlanBuilder:
  """Lowers one loop-free ``ir.Function`` into a flat :class:`HostPlan`."""

  def __init__(
    self,
    fn: ir.Function,
    *,
    kernel_dispatch: str = "cuda",
    is_subfunction: bool = False,
    errors: list[ir.ErrorInfo] | None = None,
    error_ids: dict[ir.ErrorInfo, int] | None = None,
    kernel_specs: list[dict[str, Any]] | None = None,
  ) -> None:
    self.fn = fn
    self.kernel_dispatch = kernel_dispatch
    self.is_subfunction = is_subfunction
    self.ops: list[ParakeetExecOp] = []
    self.arg_pool: list[int] = []
    self.arg_kinds: list[int] = []
    self.i_count = 0
    self.f_count = 0
    self.b_count = 0
    self.var_slot: dict[int, tuple[int, int]] = {}  # uid -> (kind, slot)
    self.errors: list[ir.ErrorInfo] = errors if errors is not None else []
    self.error_ids: dict[ir.ErrorInfo, int] = error_ids if error_ids is not None else {}
    self.kernel_specs: list[dict[str, Any]] = kernel_specs if kernel_specs is not None else []
    self.subplans: list[HostPlan] = []
    self.param_slots: list[tuple[str, int, int, ScalarType | None]] = []
    self.local_alloc_uids: set[int] = set()

  def _alloc_i(self) -> int:
    s = self.i_count
    self.i_count += 1
    return s

  def _alloc_f(self) -> int:
    s = self.f_count
    self.f_count += 1
    return s

  def _alloc_b(self) -> int:
    s = self.b_count
    self.b_count += 1
    return s

  def _push_args(self, items: Sequence[tuple[int, int]]) -> tuple[int, int]:
    off = len(self.arg_pool)
    for kd, sl in items:
      self.arg_kinds.append(kd)
      self.arg_pool.append(sl)
    return off, len(items)

  def _error_id(self, err: ir.ErrorInfo) -> int:
    eid = self.error_ids.get(err)
    if eid is None:
      self.errors.append(err)
      eid = len(self.errors)  # 1-based so 0 means OK
      self.error_ids[err] = eid
    return eid

  def _bind_var(self, v: ir.Var) -> tuple[int, int] | None:
    if isinstance(v.type, BufType):
      sl = (ARG_BUF, self._alloc_b())
    elif _is_supported_scalar_type(v.type):
      if v.type.kind == "f":
        sl = (ARG_F64, self._alloc_f())
      else:
        sl = (ARG_I64, self._alloc_i())
    else:
      return None
    self.var_slot[v.uid] = sl
    return sl

  def _emit_normalize_in_place(self, slot: tuple[int, int], t: ScalarType) -> None:
    kd, s = slot
    if kd == ARG_F64 and t.name == "float32":
      self.ops.append(ParakeetExecOp(opcode=OP_UNOP, subop=UN_ROUND_F32, dst=s, a=s))
    elif kd == ARG_I64:
      subop = _TRUNC_SUBOP_BY_NAME.get(t.name)
      if subop is not None:
        self.ops.append(ParakeetExecOp(opcode=OP_UNOP, subop=subop, dst=s, a=s))

  def _emit_cast(self, src: tuple[int, int], src_t: ScalarType, dst_t: ScalarType) -> tuple[int, int] | None:
    if not _is_supported_scalar_type(src_t) or not _is_supported_scalar_type(dst_t):
      return None
    if src_t.name == dst_t.name:
      return src
    sk, ss = src
    if dst_t.kind == "b":
      d = self._alloc_i()
      subop = UN_F64_TO_BOOL if sk == ARG_F64 else UN_TRUNC_BOOL
      self.ops.append(ParakeetExecOp(opcode=OP_UNOP, subop=subop, dst=d, a=ss))
      return (ARG_I64, d)
    if dst_t.kind == "f":
      if dst_t.name == "float32":
        d = self._alloc_f()
        subop = UN_ROUND_F32 if sk == ARG_F64 else UN_I64_TO_F32
        self.ops.append(ParakeetExecOp(opcode=OP_UNOP, subop=subop, dst=d, a=ss))
        return (ARG_F64, d)
      # dst_t.name == "float64"
      if sk == ARG_F64:
        return src
      d = self._alloc_f()
      self.ops.append(ParakeetExecOp(opcode=OP_UNOP, subop=UN_I64_TO_F64, dst=d, a=ss))
      return (ARG_F64, d)
    # dst_t.kind in ("i", "u") and dst_t.name != "uint64"
    cur_s = ss
    if sk == ARG_F64:
      cur_s = self._alloc_i()
      self.ops.append(ParakeetExecOp(opcode=OP_UNOP, subop=UN_F64_TO_I64, dst=cur_s, a=ss))
    trunc = _TRUNC_SUBOP_BY_NAME.get(dst_t.name)
    if trunc is not None:
      d = self._alloc_i()
      self.ops.append(ParakeetExecOp(opcode=OP_UNOP, subop=trunc, dst=d, a=cur_s))
      return (ARG_I64, d)
    return (ARG_I64, cur_s)

  def _eval_expr(self, e: ir.Expr) -> tuple[int, int] | None:
    if isinstance(e, ir.Var):
      if isinstance(e.type, ScalarType) and not _is_supported_scalar_type(e.type):
        return None
      return self.var_slot.get(e.uid)
    if isinstance(e, ir.Const):
      if not _is_supported_scalar_type(e.type):
        return None
      if e.type.kind == "f":
        val = float(np.float32(e.value)) if e.type.name == "float32" else float(e.value)
        s = self._alloc_f()
        self.ops.append(ParakeetExecOp(opcode=OP_CONST_F64, dst=s, imm_f64=val))
        return (ARG_F64, s)
      val_i = _normalize_const_int(int(e.value), e.type)
      s = self._alloc_i()
      self.ops.append(ParakeetExecOp(opcode=OP_CONST_I64, dst=s, imm_i64=val_i))
      return (ARG_I64, s)
    if isinstance(e, ir.Cast):
      if not _is_supported_scalar_type(e.arg.type) or not _is_supported_scalar_type(e.type):
        return None
      src = self._eval_expr(e.arg)
      if src is None:
        return None
      return self._emit_cast(src, e.arg.type, e.type)
    if isinstance(e, ir.Prim):
      if not _is_supported_scalar_type(e.type):
        return None
      if e.op == "neg" and len(e.args) == 1:
        at = e.args[0].type
        if not _is_supported_scalar_type(at) or at.name != e.type.name or at.kind == "b":
          return None
        a = self._eval_expr(e.args[0])
        if a is None:
          return None
        if at.kind == "f":
          d = self._alloc_f()
          subop = UN_NEG_F32 if at.name == "float32" else UN_NEG_F64
          self.ops.append(ParakeetExecOp(opcode=OP_UNOP, subop=subop, dst=d, a=a[1]))
          return (ARG_F64, d)
        d = self._alloc_i()
        self.ops.append(ParakeetExecOp(opcode=OP_UNOP, subop=UN_NEG_I64, dst=d, a=a[1]))
        trunc = _TRUNC_SUBOP_BY_NAME.get(e.type.name)
        if trunc is not None:
          d2 = self._alloc_i()
          self.ops.append(ParakeetExecOp(opcode=OP_UNOP, subop=trunc, dst=d2, a=d))
          return (ARG_I64, d2)
        return (ARG_I64, d)
      if e.op == "abs" and len(e.args) == 1:
        at = e.args[0].type
        if not _is_supported_scalar_type(at) or at.name != e.type.name or at.kind == "b":
          return None
        a = self._eval_expr(e.args[0])
        if a is None:
          return None
        if at.kind == "f":
          d = self._alloc_f()
          subop = UN_ABS_F32 if at.name == "float32" else UN_ABS_F64
          self.ops.append(ParakeetExecOp(opcode=OP_UNOP, subop=subop, dst=d, a=a[1]))
          return (ARG_F64, d)
        if at.kind == "u":
          return a
        d = self._alloc_i()
        self.ops.append(ParakeetExecOp(opcode=OP_UNOP, subop=UN_ABS_I64, dst=d, a=a[1]))
        trunc = _TRUNC_SUBOP_BY_NAME.get(e.type.name)
        if trunc is not None:
          d2 = self._alloc_i()
          self.ops.append(ParakeetExecOp(opcode=OP_UNOP, subop=trunc, dst=d2, a=d))
          return (ARG_I64, d2)
        return (ARG_I64, d)
      if e.op == "invert" and len(e.args) == 1:
        at = e.args[0].type
        if not _is_supported_scalar_type(at) or at.name != e.type.name or at.kind not in ("i", "u"):
          return None
        a = self._eval_expr(e.args[0])
        if a is None or a[0] != ARG_I64:
          return None
        d = self._alloc_i()
        self.ops.append(ParakeetExecOp(opcode=OP_UNOP, subop=UN_INVERT_I64, dst=d, a=a[1]))
        trunc = _TRUNC_SUBOP_BY_NAME.get(e.type.name)
        if trunc is not None:
          d2 = self._alloc_i()
          self.ops.append(ParakeetExecOp(opcode=OP_UNOP, subop=trunc, dst=d2, a=d))
          return (ARG_I64, d2)
        return (ARG_I64, d)
      if e.op == "not" and len(e.args) == 1:
        if not _is_supported_scalar_type(e.args[0].type) or e.args[0].type.kind == "f" or e.type.kind != "b":
          return None
        a = self._eval_expr(e.args[0])
        if a is None or a[0] != ARG_I64:
          return None
        d = self._alloc_i()
        self.ops.append(ParakeetExecOp(opcode=OP_UNOP, subop=UN_NOT, dst=d, a=a[1]))
        return (ARG_I64, d)
      if e.op == "select" and len(e.args) == 3:
        ct, at, bt = e.args[0].type, e.args[1].type, e.args[2].type
        if (
          not _is_supported_scalar_type(ct)
          or ct.kind == "f"
          or not _is_supported_scalar_type(at)
          or at.name != bt.name
          or at.name != e.type.name
        ):
          return None
        c = self._eval_expr(e.args[0])
        a = self._eval_expr(e.args[1])
        b = self._eval_expr(e.args[2])
        if c is None or a is None or b is None or c[0] != ARG_I64 or a[0] != b[0]:
          return None
        if a[0] == ARG_F64:
          d = self._alloc_f()
          self.ops.append(ParakeetExecOp(opcode=OP_SELECT_F64, dst=d, a=a[1], b=b[1], c=c[1]))
          return (ARG_F64, d)
        d = self._alloc_i()
        self.ops.append(ParakeetExecOp(opcode=OP_SELECT_I64, dst=d, a=a[1], b=b[1], c=c[1]))
        return (ARG_I64, d)
      if e.op in _CMP_MAP and len(e.args) == 2:
        at, bt = e.args[0].type, e.args[1].type
        if not _is_supported_scalar_type(at) or at.name != bt.name or e.type.kind != "b":
          return None
        a = self._eval_expr(e.args[0])
        b = self._eval_expr(e.args[1])
        if a is None or b is None or a[0] != b[0]:
          return None
        d = self._alloc_i()
        op_code = OP_CMP_F64 if a[0] == ARG_F64 else OP_CMP_I64
        self.ops.append(ParakeetExecOp(opcode=op_code, subop=_CMP_MAP[e.op], dst=d, a=a[1], b=b[1]))
        return (ARG_I64, d)
      if e.op in ("and", "or") and len(e.args) == 2:
        at, bt = e.args[0].type, e.args[1].type
        if (
          not _is_supported_scalar_type(at)
          or not _is_supported_scalar_type(bt)
          or at.kind == "f"
          or bt.kind == "f"
          or e.type.kind != "b"
        ):
          return None
        a = self._eval_expr(e.args[0])
        b = self._eval_expr(e.args[1])
        if a is None or b is None or a[0] != ARG_I64 or b[0] != ARG_I64:
          return None
        d = self._alloc_i()
        subop = SUB_LAND if e.op == "and" else SUB_LOR
        self.ops.append(ParakeetExecOp(opcode=OP_BINOP_I64, subop=subop, dst=d, a=a[1], b=b[1]))
        return (ARG_I64, d)
      if len(e.args) == 2:
        at, bt = e.args[0].type, e.args[1].type
        if not _is_supported_scalar_type(at) or at.name != bt.name or at.name != e.type.name:
          return None
        if at.kind == "f":
          subop = _FLOAT_BINOP_MAP.get(e.op)
          if subop is None:
            return None
          a = self._eval_expr(e.args[0])
          b = self._eval_expr(e.args[1])
          if a is None or b is None or a[0] != ARG_F64 or b[0] != ARG_F64:
            return None
          d = self._alloc_f()
          opcode = OP_BINOP_F32 if at.name == "float32" else OP_BINOP_F64
          self.ops.append(ParakeetExecOp(opcode=opcode, subop=subop, dst=d, a=a[1], b=b[1]))
          return (ARG_F64, d)
        if at.kind in ("i", "u"):
          subop = _INT_BINOP_MAP.get(e.op)
          if subop is None and at.name == "int64":
            subop = _INT64_SHIFT_MAP.get(e.op)
          if subop is None:
            return None
          a = self._eval_expr(e.args[0])
          b = self._eval_expr(e.args[1])
          if a is None or b is None or a[0] != ARG_I64 or b[0] != ARG_I64:
            return None
          d = self._alloc_i()
          self.ops.append(ParakeetExecOp(opcode=OP_BINOP_I64, subop=subop, dst=d, a=a[1], b=b[1]))
          trunc = _TRUNC_SUBOP_BY_NAME.get(e.type.name)
          if trunc is not None:
            d2 = self._alloc_i()
            self.ops.append(ParakeetExecOp(opcode=OP_UNOP, subop=trunc, dst=d2, a=d))
            return (ARG_I64, d2)
          return (ARG_I64, d)
    return None

  def build(self) -> HostPlan | None:
    # Recursively compile subfunctions first so CallSub can dispatch in C
    for sub_fn in getattr(self.fn, "subfunctions", ()):
      sub_p = _HostPlanBuilder(
        sub_fn,
        kernel_dispatch=self.kernel_dispatch,
        is_subfunction=True,
        errors=self.errors,
        error_ids=self.error_ids,
        kernel_specs=self.kernel_specs,
      ).build()
      if sub_p is None:
        return None
      self.subplans.append(sub_p)

    # Bind formal parameters (supporting both ir.Var and ir.ArrayParam)
    param_norm_list: list[tuple[tuple[int, int], ScalarType]] = []
    for p in self.fn.params:
      if isinstance(p, ir.ArrayParam):
        bound = self._bind_var(p.buf)
        if bound is None:
          return None
        kd, sl = bound
        self.param_slots.append((p.buf.name, kd, sl, p.buf.type.elt))
        if isinstance(p.offset, ir.Var) and p.offset.uid not in self.var_slot:
          ob = self._bind_var(p.offset)
          if ob is None:
            return None
          self.param_slots.append((p.offset.name, ob[0], ob[1], p.offset.type))
          param_norm_list.append((ob, p.offset.type))
        for d in p.shape:
          if isinstance(d, ir.Var) and d.uid not in self.var_slot:
            db = self._bind_var(d)
            if db is None:
              return None
            self.param_slots.append((d.name, db[0], db[1], d.type))
            param_norm_list.append((db, d.type))
        for s_dim in p.strides or ():
          if isinstance(s_dim, ir.Var) and s_dim.uid not in self.var_slot:
            sb = self._bind_var(s_dim)
            if sb is None:
              return None
            self.param_slots.append((s_dim.name, sb[0], sb[1], s_dim.type))
            param_norm_list.append((sb, s_dim.type))
      elif isinstance(p, ir.Var):
        bound = self._bind_var(p)
        if bound is None:
          return None
        kd, sl = bound
        elt = p.type.elt if isinstance(p.type, BufType) else p.type
        self.param_slots.append((p.name, kd, sl, elt))
        if isinstance(p.type, ScalarType):
          param_norm_list.append((bound, p.type))
      else:
        return None

    # Normalize any narrow/bool/float32 formal scalar parameters in-place at entry
    for slot, ptype in param_norm_list:
      self._emit_normalize_in_place(slot, ptype)

    for st in self.fn.body:
      if isinstance(st, ir.Comment):
        continue
      if isinstance(st, ir.ReleaseScope):
        for v in st.scope.owned:
          sl = self.var_slot.get(v.uid)
          if sl is None or sl[0] != ARG_BUF:
            return None
          self.ops.append(ParakeetExecOp(opcode=OP_RELEASE_BUF, a=sl[1]))
        continue
      if isinstance(st, ir.Assign):
        if isinstance(st.var.type, BufType) or not _is_supported_scalar_type(st.var.type):
          return None
        val = self._eval_expr(st.value)
        if val is None:
          return None
        if isinstance(st.value.type, ScalarType) and st.value.type.name != st.var.type.name:
          val = self._emit_cast(val, st.value.type, st.var.type)
          if val is None:
            return None
        dst_slot = self.var_slot.get(st.var.uid)
        if dst_slot is None:
          dst_slot = self._bind_var(st.var)
          if dst_slot is None:
            return None
        dst_k, dst_s = dst_slot
        if dst_k != val[0]:
          return None
        if dst_k == ARG_I64:
          self.ops.append(ParakeetExecOp(opcode=OP_MOV_I64, dst=dst_s, a=val[1]))
        elif dst_k == ARG_F64:
          self.ops.append(ParakeetExecOp(opcode=OP_MOV_F64, dst=dst_s, a=val[1]))
        else:
          return None
      elif isinstance(st, ir.Check):
        if st.err.children or len(st.args) > 4:
          return None
        if not _is_supported_scalar_type(st.cond.type) or st.cond.type.kind == "f":
          return None
        cond = self._eval_expr(st.cond)
        if cond is None or cond[0] != ARG_I64:
          return None
        arg_slots: list[tuple[int, int]] = []
        for a in st.args:
          ev = self._eval_expr(a)
          if ev is None or ev[0] != ARG_I64:
            return None
          arg_slots.append(ev)
        off, na = self._push_args(arg_slots)
        eid = self._error_id(st.err)
        self.ops.append(ParakeetExecOp(opcode=OP_CHECK_BOUNDS, a=cond[1], aux=eid, arg_offset=off, n_args=na))
      elif isinstance(st, ir.Alloc):
        if not isinstance(st.var.type, BufType):
          return None
        cnt = self._eval_expr(st.count)
        if cnt is None or cnt[0] != ARG_I64:
          return None
        bound = self._bind_var(st.var)
        if bound is None:
          return None
        _, dst_s = bound
        self.local_alloc_uids.add(st.var.uid)
        eb = max(1, st.var.type.elt.itemsize)
        self.ops.append(ParakeetExecOp(opcode=OP_ALLOC_BUF, subop=1 if st.zero else 0, dst=dst_s, a=cnt[1], imm_i64=eb))
      elif isinstance(st, ir.Release):
        sl = self.var_slot.get(st.var.uid)
        if sl is None or sl[0] != ARG_BUF:
          return None
        self.ops.append(ParakeetExecOp(opcode=OP_RELEASE_BUF, a=sl[1]))
      elif isinstance(st, ir.Incref):
        sl = self._eval_expr(st.buf)
        if sl is None or sl[0] != ARG_BUF:
          return None
        self.ops.append(ParakeetExecOp(opcode=OP_INCREF_BUF, a=sl[1]))
      elif isinstance(st, ir.ParLoop):
        tot = self._eval_expr(st.total)
        if tot is None or tot[0] != ARG_I64:
          return None
        # Gather free vars referenced inside loop body keyed by full (kind, slot) identity
        scalar_args: dict[tuple[int, int], tuple[int, int]] = {}
        buf_args: dict[int, tuple[int, int]] = {}

        def _record_uid(uid: int) -> None:
          sl = self.var_slot.get(uid)
          if sl is None:
            return
          if sl[0] == ARG_BUF:
            buf_args[sl[1]] = sl
          else:
            scalar_args[sl] = sl

        for sub in ir.walk_stmts(st.body):
          for ex in ir.stmt_exprs(sub):
            for x in ir.walk_expr(ex):
              if isinstance(x, ir.Var):
                _record_uid(x.uid)
              elif isinstance(x, ir.Load) and isinstance(x.buf, ir.Var):
                _record_uid(x.buf.uid)
          if isinstance(sub, ir.Store) and isinstance(sub.buf, ir.Var):
            _record_uid(sub.buf.uid)
        k_args: list[tuple[int, int]] = [tot]
        for _, sl in sorted(scalar_args.items()):
          if sl != tot:
            k_args.append(sl)
        for _, sl in sorted(buf_args.items()):
          k_args.append(sl)
        if len(k_args) > MAX_CALLBACK_ARGS:
          return None
        off, na = self._push_args(k_args)
        kid = len(self.kernel_specs)
        self.kernel_specs.append(
          {"id": kid, "loop": st, "n_args": na, "arg_kinds": [kd for kd, _ in k_args], "owner": self.fn.name}
        )
        if self.kernel_dispatch == "worker":
          self.ops.append(ParakeetExecOp(opcode=OP_CALL_WORKER, aux=kid, arg_offset=off, n_args=na))
        else:
          # Compute default grid = (total + 255) // 256 in slots
          c255 = self._alloc_i()
          c256 = self._alloc_i()
          t255 = self._alloc_i()
          grid_s = self._alloc_i()
          self.ops.append(ParakeetExecOp(opcode=OP_CONST_I64, dst=c255, imm_i64=255))
          self.ops.append(ParakeetExecOp(opcode=OP_CONST_I64, dst=c256, imm_i64=256))
          self.ops.append(ParakeetExecOp(opcode=OP_BINOP_I64, subop=SUB_ADD, dst=t255, a=tot[1], b=c255))
          self.ops.append(ParakeetExecOp(opcode=OP_BINOP_I64, subop=SUB_FLOORDIV, dst=grid_s, a=t255, b=c256))
          self.ops.append(
            ParakeetExecOp(opcode=OP_LAUNCH_CUDA, aux=kid, a=grid_s, b=c256, c=-1, arg_offset=off, n_args=na)
          )
      elif isinstance(st, ir.CallSub):
        if st.sub_idx < 0 or st.sub_idx >= len(self.subplans):
          return None
        subplan = self.subplans[st.sub_idx]
        if len(st.args) != len(subplan.param_slots) or len(st.outs) != len(subplan.result_slots):
          return None
        in_items: list[tuple[int, int]] = []
        for a, (_, pk, _, p_elt) in zip(st.args, subplan.param_slots, strict=True):
          ev = self._eval_expr(a)
          if ev is None or ev[0] != pk:
            return None
          if isinstance(a.type, ScalarType) and p_elt is not None and a.type.name != p_elt.name:
            return None
          in_items.append(ev)
        out_items: list[tuple[int, int]] = []
        for ov, (rk, _, r_elt) in zip(st.outs, subplan.result_slots, strict=True):
          if isinstance(ov.type, BufType) and ov.uid in self.var_slot:
            return None
          if isinstance(ov.type, ScalarType) and r_elt is not None and ov.type.name != r_elt.name:
            return None
          ob = self._bind_var(ov)
          if ob is None or ob[0] != rk:
            return None
          if isinstance(ov.type, BufType):
            self.local_alloc_uids.add(ov.uid)
          out_items.append(ob)
        off, _ = self._push_args([*in_items, *out_items])
        self.ops.append(
          ParakeetExecOp(opcode=OP_CALL_SUBPLAN, aux=st.sub_idx, a=len(in_items), b=len(out_items), arg_offset=off)
        )
      else:
        # Host loop (ForRange / While) or unsupported control flow -> clean dynamic fallback to C host
        return None

    # Phase 1 of result lowering (#783 / #785): evaluate EVERY result expression and
    # ArrayResult descriptor (offset, shape, strides) BEFORE allocating contiguous tail output slots.
    eval_results: list[tuple[str, Any]] = []
    for r in self.fn.results:
      if isinstance(r, ir.ArrayResult):
        if len(r.shape) != len(r.strides):
          return None
        ev_buf = self._eval_expr(r.buf)
        if ev_buf is None or ev_buf[0] != ARG_BUF:
          return None
        ev_off = self._eval_expr(r.offset)
        if ev_off is None or ev_off[0] != ARG_I64:
          return None
        sh_slots: list[int] = []
        for d in r.shape:
          ev_d = self._eval_expr(d)
          if ev_d is None or ev_d[0] != ARG_I64:
            return None
          sh_slots.append(ev_d[1])
        st_slots: list[int] = []
        for s_expr in r.strides:
          ev_s = self._eval_expr(s_expr)
          if ev_s is None or ev_s[0] != ARG_I64:
            return None
          st_slots.append(ev_s[1])
        buf_uid = r.buf.uid if isinstance(r.buf, ir.Var) else None
        eval_results.append(("array", (ev_buf[1], ev_off[1], tuple(sh_slots), tuple(st_slots), r.elt, buf_uid)))
      else:
        if isinstance(r.type, ScalarType) and not _is_supported_scalar_type(r.type):
          return None
        ev_r = self._eval_expr(r)
        if ev_r is None:
          return None
        rk, rs = ev_r
        if rk == ARG_BUF:
          elt = r.type.elt if isinstance(r.type, BufType) else None
          buf_uid = r.uid if isinstance(r, ir.Var) else None
          eval_results.append(("buf", (rs, elt, buf_uid)))
        else:
          eval_results.append(("scalar", (rk, rs, getattr(r, "type", None))))

    # Phase 2: pack all outputs into contiguous tail slots with exact refcount ownership transfer.
    owned_uids = {v.uid for v in self.fn.scope.owned}
    transferred_uids: set[int] = set()
    res_slots: list[tuple[int, int, ScalarType | None]] = []
    res_descs: list[ArrayResultDesc | None] = []

    def _pack_buf(src_slot: int, buf_uid: int | None) -> int:
      tail_b = self._alloc_b()
      if self.is_subfunction:
        # Mirror c.py:_emit_subfunction ownership semantics: transfer first occurrence of an
        # unowned local alloc; otherwise incref so caller receives an independent reference.
        if (
          buf_uid is not None
          and buf_uid in self.local_alloc_uids
          and buf_uid not in owned_uids
          and buf_uid not in transferred_uids
        ):
          transferred_uids.add(buf_uid)
          self.ops.append(ParakeetExecOp(opcode=OP_MOV_BUF, subop=MOV_BUF_MOVE, dst=tail_b, a=src_slot))
        else:
          self.ops.append(ParakeetExecOp(opcode=OP_INCREF_BUF, a=src_slot))
          self.ops.append(ParakeetExecOp(opcode=OP_MOV_BUF, subop=MOV_BUF_COPY_REF, dst=tail_b, a=src_slot))
      else:
        # Top-level function: buffers in fn.scope.owned already have explicit ir.Incref statements
        # in fn.body before fn.scope.owned is released below; unowned local allocs transfer once
        # and incref on any duplicate return.
        if buf_uid is not None and buf_uid in owned_uids:
          self.ops.append(ParakeetExecOp(opcode=OP_MOV_BUF, subop=MOV_BUF_COPY_REF, dst=tail_b, a=src_slot))
        elif buf_uid is not None and buf_uid in self.local_alloc_uids:
          if buf_uid not in transferred_uids:
            transferred_uids.add(buf_uid)
            self.ops.append(ParakeetExecOp(opcode=OP_MOV_BUF, subop=MOV_BUF_MOVE, dst=tail_b, a=src_slot))
          else:
            self.ops.append(ParakeetExecOp(opcode=OP_INCREF_BUF, a=src_slot))
            self.ops.append(ParakeetExecOp(opcode=OP_MOV_BUF, subop=MOV_BUF_COPY_REF, dst=tail_b, a=src_slot))
        else:
          self.ops.append(ParakeetExecOp(opcode=OP_MOV_BUF, subop=MOV_BUF_MOVE, dst=tail_b, a=src_slot))
      return tail_b

    for tag, payload in eval_results:
      if tag == "scalar":
        rk, rs, rtype = payload
        if rk == ARG_I64:
          tail_s = self._alloc_i()
          self.ops.append(ParakeetExecOp(opcode=OP_MOV_I64, dst=tail_s, a=rs))
          res_slots.append((ARG_I64, tail_s, rtype))
        else:
          tail_s = self._alloc_f()
          self.ops.append(ParakeetExecOp(opcode=OP_MOV_F64, dst=tail_s, a=rs))
          res_slots.append((ARG_F64, tail_s, rtype))
        res_descs.append(None)
      elif tag == "buf":
        rs, elt, buf_uid = payload
        tail_b = _pack_buf(rs, buf_uid)
        res_slots.append((ARG_BUF, tail_b, elt))
        res_descs.append(None)
      else:
        rs, off_s, sh_slots, st_slots, elt, buf_uid = payload
        tail_b = _pack_buf(rs, buf_uid)
        res_slots.append((ARG_BUF, tail_b, elt))
        res_descs.append(
          ArrayResultDesc(
            buf_slot=tail_b,
            offset_slot=off_s,
            shape_slots=sh_slots,
            stride_slots=st_slots,
            elt=elt,
          )
        )

    # Release scope-owned buffers AFTER results have been packed (matching c.py release_many)
    for v in self.fn.scope.owned:
      sl = self.var_slot.get(v.uid)
      if sl is None or sl[0] != ARG_BUF:
        return None
      self.ops.append(ParakeetExecOp(opcode=OP_RELEASE_BUF, a=sl[1]))

    self.ops.append(ParakeetExecOp(opcode=OP_RETURN))
    return HostPlan(
      name=self.fn.name,
      ops=self.ops,
      arg_pool=self.arg_pool,
      arg_kinds=self.arg_kinds,
      n_i_slots=self.i_count,
      n_f_slots=self.f_count,
      n_b_slots=self.b_count,
      param_slots=self.param_slots,
      result_slots=res_slots,
      errors=self.errors,
      subplans=self.subplans,
      kernel_specs=self.kernel_specs,
      result_descs=res_descs,
      var_slots=dict(self.var_slot),
    )


def compile_host_plan(fn: ir.Function, *, kernel_dispatch: str = "cuda") -> HostPlan | None:
  """Compile a loop-free ``ir.Function`` into a zero-gcc :class:`HostPlan`, or ``None`` for C-host fallback."""
  return _HostPlanBuilder(fn, kernel_dispatch=kernel_dispatch).build()


# ---------------------------------------------------------------------------
# CModule-compatible HostPlanModule for automatic loop-free CPU JIT dispatch (#813)
# ---------------------------------------------------------------------------


class HostPlanModule:
  """Zero-gcc :class:`~parakeet.backends.c.CModule`-compatible module backed by :class:`HostPlan`.

  Implements the exact calling ABI expected by :class:`~parakeet.api.Specialization`
  for eligible loop-free, zero-``ParLoop`` CPU specializations.
  """

  def __init__(
    self,
    fn: ir.Function | None,
    plan: HostPlan,
    *,
    params_plan: list[tuple],
    results_plan: list[tuple],
    n_ia: int,
    n_fa: int,
    n_io: int,
    n_fo: int,
    in_i_pairs: list[tuple[int, int]],
    in_f_pairs: list[tuple[int, int]],
    in_b_pairs: list[tuple[int, int]],
    out_i_pairs: list[tuple[int, int]],
    out_f_pairs: list[tuple[int, int]],
    out_b_pairs: list[tuple[int, int]],
  ) -> None:
    lib, path = load_host_plan_executor()
    self._fn = fn
    self._abi_pairs = (in_i_pairs, in_f_pairs, in_b_pairs, out_i_pairs, out_f_pairs, out_b_pairs)
    self.plan = plan
    self.lib = lib
    self.path = path
    self.errors = list(plan.errors)
    self.params_plan = params_plan
    self.results_plan = results_plan
    self.n_ia = n_ia
    self.n_fa = n_fa
    self.n_io = max(n_io, 1)
    self.n_fo = max(n_fo, 1)
    self.kernels: tuple = ()
    self.device = None
    self.finish = None
    self.graph_safe = False
    self.has_argsort = False
    self.ctrl_ia_slots: tuple[int, ...] = ()
    self.ctrl_fa_slots: tuple[int, ...] = ()
    self.n_dev_slots = 0
    self.host_param_indices: frozenset[int] = frozenset()
    self.decref = lib.parakeet_exec_decref_buf

    c_plan = plan._materialize_c_plan()

    def _i32_arr(vals: list[int]) -> tuple[Any, int]:
      arr = (ctypes.c_int32 * max(1, len(vals)))(*vals)
      return arr, ctypes.addressof(arr) if vals else 0

    in_i_src_a, in_i_src_p = _i32_arr([s for s, _ in in_i_pairs])
    in_i_dst_a, in_i_dst_p = _i32_arr([d for _, d in in_i_pairs])
    in_f_src_a, in_f_src_p = _i32_arr([s for s, _ in in_f_pairs])
    in_f_dst_a, in_f_dst_p = _i32_arr([d for _, d in in_f_pairs])
    in_b_pos_a, in_b_pos_p = _i32_arr([s for s, _ in in_b_pairs])
    in_b_dst_a, in_b_dst_p = _i32_arr([d for _, d in in_b_pairs])
    out_i_src_a, out_i_src_p = _i32_arr([s for s, _ in out_i_pairs])
    out_i_dst_a, out_i_dst_p = _i32_arr([d for _, d in out_i_pairs])
    out_f_src_a, out_f_src_p = _i32_arr([s for s, _ in out_f_pairs])
    out_f_dst_a, out_f_dst_p = _i32_arr([d for _, d in out_f_pairs])
    out_b_src_a, out_b_src_p = _i32_arr([s for s, _ in out_b_pairs])
    out_b_pos_a, out_b_pos_p = _i32_arr([d for _, d in out_b_pairs])

    self._c_abi = ParakeetExecAbiPlanC(
      plan=ctypes.addressof(c_plan),
      in_i_src=in_i_src_p,
      in_i_dst=in_i_dst_p,
      n_in_i=len(in_i_pairs),
      n_in_f=len(in_f_pairs),
      in_f_src=in_f_src_p,
      in_f_dst=in_f_dst_p,
      in_b_ia_pos=in_b_pos_p,
      in_b_dst=in_b_dst_p,
      n_in_b=len(in_b_pairs),
      n_out_i=len(out_i_pairs),
      out_i_src=out_i_src_p,
      out_i_dst=out_i_dst_p,
      out_f_src=out_f_src_p,
      out_f_dst=out_f_dst_p,
      n_out_f=len(out_f_pairs),
      n_out_b=len(out_b_pairs),
      out_b_src=out_b_src_p,
      out_b_io_pos=out_b_pos_p,
    )
    self._abi_keepalive = [
      c_plan,
      in_i_src_a,
      in_i_dst_a,
      in_f_src_a,
      in_f_dst_a,
      in_b_pos_a,
      in_b_dst_a,
      out_i_src_a,
      out_i_dst_a,
      out_f_src_a,
      out_f_dst_a,
      out_b_src_a,
      out_b_pos_a,
      self._c_abi,
    ]
    self._c_abi_ptr = ctypes.byref(self._c_abi)
    self._run_abi_fn = lib.parakeet_exec_run_abi

    if config.print_code:
      print(self.source)

  @property
  def source(self) -> str:
    return self.plan.disassemble()

  def entry(self, ia_c, fa_c, io, fo, eo) -> int:
    return int(self._run_abi_fn(self._c_abi_ptr, ia_c, fa_c, io, fo, eo))


def build_host_plan_module(fn: ir.Function, plan: HostPlan) -> HostPlanModule | None:
  """Wrap an eligible zero-``ParLoop`` :class:`HostPlan` in a :class:`HostPlanModule`.

  Returns ``None`` if the plan has any ``ParLoop`` kernels or if any formal
  parameter/result does not match the top-level ``Specialization`` ABI.
  """
  if plan.has_kernels:
    return None

  var_slots = plan.var_slots
  params_plan: list[tuple] = []
  in_i_pairs: list[tuple[int, int]] = []
  in_f_pairs: list[tuple[int, int]] = []
  in_b_pairs: list[tuple[int, int]] = []
  seen_uids: set[int] = set()
  i_pos = runtime_c.HEADER_SLOTS
  f_pos = 0

  for p in fn.params:
    if isinstance(p, ir.ArrayParam):
      bs = var_slots.get(p.buf.uid)
      os_ = var_slots.get(p.offset.uid)
      if bs is None or bs[0] != ARG_BUF or os_ is None or os_[0] != ARG_I64:
        return None
      if p.buf.uid in seen_uids or p.offset.uid in seen_uids:
        return None
      seen_uids.add(p.buf.uid)
      seen_uids.add(p.offset.uid)
      in_b_pairs.append((i_pos, bs[1]))
      in_i_pairs.append((i_pos + 2, os_[1]))
      i_pos += 3
      for v in p.shape:
        vs = var_slots.get(v.uid)
        if vs is None or vs[0] != ARG_I64 or v.uid in seen_uids:
          return None
        seen_uids.add(v.uid)
        in_i_pairs.append((i_pos, vs[1]))
        i_pos += 1
      if p.strides is not None:
        for v in p.strides:
          vs = var_slots.get(v.uid)
          if vs is None or vs[0] != ARG_I64 or v.uid in seen_uids:
            return None
          seen_uids.add(v.uid)
          in_i_pairs.append((i_pos, vs[1]))
          i_pos += 1
      params_plan.append(("a", p.buf.type.elt, len(p.shape), p.stride_axes, p))
    elif isinstance(p, ir.Var) and isinstance(p.type, ScalarType):
      if not _is_supported_scalar_type(p.type) or p.uid in seen_uids:
        return None
      ps = var_slots.get(p.uid)
      if ps is None:
        return None
      seen_uids.add(p.uid)
      if p.type.kind == "f":
        if ps[0] != ARG_F64:
          return None
        in_f_pairs.append((f_pos, ps[1]))
        f_pos += 1
      else:
        if ps[0] != ARG_I64:
          return None
        in_i_pairs.append((i_pos, ps[1]))
        i_pos += 1
      params_plan.append(("s", p.type))
    else:
      return None

  if len(fn.results) != len(plan.result_slots) or len(fn.results) != len(plan.result_descs):
    return None

  results_plan: list[tuple] = []
  out_i_pairs: list[tuple[int, int]] = []
  out_f_pairs: list[tuple[int, int]] = []
  out_b_pairs: list[tuple[int, int]] = []
  o_pos = 0
  fo_pos = 0

  for r, (kind, slot, _elt), desc in zip(fn.results, plan.result_slots, plan.result_descs, strict=True):
    if isinstance(r, ir.ArrayResult):
      if kind != ARG_BUF or desc is None:
        return None
      rank = len(r.shape)
      if len(desc.shape_slots) != rank or len(desc.stride_slots) != rank:
        return None
      out_b_pairs.append((desc.buf_slot, o_pos))
      out_i_pairs.append((desc.offset_slot, o_pos + 3))
      for j, s_slot in enumerate(desc.shape_slots):
        out_i_pairs.append((s_slot, o_pos + 4 + j))
      for j, st_slot in enumerate(desc.stride_slots):
        out_i_pairs.append((st_slot, o_pos + 4 + rank + j))
      results_plan.append(("a", r.elt, rank, o_pos))
      o_pos += 4 + 2 * rank
    elif isinstance(r.type, ScalarType):
      if not _is_supported_scalar_type(r.type):
        return None
      t = r.type
      if t.kind == "f":
        if kind != ARG_F64:
          return None
        out_f_pairs.append((slot, fo_pos))
        results_plan.append(("s", t, fo_pos))
        fo_pos += 1
      else:
        if kind != ARG_I64:
          return None
        out_i_pairs.append((slot, o_pos))
        results_plan.append(("s", t, o_pos))
        o_pos += 1
    else:
      return None

  return HostPlanModule(
    fn,
    plan,
    params_plan=params_plan,
    results_plan=results_plan,
    n_ia=i_pos,
    n_fa=f_pos,
    n_io=o_pos,
    n_fo=fo_pos,
    in_i_pairs=in_i_pairs,
    in_f_pairs=in_f_pairs,
    in_b_pairs=in_b_pairs,
    out_i_pairs=out_i_pairs,
    out_f_pairs=out_f_pairs,
    out_b_pairs=out_b_pairs,
  )


__all__ = [
  "ARG_BUF",
  "ARG_F64",
  "ARG_I64",
  "ArrayResultDesc",
  "HostPlan",
  "HostPlanModule",
  "build_host_plan_module",
  "compile_host_plan",
  "load_host_plan_executor",
]
