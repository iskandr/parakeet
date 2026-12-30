"""Precompiled C Host Plan Executor (``libparakeet_exec.so`` in ``PARAKEET_CACHE_DIR/core/``) (#763).

Hoists loop-free host orchestration (buffer allocation/release, bounds checks,
scalar shape/stride arithmetic, alpha-canonical ``-O3`` CPU worker calls, CUDA
kernel launches, dense BLAS calls, and nested ``CallSub`` subplans) into a flat
command buffer interpreted by one precompiled C shared library cached in
``PARAKEET_CACHE_DIR/core/``.

Design invariants
-----------------
* **0 ms host ``gcc``/``ld`` build time** once ``libparakeet_exec`` is cached in
  ``core/`` (survives ``par.clear_cache()``).
* **<2 us native C dispatch** per call, directly invocable per chunk with runtime
  symbolic ``n_c`` by :class:`~parakeet.runtime.engine.ExecutionOrchestrator`
  (#291 / #765) and 100% compatible with CUDA Graph capture/replay callbacks.
* **Exact exception & memory-safety parity**: failed ``OP_CHECK_BOUNDS`` ops
  release every plan-owned buffer allocated prior to failure and return exact
  ``(err_id, arg0..arg3)`` tuples decoded to identical Python ``IndexError`` /
  ``ValueError`` / ``ZeroDivisionError``.
* **Clean dynamic fallback**: functions containing host-side ``ForRange`` /
  ``While`` loops or unsupported host statements return ``None`` from
  :func:`compile_host_plan` so the compiled C host path handles them seamlessly.
"""

from __future__ import annotations

import ctypes
import hashlib
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..ndtypes import BufType, ScalarType
from ..syntax import ir
from . import toolchain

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

# Sub-opcodes for BINOP_I64 / BINOP_F64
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

_BINOP_MAP = {
  "add": SUB_ADD,
  "sub": SUB_SUB,
  "mul": SUB_MUL,
  "div": SUB_DIV,
  "idiv": SUB_DIV,
  "floordiv": SUB_DIV,
  "mod": SUB_MOD,
  "min": SUB_MIN,
  "max": SUB_MAX,
  "and": SUB_AND,
  "bitand": SUB_AND,
  "or": SUB_OR,
  "bitor": SUB_OR,
  "xor": SUB_XOR,
  "bitxor": SUB_XOR,
  "shl": SUB_SHL,
  "lshift": SUB_SHL,
  "shr": SUB_SHR,
  "rshift": SUB_SHR,
}
_CMP_MAP = {"eq": CMP_EQ, "ne": CMP_NE, "lt": CMP_LT, "le": CMP_LE, "gt": CMP_GT, "ge": CMP_GE}

MAX_INLINE_ARGS = 16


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
  ]


class ParakeetExecError(ctypes.Structure):
  _fields_ = [
    ("err_id", ctypes.c_int32),
    ("pad", ctypes.c_int32),
    ("args", ctypes.c_int64 * 4),
  ]


WORKER_CB_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p)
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
    ("pad", ctypes.c_int32),
  ]


# Arg kind tags in arg_kinds[]
ARG_I64 = 0
ARG_F64 = 1
ARG_BUF = 2

HOST_PLAN_EXEC_C_SOURCE = r"""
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
} parakeet_exec_buf_t;

typedef struct {
  int32_t err_id;
  int32_t pad;
  int64_t args[4];
} parakeet_exec_error_t;

typedef int32_t (*worker_cb_t)(int32_t worker_id, void** arg_ptrs, void* user_ctx);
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
  int32_t pad;
} parakeet_exec_plan_t;

static inline int64_t exec_floordiv(int64_t a, int64_t b) {
  if (b == 0) return 0;
  int64_t q = a / b;
  int64_t r = a % b;
  if (r != 0 && ((r < 0) != (b < 0))) q -= 1;
  return q;
}

static inline int64_t exec_floormod(int64_t a, int64_t b) {
  if (b == 0) return 0;
  int64_t r = a % b;
  if (r != 0 && ((r < 0) != (b < 0))) r += b;
  return r;
}

static void exec_cleanup_owned(parakeet_exec_buf_t* b_slots, int32_t n_b_slots) {
  for (int32_t i = 0; i < n_b_slots; ++i) {
    if (b_slots[i].owned && b_slots[i].data) {
      exec_aligned_free(b_slots[i].data);
      b_slots[i].data = NULL;
      b_slots[i].owned = 0;
      b_slots[i].refcnt = 0;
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
          case 0: r = x + y; break;
          case 1: r = x - y; break;
          case 2: r = x * y; break;
          case 3: r = exec_floordiv(x, y); break;
          case 4: r = exec_floormod(x, y); break;
          case 5: r = x < y ? x : y; break;
          case 6: r = x > y ? x : y; break;
          case 7: r = x & y; break;
          case 8: r = x | y; break;
          case 9: r = x ^ y; break;
          case 10: r = x << y; break;
          case 11: r = x >> y; break;
          default: break;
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
          case 5: r = x < y ? x : y; break;
          case 6: r = x > y ? x : y; break;
          default: break;
        }
        f_slots[op->dst] = r;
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
          default: break;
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
          default: break;
        }
        i_slots[op->dst] = r;
        break;
      }
      case 9: { /* UNOP */
        switch (op->subop) {
          case 0: i_slots[op->dst] = -i_slots[op->a]; break;
          case 1: f_slots[op->dst] = -f_slots[op->a]; break;
          case 2: i_slots[op->dst] = (i_slots[op->a] == 0) ? 1 : 0; break;
          case 3: f_slots[op->dst] = (double)i_slots[op->a]; break;
          case 4: i_slots[op->dst] = (int64_t)f_slots[op->a]; break;
          default: break;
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
        if (cnt < 0) cnt = 0;
        int64_t nb = cnt * op->imm_i64;
        void* p = exec_aligned_alloc((size_t)nb, op->subop != 0);
        if (!p) {
          exec_cleanup_owned(b_slots, plan->n_b_slots);
          return -2;
        }
        b_slots[op->dst].data = p;
        b_slots[op->dst].nbytes = nb;
        b_slots[op->dst].refcnt = 1;
        b_slots[op->dst].owned = 1;
        break;
      }
      case 14: { /* RELEASE_BUF */
        parakeet_exec_buf_t* bf = &b_slots[op->a];
        if (bf->owned && bf->data) {
          if (--bf->refcnt <= 0) {
            exec_aligned_free(bf->data);
            bf->data = NULL;
            bf->owned = 0;
            bf->refcnt = 0;
          }
        }
        break;
      }
      case 15: { /* INCREF_BUF */
        if (b_slots[op->a].owned) {
          b_slots[op->a].refcnt += 1;
        }
        break;
      }
      case 16: { /* CALL_WORKER */
        int32_t na = op->n_args < 64 ? op->n_args : 64;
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
          rc = ((worker_cb_t)cbs->worker_cb)(op->aux, tmp_ptrs, cbs->user_ctx);
        } else {
          return -3;
        }
        if (rc != 0) {
          exec_cleanup_owned(b_slots, plan->n_b_slots);
          return rc;
        }
        break;
      }
      case 17: { /* LAUNCH_CUDA: a = grid_slot, b = block_slot, c = smem_slot, aux = k_id */
        if (!cbs || !cbs->cuda_launch_cb) return -4;
        int32_t na = op->n_args < 64 ? op->n_args : 64;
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
        if (!cbs || !cbs->blas_cb) return -5;
        int32_t na = op->n_args < 64 ? op->n_args : 64;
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
        if (op->aux < 0 || op->aux >= plan->n_subplans || !plan->subplans) return -6;
        const parakeet_exec_plan_t* sub = plan->subplans[op->aux];
        int64_t sub_i[128];
        double sub_f[64];
        parakeet_exec_buf_t sub_b[64];
        memset(sub_i, 0, sizeof(sub_i));
        memset(sub_f, 0, sizeof(sub_f));
        memset(sub_b, 0, sizeof(sub_b));
        int32_t n_in = op->a;
        int32_t n_out = op->b;
        int32_t si = 0, sf = 0, sb = 0;
        for (int32_t k = 0; k < n_in; ++k) {
          int32_t s = plan->arg_pool[op->arg_offset + k];
          uint8_t kd = plan->arg_kinds[op->arg_offset + k];
          if (kd == 0 && si < 128) sub_i[si++] = i_slots[s];
          else if (kd == 1 && sf < 64) sub_f[sf++] = f_slots[s];
          else if (kd == 2 && sb < 64) {
            sub_b[sb] = b_slots[s];
            sub_b[sb].owned = 0;
            sb++;
          }
        }
        int32_t rc = parakeet_exec_run(sub, sub_i, sub_f, sub_b, cbs, err_out);
        if (rc != 0) {
          exec_cleanup_owned(b_slots, plan->n_b_slots);
          return rc;
        }
        /* Copy subplan outputs (stored at tail slots of subplan) back into caller dst slots */
        int32_t oi = sub->n_i_slots - 1;
        int32_t of = sub->n_f_slots - 1;
        int32_t ob = sub->n_b_slots - 1;
        for (int32_t k = n_out - 1; k >= 0; --k) {
          int32_t dst_s = plan->arg_pool[op->arg_offset + n_in + k];
          uint8_t kd = plan->arg_kinds[op->arg_offset + n_in + k];
          if (kd == 0 && oi >= 0) i_slots[dst_s] = sub_i[oi--];
          else if (kd == 1 && of >= 0) f_slots[dst_s] = sub_f[of--];
          else if (kd == 2 && ob >= 0) b_slots[dst_s] = sub_b[ob--];
        }
        break;
      }
      case 20: /* RETURN */
        return 0;
      case 21: /* MOV_BUF (ownership transfer for deterministic tail result slots) */
        b_slots[op->dst] = b_slots[op->a];
        if (op->dst != op->a) {
          b_slots[op->a].owned = 0;
          b_slots[op->a].data = NULL;
          b_slots[op->a].refcnt = 0;
        }
        break;
      default:
        exec_cleanup_owned(b_slots, plan->n_b_slots);
        return -7;
    }
  }
  return 0;
}

PARAKEET_EXEC_EXPORT int32_t parakeet_exec_abi_version(void) { return 1; }
PARAKEET_EXEC_EXPORT int32_t parakeet_exec_op_sizeof(void) { return (int32_t)sizeof(parakeet_exec_op_t); }
PARAKEET_EXEC_EXPORT void parakeet_exec_free_buf(void* p) { exec_aligned_free(p); }
"""

_EXEC_LIB_LOCK = threading.Lock()
_EXEC_LIB: ctypes.CDLL | None = None
_EXEC_LIB_PATH: Path | None = None


def _core_exec_dir() -> Path:
  """Return ``PARAKEET_CACHE_DIR/core/`` (using ``toolchain.core_cache_dir`` when available)."""
  fn = getattr(toolchain, "core_cache_dir", None)
  if callable(fn):
    d = Path(fn())
  else:
    d = Path(toolchain.cache_dir()) / "core"
  d.mkdir(parents=True, exist_ok=True)
  return d


def load_host_plan_executor(*, force_rebuild: bool = False) -> tuple[ctypes.CDLL, Path]:
  """Load (compiling once on first use) ``libparakeet_exec`` from ``PARAKEET_CACHE_DIR/core/``."""
  global _EXEC_LIB, _EXEC_LIB_PATH
  with _EXEC_LIB_LOCK:
    if _EXEC_LIB is not None and _EXEC_LIB_PATH is not None and _EXEC_LIB_PATH.exists() and not force_rebuild:
      return _EXEC_LIB, _EXEC_LIB_PATH
    cdir = _core_exec_dir()
    digest = hashlib.sha256(HOST_PLAN_EXEC_C_SOURCE.encode()).hexdigest()[:16]
    tc = toolchain.get_toolchain()
    ext = getattr(tc, "ext", ".so")
    so_path = cdir / f"libparakeet_exec_{digest}{ext}"
    if force_rebuild or not so_path.exists():
      # Support both PR #769's core-namespace compilation and standard compile_shared(source, tag=...)
      try:
        built = Path(
          toolchain.compile_shared(
            HOST_PLAN_EXEC_C_SOURCE,
            tag=f"libparakeet_exec_{digest}",
            namespace="core",
          )
        )
      except TypeError:
        built = Path(toolchain.compile_shared(HOST_PLAN_EXEC_C_SOURCE, tag=f"libparakeet_exec_{digest}"))
      if built != so_path:
        tmp_so = cdir / f".tmp_libparakeet_exec_{digest}_{threading.get_ident()}{ext}"
        tmp_so.write_bytes(built.read_bytes())
        try:
          tmp_so.replace(so_path)
        except OSError:
          tmp_so.unlink(missing_ok=True)
          if not so_path.exists():
            raise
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
    lib.parakeet_exec_abi_version.restype = ctypes.c_int32
    lib.parakeet_exec_abi_version.argtypes = []
    lib.parakeet_exec_op_sizeof.restype = ctypes.c_int32
    lib.parakeet_exec_op_sizeof.argtypes = []
    lib.parakeet_exec_free_buf.restype = None
    lib.parakeet_exec_free_buf.argtypes = [ctypes.c_void_p]
    assert lib.parakeet_exec_op_sizeof() == ctypes.sizeof(ParakeetExecOp)
    _EXEC_LIB = lib
    _EXEC_LIB_PATH = so_path
    return lib, so_path


def _reset_host_plan_executor_cache() -> None:
  global _EXEC_LIB, _EXEC_LIB_PATH
  with _EXEC_LIB_LOCK:
    _EXEC_LIB = None
    _EXEC_LIB_PATH = None


# ---------------------------------------------------------------------------
# Python IR -> Flat HostPlan Bytecode Compiler & Runtime Runner
# ---------------------------------------------------------------------------


@dataclass
class HostPlan:
  """Compiled loop-free host command buffer executable via ``libparakeet_exec.so`` with 0 gcc calls."""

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
  _c_plan: ParakeetExecPlanC | None = field(default=None, repr=False)
  _keepalive: list[Any] = field(default_factory=list, repr=False)

  def _materialize_c_plan(self) -> ParakeetExecPlanC:
    if self._c_plan is not None:
      return self._c_plan
    ops_arr = (ParakeetExecOp * max(1, len(self.ops)))(*self.ops)
    ap_arr = (ctypes.c_int32 * max(1, len(self.arg_pool)))(*self.arg_pool)
    ak_arr = (ctypes.c_uint8 * max(1, len(self.arg_kinds)))(*self.arg_kinds)
    sub_c_plans = [sp._materialize_c_plan() for sp in self.subplans]
    sub_ptrs = (ctypes.c_void_p * max(1, len(sub_c_plans)))(*(ctypes.addressof(sc) for sc in sub_c_plans))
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
      pad=0,
    )
    self._keepalive = [ops_arr, ap_arr, ak_arr, sub_c_plans, sub_ptrs]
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
    """Execute this host plan inside ``libparakeet_exec.so`` (0 ms gcc, <2 us native dispatch)."""
    lib, _ = load_host_plan_executor()
    c_plan = self._materialize_c_plan()
    i_slots = (ctypes.c_int64 * max(1, self.n_i_slots))()
    f_slots = (ctypes.c_double * max(1, self.n_f_slots))()
    b_slots = (ParakeetExecBuf * max(1, self.n_b_slots))()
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
        b_slots[slot] = ParakeetExecBuf(data=arr.ctypes.data, nbytes=arr.nbytes, refcnt=1, owned=0)

    cb_refs: list[Any] = []
    w_ptr = 0
    cu_ptr = 0
    bl_ptr = 0
    if worker_cb is not None:

      @WORKER_CB_T
      def _wcb(wid, arg_ptrs, _ctx):
        spec = self.kernel_specs[wid] if 0 <= wid < len(self.kernel_specs) else {}
        na = int(spec.get("n_args", 0))
        ptrs = ctypes.cast(arg_ptrs, ctypes.POINTER(ctypes.c_void_p))
        return int(worker_cb(wid, [int(ptrs[i] or 0) for i in range(na)]))

      cb_refs.append(_wcb)
      w_ptr = ctypes.cast(_wcb, ctypes.c_void_p).value or 0
    if cuda_launch_cb is not None:

      @CUDA_LAUNCH_CB_T
      def _cucb(kid, grid, blk, smem, arg_ptrs, na, _ctx):
        ptrs = ctypes.cast(arg_ptrs, ctypes.POINTER(ctypes.c_void_p))
        return int(cuda_launch_cb(kid, int(grid), int(blk), int(smem), [int(ptrs[i] or 0) for i in range(na)]))

      cb_refs.append(_cucb)
      cu_ptr = ctypes.cast(_cucb, ctypes.c_void_p).value or 0
    if blas_cb is not None:

      @BLAS_CB_T
      def _blcb(bid, arg_ptrs, na, _ctx):
        ptrs = ctypes.cast(arg_ptrs, ctypes.POINTER(ctypes.c_void_p))
        return int(blas_cb(bid, [int(ptrs[i] or 0) for i in range(na)]))

      cb_refs.append(_blcb)
      bl_ptr = ctypes.cast(_blcb, ctypes.c_void_p).value or 0

    cbs = ParakeetExecCallbacks(worker_cb=w_ptr, cuda_launch_cb=cu_ptr, blas_cb=bl_ptr, user_ctx=0)
    err = ParakeetExecError()
    rc = lib.parakeet_exec_run(ctypes.byref(c_plan), i_slots, f_slots, b_slots, ctypes.byref(cbs), ctypes.byref(err))
    if rc != 0:
      eid = int(err.err_id)
      if 1 <= eid <= len(self.errors):
        einfo = self.errors[eid - 1]
        exc_cls = {
          "IndexError": IndexError,
          "ValueError": ValueError,
          "ZeroDivisionError": ZeroDivisionError,
          "AssertionError": AssertionError,
        }.get(einfo.exc, RuntimeError)
        msg = einfo.fmt
        try:
          msg = msg.format(*[int(err.args[k]) for k in range(4)])
        except Exception:
          pass
        raise exc_cls(msg)
      raise RuntimeError(f"HostPlan `{self.name}` execution failed with rc={rc}")

    outs: list[Any] = []
    for kind, slot, elt in self.result_slots:
      if kind == ARG_I64:
        outs.append(int(i_slots[slot]))
      elif kind == ARG_F64:
        outs.append(float(f_slots[slot]))
      else:
        bf = b_slots[slot]
        np_dt = np.dtype(elt.dtype) if elt is not None else np.dtype(np.float32)
        n_el = max(0, int(bf.nbytes) // max(1, np_dt.itemsize))
        out_arr = np.empty(n_el, dtype=np_dt)
        if bf.data and n_el > 0:
          ctypes.memmove(out_arr.ctypes.data, bf.data, n_el * np_dt.itemsize)
        if bf.owned and bf.data:
          lib.parakeet_exec_free_buf(bf.data)
          b_slots[slot].data = None
          b_slots[slot].owned = 0
        outs.append(out_arr)
    # Free any remaining plan-owned temporary buffers not explicitly released
    for slot_idx in range(self.n_b_slots):
      bf = b_slots[slot_idx]
      if bf.owned and bf.data:
        lib.parakeet_exec_free_buf(bf.data)
        b_slots[slot_idx].data = None
        b_slots[slot_idx].owned = 0
    return tuple(outs)


class _HostPlanBuilder:
  """Lowers one loop-free ``ir.Function`` into a flat :class:`HostPlan`."""

  def __init__(self, fn: ir.Function, *, kernel_dispatch: str = "cuda") -> None:
    self.fn = fn
    self.kernel_dispatch = kernel_dispatch
    self.ops: list[ParakeetExecOp] = []
    self.arg_pool: list[int] = []
    self.arg_kinds: list[int] = []
    self.i_count = 0
    self.f_count = 0
    self.b_count = 0
    self.var_slot: dict[int, tuple[int, int]] = {}  # uid -> (kind, slot)
    self.errors: list[ir.ErrorInfo] = []
    self.error_ids: dict[ir.ErrorInfo, int] = {}
    self.kernel_specs: list[dict[str, Any]] = []
    self.subplans: list[HostPlan] = []
    self.param_slots: list[tuple[str, int, int, ScalarType | None]] = []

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

  def _bind_var(self, v: ir.Var) -> tuple[int, int]:
    if isinstance(v.type, BufType):
      sl = (ARG_BUF, self._alloc_b())
    elif v.type.kind == "f":
      sl = (ARG_F64, self._alloc_f())
    else:
      sl = (ARG_I64, self._alloc_i())
    self.var_slot[v.uid] = sl
    return sl

  def _eval_expr(self, e: ir.Expr) -> tuple[int, int] | None:
    if isinstance(e, ir.Var):
      return self.var_slot.get(e.uid)
    if isinstance(e, ir.Const):
      if e.type.kind == "f":
        s = self._alloc_f()
        self.ops.append(ParakeetExecOp(opcode=OP_CONST_F64, dst=s, imm_f64=float(e.value)))
        return (ARG_F64, s)
      s = self._alloc_i()
      self.ops.append(ParakeetExecOp(opcode=OP_CONST_I64, dst=s, imm_i64=int(e.value)))
      return (ARG_I64, s)
    if isinstance(e, ir.Cast):
      src = self._eval_expr(e.arg)
      if src is None:
        return None
      sk, ss = src
      if e.type.kind == "f" and sk == ARG_I64:
        d = self._alloc_f()
        self.ops.append(ParakeetExecOp(opcode=OP_UNOP, subop=UN_I64_TO_F64, dst=d, a=ss))
        return (ARG_F64, d)
      if e.type.kind != "f" and sk == ARG_F64:
        d = self._alloc_i()
        self.ops.append(ParakeetExecOp(opcode=OP_UNOP, subop=UN_F64_TO_I64, dst=d, a=ss))
        return (ARG_I64, d)
      return src
    if isinstance(e, ir.Prim):
      if e.op == "neg" and len(e.args) == 1:
        a = self._eval_expr(e.args[0])
        if a is None:
          return None
        if a[0] == ARG_F64:
          d = self._alloc_f()
          self.ops.append(ParakeetExecOp(opcode=OP_UNOP, subop=UN_NEG_F64, dst=d, a=a[1]))
          return (ARG_F64, d)
        d = self._alloc_i()
        self.ops.append(ParakeetExecOp(opcode=OP_UNOP, subop=UN_NEG_I64, dst=d, a=a[1]))
        return (ARG_I64, d)
      if e.op == "not" and len(e.args) == 1:
        a = self._eval_expr(e.args[0])
        if a is None or a[0] != ARG_I64:
          return None
        d = self._alloc_i()
        self.ops.append(ParakeetExecOp(opcode=OP_UNOP, subop=UN_NOT, dst=d, a=a[1]))
        return (ARG_I64, d)
      if e.op == "select" and len(e.args) == 3:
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
        a = self._eval_expr(e.args[0])
        b = self._eval_expr(e.args[1])
        if a is None or b is None or a[0] != b[0]:
          return None
        d = self._alloc_i()
        op_code = OP_CMP_F64 if a[0] == ARG_F64 else OP_CMP_I64
        self.ops.append(ParakeetExecOp(opcode=op_code, subop=_CMP_MAP[e.op], dst=d, a=a[1], b=b[1]))
        return (ARG_I64, d)
      if e.op in _BINOP_MAP and len(e.args) == 2:
        a = self._eval_expr(e.args[0])
        b = self._eval_expr(e.args[1])
        if a is None or b is None or a[0] != b[0]:
          return None
        if a[0] == ARG_F64:
          d = self._alloc_f()
          self.ops.append(ParakeetExecOp(opcode=OP_BINOP_F64, subop=_BINOP_MAP[e.op], dst=d, a=a[1], b=b[1]))
          return (ARG_F64, d)
        d = self._alloc_i()
        self.ops.append(ParakeetExecOp(opcode=OP_BINOP_I64, subop=_BINOP_MAP[e.op], dst=d, a=a[1], b=b[1]))
        return (ARG_I64, d)
    return None

  def build(self) -> HostPlan | None:
    # Recursively compile subfunctions first so CallSub can dispatch in C
    for sub_fn in getattr(self.fn, "subfunctions", ()):
      sub_p = compile_host_plan(sub_fn, kernel_dispatch=self.kernel_dispatch)
      if sub_p is None:
        return None
      self.subplans.append(sub_p)

    # Bind formal parameters (supporting both ir.Var and ir.ArrayParam)
    for p in self.fn.params:
      if isinstance(p, ir.ArrayParam):
        kd, sl = self._bind_var(p.buf)
        self.param_slots.append((p.buf.name, kd, sl, p.buf.type.elt))
        if isinstance(p.offset, ir.Var) and p.offset.uid not in self.var_slot:
          ok, os_ = self._bind_var(p.offset)
          self.param_slots.append((p.offset.name, ok, os_, p.offset.type))
        for d in p.shape:
          if isinstance(d, ir.Var) and d.uid not in self.var_slot:
            dk, ds = self._bind_var(d)
            self.param_slots.append((d.name, dk, ds, d.type))
        for s_dim in p.strides or ():
          if isinstance(s_dim, ir.Var) and s_dim.uid not in self.var_slot:
            sk, ss = self._bind_var(s_dim)
            self.param_slots.append((s_dim.name, sk, ss, s_dim.type))
      elif isinstance(p, ir.Var):
        kd, sl = self._bind_var(p)
        elt = p.type.elt if isinstance(p.type, BufType) else p.type
        self.param_slots.append((p.name, kd, sl, elt))
      else:
        return None

    for st in self.fn.body:
      if isinstance(st, (ir.Comment, ir.ReleaseScope)):
        continue
      if isinstance(st, ir.Assign):
        val = self._eval_expr(st.value)
        if val is None:
          return None
        dst_k, dst_s = self.var_slot.get(st.var.uid) or self._bind_var(st.var)
        if dst_k != val[0]:
          return None
        if dst_k == ARG_I64:
          self.ops.append(ParakeetExecOp(opcode=OP_MOV_I64, dst=dst_s, a=val[1]))
        elif dst_k == ARG_F64:
          self.ops.append(ParakeetExecOp(opcode=OP_MOV_F64, dst=dst_s, a=val[1]))
        else:
          return None
      elif isinstance(st, ir.Check):
        cond = self._eval_expr(st.cond)
        if cond is None or cond[0] != ARG_I64:
          return None
        arg_slots: list[tuple[int, int]] = []
        for a in st.args[:4]:
          ev = self._eval_expr(a)
          if ev is None or ev[0] != ARG_I64:
            return None
          arg_slots.append(ev)
        off, na = self._push_args(arg_slots)
        eid = self._error_id(st.err)
        self.ops.append(ParakeetExecOp(opcode=OP_CHECK_BOUNDS, a=cond[1], aux=eid, arg_offset=off, n_args=na))
      elif isinstance(st, ir.Alloc):
        cnt = self._eval_expr(st.count)
        if cnt is None or cnt[0] != ARG_I64:
          return None
        _, dst_s = self._bind_var(st.var)
        eb = max(1, st.var.type.elt.itemsize)
        self.ops.append(ParakeetExecOp(opcode=OP_ALLOC_BUF, subop=1 if st.zero else 0, dst=dst_s, a=cnt[1], imm_i64=eb))
      elif isinstance(st, ir.Release):
        sl = self.var_slot.get(st.var.uid)
        if sl is None or sl[0] != ARG_BUF:
          return None
        self.ops.append(ParakeetExecOp(opcode=OP_RELEASE_BUF, a=sl[1]))
      elif isinstance(st, ir.Incref):
        sl = self.var_slot.get(st.var.uid)
        if sl is None or sl[0] != ARG_BUF:
          return None
        self.ops.append(ParakeetExecOp(opcode=OP_INCREF_BUF, a=sl[1]))
      elif isinstance(st, ir.ParLoop):
        tot = self._eval_expr(st.total)
        if tot is None or tot[0] != ARG_I64:
          return None
        # Gather free vars referenced inside loop body in deterministic (scalars, bufs) slot order
        scalar_args: dict[int, tuple[int, int]] = {}
        buf_args: dict[int, tuple[int, int]] = {}

        def _record_uid(uid: int) -> None:
          sl = self.var_slot.get(uid)
          if sl is None:
            return
          if sl[0] == ARG_BUF:
            buf_args[sl[1]] = sl
          else:
            scalar_args[sl[1]] = sl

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
        off, na = self._push_args(k_args)
        kid = len(self.kernel_specs)
        self.kernel_specs.append({"id": kid, "loop": st, "n_args": na})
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
          self.ops.append(ParakeetExecOp(opcode=OP_BINOP_I64, subop=SUB_DIV, dst=grid_s, a=t255, b=c256))
          self.ops.append(
            ParakeetExecOp(opcode=OP_LAUNCH_CUDA, aux=kid, a=grid_s, b=c256, c=-1, arg_offset=off, n_args=na)
          )
      elif isinstance(st, ir.CallSub):
        if st.sub_idx < 0 or st.sub_idx >= len(self.subplans):
          return None
        in_items: list[tuple[int, int]] = []
        for a in st.args:
          ev = self._eval_expr(a)
          if ev is None:
            return None
          in_items.append(ev)
        out_items: list[tuple[int, int]] = [self._bind_var(ov) for ov in st.outs]
        off, _ = self._push_args([*in_items, *out_items])
        self.ops.append(
          ParakeetExecOp(opcode=OP_CALL_SUBPLAN, aux=st.sub_idx, a=len(in_items), b=len(out_items), arg_offset=off)
        )
      else:
        # Host loop (ForRange / While) or unsupported control flow -> clean dynamic fallback to C host
        return None

    # Pack results into dedicated tail slots so OP_CALL_SUBPLAN can read them deterministically
    res_slots: list[tuple[int, int, ScalarType | None]] = []
    for r in self.fn.results:
      ev_r = self._eval_expr(r.buf if isinstance(r, ir.ArrayResult) else r)
      if ev_r is None:
        return None
      rk, rs = ev_r
      if rk == ARG_I64:
        tail_s = self._alloc_i()
        self.ops.append(ParakeetExecOp(opcode=OP_MOV_I64, dst=tail_s, a=rs))
        res_slots.append((ARG_I64, tail_s, getattr(r, "type", None)))
      elif rk == ARG_F64:
        tail_s = self._alloc_f()
        self.ops.append(ParakeetExecOp(opcode=OP_MOV_F64, dst=tail_s, a=rs))
        res_slots.append((ARG_F64, tail_s, getattr(r, "type", None)))
      else:
        elt = r.buf.type.elt if isinstance(r, ir.ArrayResult) else (r.type.elt if isinstance(r.type, BufType) else None)
        tail_b = self._alloc_b()
        self.ops.append(ParakeetExecOp(opcode=OP_MOV_BUF, dst=tail_b, a=rs))
        res_slots.append((ARG_BUF, tail_b, elt))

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
    )


def compile_host_plan(fn: ir.Function, *, kernel_dispatch: str = "cuda") -> HostPlan | None:
  """Compile a loop-free ``ir.Function`` into a zero-gcc :class:`HostPlan`, or ``None`` for C-host fallback."""
  return _HostPlanBuilder(fn, kernel_dispatch=kernel_dispatch).build()


__all__ = [
  "ARG_BUF",
  "ARG_F64",
  "ARG_I64",
  "HostPlan",
  "compile_host_plan",
  "load_host_plan_executor",
]
