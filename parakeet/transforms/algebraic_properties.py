"""Unified algebraic properties inference and function-level summary layer.

Infers algebraic laws (monoids, rescaled monoids, semidirect updates, carried
witnesses, masked/option monoids, distributive semirings) and whole-function
structural summaries over Parakeet's typed operator IR — without invoking
native code generation or JIT compilation.

Abstract domain
---------------
A finite, non-recursive, meta-level abstract domain mirroring Parakeet's value
universe:

* `PrimarySummary` — a scalar or array leaf with per-axis decomposition
  into `pointwise_axes` (lifted batch/broadcast axes) and `core_axes`
  (coupled contraction/scan/stencil/indirect axes), input dependencies,
  operator kinds, exactness, and numerical stability facts.
* `StaticSummary` — compile-time static metadata (`None`, column
  names, dtypes, `RangeAxis`).
* `TupleSummary` and `RecordSummary` — finite containers carrying
  child summaries plus relational `CoupledGroupLaw`s, shared
  intermediates, and structural invariants (aligned row axes, nullable masks,
  ragged/CSR segmentation).

Container transparency
----------------------
All combiner proofs run on the flattened leaf graph after peeling off
`pointwise_axes`, then project back onto the container structure. Loose
variables, tuples, dataclasses, `MaskedArray`s, and `DataFrame` columns
yield identical inferred laws.
"""

from __future__ import annotations

import contextvars
import inspect
import itertools
import math
import sys
import threading
import types as pytypes
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction
from typing import Any

import numpy as np

from ..ndtypes import Bool, Float32, ScalarType
from ..syntax import ir, ops
from ..syntax.clone import Cloner
from ..syntax.records import Record
from .analysis import IndexFacts, is_pure_expr

# ---------------------------------------------------------------------------
# Exactness lattice
# ---------------------------------------------------------------------------


class Exactness(Enum):
  """Precision guarantee under algebraic regrouping (strongest to weakest)."""

  EXACT = "exact"
  FP_REASSOC = "fp_reassoc"
  FP_RESCALED = "fp_rescaled"
  APPROX = "approx"

  @staticmethod
  def join(*items: Exactness) -> Exactness:
    order = (Exactness.EXACT, Exactness.FP_REASSOC, Exactness.FP_RESCALED, Exactness.APPROX)
    rank = {e: i for i, e in enumerate(order)}
    best = 0
    for it in items:
      r = rank[it]
      if r > best:
        best = r
    return order[best]


# ---------------------------------------------------------------------------
# Qualified algebraic proof types & authoritative primitive axiom table
# ---------------------------------------------------------------------------

_EXACTNESS_ORDER = ("exact", "conditional", "float_approx", "fast_math", "unknown")
_EXACTNESS_RANK = {name: idx for idx, name in enumerate(_EXACTNESS_ORDER)}


def _join_exactness(*items: str) -> str:
  best = 0
  for item in items:
    r = _EXACTNESS_RANK.get(item, len(_EXACTNESS_ORDER) - 1)
    if r > best:
      best = r
  return _EXACTNESS_ORDER[best]


def _merge_caveats(*groups: Iterable[str]) -> tuple[str, ...]:
  seen: set[str] = set()
  out: list[str] = []
  for grp in groups:
    for item in grp:
      if item and item not in seen:
        seen.add(item)
        out.append(item)
  return tuple(out)


def _exactness_from_enum(ex: Exactness, *, fast_math: bool = False) -> str:
  if ex is Exactness.EXACT:
    return "exact"
  if fast_math:
    return "fast_math"
  return "float_approx"


@dataclass(frozen=True)
class PropertyProof:
  """Qualified proof of a single algebraic property with exactness and domain caveats."""

  holds: bool
  exactness: str = "exact"  # "exact" | "float_approx" | "fast_math" | "conditional" | "unknown"
  caveats: tuple[str, ...] = ()
  method: str = ""
  detail: str = ""

  def to_dict(self) -> dict[str, Any]:
    out: dict[str, Any] = {
      "holds": self.holds,
      "exactness": self.exactness,
      "caveats": list(self.caveats),
    }
    if self.method:
      out["method"] = self.method
    if self.detail:
      out["detail"] = self.detail
    return out


@dataclass(frozen=True)
class ElementProof:
  """Proven distinguished element (two-sided identity or absorbing element)."""

  value: Any
  exactness: str = "exact"  # "exact" | "float_approx" | "fast_math" | "conditional"
  caveats: tuple[str, ...] = ()
  method: str = ""

  def to_dict(self) -> dict[str, Any]:
    out: dict[str, Any] = {
      "value": self.value,
      "exactness": self.exactness,
      "caveats": list(self.caveats),
    }
    if self.method:
      out["method"] = self.method
    return out


@dataclass(frozen=True)
class PrimitiveAxiom:
  """Type-parameterized algebraic axiom record for a single scalar primitive operation."""

  op: str
  dtype: str
  arity: int
  associative: PropertyProof
  commutative: PropertyProof
  idempotent: PropertyProof
  identity: ElementProof | None = None
  absorbing: ElementProof | None = None
  monotonicity: tuple[str, ...] = ()  # per-argument: "nondecreasing" | "nonincreasing" | "unknown"
  monotonicity_exactness: str = "unknown"
  monotonicity_caveats: tuple[str, ...] = ()
  sign: PropertyProof | None = None
  caveats: tuple[str, ...] = ()
  fast_math: bool = False


@dataclass(frozen=True)
class PrimitiveOpSpec:
  """Authoritative primitive axiom descriptor parameterized by `(ScalarType, fast_math)`."""

  op: str
  arity: int
  _builder: Any

  def for_type(self, dtype: ScalarType, *, fast_math: bool = False) -> PrimitiveAxiom:
    return self._builder(self.op, dtype.strong, fast_math)

  def __call__(self, dtype: ScalarType, *, fast_math: bool = False) -> PrimitiveAxiom:
    return self.for_type(dtype, fast_math=fast_math)


def _int_bounds(tp: ScalarType) -> tuple[int, int]:
  if tp.kind == "u":
    return 0, (1 << tp.bits) - 1
  half = 1 << (tp.bits - 1)
  return -half, half - 1


def _all_ones(tp: ScalarType) -> int:
  return ((1 << tp.bits) - 1) if tp.kind == "u" else -1


def _no_proof(detail: str = "") -> PropertyProof:
  return PropertyProof(False, "exact", (), "axiom", detail)


def _ax_add(op: str, tp: ScalarType, fast_math: bool) -> PrimitiveAxiom:
  if tp.kind == "b":
    return PrimitiveAxiom(
      op=op,
      dtype=tp.name,
      arity=2,
      associative=PropertyProof(True, "exact", (), "axiom"),
      commutative=PropertyProof(True, "exact", (), "axiom"),
      idempotent=PropertyProof(True, "exact", (), "axiom"),
      identity=ElementProof(False, "exact", (), "axiom"),
      absorbing=ElementProof(True, "exact", (), "axiom"),
      monotonicity=("nondecreasing", "nondecreasing"),
      monotonicity_exactness="exact",
      fast_math=fast_math,
    )
  if tp.kind in ("i", "u"):
    return PrimitiveAxiom(
      op=op,
      dtype=tp.name,
      arity=2,
      associative=PropertyProof(True, "exact", ("modular-wraparound",), "axiom"),
      commutative=PropertyProof(True, "exact", (), "axiom"),
      idempotent=_no_proof(),
      identity=ElementProof(0, "exact", (), "axiom"),
      absorbing=None,
      monotonicity=("nondecreasing", "nondecreasing"),
      monotonicity_exactness="conditional",
      monotonicity_caveats=("modular-wraparound",),
      caveats=("modular-wraparound",),
      fast_math=fast_math,
    )
  ex = "fast_math" if fast_math else "float_approx"
  return PrimitiveAxiom(
    op=op,
    dtype=tp.name,
    arity=2,
    associative=PropertyProof(True, ex, ("float-rounding-order", "nan-propagation"), "axiom"),
    commutative=PropertyProof(True, "exact", ("nan-payload",), "axiom"),
    idempotent=_no_proof(),
    identity=ElementProof(0.0, ex, ("signed-zero",), "axiom"),
    absorbing=None,
    monotonicity=("nondecreasing", "nondecreasing"),
    monotonicity_exactness="conditional",
    monotonicity_caveats=("nan-propagation",),
    caveats=("float-rounding-order", "nan-propagation", "signed-zero"),
    fast_math=fast_math,
  )


def _ax_sub(op: str, tp: ScalarType, fast_math: bool) -> PrimitiveAxiom:
  cav = ("modular-wraparound",) if tp.kind in ("i", "u") else ("nan-propagation",)
  return PrimitiveAxiom(
    op=op,
    dtype=tp.name,
    arity=2,
    associative=_no_proof(),
    commutative=_no_proof(),
    idempotent=_no_proof(),
    identity=None,
    absorbing=None,
    monotonicity=("nondecreasing", "nonincreasing") if tp.kind != "b" else ("unknown", "unknown"),
    monotonicity_exactness="conditional" if tp.kind != "b" else "unknown",
    monotonicity_caveats=cav if tp.kind != "b" else (),
    caveats=cav if tp.kind != "b" else (),
    fast_math=fast_math,
  )


def _ax_mul(op: str, tp: ScalarType, fast_math: bool) -> PrimitiveAxiom:
  if tp.kind == "b":
    return PrimitiveAxiom(
      op=op,
      dtype=tp.name,
      arity=2,
      associative=PropertyProof(True, "exact", (), "axiom"),
      commutative=PropertyProof(True, "exact", (), "axiom"),
      idempotent=PropertyProof(True, "exact", (), "axiom"),
      identity=ElementProof(True, "exact", (), "axiom"),
      absorbing=ElementProof(False, "exact", (), "axiom"),
      monotonicity=("nondecreasing", "nondecreasing"),
      monotonicity_exactness="exact",
      fast_math=fast_math,
    )
  if tp.kind in ("i", "u"):
    return PrimitiveAxiom(
      op=op,
      dtype=tp.name,
      arity=2,
      associative=PropertyProof(True, "exact", ("modular-wraparound",), "axiom"),
      commutative=PropertyProof(True, "exact", (), "axiom"),
      idempotent=_no_proof(),
      identity=ElementProof(1, "exact", (), "axiom"),
      absorbing=ElementProof(0, "exact", (), "axiom"),
      monotonicity=("unknown", "unknown"),
      monotonicity_exactness="unknown",
      caveats=("modular-wraparound",),
      fast_math=fast_math,
    )
  ex = "fast_math" if fast_math else "float_approx"
  return PrimitiveAxiom(
    op=op,
    dtype=tp.name,
    arity=2,
    associative=PropertyProof(True, ex, ("float-rounding-order", "nan-propagation"), "axiom"),
    commutative=PropertyProof(True, "exact", ("nan-payload",), "axiom"),
    idempotent=_no_proof(),
    identity=ElementProof(1.0, "exact", (), "axiom"),
    # IEEE-754: 0.0 * inf = NaN and 0.0 * (-1.0) = -0.0, so float mul has NO absorbing element.
    absorbing=None,
    monotonicity=("unknown", "unknown"),
    monotonicity_exactness="unknown",
    caveats=("float-rounding-order", "nan-propagation", "zero-times-inf-nan"),
    fast_math=fast_math,
  )


def _ax_div_like(op: str, tp: ScalarType, fast_math: bool) -> PrimitiveAxiom:
  cavs: list[str] = ["division-by-zero"]
  if tp.kind == "i" and op in ("floordiv", "mod", "fmod"):
    cavs.append("signed-int-min-overflow")
  if tp.kind == "f":
    cavs.append("nan-propagation")
  return PrimitiveAxiom(
    op=op,
    dtype=tp.name,
    arity=2,
    associative=_no_proof(),
    commutative=_no_proof(),
    idempotent=_no_proof(),
    identity=None,
    absorbing=None,
    monotonicity=("unknown", "unknown"),
    monotonicity_exactness="unknown",
    caveats=tuple(cavs),
    fast_math=fast_math,
  )


def _ax_pow(op: str, tp: ScalarType, fast_math: bool) -> PrimitiveAxiom:
  cavs = ("nan-propagation", "domain-restriction") if tp.kind == "f" else ("modular-wraparound",)
  return PrimitiveAxiom(
    op=op,
    dtype=tp.name,
    arity=2,
    associative=_no_proof(),
    commutative=_no_proof(),
    idempotent=_no_proof(),
    identity=None,
    absorbing=None,
    monotonicity=("unknown", "unknown"),
    monotonicity_exactness="unknown",
    caveats=cavs,
    fast_math=fast_math,
  )


def _ax_minmax(op: str, tp: ScalarType, fast_math: bool) -> PrimitiveAxiom:
  is_min = op == "min"
  if tp.kind == "b":
    return PrimitiveAxiom(
      op=op,
      dtype=tp.name,
      arity=2,
      associative=PropertyProof(True, "exact", (), "axiom"),
      commutative=PropertyProof(True, "exact", (), "axiom"),
      idempotent=PropertyProof(True, "exact", (), "axiom"),
      identity=ElementProof(True if is_min else False, "exact", (), "axiom"),
      absorbing=ElementProof(False if is_min else True, "exact", (), "axiom"),
      monotonicity=("nondecreasing", "nondecreasing"),
      monotonicity_exactness="exact",
      fast_math=fast_math,
    )
  if tp.kind in ("i", "u"):
    lo, hi = _int_bounds(tp)
    return PrimitiveAxiom(
      op=op,
      dtype=tp.name,
      arity=2,
      associative=PropertyProof(True, "exact", (), "axiom"),
      commutative=PropertyProof(True, "exact", (), "axiom"),
      idempotent=PropertyProof(True, "exact", (), "axiom"),
      identity=ElementProof(hi if is_min else lo, "exact", (), "axiom"),
      absorbing=ElementProof(lo if is_min else hi, "exact", (), "axiom"),
      monotonicity=("nondecreasing", "nondecreasing"),
      monotonicity_exactness="exact",
      fast_math=fast_math,
    )
  ex = "fast_math" if fast_math else "float_approx"
  id_val = float("inf") if is_min else float("-inf")
  abs_val = float("-inf") if is_min else float("inf")
  return PrimitiveAxiom(
    op=op,
    dtype=tp.name,
    arity=2,
    associative=PropertyProof(True, "exact", ("nan-propagation", "signed-zero"), "axiom"),
    commutative=PropertyProof(True, "exact", ("nan-propagation", "signed-zero"), "axiom"),
    idempotent=PropertyProof(True, "exact", (), "axiom"),
    identity=ElementProof(id_val, ex, ("nan-propagation",), "axiom"),
    absorbing=ElementProof(abs_val, ex, ("nan-propagation",), "axiom"),
    monotonicity=("nondecreasing", "nondecreasing"),
    monotonicity_exactness="conditional",
    monotonicity_caveats=("nan-propagation",),
    caveats=("nan-propagation", "signed-zero"),
    fast_math=fast_math,
  )


def _ax_logical_bin(op: str, tp: ScalarType, fast_math: bool) -> PrimitiveAxiom:
  if op == "and":
    return PrimitiveAxiom(
      op=op,
      dtype=tp.name,
      arity=2,
      associative=PropertyProof(True, "exact", (), "axiom"),
      commutative=PropertyProof(True, "exact", (), "axiom"),
      idempotent=PropertyProof(True, "exact", (), "axiom"),
      identity=ElementProof(True, "exact", (), "axiom"),
      absorbing=ElementProof(False, "exact", (), "axiom"),
      monotonicity=("nondecreasing", "nondecreasing"),
      monotonicity_exactness="exact",
      fast_math=fast_math,
    )
  if op == "or":
    return PrimitiveAxiom(
      op=op,
      dtype=tp.name,
      arity=2,
      associative=PropertyProof(True, "exact", (), "axiom"),
      commutative=PropertyProof(True, "exact", (), "axiom"),
      idempotent=PropertyProof(True, "exact", (), "axiom"),
      identity=ElementProof(False, "exact", (), "axiom"),
      absorbing=ElementProof(True, "exact", (), "axiom"),
      monotonicity=("nondecreasing", "nondecreasing"),
      monotonicity_exactness="exact",
      fast_math=fast_math,
    )
  # xor
  return PrimitiveAxiom(
    op=op,
    dtype=tp.name,
    arity=2,
    associative=PropertyProof(True, "exact", (), "axiom"),
    commutative=PropertyProof(True, "exact", (), "axiom"),
    idempotent=_no_proof(),
    identity=ElementProof(False, "exact", (), "axiom"),
    absorbing=None,
    monotonicity=("unknown", "unknown"),
    monotonicity_exactness="unknown",
    fast_math=fast_math,
  )


def _ax_bitwise_bin(op: str, tp: ScalarType, fast_math: bool) -> PrimitiveAxiom:
  if tp.kind == "b":
    mapped = {"bitand": "and", "bitor": "or", "bitxor": "xor"}[op]
    base = _ax_logical_bin(mapped, tp, fast_math)
    return PrimitiveAxiom(
      op=op,
      dtype=base.dtype,
      arity=2,
      associative=base.associative,
      commutative=base.commutative,
      idempotent=base.idempotent,
      identity=base.identity,
      absorbing=base.absorbing,
      monotonicity=base.monotonicity,
      monotonicity_exactness=base.monotonicity_exactness,
      fast_math=fast_math,
    )
  if tp.kind not in ("i", "u"):
    return PrimitiveAxiom(
      op=op,
      dtype=tp.name,
      arity=2,
      associative=_no_proof(),
      commutative=_no_proof(),
      idempotent=_no_proof(),
      fast_math=fast_math,
    )
  ones = _all_ones(tp)
  if op == "bitand":
    return PrimitiveAxiom(
      op=op,
      dtype=tp.name,
      arity=2,
      associative=PropertyProof(True, "exact", (), "axiom"),
      commutative=PropertyProof(True, "exact", (), "axiom"),
      idempotent=PropertyProof(True, "exact", (), "axiom"),
      identity=ElementProof(ones, "exact", (), "axiom"),
      absorbing=ElementProof(0, "exact", (), "axiom"),
      monotonicity=("unknown", "unknown"),
      monotonicity_exactness="unknown",
      fast_math=fast_math,
    )
  if op == "bitor":
    return PrimitiveAxiom(
      op=op,
      dtype=tp.name,
      arity=2,
      associative=PropertyProof(True, "exact", (), "axiom"),
      commutative=PropertyProof(True, "exact", (), "axiom"),
      idempotent=PropertyProof(True, "exact", (), "axiom"),
      identity=ElementProof(0, "exact", (), "axiom"),
      absorbing=ElementProof(ones, "exact", (), "axiom"),
      monotonicity=("unknown", "unknown"),
      monotonicity_exactness="unknown",
      fast_math=fast_math,
    )
  # bitxor
  return PrimitiveAxiom(
    op=op,
    dtype=tp.name,
    arity=2,
    associative=PropertyProof(True, "exact", (), "axiom"),
    commutative=PropertyProof(True, "exact", (), "axiom"),
    idempotent=_no_proof(),
    identity=ElementProof(0, "exact", (), "axiom"),
    absorbing=None,
    monotonicity=("unknown", "unknown"),
    monotonicity_exactness="unknown",
    fast_math=fast_math,
  )


def _ax_hypot(op: str, tp: ScalarType, fast_math: bool) -> PrimitiveAxiom:
  ex = "fast_math" if fast_math else "float_approx"
  return PrimitiveAxiom(
    op=op,
    dtype=tp.name,
    arity=2,
    associative=PropertyProof(True, ex, ("float-rounding-order", "nan-propagation"), "axiom"),
    commutative=PropertyProof(True, "exact", ("nan-payload",), "axiom"),
    idempotent=_no_proof(),
    # hypot(x, 0.0) == |x| != x for x < 0, so no global identity on signed domain.
    identity=None,
    absorbing=ElementProof(float("inf"), ex, ("nan-propagation",), "axiom"),
    monotonicity=("unknown", "unknown"),
    monotonicity_exactness="unknown",
    sign=PropertyProof(True, "conditional", ("nan-propagation",), "axiom", "nonneg"),
    caveats=("float-rounding-order", "nan-propagation"),
    fast_math=fast_math,
  )


def _ax_logaddexp(op: str, tp: ScalarType, fast_math: bool) -> PrimitiveAxiom:
  ex = "fast_math" if fast_math else "float_approx"
  return PrimitiveAxiom(
    op=op,
    dtype=tp.name,
    arity=2,
    associative=PropertyProof(True, ex, ("float-rounding-order", "nan-propagation"), "axiom"),
    commutative=PropertyProof(True, "exact", ("nan-payload",), "axiom"),
    idempotent=_no_proof(),
    identity=ElementProof(float("-inf"), ex, ("nan-propagation",), "axiom"),
    absorbing=ElementProof(float("inf"), ex, ("nan-propagation",), "axiom"),
    monotonicity=("nondecreasing", "nondecreasing"),
    monotonicity_exactness="conditional",
    monotonicity_caveats=("nan-propagation",),
    caveats=("float-rounding-order", "nan-propagation"),
    fast_math=fast_math,
  )


def _ax_neg(op: str, tp: ScalarType, fast_math: bool) -> PrimitiveAxiom:
  if tp.kind == "f":
    return PrimitiveAxiom(
      op=op,
      dtype=tp.name,
      arity=1,
      associative=_no_proof(),
      commutative=_no_proof(),
      idempotent=_no_proof(),
      monotonicity=("nonincreasing",),
      monotonicity_exactness="conditional",
      monotonicity_caveats=("nan-propagation",),
      caveats=("nan-propagation",),
      fast_math=fast_math,
    )
  if tp.kind == "i":
    return PrimitiveAxiom(
      op=op,
      dtype=tp.name,
      arity=1,
      associative=_no_proof(),
      commutative=_no_proof(),
      idempotent=_no_proof(),
      monotonicity=("nonincreasing",),
      monotonicity_exactness="conditional",
      monotonicity_caveats=("signed-int-min-overflow",),
      caveats=("signed-int-min-overflow",),
      fast_math=fast_math,
    )
  return PrimitiveAxiom(
    op=op,
    dtype=tp.name,
    arity=1,
    associative=_no_proof(),
    commutative=_no_proof(),
    idempotent=_no_proof(),
    monotonicity=("unknown",),
    monotonicity_exactness="unknown",
    caveats=("modular-wraparound",),
    fast_math=fast_math,
  )


def _ax_abs(op: str, tp: ScalarType, fast_math: bool) -> PrimitiveAxiom:
  if tp.kind == "f":
    return PrimitiveAxiom(
      op=op,
      dtype=tp.name,
      arity=1,
      associative=_no_proof(),
      commutative=_no_proof(),
      idempotent=PropertyProof(True, "exact", (), "axiom"),
      monotonicity=("unknown",),
      monotonicity_exactness="unknown",
      sign=PropertyProof(True, "conditional", ("nan-propagation",), "axiom", "nonneg"),
      caveats=("nan-propagation",),
      fast_math=fast_math,
    )
  if tp.kind == "i":
    return PrimitiveAxiom(
      op=op,
      dtype=tp.name,
      arity=1,
      associative=_no_proof(),
      commutative=_no_proof(),
      idempotent=PropertyProof(True, "exact", (), "axiom"),
      monotonicity=("unknown",),
      monotonicity_exactness="unknown",
      sign=PropertyProof(False, "conditional", ("signed-int-min-overflow",), "axiom", "unknown"),
      caveats=("signed-int-min-overflow",),
      fast_math=fast_math,
    )
  return PrimitiveAxiom(
    op=op,
    dtype=tp.name,
    arity=1,
    associative=_no_proof(),
    commutative=_no_proof(),
    idempotent=PropertyProof(True, "exact", (), "axiom"),
    monotonicity=("nondecreasing",),
    monotonicity_exactness="exact",
    sign=PropertyProof(True, "exact", (), "axiom", "nonneg"),
    fast_math=fast_math,
  )


def _ax_unary_not(op: str, tp: ScalarType, fast_math: bool) -> PrimitiveAxiom:
  if op == "not":
    return PrimitiveAxiom(
      op=op,
      dtype=tp.name,
      arity=1,
      associative=_no_proof(),
      commutative=_no_proof(),
      idempotent=_no_proof(),
      monotonicity=("nonincreasing",),
      monotonicity_exactness="exact",
      fast_math=fast_math,
    )
  return PrimitiveAxiom(
    op=op,
    dtype=tp.name,
    arity=1,
    associative=_no_proof(),
    commutative=_no_proof(),
    idempotent=_no_proof(),
    monotonicity=("unknown",),
    monotonicity_exactness="unknown",
    fast_math=fast_math,
  )


def _ax_unary_float_mono(
  *,
  direction: str = "nondecreasing",
  domain_restricted: bool = False,
  sign_detail: str | None = None,
  sign_exactness: str = "conditional",
  sign_caveats: tuple[str, ...] = ("nan-propagation",),
):
  def _build(op: str, tp: ScalarType, fast_math: bool) -> PrimitiveAxiom:
    cavs = ("nan-propagation", "domain-restriction") if domain_restricted else ("nan-propagation",)
    sign_p = (
      PropertyProof(True, sign_exactness, sign_caveats, "axiom", sign_detail) if sign_detail is not None else None
    )
    return PrimitiveAxiom(
      op=op,
      dtype=tp.name,
      arity=1,
      associative=_no_proof(),
      commutative=_no_proof(),
      idempotent=_no_proof(),
      monotonicity=(direction,),
      monotonicity_exactness="conditional",
      monotonicity_caveats=cavs,
      sign=sign_p,
      caveats=_merge_caveats(cavs, sign_caveats if sign_p is not None else ()),
      fast_math=fast_math,
    )

  return _build


def _ax_select(op: str, tp: ScalarType, fast_math: bool) -> PrimitiveAxiom:
  return PrimitiveAxiom(
    op=op,
    dtype=tp.name,
    arity=3,
    associative=_no_proof(),
    commutative=_no_proof(),
    idempotent=_no_proof(),
    monotonicity=("unknown", "nondecreasing", "nondecreasing"),
    monotonicity_exactness="exact",
    fast_math=fast_math,
  )


def _ax_cmp(op: str, tp: ScalarType, fast_math: bool) -> PrimitiveAxiom:
  cavs = ("nan-propagation",) if tp.kind == "f" else ()
  if op in ("eq", "ne"):
    is_bool_assoc = tp.kind == "b"
    ident = ElementProof(True if op == "eq" else False, "exact", (), "axiom") if is_bool_assoc else None
    return PrimitiveAxiom(
      op=op,
      dtype=tp.name,
      arity=2,
      associative=PropertyProof(is_bool_assoc, "exact", (), "axiom"),
      commutative=PropertyProof(True, "exact", (), "axiom"),
      idempotent=_no_proof(),
      identity=ident,
      absorbing=None,
      monotonicity=("unknown", "unknown"),
      monotonicity_exactness="unknown",
      caveats=cavs,
      fast_math=fast_math,
    )
  mono = ("nonincreasing", "nondecreasing") if op in ("lt", "le") else ("nondecreasing", "nonincreasing")
  return PrimitiveAxiom(
    op=op,
    dtype=tp.name,
    arity=2,
    associative=_no_proof(),
    commutative=_no_proof(),
    idempotent=_no_proof(),
    monotonicity=mono,
    monotonicity_exactness="conditional" if cavs else "exact",
    monotonicity_caveats=cavs,
    caveats=cavs,
    fast_math=fast_math,
  )


# Single authoritative base axiom table for scalar primitives in Parakeet.
# All middle-end algebraic property queries derive from this table + general IR analysis.
PRIMITIVE_AXIOMS: dict[str, PrimitiveOpSpec] = {
  # Binary arithmetic
  "add": PrimitiveOpSpec("add", 2, _ax_add),
  "sub": PrimitiveOpSpec("sub", 2, _ax_sub),
  "mul": PrimitiveOpSpec("mul", 2, _ax_mul),
  "div": PrimitiveOpSpec("div", 2, _ax_div_like),
  "floordiv": PrimitiveOpSpec("floordiv", 2, _ax_div_like),
  "mod": PrimitiveOpSpec("mod", 2, _ax_div_like),
  "fmod": PrimitiveOpSpec("fmod", 2, _ax_div_like),
  "pow": PrimitiveOpSpec("pow", 2, _ax_pow),
  "hypot": PrimitiveOpSpec("hypot", 2, _ax_hypot),
  "logaddexp": PrimitiveOpSpec("logaddexp", 2, _ax_logaddexp),
  # Order / extrema
  "min": PrimitiveOpSpec("min", 2, _ax_minmax),
  "max": PrimitiveOpSpec("max", 2, _ax_minmax),
  # Logical
  "and": PrimitiveOpSpec("and", 2, _ax_logical_bin),
  "or": PrimitiveOpSpec("or", 2, _ax_logical_bin),
  "xor": PrimitiveOpSpec("xor", 2, _ax_logical_bin),
  "not": PrimitiveOpSpec("not", 1, _ax_unary_not),
  # Bitwise
  "bitand": PrimitiveOpSpec("bitand", 2, _ax_bitwise_bin),
  "bitor": PrimitiveOpSpec("bitor", 2, _ax_bitwise_bin),
  "bitxor": PrimitiveOpSpec("bitxor", 2, _ax_bitwise_bin),
  "bitnot": PrimitiveOpSpec("bitnot", 1, _ax_unary_not),
  "invert": PrimitiveOpSpec("invert", 1, _ax_unary_not),
  # Unary sign / magnitude / transcendentals
  "neg": PrimitiveOpSpec("neg", 1, _ax_neg),
  "abs": PrimitiveOpSpec("abs", 1, _ax_abs),
  "fabs": PrimitiveOpSpec("fabs", 1, _ax_abs),
  "exp": PrimitiveOpSpec(
    "exp",
    1,
    _ax_unary_float_mono(
      direction="nondecreasing",
      sign_detail="positive",
      sign_exactness="float_approx",
      sign_caveats=("float-underflow", "nan-propagation"),
    ),
  ),
  "exp2": PrimitiveOpSpec(
    "exp2",
    1,
    _ax_unary_float_mono(
      direction="nondecreasing",
      sign_detail="positive",
      sign_exactness="float_approx",
      sign_caveats=("float-underflow", "nan-propagation"),
    ),
  ),
  "expm1": PrimitiveOpSpec("expm1", 1, _ax_unary_float_mono(direction="nondecreasing")),
  "log": PrimitiveOpSpec("log", 1, _ax_unary_float_mono(direction="nondecreasing", domain_restricted=True)),
  "log2": PrimitiveOpSpec("log2", 1, _ax_unary_float_mono(direction="nondecreasing", domain_restricted=True)),
  "log1p": PrimitiveOpSpec("log1p", 1, _ax_unary_float_mono(direction="nondecreasing", domain_restricted=True)),
  "sqrt": PrimitiveOpSpec(
    "sqrt",
    1,
    _ax_unary_float_mono(
      direction="nondecreasing",
      domain_restricted=True,
      sign_detail="nonneg",
      sign_exactness="conditional",
      sign_caveats=("nan-propagation", "domain-restriction"),
    ),
  ),
  "tanh": PrimitiveOpSpec("tanh", 1, _ax_unary_float_mono(direction="nondecreasing")),
  "atan": PrimitiveOpSpec("atan", 1, _ax_unary_float_mono(direction="nondecreasing")),
  "arctan": PrimitiveOpSpec("arctan", 1, _ax_unary_float_mono(direction="nondecreasing")),
  # Conditional & comparisons
  "select": PrimitiveOpSpec("select", 3, _ax_select),
  "eq": PrimitiveOpSpec("eq", 2, _ax_cmp),
  "ne": PrimitiveOpSpec("ne", 2, _ax_cmp),
  "lt": PrimitiveOpSpec("lt", 2, _ax_cmp),
  "le": PrimitiveOpSpec("le", 2, _ax_cmp),
  "gt": PrimitiveOpSpec("gt", 2, _ax_cmp),
  "ge": PrimitiveOpSpec("ge", 2, _ax_cmp),
}


def lookup_primitive_axiom(
  op: str | None,
  dtype: ScalarType,
  *,
  fast_math: bool = False,
) -> PrimitiveAxiom | None:
  """Look up the authoritative type-parameterized algebraic axiom for primitive `op`."""
  if op is None:
    return None
  spec = PRIMITIVE_AXIOMS.get(op)
  if spec is None:
    return None
  return spec.for_type(dtype, fast_math=fast_math)


def is_associative_primitive(
  op: str | None,
  dtype: ScalarType,
  *,
  fast_math: bool = False,
) -> bool:
  """Return True iff scalar IR primitive `op` is proven associative for `dtype` by `PRIMITIVE_AXIOMS`."""
  if op not in ops.ALL_OPS:
    return False
  ax = lookup_primitive_axiom(op, dtype, fast_math=fast_math)
  return ax is not None and ax.arity == 2 and ax.associative.holds


def is_commutative_primitive(
  op: str | None,
  dtype: ScalarType,
  *,
  fast_math: bool = False,
) -> bool:
  """Return True iff scalar IR primitive `op` is proven commutative for `dtype` by `PRIMITIVE_AXIOMS`."""
  if op not in ops.ALL_OPS:
    return False
  ax = lookup_primitive_axiom(op, dtype, fast_math=fast_math)
  return ax is not None and ax.arity == 2 and ax.commutative.holds


@dataclass(frozen=True)
class FoldAlgebraicSummary:
  """Complete qualified algebraic summary for an `Fold`."""

  associative: PropertyProof
  commutative: PropertyProof
  idempotent: PropertyProof
  identity: ElementProof | None = None
  absorbing: ElementProof | None = None
  monoid_kind: str = "non_associative"
  laws: tuple[CoupledGroupLaw, ...] = ()
  counterexample: dict[str, Any] | None = None
  canonical_op: str | None = None
  is_multi_field: bool = False

  @property
  def caveats(self) -> tuple[str, ...]:
    groups: list[Iterable[str]] = [
      self.associative.caveats,
      self.commutative.caveats,
      self.idempotent.caveats,
    ]
    if self.identity is not None:
      groups.append(self.identity.caveats)
    if self.absorbing is not None:
      groups.append(self.absorbing.caveats)
    return _merge_caveats(*groups)

  def to_dict(self) -> dict[str, Any]:
    return {
      "associative": self.associative.to_dict(),
      "commutative": self.commutative.to_dict(),
      "idempotent": self.idempotent.to_dict(),
      "identity": self.identity.to_dict() if self.identity is not None else None,
      "absorbing": self.absorbing.to_dict() if self.absorbing is not None else None,
      "monoid_kind": self.monoid_kind,
      "canonical_op": self.canonical_op,
      "is_multi_field": self.is_multi_field,
      "caveats": list(self.caveats),
      "counterexample": self.counterexample,
    }


@dataclass(frozen=True)
class OperatorAlgebraicProfile:
  """Algebraic properties proven for a single data-parallel operator inside a function."""

  op_kind: str  # "IndexReduce" | "IndexScan" | "IndexScatter" | "IndexWavefront" | "ParLoop"
  op_name: str
  dtype: str
  associative: PropertyProof
  commutative: PropertyProof
  idempotent: PropertyProof
  identity: ElementProof | None = None
  absorbing: ElementProof | None = None
  monoid_kind: str = "non_associative"
  is_multi_field: bool = False
  field_dtypes: tuple[str, ...] = ()
  caveats: tuple[str, ...] = ()
  counterexample: dict[str, Any] | None = None

  def to_dict(self) -> dict[str, Any]:
    return {
      "op_kind": self.op_kind,
      "op_name": self.op_name,
      "dtype": self.dtype,
      "associative": self.associative.to_dict(),
      "commutative": self.commutative.to_dict(),
      "idempotent": self.idempotent.to_dict(),
      "identity": self.identity.to_dict() if self.identity is not None else None,
      "absorbing": self.absorbing.to_dict() if self.absorbing is not None else None,
      "monoid_kind": self.monoid_kind,
      "is_multi_field": self.is_multi_field,
      "field_dtypes": list(self.field_dtypes),
      "caveats": list(self.caveats),
      "counterexample": self.counterexample,
    }

  def format(self) -> str:
    parts = [
      f"assoc={self.associative.holds}({self.associative.exactness})",
      f"comm={self.commutative.holds}({self.commutative.exactness})",
      f"idem={self.idempotent.holds}",
    ]
    if self.identity is not None:
      parts.append(f"id={self.identity.value!r}({self.identity.exactness})")
    if self.absorbing is not None:
      parts.append(f"absorb={self.absorbing.value!r}({self.absorbing.exactness})")
    if self.caveats:
      parts.append(f"caveats=[{', '.join(self.caveats)}]")
    return f"{self.op_kind}({self.op_name}: {self.dtype}) [{self.monoid_kind}]: {', '.join(parts)}"


def _fmt_proof(p: PropertyProof, *, show_detail: bool = False) -> str:
  head = p.detail if (show_detail and p.detail) else str(p.holds)
  if p.caveats:
    return f"{head} ({p.exactness}; caveats: {', '.join(p.caveats)})"
  return f"{head} ({p.exactness})"


def _fmt_elem(e: ElementProof | None) -> str:
  if e is None:
    return "None"
  if e.caveats:
    return f"{e.value!r} ({e.exactness}; caveats: {', '.join(e.caveats)})"
  return f"{e.value!r} ({e.exactness})"


@dataclass(frozen=True)
class AlgebraicSignature:
  """Post-specialization algebraic type signature for a compiled or elaborated function."""

  name: str
  arg_types: tuple[str, ...]
  return_types: tuple[str, ...]
  kind: str  # "binary_combiner" | "unary_scalar" | "scalar_function" | "array_kernel"
  pure: bool = True
  mutates_inputs: bool = False
  may_raise: bool = False
  associative: PropertyProof | None = None
  commutative: PropertyProof | None = None
  idempotent: PropertyProof | None = None
  identity: ElementProof | None = None
  absorbing: ElementProof | None = None
  monoid_kind: str | None = None
  counterexample: dict[str, Any] | None = None
  canonical_op: str | None = None
  combiner_laws: tuple[CoupledGroupLaw, ...] = ()
  sign: str | None = None
  sign_proof: PropertyProof | None = None
  monotonicity: PropertyProof | None = None
  homomorphisms: tuple[HomomorphismLaw, ...] = ()
  operators: tuple[OperatorAlgebraicProfile, ...] = ()
  caveats: tuple[str, ...] = ()
  fast_math: bool = False

  def to_dict(self) -> dict[str, Any]:
    return {
      "name": self.name,
      "arg_types": list(self.arg_types),
      "return_types": list(self.return_types),
      "kind": self.kind,
      "pure": self.pure,
      "mutates_inputs": self.mutates_inputs,
      "may_raise": self.may_raise,
      "associative": self.associative.to_dict() if self.associative is not None else None,
      "commutative": self.commutative.to_dict() if self.commutative is not None else None,
      "idempotent": self.idempotent.to_dict() if self.idempotent is not None else None,
      "identity": self.identity.to_dict() if self.identity is not None else None,
      "absorbing": self.absorbing.to_dict() if self.absorbing is not None else None,
      "monoid_kind": self.monoid_kind,
      "counterexample": self.counterexample,
      "canonical_op": self.canonical_op,
      "sign": self.sign,
      "sign_proof": self.sign_proof.to_dict() if self.sign_proof is not None else None,
      "monotonicity": self.monotonicity.to_dict() if self.monotonicity is not None else None,
      "homomorphisms": [
        {
          "in_op": h.in_op,
          "out_op": h.out_op,
          "preserves_identity": h.preserves_identity,
          "exactness": h.exactness.value,
          "proof_method": h.proof_method,
        }
        for h in self.homomorphisms
      ],
      "operators": [op.to_dict() for op in self.operators],
      "caveats": list(self.caveats),
      "fast_math": self.fast_math,
    }

  def format(self) -> str:
    args_s = ", ".join(self.arg_types)
    if len(self.return_types) == 0:
      ret_s = "None"
    elif len(self.return_types) == 1:
      ret_s = self.return_types[0]
    else:
      ret_s = f"({', '.join(self.return_types)})"
    purity_tags: list[str] = ["pure" if self.pure else "impure"]
    if self.mutates_inputs:
      purity_tags.append("mutates_inputs")
    if self.may_raise:
      purity_tags.append("may_raise")
    kind_s = f"{self.kind} [{self.monoid_kind}]" if self.monoid_kind else self.kind
    lines = [
      f"{self.name} : ({args_s}) -> {ret_s}",
      f"  kind: {kind_s} ({', '.join(purity_tags)})",
    ]
    if self.associative is not None:
      lines.append(f"  associative: {_fmt_proof(self.associative)}")
    if self.commutative is not None:
      lines.append(f"  commutative: {_fmt_proof(self.commutative)}")
    if self.idempotent is not None:
      lines.append(f"  idempotent: {_fmt_proof(self.idempotent)}")
    if self.associative is not None:
      lines.append(f"  identity: {_fmt_elem(self.identity)}")
      lines.append(f"  absorbing: {_fmt_elem(self.absorbing)}")
    if self.counterexample is not None:
      ce = self.counterexample
      lines.append(
        f"  counterexample: a={ce.get('a')!r}, b={ce.get('b')!r}, c={ce.get('c')!r} "
        f"(left={ce.get('left')!r} != right={ce.get('right')!r})"
      )
    if self.sign_proof is not None and self.sign_proof.holds:
      lines.append(f"  sign: {_fmt_proof(self.sign_proof, show_detail=True)}")
    elif self.sign is not None:
      lines.append(f"  sign: {self.sign}")
    if self.monotonicity is not None:
      lines.append(f"  monotonicity: {_fmt_proof(self.monotonicity, show_detail=True)}")
    if self.homomorphisms:
      h_strs = [
        f"({h.in_op}) -> ({h.out_op})" + (" [preserves_identity]" if h.preserves_identity else "")
        for h in self.homomorphisms
      ]
      lines.append(f"  homomorphisms: {', '.join(h_strs)}")
    if self.operators:
      lines.append("  operators:")
      for op_p in self.operators:
        lines.append(f"    - {op_p.format()}")
    if self.caveats:
      lines.append(f"  caveats: {', '.join(self.caveats)}")
    return "\n".join(lines)

  def __str__(self) -> str:
    return self.format()


# ---------------------------------------------------------------------------
# Stratified abstract domain (non-recursive, meta-level)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AxisRole:
  """Role of a single array axis in a computation."""

  axis: int
  kind: str  # "pointwise" | "contraction" | "scan" | "stencil" | "indirect" | "broadcast"
  extent: str | None = None
  shared_group: str | None = None


@dataclass(frozen=True)
class StabilityFacts:
  """Numerical stability properties observed on a leaf or combiner."""

  shift_invariant: bool = False
  needs_wide_accumulator: bool = False
  division_guarded: bool = False


@dataclass(frozen=True)
class PrimarySummary:
  """Summary of a scalar or array leaf."""

  path: str
  dtype: str
  ndim: int
  pointwise_axes: tuple[AxisRole, ...] = ()
  core_axes: tuple[AxisRole, ...] = ()
  depends_on: frozenset[str] = frozenset()
  operator_kinds: frozenset[str] = frozenset()
  exactness: Exactness = Exactness.EXACT
  stability: StabilityFacts = field(default_factory=StabilityFacts)
  opaque_reason: str | None = None


@dataclass(frozen=True)
class StaticSummary:
  """Compile-time static metadata leaf (column names, dtypes, None, etc.)."""

  path: str
  value: Any


@dataclass(frozen=True)
class CoupledGroupLaw:
  """Joint algebraic law over a coupled subset of flattened state leaves."""

  leaf_paths: tuple[str, ...]
  kind: str  # "monoid" | "semidirect" | "rescaled_monoid" | "witnessed_monoid" | "masked_monoid" | "opaque"
  associative: bool
  commutative: bool
  idempotent: bool
  identity: tuple[Any, ...] | None = None
  exactness: Exactness = Exactness.APPROX
  pointwise_axes: tuple[int, ...] = ()
  core_axes: tuple[int, ...] = ()
  control_paths: tuple[str, ...] = ()
  payload_paths: tuple[str, ...] = ()
  canonical_op: str | None = None
  proof_method: str = ""
  stability: StabilityFacts = field(default_factory=StabilityFacts)
  reason: str | None = None
  counterexample: dict[str, Any] | None = None


@dataclass(frozen=True)
class SemiringLaw:
  """Certified commutative distributive semiring `(add_op, mul_op)`."""

  add_op: str
  mul_op: str
  add_identity: Any
  mul_identity: Any
  annihilator: Any
  left_distributive: bool
  right_distributive: bool
  exactness: Exactness
  proof_method: str
  mul_associative: bool = True
  mul_commutative: bool = True


@dataclass(frozen=True)
class BinaryOpSpec:
  """Self-contained pure binary IR payload `expr(lhs_var, rhs_var)` with optional local scalar stmts."""

  expr: ir.Expr
  lhs_var: ir.Var
  rhs_var: ir.Var
  body_stmts: tuple[ir.Stmt, ...] = ()
  prim_op: str | None = None

  @staticmethod
  def from_prim(op: str, elt: ScalarType) -> BinaryOpSpec:
    lx, ry = ir.Var("lx", elt), ir.Var("ry", elt)
    return BinaryOpSpec(ops.prim(op, (lx, ry), elt), lx, ry, (), prim_op=op)

  def apply(
    self,
    a: ir.Expr,
    b: ir.Expr,
    elt: ScalarType,
    out_stmts: list[ir.Stmt] | None = None,
  ) -> ir.Expr:
    """Instantiate this binary payload on operands `(a, b)`."""
    if self.prim_op is not None and not self.body_stmts:
      return ops.prim(self.prim_op, (a, b), elt)
    lhs_sub: ir.Expr = a
    rhs_sub: ir.Expr = b
    if out_stmts is not None:
      lhs_uses = sum(1 for v in ir.walk_expr(self.expr) if isinstance(v, ir.Var) and v.uid == self.lhs_var.uid)
      rhs_uses = sum(1 for v in ir.walk_expr(self.expr) if isinstance(v, ir.Var) and v.uid == self.rhs_var.uid)
      for st in self.body_stmts:
        for ex in ir.stmt_exprs(st):
          lhs_uses += sum(1 for v in ir.walk_expr(ex) if isinstance(v, ir.Var) and v.uid == self.lhs_var.uid)
          rhs_uses += sum(1 for v in ir.walk_expr(ex) if isinstance(v, ir.Var) and v.uid == self.rhs_var.uid)
      if lhs_uses > 1 and not isinstance(a, (ir.Var, ir.Const)):
        lv = ir.Var("ml", elt)
        out_stmts.append(ir.Assign(lv, a))
        lhs_sub = lv
      if rhs_uses > 1 and not isinstance(b, (ir.Var, ir.Const)):
        rv = ir.Var("mr", elt)
        out_stmts.append(ir.Assign(rv, b))
        rhs_sub = rv
    cl = Cloner({self.lhs_var.uid: lhs_sub, self.rhs_var.uid: rhs_sub})
    if self.body_stmts:
      cloned = cl.block(list(self.body_stmts))
      if out_stmts is not None:
        out_stmts.extend(cloned)
        return cl.expr(self.expr)
      defs = {s.var.uid: s.value for s in cloned if isinstance(s, ir.Assign)}
      return _inline_pure_local_defs(cl.expr(self.expr), defs)
    return cl.expr(self.expr)


@dataclass(frozen=True)
class HomomorphismLaw:
  """Certified algebraic homomorphism `f(a ⊕_in b) == f(a) ⊕_out f(b)`."""

  in_op: str
  out_op: str
  preserves_identity: bool
  exactness: Exactness
  proof_method: str


@dataclass(frozen=True)
class SharedIntermediate:
  """Intermediate buffer or expression shared by multiple sibling output leaves."""

  producer_kind: str
  consumer_paths: tuple[str, ...]


@dataclass(frozen=True)
class StructuralInvariant:
  """Cross-field structural invariant on columnar / nullable / segmented records."""

  kind: str  # "aligned_row_axis" | "nullable_mask" | "ragged_segments" | "csr_segments"
  fields: tuple[str, ...]


@dataclass(frozen=True)
class TupleSummary:
  """Fixed-arity tuple summary with optional relational laws and sharing."""

  path: str
  items: tuple[ValueSummary, ...]
  coupled_groups: tuple[CoupledGroupLaw, ...] = ()
  shared_intermediates: tuple[SharedIntermediate, ...] = ()


@dataclass(frozen=True)
class RecordSummary:
  """Named record / dataclass / DataFrame / Table / MaskedArray summary."""

  path: str
  record_type: type
  fields: dict[str, ValueSummary]
  coupled_groups: tuple[CoupledGroupLaw, ...] = ()
  shared_intermediates: tuple[SharedIntermediate, ...] = ()
  invariants: tuple[StructuralInvariant, ...] = ()


ValueSummary = PrimarySummary | StaticSummary | TupleSummary | RecordSummary


@dataclass(frozen=True)
class FunctionAlgebraicSummary:
  """Top-level algebraic summary returned by `inspect_algebraic_properties`."""

  name: str
  inputs: TupleSummary
  output: ValueSummary
  combiner_laws: tuple[CoupledGroupLaw, ...] = ()
  semirings: tuple[SemiringLaw, ...] = ()
  shared_intermediates: tuple[SharedIntermediate, ...] = ()
  operator_kinds: frozenset[str] = frozenset()
  graph: Any = None  # AlgebraicGraph lifted from the operator IR

  @property
  def is_associative(self) -> bool:
    """True when the function has combiner shape and every coupled state group is proven associative."""
    return bool(self.combiner_laws) and all(law.associative for law in self.combiner_laws)

  @property
  def is_commutative(self) -> bool:
    """True when every coupled state group is proven associative and commutative."""
    return bool(self.combiner_laws) and all(law.associative and law.commutative for law in self.combiner_laws)

  @property
  def exactness(self) -> Exactness:
    if self.combiner_laws:
      return Exactness.join(*(law.exactness for law in self.combiner_laws))
    leaves = _collect_primary_summaries(self.output)
    return Exactness.join(*(lf.exactness for lf in leaves)) if leaves else Exactness.EXACT

  def format(self) -> str:
    lines = [f"FunctionAlgebraicSummary({self.name})"]
    if self.operator_kinds:
      lines.append(f"  operators: {', '.join(sorted(self.operator_kinds))}")
    lines.append("  output:")
    _fmt_value_summary(self.output, lines, indent="    ")
    if self.combiner_laws:
      lines.append("  combiner_laws:")
      for law in self.combiner_laws:
        flags = []
        if law.associative:
          flags.append("associative")
        if law.commutative:
          flags.append("commutative")
        if law.idempotent:
          flags.append("idempotent")
        if not flags:
          flags.append("opaque")
        extra = f" exactness={law.exactness.value}"
        if law.canonical_op:
          extra += f" op={law.canonical_op}"
        if law.identity is not None:
          extra += f" identity={law.identity}"
        if law.pointwise_axes or law.core_axes:
          extra += f" pointwise={law.pointwise_axes} core={law.core_axes}"
        if law.control_paths:
          extra += f" control={law.control_paths} payload={law.payload_paths}"
        if law.reason:
          extra += f" reason={law.reason!r}"
        lines.append(f"    [{law.kind}] {', '.join(law.leaf_paths)}: {' '.join(flags)}{extra}")
    if self.semirings:
      lines.append("  semirings:")
      for sr in self.semirings:
        lines.append(
          f"    ({sr.add_op}, {sr.mul_op}) add_id={sr.add_identity} mul_id={sr.mul_identity} "
          f"exactness={sr.exactness.value}"
        )
    if self.shared_intermediates:
      lines.append("  shared_intermediates:")
      for sh in self.shared_intermediates:
        lines.append(f"    {sh.producer_kind} -> {', '.join(sh.consumer_paths)}")
    if self.graph is not None and getattr(self.graph, "relations", ()):
      lines.append("  relations:")
      from .algebraic_graph import _fmt_relation

      for rel in self.graph.relations:
        lines.append(f"    {_fmt_relation(rel)}")
    return "\n".join(lines)

  def __str__(self) -> str:
    return self.format()


def _collect_primary_summaries(node: ValueSummary) -> list[PrimarySummary]:
  out: list[PrimarySummary] = []

  def walk(v: ValueSummary) -> None:
    if isinstance(v, PrimarySummary):
      out.append(v)
    elif isinstance(v, TupleSummary):
      for item in v.items:
        walk(item)
    elif isinstance(v, RecordSummary):
      for item in v.fields.values():
        walk(item)

  walk(node)
  return out


def _fmt_value_summary(v: ValueSummary, lines: list[str], indent: str) -> None:
  if isinstance(v, StaticSummary):
    lines.append(f"{indent}{v.path}: Static({v.value!r})")
  elif isinstance(v, PrimarySummary):
    pw = tuple(a.axis for a in v.pointwise_axes)
    cr = tuple(f"{a.axis}:{a.kind}" for a in v.core_axes)
    deps = ", ".join(sorted(v.depends_on)) if v.depends_on else "const"
    lines.append(
      f"{indent}{v.path}: {v.dtype}[ndim={v.ndim}] pointwise={pw} core={cr} deps=({deps}) exactness={v.exactness.value}"
    )
  elif isinstance(v, TupleSummary):
    lines.append(f"{indent}{v.path}: Tuple")
    for item in v.items:
      _fmt_value_summary(item, lines, indent + "  ")
  elif isinstance(v, RecordSummary):
    inv = f" invariants={[i.kind for i in v.invariants]}" if v.invariants else ""
    lines.append(f"{indent}{v.path}: Record({v.record_type.__name__}){inv}")
    for child in v.fields.values():
      _fmt_value_summary(child, lines, indent + "  ")


# ---------------------------------------------------------------------------
# Canonical symbolic algebra (Poly / Rat / LogRat / MaxSet / MinSet / Piecewise)
# ---------------------------------------------------------------------------

_MAX_POLY_TERMS = 512
_MAX_BRANCHES = 32


class _SymOverflow(Exception):
  """Raised when symbolic expansion exceeds safe complexity caps."""


@dataclass(frozen=True, order=True)
class _SymVar:
  name: str


@dataclass(frozen=True)
class _ExpAtom:
  """`exp(exponent)` where `exponent` is a canonical `_Poly` with zero constant term."""

  exponent: tuple[tuple[tuple[tuple[Any, int], ...], Fraction], ...]
  base: str = "e"  # "e" or "2"


@dataclass(frozen=True)
class _PowAtom:
  """`base ** exp` for a positive finite constant exponent `exp > 0`."""

  base: Any
  exp: Fraction


@dataclass(frozen=True)
class _OpaqueAtom:
  op: str
  args: tuple[Any, ...]


def _atom_key(atom: Any) -> tuple[int, Any]:
  if isinstance(atom, _SymVar):
    return (0, atom.name)
  if isinstance(atom, _ExpAtom):
    return (1, atom.base, len(atom.exponent), str(atom.exponent))
  if isinstance(atom, _MaxSet):
    return (2, len(atom.terms), str(atom))
  if isinstance(atom, _MinSet):
    return (3, len(atom.terms), str(atom))
  if isinstance(atom, _PowAtom):
    return (4, str(atom.exp), str(atom.base))
  return (5, str(atom))


def _norm_monomial(pairs: dict[Any, int]) -> tuple[tuple[Any, int], ...]:
  items = [(a, p) for a, p in pairs.items() if p != 0]
  items.sort(key=lambda kv: _atom_key(kv[0]))
  return tuple(items)


class _Poly:
  """Exact multivariate polynomial over `Fraction` with `exp(u)*exp(v) -> exp(u+v)`."""

  __slots__ = ("terms", "_hash")

  def __init__(self, terms: dict[tuple[tuple[Any, int], ...], Fraction]):
    cleaned = {m: c for m, c in terms.items() if c != 0}
    if len(cleaned) > _MAX_POLY_TERMS:
      raise _SymOverflow
    self.terms = cleaned
    self._hash: int | None = None

  @staticmethod
  def const(val: int | float | Fraction) -> _Poly:
    if isinstance(val, Fraction):
      f = val
    elif isinstance(val, (bool, int)):
      f = Fraction(int(val))
    else:
      if not math.isfinite(val):
        raise _SymOverflow
      f = Fraction(val).limit_denominator(10**9)
    return _Poly({(): f} if f != 0 else {})

  @staticmethod
  def atom(a: Any) -> _Poly:
    return _Poly({((a, 1),): Fraction(1)})

  def is_zero(self) -> bool:
    return not self.terms

  def is_const(self) -> bool:
    return not self.terms or (len(self.terms) == 1 and () in self.terms)

  def const_val(self) -> Fraction:
    return self.terms.get((), Fraction(0))

  def canonical_key(self) -> tuple[tuple[tuple[tuple[Any, int], ...], Fraction], ...]:
    items = list(self.terms.items())
    items.sort(key=lambda kv: (len(kv[0]), tuple((_atom_key(a), p) for a, p in kv[0])))
    return tuple(items)

  def __hash__(self) -> int:
    if self._hash is None:
      self._hash = hash(self.canonical_key())
    return self._hash

  def __eq__(self, other: object) -> bool:
    return isinstance(other, _Poly) and self.terms == other.terms

  def __neg__(self) -> _Poly:
    return _Poly({m: -c for m, c in self.terms.items()})

  def __add__(self, other: _Poly) -> _Poly:
    out = dict(self.terms)
    for m, c in other.terms.items():
      nc = out.get(m, Fraction(0)) + c
      if nc == 0:
        out.pop(m, None)
      else:
        out[m] = nc
    return _Poly(out)

  def __sub__(self, other: _Poly) -> _Poly:
    return self + (-other)

  def __mul__(self, other: _Poly) -> _Poly:
    if self.is_zero() or other.is_zero():
      return _POLY_ZERO
    out: dict[tuple[tuple[Any, int], ...], Fraction] = {}
    for m1, c1 in self.terms.items():
      for m2, c2 in other.terms.items():
        m = _mul_monomials(m1, m2)
        nc = out.get(m, Fraction(0)) + c1 * c2
        if nc == 0:
          out.pop(m, None)
        else:
          out[m] = nc
        if len(out) > _MAX_POLY_TERMS:
          raise _SymOverflow
    return _Poly(out)

  def scale(self, k: Fraction) -> _Poly:
    if k == 0 or self.is_zero():
      return _POLY_ZERO
    return _Poly({m: c * k for m, c in self.terms.items()})

  def __repr__(self) -> str:
    return f"_Poly({self.terms!r})"


_POLY_ZERO = _Poly({})
_POLY_ONE = _Poly({(): Fraction(1)})


def _poly_from_key(key: tuple[tuple[tuple[tuple[Any, int], ...], Fraction], ...]) -> _Poly:
  return _Poly(dict(key))


def _mul_monomials(
  m1: tuple[tuple[Any, int], ...],
  m2: tuple[tuple[Any, int], ...],
) -> tuple[tuple[Any, int], ...]:
  """Multiply two monomials, combining `exp(u)^p * exp(v)^q -> exp(p*u + q*v)`."""
  if not m1:
    return m2
  if not m2:
    return m1
  acc: dict[Any, int] = {}
  exp_acc: dict[str, _Poly] = {}
  for mono in (m1, m2):
    for atom, power in mono:
      if isinstance(atom, _ExpAtom):
        base = atom.base
        prev = exp_acc.get(base, _POLY_ZERO)
        exp_acc[base] = prev + _poly_from_key(atom.exponent).scale(Fraction(power))
      else:
        acc[atom] = acc.get(atom, 0) + power
  for base, ep in exp_acc.items():
    if not ep.is_zero():
      acc[_ExpAtom(ep.canonical_key(), base)] = 1
  return _norm_monomial(acc)


def _make_exp_poly(ep: _Poly, base: str = "e") -> _Poly:
  if ep.is_zero():
    return _POLY_ONE
  # Factor out constant term only when zero; keep non-zero constants inside ExpAtom so exp(c)*exp(-c) = 1.
  return _Poly.atom(_ExpAtom(ep.canonical_key(), base))


@dataclass(frozen=True)
class _Rat:
  """Exact rational expression `num / den` over `_Poly`."""

  num: _Poly
  den: _Poly = _POLY_ONE

  @staticmethod
  def make(num: _Poly, den: _Poly = _POLY_ONE) -> _Rat:
    if den.is_zero():
      raise _SymOverflow
    if num.is_zero():
      return _RAT_ZERO
    if num == den:
      return _RAT_ONE
    if den.is_const():
      return _Rat(num.scale(Fraction(1) / den.const_val()), _POLY_ONE)
    # Normalize sign/leading coefficient of denominator for canonical hashing
    d_key = den.canonical_key()
    lead_c = d_key[0][1]
    if lead_c != 1:
      inv = Fraction(1) / lead_c
      num = num.scale(inv)
      den = den.scale(inv)
    # Cancel common single-term (monomial) factors (including ExpAtom cancellation!)
    if len(num.terms) == 1 and len(den.terms) == 1:
      (nm, nc) = next(iter(num.terms.items()))
      (dm, dc) = next(iter(den.terms.items()))
      if nm == dm:
        return _Rat(_Poly.const(nc / dc), _POLY_ONE)
    return _Rat(num, den)

  def is_zero(self) -> bool:
    return self.num.is_zero()

  def is_poly(self) -> bool:
    return self.den == _POLY_ONE

  def __neg__(self) -> _Rat:
    return _Rat(-self.num, self.den)

  def __add__(self, other: _Rat) -> _Rat:
    if self.den == other.den:
      return _Rat.make(self.num + other.num, self.den)
    return _Rat.make(self.num * other.den + other.num * self.den, self.den * other.den)

  def __sub__(self, other: _Rat) -> _Rat:
    return self + (-other)

  def __mul__(self, other: _Rat) -> _Rat:
    # Fast exact factor cancellation (crucial for normalized FlashAttention: l12 * (num / l12)!)
    n1, d1 = self.num, self.den
    n2, d2 = other.num, other.den
    if n1 == d2:
      n1 = d2 = _POLY_ONE
    if n2 == d1:
      n2 = d1 = _POLY_ONE
    return _Rat.make(n1 * n2, d1 * d2)

  def __truediv__(self, other: _Rat) -> _Rat:
    if other.num.is_zero():
      raise _SymOverflow
    return self * _Rat(other.den, other.num)


_RAT_ZERO = _Rat(_POLY_ZERO, _POLY_ONE)
_RAT_ONE = _Rat(_POLY_ONE, _POLY_ONE)


def _rat_equal(a: _Rat, b: _Rat) -> bool:
  if a.num == b.num and a.den == b.den:
    return True
  return (a.num * b.den - b.num * a.den).is_zero()


@dataclass(frozen=True)
class _LogRat:
  """Canonical log-domain value `log_base(arg)` where `arg` is a `_Rat`."""

  arg: _Rat
  base: str = "e"


@dataclass(frozen=True)
class _MaxSet:
  """Associative, commutative, idempotent `max` over a canonical frozenset of terms."""

  terms: frozenset[Any]

  @staticmethod
  def of(*items: Any) -> Any:
    flat: list[Any] = []
    for it in items:
      if isinstance(it, _MaxSet):
        flat.extend(it.terms)
      else:
        flat.append(it)
    # Deduplicate using exact equality
    uniq: list[Any] = []
    for it in flat:
      if not any(_sym_equal(it, u) for u in uniq):
        uniq.append(it)
    if len(uniq) == 1:
      return uniq[0]
    return _MaxSet(frozenset(uniq))


@dataclass(frozen=True)
class _MinSet:
  """Associative, commutative, idempotent `min` over a canonical frozenset of terms."""

  terms: frozenset[Any]

  @staticmethod
  def of(*items: Any) -> Any:
    flat: list[Any] = []
    for it in items:
      if isinstance(it, _MinSet):
        flat.extend(it.terms)
      else:
        flat.append(it)
    uniq: list[Any] = []
    for it in flat:
      if not any(_sym_equal(it, u) for u in uniq):
        uniq.append(it)
    if len(uniq) == 1:
      return uniq[0]
    return _MinSet(frozenset(uniq))


@dataclass(frozen=True)
class _BoolExpr:
  """Canonical boolean / comparison expression for piecewise guards."""

  op: str  # "const" | "var" | "not" | "and" | "or" | "xor" | "lt" | "le" | "gt" | "ge" | "eq" | "ne"
  args: tuple[Any, ...]


@dataclass(frozen=True)
class _SymInf:
  """Extended-real infinity (+inf when sign=+1, -inf when sign=-1)."""

  sign: int  # +1 or -1


@dataclass(frozen=True)
class _SymNaN:
  """Extended-IEEE NaN sentinel value for symbolic NaN-world verification."""


_POS_INF = _SymInf(1)
_NEG_INF = _SymInf(-1)
_SYM_NAN = _SymNaN()


def _sym_inf(sign: int) -> _SymInf:
  return _POS_INF if sign > 0 else _NEG_INF


def _sym_sentinel(tag: int) -> _SymInf | _SymNaN:
  if tag == 0:
    return _SYM_NAN
  return _POS_INF if tag > 0 else _NEG_INF


@dataclass(frozen=True)
class _Piecewise:
  """Conditional expression `select(cond, then_val, else_val)`."""

  cond: _BoolExpr
  then_val: Any
  else_val: Any


# ---- Symbolic boolean helpers ----

_BOOL_TRUE = _BoolExpr("const", (True,))
_BOOL_FALSE = _BoolExpr("const", (False,))


def _bool_not(b: _BoolExpr) -> _BoolExpr:
  if b.op == "const":
    return _BOOL_FALSE if b.args[0] else _BOOL_TRUE
  if b.op == "not":
    return b.args[0]
  flip = {"lt": "ge", "le": "gt", "gt": "le", "ge": "lt", "eq": "ne", "ne": "eq"}
  if b.op in flip:
    return _BoolExpr(flip[b.op], b.args)
  return _BoolExpr("not", (b,))


def _bool_cmp(op: str, a: Any, b: Any) -> _BoolExpr:
  # Canonicalize `a - b cmp 0` -> `a cmp b` and flip `gt`/`ge` to `lt`/`le` when comparing polynomials
  if isinstance(a, _Rat) and isinstance(b, _Rat) and a.is_poly() and b.is_poly():
    diff = a.num - b.num
    if diff.is_zero():
      return _BOOL_TRUE if op in ("eq", "le", "ge") else _BOOL_FALSE
    if diff.is_const():
      v = diff.const_val()
      res = {
        "lt": v < 0,
        "le": v <= 0,
        "gt": v > 0,
        "ge": v >= 0,
        "eq": v == 0,
        "ne": v != 0,
      }[op]
      return _BOOL_TRUE if res else _BOOL_FALSE
    # Normalize `(a - b) >= 0` -> `a >= b` for cleaner branch matching (e.g. abs(a - b) with max(a, b))
    if b.is_zero() and len(a.num.terms) == 2:
      items = list(a.num.terms.items())
      (m1, c1), (m2, c2) = items
      if c1 == 1 and c2 == -1:
        a, b = _Rat(_Poly({m1: Fraction(1)})), _Rat(_Poly({m2: Fraction(1)}))
      elif c1 == -1 and c2 == 1:
        a, b = _Rat(_Poly({m2: Fraction(1)})), _Rat(_Poly({m1: Fraction(1)}))
  return _BoolExpr(op, (a, b))


def _bool_and(a: _BoolExpr, b: _BoolExpr) -> _BoolExpr:
  if a == _BOOL_FALSE or b == _BOOL_FALSE:
    return _BOOL_FALSE
  if a == _BOOL_TRUE:
    return b
  if b == _BOOL_TRUE:
    return a
  if a == b:
    return a
  if a == _bool_not(b):
    return _BOOL_FALSE
  return _BoolExpr("and", (a, b))


def _bool_or(a: _BoolExpr, b: _BoolExpr) -> _BoolExpr:
  if a == _BOOL_TRUE or b == _BOOL_TRUE:
    return _BOOL_TRUE
  if a == _BOOL_FALSE:
    return b
  if b == _BOOL_FALSE:
    return a
  if a == b:
    return a
  if a == _bool_not(b):
    return _BOOL_TRUE
  return _BoolExpr("or", (a, b))


def _bool_xor(a: _BoolExpr, b: _BoolExpr) -> _BoolExpr:
  if a == _BOOL_FALSE:
    return b
  if b == _BOOL_FALSE:
    return a
  if a == _BOOL_TRUE:
    return _bool_not(b)
  if b == _BOOL_TRUE:
    return _bool_not(a)
  if a == b:
    return _BOOL_FALSE
  return _BoolExpr("xor", (a, b))


# ---- Symbolic arithmetic with Piecewise lifting ----


def _lift_unary(fn, x: Any, depth: int = 0) -> Any:
  if isinstance(x, _Piecewise):
    if depth > 6:
      raise _SymOverflow
    return _make_piecewise(x.cond, _lift_unary(fn, x.then_val, depth + 1), _lift_unary(fn, x.else_val, depth + 1))
  return fn(x)


def _simplify_under_guard(e: Any, guard: _BoolExpr) -> Any:
  """Simplify `MaxSet` / `MinSet` inside `e` when `guard` is a direct comparison `x cmp y`."""
  if guard.op not in ("lt", "le", "gt", "ge"):
    return e
  lhs, rhs = guard.args

  def _matches_log_ratio(t0: Any, t1: Any) -> tuple[Any, Any] | None:
    """Detect guard `exp(t0) / exp(t1) >= 1` (equivalently `t0 >= t1`) for LogRat terms."""
    if not (isinstance(lhs, _Rat) and isinstance(rhs, _Rat) and _rat_equal(rhs, _RAT_ONE)):
      return None
    try:
      diff = _sym_sub(t0, t1)
      if isinstance(diff, _LogRat) and _rat_equal(diff.arg, lhs):
        return (t0, t1)
      diff_rev = _sym_sub(t1, t0)
      if isinstance(diff_rev, _LogRat) and _rat_equal(diff_rev.arg, lhs):
        return (t1, t0)
    except _SymOverflow:
      pass
    return None

  if isinstance(e, _MaxSet) and len(e.terms) == 2:
    t0, t1 = tuple(e.terms)
    if (_sym_equal(t0, lhs) and _sym_equal(t1, rhs)) or (_sym_equal(t0, rhs) and _sym_equal(t1, lhs)):
      return lhs if guard.op in ("gt", "ge") else rhs
    # Shift-invariant comparison: guard `lhs >= rhs` implies `t0 >= t1` whenever `t0 - t1 == lhs - rhs`
    if isinstance(lhs, _Rat) and isinstance(rhs, _Rat) and isinstance(t0, _Rat) and isinstance(t1, _Rat):
      g_diff = lhs - rhs
      if _rat_equal(t0 - t1, g_diff):
        return t0 if guard.op in ("gt", "ge") else t1
      if _rat_equal(t1 - t0, g_diff):
        return t1 if guard.op in ("gt", "ge") else t0
    if (pair := _matches_log_ratio(t0, t1)) is not None:
      return pair[0] if guard.op in ("gt", "ge") else pair[1]
  if isinstance(e, _MinSet) and len(e.terms) == 2:
    t0, t1 = tuple(e.terms)
    if (_sym_equal(t0, lhs) and _sym_equal(t1, rhs)) or (_sym_equal(t0, rhs) and _sym_equal(t1, lhs)):
      return lhs if guard.op in ("lt", "le") else rhs
    if isinstance(lhs, _Rat) and isinstance(rhs, _Rat) and isinstance(t0, _Rat) and isinstance(t1, _Rat):
      g_diff = lhs - rhs
      if _rat_equal(t0 - t1, g_diff):
        return t0 if guard.op in ("lt", "le") else t1
      if _rat_equal(t1 - t0, g_diff):
        return t1 if guard.op in ("lt", "le") else t0
    if (pair := _matches_log_ratio(t0, t1)) is not None:
      return pair[0] if guard.op in ("lt", "le") else pair[1]
  return e


def _lift_binary(fn, a: Any, b: Any, depth: int = 0) -> Any:
  if isinstance(a, _Piecewise):
    if depth > 6:
      raise _SymOverflow
    if isinstance(b, _Piecewise) and b.cond == a.cond:
      return _make_piecewise(
        a.cond,
        _lift_binary(fn, a.then_val, b.then_val, depth + 1),
        _lift_binary(fn, a.else_val, b.else_val, depth + 1),
      )
    if isinstance(b, _Piecewise) and b.cond == _bool_not(a.cond):
      return _make_piecewise(
        a.cond,
        _lift_binary(fn, a.then_val, b.else_val, depth + 1),
        _lift_binary(fn, a.else_val, b.then_val, depth + 1),
      )
    return _make_piecewise(
      a.cond,
      _lift_binary(fn, a.then_val, _simplify_under_guard(b, a.cond), depth + 1),
      _lift_binary(fn, a.else_val, _simplify_under_guard(b, _bool_not(a.cond)), depth + 1),
    )
  if isinstance(b, _Piecewise):
    if depth > 6:
      raise _SymOverflow
    return _make_piecewise(
      b.cond,
      _lift_binary(fn, _simplify_under_guard(a, b.cond), b.then_val, depth + 1),
      _lift_binary(fn, _simplify_under_guard(a, _bool_not(b.cond)), b.else_val, depth + 1),
    )
  return fn(a, b)


def _try_as_bool_expr(c: Any) -> _BoolExpr | None:
  """Fold `c` into a `_BoolExpr` when it is a boolean or piecewise-boolean expression."""
  if isinstance(c, _BoolExpr):
    return c
  if isinstance(c, _Piecewise):
    t = _try_as_bool_expr(c.then_val)
    if t is None:
      return None
    f = _try_as_bool_expr(c.else_val)
    if f is None:
      return None
    return _bool_or(_bool_and(c.cond, t), _bool_and(_bool_not(c.cond), f))
  return None


def _as_bool_expr(c: Any) -> _BoolExpr:
  """Fold a `_Piecewise` of booleans into a single `_BoolExpr`."""
  b = _try_as_bool_expr(c)
  if b is not None:
    return b
  raise _SymOverflow


def _poly_eval_var_zero(poly: _Poly, var: _SymVar) -> _Poly | None:
  """Evaluate `poly` at `var = 0` when `var` appears only as a direct polynomial variable."""
  terms: dict[tuple[tuple[Any, int], ...], Fraction] = {}
  vset = {var.name}
  for mono, coeff in poly.terms.items():
    has_var = False
    for atom, _ in mono:
      if atom == var:
        has_var = True
        break
      if isinstance(atom, (_ExpAtom, _PowAtom, _Piecewise, _MaxSet, _MinSet, _OpaqueAtom)) and _sym_mentions_vars(
        atom, vset
      ):
        return None
    if not has_var:
      terms[mono] = coeff
  return _Poly(terms)


def _make_piecewise(cond: Any, t: Any, f: Any) -> Any:
  c = _as_bool_expr(cond)
  if c == _BOOL_TRUE:
    return t
  if c == _BOOL_FALSE:
    return f
  if _sym_equal(t, f):
    return t
  # Exact continuity collapse: select(eq(v, 0), z_br, nz_br) == nz_br for all real v whenever
  # nz_br(0) is well-defined (denominator != 0 at v=0) and identically equals z_br.
  if c.op in ("eq", "ne") and len(c.args) == 2:
    lhs, rhs = c.args
    zero_var: _SymVar | None = None
    for side, other in ((lhs, rhs), (rhs, lhs)):
      if isinstance(other, _Rat) and other.is_zero() and isinstance(side, _Rat) and side.is_poly():
        if len(side.num.terms) == 1:
          ((mono, coeff),) = side.num.terms.items()
          if len(mono) == 1 and isinstance(mono[0][0], _SymVar) and mono[0][1] == 1 and coeff != 0:
            zero_var = mono[0][0]
            break
    if zero_var is not None:
      z_br, nz_br = (t, f) if c.op == "eq" else (f, t)
      if isinstance(z_br, _Rat) and isinstance(nz_br, _Rat):
        den0 = _poly_eval_var_zero(nz_br.den, zero_var)
        num0 = _poly_eval_var_zero(nz_br.num, zero_var)
        if den0 is not None and not den0.is_zero() and num0 is not None and _rat_equal(_Rat(num0, den0), z_br):
          return nz_br
  return _Piecewise(c, t, f)


def _as_rat(x: Any) -> _Rat:
  if isinstance(x, _Rat):
    return x
  if isinstance(x, (_MaxSet, _MinSet, _OpaqueAtom)):
    return _Rat(_Poly.atom(x))
  raise _SymOverflow


def _sym_add(a: Any, b: Any) -> Any:
  def core(x: Any, y: Any) -> Any:
    # Log-domain absorption: u + log(R) = log(exp(u) * R)
    if isinstance(x, _LogRat) and isinstance(y, _Rat) and y.is_poly():
      return _LogRat(x.arg * _Rat(_make_exp_poly(y.num, x.base)), x.base)
    if isinstance(y, _LogRat) and isinstance(x, _Rat) and x.is_poly():
      return _LogRat(y.arg * _Rat(_make_exp_poly(x.num, y.base)), y.base)
    if isinstance(x, _LogRat) and isinstance(y, _LogRat) and x.base == y.base:
      return _LogRat(x.arg * y.arg, x.base)
    # Tropical distributivity: a + max(b, c) = max(a + b, a + c)
    if isinstance(x, _MaxSet):
      return _MaxSet.of(*(_sym_add(t, y) for t in x.terms))
    if isinstance(y, _MaxSet):
      return _MaxSet.of(*(_sym_add(x, t) for t in y.terms))
    if isinstance(x, _MinSet):
      return _MinSet.of(*(_sym_add(t, y) for t in x.terms))
    if isinstance(y, _MinSet):
      return _MinSet.of(*(_sym_add(x, t) for t in y.terms))
    return _as_rat(x) + _as_rat(y)

  return _lift_binary(core, a, b)


def _sym_neg(x: Any) -> Any:
  def core(v: Any) -> Any:
    if isinstance(v, _MaxSet):
      return _MinSet.of(*(_sym_neg(t) for t in v.terms))
    if isinstance(v, _MinSet):
      return _MaxSet.of(*(_sym_neg(t) for t in v.terms))
    if isinstance(v, _LogRat):
      return _LogRat(_RAT_ONE / v.arg, v.base)
    return -_as_rat(v)

  return _lift_unary(core, x)


def _sym_sub(a: Any, b: Any) -> Any:
  # Keep `m1 - max(m1, m2)` and `min(m1, m2) - m1` as polynomial atom differences
  # (for online LSE, softmin, and FlashAttention exp cancellation) while preserving
  # tropical distributivity `max(x, y) - c = max(x - c, y - c)` for external shifts `c`.
  def core(x: Any, y: Any) -> Any:
    if isinstance(y, (_MaxSet, _MinSet)) and isinstance(x, (_Rat, _MaxSet, _MinSet)):
      return _as_rat(x) - _as_rat(y)
    if isinstance(x, _MinSet) and isinstance(y, _Rat) and y in x.terms:
      return _as_rat(x) - _as_rat(y)
    return _sym_add(x, _sym_neg(y))

  return _lift_binary(core, a, b)


def _sym_mul(a: Any, b: Any) -> Any:
  def core(x: Any, y: Any) -> Any:
    # Handle log2 scaling: log1p(exp2(diff)) * (1 / ln 2) -> base-2 log
    if isinstance(x, _LogRat) and x.base == "e" and isinstance(y, _Rat) and y.is_poly() and y.num.is_const():
      val = float(y.num.const_val())
      if abs(val - (1.0 / math.log(2.0))) < 1e-7:
        return _LogRat(x.arg, base="2")
    if isinstance(y, _LogRat) and y.base == "e" and isinstance(x, _Rat) and x.is_poly() and x.num.is_const():
      val = float(x.num.const_val())
      if abs(val - (1.0 / math.log(2.0))) < 1e-7:
        return _LogRat(y.arg, base="2")
    # Constant scaling over MaxSet/MinSet: c > 0 preserves order, c < 0 flips max <-> min.
    if isinstance(x, _Rat) and x.is_poly() and x.num.is_const() and isinstance(y, (_MaxSet, _MinSet)):
      cv = x.num.const_val()
      if cv == 0:
        return _RAT_ZERO
      if cv > 0:
        cls = _MaxSet if isinstance(y, _MaxSet) else _MinSet
        return cls.of(*(_sym_mul(x, t) for t in y.terms))
      cls = _MinSet if isinstance(y, _MaxSet) else _MaxSet
      return cls.of(*(_sym_mul(x, t) for t in y.terms))
    if isinstance(y, _Rat) and y.is_poly() and y.num.is_const() and isinstance(x, (_MaxSet, _MinSet)):
      cv = y.num.const_val()
      if cv == 0:
        return _RAT_ZERO
      if cv > 0:
        cls = _MaxSet if isinstance(x, _MaxSet) else _MinSet
        return cls.of(*(_sym_mul(t, y) for t in x.terms))
      cls = _MinSet if isinstance(x, _MaxSet) else _MaxSet
      return cls.of(*(_sym_mul(t, y) for t in x.terms))
    return _as_rat(x) * _as_rat(y)

  return _lift_binary(core, a, b)


def _sym_div(a: Any, b: Any) -> Any:
  return _lift_binary(lambda x, y: _as_rat(x) / _as_rat(y), a, b)


def _sym_pow(base: Any, exp: Fraction) -> Any:
  """Symbolic positive constant power `base ** exp` (`exp > 0`), lifted over `_Piecewise`."""

  def core(v: Any) -> Any:
    if isinstance(v, _Rat):
      if v.is_zero():
        return _RAT_ZERO
      if _rat_equal(v, _RAT_ONE):
        return _RAT_ONE
    return _Rat(_Poly.atom(_PowAtom(v, exp)))

  return _lift_unary(core, base)


def _sym_exp(x: Any, base: str = "e") -> Any:
  def core(v: Any) -> Any:
    if isinstance(v, _MaxSet):
      return _MaxSet.of(*(_sym_exp(t, base) for t in v.terms))
    if isinstance(v, _MinSet):
      return _MinSet.of(*(_sym_exp(t, base) for t in v.terms))
    if isinstance(v, _LogRat) and v.base == base:
      return v.arg
    r = _as_rat(v)
    if r.is_poly():
      return _Rat(_make_exp_poly(r.num, base))
    return _Rat(_Poly.atom(_OpaqueAtom(f"exp_{base}", (r,))))

  return _lift_unary(core, x)


def _sym_log(x: Any, base: str = "e") -> Any:
  def core(v: Any) -> Any:
    r = _as_rat(v)
    if _rat_equal(r, _RAT_ONE):
      return _RAT_ZERO
    if r.is_poly() and len(r.num.terms) == 1:
      (m, c) = next(iter(r.num.terms.items()))
      if c == 1 and len(m) == 1 and m[0][1] == 1 and isinstance(m[0][0], _ExpAtom) and m[0][0].base == base:
        return _Rat(_poly_from_key(m[0][0].exponent))
    return _LogRat(r, base)

  return _lift_unary(core, x)


def _sym_log1p(x: Any) -> Any:
  def core(v: Any) -> Any:
    r = _as_rat(v)
    if r.is_zero():
      return _RAT_ZERO
    return _LogRat(_RAT_ONE + r, "e")

  return _lift_unary(core, x)


def _sym_abs(x: Any) -> Any:
  def core(v: Any) -> Any:
    if isinstance(v, _LogRat):
      # log(R) >= 0 iff R >= 1 (on positive reals)
      return _make_piecewise(_bool_cmp("ge", v.arg, _RAT_ONE), v, _LogRat(_RAT_ONE / v.arg, v.base))
    r = _as_rat(v)
    return _make_piecewise(_bool_cmp("ge", r, _RAT_ZERO), r, -r)

  return _lift_unary(core, x)


def _sym_max(a: Any, b: Any) -> Any:
  return _lift_binary(lambda x, y: _MaxSet.of(x, y), a, b)


def _sym_min(a: Any, b: Any) -> Any:
  return _lift_binary(lambda x, y: _MinSet.of(x, y), a, b)


def _sym_equal(a: Any, b: Any) -> bool:
  if type(a) is not type(b):
    # Allow Rat vs MaxSet/MinSet single atom comparison
    if isinstance(a, _Rat) and isinstance(b, (_MaxSet, _MinSet)):
      return _rat_equal(a, _Rat(_Poly.atom(b)))
    if isinstance(b, _Rat) and isinstance(a, (_MaxSet, _MinSet)):
      return _rat_equal(_Rat(_Poly.atom(a)), b)
    return False
  if isinstance(a, _Rat):
    return _rat_equal(a, b)
  if isinstance(a, _LogRat):
    return a.base == b.base and _rat_equal(a.arg, b.arg)
  if isinstance(a, _MaxSet):
    if len(a.terms) != len(b.terms):
      return False
    return all(any(_sym_equal(x, y) for y in b.terms) for x in a.terms)
  if isinstance(a, _MinSet):
    if len(a.terms) != len(b.terms):
      return False
    return all(any(_sym_equal(x, y) for y in b.terms) for x in a.terms)
  if isinstance(a, _BoolExpr):
    return a == b
  if isinstance(a, _Piecewise):
    return a.cond == b.cond and _sym_equal(a.then_val, b.then_val) and _sym_equal(a.else_val, b.else_val)
  return a == b


# ---- World-splitting equality for Piecewise / Boolean / Total-Order expressions ----


_ZERO_RANK_KEY = "__ZERO__"


def _collect_guards(
  e: Any,
  bool_vars: set[str],
  cmp_vars: set[str],
  zero_guards: set[Any],
  cmp_edges: list[tuple[str, str]] | None = None,
) -> None:
  if isinstance(e, _Piecewise):
    _collect_bool_vars(e.cond, bool_vars, cmp_vars, zero_guards, cmp_edges)
    _collect_guards(e.then_val, bool_vars, cmp_vars, zero_guards, cmp_edges)
    _collect_guards(e.else_val, bool_vars, cmp_vars, zero_guards, cmp_edges)
  elif isinstance(e, _BoolExpr):
    _collect_bool_vars(e, bool_vars, cmp_vars, zero_guards, cmp_edges)
  elif isinstance(e, (_MaxSet, _MinSet)):
    names = sorted(_extract_order_var_names(e))
    for name in names:
      cmp_vars.add(name)
    if cmp_edges is not None and len(names) >= 2:
      for nxt in names[1:]:
        cmp_edges.append((names[0], nxt))
    for t in e.terms:
      _collect_guards(t, bool_vars, cmp_vars, zero_guards, cmp_edges)
  elif isinstance(e, _Rat):
    for m in (*e.num.terms.keys(), *e.den.terms.keys()):
      for atom, _ in m:
        if isinstance(atom, (_MaxSet, _MinSet, _Piecewise)):
          _collect_guards(atom, bool_vars, cmp_vars, zero_guards, cmp_edges)
        elif isinstance(atom, _PowAtom):
          _collect_guards(atom.base, bool_vars, cmp_vars, zero_guards, cmp_edges)


def _single_var_name(x: Any) -> str | None:
  if isinstance(x, _Rat) and x.is_poly() and len(x.num.terms) == 1:
    (m, c) = next(iter(x.num.terms.items()))
    if c == 1 and len(m) == 1 and m[0][1] == 1 and isinstance(m[0][0], _SymVar):
      return m[0][0].name
  return None


def _collect_bool_vars(
  b: _BoolExpr,
  bool_vars: set[str],
  cmp_vars: set[str],
  zero_guards: set[Any],
  cmp_edges: list[tuple[str, str]] | None = None,
) -> None:
  if b.op == "var":
    bool_vars.add(b.args[0])
  elif b.op in ("not", "and", "or", "xor"):
    for a in b.args:
      _collect_bool_vars(a, bool_vars, cmp_vars, zero_guards, cmp_edges)
  elif b.op in ("lt", "le", "gt", "ge", "eq", "ne"):
    lhs, rhs = b.args
    ln, rn = _single_var_name(lhs), _single_var_name(rhs)
    if ln is not None and rn is not None:
      cmp_vars.add(ln)
      cmp_vars.add(rn)
      if cmp_edges is not None and ln != rn:
        cmp_edges.append((ln, rn))
    elif isinstance(rhs, _Rat) and rhs.is_zero():
      if b.op in ("eq", "ne", "gt", "le"):
        zero_guards.add(lhs)
      if ln is not None and cmp_edges is not None and b.op in ("lt", "le", "gt", "ge"):
        cmp_vars.add(ln)
        cmp_vars.add(_ZERO_RANK_KEY)
        cmp_edges.append((ln, _ZERO_RANK_KEY))
    elif isinstance(lhs, _Rat) and lhs.is_zero():
      if b.op in ("eq", "ne", "lt", "ge"):
        zero_guards.add(rhs)
      if rn is not None and cmp_edges is not None and b.op in ("lt", "le", "gt", "ge"):
        cmp_vars.add(rn)
        cmp_vars.add(_ZERO_RANK_KEY)
        cmp_edges.append((rn, _ZERO_RANK_KEY))
    else:
      # Also collect single vars inside MaxSet/MinSet comparisons (e.g. max(v1, v2) <= v3)
      names = sorted(_extract_order_var_names(lhs) | _extract_order_var_names(rhs))
      for name in names:
        cmp_vars.add(name)
      if cmp_edges is not None and len(names) >= 2:
        for nxt in names[1:]:
          cmp_edges.append((names[0], nxt))


def _extract_order_var_names(x: Any) -> set[str]:
  if (n := _single_var_name(x)) is not None:
    return {n}
  if isinstance(x, (_MaxSet, _MinSet)):
    out: set[str] = set()
    for t in x.terms:
      out.update(_extract_order_var_names(t))
    return out
  if isinstance(x, _Piecewise):
    return _extract_order_var_names(x.then_val) | _extract_order_var_names(x.else_val)
  return set()


def _weak_orderings(names: list[str]) -> list[dict[str, int]]:
  """Generate all total weak orderings (rank maps) over `names` (<= 4 items)."""
  n = len(names)
  if n == 0:
    return [{}]
  if n == 1:
    return [{names[0]: 0}]
  if n == 2:
    a, b = names
    return [{a: 0, b: 1}, {a: 1, b: 0}, {a: 0, b: 0}]
  if n == 3:
    a, b, c = names
    worlds: list[dict[str, int]] = []
    # All surjections onto {0}, {0,1}, {0,1,2} -> 1 + 6 + 6 = 13 weak orderings
    for ra in range(3):
      for rb in range(3):
        for rc in range(3):
          used = {ra, rb, rc}
          if used == set(range(len(used))):
            worlds.append({a: ra, b: rb, c: rc})
    return worlds
  if n == 4:
    a, b, c, d = names
    worlds = []
    # All surjections onto {0}..{0,1,2,3} -> 75 weak orderings
    for ra in range(4):
      for rb in range(4):
        for rc in range(4):
          for rd in range(4):
            used = {ra, rb, rc, rd}
            if used == set(range(len(used))):
              worlds.append({a: ra, b: rb, c: rc, d: rd})
    return worlds
  return []


def _eval_order_rank(x: Any, ranks: dict[str, int]) -> int | None:
  if isinstance(x, _Rat) and x.is_zero():
    return ranks.get(_ZERO_RANK_KEY)
  if (n := _single_var_name(x)) is not None:
    return ranks.get(n)
  if isinstance(x, _MaxSet):
    rs = [_eval_order_rank(t, ranks) for t in x.terms]
    return max(rs) if all(r is not None for r in rs) else None  # type: ignore[type-var]
  if isinstance(x, _MinSet):
    rs = [_eval_order_rank(t, ranks) for t in x.terms]
    return min(rs) if all(r is not None for r in rs) else None  # type: ignore[type-var]
  return None


def _is_strictly_positive_poly(poly: _Poly, positive_vars: frozenset[str]) -> bool:
  """Return True iff `poly` is guaranteed strictly > 0 whenever every var in `positive_vars` is > 0."""
  if not poly.terms:
    return False
  for mono, coeff in poly.terms.items():
    if coeff <= 0:
      return False
    for atom, _exp in mono:
      if isinstance(atom, _SymVar):
        if atom.name not in positive_vars:
          return False
      elif isinstance(atom, _ExpAtom):
        continue
      elif isinstance(atom, _PowAtom):
        if not _is_strictly_positive_sym(atom.base, positive_vars):
          return False
      else:
        return False
  return True


def _is_strictly_positive_sym(x: Any, positive_vars: frozenset[str]) -> bool:
  """Return True iff symbolic expression `x` is guaranteed strictly > 0 under `positive_vars`."""
  if isinstance(x, _Rat):
    if x.is_poly():
      return _is_strictly_positive_poly(x.num, positive_vars)
    return _is_strictly_positive_poly(x.num, positive_vars) and _is_strictly_positive_poly(x.den, positive_vars)
  if isinstance(x, _MaxSet):
    return any(_is_strictly_positive_sym(t, positive_vars) for t in x.terms)
  if isinstance(x, _MinSet):
    return bool(x.terms) and all(_is_strictly_positive_sym(t, positive_vars) for t in x.terms)
  return False


def _join_sign(s0: str | None, s1: str | None) -> str | None:
  if s0 == "pos" and s1 == "pos":
    return "pos"
  if s0 in ("pos", "nonneg") and s1 in ("pos", "nonneg"):
    return "nonneg"
  return None


def _excludes_signed_min(
  arg: ir.Expr,
  dst_tp: ScalarType,
  var_signs: dict[int, str],
  buf_signs: dict[int, str] | None,
) -> bool:
  """Return True only when signed integer `arg` is proven strictly greater than `INT_MIN` for `dst_tp`."""
  s = infer_expr_sign(arg, var_signs, buf_signs)
  if s in ("pos", "nonneg"):
    return True
  if isinstance(arg, ir.Const) and not isinstance(arg.value, bool):
    try:
      min_val = -(1 << (dst_tp.bits - 1))
      return int(arg.value) > min_val
    except (TypeError, ValueError):
      return False
  if isinstance(arg, ir.Cast):
    src = arg.arg.type.strong
    if src.kind in ("i", "u", "b") and src.bits < dst_tp.bits:
      return True
  return False


def infer_expr_sign(
  e: ir.Expr,
  var_signs: dict[int, str],
  buf_signs: dict[int, str] | None = None,
) -> str | None:
  """Soundly infer whether pure scalar IR expression `e` is strictly positive (`"pos"`)
  or nonnegative (`"nonneg"`), or `None` if unconstrained / possibly negative."""
  if isinstance(e, ir.Const):
    if e.type is Bool or isinstance(e.value, bool):
      return None
    if e.type.kind == "f":
      fv = float(e.value)
      if not math.isfinite(fv):
        return None
      if fv > 0.0:
        return "pos"
      if fv == 0.0:
        return "nonneg"
      return None
    iv = int(e.value)
    if iv > 0:
      return "pos"
    if iv == 0:
      return "nonneg"
    return None
  if isinstance(e, ir.Var):
    s = var_signs.get(e.uid)
    if s is not None:
      return s
    return "nonneg" if e.type.kind == "u" else None
  if isinstance(e, ir.Load):
    if isinstance(e.buf, ir.Var) and buf_signs is not None and e.buf.uid in buf_signs:
      return buf_signs[e.buf.uid]
    return "nonneg" if e.type.kind == "u" else None
  if isinstance(e, ir.Cast):
    s = infer_expr_sign(e.arg, var_signs, buf_signs)
    dst = e.type.strong
    if dst is Bool or dst.kind == "b":
      return None
    if dst.kind == "u":
      if s == "pos" and _is_lossless_sym_cast(e.arg.type, dst):
        return "pos"
      return "nonneg"
    if s == "pos":
      if _is_lossless_sym_cast(e.arg.type, dst):
        return "pos"
      if dst.kind == "f" and isinstance(e.arg, ir.Const) and not isinstance(e.arg.value, bool):
        try:
          cv = _cast_concrete(e.arg.value, dst)
          if isinstance(cv, float) and math.isfinite(cv) and cv > 0.0:
            return "pos"
        except (ValueError, OverflowError):
          pass
      if dst.kind == "f" and e.arg.type.kind in ("f", "i", "u"):
        return "nonneg"
    if s == "nonneg" and (dst.kind == "f" or _is_lossless_sym_cast(e.arg.type, dst)):
      return "nonneg"
    return None
  if isinstance(e, ir.Prim):
    op = e.op
    tp = e.type.strong
    if op in ("exp", "exp2", "fabs", "sqrt"):
      return "nonneg"
    if op == "abs" and len(e.args) == 1:
      if tp.kind in ("f", "u", "b"):
        return "nonneg"
      if tp.kind == "i":
        if _excludes_signed_min(e.args[0], tp, var_signs, buf_signs):
          return "nonneg"
      return None
    if op == "add" and len(e.args) == 2 and tp.kind == "f":
      s0 = infer_expr_sign(e.args[0], var_signs, buf_signs)
      s1 = infer_expr_sign(e.args[1], var_signs, buf_signs)
      if (s0 == "pos" and s1 in ("pos", "nonneg")) or (s1 == "pos" and s0 in ("pos", "nonneg")):
        return "pos"
      if s0 == "nonneg" and s1 == "nonneg":
        return "nonneg"
      return None
    if op == "mul" and len(e.args) == 2 and tp.kind == "f":
      if _expr_struct_key(e.args[0]) == _expr_struct_key(e.args[1]):
        return "nonneg"
      s0 = infer_expr_sign(e.args[0], var_signs, buf_signs)
      s1 = infer_expr_sign(e.args[1], var_signs, buf_signs)
      if s0 in ("pos", "nonneg") and s1 in ("pos", "nonneg"):
        return "nonneg"
      return None
    if op == "div" and len(e.args) == 2 and tp.kind == "f":
      s0 = infer_expr_sign(e.args[0], var_signs, buf_signs)
      s1 = infer_expr_sign(e.args[1], var_signs, buf_signs)
      if s0 in ("pos", "nonneg") and s1 == "pos":
        return "nonneg"
      return None
    if op == "max" and len(e.args) == 2:
      s0 = infer_expr_sign(e.args[0], var_signs, buf_signs)
      s1 = infer_expr_sign(e.args[1], var_signs, buf_signs)
      if s0 == "pos" or s1 == "pos":
        return "pos"
      if s0 == "nonneg" or s1 == "nonneg":
        return "nonneg"
      return None
    if op == "select" and len(e.args) == 3:
      return _join_sign(
        infer_expr_sign(e.args[1], var_signs, buf_signs),
        infer_expr_sign(e.args[2], var_signs, buf_signs),
      )
  return None


def _collect_block_signs(
  stmts: Sequence[ir.Stmt],
  var_signs: dict[int, str],
  buf_signs: dict[int, str],
) -> None:
  """Sound forward abstract interpretation of `"pos"` / `"nonneg"` facts over IR statements."""
  for st in stmts:
    if isinstance(st, ir.Assign):
      if isinstance(st.var.type, ir.BufType):
        if isinstance(st.value, ir.Var) and st.value.uid in buf_signs:
          buf_signs[st.var.uid] = buf_signs[st.value.uid]
        else:
          buf_signs.pop(st.var.uid, None)
      else:
        s = infer_expr_sign(st.value, var_signs, buf_signs)
        if s is not None:
          var_signs[st.var.uid] = s
        else:
          var_signs.pop(st.var.uid, None)
    elif isinstance(st, ir.If):
      t_vs, t_bs = dict(var_signs), dict(buf_signs)
      e_vs, e_bs = dict(var_signs), dict(buf_signs)
      _collect_block_signs(st.then, t_vs, t_bs)
      _collect_block_signs(st.orelse, e_vs, e_bs)
      for uid in set(var_signs) | set(t_vs) | set(e_vs):
        j = _join_sign(t_vs.get(uid), e_vs.get(uid))
        if j is not None:
          var_signs[uid] = j
        else:
          var_signs.pop(uid, None)
      for uid in set(buf_signs) | set(t_bs) | set(e_bs):
        j = _join_sign(t_bs.get(uid), e_bs.get(uid))
        if j is not None:
          buf_signs[uid] = j
        else:
          buf_signs.pop(uid, None)
    elif isinstance(st, (ir.Comment, ir.Check, ir.Alloc, ir.Incref, ir.Release, ir.ReleaseScope)):
      continue
    else:
      # Conservatively clear signs for any variables modified inside loops or nested ops
      for sub in ir.walk_stmts([st]):
        for d in ir.stmt_defs(sub):
          var_signs.pop(d.uid, None)
          buf_signs.pop(d.uid, None)


def _collect_outer_buf_signs(outer_stmts: Sequence[ir.Stmt]) -> tuple[dict[int, str], dict[int, str]]:
  """Infer proven scalar & freshly-allocated buffer sign facts from enclosing IR statements.

  Only assigns a sign to a buffer `buf` that is freshly allocated in `outer_stmts`,
  written solely by `ir.Store` statements inside pure `ir.IndexMap` producer(s), and
  never mutated elsewhere (e.g. `map=lambda v: WelfordState(1.0, v, 0.0)` feeding `par.scan`).
  """
  if not outer_stmts:
    return {}, {}
  alloc_uids: set[int] = set()
  writer_counts: dict[int, int] = defaultdict(int)
  tainted_bufs: set[int] = set()
  for st in outer_stmts:
    if isinstance(st, ir.Alloc):
      alloc_uids.add(st.var.uid)
    elif isinstance(st, ir.IndexMap):
      written_here: set[int] = set()
      for sub in ir.walk_stmts(st.body):
        if isinstance(sub, ir.Store) and isinstance(sub.buf, ir.Var):
          written_here.add(sub.buf.uid)
        elif isinstance(sub, ir.IndexScatter):
          for u in sub.updates:
            if isinstance(u.buf, ir.Var):
              tainted_bufs.add(u.buf.uid)
      for uid in written_here:
        writer_counts[uid] += 1
    else:
      for sub in ir.walk_stmts([st]):
        if isinstance(sub, ir.Store) and isinstance(sub.buf, ir.Var):
          tainted_bufs.add(sub.buf.uid)
        elif isinstance(sub, ir.IndexScatter):
          for u in sub.updates:
            if isinstance(u.buf, ir.Var):
              tainted_bufs.add(u.buf.uid)

  var_signs: dict[int, str] = {}
  buf_signs: dict[int, str] = {}
  for st in outer_stmts:
    if isinstance(st, ir.Assign):
      if isinstance(st.var.type, ir.BufType):
        if isinstance(st.value, ir.Var) and st.value.uid in buf_signs:
          buf_signs[st.var.uid] = buf_signs[st.value.uid]
        else:
          buf_signs.pop(st.var.uid, None)
      else:
        s = infer_expr_sign(st.value, var_signs, buf_signs)
        if s is not None:
          var_signs[st.var.uid] = s
        else:
          var_signs.pop(st.var.uid, None)
    elif isinstance(st, ir.IndexMap):
      m_vs = dict(var_signs)
      for idx_v in st.index:
        m_vs[idx_v.uid] = "nonneg"
      store_signs: dict[int, list[str | None]] = defaultdict(list)

      def _walk_map_body(blk: Sequence[ir.Stmt], vs: dict[int, str]) -> None:
        for sub in blk:
          if isinstance(sub, ir.Assign) and not isinstance(sub.var.type, ir.BufType):
            s = infer_expr_sign(sub.value, vs, buf_signs)
            if s is not None:
              vs[sub.var.uid] = s
            else:
              vs.pop(sub.var.uid, None)
          elif isinstance(sub, ir.Store) and isinstance(sub.buf, ir.Var):
            uid = sub.buf.uid
            if uid in alloc_uids and uid not in tainted_bufs and writer_counts.get(uid) == 1:
              store_signs[uid].append(infer_expr_sign(sub.value, vs, buf_signs))
          elif isinstance(sub, ir.If):
            t_vs, e_vs = dict(vs), dict(vs)
            _walk_map_body(sub.then, t_vs)
            _walk_map_body(sub.orelse, e_vs)
            for uid in set(vs) | set(t_vs) | set(e_vs):
              j = _join_sign(t_vs.get(uid), e_vs.get(uid))
              if j is not None:
                vs[uid] = j
              else:
                vs.pop(uid, None)
          elif isinstance(sub, (ir.Comment, ir.Check, ir.Alloc, ir.Incref, ir.Release, ir.ReleaseScope)):
            continue
          else:
            for inner in ir.walk_stmts([sub]):
              for d in ir.stmt_defs(inner):
                vs.pop(d.uid, None)

      _walk_map_body(st.body, m_vs)
      for uid, signs in store_signs.items():
        if signs:
          acc = signs[0]
          for s in signs[1:]:
            acc = _join_sign(acc, s)
          if acc is not None:
            buf_signs[uid] = acc
    elif isinstance(st, (ir.Comment, ir.Check, ir.Alloc, ir.Incref, ir.Release, ir.ReleaseScope)):
      continue
    else:
      for sub in ir.walk_stmts([st]):
        for d in ir.stmt_defs(sub):
          var_signs.pop(d.uid, None)
          buf_signs.pop(d.uid, None)
  return var_signs, buf_signs


def infer_fold_sign_fields(
  value_exprs: Sequence[ir.Expr],
  body_stmts: Sequence[ir.Stmt] = (),
  init_exprs: Sequence[ir.Expr | None] = (),
  outer_stmts: Sequence[ir.Stmt] = (),
) -> tuple[frozenset[int], frozenset[int]]:
  """Soundly infer `(positive_fields, nonneg_fields)` for a fold/scan from its producer IR.

  A field `i` is placed in `positive_fields` only when every element produced by
  `body_stmts` (and any non-None `init_exprs[i]`) is proven strictly `> 0`; it is
  placed in `nonneg_fields` when proven `>= 0`. Unconstrained inputs (such as arbitrary
  function array parameters) yield empty sets.
  """
  outer_vs, buf_signs = _collect_outer_buf_signs(outer_stmts)
  body_vs = dict(outer_vs)
  body_bs = dict(buf_signs)
  _collect_block_signs(body_stmts, body_vs, body_bs)

  pos: set[int] = set()
  nonneg: set[int] = set()
  for i, ve in enumerate(value_exprs):
    s = infer_expr_sign(ve, body_vs, body_bs)
    if s is None:
      continue
    if i < len(init_exprs) and init_exprs[i] is not None:
      init_s = infer_expr_sign(init_exprs[i], outer_vs, buf_signs)  # type: ignore[arg-type]
      s = _join_sign(s, init_s)
    if s == "pos":
      pos.add(i)
    elif s == "nonneg":
      nonneg.add(i)
  return frozenset(pos), frozenset(nonneg)


def _eval_bool_in_world(
  b: _BoolExpr,
  bvals: dict[str, bool],
  ranks: dict[str, int],
  positive_vars: frozenset[str],
) -> bool | None:
  if b.op == "const":
    return bool(b.args[0])
  if b.op == "var":
    return bvals.get(b.args[0])
  if b.op == "not":
    v = _eval_bool_in_world(b.args[0], bvals, ranks, positive_vars)
    return None if v is None else (not v)
  if b.op == "and":
    v0 = _eval_bool_in_world(b.args[0], bvals, ranks, positive_vars)
    if v0 is False:
      return False
    v1 = _eval_bool_in_world(b.args[1], bvals, ranks, positive_vars)
    if v1 is False:
      return False
    return True if (v0 is True and v1 is True) else None
  if b.op == "or":
    v0 = _eval_bool_in_world(b.args[0], bvals, ranks, positive_vars)
    if v0 is True:
      return True
    v1 = _eval_bool_in_world(b.args[1], bvals, ranks, positive_vars)
    if v1 is True:
      return True
    return False if (v0 is False and v1 is False) else None
  if b.op == "xor":
    v0 = _eval_bool_in_world(b.args[0], bvals, ranks, positive_vars)
    v1 = _eval_bool_in_world(b.args[1], bvals, ranks, positive_vars)
    return None if (v0 is None or v1 is None) else (v0 != v1)
  if b.op in ("lt", "le", "gt", "ge", "eq", "ne"):
    lhs, rhs = b.args
    rl, rr = _eval_order_rank(lhs, ranks), _eval_order_rank(rhs, ranks)
    if rl is not None and rr is not None:
      return {"lt": rl < rr, "le": rl <= rr, "gt": rl > rr, "ge": rl >= rr, "eq": rl == rr, "ne": rl != rr}[b.op]
    # Denominator-guard over explicitly proven positive count/normalizer variables only
    if positive_vars and isinstance(rhs, _Rat) and rhs.is_zero() and _is_strictly_positive_sym(lhs, positive_vars):
      if b.op == "eq":
        return False
      if b.op in ("ne", "gt", "ge"):
        return True
      if b.op in ("le", "lt"):
        return False
    if positive_vars and isinstance(lhs, _Rat) and lhs.is_zero() and _is_strictly_positive_sym(rhs, positive_vars):
      if b.op == "eq":
        return False
      if b.op in ("ne", "lt", "le"):
        return True
      if b.op in ("ge", "gt"):
        return False
  return None


def _tie_rep_map(ranks: dict[str, int]) -> dict[str, str]:
  by_rank: dict[int, list[str]] = {}
  for name, r in ranks.items():
    if name == _ZERO_RANK_KEY:
      continue
    by_rank.setdefault(r, []).append(name)
  rep: dict[str, str] = {}
  for names in by_rank.values():
    if len(names) > 1:
      canon = min(names)
      for name in names:
        if name != canon:
          rep[name] = canon
  return rep


def _poly_needs_world_simplify(poly: _Poly, tie_map: dict[str, str]) -> bool:
  for mono in poly.terms:
    for atom, _exp in mono:
      if isinstance(atom, _SymVar) and atom.name in tie_map:
        return True
      if isinstance(atom, (_MaxSet, _MinSet, _Piecewise, _ExpAtom, _PowAtom)):
        return True
  return False


def _pow_pos_poly(poly: _Poly, exp: Fraction) -> Any:
  """Factor `(c * prod(a_k ** e_k)) ** exp` into positive multiplicative power atoms."""
  if poly.is_const():
    cv = poly.const_val()
    if cv == 1:
      return _RAT_ONE
    return _Rat(_Poly.atom(_PowAtom(_Rat(poly), exp)))
  if len(poly.terms) == 1:
    mono, coeff = next(iter(poly.terms.items()))
    out: Any = _RAT_ONE if coeff == 1 else _Rat(_Poly.atom(_PowAtom(_Rat(_Poly.const(coeff)), exp)))
    for atom, power in mono:
      fac = _Rat(_Poly.atom(_PowAtom(_Rat(_Poly.atom(atom)), exp)))
      for _ in range(power):
        out = _sym_mul(out, fac)
    return out
  return _Rat(_Poly.atom(_PowAtom(_Rat(poly), exp)))


def _simplify_pow_in_world(base: Any, exp: Fraction, positive_vars: frozenset[str]) -> Any:
  """Simplify `base ** exp` (`exp > 0`) in a world, splitting `(num / den) ** exp` ONLY when
  both numerator and denominator are proven strictly positive in this world."""
  if isinstance(base, _Rat):
    if base.is_zero():
      return _RAT_ZERO
    if _rat_equal(base, _RAT_ONE):
      return _RAT_ONE
    if _is_strictly_positive_poly(base.num, positive_vars) and _is_strictly_positive_poly(base.den, positive_vars):
      return _sym_div(_pow_pos_poly(base.num, exp), _pow_pos_poly(base.den, exp))
  return _Rat(_Poly.atom(_PowAtom(base, exp)))


def _simplify_poly_in_world(
  poly: _Poly,
  bvals: dict[str, bool],
  ranks: dict[str, int],
  positive_vars: frozenset[str],
  tie_map: dict[str, str],
) -> Any:
  if not _poly_needs_world_simplify(poly, tie_map):
    return _Rat(poly)
  acc: Any = _RAT_ZERO
  for mono, coeff in poly.terms.items():
    term: Any = _Rat(_Poly.const(coeff))
    for atom, exp in mono:
      if isinstance(atom, _SymVar) and atom.name in tie_map:
        a_val: Any = _Rat(_Poly.atom(_SymVar(tie_map[atom.name])))
      elif isinstance(atom, _ExpAtom):
        exp_sim = _simplify_poly_in_world(_poly_from_key(atom.exponent), bvals, ranks, positive_vars, tie_map)
        a_val = _sym_exp(exp_sim, atom.base)
      elif isinstance(atom, _PowAtom):
        b_sim = _simplify_in_world(atom.base, bvals, ranks, positive_vars)
        a_val = _simplify_pow_in_world(b_sim, atom.exp, positive_vars)
      elif isinstance(atom, (_MaxSet, _MinSet, _Piecewise)):
        a_val = _simplify_in_world(atom, bvals, ranks, positive_vars)
      else:
        a_val = _Rat(_Poly.atom(atom))
      for _ in range(exp):
        term = _sym_mul(term, a_val)
    acc = _sym_add(acc, term)
  return acc


def _simplify_in_world(e: Any, bvals: dict[str, bool], ranks: dict[str, int], positive_vars: frozenset[str]) -> Any:
  if isinstance(e, _Piecewise):
    c = _eval_bool_in_world(e.cond, bvals, ranks, positive_vars)
    if c is True:
      return _simplify_in_world(e.then_val, bvals, ranks, positive_vars)
    if c is False:
      return _simplify_in_world(e.else_val, bvals, ranks, positive_vars)
    return _make_piecewise(
      e.cond,
      _simplify_in_world(e.then_val, bvals, ranks, positive_vars),
      _simplify_in_world(e.else_val, bvals, ranks, positive_vars),
    )
  if isinstance(e, _BoolExpr):
    v = _eval_bool_in_world(e, bvals, ranks, positive_vars)
    if v is not None:
      return _BOOL_TRUE if v else _BOOL_FALSE
    return e
  if isinstance(e, _MaxSet):
    sim_terms = [_simplify_in_world(t, bvals, ranks, positive_vars) for t in e.terms]
    if positive_vars and any(_is_strictly_positive_sym(t, positive_vars) for t in sim_terms):
      sim_terms = [t for t in sim_terms if not (isinstance(t, _Rat) and t.is_zero())]
    if len(sim_terms) == 1:
      return sim_terms[0]
    if ranks:
      rs = [(t, _eval_order_rank(t, ranks)) for t in sim_terms]
      if all(r is not None for _, r in rs):
        best_r = max(r for _, r in rs)  # type: ignore[type-var]
        winners = [t for t, r in rs if r == best_r]
        # Under a strict winner, collapse to that single variable; on ties, pick canonical set
        return winners[0] if len(winners) == 1 else _MaxSet.of(*winners)
    return _MaxSet.of(*sim_terms)
  if isinstance(e, _MinSet):
    sim_terms = [_simplify_in_world(t, bvals, ranks, positive_vars) for t in e.terms]
    if positive_vars and any(isinstance(t, _Rat) and t.is_zero() for t in sim_terms):
      if all((isinstance(t, _Rat) and t.is_zero()) or _is_strictly_positive_sym(t, positive_vars) for t in sim_terms):
        return _RAT_ZERO
    if len(sim_terms) == 1:
      return sim_terms[0]
    if ranks:
      rs = [(t, _eval_order_rank(t, ranks)) for t in sim_terms]
      if all(r is not None for _, r in rs):
        best_r = min(r for _, r in rs)  # type: ignore[type-var]
        winners = [t for t, r in rs if r == best_r]
        return winners[0] if len(winners) == 1 else _MinSet.of(*winners)
    return _MinSet.of(*sim_terms)
  if isinstance(e, _Rat) and (ranks or bvals or positive_vars):
    tie_map = _tie_rep_map(ranks) if ranks else {}
    if _poly_needs_world_simplify(e.num, tie_map) or (not e.is_poly() and _poly_needs_world_simplify(e.den, tie_map)):
      num_s = _simplify_poly_in_world(e.num, bvals, ranks, positive_vars, tie_map)
      if e.is_poly():
        return num_s
      den_s = _simplify_poly_in_world(e.den, bvals, ranks, positive_vars, tie_map)
      return _sym_div(num_s, den_s)
  return e


def _sym_equiv_all_worlds(
  lhs_list: list[Any],
  rhs_list: list[Any],
  *,
  positive_vars: frozenset[str] = frozenset(),
) -> tuple[bool, bool]:
  """Check exact equivalence of `lhs_list` and `rhs_list` across all guard worlds.

  Partitions comparison variables into independent connected components so
  lexicographic and sentinel-guarded multi-key comparators (e.g. `(value, index)`
  tie-breaking or top-k) are verified cleanly without cross-component blowup.
  Returns `(proven, used_nonzero_guard)`.
  """
  if all(_sym_equal(a, b) for a, b in zip(lhs_list, rhs_list, strict=True)):
    return True, False
  bool_vars: set[str] = set()
  cmp_vars: set[str] = set()
  zero_guards: set[Any] = set()
  cmp_edges: list[tuple[str, str]] = []
  for x in (*lhs_list, *rhs_list):
    _collect_guards(x, bool_vars, cmp_vars, zero_guards, cmp_edges)
  if len(bool_vars) > 4:
    return False, False
  b_names = sorted(bool_vars)
  b_worlds = [dict(zip(b_names, bits, strict=True)) for bits in itertools.product((False, True), repeat=len(b_names))]

  # Partition cmp_vars into connected components (variables actually compared together)
  parent = {v: v for v in cmp_vars}

  def _find(v: str) -> str:
    while parent[v] != v:
      parent[v] = parent[parent[v]]
      v = parent[v]
    return v

  for u, v in cmp_edges:
    if u in parent and v in parent:
      ru, rv = _find(u), _find(v)
      if ru != rv:
        parent[ru] = rv
  comps_map: dict[str, list[str]] = {}
  for v in sorted(cmp_vars):
    comps_map.setdefault(_find(v), []).append(v)
  comps = list(comps_map.values())

  comp_worlds: list[list[dict[str, int]]] = []
  total_worlds = len(b_worlds)
  for ci, c_names in enumerate(comps):
    if len(c_names) > 4:
      return False, False
    ws = _weak_orderings(c_names)
    if not ws:
      return False, False
    total_worlds *= len(ws)
    if total_worlds > 2048:
      return False, False
    offset = ci * 10
    comp_worlds.append([{k: r + offset for k, r in w.items()} for w in ws])

  c_worlds: list[dict[str, int]] = []
  if comp_worlds:
    for combo in itertools.product(*comp_worlds):
      merged: dict[str, int] = {}
      for w in combo:
        merged.update(w)
      c_worlds.append(merged)
  else:
    c_worlds = [{}]

  nz_modes: tuple[frozenset[str], ...] = (
    (frozenset(), positive_vars) if (zero_guards and positive_vars) else (frozenset(),)
  )
  for pos_vars in nz_modes:
    ok = True
    for bw in b_worlds:
      for cw in c_worlds:
        if pos_vars and _ZERO_RANK_KEY in cw:
          z_rank = cw[_ZERO_RANK_KEY]
          if any(pv in cw and cw[pv] <= z_rank for pv in pos_vars):
            continue
        for a, b in zip(lhs_list, rhs_list, strict=True):
          sa = _simplify_in_world(a, bw, cw, pos_vars)
          sb = _simplify_in_world(b, bw, cw, pos_vars)
          if not _sym_equal(sa, sb):
            # In ties (cw gives equal rank to v1 and v2), allow equal-ranked vars to equate
            if cw and _equal_under_ties(sa, sb, cw):
              continue
            ok = False
            break
        if not ok:
          break
      if not ok:
        break
    if ok:
      return True, bool(pos_vars)
  return False, False


def _equal_under_ties(a: Any, b: Any, ranks: dict[str, int]) -> bool:
  ra, rb = _eval_order_rank(a, ranks), _eval_order_rank(b, ranks)
  return ra is not None and rb is not None and ra == rb


# ---------------------------------------------------------------------------
# IR expression -> Symbolic evaluator (pure scalar + block interpreter)
# ---------------------------------------------------------------------------


def _is_lossless_sym_cast(src: ScalarType, dst: ScalarType) -> bool:
  if src.strong is dst.strong:
    return True
  if src is Bool or dst is Bool:
    return False
  if src.kind == dst.kind:
    return dst.bits > src.bits
  if src.kind == "u" and dst.kind == "i":
    return dst.bits > src.bits
  if src.kind in ("i", "u") and dst.kind == "f":
    return (dst.bits == 32 and src.bits <= 16) or (dst.bits == 64 and src.bits <= 32)
  return False


def _cast_concrete(v: Any, tp: ScalarType) -> Any:
  """Cast a concrete Python scalar to the exact semantics of `tp` (including narrowing/wrapping)."""
  if tp is Bool or tp.kind == "b":
    return bool(v)
  if tp.kind == "f":
    fv = float(v)
    if tp.bits == 32:
      return float(np.float32(fv))
    if tp.bits == 16 and tp.name == "float16":
      return float(np.float16(fv))
    if tp.bits == 16 and tp.name == "bfloat16":
      if math.isnan(fv) or math.isinf(fv) or fv == 0.0:
        return float(np.float32(fv))
      u = int(np.frombuffer(np.float32(fv).tobytes(), dtype=np.uint32)[0])
      u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
      return float(np.frombuffer(np.uint32(u).tobytes(), dtype=np.float32)[0])
    return fv
  if isinstance(v, float) and not math.isfinite(v):
    raise ValueError("non-finite float to int cast")
  iv = int(v)
  if tp.kind == "u":
    return iv & ((1 << tp.bits) - 1)
  if tp.kind == "i":
    mask = (1 << tp.bits) - 1
    iv &= mask
    if iv >= (1 << (tp.bits - 1)):
      iv -= 1 << tp.bits
    return iv
  return iv


# Exact IEEE-754 (max_finite, overflow_threshold, min_normal, significand_bits) per floating-point dtype.
# overflow_threshold = max_finite + 0.5 * ulp(max_finite) under round-to-nearest-even.
_FLOAT_DTYPE_LIMITS: dict[str, tuple[float, float, float, int]] = {
  "float16": (65504.0, 65520.0, math.ldexp(1.0, -14), 11),
  "bfloat16": (math.ldexp(255, 120), math.ldexp(255.5, 120), math.ldexp(1.0, -126), 8),
  "float32": (math.ldexp((1 << 24) - 1, 104), math.ldexp((1 << 24) - 0.5, 104), math.ldexp(1.0, -126), 24),
  "float64": (sys.float_info.max, float("inf"), sys.float_info.min, 53),
}


def _dtype_float_limits(tp: ScalarType) -> tuple[float, float, float, int]:
  return _FLOAT_DTYPE_LIMITS.get(tp.name, (sys.float_info.max, float("inf"), sys.float_info.min, 53))


def _clamp_to_float_dtype(val: float, tp: ScalarType, *, toward: int = 0, ulp_pad: int = 0) -> float:
  """Soundly clamp/round a float64 bound `val` into `tp`.

  `toward == -1` rounds conservatively downward (for interval lower bounds);
  `toward == +1` rounds conservatively upward (for interval upper bounds);
  `toward == 0` clamps overflow/underflow to nearest representable value.
  Subnormal magnitudes (`0 < |val| < min_normal`) conservatively allow
  underflow/FTZ flush to `0.0` on the toward-zero side and widen to
  `±min_normal` on the away-from-zero side.
  """
  if math.isnan(val) or val == 0.0 or tp.kind != "f":
    return val
  max_fin, ov_thresh, min_norm, sig_bits = _dtype_float_limits(tp)
  av = abs(val)
  if av >= ov_thresh:
    return math.copysign(float("inf"), val)
  if av > max_fin:
    if (toward < 0 and val < 0.0) or (toward > 0 and val > 0.0):
      return math.copysign(float("inf"), val)
    return math.copysign(max_fin, val)
  if av < min_norm:
    if toward < 0:
      return 0.0 if val > 0.0 else -min_norm
    if toward > 0:
      return min_norm if val > 0.0 else 0.0
    # Nearest: flush values strictly below half the smallest subnormal to 0.0
    if av <= math.ldexp(min_norm, -sig_bits):
      return 0.0
    return val
  if toward == 0 and ulp_pad == 0:
    return val
  # Bracket normal magnitude using tp's exact significand precision + optional transcendental ULP pad.
  m, exp = math.frexp(av)
  scale_exp = exp - sig_bits
  scaled = math.ldexp(m, sig_bits)
  widen_away = (toward < 0 and val < 0.0) or (toward > 0 and val > 0.0)
  if widen_away:
    q = math.ceil(scaled) + ulp_pad
    res = math.ldexp(float(q), scale_exp)
    if res > max_fin:
      res = float("inf")
  else:
    q = math.floor(scaled) - ulp_pad
    res = math.ldexp(float(q), scale_exp)
    if res < min_norm:
      res = 0.0
  return math.copysign(res, val)


def _safe_exp_bound(val: float, base: str, tp: ScalarType, *, toward: int) -> float:
  if math.isnan(val):
    return val
  if val == float("-inf"):
    return 0.0
  if val == float("inf"):
    return float("inf")
  if val == 0.0:
    return 1.0
  try:
    raw = math.exp(val) if base == "e" else math.pow(2.0, val)
  except OverflowError:
    return float("inf")
  return _clamp_to_float_dtype(raw, tp, toward=toward, ulp_pad=1)


def _safe_log_bound(val: float, base: str, tp: ScalarType, *, toward: int) -> float:
  if math.isnan(val):
    return val
  if val <= 0.0:
    return float("-inf")
  if val == float("inf"):
    return float("inf")
  if val == 1.0:
    return 0.0
  raw = math.log(val) if base == "e" else math.log2(val)
  return _clamp_to_float_dtype(raw, tp, toward=toward, ulp_pad=1)


def _safe_log1p_bound(val: float, tp: ScalarType, *, toward: int) -> float:
  if math.isnan(val):
    return val
  if val <= -1.0:
    return float("-inf")
  if val == float("inf"):
    return float("inf")
  if val == 0.0:
    return 0.0
  return _clamp_to_float_dtype(math.log1p(val), tp, toward=toward, ulp_pad=1)


@dataclass(frozen=True, slots=True)
class FloatRange:
  """Sound IEEE-754 interval + NaN abstract domain over `[-inf, +inf]`."""

  lo: float
  hi: float
  may_nan: bool = False

  @property
  def is_definite_nan(self) -> bool:
    return self.may_nan and math.isnan(self.lo) and math.isnan(self.hi)

  @property
  def is_finite(self) -> bool:
    return (not self.may_nan) and math.isfinite(self.lo) and math.isfinite(self.hi)

  @staticmethod
  def point(val: float) -> FloatRange:
    if math.isnan(val):
      return _RANGE_NAN
    return FloatRange(val, val, False)

  @staticmethod
  def finite_for(tp: ScalarType) -> FloatRange:
    if tp.kind != "f":
      return _RANGE_FINITE_INT
    mx, _, _, _ = _dtype_float_limits(tp)
    return FloatRange(-mx, mx, False)

  @staticmethod
  def from_sym(val: Any, tp: ScalarType) -> FloatRange:
    if isinstance(val, _SymNaN):
      return _RANGE_NAN
    if isinstance(val, _SymInf):
      return _RANGE_POS_INF if val.sign > 0 else _RANGE_NEG_INF
    if isinstance(val, _BoolExpr):
      return _RANGE_UNIT
    if isinstance(val, _Rat) and val.is_poly() and val.num.is_const():
      try:
        fv = float(val.num.const_val())
      except OverflowError:
        return _RANGE_TOP
      lo = _clamp_to_float_dtype(fv, tp, toward=-1)
      hi = _clamp_to_float_dtype(fv, tp, toward=1)
      return FloatRange(lo, hi, False)
    return FloatRange.finite_for(tp)

  def join(self, other: FloatRange) -> FloatRange:
    if self.is_definite_nan:
      return FloatRange(other.lo, other.hi, True)
    if other.is_definite_nan:
      return FloatRange(self.lo, self.hi, True)
    return FloatRange(min(self.lo, other.lo), max(self.hi, other.hi), self.may_nan or other.may_nan)

  def clamp_nonpos(self) -> FloatRange:
    if self.is_definite_nan:
      return self
    hi = min(self.hi, 0.0)
    return FloatRange(min(self.lo, hi), hi, self.may_nan)

  def neg(self) -> FloatRange:
    if self.is_definite_nan:
      return self
    return FloatRange(-self.hi, -self.lo, self.may_nan)

  def abs(self) -> FloatRange:
    if self.is_definite_nan:
      return self
    if self.lo <= 0.0 <= self.hi:
      return FloatRange(0.0, max(abs(self.lo), abs(self.hi)), self.may_nan)
    alo, ahi = abs(self.lo), abs(self.hi)
    return FloatRange(min(alo, ahi), max(alo, ahi), self.may_nan)

  def max_with(self, other: FloatRange) -> FloatRange:
    if self.is_definite_nan or other.is_definite_nan:
      return _RANGE_NAN
    return FloatRange(max(self.lo, other.lo), max(self.hi, other.hi), self.may_nan or other.may_nan)

  def min_with(self, other: FloatRange) -> FloatRange:
    if self.is_definite_nan or other.is_definite_nan:
      return _RANGE_NAN
    return FloatRange(min(self.lo, other.lo), min(self.hi, other.hi), self.may_nan or other.may_nan)

  def add(self, other: FloatRange, tp: ScalarType) -> FloatRange:
    if tp.kind != "f":
      return _RANGE_FINITE_INT
    if self.is_definite_nan or other.is_definite_nan:
      return _RANGE_NAN
    inf = float("inf")
    may_nan = (
      self.may_nan or other.may_nan or (self.lo == -inf and other.hi == inf) or (self.hi == inf and other.lo == -inf)
    )
    lo_raw = (
      -inf if (self.lo == -inf and other.lo == inf) or (self.lo == inf and other.lo == -inf) else (self.lo + other.lo)
    )
    hi_raw = (
      inf if (self.hi == -inf and other.hi == inf) or (self.hi == inf and other.hi == -inf) else (self.hi + other.hi)
    )
    return FloatRange(
      _clamp_to_float_dtype(lo_raw, tp, toward=-1), _clamp_to_float_dtype(hi_raw, tp, toward=1), may_nan
    )

  def sub(self, other: FloatRange, tp: ScalarType) -> FloatRange:
    return self.add(other.neg(), tp)

  def mul(self, other: FloatRange, tp: ScalarType) -> FloatRange:
    if tp.kind != "f":
      return _RANGE_FINITE_INT
    if self.is_definite_nan or other.is_definite_nan:
      return _RANGE_NAN
    may_nan = self.may_nan or other.may_nan
    if (self.lo <= 0.0 <= self.hi and (math.isinf(other.lo) or math.isinf(other.hi))) or (
      other.lo <= 0.0 <= other.hi and (math.isinf(self.lo) or math.isinf(self.hi))
    ):
      may_nan = True
    lo_corners: list[float] = []
    hi_corners: list[float] = []
    for x in (self.lo, self.hi):
      for y in (other.lo, other.hi):
        if (x == 0.0 and math.isinf(y)) or (y == 0.0 and math.isinf(x)):
          may_nan = True
          continue
        prod = x * y
        lo_corners.append(_clamp_to_float_dtype(prod, tp, toward=-1))
        hi_corners.append(_clamp_to_float_dtype(prod, tp, toward=1))
    if not lo_corners:
      return _RANGE_NAN
    return FloatRange(min(lo_corners), max(hi_corners), may_nan)

  def div(self, other: FloatRange, tp: ScalarType) -> FloatRange:
    if tp.kind != "f":
      return _RANGE_FINITE_INT
    if self.is_definite_nan or other.is_definite_nan:
      return _RANGE_NAN
    if other.lo <= 0.0 <= other.hi:
      return _RANGE_TOP
    may_nan = self.may_nan or other.may_nan
    if (math.isinf(self.lo) or math.isinf(self.hi)) and (math.isinf(other.lo) or math.isinf(other.hi)):
      may_nan = True
    lo_corners: list[float] = []
    hi_corners: list[float] = []
    for x in (self.lo, self.hi):
      for y in (other.lo, other.hi):
        if math.isinf(x) and math.isinf(y):
          may_nan = True
          continue
        q = x / y
        lo_corners.append(_clamp_to_float_dtype(q, tp, toward=-1))
        hi_corners.append(_clamp_to_float_dtype(q, tp, toward=1))
    if not lo_corners:
      return _RANGE_NAN
    return FloatRange(min(lo_corners), max(hi_corners), may_nan)

  def exp(self, base: str, tp: ScalarType) -> FloatRange:
    if self.is_definite_nan:
      return _RANGE_NAN
    return FloatRange(
      _safe_exp_bound(self.lo, base, tp, toward=-1), _safe_exp_bound(self.hi, base, tp, toward=1), self.may_nan
    )

  def log(self, base: str, tp: ScalarType) -> FloatRange:
    if self.is_definite_nan or self.hi < 0.0:
      return _RANGE_NAN
    may_nan = self.may_nan or (self.lo < 0.0)
    return FloatRange(
      _safe_log_bound(self.lo, base, tp, toward=-1), _safe_log_bound(self.hi, base, tp, toward=1), may_nan
    )

  def log1p(self, tp: ScalarType) -> FloatRange:
    if self.is_definite_nan or self.hi < -1.0:
      return _RANGE_NAN
    may_nan = self.may_nan or (self.lo < -1.0)
    return FloatRange(_safe_log1p_bound(self.lo, tp, toward=-1), _safe_log1p_bound(self.hi, tp, toward=1), may_nan)

  def cast_to(self, tp: ScalarType) -> FloatRange:
    if tp is Bool or tp.kind == "b":
      return _RANGE_UNIT
    if tp.kind != "f":
      return _RANGE_FINITE_INT
    if self.is_definite_nan:
      return _RANGE_NAN
    return FloatRange(
      _clamp_to_float_dtype(self.lo, tp, toward=-1), _clamp_to_float_dtype(self.hi, tp, toward=1), self.may_nan
    )


_RANGE_TOP = FloatRange(float("-inf"), float("inf"), True)
_RANGE_NAN = FloatRange(float("nan"), float("nan"), True)
_RANGE_POS_INF = FloatRange(float("inf"), float("inf"), False)
_RANGE_NEG_INF = FloatRange(float("-inf"), float("-inf"), False)
_RANGE_UNIT = FloatRange(0.0, 1.0, False)
_RANGE_ZERO = FloatRange(0.0, 0.0, False)
_RANGE_ONE = FloatRange(1.0, 1.0, False)
_RANGE_FINITE_INT = FloatRange(-sys.float_info.max, sys.float_info.max, False)


def _is_nonpos_under_guard(e: Any, guard: _BoolExpr) -> bool:
  if isinstance(e, _Rat) and e.is_poly():
    if e.num.is_const():
      return e.num.const_val() <= 0
    if guard.op in ("ge", "gt") and len(guard.args) == 2:
      lhs, rhs = guard.args
      if isinstance(lhs, _Rat) and isinstance(rhs, _Rat) and lhs.is_poly() and rhs.is_poly():
        return (e.num - (rhs.num - lhs.num)).is_zero()
    if guard.op in ("le", "lt") and len(guard.args) == 2:
      lhs, rhs = guard.args
      if isinstance(lhs, _Rat) and isinstance(rhs, _Rat) and lhs.is_poly() and rhs.is_poly():
        return (e.num - (lhs.num - rhs.num)).is_zero()
  return False


def _is_nonpos_sym(v: Any) -> bool:
  """Return True when symbolic value `v` is mathematically guaranteed `<= 0`."""
  if v is _NEG_INF:
    return True
  if isinstance(v, _Rat) and v.is_poly():
    if v.num.is_const():
      return v.num.const_val() <= 0
    # Recognize `x - max(..., x, ...)` and `min(..., y, ...) - y`
    if len(v.num.terms) == 2:
      items = list(v.num.terms.items())
      (m1, c1), (m2, c2) = items
      if len(m1) == 1 and m1[0][1] == 1 and len(m2) == 1 and m2[0][1] == 1:
        a1, a2 = m1[0][0], m2[0][0]
        if c1 == 1 and c2 == -1:
          pos_a, neg_a = a1, a2
        elif c1 == -1 and c2 == 1:
          pos_a, neg_a = a2, a1
        else:
          pos_a = neg_a = None
        if pos_a is not None:
          pos_sym = _Rat(_Poly.atom(pos_a)) if not isinstance(pos_a, (_MaxSet, _MinSet)) else pos_a
          neg_sym = _Rat(_Poly.atom(neg_a)) if not isinstance(neg_a, (_MaxSet, _MinSet)) else neg_a
          if isinstance(neg_a, _MaxSet) and (
            any(_sym_equal(t, pos_sym) for t in neg_a.terms)
            or (isinstance(pos_a, _MaxSet) and all(any(_sym_equal(t, s) for t in neg_a.terms) for s in pos_a.terms))
          ):
            return True
          if isinstance(pos_a, _MinSet) and (
            any(_sym_equal(t, neg_sym) for t in pos_a.terms)
            or (isinstance(neg_a, _MinSet) and all(any(_sym_equal(t, s) for t in pos_a.terms) for s in neg_a.terms))
          ):
            return True
    return False
  if isinstance(v, _Piecewise):
    return _is_nonpos_under_guard(v.then_val, v.cond) and _is_nonpos_under_guard(v.else_val, _bool_not(v.cond))
  return False


def _const_inf_sign_strict(e: ir.Expr, var_inf_signs: dict[int, int] | None = None) -> int | None:
  """Return +1 for +inf, -1 for -inf, or None. Only propagates through float-preserving casts."""
  if isinstance(e, ir.Var) and var_inf_signs is not None:
    return var_inf_signs.get(e.uid)
  if isinstance(e, ir.Const) and e.type.kind == "f" and not isinstance(e.value, bool):
    cv = _cast_concrete(e.value, e.type)
    if math.isinf(cv):
      return 1 if cv > 0 else -1
    return None
  if isinstance(e, ir.Cast):
    if e.type.kind == "f" and e.arg.type.kind == "f":
      return _const_inf_sign_strict(e.arg, var_inf_signs)
    return None
  if isinstance(e, ir.Prim) and e.op == "neg" and len(e.args) == 1 and e.type.kind == "f":
    s = _const_inf_sign_strict(e.args[0], var_inf_signs)
    return -s if s is not None else None
  return None


def _collect_inf_sentinel_fields(
  block: list[ir.Stmt],
  left_vars: list[ir.Var],
  right_vars: list[ir.Var],
  out_exprs: list[ir.Expr],
  *,
  _stats: dict[str, int] | None = None,
) -> dict[int, set[int]]:
  """Return `{field_idx: set_of_sentinel_tags}` for float input fields tested against
  `+/-inf`, `isinf`/`isfinite`/`isnan`, or float comparisons (`lt`/`le`/`gt`/`ge`/`eq`/`ne`).

  Sentinel tags are `-1` (`-inf`), `+1` (`+inf`), and `0` (`NaN`).
  Uses a single memoized worklist so reconvergent assignment DAGs are traversed in
  `O((|defs| + |exprs|) * |tags|)` total time rather than exponential time."""
  input_field: dict[int, int] = {}
  for idx, (lv, rv) in enumerate(zip(left_vars, right_vars, strict=True)):
    if lv.type.kind == "f":
      input_field[lv.uid] = idx
    if rv.type.kind == "f":
      input_field[rv.uid] = idx
  var_defs: dict[int, list[ir.Expr]] = {}
  var_inf: dict[int, int] = {}
  sentinel_fields: dict[int, set[int]] = {}
  # Worklist entries: (expr, sentinel_tag, widen_nan_to_inf).
  # When widen_nan_to_inf is True (e.g. from explicit isnan/isinf/isfinite or self-comparison x != x),
  # backward propagation of NaN (0) through arithmetic ops also requests +/-inf (-1, +1) because
  # operations like inf - inf, (+inf) + (-inf), 0 * inf, and inf / inf produce intermediate NaNs.
  work: list[tuple[ir.Expr, int, bool]] = []

  def _enqueue(e: ir.Expr, signs: tuple[int, ...], widen_inf: bool = False) -> None:
    for s in signs:
      work.append((e, s, widen_inf))

  def _scan_expr(e: ir.Expr) -> None:
    if isinstance(e, ir.Prim):
      op = e.op
      if op in ("lt", "le", "gt", "ge", "eq", "ne") and len(e.args) == 2:
        s0 = _const_inf_sign_strict(e.args[0], var_inf)
        s1 = _const_inf_sign_strict(e.args[1], var_inf)
        if s0 is not None and s1 is None:
          _enqueue(e.args[1], (s0, 0), widen_inf=True)
        elif s1 is not None and s0 is None:
          _enqueue(e.args[0], (s1, 0), widen_inf=True)
        elif e.args[0].type.kind == "f" or e.args[1].type.kind == "f":
          self_cmp = ir.same(e.args[0], e.args[1])
          _enqueue(e.args[0], (0,), widen_inf=self_cmp)
          if not self_cmp:
            _enqueue(e.args[1], (0,), widen_inf=False)
      elif op in ("isinf", "isfinite") and len(e.args) == 1:
        _enqueue(e.args[0], (-1, 0, 1), widen_inf=True)
      elif op == "isnan" and len(e.args) == 1:
        _enqueue(e.args[0], (0,), widen_inf=True)
      for a in e.args:
        _scan_expr(a)
    elif isinstance(e, ir.Cast):
      _scan_expr(e.arg)

  def _scan_block(stmts: list[ir.Stmt]) -> None:
    for st in stmts:
      if isinstance(st, ir.Assign):
        _scan_expr(st.value)
        var_defs.setdefault(st.var.uid, []).append(st.value)
        s = _const_inf_sign_strict(st.value, var_inf)
        if s is not None:
          var_inf[st.var.uid] = s
        else:
          var_inf.pop(st.var.uid, None)
      elif isinstance(st, ir.If):
        _scan_expr(st.cond)
        saved_inf = dict(var_inf)
        _scan_block(st.then)
        then_inf = dict(var_inf)
        var_inf.clear()
        var_inf.update(saved_inf)
        _scan_block(st.orelse)
        for k, v in list(var_inf.items()):
          if then_inf.get(k) != v:
            var_inf.pop(k, None)

  _scan_block(block)
  for oe in out_exprs:
    _scan_expr(oe)

  seen_vars: set[tuple[int, int, bool]] = set()
  seen_exprs: set[tuple[int, int, bool]] = set()
  work_pops = 0
  while work:
    e, sign, widen_inf = work.pop()
    work_pops += 1
    if isinstance(e, ir.Var):
      if e.uid in input_field:
        sentinel_fields.setdefault(input_field[e.uid], set()).add(sign)
        continue
      vkey = (e.uid, sign, widen_inf)
      if vkey in seen_vars:
        continue
      seen_vars.add(vkey)
      for d in var_defs.get(e.uid, ()):
        work.append((d, sign, widen_inf))
      continue
    ekey = (id(e), sign, widen_inf)
    if ekey in seen_exprs:
      continue
    seen_exprs.add(ekey)
    if isinstance(e, ir.Cast):
      if e.type.kind == "f" and e.arg.type.kind == "f":
        work.append((e.arg, sign, widen_inf))
      else:
        for s in (-1, 0, 1):
          work.append((e.arg, s, widen_inf))
      continue
    if isinstance(e, ir.Prim):
      op = e.op
      if op == "neg" and len(e.args) == 1:
        work.append((e.args[0], -sign if sign != 0 else 0, widen_inf))
      elif op == "pos" and len(e.args) == 1:
        work.append((e.args[0], sign, widen_inf))
      elif op in ("max", "min") and len(e.args) == 2:
        work.append((e.args[0], sign, widen_inf))
        work.append((e.args[1], sign, widen_inf))
      elif op in ("abs", "fabs") and len(e.args) == 1:
        if sign == 1:
          work.append((e.args[0], -1, widen_inf))
          work.append((e.args[0], 1, widen_inf))
        elif sign == 0:
          work.append((e.args[0], 0, widen_inf))
      elif op == "select" and len(e.args) == 3:
        work.append((e.args[1], sign, widen_inf))
        work.append((e.args[2], sign, widen_inf))
      else:
        if sign == 0:
          child_signs: tuple[int, ...] = (-1, 0, 1) if widen_inf else (0,)
        else:
          child_signs = (-1, 1)
        for a in e.args:
          for cs in child_signs:
            work.append((a, cs, widen_inf))

  if _stats is not None:
    _stats["var_expansions"] = len(seen_vars)
    _stats["expr_expansions"] = len(seen_exprs)
    _stats["work_pops"] = work_pops
  return sentinel_fields


def _eval_ir_expr_sym_range(
  e: ir.Expr,
  env: dict[int, Any],
  env_ranges: dict[int, FloatRange],
  *,
  exact_float_consts: bool = False,
  positive_vars: frozenset[str] = frozenset(),
) -> tuple[Any, FloatRange]:
  if isinstance(e, ir.Var):
    if e.uid not in env:
      raise _SymOverflow
    val = env[e.uid]
    if e.uid in env_ranges:
      return val, env_ranges[e.uid]
    return val, FloatRange.from_sym(val, e.type)
  if isinstance(e, ir.Const):
    if e.type is Bool or isinstance(e.value, bool):
      return (_BOOL_TRUE if bool(e.value) else _BOOL_FALSE), _RANGE_UNIT
    if e.type.kind == "f":
      cv = _cast_concrete(e.value, e.type)
      if math.isnan(cv):
        raise _SymOverflow
      if math.isinf(cv):
        return (_POS_INF if cv > 0 else _NEG_INF), (_RANGE_POS_INF if cv > 0 else _RANGE_NEG_INF)
      rng = FloatRange.point(cv)
      if exact_float_consts:
        return _Rat(_Poly.const(Fraction(cv))), rng
      return _Rat(_Poly.const(e.value)), rng
    return _Rat(_Poly.const(e.value)), FloatRange.point(float(int(e.value)))
  if isinstance(e, ir.Cast):
    v, r = _eval_ir_expr_sym_range(
      e.arg, env, env_ranges, exact_float_consts=exact_float_consts, positive_vars=positive_vars
    )
    if isinstance(v, (_SymInf, _SymNaN)):
      if e.type is Bool or e.type.kind == "b":
        return _BOOL_TRUE, _RANGE_UNIT
      if e.type.kind == "f":
        return v, r
      raise _SymOverflow
    if isinstance(v, _BoolExpr):
      if e.type is Bool or e.type.kind == "b":
        return v, _RANGE_UNIT
      if v == _BOOL_TRUE and e.type.kind in ("i", "u", "f"):
        return _RAT_ONE, _RANGE_ONE
      if v == _BOOL_FALSE and e.type.kind in ("i", "u", "f"):
        return _RAT_ZERO, _RANGE_ZERO
      raise _SymOverflow
    if e.type is Bool or e.type.kind == "b":
      if isinstance(v, _Rat) and v.is_poly() and v.num.is_const():
        return (_BOOL_TRUE if v.num.const_val() != 0 else _BOOL_FALSE), _RANGE_UNIT
      raise _SymOverflow
    if _is_lossless_sym_cast(e.arg.type, e.type):
      return v, r.cast_to(e.type)
    if isinstance(v, _Rat) and v.is_poly() and v.num.is_const():
      try:
        cv = _cast_concrete(v.num.const_val(), e.type)
      except (ValueError, OverflowError):
        raise _SymOverflow from None
      if e.type.kind == "f":
        if math.isnan(cv):
          raise _SymOverflow
        if math.isinf(cv):
          return (_POS_INF if cv > 0 else _NEG_INF), (_RANGE_POS_INF if cv > 0 else _RANGE_NEG_INF)
        rng = FloatRange.point(cv)
        if exact_float_consts:
          return _Rat(_Poly.const(Fraction(cv))), rng
        return _Rat(_Poly.const(cv)), rng
      return _Rat(_Poly.const(cv)), FloatRange.point(float(int(cv)))
    raise _SymOverflow
  if isinstance(e, ir.Prim):
    op = e.op
    # Short-circuit constant boolean select/and/or before evaluating dead branches
    if op == "select":
      c_val, _ = _eval_ir_expr_sym_range(
        e.args[0], env, env_ranges, exact_float_consts=exact_float_consts, positive_vars=positive_vars
      )
      cond = _as_bool_expr(c_val)
      if cond == _BOOL_TRUE:
        return _eval_ir_expr_sym_range(
          e.args[1], env, env_ranges, exact_float_consts=exact_float_consts, positive_vars=positive_vars
        )
      if cond == _BOOL_FALSE:
        return _eval_ir_expr_sym_range(
          e.args[2], env, env_ranges, exact_float_consts=exact_float_consts, positive_vars=positive_vars
        )
      vt, rt = _eval_ir_expr_sym_range(
        e.args[1], env, env_ranges, exact_float_consts=exact_float_consts, positive_vars=positive_vars
      )
      vf, rf = _eval_ir_expr_sym_range(
        e.args[2], env, env_ranges, exact_float_consts=exact_float_consts, positive_vars=positive_vars
      )
      if _sym_equal(vt, vf):
        return vt, rt.join(rf)
      if isinstance(vt, (_SymInf, _SymNaN)) or isinstance(vf, (_SymInf, _SymNaN)):
        raise _SymOverflow
      return _make_piecewise(cond, vt, vf), rt.join(rf)
    if op == "and":
      a0, _ = _eval_ir_expr_sym_range(
        e.args[0], env, env_ranges, exact_float_consts=exact_float_consts, positive_vars=positive_vars
      )
      b0 = _try_as_bool_expr(a0)
      if b0 == _BOOL_FALSE:
        return _BOOL_FALSE, _RANGE_UNIT
      a1, _ = _eval_ir_expr_sym_range(
        e.args[1], env, env_ranges, exact_float_consts=exact_float_consts, positive_vars=positive_vars
      )
      b1 = _try_as_bool_expr(a1)
      if b0 is not None and b1 is not None:
        return _bool_and(b0, b1), _RANGE_UNIT
      return _Rat(_Poly.atom(_OpaqueAtom("bitand", (a0, a1)))), _RANGE_FINITE_INT
    if op == "or":
      a0, _ = _eval_ir_expr_sym_range(
        e.args[0], env, env_ranges, exact_float_consts=exact_float_consts, positive_vars=positive_vars
      )
      b0 = _try_as_bool_expr(a0)
      if b0 == _BOOL_TRUE:
        return _BOOL_TRUE, _RANGE_UNIT
      a1, _ = _eval_ir_expr_sym_range(
        e.args[1], env, env_ranges, exact_float_consts=exact_float_consts, positive_vars=positive_vars
      )
      b1 = _try_as_bool_expr(a1)
      if b0 is not None and b1 is not None:
        return _bool_or(b0, b1), _RANGE_UNIT
      return _Rat(_Poly.atom(_OpaqueAtom("bitor", (a0, a1)))), _RANGE_FINITE_INT
    evaled = [
      _eval_ir_expr_sym_range(a, env, env_ranges, exact_float_consts=exact_float_consts, positive_vars=positive_vars)
      for a in e.args
    ]
    args = [v for v, _ in evaled]
    ranges = [r for _, r in evaled]
    if op in ("lt", "le", "gt", "ge", "eq", "ne") and len(args) == 2:
      v0, v1 = args
      r0, r1 = ranges
      if isinstance(v0, _SymNaN) or isinstance(v1, _SymNaN):
        return (_BOOL_TRUE if op == "ne" else _BOOL_FALSE), _RANGE_UNIT
      if isinstance(v0, _SymInf) or isinstance(v1, _SymInf):
        if isinstance(v0, _SymInf) and isinstance(v1, _SymInf):
          lhs_ord, rhs_ord = v0.sign, v1.sign
        elif isinstance(v0, _SymInf):
          if not r1.is_finite:
            raise _SymOverflow
          lhs_ord, rhs_ord = v0.sign, 0
        else:
          if not r0.is_finite:
            raise _SymOverflow
          lhs_ord, rhs_ord = 0, v1.sign
        cmp_res = {
          "lt": lhs_ord < rhs_ord,
          "le": lhs_ord <= rhs_ord,
          "gt": lhs_ord > rhs_ord,
          "ge": lhs_ord >= rhs_ord,
          "eq": lhs_ord == rhs_ord,
          "ne": lhs_ord != rhs_ord,
        }[op]
        return (_BOOL_TRUE if cmp_res else _BOOL_FALSE), _RANGE_UNIT
      if positive_vars:
        if isinstance(v1, _Rat) and v1.is_zero() and isinstance(v0, _Rat) and v0.is_poly():
          if _is_strictly_positive_poly(v0.num, positive_vars):
            return (_BOOL_TRUE if op in ("ne", "gt", "ge") else _BOOL_FALSE), _RANGE_UNIT
        if isinstance(v0, _Rat) and v0.is_zero() and isinstance(v1, _Rat) and v1.is_poly():
          if _is_strictly_positive_poly(v1.num, positive_vars):
            return (_BOOL_TRUE if op in ("ne", "lt", "le") else _BOOL_FALSE), _RANGE_UNIT
      res = _lift_binary(lambda x, y: _bool_cmp(op, x, y), v0, v1)
      if (
        (e.args[0].type.kind == "f" and not r0.is_finite) or (e.args[1].type.kind == "f" and not r1.is_finite)
      ) and res in (_BOOL_TRUE, _BOOL_FALSE):
        raise _SymOverflow
      return res, _RANGE_UNIT
    if op == "isinf":
      v0, r0 = args[0], ranges[0]
      if isinstance(v0, _SymInf):
        return _BOOL_TRUE, _RANGE_UNIT
      if isinstance(v0, _SymNaN) or r0.is_finite:
        return _BOOL_FALSE, _RANGE_UNIT
      raise _SymOverflow
    if op == "isfinite":
      v0, r0 = args[0], ranges[0]
      if isinstance(v0, (_SymInf, _SymNaN)):
        return _BOOL_FALSE, _RANGE_UNIT
      if r0.is_finite:
        return _BOOL_TRUE, _RANGE_UNIT
      raise _SymOverflow
    if op == "isnan":
      v0, r0 = args[0], ranges[0]
      if isinstance(v0, _SymNaN):
        return _BOOL_TRUE, _RANGE_UNIT
      if isinstance(v0, _SymInf) or r0.is_finite:
        return _BOOL_FALSE, _RANGE_UNIT
      raise _SymOverflow
    if any(isinstance(a, _SymNaN) for a in args):
      if (
        op in ("add", "sub", "mul", "div", "neg", "pos", "abs", "max", "min", "exp", "exp2", "log", "log2", "log1p")
        and e.type.kind == "f"
      ):
        return _SYM_NAN, _RANGE_NAN
      if op == "pow" and e.type.kind == "f":
        base, exp = args
        if isinstance(exp, _SymNaN):
          if isinstance(base, _Rat) and _rat_equal(base, _RAT_ONE):
            return _RAT_ONE, _RANGE_ONE
          if isinstance(base, _SymNaN):
            return _SYM_NAN, _RANGE_NAN
          raise _SymOverflow
        if isinstance(exp, _Rat) and exp.is_poly() and exp.num.is_const():
          return (_RAT_ONE, _RANGE_ONE) if exp.num.const_val() == 0 else (_SYM_NAN, _RANGE_NAN)
      raise _SymOverflow
    if op == "neg":
      if isinstance(args[0], _SymInf):
        return _sym_inf(-args[0].sign), ranges[0].neg()
      return _sym_neg(args[0]), ranges[0].neg()
    if op == "pos":
      return args[0], ranges[0]
    if op == "abs":
      if isinstance(args[0], _SymInf):
        return _POS_INF, _RANGE_POS_INF
      return _sym_abs(args[0]), ranges[0].abs()
    if op == "max":
      v0, v1 = args
      r0, r1 = ranges
      if v0 is _POS_INF or v1 is _POS_INF:
        return _POS_INF, _RANGE_POS_INF
      if v0 is _NEG_INF:
        return v1, r1
      if v1 is _NEG_INF:
        return v0, r0
      return _sym_max(v0, v1), r0.max_with(r1)
    if op == "min":
      v0, v1 = args
      r0, r1 = ranges
      if v0 is _NEG_INF or v1 is _NEG_INF:
        return _NEG_INF, _RANGE_NEG_INF
      if v0 is _POS_INF:
        return v1, r1
      if v1 is _POS_INF:
        return v0, r0
      return _sym_min(v0, v1), r0.min_with(r1)
    if op == "add":
      v0, v1 = args
      r0, r1 = ranges
      if isinstance(v0, _SymInf) and isinstance(v1, _SymInf):
        if v0.sign == v1.sign:
          return v0, r0
        return _SYM_NAN, _RANGE_NAN
      if isinstance(v0, _SymInf):
        if r1.is_finite:
          return v0, r0
        raise _SymOverflow
      if isinstance(v1, _SymInf):
        if r0.is_finite:
          return v1, r1
        raise _SymOverflow
      return _sym_add(v0, v1), r0.add(r1, e.type)
    if op == "sub":
      v0, v1 = args
      r0, r1 = ranges
      if isinstance(v0, _SymInf) and isinstance(v1, _SymInf):
        if v0.sign != v1.sign:
          return v0, r0
        return _SYM_NAN, _RANGE_NAN
      if isinstance(v0, _SymInf):
        if r1.is_finite:
          return v0, r0
        raise _SymOverflow
      if isinstance(v1, _SymInf):
        if r0.is_finite:
          return _sym_inf(-v1.sign), r1.neg()
        raise _SymOverflow
      res = _sym_sub(v0, v1)
      rng = r0.sub(r1, e.type)
      if e.type.kind == "f" and _is_nonpos_sym(res):
        rng = rng.clamp_nonpos()
      return res, rng
    if op == "mul":
      v0, v1 = args
      r0, r1 = ranges
      if isinstance(v0, _SymInf) or isinstance(v1, _SymInf):
        inf_v, other_v = (v0, v1) if isinstance(v0, _SymInf) else (v1, v0)
        if isinstance(other_v, _Rat) and other_v.is_poly() and other_v.num.is_const():
          cv = other_v.num.const_val()
          if cv > 0:
            return inf_v, (_RANGE_POS_INF if inf_v.sign > 0 else _RANGE_NEG_INF)
          if cv < 0:
            return _sym_inf(-inf_v.sign), (_RANGE_NEG_INF if inf_v.sign > 0 else _RANGE_POS_INF)
          if cv == 0:
            return _SYM_NAN, _RANGE_NAN
        raise _SymOverflow
      return _sym_mul(v0, v1), r0.mul(r1, e.type)
    if op == "div":
      v0, v1 = args
      r0, r1 = ranges
      if isinstance(v0, _SymInf) and isinstance(v1, _SymInf):
        return _SYM_NAN, _RANGE_NAN
      if isinstance(v0, _SymInf) or isinstance(v1, _SymInf):
        raise _SymOverflow
      return _sym_div(v0, v1), r0.div(r1, e.type)
    if op == "exp":
      v0, r0 = args[0], ranges[0]
      if v0 is _NEG_INF:
        return _RAT_ZERO, _RANGE_ZERO
      if v0 is _POS_INF:
        return _POS_INF, _RANGE_POS_INF
      if _is_nonpos_sym(v0):
        r0 = r0.clamp_nonpos()
      return _sym_exp(v0, "e"), r0.exp("e", e.type)
    if op == "exp2":
      v0, r0 = args[0], ranges[0]
      if v0 is _NEG_INF:
        return _RAT_ZERO, _RANGE_ZERO
      if v0 is _POS_INF:
        return _POS_INF, _RANGE_POS_INF
      if _is_nonpos_sym(v0):
        r0 = r0.clamp_nonpos()
      return _sym_exp(v0, "2"), r0.exp("2", e.type)
    if op == "log":
      if isinstance(args[0], _SymInf):
        raise _SymOverflow
      return _sym_log(args[0], "e"), ranges[0].log("e", e.type)
    if op == "log2":
      if isinstance(args[0], _SymInf):
        raise _SymOverflow
      return _sym_log(args[0], "2"), ranges[0].log("2", e.type)
    if op == "log1p":
      if isinstance(args[0], _SymInf):
        raise _SymOverflow
      return _sym_log1p(args[0]), ranges[0].log1p(e.type)
    if op == "pow":
      base, exp = args
      r_base = ranges[0]
      if exp is _SYM_NAN:
        return _SYM_NAN, _RANGE_NAN
      if base is _SYM_NAN:
        if isinstance(exp, _Rat) and exp.is_poly() and exp.num.is_const() and exp.num.const_val() == 0:
          return _RAT_ONE, _RANGE_ONE
        return _SYM_NAN, _RANGE_NAN
      if isinstance(base, _SymInf) or isinstance(exp, _SymInf):
        raise _SymOverflow
      if isinstance(exp, _Rat) and exp.is_poly() and exp.num.is_const():
        ev = exp.num.const_val()
        if ev == 2:
          sq = r_base.mul(r_base, e.type)
          if not sq.is_definite_nan:
            sq = FloatRange(max(0.0, sq.lo), sq.hi, sq.may_nan)
          return _sym_mul(base, base), sq
        if ev == 3:
          sq = r_base.mul(r_base, e.type)
          return _sym_mul(_sym_mul(base, base), base), sq.mul(r_base, e.type)
        if ev == 1:
          return base, r_base
        if ev == 0:
          return _RAT_ONE, _RANGE_ONE
        if ev > 0:
          return _sym_pow(base, ev), _RANGE_TOP
      raise _SymOverflow
    if op in ("and", "bitand"):
      b0, b1 = _try_as_bool_expr(args[0]), _try_as_bool_expr(args[1])
      if b0 is not None and b1 is not None:
        return _bool_and(b0, b1), _RANGE_UNIT
      return _Rat(_Poly.atom(_OpaqueAtom("bitand", tuple(args)))), _RANGE_FINITE_INT
    if op in ("or", "bitor"):
      b0, b1 = _try_as_bool_expr(args[0]), _try_as_bool_expr(args[1])
      if b0 is not None and b1 is not None:
        return _bool_or(b0, b1), _RANGE_UNIT
      return _Rat(_Poly.atom(_OpaqueAtom("bitor", tuple(args)))), _RANGE_FINITE_INT
    if op in ("xor", "bitxor"):
      b0, b1 = _try_as_bool_expr(args[0]), _try_as_bool_expr(args[1])
      if b0 is not None and b1 is not None:
        return _bool_xor(b0, b1), _RANGE_UNIT
      return _Rat(_Poly.atom(_OpaqueAtom("bitxor", tuple(args)))), _RANGE_FINITE_INT
    if op == "not":
      b0 = _try_as_bool_expr(args[0])
      if b0 is not None:
        return _bool_not(b0), _RANGE_UNIT
      raise _SymOverflow
    if op == "copysign":
      raise _SymOverflow
  raise _SymOverflow


def _eval_ir_expr_sym(e: ir.Expr, env: dict[int, Any], *, exact_float_consts: bool = False) -> Any:
  val, _ = _eval_ir_expr_sym_range(e, env, {}, exact_float_consts=exact_float_consts)
  return val


def _eval_ir_block_sym_range(
  block: list[ir.Stmt],
  env: dict[int, Any],
  out_exprs: list[ir.Expr],
  *,
  env_ranges: dict[int, FloatRange] | None = None,
  exact_float_consts: bool = False,
  positive_vars: frozenset[str] = frozenset(),
) -> tuple[list[Any], list[FloatRange]]:
  """Symbolically evaluate a pure scalar IR block (Assign + pure If) to canonical expressions and IEEE ranges."""
  cur = dict(env)
  cur_ranges: dict[int, FloatRange] = dict(env_ranges) if env_ranges is not None else {}

  def run(
    stmts: list[ir.Stmt], state: dict[int, Any], rstate: dict[int, FloatRange]
  ) -> tuple[dict[int, Any], dict[int, FloatRange]]:
    for s in stmts:
      if isinstance(s, ir.Assign):
        v, r = _eval_ir_expr_sym_range(
          s.value, state, rstate, exact_float_consts=exact_float_consts, positive_vars=positive_vars
        )
        state[s.var.uid] = v
        rstate[s.var.uid] = r
      elif isinstance(s, ir.If):
        c_val, _ = _eval_ir_expr_sym_range(
          s.cond, state, rstate, exact_float_consts=exact_float_consts, positive_vars=positive_vars
        )
        cond = _as_bool_expr(c_val)
        if cond == _BOOL_TRUE:
          state, rstate = run(s.then, state, rstate)
        elif cond == _BOOL_FALSE:
          state, rstate = run(s.orelse, state, rstate)
        else:
          s_then, r_then = run(s.then, dict(state), dict(rstate))
          s_else, r_else = run(s.orelse, dict(state), dict(rstate))
          all_keys = set(s_then) | set(s_else)
          merged: dict[int, Any] = {}
          rmerged: dict[int, FloatRange] = {}
          for k in all_keys:
            if k in s_then and k in s_else:
              rt = r_then.get(k, _RANGE_TOP)
              re = r_else.get(k, _RANGE_TOP)
              if _sym_equal(s_then[k], s_else[k]):
                merged[k] = s_then[k]
                rmerged[k] = rt.join(re)
              elif isinstance(s_then[k], (_SymInf, _SymNaN)) or isinstance(s_else[k], (_SymInf, _SymNaN)):
                raise _SymOverflow
              else:
                merged[k] = _make_piecewise(cond, s_then[k], s_else[k])
                rmerged[k] = rt.join(re)
            elif k in s_then:
              merged[k] = s_then[k]
              rmerged[k] = r_then.get(k, _RANGE_TOP)
            else:
              merged[k] = s_else[k]
              rmerged[k] = r_else.get(k, _RANGE_TOP)
          state, rstate = merged, rmerged
      elif isinstance(s, (ir.Comment, ir.Check)):
        continue
      else:
        raise _SymOverflow
    return state, rstate

  final, final_ranges = run(block, cur, cur_ranges)
  outs = [
    _eval_ir_expr_sym_range(e, final, final_ranges, exact_float_consts=exact_float_consts, positive_vars=positive_vars)
    for e in out_exprs
  ]
  return [v for v, _ in outs], [r for _, r in outs]


def _eval_ir_block_sym(
  block: list[ir.Stmt],
  env: dict[int, Any],
  out_exprs: list[ir.Expr],
  *,
  exact_float_consts: bool = False,
) -> list[Any]:
  """Symbolically evaluate a pure scalar IR block (Assign + pure If) to canonical expressions."""
  vals, _ = _eval_ir_block_sym_range(block, env, out_exprs, exact_float_consts=exact_float_consts)
  return vals


# ---------------------------------------------------------------------------
# Fast deterministic concrete pre-probe (refutes non-associativity in <0.1 ms)
# ---------------------------------------------------------------------------


def _eval_ir_expr_concrete(e: ir.Expr, env: dict[int, Any], *, exact_dtype: bool = False) -> Any:
  if isinstance(e, ir.Var):
    val = env[e.uid]
    return _cast_concrete(val, e.type) if exact_dtype else val
  if isinstance(e, ir.Const):
    if exact_dtype:
      return _cast_concrete(e.value, e.type)
    if e.type is Bool:
      return bool(e.value)
    return float(e.value) if e.type.kind == "f" else int(e.value)
  if isinstance(e, ir.Cast):
    v = _eval_ir_expr_concrete(e.arg, env, exact_dtype=exact_dtype)
    return _cast_concrete(v, e.type)
  if isinstance(e, ir.Prim):
    op = e.op
    a = [_eval_ir_expr_concrete(x, env, exact_dtype=exact_dtype) for x in e.args]
    res: Any
    if op == "add":
      res = a[0] + a[1]
    elif op == "sub":
      res = a[0] - a[1]
    elif op == "mul":
      res = a[0] * a[1]
    elif op == "div":
      res = math.nan if a[1] == 0 else (a[0] / a[1])
    elif op == "floordiv":
      res = 0 if a[1] == 0 else (a[0] // a[1])
    elif op == "mod":
      res = 0 if a[1] == 0 else (a[0] % a[1])
    elif op == "pow":
      if isinstance(a[0], (int, float)) and isinstance(a[1], (int, float)):
        if a[0] < 0 and not float(a[1]).is_integer():
          res = math.nan
        elif a[0] == 0 and a[1] < 0:
          res = math.inf
        else:
          try:
            res = a[0] ** a[1]
          except OverflowError:
            res = math.inf
      else:
        res = a[0] ** a[1]
    elif op == "neg":
      res = -a[0]
    elif op == "pos":
      res = +a[0]
    elif op in ("abs", "fabs"):
      res = abs(a[0])
    elif op == "exp":
      res = math.exp(min(max(float(a[0]), -500.0), 500.0))
    elif op == "exp2":
      res = 2.0 ** min(max(float(a[0]), -500.0), 500.0)
    elif op == "expm1":
      res = math.expm1(min(max(float(a[0]), -500.0), 500.0))
    elif op == "log":
      res = math.log(float(a[0])) if a[0] > 0 else math.nan
    elif op == "log2":
      res = math.log2(float(a[0])) if a[0] > 0 else math.nan
    elif op == "log1p":
      res = math.log1p(float(a[0])) if a[0] > -1 else math.nan
    elif op == "sqrt":
      res = math.sqrt(float(a[0])) if a[0] >= 0 else math.nan
    elif op == "sin":
      res = math.sin(float(a[0]))
    elif op == "cos":
      res = math.cos(float(a[0]))
    elif op == "tanh":
      res = math.tanh(float(a[0]))
    elif op in ("atan", "arctan"):
      res = math.atan(float(a[0]))
    elif op == "hypot":
      res = math.hypot(float(a[0]), float(a[1]))
    elif op == "logaddexp":
      res = float(np.logaddexp(float(a[0]), float(a[1])))
    elif op == "max":
      res = a[0] if a[0] >= a[1] else a[1]
    elif op == "min":
      res = a[0] if a[0] <= a[1] else a[1]
    elif op == "lt":
      return a[0] < a[1]
    elif op == "le":
      return a[0] <= a[1]
    elif op == "gt":
      return a[0] > a[1]
    elif op == "ge":
      return a[0] >= a[1]
    elif op == "eq":
      return a[0] == a[1]
    elif op == "ne":
      return a[0] != a[1]
    elif op == "and":
      return bool(a[0]) and bool(a[1])
    elif op == "or":
      return bool(a[0]) or bool(a[1])
    elif op == "xor":
      return bool(a[0]) != bool(a[1])
    elif op == "not":
      return not bool(a[0])
    elif op == "bitand":
      res = int(a[0]) & int(a[1])
    elif op == "bitor":
      res = int(a[0]) | int(a[1])
    elif op == "bitxor":
      res = int(a[0]) ^ int(a[1])
    elif op in ("bitnot", "invert"):
      res = ~int(a[0])
    elif op == "select":
      res = a[1] if a[0] else a[2]
    elif op == "isinf":
      return math.isinf(float(a[0]))
    elif op == "isnan":
      return math.isnan(float(a[0]))
    elif op == "isfinite":
      return math.isfinite(float(a[0]))
    else:
      raise ValueError(f"unsupported concrete op {e}")
    return _cast_concrete(res, e.type) if exact_dtype else res
  raise ValueError(f"unsupported concrete op {e}")


def _eval_ir_block_concrete(
  block: list[ir.Stmt],
  env: dict[int, Any],
  out_exprs: list[ir.Expr],
  *,
  exact_dtype: bool = False,
) -> list[Any]:
  cur = dict(env)

  def run(stmts: list[ir.Stmt], state: dict[int, Any]) -> dict[int, Any]:
    for s in stmts:
      if isinstance(s, ir.Assign):
        v = _eval_ir_expr_concrete(s.value, state, exact_dtype=exact_dtype)
        state[s.var.uid] = _cast_concrete(v, s.var.type) if exact_dtype else v
      elif isinstance(s, ir.If):
        c = _eval_ir_expr_concrete(s.cond, state, exact_dtype=exact_dtype)
        state = run(s.then if c else s.orelse, state)
      elif isinstance(s, (ir.Comment, ir.Check)):
        continue
      else:
        raise ValueError("impure statement")
    return state

  final = run(block, cur)
  return [_eval_ir_expr_concrete(e, final, exact_dtype=exact_dtype) for e in out_exprs]


def _concrete_close(a: Any, b: Any, tol: float = 1e-6) -> bool:
  if isinstance(a, bool) or isinstance(b, bool):
    return bool(a) is bool(b)
  if isinstance(a, int) and isinstance(b, int):
    return a == b
  fa, fb = float(a), float(b)
  if math.isnan(fa) or math.isnan(fb):
    return False
  if math.isinf(fa) or math.isinf(fb):
    return fa == fb
  return abs(fa - fb) <= tol * max(1.0, abs(fa), abs(fb))


_N_POS_TRIPLES = 5


def _sample_state_triples(
  types: list[ScalarType],
  *,
  include_signed: bool = True,
  positive_fields: frozenset[int] = frozenset(),
  nonneg_fields: frozenset[int] = frozenset(),
) -> list[tuple[list[Any], list[Any], list[Any]]]:
  """Deterministic positive, tie, boolean, signed/zero, fractional, and overflow test triples."""
  f_pos = [
    (1.25, 2.5, 0.75),
    (0.5, 3.0, 1.5),
    (2.0, 2.0, 2.0),  # tie test (catches buggy tie-breakers!)
    (3.5, 1.25, 2.75),
    (1.0, 0.25, 4.0),
  ]
  i_pos = [
    (2, 5, 3),
    (7, 1, 4),
    (3, 3, 3),
    (1, 6, 2),
    (4, 2, 5),
  ]
  b_pos = [
    (True, True, True),
    (False, True, True),
    (True, False, True),
    (True, True, False),
    (False, False, True),
  ]
  out: list[tuple[list[Any], list[Any], list[Any]]] = []
  for t_idx in range(len(f_pos)):
    x: list[Any] = []
    y: list[Any] = []
    z: list[Any] = []
    for f_idx, tp in enumerate(types):
      if tp is Bool:
        a, b, c = b_pos[(t_idx + f_idx) % len(b_pos)]
      elif tp.kind == "f":
        base_a, base_b, base_c = f_pos[(t_idx + f_idx) % len(f_pos)]
        # Offset distinct fields slightly so multi-field bugs don't cancel accidentally
        off = 0.13 * f_idx if t_idx != 2 else 0.0
        a, b, c = base_a + off, base_b + 0.5 * off, base_c + 0.25 * off
      else:
        base_a, base_b, base_c = i_pos[(t_idx + f_idx) % len(i_pos)]
        a, b, c = base_a + f_idx, base_b + f_idx, base_c + f_idx
      x.append(a)
      y.append(b)
      z.append(c)
    out.append((x, y, z))

  if not include_signed:
    return out

  f_signed = [
    (1.0, -2.0, 3.0),
    (-2.0, 1.0, 2.0),
    (-1.5, 1.5, 2.0),
    (0.0, 2.0, -2.0),
    (0.6, 0.4, 0.4),  # catches fractional float->int truncation
  ]
  f_nonneg = [
    (0.0, 0.0, 2.0),
    (0.0, 1.5, 2.0),
    (1.0, 0.0, 2.5),
    (0.5, 2.0, 0.0),
    (0.0, 0.0, 0.0),
  ]
  i_nonneg = [
    (0, 0, 2),
    (0, 1, 2),
    (1, 0, 3),
    (2, 3, 0),
    (0, 0, 0),
  ]
  i_signed_wide = [
    (1, -2, 3),
    (-2, 1, 2),
    (-3, 3, 2),
    (0, 2, -2),
    (200, 100, 100),  # catches int64->int8 narrowing/wrapping
  ]
  i_signed_8 = [
    (1, -2, 3),
    (-2, 1, 2),
    (-3, 3, 2),
    (0, 2, -2),
    (50, 60, -40),
  ]
  u_signed_wide = [
    (0, 1, 2),
    (0, 0, 3),
    (2, 0, 1),
    (1, 0, 2),
    (200, 100, 100),
  ]
  u_signed_8 = [
    (0, 1, 2),
    (0, 0, 3),
    (2, 0, 1),
    (1, 0, 2),
    (100, 100, 50),
  ]
  b_signed = [
    (False, False, False),
    (False, True, False),
    (True, False, False),
    (True, True, False),
    (True, True, True),
  ]
  for t_idx in range(len(f_signed)):
    x = []
    y = []
    z = []
    for f_idx, tp in enumerate(types):
      if tp is Bool:
        a, b, c = b_signed[(t_idx + f_idx) % len(b_signed)]
      elif f_idx in positive_fields:
        if tp.kind == "f":
          a, b, c = f_pos[(t_idx + f_idx) % len(f_pos)]
        else:
          a, b, c = i_pos[(t_idx + f_idx) % len(i_pos)]
      elif f_idx in nonneg_fields:
        if tp.kind == "f":
          a, b, c = f_nonneg[t_idx]
        else:
          a, b, c = i_nonneg[t_idx]
      elif tp.kind == "f":
        a, b, c = f_signed[(t_idx + f_idx) % len(f_signed)]
      elif tp.kind == "u":
        tbl_u = u_signed_wide if tp.bits >= 16 else u_signed_8
        a, b, c = tbl_u[(t_idx + f_idx) % len(tbl_u)]
      else:
        tbl_i = i_signed_wide if tp.bits >= 16 else i_signed_8
        a, b, c = tbl_i[(t_idx + f_idx) % len(tbl_i)]
      x.append(a)
      y.append(b)
      z.append(c)
    out.append((x, y, z))
  return out


def _has_nan(vals: list[Any]) -> bool:
  return any(isinstance(v, float) and math.isnan(v) for v in vals)


def _preprobe_combiner(
  block: list[ir.Stmt],
  left_vars: list[ir.Var],
  right_vars: list[ir.Var],
  out_exprs: list[ir.Expr],
  *,
  include_signed: bool = True,
  positive_fields: frozenset[int] = frozenset(),
  nonneg_fields: frozenset[int] = frozenset(),
) -> tuple[dict[str, Any] | None, bool, bool]:
  """Run fast concrete checks on a combiner.

  Returns `(counterexample_or_None, maybe_commutative, maybe_idempotent)`.
  """
  types = [v.type for v in left_vars]
  triples = _sample_state_triples(
    types, include_signed=include_signed, positive_fields=positive_fields, nonneg_fields=nonneg_fields
  )
  maybe_comm = True
  maybe_idem = True
  try:
    for t_idx, (x, y, z) in enumerate(triples):
      is_signed_probe = t_idx >= _N_POS_TRIPLES
      env_xy = {v.uid: val for v, val in zip(left_vars, x, strict=True)}
      env_xy.update({v.uid: val for v, val in zip(right_vars, y, strict=True)})
      xy = _eval_ir_block_concrete(block, env_xy, out_exprs)

      env_yz = {v.uid: val for v, val in zip(left_vars, y, strict=True)}
      env_yz.update({v.uid: val for v, val in zip(right_vars, z, strict=True)})
      yz = _eval_ir_block_concrete(block, env_yz, out_exprs)

      env_l = {v.uid: val for v, val in zip(left_vars, xy, strict=True)}
      env_l.update({v.uid: val for v, val in zip(right_vars, z, strict=True)})
      lhs = _eval_ir_block_concrete(block, env_l, out_exprs)

      env_r = {v.uid: val for v, val in zip(left_vars, x, strict=True)}
      env_r.update({v.uid: val for v, val in zip(right_vars, yz, strict=True)})
      rhs = _eval_ir_block_concrete(block, env_r, out_exprs)

      # On signed/zero probes, skip triples that hit a 0/0 or log(<=0) domain singularity
      if is_signed_probe and (_has_nan(xy) or _has_nan(yz) or _has_nan(lhs) or _has_nan(rhs)):
        continue

      if not all(_concrete_close(a, b) for a, b in zip(lhs, rhs, strict=True)):
        return (
          {
            "a": tuple(x) if len(x) > 1 else x[0],
            "b": tuple(y) if len(y) > 1 else y[0],
            "c": tuple(z) if len(z) > 1 else z[0],
            "left": tuple(lhs) if len(lhs) > 1 else lhs[0],
            "right": tuple(rhs) if len(rhs) > 1 else rhs[0],
          },
          False,
          False,
        )
      if maybe_comm:
        env_yx = {v.uid: val for v, val in zip(left_vars, y, strict=True)}
        env_yx.update({v.uid: val for v, val in zip(right_vars, x, strict=True)})
        yx = _eval_ir_block_concrete(block, env_yx, out_exprs)
        if not (is_signed_probe and (_has_nan(xy) or _has_nan(yx))):
          if not all(_concrete_close(a, b) for a, b in zip(xy, yx, strict=True)):
            maybe_comm = False
      if maybe_idem:
        env_xx = {v.uid: val for v, val in zip(left_vars, x, strict=True)}
        env_xx.update({v.uid: val for v, val in zip(right_vars, x, strict=True)})
        xx = _eval_ir_block_concrete(block, env_xx, out_exprs)
        if not (is_signed_probe and _has_nan(xx)):
          if not all(_concrete_close(a, b) for a, b in zip(xx, x, strict=True)):
            maybe_idem = False
  except Exception:  # noqa: BLE001
    # If concrete eval hits an unsupported op or domain edge, defer to symbolic prover
    return None, True, True
  return None, maybe_comm, maybe_idem


# ---------------------------------------------------------------------------
# Combiner IR analyzer (dependency partitioning + symbolic proof + identity)
# ---------------------------------------------------------------------------


def _block_is_pure_scalar(block: list[ir.Stmt]) -> tuple[bool, str | None]:
  for s in ir.walk_stmts(block):
    if isinstance(s, (ir.Assign, ir.If, ir.Comment, ir.Check)):
      if isinstance(s, ir.Assign):
        if isinstance(s.var.type, ir.BufType):
          return False, "combiner allocates or mutates a buffer"
        if not is_pure_expr(s.value):
          return False, "combiner contains impure expression"
      elif isinstance(s, ir.If) and not is_pure_expr(s.cond):
        return False, "combiner condition is impure"
    else:
      return False, f"combiner contains unsupported statement {type(s).__name__}"
  return True, None


def _field_dependencies(
  block: list[ir.Stmt],
  left_vars: list[ir.Var],
  right_vars: list[ir.Var],
  out_exprs: list[ir.Expr],
) -> list[set[int]]:
  """For each output field `i`, return the set of state field indices it depends on."""
  var_to_field: dict[int, set[int]] = {}
  for idx, (lv, rv) in enumerate(zip(left_vars, right_vars, strict=True)):
    var_to_field[lv.uid] = {idx}
    var_to_field[rv.uid] = {idx}

  def expr_deps(e: ir.Expr, env: dict[int, set[int]]) -> set[int]:
    deps: set[int] = set()
    for v in ir.walk_expr(e):
      if isinstance(v, ir.Var) and v.uid in env:
        deps.update(env[v.uid])
    return deps

  def walk(stmts: list[ir.Stmt], env: dict[int, set[int]], cond_deps: set[int]) -> None:
    for s in stmts:
      if isinstance(s, ir.Assign):
        env[s.var.uid] = cond_deps | expr_deps(s.value, env)
      elif isinstance(s, ir.If):
        cdeps = cond_deps | expr_deps(s.cond, env)
        e1, e2 = dict(env), dict(env)
        walk(s.then, e1, cdeps)
        walk(s.orelse, e2, cdeps)
        for k in set(e1) | set(e2):
          env[k] = e1.get(k, set()) | e2.get(k, set())

  walk(block, var_to_field, set())
  return [expr_deps(e, var_to_field) for e in out_exprs]


def _partition_coupled_groups(deps: list[set[int]]) -> list[tuple[int, ...]]:
  """Partition fields into independent connected components of their dependency graph."""
  n = len(deps)
  parent = list(range(n))

  def find(x: int) -> int:
    while parent[x] != x:
      parent[x] = parent[parent[x]]
      x = parent[x]
    return x

  def union(a: int, b: int) -> None:
    ra, rb = find(a), find(b)
    if ra != rb:
      parent[rb] = ra

  for i, ds in enumerate(deps):
    for j in ds:
      if 0 <= j < n:
        union(i, j)

  groups: dict[int, list[int]] = defaultdict(list)
  for i in range(n):
    groups[find(i)].append(i)
  return [tuple(idxs) for _, idxs in sorted(groups.items(), key=lambda kv: kv[1][0])]


def _classify_single_primitive(
  block: list[ir.Stmt],
  lv: ir.Var,
  rv: ir.Var,
  out_expr: ir.Expr,
) -> tuple[str | None, Exactness]:
  """Fast path for a single associative primitive `op(a, b)` (inlining local Assigns)."""
  defs: dict[int, ir.Expr] = {}
  for s in block:
    if isinstance(s, ir.Assign):
      defs[s.var.uid] = s.value
    elif isinstance(s, (ir.Comment, ir.Check)):
      continue
    else:
      return None, Exactness.EXACT

  def _resolve(e: ir.Expr) -> ir.Expr:
    seen: set[int] = set()
    while True:
      if isinstance(e, ir.Cast):
        if not _is_lossless_sym_cast(e.arg.type, e.type):
          return e
        e = e.arg
      elif isinstance(e, ir.Var) and e.uid in defs and e.uid not in seen:
        seen.add(e.uid)
        e = defs[e.uid]
      else:
        return e

  core = _resolve(out_expr)
  if isinstance(core, ir.Prim) and len(core.args) == 2:
    ax = lookup_primitive_axiom(core.op, lv.type)
    if ax is not None and ax.associative.holds:
      a0 = _resolve(core.args[0])
      a1 = _resolve(core.args[1])
      if isinstance(a0, ir.Var) and isinstance(a1, ir.Var) and {a0.uid, a1.uid} == {lv.uid, rv.uid}:
        if ax.associative.exactness == "exact":
          ex = Exactness.EXACT
        else:
          ex = Exactness.FP_REASSOC
        return core.op, ex
  return None, Exactness.EXACT


def _prim_identity(op: str, tp: ScalarType) -> Any:
  ax = lookup_primitive_axiom(op, tp)
  if ax is None or ax.identity is None:
    return None
  return ax.identity.value


def _fraction_to_dtype(val: Fraction, tp: ScalarType) -> Any | None:
  """Convert an exact `Fraction` to a valid Python scalar in `tp`, or `None` if unrepresentable.

  For fixed-width integer dtypes (`i` / `u`), solves modulo `2**bits` whenever the reduced
  denominator `q` is odd (coprime to `2**bits`) and maps to the exact unsigned `[0, 2**bits)`
  or signed `[-2**(bits-1), 2**(bits-1))` range. For floating-point dtypes, rounds to the exact
  target float format (`float16` / `bfloat16` / `float32` / `float64`).
  """
  if tp is Bool or tp.kind == "b":
    return None
  if tp.kind in ("i", "u"):
    p, q = val.numerator, val.denominator
    if (q & 1) == 0:
      return None
    mod = 1 << tp.bits
    r = (p * pow(q, -1, mod)) % mod
    if tp.kind == "u":
      return r
    half = 1 << (tp.bits - 1)
    return r - mod if r >= half else r
  if tp.kind == "f":
    try:
      fv = float(val)
    except OverflowError:
      return None
    if not math.isfinite(fv):
      return None
    cv = _cast_concrete(fv, tp)
    if not math.isfinite(cv):
      return None
    if val != 0 and cv == 0.0:
      return None
    if cv == 0.0:
      cv = 0.0
    return cv
  return None


def _block_is_modular_int_ring(block: list[ir.Stmt], out_exprs: list[ir.Expr], target_bits: int) -> bool:
  """Return True iff `block` + `out_exprs` uses solely modular-safe integer ring operations
  (`add`, `sub`, `mul`, `neg`, `pos`, and non-narrowing integer casts) so the ring
  homomorphism `Z_(2) -> Z / 2**target_bits Z` preserves exact polynomial identities."""
  ring_ops = frozenset({"add", "sub", "mul", "neg", "pos"})

  def _expr_ok(e: ir.Expr) -> bool:
    if isinstance(e, ir.Var):
      return e.type.kind in ("i", "u") and e.type.bits >= target_bits
    if isinstance(e, ir.Const):
      return e.type.kind in ("i", "u") and not isinstance(e.value, bool)
    if isinstance(e, ir.Cast):
      return e.type.kind in ("i", "u") and e.type.bits >= target_bits and _expr_ok(e.arg)
    if isinstance(e, ir.Prim):
      return (
        e.op in ring_ops
        and e.type.kind in ("i", "u")
        and e.type.bits >= target_bits
        and all(_expr_ok(a) for a in e.args)
      )
    return False

  for st in block:
    if isinstance(st, ir.Comment):
      continue
    if isinstance(st, ir.Assign):
      if not (st.var.type.kind in ("i", "u") and st.var.type.bits >= target_bits and _expr_ok(st.value)):
        return False
    else:
      return False
  return all(_expr_ok(e) for e in out_exprs)


def _exact_concrete_equal(a: Any, b: Any) -> bool:
  if isinstance(a, bool) or isinstance(b, bool):
    return bool(a) is bool(b)
  if isinstance(a, int) and isinstance(b, int):
    return a == b
  fa, fb = float(a), float(b)
  if math.isnan(fa) or math.isnan(fb):
    return False
  return fa == fb


def _identity_probe_states(
  types: list[ScalarType],
  positive_fields: frozenset[int],
  nonneg_fields: frozenset[int],
) -> list[list[Any]]:
  """Build deterministic target-dtype probe states for exact identity verification."""
  f_signed = [1.0, -1.0, 0.5, 3.0, 7.0, 0.25, -2.5, 1.25]
  f_pos = [1.0, 2.0, 0.5, 3.0, 7.0, 0.25, 2.5, 1.25]
  f_nonneg = [0.0, 1.0, 0.5, 3.0, 7.0, 0.0, 2.5, 1.25]
  b_vals = [False, True, True, False, True, False, True, False]
  n_probes = len(f_signed)
  probes: list[list[Any]] = []
  for p_idx in range(n_probes):
    state: list[Any] = []
    for f_idx, tp in enumerate(types):
      idx = (p_idx + f_idx) % n_probes
      if tp is Bool or tp.kind == "b":
        v: Any = b_vals[idx]
      elif tp.kind == "f":
        if f_idx in positive_fields:
          v = _cast_concrete(f_pos[idx], tp)
        elif f_idx in nonneg_fields:
          v = _cast_concrete(f_nonneg[idx], tp)
        else:
          v = _cast_concrete(f_signed[idx], tp)
      elif tp.kind == "u":
        hi = (1 << tp.bits) - 1
        mid = 1 << (tp.bits - 1)
        tbl_u = [1, 2, 3, 7, 15, mid, hi - 1, hi] if f_idx in positive_fields else [0, 1, 2, 3, 7, mid, hi - 1, hi]
        v = _cast_concrete(tbl_u[idx], tp)
      else:
        hi = (1 << (tp.bits - 1)) - 1
        lo = -(1 << (tp.bits - 1))
        if f_idx in positive_fields:
          tbl_i = [1, 2, 3, 7, 15, 42, hi - 1, hi]
        elif f_idx in nonneg_fields:
          tbl_i = [0, 1, 2, 3, 7, 42, hi - 1, hi]
        else:
          tbl_i = [0, 1, -1, 2, -3, 7, hi, lo]
        v = _cast_concrete(tbl_i[idx], tp)
      state.append(v)
    probes.append(state)
  return probes


def _default_scalar_for_type(tp: ScalarType) -> Any:
  if tp is Bool or tp.kind == "b":
    return False
  if tp.kind == "f":
    return 0.0
  return 0


def _sym_mentions_vars(obj: Any, var_names: set[str]) -> bool:
  """Return True if symbolic object `obj` mentions any `_SymVar` in `var_names`."""
  if isinstance(obj, _SymVar):
    return obj.name in var_names
  if isinstance(obj, _ExpAtom):
    return any(_sym_mentions_vars(a, var_names) for mono, _ in obj.exponent for a, _ in mono)
  if isinstance(obj, _PowAtom):
    return _sym_mentions_vars(obj.base, var_names)
  if isinstance(obj, _Poly):
    return any(_sym_mentions_vars(a, var_names) for mono in obj.terms for a, _ in mono)
  if isinstance(obj, _Rat):
    return _sym_mentions_vars(obj.num, var_names) or _sym_mentions_vars(obj.den, var_names)
  if isinstance(obj, _LogRat):
    return _sym_mentions_vars(obj.arg, var_names)
  if isinstance(obj, (_MaxSet, _MinSet)):
    return any(_sym_mentions_vars(t, var_names) for t in obj.terms)
  if isinstance(obj, _OpaqueAtom):
    return any(_sym_mentions_vars(a, var_names) for a in obj.args)
  if isinstance(obj, _BoolExpr):
    if obj.op == "var":
      return obj.args[0] in var_names
    return any(_sym_mentions_vars(a, var_names) for a in obj.args)
  if isinstance(obj, _Piecewise):
    return (
      _sym_mentions_vars(obj.cond, var_names)
      or _sym_mentions_vars(obj.then_val, var_names)
      or _sym_mentions_vars(obj.else_val, var_names)
    )
  return False


# Polynomial equation over unknown indices: maps sorted ((var_idx, power), ...) -> Fraction
_PolyEq = dict[tuple[tuple[int, int], ...], Fraction]


def _extract_rat_poly_eqs_for_field(
  res: Any,
  x_name: str,
  e_var_to_idx: dict[str, int],
) -> list[_PolyEq] | None:
  """Extract polynomial equations in unknowns `e` from `res(e, x) == x_name`.

  Returns `None` if `res` is not a pure `_Rat` or embeds unknowns inside
  non-polynomial atoms (such as `exp(e)` or opaque ops).
  """
  if not isinstance(res, _Rat):
    return None
  e_names = set(e_var_to_idx)
  try:
    diff = res.num - _Poly.atom(_SymVar(x_name)) * res.den
  except _SymOverflow:
    return None
  if diff.is_zero():
    return []
  by_x: dict[tuple[tuple[Any, int], ...], _PolyEq] = {}
  for mono, coeff in diff.terms.items():
    x_part: list[tuple[Any, int]] = []
    e_part: list[tuple[int, int]] = []
    for atom, power in mono:
      if isinstance(atom, _SymVar) and atom.name in e_var_to_idx:
        e_part.append((e_var_to_idx[atom.name], power))
      else:
        if _sym_mentions_vars(atom, e_names):
          return None
        x_part.append((atom, power))
    e_part.sort()
    xk = tuple(x_part)
    ek = tuple(e_part)
    bucket = by_x.setdefault(xk, {})
    nc = bucket.get(ek, Fraction(0)) + coeff
    if nc == 0:
      bucket.pop(ek, None)
    else:
      bucket[ek] = nc
  return [eq for eq in by_x.values() if eq]


def _subst_poly_eq(eq: _PolyEq, solved: dict[int, Fraction]) -> _PolyEq:
  out: _PolyEq = {}
  for mono, coeff in eq.items():
    c = coeff
    rem: list[tuple[int, int]] = []
    for idx, p in mono:
      if idx in solved:
        c *= solved[idx] ** p
      else:
        rem.append((idx, p))
    if c == 0:
      continue
    k = tuple(rem)
    nc = out.get(k, Fraction(0)) + c
    if nc == 0:
      out.pop(k, None)
    else:
      out[k] = nc
  return out


def _solve_linear_rref(linear_eqs: list[_PolyEq]) -> tuple[bool, dict[int, Fraction]]:
  """Exact Gauss-Jordan RREF over `Fraction` for a system of linear equations `sum a_j e_j + c = 0`.

  Returns `(consistent, uniquely_determined_vars)`.
  """
  var_set: set[int] = set()
  for eq in linear_eqs:
    for mono in eq:
      if mono:
        var_set.add(mono[0][0])
  cols = sorted(var_set)
  if not cols:
    for eq in linear_eqs:
      if eq.get((), Fraction(0)) != 0:
        return False, {}
    return True, {}
  col_pos = {v: i for i, v in enumerate(cols)}
  m = len(cols)
  # Augmented matrix rows: [a_0, ..., a_{m-1}, rhs] representing sum a_j e_j = rhs
  mat: list[list[Fraction]] = []
  for eq in linear_eqs:
    row = [Fraction(0)] * (m + 1)
    for mono, c in eq.items():
      if not mono:
        row[m] = -c
      else:
        row[col_pos[mono[0][0]]] = c
    mat.append(row)

  pivots: list[int] = []
  r = 0
  n_rows = len(mat)
  for c in range(m):
    piv = None
    for i in range(r, n_rows):
      if mat[i][c] != 0:
        piv = i
        break
    if piv is None:
      continue
    mat[r], mat[piv] = mat[piv], mat[r]
    scale = mat[r][c]
    mat[r] = [v / scale for v in mat[r]]
    for i in range(n_rows):
      if i != r and mat[i][c] != 0:
        factor = mat[i][c]
        mat[i] = [mat[i][j] - factor * mat[r][j] for j in range(m + 1)]
    pivots.append(c)
    r += 1
    if r == n_rows:
      break

  for i in range(r, n_rows):
    if mat[i][m] != 0:
      return False, {}

  solved: dict[int, Fraction] = {}
  for row_i, piv_c in enumerate(pivots):
    row = mat[row_i]
    if all(row[j] == 0 for j in range(m) if j != piv_c):
      solved[cols[piv_c]] = row[m]
  return True, solved


def _exact_frac_sqrt(val: Fraction) -> Fraction | None:
  if val < 0:
    return None
  n, d = val.numerator, val.denominator
  sn, sd = math.isqrt(n), math.isqrt(d)
  if sn * sn == n and sd * sd == d:
    return Fraction(sn, sd)
  return None


def _solve_poly_eq_system(
  eqs: list[_PolyEq],
  types: list[ScalarType],
  *,
  max_branches: int = 8,
) -> list[dict[int, Fraction]]:
  """Solve a polynomial system over `Fraction` via fixed-point linear RREF + univariate branching."""
  solutions: list[dict[int, Fraction]] = []

  def _search(cur_eqs: list[_PolyEq], solved: dict[int, Fraction], depth: int) -> None:
    if len(solutions) >= max_branches:
      return
    cur = dict(solved)
    rem = cur_eqs
    while True:
      nxt: list[_PolyEq] = []
      lin: list[_PolyEq] = []
      for eq in rem:
        se = _subst_poly_eq(eq, cur)
        if not se:
          continue
        if len(se) == 1 and () in se:
          return  # Contradiction: non-zero constant == 0
        nxt.append(se)
        if all((not m) or (len(m) == 1 and m[0][1] == 1) for m in se):
          lin.append(se)
      rem = nxt
      if not rem:
        solutions.append(cur)
        return
      if lin:
        consistent, new_vals = _solve_linear_rref(lin)
        if not consistent:
          return
        if new_vals:
          for k, v in new_vals.items():
            if k in cur and cur[k] != v:
              return
            cur[k] = v
          continue
      break

    if depth >= 4:
      return
    # Try branching on any univariate polynomial equation (quadratic or pure power)
    for eq in rem:
      vs = {idx for m in eq for idx, _ in m}
      if len(vs) != 1:
        continue
      v_idx = next(iter(vs))
      max_deg = max((m[0][1] for m in eq if m), default=0)
      roots: list[Fraction] = []
      if max_deg == 2:
        a = eq.get(((v_idx, 2),), Fraction(0))
        b = eq.get(((v_idx, 1),), Fraction(0))
        c = eq.get((), Fraction(0))
        disc = b * b - 4 * a * c
        if disc < 0:
          return
        sq = _exact_frac_sqrt(disc)
        if sq is not None:
          roots = [(-b + sq) / (2 * a)] if sq == 0 else [(-b + sq) / (2 * a), (-b - sq) / (2 * a)]
        elif types[v_idx].kind == "f":
          s_f = math.sqrt(float(disc))
          r1 = Fraction((-float(b) + s_f) / (2.0 * float(a))).limit_denominator(10**9)
          r2 = Fraction((-float(b) - s_f) / (2.0 * float(a))).limit_denominator(10**9)
          roots = [r1, r2]
      elif max_deg > 2 and len(eq) <= 2 and ((v_idx, max_deg),) in eq:
        a = eq[((v_idx, max_deg),)]
        c = eq.get((), Fraction(0))
        if c == 0:
          roots = [Fraction(0)]
        elif max_deg % 2 == 0 and (-c / a) < 0:
          return
      if roots:
        for r_val in roots:
          sub = dict(cur)
          sub[v_idx] = r_val
          _search(rem, sub, depth + 1)
        return

  _search(eqs, {}, 0)
  return solutions


def _verify_identity_candidate(
  block: list[ir.Stmt],
  left_vars: list[ir.Var],
  right_vars: list[ir.Var],
  out_exprs: list[ir.Expr],
  cand: tuple[Any, ...],
  test_xs: list[tuple[list[Any], list[Any], list[Any]]],
  exact_fracs: dict[int, Fraction] | None = None,
  positive_fields: frozenset[int] = frozenset(),
  nonneg_fields: frozenset[int] = frozenset(),
) -> tuple[Any, ...] | None:
  """Verify `F(e, x) == x == F(x, e)` both concretely in the exact target dtypes and symbolically."""
  types = [v.type for v in left_vars]
  try:
    cast_cand = tuple(_cast_concrete(c, tp) for c, tp in zip(cand, types, strict=True))
  except (ValueError, OverflowError):
    return None

  # 1. Exact concrete verification in the payload dtype (zero tolerance!)
  id_probes = _identity_probe_states(types, positive_fields, nonneg_fields)
  try:
    for x in id_probes:
      env_l = {v.uid: c for v, c in zip(left_vars, cast_cand, strict=True)}
      env_l.update({v.uid: xv for v, xv in zip(right_vars, x, strict=True)})
      res_l = _eval_ir_block_concrete(block, env_l, out_exprs, exact_dtype=True)

      env_r = {v.uid: xv for v, xv in zip(left_vars, x, strict=True)}
      env_r.update({v.uid: c for v, c in zip(right_vars, cast_cand, strict=True)})
      res_r = _eval_ir_block_concrete(block, env_r, out_exprs, exact_dtype=True)

      if not (
        all(_exact_concrete_equal(a, b) for a, b in zip(res_l, x, strict=True))
        and all(_exact_concrete_equal(a, b) for a, b in zip(res_r, x, strict=True))
      ):
        return None
    # When domain constraints exist (e.g. Welford n > 0 with identity n = 0), also verify F(e, e) == e
    if positive_fields or nonneg_fields:
      env_ee = {v.uid: c for v, c in zip(left_vars, cast_cand, strict=True)}
      env_ee.update({v.uid: c for v, c in zip(right_vars, cast_cand, strict=True)})
      res_ee = _eval_ir_block_concrete(block, env_ee, out_exprs, exact_dtype=True)
      if not all(_exact_concrete_equal(a, b) for a, b in zip(res_ee, cast_cand, strict=True)):
        return None
  except Exception:  # noqa: BLE001
    return None

  # 2. Exact symbolic proof in the payload dtype semantics
  try:
    has_float = any(tp.kind == "f" for tp in types)
    sym_x_base = [
      _BoolExpr("var", (f"x_{i}",)) if tp is Bool else _Rat(_Poly.atom(_SymVar(f"x_{i}"))) for i, tp in enumerate(types)
    ]
    sym_e: list[Any] = []
    for i, (c, tp) in enumerate(zip(cast_cand, types, strict=True)):
      if isinstance(c, bool) or tp is Bool:
        sym_e.append(_BOOL_TRUE if bool(c) else _BOOL_FALSE)
      elif tp.kind == "f":
        # Always verify using the EXACT target-dtype float value (rejects non-dyadic e.g. 1/41 in Float32!)
        if not math.isfinite(float(c)):
          return None
        sym_e.append(_Rat(_Poly.const(Fraction(float(c)))))
      else:
        # Fixed-width integer: allow modular wraparound proof via exact_fracs ONLY for pure ring ops
        ef = exact_fracs.get(i) if exact_fracs is not None else None
        if ef is not None and Fraction(int(c)) != ef:
          if (
            (ef.denominator & 1) == 1
            and (ef.denominator * int(c) - ef.numerator) % (1 << tp.bits) == 0
            and _block_is_modular_int_ring(block, out_exprs, tp.bits)
          ):
            sym_e.append(_Rat(_Poly.const(ef)))
          else:
            sym_e.append(_Rat(_Poly.const(int(c))))
        else:
          sym_e.append(_Rat(_Poly.const(int(c))))

    def _check_x_world(sx: list[Any], pos_vars: frozenset[str]) -> bool:
      env_l = {v.uid: val for v, val in zip(left_vars, sym_e, strict=True)}
      env_l.update({v.uid: val for v, val in zip(right_vars, sx, strict=True)})
      res_l = _eval_ir_block_sym(block, env_l, out_exprs, exact_float_consts=has_float)

      env_r = {v.uid: val for v, val in zip(left_vars, sx, strict=True)}
      env_r.update({v.uid: val for v, val in zip(right_vars, sym_e, strict=True)})
      res_r = _eval_ir_block_sym(block, env_r, out_exprs, exact_float_consts=has_float)

      ok_l, _ = _sym_equiv_all_worlds(res_l, sx, positive_vars=pos_vars)
      if not ok_l:
        return False
      ok_r, _ = _sym_equiv_all_worlds(res_r, sx, positive_vars=pos_vars)
      return ok_r

    base_pos_x = frozenset(f"x_{i}" for i in positive_fields)
    if not nonneg_fields:
      if _check_x_world(sym_x_base, base_pos_x):
        return cast_cand
    elif len(nonneg_fields) <= 3:
      nn_sorted = sorted(nonneg_fields)
      for bits in itertools.product((False, True), repeat=len(nn_sorted)):
        sx = list(sym_x_base)
        pos_w = set(base_pos_x)
        for fi, is_pos in zip(nn_sorted, bits, strict=True):
          if is_pos:
            pos_w.add(f"x_{fi}")
          else:
            sx[fi] = _RAT_ZERO
        if not _check_x_world(sx, frozenset(pos_w)):
          return None
      return cast_cand
  except _SymOverflow:
    return None
  return None


def _extract_ir_const_candidates(block: list[ir.Stmt], out_exprs: list[ir.Expr], tp: ScalarType) -> list[Any]:
  """Collect dtype-appropriate fallback candidates from constants appearing in the combiner IR."""
  if tp is Bool or tp.kind == "b":
    return [False, True]
  out: list[Any] = [0.0, 1.0] if tp.kind == "f" else [0, 1]
  seen: set[Any] = set(out)

  def _add(val: Any) -> None:
    if val is not None and val not in seen:
      seen.add(val)
      out.append(val)

  if tp.kind == "i":
    _add(-1)
  elif tp.kind == "u":
    _add((1 << tp.bits) - 1)

  all_exprs = [e for st in ir.walk_stmts(block) for e in ir.stmt_exprs(st)] + list(out_exprs)
  for ex in all_exprs:
    for node in ir.walk_expr(ex):
      if isinstance(node, ir.Const) and not isinstance(node.value, bool):
        try:
          f = (
            Fraction(node.value)
            if isinstance(node.value, int)
            else Fraction(float(node.value)).limit_denominator(10**9)
          )
        except (ValueError, OverflowError):
          continue
        _add(_fraction_to_dtype(f, tp))
        _add(_fraction_to_dtype(-f, tp))
        if f != 0 and tp.kind == "f":
          _add(_fraction_to_dtype(Fraction(1) / f, tp))
          _add(_fraction_to_dtype(Fraction(-1) / f, tp))
  return out


def _synthesize_identity(
  block: list[ir.Stmt],
  left_vars: list[ir.Var],
  right_vars: list[ir.Var],
  out_exprs: list[ir.Expr],
  canonical_op: str | None,
  positive_fields: frozenset[int] = frozenset(),
  nonneg_fields: frozenset[int] = frozenset(),
) -> tuple[Any, ...] | None:
  """Attempt to synthesize a two-sided identity element `e` with `F(e, x) == x == F(x, e)`.

  Derives candidates algebraically by solving `F(e, x) - x == 0` and `F(x, e) - x == 0`
  symbolically over exact rationals (supporting arbitrary affine/polynomial/rational combiners
  and arbitrarily many coupled leaves), with control-field-first substitution for guarded/masked
  combiners and a bounded fallback search for non-polynomial/bitwise combiners.
  """
  k = len(left_vars)
  if k == 1 and is_associative_primitive(canonical_op, left_vars[0].type):
    ident = _prim_identity(canonical_op, left_vars[0].type)
    return (ident,) if ident is not None else None
  if k == 1 and canonical_op in ("logaddexp", "logaddexp2"):
    return (float("-inf"),)

  types = [v.type for v in left_vars]
  test_xs = _sample_state_triples(types, include_signed=False)[:3]

  def _try_solve_with_known(known: dict[int, Any], known_fracs: dict[int, Fraction]) -> tuple[Any, ...] | None:
    """Given already-determined field values `known`, solve remaining fields symbolically."""
    sym_x = [
      _BoolExpr("var", (f"x_{i}",)) if tp is Bool else _Rat(_Poly.atom(_SymVar(f"x_{i}"))) for i, tp in enumerate(types)
    ]
    sym_e: list[Any] = []
    e_var_to_idx: dict[str, int] = {}
    for i, tp in enumerate(types):
      if i in known:
        c = known[i]
        if isinstance(c, bool):
          sym_e.append(_BOOL_TRUE if c else _BOOL_FALSE)
        elif i in known_fracs:
          sym_e.append(_Rat(_Poly.const(known_fracs[i])))
        else:
          sym_e.append(_Rat(_Poly.const(c)))
      elif tp is Bool:
        sym_e.append(_BoolExpr("var", (f"e_{i}",)))
      else:
        name = f"e_{i}"
        e_var_to_idx[name] = i
        sym_e.append(_Rat(_Poly.atom(_SymVar(name))))

    try:
      env_l = {v.uid: val for v, val in zip(left_vars, sym_e, strict=True)}
      env_l.update({v.uid: val for v, val in zip(right_vars, sym_x, strict=True)})
      res_l = _eval_ir_block_sym(block, env_l, out_exprs)

      env_r = {v.uid: val for v, val in zip(left_vars, sym_x, strict=True)}
      env_r.update({v.uid: val for v, val in zip(right_vars, sym_e, strict=True)})
      res_r = _eval_ir_block_sym(block, env_r, out_exprs)
    except _SymOverflow:
      return None

    all_eqs: list[_PolyEq] = []
    all_rat_ok = True
    for i in range(k):
      if types[i] is Bool:
        if i not in known:
          all_rat_ok = False
        continue
      eqs_l = _extract_rat_poly_eqs_for_field(res_l[i], f"x_{i}", e_var_to_idx)
      eqs_r = _extract_rat_poly_eqs_for_field(res_r[i], f"x_{i}", e_var_to_idx)
      if eqs_l is None or eqs_r is None:
        all_rat_ok = False
      else:
        all_eqs.extend(eqs_l)
        all_eqs.extend(eqs_r)

    if not all_rat_ok:
      return None

    sol_dicts = _solve_poly_eq_system(all_eqs, types)
    for sol in sol_dicts:
      merged_fracs = dict(known_fracs)
      merged_fracs.update(sol)
      cand_list: list[Any] = []
      unconstrained: list[int] = []
      valid = True
      for i, tp in enumerate(types):
        if i in known:
          cand_list.append(known[i])
        elif i in sol:
          cv = _fraction_to_dtype(sol[i], tp)
          if cv is None:
            valid = False
            break
          cand_list.append(cv)
        else:
          cand_list.append(_default_scalar_for_type(tp))
          unconstrained.append(i)
      if not valid:
        continue
      verified = _verify_identity_candidate(
        block,
        left_vars,
        right_vars,
        out_exprs,
        tuple(cand_list),
        test_xs,
        exact_fracs=merged_fracs,
        positive_fields=positive_fields,
        nonneg_fields=nonneg_fields,
      )
      if verified is not None:
        return verified
      # If default values for unconstrained fields failed (rare), try 1/True on small unconstrained subsets
      if unconstrained and len(unconstrained) <= 4:
        alt_choices = [
          ([False, True] if types[i] is Bool else ([0.0, 1.0] if types[i].kind == "f" else [0, 1]))
          for i in unconstrained
        ]
        for combo in itertools.product(*alt_choices):
          trial = list(cand_list)
          for idx_u, val_u in zip(unconstrained, combo, strict=True):
            trial[idx_u] = val_u
          verified = _verify_identity_candidate(
            block,
            left_vars,
            right_vars,
            out_exprs,
            tuple(trial),
            test_xs,
            exact_fracs=merged_fracs,
            positive_fields=positive_fields,
            nonneg_fields=nonneg_fields,
          )
          if verified is not None:
            return verified
    return None

  # 1. Direct full-system symbolic polynomial/rational solve (handles any k, including k > 4!)
  if all(tp is not Bool for tp in types):
    direct = _try_solve_with_known({}, {})
    if direct is not None:
      return direct

  # 2. Control-field-first symbolic solve for guarded / masked / hierarchical combiners (Welford, MaskedMonoid, etc.)
  deps = _field_dependencies(block, left_vars, right_vars, out_exprs)
  ctrl_idxs = [i for i, ds in enumerate(deps) if ds == {i}]
  if ctrl_idxs:
    ctrl_cands: list[list[tuple[Any, Fraction | None]]] = []
    for ci in ctrl_idxs:
      tp = types[ci]
      c_opts: list[tuple[Any, Fraction | None]] = []
      if tp is Bool:
        sym_xi = _BoolExpr("var", (f"x_{ci}",))
        for bval in (False, True):
          be = _BOOL_TRUE if bval else _BOOL_FALSE
          try:
            # Slice only the control field's dependency block
            c_blk = _live_slice_block(block, [out_exprs[ci]])
            rl = _eval_ir_block_sym(c_blk, {left_vars[ci].uid: be, right_vars[ci].uid: sym_xi}, [out_exprs[ci]])
            rr = _eval_ir_block_sym(c_blk, {left_vars[ci].uid: sym_xi, right_vars[ci].uid: be}, [out_exprs[ci]])
            if _sym_equiv_all_worlds(rl, [sym_xi])[0] and _sym_equiv_all_worlds(rr, [sym_xi])[0]:
              c_opts.append((bval, None))
          except _SymOverflow:
            pass
      else:
        c_blk = _live_slice_block(block, [out_exprs[ci]])
        sym_xi = _Rat(_Poly.atom(_SymVar(f"x_{ci}")))
        sym_ei = _Rat(_Poly.atom(_SymVar(f"e_{ci}")))
        try:
          rl = _eval_ir_block_sym(c_blk, {left_vars[ci].uid: sym_ei, right_vars[ci].uid: sym_xi}, [out_exprs[ci]])
          rr = _eval_ir_block_sym(c_blk, {left_vars[ci].uid: sym_xi, right_vars[ci].uid: sym_ei}, [out_exprs[ci]])
          eqs_l = _extract_rat_poly_eqs_for_field(rl[0], f"x_{ci}", {f"e_{ci}": ci})
          eqs_r = _extract_rat_poly_eqs_for_field(rr[0], f"x_{ci}", {f"e_{ci}": ci})
          if eqs_l is not None and eqs_r is not None:
            for sol in _solve_poly_eq_system([*eqs_l, *eqs_r], types):
              if ci in sol:
                cv = _fraction_to_dtype(sol[ci], tp)
                if cv is not None:
                  c_opts.append((cv, sol[ci]))
        except _SymOverflow:
          pass
      if c_opts:
        ctrl_cands.append(c_opts)
      else:
        ctrl_cands = []
        break

    if ctrl_cands and math.prod(len(opts) for opts in ctrl_cands) <= 16:
      for combo in itertools.product(*ctrl_cands):
        known = {ci: val for ci, (val, _) in zip(ctrl_idxs, combo, strict=True)}
        known_fracs = {ci: fr for ci, (_, fr) in zip(ctrl_idxs, combo, strict=True) if fr is not None}
        solved = _try_solve_with_known(known, known_fracs)
        if solved is not None:
          return solved

  # 3. Bounded fallback search over domain units + IR-derived constants (for bitwise / piecewise combiners)
  cand_per_field = [_extract_ir_const_candidates(block, out_exprs, tp) for tp in types]
  total_combos = math.prod(len(c) for c in cand_per_field)
  if total_combos > 128:
    # Shrink per-field lists to minimal units if product would exceed budget
    cand_per_field = [[False, True] if tp is Bool else ([0.0, 1.0] if tp.kind == "f" else [0, 1]) for tp in types]
    if math.prod(len(c) for c in cand_per_field) > 128:
      return None

  for cand in itertools.product(*cand_per_field):
    verified = _verify_identity_candidate(
      block,
      left_vars,
      right_vars,
      out_exprs,
      cand,
      test_xs,
      positive_fields=positive_fields,
      nonneg_fields=nonneg_fields,
    )
    if verified is not None:
      return verified
  return None


def _classify_group_kind(
  leaf_paths: tuple[str, ...],
  left_vars: list[ir.Var],
  deps: list[set[int]],
  sym_ab: list[Any],
  commutative: bool,
  block: list[ir.Stmt],
  out_exprs: list[ir.Expr],
) -> tuple[str, tuple[str, ...], tuple[str, ...], str | None, Exactness, StabilityFacts]:
  """Classify a proven-associative coupled group into its mathematical structure & exactness."""
  all_exprs = [s.value for s in ir.walk_stmts(block) if isinstance(s, ir.Assign)] + list(out_exprs)
  ops_used = {e.op for expr in all_exprs for e in ir.walk_expr(expr) if isinstance(e, ir.Prim)}
  has_float = any(v.type.kind == "f" for v in left_vars)
  has_exp = bool(ops_used & {"exp", "exp2", "log", "log2", "log1p"})
  has_cmp = bool(ops_used & {"lt", "le", "gt", "ge", "eq", "ne", "select"})
  has_div = "div" in ops_used
  div_guarded = has_div and has_cmp

  # Detect canonical logaddexp / logaddexp2 on a single scalar
  canonical_op: str | None = "structured"
  shift_invariant = False
  if len(sym_ab) == 1 and isinstance(sym_ab[0], _LogRat):
    lr = sym_ab[0]
    a_var = _SymVar("a_0")
    b_var = _SymVar("b_0")
    target = _Rat(_make_exp_poly(_Poly.atom(a_var), lr.base) + _make_exp_poly(_Poly.atom(b_var), lr.base))
    if _rat_equal(lr.arg, target):
      canonical_op = "logaddexp" if lr.base == "e" else "logaddexp2"
      shift_invariant = True

  # Control vs payload field split: control fields depend ONLY on themselves
  control_idxs = [i for i, ds in enumerate(deps) if ds == {i}]
  payload_idxs = [i for i in range(len(leaf_paths)) if i not in control_idxs]
  control_paths = tuple(leaf_paths[i] for i in control_idxs)
  payload_paths = tuple(leaf_paths[i] for i in payload_idxs)

  # Identify specialized algebraic structure
  kind = "monoid"
  if control_idxs and payload_idxs:
    if any(left_vars[i].type is Bool for i in control_idxs):
      kind = "masked_monoid"
    elif has_exp:
      kind = "rescaled_monoid"
      shift_invariant = True
    elif has_cmp and not (ops_used & {"add", "mul", "div"}):
      kind = "witnessed_monoid"
    elif not commutative:
      kind = "semidirect"
  elif has_exp and shift_invariant:
    kind = "rescaled_monoid"

  # Determine exactness
  if has_exp:
    exactness = Exactness.FP_RESCALED
  elif has_float:
    if not (ops_used & {"add", "sub", "mul", "div", "pow"}):
      # Pure min/max/select/comparisons over floats -> bit-exact under regrouping!
      exactness = Exactness.EXACT
    else:
      exactness = Exactness.FP_REASSOC
  else:
    exactness = Exactness.EXACT

  stability = StabilityFacts(
    shift_invariant=shift_invariant,
    needs_wide_accumulator=any(v.type is Float32 for v in left_vars) and ("add" in ops_used or has_exp),
    division_guarded=div_guarded,
  )
  return kind, control_paths, payload_paths, canonical_op, exactness, stability


# ---------------------------------------------------------------------------
# Canonical structural combiner IR key & law cache
# ---------------------------------------------------------------------------

_GLOBAL_COMBINER_LAW_CACHE: dict[object, tuple[CoupledGroupLaw, ...]] = {}
_GLOBAL_COMBINER_LAW_CACHE_LOCK = threading.Lock()
_GLOBAL_COMBINER_LAW_CACHE_LIMIT = 4096

# Active (law_cache_dict, stats_dict) bound by AnalysisContext.activate().
_ACTIVE_LAW_CACHE: contextvars.ContextVar[
  tuple[dict[object, tuple[CoupledGroupLaw, ...]], dict[str, int] | None] | None
] = contextvars.ContextVar("parakeet_active_law_cache", default=None)


def _type_canon_key(tp: Any) -> str:
  strong = getattr(tp, "strong", None)
  if strong is not None:
    return strong.name
  return str(tp)


def _combiner_canon_expr(
  e: ir.Expr,
  vmap: dict[int, tuple],
  next_free: list[int],
) -> tuple:
  if isinstance(e, ir.Var):
    slot = vmap.get(e.uid)
    if slot is None:
      slot = ("F", next_free[0], _type_canon_key(e.type))
      next_free[0] += 1
      vmap[e.uid] = slot
    return slot
  if isinstance(e, ir.Const):
    v = e.value
    tname = _type_canon_key(e.type)
    if isinstance(v, bool):
      return ("C", "bool", v, tname)
    if isinstance(v, float):
      if math.isnan(v):
        return ("C", "float", "nan", tname)
      if v == 0.0:
        return ("C", "float", "-0.0" if math.copysign(1.0, v) < 0 else "0.0", tname)
      return ("C", "float", v, tname)
    return ("C", type(v).__name__, v, tname)
  if isinstance(e, ir.Cast):
    return ("Cast", _type_canon_key(e.type), _combiner_canon_expr(e.arg, vmap, next_free))
  if isinstance(e, ir.Prim):
    return ("P", e.op, _type_canon_key(e.type), tuple(_combiner_canon_expr(a, vmap, next_free) for a in e.args))
  if isinstance(e, ir.Load):
    return (
      "Load",
      _type_canon_key(e.type),
      _combiner_canon_expr(e.buf, vmap, next_free),
      _combiner_canon_expr(e.index, vmap, next_free),
    )
  if isinstance(e, ir.RtCall):
    return (
      "Rt",
      e.name,
      e.pure,
      _type_canon_key(e.type),
      tuple(_combiner_canon_expr(a, vmap, next_free) for a in e.args),
    )
  if isinstance(e, ir.Null):
    return ("Null", _type_canon_key(e.type))
  return ("O", type(e).__name__, id(e))


def _combiner_canon_block(
  stmts: list[ir.Stmt],
  vmap: dict[int, tuple],
  next_local: list[int],
  next_free: list[int],
) -> tuple:
  items: list[tuple] = []
  for st in stmts:
    if isinstance(st, ir.Assign):
      rhs = _combiner_canon_expr(st.value, vmap, next_free)
      slot = vmap.get(st.var.uid)
      if slot is None:
        slot = ("T", next_local[0], _type_canon_key(st.var.type))
        next_local[0] += 1
        vmap[st.var.uid] = slot
      items.append(("A", slot, rhs))
    elif isinstance(st, ir.If):
      items.append(
        (
          "I",
          _combiner_canon_expr(st.cond, vmap, next_free),
          _combiner_canon_block(st.then, vmap, next_local, next_free),
          _combiner_canon_block(st.orelse, vmap, next_local, next_free),
        )
      )
    elif isinstance(st, (ir.Comment, ir.ReleaseScope)):
      continue
    else:
      items.append(("X", type(st).__name__))
  return tuple(items)


def combiner_canonical_key(
  block: list[ir.Stmt],
  left_vars: list[ir.Var],
  right_vars: list[ir.Var],
  out_exprs: list[ir.Expr],
) -> tuple:
  """Pure, deterministic, alpha-canonical structural key for a combiner IR.

  Keyed strictly by canonicalized combiner statements, operand/output structure,
  and scalar dtypes — independent of variable UIDs or names — so structurally
  identical `Fold` combiners across passes, blocks, and model layers hit the
  same cache entry in O(1).
  """
  vmap: dict[int, tuple] = {}
  for i, v in enumerate(left_vars):
    vmap[v.uid] = ("L", i, _type_canon_key(v.type))
  for i, v in enumerate(right_vars):
    vmap[v.uid] = ("R", i, _type_canon_key(v.type))
  next_local = [0]
  next_free = [0]
  return (
    tuple(_type_canon_key(v.type) for v in left_vars),
    tuple(_type_canon_key(v.type) for v in right_vars),
    _combiner_canon_block(block, vmap, next_local, next_free),
    tuple(_combiner_canon_expr(e, vmap, next_free) for e in out_exprs),
  )


def fold_canonical_key(fold: ir.Fold) -> tuple:
  """Canonical structural cache key for an `ir.Fold` (including its carries)."""
  left_vars = [fold.a, *(c.a for c in fold.carries)]
  right_vars = [fold.b, *(c.b for c in fold.carries)]
  out_exprs = [fold.combined, *(c.combined for c in fold.carries)]
  return combiner_canonical_key(fold.combine, left_vars, right_vars, out_exprs)


def _project_cached_laws(
  canon_laws: tuple[CoupledGroupLaw, ...],
  paths: tuple[str, ...],
  pointwise_axes: tuple[int, ...],
  core_axes: tuple[int, ...],
) -> tuple[CoupledGroupLaw, ...]:
  path_map = {f"__L{i}__": p for i, p in enumerate(paths)}
  return tuple(
    CoupledGroupLaw(
      leaf_paths=tuple(path_map.get(lp, lp) for lp in law.leaf_paths),
      kind=law.kind,
      associative=law.associative,
      commutative=law.commutative,
      idempotent=law.idempotent,
      identity=law.identity,
      exactness=law.exactness,
      pointwise_axes=pointwise_axes,
      core_axes=core_axes,
      control_paths=tuple(path_map.get(cp, cp) for cp in law.control_paths),
      payload_paths=tuple(path_map.get(pp, pp) for pp in law.payload_paths),
      canonical_op=law.canonical_op,
      proof_method=law.proof_method,
      stability=law.stability,
      reason=law.reason,
      counterexample=law.counterexample,
    )
    for law in canon_laws
  )


def _eval_select_table_at(
  expr: ir.Expr,
  ptr_uid: int,
  val: int,
  defs: dict[int, ir.Expr],
  depth: int = 32,
) -> ir.Expr | int | bool | None:
  """Evaluate a pure select/comparison tree `expr` at integer `ptr_uid = val`."""
  if depth <= 0:
    return None
  if isinstance(expr, ir.Const):
    return expr.value
  if isinstance(expr, ir.Var):
    if expr.uid == ptr_uid:
      return val
    if expr.uid in defs:
      return _eval_select_table_at(defs[expr.uid], ptr_uid, val, defs, depth - 1)
    return expr
  if isinstance(expr, ir.Prim):
    if expr.op == "select" and len(expr.args) == 3:
      c = _eval_select_table_at(expr.args[0], ptr_uid, val, defs, depth - 1)
      if not isinstance(c, bool):
        return None
      return _eval_select_table_at(expr.args[1] if c else expr.args[2], ptr_uid, val, defs, depth - 1)
    if expr.op in ("lt", "le", "gt", "ge", "eq", "ne") and len(expr.args) == 2:
      a = _eval_select_table_at(expr.args[0], ptr_uid, val, defs, depth - 1)
      b = _eval_select_table_at(expr.args[1], ptr_uid, val, defs, depth - 1)
      if (
        not isinstance(a, (int, float)) or not isinstance(b, (int, float)) or isinstance(a, bool) or isinstance(b, bool)
      ):
        return None
      if expr.op == "lt":
        return a < b
      if expr.op == "le":
        return a <= b
      if expr.op == "gt":
        return a > b
      if expr.op == "ge":
        return a >= b
      if expr.op == "eq":
        return a == b
      return a != b
    if expr.op in ("add", "sub") and len(expr.args) == 2:
      a = _eval_select_table_at(expr.args[0], ptr_uid, val, defs, depth - 1)
      b = _eval_select_table_at(expr.args[1], ptr_uid, val, defs, depth - 1)
      if isinstance(a, int) and isinstance(b, int) and not isinstance(a, bool) and not isinstance(b, bool):
        return a + b if expr.op == "add" else a - b
  return None


def _prove_sorted_merge_monoid(
  g_block: list[ir.Stmt],
  g_left: list[ir.Var],
  g_right: list[ir.Var],
  g_outs: list[ir.Expr],
  g_paths: tuple[str, ...],
  pointwise_axes: tuple[int, ...],
  core_axes: tuple[int, ...],
  g_pos: frozenset[int],
) -> CoupledGroupLaw | None:
  """Prove associativity of a K-slot 2-way sorted-merge monoid (e.g. top-k / bottom-k).

  Verifies structurally from the IR that the combiner merges two K-element sorted
  tuples across `n_channels in (1, 2)` channels (values, or values + witnesses)
  by advancing pointers `(pa, pb)` with `pa + pb == t` using the exact same
  pure total-order comparator `P` at every step `0 .. K-1`, AND verifies via
  `_sym_equiv_all_worlds` that the 1-slot combiner `select(P(a, b), a, b)`
  is symbolically associative.
  """
  n_fields = len(g_left)
  if n_fields < 2 or not g_block or any(not isinstance(st, ir.Assign) for st in g_block):
    return None
  defs: dict[int, ir.Expr] = {st.var.uid: st.value for st in g_block if isinstance(st, ir.Assign)}

  def _unwrap_select(ex: ir.Expr) -> tuple[ir.Expr, ir.Expr, ir.Expr] | None:
    cur = ex
    for _ in range(8):
      if isinstance(cur, ir.Var) and cur.uid in defs:
        cur = defs[cur.uid]
      else:
        break
    if isinstance(cur, ir.Prim) and cur.op == "select" and len(cur.args) == 3:
      return cur.args[0], cur.args[1], cur.args[2]
    return None

  def _resolve_stop(ex: ir.Expr, stop_uids: set[int], depth: int = 32) -> ir.Expr:
    if depth <= 0:
      return ex
    if isinstance(ex, ir.Var):
      if ex.uid in stop_uids or ex.uid not in defs:
        return ex
      return _resolve_stop(defs[ex.uid], stop_uids, depth - 1)
    if isinstance(ex, ir.Prim):
      return ir.Prim(ex.op, tuple(_resolve_stop(a, stop_uids, depth - 1) for a in ex.args), ex.type)
    if isinstance(ex, ir.Cast):
      return ir.Cast(_resolve_stop(ex.arg, stop_uids, depth - 1), ex.type)
    return ex

  def _subst_vars(ex: ir.Expr, repl: dict[int, ir.Expr]) -> ir.Expr:
    if isinstance(ex, ir.Var):
      return repl.get(ex.uid, ex)
    if isinstance(ex, ir.Prim):
      return ir.Prim(ex.op, tuple(_subst_vars(a, repl) for a in ex.args), ex.type)
    if isinstance(ex, ir.Cast):
      return ir.Cast(_subst_vars(ex.arg, repl), ex.type)
    return ex

  def _is_int_const(ex: ir.Expr, target: int) -> bool:
    cur = ex
    for _ in range(4):
      if isinstance(cur, ir.Var) and cur.uid in defs:
        cur = defs[cur.uid]
      else:
        break
    return isinstance(cur, ir.Const) and not isinstance(cur.value, bool) and cur.value == target

  def _matches_pa_step(ptr_expr: ir.Expr, prev_pa_uid: int | None, prev_take: ir.Expr) -> int | None:
    """Verify `ptr_expr` is a Var equal to `select(prev_take, prev_pa + 1, prev_pa)` (or 1/0 at t=1)."""
    if not isinstance(ptr_expr, ir.Var) or ptr_expr.uid not in defs:
      return None
    rhs = defs[ptr_expr.uid]
    if isinstance(rhs, ir.Prim) and rhs.op == "select" and len(rhs.args) == 3:
      c, tv, fv = rhs.args
      if not ir.same(c, prev_take):
        return None
      if prev_pa_uid is None:
        if _is_int_const(tv, 1) and _is_int_const(fv, 0):
          return ptr_expr.uid
      else:
        if (
          isinstance(fv, ir.Var)
          and fv.uid == prev_pa_uid
          and isinstance(tv, ir.Prim)
          and tv.op == "add"
          and len(tv.args) == 2
          and (
            (isinstance(tv.args[0], ir.Var) and tv.args[0].uid == prev_pa_uid and _is_int_const(tv.args[1], 1))
            or (isinstance(tv.args[1], ir.Var) and tv.args[1].uid == prev_pa_uid and _is_int_const(tv.args[0], 1))
          )
        ):
          return ptr_expr.uid
    return None

  def _matches_pb_expr(ptr_expr: ir.Expr, pa_uid: int, step_t: int) -> int | None:
    """Verify `ptr_expr` is a Var equal to `step_t - pa`."""
    if not isinstance(ptr_expr, ir.Var) or ptr_expr.uid not in defs:
      return None
    rhs = defs[ptr_expr.uid]
    if (
      isinstance(rhs, ir.Prim)
      and rhs.op == "sub"
      and len(rhs.args) == 2
      and _is_int_const(rhs.args[0], step_t)
      and isinstance(rhs.args[1], ir.Var)
      and rhs.args[1].uid == pa_uid
    ):
      return ptr_expr.uid
    return None

  def _find_table_ptr(ex: ir.Expr, slots: list[ir.Var]) -> ir.Var | None:
    """Find the unique local pointer Var `p` such that `ex(p=idx) == slots[idx]` for all `0 <= idx < len(slots)`."""
    slot_uids = {v.uid for v in slots}
    cands: list[ir.Var] = []
    seen_u: set[int] = set()
    cur = defs[ex.uid] if isinstance(ex, ir.Var) and ex.uid in defs else ex
    for node in ir.walk_expr(cur):
      if isinstance(node, ir.Var) and node.uid not in slot_uids and node.uid not in seen_u:
        seen_u.add(node.uid)
        cands.append(node)
    for cand in cands:
      ok = True
      for idx, slot_v in enumerate(slots):
        ev = _eval_select_table_at(ex, cand.uid, idx, defs)
        if not (isinstance(ev, ir.Var) and ev.uid == slot_v.uid):
          ok = False
          break
      if ok:
        return cand
    return None

  for n_channels in (2, 1):
    if n_fields % n_channels != 0:
      continue
    k = n_fields // n_channels
    if k < 2:
      continue
    ch_left = [g_left[c * k : (c + 1) * k] for c in range(n_channels)]
    ch_right = [g_right[c * k : (c + 1) * k] for c in range(n_channels)]
    ch_out = [g_outs[c * k : (c + 1) * k] for c in range(n_channels)]

    # Verify every step t = 0 .. k-1
    slot0_uids = {ch_left[c][0].uid for c in range(n_channels)} | {ch_right[c][0].uid for c in range(n_channels)}
    take_0_resolved: ir.Expr | None = None
    prev_take_expr: ir.Expr | None = None
    prev_pa_uid: int | None = None
    matched = True

    for t in range(k):
      step_take: ir.Expr | None = None
      a_t: list[ir.Expr] = []
      b_t: list[ir.Expr] = []
      for c in range(n_channels):
        sel = _unwrap_select(ch_out[c][t])
        if sel is None:
          matched = False
          break
        cond, tv, fv = sel
        if step_take is None:
          step_take = cond
        elif not ir.same(step_take, cond):
          matched = False
          break
        a_t.append(tv)
        b_t.append(fv)
      if not matched or step_take is None:
        matched = False
        break

      if t == 0:
        for c in range(n_channels):
          if not (isinstance(a_t[c], ir.Var) and a_t[c].uid == ch_left[c][0].uid):
            matched = False
            break
          if not (isinstance(b_t[c], ir.Var) and b_t[c].uid == ch_right[c][0].uid):
            matched = False
            break
        if not matched:
          break
        take_0_resolved = _resolve_stop(step_take, slot0_uids)
        prev_take_expr = step_take
      else:
        assert prev_take_expr is not None and take_0_resolved is not None
        step_pa_uid: int | None = None
        step_pb_uid: int | None = None
        for c in range(n_channels):
          pa_v = _find_table_ptr(a_t[c], ch_left[c][: t + 1])
          pb_v = _find_table_ptr(b_t[c], ch_right[c][: t + 1])
          if pa_v is None or pb_v is None:
            matched = False
            break
          if step_pa_uid is None:
            step_pa_uid = _matches_pa_step(pa_v, prev_pa_uid, prev_take_expr)
            if step_pa_uid is None:
              matched = False
              break
            step_pb_uid = _matches_pb_expr(pb_v, step_pa_uid, t)
            if step_pb_uid is None:
              matched = False
              break
          elif pa_v.uid != step_pa_uid or pb_v.uid != step_pb_uid:
            matched = False
            break
        if not matched:
          break
        # Verify step_take is alpha-equivalent to take_0_resolved on (a_t, b_t)
        if any(not isinstance(v, ir.Var) for v in a_t + b_t):
          matched = False
          break
        step_stop = {v.uid for v in a_t + b_t if isinstance(v, ir.Var)}
        step_cond_res = _resolve_stop(step_take, step_stop)
        repl: dict[int, ir.Expr] = {}
        for c in range(n_channels):
          assert isinstance(a_t[c], ir.Var) and isinstance(b_t[c], ir.Var)
          repl[a_t[c].uid] = ch_left[c][0]
          repl[b_t[c].uid] = ch_right[c][0]
        if not ir.same(_subst_vars(step_cond_res, repl), take_0_resolved):
          matched = False
          break
        prev_pa_uid = step_pa_uid
        prev_take_expr = step_take

    if not matched or take_0_resolved is None:
      continue

    # Prove associativity (and check commutativity) of the 1-slot comparator symbolically!
    left1 = [ch_left[c][0] for c in range(n_channels)]
    right1 = [ch_right[c][0] for c in range(n_channels)]
    outs1 = [ir.Prim("select", (take_0_resolved, left1[c], right1[c]), left1[c].type) for c in range(n_channels)]
    try:
      sym_a = [
        _BoolExpr("var", (f"a_{c}",)) if v.type is Bool else _Rat(_Poly.atom(_SymVar(f"a_{c}")))
        for c, v in enumerate(left1)
      ]
      sym_b = [
        _BoolExpr("var", (f"b_{c}",)) if v.type is Bool else _Rat(_Poly.atom(_SymVar(f"b_{c}")))
        for c, v in enumerate(left1)
      ]
      sym_c = [
        _BoolExpr("var", (f"c_{c}",)) if v.type is Bool else _Rat(_Poly.atom(_SymVar(f"c_{c}")))
        for c, v in enumerate(left1)
      ]

      def _eval1(xs: list[Any], ys: list[Any]) -> list[Any]:
        env = {v.uid: val for v, val in zip(left1, xs, strict=True)}
        env.update({v.uid: val for v, val in zip(right1, ys, strict=True)})
        return _eval_ir_block_sym([], env, outs1)

      ab1 = _eval1(sym_a, sym_b)
      bc1 = _eval1(sym_b, sym_c)
      lhs1 = _eval1(ab1, sym_c)
      rhs1 = _eval1(sym_a, bc1)
      pos1 = frozenset(f"{p}_{c}" for c in range(n_channels) if (c * k) in g_pos for p in ("a", "b", "c"))
      assoc1, _ = _sym_equiv_all_worlds(lhs1, rhs1, positive_vars=pos1)
      if not assoc1:
        continue
      ba1 = _eval1(sym_b, sym_a)
      pos1_ab = frozenset(f"{p}_{c}" for c in range(n_channels) if (c * k) in g_pos for p in ("a", "b"))
      comm1, _ = _sym_equiv_all_worlds(ab1, ba1, positive_vars=pos1_ab)
      return CoupledGroupLaw(
        leaf_paths=g_paths,
        kind="witnessed_monoid" if n_channels > 1 else "monoid",
        associative=True,
        commutative=comm1,
        idempotent=False,
        exactness=Exactness.EXACT,
        pointwise_axes=pointwise_axes,
        core_axes=core_axes,
        control_paths=tuple(g_paths[:k]) if n_channels > 1 else (),
        payload_paths=tuple(g_paths[k:]) if n_channels > 1 else (),
        proof_method="sorted_merge_monoid",
      )
    except Exception:  # noqa: BLE001
      continue
  return None


def is_associative_fold(
  fold: ir.Fold,
  body: Sequence[ir.Stmt] = (),
  outer_stmts: Sequence[ir.Stmt] = (),
) -> tuple[bool, tuple[CoupledGroupLaw, ...]]:
  """Prove associativity of `fold` strictly via `analyze_combiner_ir`.

  Routes 100% of folds (primitive scalar folds, carried multi-field folds,
  sorted-merge top-k monoids, and arbitrary user-defined combiners) through
  `analyze_combiner_ir` with inferred producer sign domains — never
  consulting a hardcoded operator-name allowlist.
  """
  fields = (fold, *fold.carries)
  combine = list(fold.combine)
  out_exprs = [f.combined for f in fields]
  if not combine and not fold.carries and fold.op and out_exprs[0] is None:
    out_exprs = [ops.prim(fold.op, (fold.a, fold.b), fold.a.type)]
  try:
    pos_f, nn_f = infer_fold_sign_fields([f.value for f in fields], body, [f.init for f in fields], outer_stmts)
    laws = analyze_combiner_ir(
      combine,
      [f.a for f in fields],
      [f.b for f in fields],
      out_exprs,
      positive_fields=pos_f,
      nonneg_fields=nn_f,
    )
  except Exception:  # noqa: BLE001
    return False, ()
  if laws and all(law.associative for law in laws):
    return True, laws
  return False, laws


# ---------------------------------------------------------------------------
# Generalized fold & expression property inference (compositional over IR)
# ---------------------------------------------------------------------------


def _eval_ir_expr_ieee(e: ir.Expr, env: dict[int, Any]) -> Any:
  """Evaluate a scalar IR expression with faithful IEEE-754 / fixed-width integer semantics
  (preserving `+inf`, `-inf`, `nan`, `-0.0`, and integer wraparound)."""
  if isinstance(e, ir.Var):
    return _cast_concrete(env[e.uid], e.type)
  if isinstance(e, ir.Const):
    return _cast_concrete(e.value, e.type)
  if isinstance(e, ir.Cast):
    return _cast_concrete(_eval_ir_expr_ieee(e.arg, env), e.type)
  if isinstance(e, ir.Prim):
    op = e.op
    a = [_eval_ir_expr_ieee(x, env) for x in e.args]
    tp = e.type.strong
    with np.errstate(all="ignore"):
      if op == "select":
        return _cast_concrete(a[1] if bool(a[0]) else a[2], tp)
      if op == "add":
        res = (bool(a[0]) or bool(a[1])) if tp.kind == "b" else (a[0] + a[1])
      elif op == "sub":
        res = a[0] - a[1]
      elif op == "mul":
        res = (bool(a[0]) and bool(a[1])) if tp.kind == "b" else (a[0] * a[1])
      elif op == "div":
        res = float(np.true_divide(np.float64(a[0]), np.float64(a[1])))
      elif op == "floordiv":
        res = 0 if a[1] == 0 else (a[0] // a[1])
      elif op == "mod":
        res = 0 if a[1] == 0 else (a[0] % a[1])
      elif op == "pow":
        if a[0] < 0 and not float(a[1]).is_integer():
          res = math.nan
        elif a[0] == 0 and a[1] < 0:
          res = math.inf
        else:
          try:
            res = float(np.power(np.float64(a[0]), np.float64(a[1]))) if tp.kind == "f" else (a[0] ** a[1])
          except OverflowError:
            res = math.inf
      elif op == "neg":
        res = -a[0]
      elif op == "pos":
        res = +a[0]
      elif op in ("abs", "fabs"):
        res = abs(a[0])
      elif op == "min":
        if tp.kind == "f":
          res = float(np.minimum(np.float64(a[0]), np.float64(a[1])))
        else:
          res = a[0] if a[0] <= a[1] else a[1]
      elif op == "max":
        if tp.kind == "f":
          res = float(np.maximum(np.float64(a[0]), np.float64(a[1])))
        else:
          res = a[0] if a[0] >= a[1] else a[1]
      elif op == "exp":
        res = float(np.exp(np.float64(a[0])))
      elif op == "exp2":
        res = float(np.exp2(np.float64(a[0])))
      elif op == "expm1":
        res = float(np.expm1(np.float64(a[0])))
      elif op == "log":
        res = float(np.log(np.float64(a[0])))
      elif op == "log2":
        res = float(np.log2(np.float64(a[0])))
      elif op == "log1p":
        res = float(np.log1p(np.float64(a[0])))
      elif op == "sqrt":
        res = float(np.sqrt(np.float64(a[0])))
      elif op == "tanh":
        res = float(np.tanh(np.float64(a[0])))
      elif op in ("atan", "arctan"):
        res = float(np.arctan(np.float64(a[0])))
      elif op == "hypot":
        res = float(np.hypot(np.float64(a[0]), np.float64(a[1])))
      elif op == "logaddexp":
        res = float(np.logaddexp(np.float64(a[0]), np.float64(a[1])))
      elif op == "lt":
        return bool(a[0] < a[1])
      elif op == "le":
        return bool(a[0] <= a[1])
      elif op == "gt":
        return bool(a[0] > a[1])
      elif op == "ge":
        return bool(a[0] >= a[1])
      elif op == "eq":
        return bool(a[0] == a[1])
      elif op == "ne":
        return bool(a[0] != a[1])
      elif op == "and":
        return bool(a[0]) and bool(a[1])
      elif op == "or":
        return bool(a[0]) or bool(a[1])
      elif op == "xor":
        return bool(a[0]) != bool(a[1])
      elif op == "not":
        return not bool(a[0])
      elif op == "bitand":
        res = int(a[0]) & int(a[1])
      elif op == "bitor":
        res = int(a[0]) | int(a[1])
      elif op == "bitxor":
        res = int(a[0]) ^ int(a[1])
      elif op in ("bitnot", "invert"):
        res = ~int(a[0])
      elif op == "isnan":
        return bool(math.isnan(float(a[0])))
      elif op == "isinf":
        return bool(math.isinf(float(a[0])))
      elif op == "isfinite":
        return bool(math.isfinite(float(a[0])))
      else:
        raise ValueError(f"unsupported IEEE concrete op {op}")
    return _cast_concrete(res, tp)
  raise ValueError(f"unsupported IEEE concrete expr {e}")


def _eval_ir_block_ieee(
  block: list[ir.Stmt],
  env: dict[int, Any],
  out_exprs: list[ir.Expr],
) -> list[Any]:
  state = dict(env)

  def _run(stmts: list[ir.Stmt]) -> None:
    for st in stmts:
      if isinstance(st, ir.Assign):
        state[st.var.uid] = _eval_ir_expr_ieee(st.value, state)
      elif isinstance(st, ir.If):
        if bool(_eval_ir_expr_ieee(st.cond, state)):
          _run(st.then)
        else:
          _run(st.orelse)
      elif isinstance(st, (ir.Comment, ir.Check)):
        continue
      else:
        raise ValueError(f"unsupported IEEE stmt {type(st).__name__}")

  _run(block)
  return [_eval_ir_expr_ieee(e, state) for e in out_exprs]


def _ieee_scalar_equal(a: Any, b: Any, *, check_signed_zero: bool = False) -> bool:
  if isinstance(a, bool) or isinstance(b, bool):
    return bool(a) is bool(b)
  if isinstance(a, int) and isinstance(b, int):
    return a == b
  fa, fb = float(a), float(b)
  if math.isnan(fa) or math.isnan(fb):
    return False
  if fa != fb:
    return False
  if check_signed_zero and fa == 0.0:
    return math.copysign(1.0, fa) == math.copysign(1.0, fb)
  return True


def _absorbing_probes_for_type(tp: ScalarType) -> tuple[list[Any], list[tuple[str, Any]]]:
  """Return `(core_probes, special_edge_probes)` for verifying absorbing candidates."""
  tp = tp.strong
  if tp.kind == "b":
    return [False, True], []
  if tp.kind == "u":
    lo, hi = _int_bounds(tp)
    return [0, 1, 2, 7, min(13, hi), hi], []
  if tp.kind == "i":
    lo, hi = _int_bounds(tp)
    return [0, 1, -1, 2, -2, 7, -13, lo, hi], []
  return (
    [0.0, 1.0, -1.0, 2.5, -3.25, 0.25, -0.5, 100.0, -100.0],
    [
      ("signed-zero", -0.0),
      ("inf-cancellation", float("inf")),
      ("inf-cancellation", float("-inf")),
      ("nan-propagation", float("nan")),
    ],
  )


def _verify_absorbing_candidate(
  block: list[ir.Stmt],
  left_vars: list[ir.Var],
  right_vars: list[ir.Var],
  out_exprs: list[ir.Expr],
  cand: tuple[Any, ...],
  *,
  fast_math: bool = False,
  positive_fields: frozenset[int] = frozenset(),
  nonneg_fields: frozenset[int] = frozenset(),
) -> ElementProof | None:
  """Verify `F(cand, x) == cand` and `F(x, cand) == cand` symbolically and concretely."""
  k = len(left_vars)
  types = [v.type.strong for v in left_vars]
  all_finite = all(not (isinstance(v, float) and not math.isfinite(v)) for v in cand)
  all_int_or_bool = all(tp.kind in ("i", "u", "b") for tp in types)

  # 1. Concrete verification over core domain probes
  per_field_core: list[list[Any]] = []
  per_field_special: list[list[tuple[str, Any]]] = []
  for i, tp in enumerate(types):
    core_p, spec_p = _absorbing_probes_for_type(tp)
    if i in positive_fields:
      core_p = [v for v in core_p if not isinstance(v, bool) and v > 0]
      spec_p = [(tag, v) for tag, v in spec_p if math.isnan(v) or v > 0]
    elif i in nonneg_fields:
      core_p = [v for v in core_p if not isinstance(v, bool) and v >= 0]
      spec_p = [(tag, v) for tag, v in spec_p if math.isnan(v) or v >= 0]
    per_field_core.append(core_p)
    per_field_special.append(spec_p)

  max_core = max((len(p) for p in per_field_core), default=0)
  for idx in range(max_core):
    x = [per_field_core[i][idx % len(per_field_core[i])] for i in range(k)]
    try:
      env_l = {lv.uid: cv for lv, cv in zip(left_vars, cand, strict=True)}
      env_l.update({rv.uid: xv for rv, xv in zip(right_vars, x, strict=True)})
      lhs = _eval_ir_block_ieee(block, env_l, out_exprs)

      env_r = {lv.uid: xv for lv, xv in zip(left_vars, x, strict=True)}
      env_r.update({rv.uid: cv for rv, cv in zip(right_vars, cand, strict=True)})
      rhs = _eval_ir_block_ieee(block, env_r, out_exprs)
    except Exception:  # noqa: BLE001
      return None
    if not all(_ieee_scalar_equal(a, c) and _ieee_scalar_equal(b, c) for a, b, c in zip(lhs, rhs, cand, strict=True)):
      return None

  # 2. Symbolic proof over the full domain (when all candidate entries are finite)
  sym_proven = False
  used_modular_ring = False
  if all_finite:
    try:
      sym_x = [_sym_var_for_type(f"x_{i}", tp) for i, tp in enumerate(types)]
      sym_z = [_sym_const_for_type(cv, tp) for cv, tp in zip(cand, types, strict=True)]
      env_l = {lv.uid: zv for lv, zv in zip(left_vars, sym_z, strict=True)}
      env_l.update({rv.uid: xv for rv, xv in zip(right_vars, sym_x, strict=True)})
      env_r = {lv.uid: xv for lv, xv in zip(left_vars, sym_x, strict=True)}
      env_r.update({rv.uid: zv for rv, zv in zip(right_vars, sym_z, strict=True)})
      lhs_s = _eval_ir_block_sym(block, env_l, out_exprs, exact_float_consts=True)
      rhs_s = _eval_ir_block_sym(block, env_r, out_exprs, exact_float_consts=True)
      pos_vars = frozenset(f"x_{i}" for i in positive_fields)
      ok_l, _ = _sym_equiv_all_worlds(lhs_s, sym_z, positive_vars=pos_vars)
      ok_r, _ = _sym_equiv_all_worlds(rhs_s, sym_z, positive_vars=pos_vars)
      sym_proven = ok_l and ok_r
      if sym_proven and all(tp.kind in ("i", "u") for tp in types):
        min_bits = min(tp.bits for tp in types)
        used_modular_ring = _block_is_modular_int_ring(block, out_exprs, min_bits)
    except _SymOverflow:
      sym_proven = False

  # 3. For non-finite float candidates (+/-inf), verify all finite probes + check edge caveats
  caveats: list[str] = []
  has_float = any(tp.kind == "f" for tp in types)
  if has_float:
    # Probe IEEE special edges (-0.0, +inf, -inf, nan) and large cancellation floats
    for i in range(k):
      if types[i].kind != "f":
        continue
      for tag, sval in per_field_special[i]:
        x = [per_field_core[j][0] for j in range(k)]
        x[i] = sval
        try:
          env_l = {lv.uid: cv for lv, cv in zip(left_vars, cand, strict=True)}
          env_l.update({rv.uid: xv for rv, xv in zip(right_vars, x, strict=True)})
          lhs = _eval_ir_block_ieee(block, env_l, out_exprs)
          env_r = {lv.uid: xv for lv, xv in zip(left_vars, x, strict=True)}
          env_r.update({rv.uid: cv for rv, cv in zip(right_vars, cand, strict=True)})
          rhs = _eval_ir_block_ieee(block, env_r, out_exprs)
          strict_sz = tag == "signed-zero"
          if not all(
            _ieee_scalar_equal(a, c, check_signed_zero=strict_sz)
            and _ieee_scalar_equal(b, c, check_signed_zero=strict_sz)
            for a, b, c in zip(lhs, rhs, cand, strict=True)
          ):
            if tag not in caveats:
              caveats.append(tag)
        except Exception:  # noqa: BLE001
          if tag not in caveats:
            caveats.append(tag)
      # Probe large magnitude float cancellation (e.g. (-1 + 1e20) - 1e20 != -1)
      if all_finite:
        x_big = [per_field_core[j][0] for j in range(k)]
        x_big[i] = 1e20
        try:
          env_l = {lv.uid: cv for lv, cv in zip(left_vars, cand, strict=True)}
          env_l.update({rv.uid: xv for rv, xv in zip(right_vars, x_big, strict=True)})
          lhs = _eval_ir_block_ieee(block, env_l, out_exprs)
          if not all(_ieee_scalar_equal(a, c) for a, c in zip(lhs, cand, strict=True)):
            if "float-rounding-order" not in caveats:
              caveats.append("float-rounding-order")
        except Exception:  # noqa: BLE001
          if "float-rounding-order" not in caveats:
            caveats.append("float-rounding-order")

  # Require symbolic proof for finite candidates on non-bool domains (so we never falsely accept
  # an absorbing element from concrete probes alone).
  all_bool = all(tp.kind == "b" for tp in types)
  if all_finite and not all_bool and not sym_proven:
    return None

  val_out: Any = cand[0] if k == 1 else cand
  if all_int_or_bool:
    int_cavs: list[str] = []
    if used_modular_ring and _collect_block_ops(block, out_exprs) & {"add", "sub", "mul", "neg"}:
      int_cavs.append("modular-wraparound")
    return ElementProof(
      value=val_out,
      exactness="exact",
      caveats=tuple(int_cavs),
      method="symbolic_absorbing" if sym_proven else "exhaustive_bool",
    )

  ex = "exact" if not caveats else ("fast_math" if fast_math else "float_approx")
  return ElementProof(
    value=val_out,
    exactness=ex,
    caveats=tuple(caveats),
    method="symbolic_absorbing" if sym_proven else "boundary_absorbing",
  )


def infer_combiner_absorbing(
  block: list[ir.Stmt],
  left_vars: list[ir.Var],
  right_vars: list[ir.Var],
  out_exprs: list[ir.Expr],
  *,
  canonical_op: str | None = None,
  fast_math: bool = False,
  positive_fields: frozenset[int] = frozenset(),
  nonneg_fields: frozenset[int] = frozenset(),
) -> ElementProof | None:
  """Infer a proven two-sided absorbing element `z` with `F(z, x) == z == F(x, z)`.

  Uses `PRIMITIVE_AXIOMS` directly for single primitive combiners (so IEEE float `mul`
  correctly reports `None` while integer `mul` reports `0 (exact)`), and solves
  symbolically + verifies rigorously for arbitrary user-defined combiners (e.g. `-1` for
  `a + b + a * b`, `+inf` for `logaddexp`).
  """
  k = len(left_vars)
  if k == 0:
    return None
  types = [v.type.strong for v in left_vars]

  # 1. Single primitive op: defer directly to PRIMITIVE_AXIOMS (authoritative IEEE/int semantics)
  if k == 1:
    prim_op, _ = _classify_single_primitive(block, left_vars[0], right_vars[0], out_exprs[0])
    if prim_op is not None:
      ax = lookup_primitive_axiom(prim_op, types[0], fast_math=fast_math)
      return ax.absorbing if ax is not None else None
    if canonical_op in ("logaddexp", "logaddexp2"):
      ax = lookup_primitive_axiom("logaddexp", types[0], fast_math=fast_math)
      return ax.absorbing if ax is not None else None

  # 2. Symbolic polynomial solver: solve F(z, x) - z == 0 and F(x, z) - z == 0 identically in x
  candidates: list[tuple[Any, ...]] = []
  try:
    sym_z = [_sym_var_for_type(f"e_{i}", tp) for i, tp in enumerate(types)]
    sym_x = [_sym_var_for_type(f"x_{i}", tp) for i, tp in enumerate(types)]
    env_l = {lv.uid: zv for lv, zv in zip(left_vars, sym_z, strict=True)}
    env_l.update({rv.uid: xv for rv, xv in zip(right_vars, sym_x, strict=True)})
    env_r = {lv.uid: xv for lv, xv in zip(left_vars, sym_x, strict=True)}
    env_r.update({rv.uid: zv for rv, zv in zip(right_vars, sym_z, strict=True)})
    lhs_s = _eval_ir_block_sym(block, env_l, out_exprs, exact_float_consts=True)
    rhs_s = _eval_ir_block_sym(block, env_r, out_exprs, exact_float_consts=True)

    e_names = {f"e_{i}": i for i in range(k)}
    eqs: list[_PolyEq] = []
    ok_poly = True
    for i in range(k):
      if types[i].kind == "b":
        ok_poly = False
        break
      for side in (lhs_s[i], rhs_s[i]):
        if not isinstance(side, _Rat):
          ok_poly = False
          break
        feqs = _extract_rat_poly_eqs_for_field(side, f"e_{i}", e_names)
        if feqs is None:
          ok_poly = False
          break
        eqs.extend(feqs)
      if not ok_poly:
        break
    if ok_poly and eqs:
      sols = _solve_poly_eq_system(eqs, k)
      for sol in sols:
        if len(sol) == k:
          converted = [_fraction_to_dtype(sol[i], types[i]) for i in range(k)]
          if all(c is not None for c in converted):
            candidates.append(tuple(converted))
  except _SymOverflow:
    pass

  # 3. Single-field boundary & discrete candidates (for piecewise extrema / logaddexp / bool / bitwise)
  if k == 1:
    tp0 = types[0]
    if tp0.kind == "b":
      candidates.extend([(False,), (True,)])
    elif tp0.kind == "f":
      candidates.extend([(float("inf"),), (float("-inf"),)])
    elif tp0.kind in ("i", "u"):
      lo, hi = _int_bounds(tp0)
      candidates.extend([(0,), (lo,), (hi,), (_all_ones(tp0),)])

  # Deduplicate candidates while preserving order
  seen: set[tuple[Any, ...]] = set()
  uniq: list[tuple[Any, ...]] = []
  for c in candidates:
    key = tuple((type(v).__name__, repr(v)) for v in c)
    if key not in seen:
      seen.add(key)
      uniq.append(c)

  for cand in uniq:
    proof = _verify_absorbing_candidate(
      block,
      left_vars,
      right_vars,
      out_exprs,
      cand,
      fast_math=fast_math,
      positive_fields=positive_fields,
      nonneg_fields=nonneg_fields,
    )
    if proof is not None:
      return proof
  return None


def _classify_monoid_kind(
  associative: bool,
  commutative: bool,
  idempotent: bool,
  has_identity: bool,
) -> str:
  if not associative:
    return "non_associative"
  if commutative and idempotent:
    return "semilattice"
  if commutative and has_identity:
    return "commutative_monoid"
  if has_identity:
    return "monoid"
  if commutative:
    return "commutative_semigroup"
  return "semigroup"


def _qualify_combiner_summary(
  block: list[ir.Stmt],
  left_vars: list[ir.Var],
  right_vars: list[ir.Var],
  out_exprs: list[ir.Expr],
  laws: tuple[CoupledGroupLaw, ...],
  *,
  fast_math: bool = False,
  positive_fields: frozenset[int] = frozenset(),
  nonneg_fields: frozenset[int] = frozenset(),
) -> FoldAlgebraicSummary:
  """Upgrade raw `CoupledGroupLaw` results into a qualified `FoldAlgebraicSummary`."""
  k = len(left_vars)
  is_multi = k > 1

  # Fast authoritative path: single primitive combiner
  if k == 1:
    prim_op, _ = _classify_single_primitive(block, left_vars[0], right_vars[0], out_exprs[0])
    if prim_op is not None:
      ax = lookup_primitive_axiom(prim_op, left_vars[0].type, fast_math=fast_math)
      if ax is not None:
        mk = _classify_monoid_kind(
          ax.associative.holds,
          ax.commutative.holds,
          ax.idempotent.holds,
          ax.identity is not None,
        )
        return FoldAlgebraicSummary(
          associative=ax.associative,
          commutative=ax.commutative,
          idempotent=ax.idempotent,
          identity=ax.identity,
          absorbing=ax.absorbing,
          monoid_kind=mk,
          laws=laws,
          counterexample=None,
          canonical_op=prim_op,
          is_multi_field=False,
        )

  if not laws:
    return FoldAlgebraicSummary(
      associative=PropertyProof(False, "unknown", (), "unproven"),
      commutative=PropertyProof(False, "unknown", (), "unproven"),
      idempotent=PropertyProof(False, "unknown", (), "unproven"),
      monoid_kind="non_associative",
      laws=laws,
      is_multi_field=is_multi,
    )

  ce = next((law.counterexample for law in laws if law.counterexample is not None), None)
  all_assoc = all(law.associative for law in laws)
  all_comm = all_assoc and all(law.commutative for law in laws)
  all_idem = all_assoc and all(law.idempotent for law in laws)
  has_float = any(v.type.strong.kind == "f" for v in left_vars)
  used_ops = _collect_block_ops(block, out_exprs)

  if not all_assoc:
    # Even when non-associative, check concrete/symbolic commutativity (e.g. a + b - 2*a*b vs a - b)
    comm_holds = False
    if ce is None:
      comm_ex = "unknown"
    else:
      comm_ex = "exact"
    return FoldAlgebraicSummary(
      associative=PropertyProof(
        False,
        "exact" if ce is not None else "unknown",
        (),
        laws[0].proof_method or "unproven",
        laws[0].reason or "",
      ),
      commutative=PropertyProof(comm_holds, comm_ex, (), "combiner_analysis"),
      idempotent=PropertyProof(False, "exact" if ce is not None else "unknown", (), "combiner_analysis"),
      identity=None,
      absorbing=None,
      monoid_kind="non_associative",
      laws=laws,
      counterexample=ce,
      canonical_op=laws[0].canonical_op if len(laws) == 1 else None,
      is_multi_field=is_multi,
    )

  # Aggregate exactness & caveats from the operations appearing inside the combiner
  assoc_cavs: list[str] = []
  comm_cavs: list[str] = []
  idem_cavs: list[str] = []
  if has_float:
    if used_ops & {"add", "sub", "mul", "div", "exp", "exp2", "log", "log2", "log1p", "expm1", "hypot", "logaddexp"}:
      assoc_cavs.extend(("float-rounding-order", "nan-propagation"))
      if used_ops & {"add", "sub", "mul", "div"}:
        comm_cavs.append("nan-payload")
    elif used_ops & {"min", "max", "lt", "le", "gt", "ge", "select"}:
      assoc_cavs.extend(("nan-propagation", "signed-zero"))
      comm_cavs.extend(("nan-propagation", "signed-zero"))
  elif used_ops & {"add", "sub", "mul", "neg"}:
    assoc_cavs.append("modular-wraparound")

  joined_ex = Exactness.join(*(law.exactness for law in laws))
  assoc_ex = _exactness_from_enum(joined_ex, fast_math=fast_math)
  comm_ex = "exact" if (all_comm and not has_float) else (assoc_ex if all_comm else "exact")
  if all_comm and has_float and not (used_ops & {"div", "exp", "exp2", "log", "log2", "log1p"}):
    # Pure symmetric polynomial/order expressions on float commute up to NaN payload / rounding
    comm_ex = "exact" if not (used_ops & {"add", "sub", "mul"}) else ("fast_math" if fast_math else "float_approx")
  idem_ex = "exact" if (all_idem and not has_float) else (assoc_ex if all_idem else "exact")

  # Qualified identity
  ident_proof: ElementProof | None = None
  if all(law.identity is not None for law in laws):
    flat_id: list[Any] = []
    for law in laws:
      assert law.identity is not None
      flat_id.extend(law.identity)
    id_val: Any = flat_id[0] if len(flat_id) == 1 else tuple(flat_id)
    id_cavs: list[str] = []
    if has_float:
      if any(isinstance(v, float) and not math.isfinite(v) for v in flat_id):
        id_cavs.append("nan-propagation")
      elif any(isinstance(v, float) and v == 0.0 for v in flat_id) and (used_ops & {"add", "sub"}):
        id_cavs.append("signed-zero")
      if used_ops & {"exp", "exp2", "log", "log2", "log1p", "div"}:
        id_cavs.append("nan-propagation")
    id_ex = "exact" if not id_cavs else ("fast_math" if fast_math else "float_approx")
    ident_proof = ElementProof(
      value=id_val,
      exactness=id_ex,
      caveats=_merge_caveats(id_cavs),
      method="symbolic_identity",
    )

  # Qualified absorbing element
  can_op = laws[0].canonical_op if len(laws) == 1 else None
  absorb_proof = infer_combiner_absorbing(
    block,
    left_vars,
    right_vars,
    out_exprs,
    canonical_op=can_op,
    fast_math=fast_math,
    positive_fields=positive_fields,
    nonneg_fields=nonneg_fields,
  )

  mk = _classify_monoid_kind(all_assoc, all_comm, all_idem, ident_proof is not None)
  return FoldAlgebraicSummary(
    associative=PropertyProof(True, assoc_ex, _merge_caveats(assoc_cavs), laws[0].proof_method),
    commutative=PropertyProof(all_comm, comm_ex, _merge_caveats(comm_cavs) if all_comm else (), laws[0].proof_method),
    idempotent=PropertyProof(all_idem, idem_ex, _merge_caveats(idem_cavs) if all_idem else (), laws[0].proof_method),
    identity=ident_proof,
    absorbing=absorb_proof,
    monoid_kind=mk,
    laws=laws,
    counterexample=None,
    canonical_op=can_op,
    is_multi_field=is_multi,
  )


def _fold_combiner_parts(fold: ir.Fold) -> tuple[list[ir.Stmt], list[ir.Var], list[ir.Var], list[ir.Expr]]:
  fields = (fold, *fold.carries)
  combine = list(fold.combine)
  left_vars = [f.a for f in fields]
  right_vars = [f.b for f in fields]
  out_exprs = [f.combined for f in fields]
  if not combine and not fold.carries and fold.op and out_exprs[0] is None:
    out_exprs = [ops.prim(fold.op, (fold.a, fold.b), fold.a.type)]
  return combine, left_vars, right_vars, out_exprs


def analyze_fold_properties(
  fold: ir.Fold,
  body: Sequence[ir.Stmt] = (),
  *,
  fast_math: bool = False,
) -> FoldAlgebraicSummary:
  """Compositional algebraic property analysis for any `Fold`.

  Derives associativity, commutativity, idempotence, identity, absorbing element,
  exactness, and caveats strictly from `PRIMITIVE_AXIOMS` and general IR analysis.
  """
  combine, left_vars, right_vars, out_exprs = _fold_combiner_parts(fold)
  fields = (fold, *fold.carries)
  try:
    pos_f, nn_f = infer_fold_sign_fields([f.value for f in fields], body, [f.init for f in fields])
    laws = analyze_combiner_ir(
      combine,
      left_vars,
      right_vars,
      out_exprs,
      positive_fields=pos_f,
      nonneg_fields=nn_f,
    )
  except Exception:  # noqa: BLE001
    return FoldAlgebraicSummary(
      associative=PropertyProof(False, "unknown", (), "error"),
      commutative=PropertyProof(False, "unknown", (), "error"),
      idempotent=PropertyProof(False, "unknown", (), "error"),
      monoid_kind="non_associative",
      is_multi_field=bool(fold.carries),
    )
  return _qualify_combiner_summary(
    combine,
    left_vars,
    right_vars,
    out_exprs,
    laws,
    fast_math=fast_math,
    positive_fields=pos_f,
    nonneg_fields=nn_f,
  )


def is_commutative_fold(fold: ir.Fold, body: Sequence[ir.Stmt] = ()) -> bool:
  """Return True iff `fold` is proven associative and commutative by general IR analysis."""
  ok, laws = is_associative_fold(fold, body)
  return ok and all(law.commutative for law in laws)


def is_idempotent_fold(fold: ir.Fold, body: Sequence[ir.Stmt] = ()) -> bool:
  """Return True iff `fold` is proven associative and idempotent by general IR analysis."""
  ok, laws = is_associative_fold(fold, body)
  return ok and all(law.idempotent for law in laws)


def infer_fold_identity(
  fold: ir.Fold,
  body: Sequence[ir.Stmt] = (),
  *,
  fast_math: bool = False,
) -> ElementProof | None:
  """Infer a qualified two-sided identity element for `fold`."""
  return analyze_fold_properties(fold, body, fast_math=fast_math).identity


def infer_fold_absorbing(
  fold: ir.Fold,
  body: Sequence[ir.Stmt] = (),
  *,
  fast_math: bool = False,
) -> ElementProof | None:
  """Infer a qualified two-sided absorbing element for `fold`."""
  return analyze_fold_properties(fold, body, fast_math=fast_math).absorbing


# ---------------------------------------------------------------------------
# Compositional monotonicity & qualified sign inference over scalar IR
# ---------------------------------------------------------------------------


def _flip_mono(direction: str) -> str:
  if direction == "nondecreasing":
    return "nonincreasing"
  if direction == "nonincreasing":
    return "nondecreasing"
  return direction


def _join_mono(d1: str, d2: str) -> str:
  if d1 == "unknown" or d2 == "unknown":
    return "unknown"
  if d1 == "constant":
    return d2
  if d2 == "constant":
    return d1
  return d1 if d1 == d2 else "unknown"


def _compose_mono(outer: str, inner: str) -> str:
  if outer == "constant" or inner == "constant":
    return "constant"
  if outer == "unknown" or inner == "unknown":
    return "unknown"
  if outer == "nondecreasing":
    return inner
  if outer == "nonincreasing":
    return _flip_mono(inner)
  return "unknown"


def _const_numeric_sign(expr: ir.Expr, var_signs: dict[int, str], body_defs: dict[int, ir.Expr]) -> str | None:
  """Return `"zero" | "pos" | "nonneg" | "neg" | "nonpos" | None` for a scalar expression."""
  cur = expr
  seen: set[int] = set()
  while isinstance(cur, ir.Var) and cur.uid in body_defs and cur.uid not in seen:
    seen.add(cur.uid)
    cur = body_defs[cur.uid]
  if isinstance(cur, ir.Const) and not isinstance(cur.value, bool):
    v = cur.value
    if isinstance(v, float) and math.isnan(v):
      return None
    if v == 0:
      return "zero"
    return "pos" if v > 0 else "neg"
  if isinstance(cur, ir.Prim) and cur.op == "neg" and len(cur.args) == 1:
    inner = _const_numeric_sign(cur.args[0], var_signs, body_defs)
    if inner == "pos":
      return "neg"
    if inner == "neg":
      return "pos"
    if inner == "nonneg":
      return "nonpos"
    if inner == "nonpos":
      return "nonneg"
    return inner
  s = infer_expr_sign(cur, var_signs)
  return s


def infer_expr_monotonicity(
  expr: ir.Expr,
  var_uid: int,
  var_signs: dict[int, str] | None = None,
  *,
  body_defs: dict[int, ir.Expr] | None = None,
  const_var_uids: Iterable[int] | None = None,
) -> PropertyProof:
  """Compositionally infer monotonicity of pure scalar IR `expr` with respect to `var_uid`.

  Returns a `PropertyProof` whose `detail` is one of
  `"constant"`, `"nondecreasing"`, `"nonincreasing"`, or `"unknown"`
  (with `holds=True` whenever proven constant/nondecreasing/nonincreasing),
  explicitly tracking `nan-propagation`, `modular-wraparound`,
  `signed-int-min-overflow`, and `domain-restriction` caveats.

  An unresolved `Var` whose `uid != var_uid` is
  only treated as `"constant"` with respect to `var_uid` when explicitly
  certified invariant via `const_var_uids` (e.g. a distinct function
  parameter). Any other unresolved local variable yields `"unknown"`.
  """
  vsigns = dict(var_signs or {})
  defs = dict(body_defs or {})
  invariant_uids = frozenset(const_var_uids) if const_var_uids is not None else frozenset()

  def _analyze(e: ir.Expr, seen: frozenset[int]) -> tuple[str, str, tuple[str, ...]]:
    if isinstance(e, ir.Const):
      return "constant", "exact", ()
    if isinstance(e, ir.Var):
      if e.uid in defs:
        if e.uid in seen:
          return "unknown", "unknown", ()
        return _analyze(defs[e.uid], seen | {e.uid})
      if e.uid == var_uid:
        return "nondecreasing", "exact", ()
      if e.uid in invariant_uids:
        return "constant", "exact", ()
      return "unknown", "unknown", ()
    if isinstance(e, ir.Cast):
      d, ex, cavs = _analyze(e.arg, seen)
      if d in ("constant", "unknown"):
        return d, ex, cavs
      src, dst = e.arg.type.strong, e.type.strong
      if src is dst or _is_lossless_sym_cast(src, dst):
        return d, ex, cavs
      if src.kind == "f" and dst.kind == "f":
        return d, _join_exactness(ex, "conditional"), _merge_caveats(cavs, ("float-rounding-order",))
      if src.kind == "b" and dst.kind in ("i", "u", "f"):
        return d, ex, cavs
      return "unknown", "unknown", _merge_caveats(cavs, ("narrowing-cast",))
    if isinstance(e, ir.Prim):
      op = e.op
      tp = e.type.strong
      ax = lookup_primitive_axiom(op, tp)
      sub = [_analyze(a, seen) for a in e.args]
      if all(d == "constant" for d, _, _ in sub):
        return "constant", "exact", ()

      # Unary primitives
      if len(e.args) == 1:
        d0, ex0, cav0 = sub[0]
        if op in ("abs", "fabs"):
          s0 = _const_numeric_sign(e.args[0], vsigns, defs)
          cav_extra = (
            ("nan-propagation",) if tp.kind == "f" else (("signed-int-min-overflow",) if tp.kind == "i" else ())
          )
          if s0 in ("pos", "nonneg"):
            return d0, _join_exactness(ex0, "conditional" if cav_extra else "exact"), _merge_caveats(cav0, cav_extra)
          if s0 in ("neg", "nonpos"):
            return (
              _flip_mono(d0),
              _join_exactness(ex0, "conditional" if cav_extra else "exact"),
              _merge_caveats(cav0, cav_extra),
            )
          return "unknown", "unknown", _merge_caveats(cav0, cav_extra)
        if ax is not None and len(ax.monotonicity) == 1:
          out_d = _compose_mono(ax.monotonicity[0], d0)
          if out_d == "unknown":
            return "unknown", "unknown", _merge_caveats(cav0, ax.monotonicity_caveats)
          return (
            out_d,
            _join_exactness(ex0, ax.monotonicity_exactness),
            _merge_caveats(cav0, ax.monotonicity_caveats),
          )
        return "unknown", "unknown", cav0

      # Binary primitives
      if len(e.args) == 2:
        (d0, ex0, cav0), (d1, ex1, cav1) = sub[0], sub[1]
        if op == "mul":
          cav_extra = (
            ("modular-wraparound",) if tp.kind in ("i", "u") else (("nan-propagation",) if tp.kind == "f" else ())
          )
          if d0 == "constant":
            s0 = _const_numeric_sign(e.args[0], vsigns, defs)
            if s0 == "zero" and tp.kind in ("i", "u", "b"):
              return "constant", "exact", ()
            if s0 in ("pos", "nonneg"):
              return d1, _join_exactness(ex1, "conditional" if cav_extra else "exact"), _merge_caveats(cav1, cav_extra)
            if s0 in ("neg", "nonpos"):
              return (
                _flip_mono(d1),
                _join_exactness(ex1, "conditional" if cav_extra else "exact"),
                _merge_caveats(cav1, cav_extra),
              )
            return "unknown", "unknown", _merge_caveats(cav0, cav1, cav_extra)
          if d1 == "constant":
            s1 = _const_numeric_sign(e.args[1], vsigns, defs)
            if s1 == "zero" and tp.kind in ("i", "u", "b"):
              return "constant", "exact", ()
            if s1 in ("pos", "nonneg"):
              return d0, _join_exactness(ex0, "conditional" if cav_extra else "exact"), _merge_caveats(cav0, cav_extra)
            if s1 in ("neg", "nonpos"):
              return (
                _flip_mono(d0),
                _join_exactness(ex0, "conditional" if cav_extra else "exact"),
                _merge_caveats(cav0, cav_extra),
              )
            return "unknown", "unknown", _merge_caveats(cav0, cav1, cav_extra)
          # Both operands depend on var_uid: monotonic if both are nonneg and agree in direction
          s0 = _const_numeric_sign(e.args[0], vsigns, defs)
          s1 = _const_numeric_sign(e.args[1], vsigns, defs)
          joined = _join_mono(d0, d1)
          if s0 in ("pos", "nonneg") and s1 in ("pos", "nonneg") and joined != "unknown":
            return (
              joined,
              _join_exactness(ex0, ex1, "conditional" if cav_extra else "exact"),
              _merge_caveats(cav0, cav1, cav_extra),
            )
          return "unknown", "unknown", _merge_caveats(cav0, cav1, cav_extra)

        if op in ("div", "floordiv"):
          cav_extra = (
            ("division-by-zero", "nan-propagation")
            if tp.kind == "f"
            else ("division-by-zero", "signed-int-min-overflow")
          )
          if d1 == "constant":
            s1 = _const_numeric_sign(e.args[1], vsigns, defs)
            if s1 == "pos":
              return d0, _join_exactness(ex0, "conditional"), _merge_caveats(cav0, cav_extra)
            if s1 == "neg":
              return _flip_mono(d0), _join_exactness(ex0, "conditional"), _merge_caveats(cav0, cav_extra)
          if d0 == "constant" and _const_numeric_sign(e.args[0], vsigns, defs) == "pos":
            if _const_numeric_sign(e.args[1], vsigns, defs) == "pos":
              return _flip_mono(d1), _join_exactness(ex1, "conditional"), _merge_caveats(cav1, cav_extra)
          return "unknown", "unknown", _merge_caveats(cav0, cav1, cav_extra)

        if ax is not None and len(ax.monotonicity) == 2:
          c0 = _compose_mono(ax.monotonicity[0], d0)
          c1 = _compose_mono(ax.monotonicity[1], d1)
          joined = _join_mono(c0, c1)
          if joined == "unknown":
            return "unknown", "unknown", _merge_caveats(cav0, cav1, ax.monotonicity_caveats)
          return (
            joined,
            _join_exactness(ex0, ex1, ax.monotonicity_exactness),
            _merge_caveats(cav0, cav1, ax.monotonicity_caveats),
          )
        return "unknown", "unknown", _merge_caveats(cav0, cav1)

      # Ternary select(cond, t, f)
      if op == "select" and len(e.args) == 3:
        (dc, _exc, cavc), (dt, ext, cavt), (df, exf, cavf) = sub[0], sub[1], sub[2]
        if dc == "constant":
          joined = _join_mono(dt, df)
          if joined != "unknown":
            return joined, _join_exactness(ext, exf), _merge_caveats(cavc, cavt, cavf)
        # Recognize clamp/ReLU pattern: select(x >= c, x, c) or select(x > c, x, c) -> max(x, c)
        cond_e = e.args[0]
        if isinstance(cond_e, ir.Var) and cond_e.uid in defs:
          cond_e = defs[cond_e.uid]
        if isinstance(cond_e, ir.Prim) and cond_e.op in ("gt", "ge", "lt", "le") and len(cond_e.args) == 2:
          ca, cb = cond_e.args
          if (
            _expr_struct_key(ca) == _expr_struct_key(e.args[1])
            and _expr_struct_key(cb) == _expr_struct_key(e.args[2])
            and df == "constant"
          ):
            cav_extra = ("nan-propagation",) if tp.kind == "f" else ()
            return dt, _join_exactness(ext, "conditional" if cav_extra else "exact"), _merge_caveats(cavt, cav_extra)
        return "unknown", "unknown", _merge_caveats(cavc, cavt, cavf)
    return "unknown", "unknown", ()

  direction, exactness, caveats = _analyze(expr, frozenset())
  return PropertyProof(
    holds=(direction != "unknown"),
    exactness=exactness,
    caveats=caveats,
    method="compositional_monotonicity",
    detail=direction,
  )


def infer_expr_sign_proof(
  expr: ir.Expr,
  var_signs: dict[int, str] | None = None,
  *,
  body_defs: dict[int, ir.Expr] | None = None,
  fast_math: bool = False,
) -> PropertyProof:
  """Infer a qualified sign property proof (`"positive" | "nonneg" | "negative" | "nonpos" | "unknown"`)."""
  vsigns = dict(var_signs or {})
  defs = dict(body_defs or {})

  def _resolve(e: ir.Expr) -> ir.Expr:
    cur = e
    seen: set[int] = set()
    while isinstance(cur, ir.Var) and cur.uid in defs and cur.uid not in seen:
      seen.add(cur.uid)
      cur = defs[cur.uid]
    return cur

  root = _resolve(expr)
  if isinstance(root, ir.Prim) and len(root.args) == 1:
    ax = lookup_primitive_axiom(root.op, root.type.strong, fast_math=fast_math)
    if ax is not None and ax.sign is not None and ax.sign.holds:
      return ax.sign

  # Check sound IR sign analysis (inlining local pure scalar defs)
  inlined = _inline_pure_local_defs(expr, defs) if defs else expr
  s = infer_expr_sign(inlined, vsigns)
  tp = expr.type.strong if isinstance(expr.type, ScalarType) else None
  if s == "pos":
    cavs = ("nan-propagation",) if (tp is not None and tp.kind == "f") else ()
    return PropertyProof(True, "conditional" if cavs else "exact", cavs, "ir_sign", "positive")
  if s == "nonneg":
    cavs = ("nan-propagation",) if (tp is not None and tp.kind == "f") else ()
    return PropertyProof(True, "conditional" if cavs else "exact", cavs, "ir_sign", "nonneg")
  if isinstance(inlined, ir.Const) and not isinstance(inlined.value, bool):
    if not (isinstance(inlined.value, float) and math.isnan(inlined.value)) and inlined.value < 0:
      return PropertyProof(True, "exact", (), "ir_sign", "negative")
  return PropertyProof(False, "unknown", (), "ir_sign", "unknown")


def analyze_combiner_ir(
  block: list[ir.Stmt],
  left_vars: list[ir.Var],
  right_vars: list[ir.Var],
  out_exprs: list[ir.Expr],
  *,
  leaf_paths: tuple[str, ...] | None = None,
  pointwise_axes: tuple[int, ...] = (),
  core_axes: tuple[int, ...] = (),
  positive_fields: Iterable[int] = (),
  nonneg_fields: Iterable[int] = (),
  law_cache: dict[object, tuple[CoupledGroupLaw, ...]] | None = None,
  use_cache: bool = True,
) -> tuple[CoupledGroupLaw, ...]:
  """Analyze a binary combiner `(left_vars, right_vars) -> out_exprs` in IR.

  Partitions the state into independent coupled field groups and proves
  associativity, commutativity, idempotency, identity, and exactness per group.
  Uses structural canonical-IR caching so repeated identical combiners across
  passes and layers are resolved in O(1).

  Callers with a sound proof from the producer / map body that specific state fields
  are strictly positive (`> 0`) or nonnegative (`>= 0`) may pass `positive_fields`
  and/or `nonneg_fields`. Without proven input-domain facts, all fields are analyzed
  over their full unconstrained signed/zero domain.
  """
  k = len(left_vars)
  assert len(right_vars) == k and len(out_exprs) == k
  paths = leaf_paths if leaf_paths is not None else tuple(v.name for v in left_vars)
  pos_f = frozenset(i for i in positive_fields if 0 <= i < k)
  nn_f = frozenset(i for i in nonneg_fields if 0 <= i < k) - pos_f
  if pos_f or nn_f:
    # Domain sign assumptions only affect combiners with comparisons, branches, or domain-restricted math;
    # drop unused sign qualifiers so unguarded combiners (e.g. plain online_lse) share cache entries.
    _sign_sensitive_ops = frozenset({"lt", "le", "gt", "ge", "eq", "ne", "select", "log", "log2", "log1p", "sqrt"})
    has_sign_sensitive = any(isinstance(st, ir.If) for st in ir.walk_stmts(block)) or any(
      isinstance(node, ir.Prim) and node.op in _sign_sensitive_ops
      for ex in ([e for st in ir.walk_stmts(block) for e in ir.stmt_exprs(st)] + list(out_exprs))
      for node in ir.walk_expr(ex)
    )
    if not has_sign_sensitive:
      pos_f = frozenset()
      nn_f = frozenset()

  if not use_cache:
    return _analyze_combiner_ir_uncached(
      block,
      left_vars,
      right_vars,
      out_exprs,
      paths=paths,
      pointwise_axes=pointwise_axes,
      core_axes=core_axes,
      positive_fields=pos_f,
      nonneg_fields=nn_f,
    )

  ck: object = combiner_canonical_key(block, left_vars, right_vars, out_exprs)
  if pos_f or nn_f:
    ck = (ck, tuple(sorted(pos_f)), tuple(sorted(nn_f)))
  active = _ACTIVE_LAW_CACHE.get() if law_cache is None else (law_cache, None)
  if active is not None:
    cache_dict, stats = active
    cached = cache_dict.get(ck)
    if cached is not None:
      if stats is not None:
        stats["law_cache_hits"] = stats.get("law_cache_hits", 0) + 1
      return _project_cached_laws(cached, paths, pointwise_axes, core_axes)
    if stats is not None:
      stats["law_cache_misses"] = stats.get("law_cache_misses", 0) + 1
    canon_paths = tuple(f"__L{i}__" for i in range(k))
    canon_laws = _analyze_combiner_ir_uncached(
      block,
      left_vars,
      right_vars,
      out_exprs,
      paths=canon_paths,
      pointwise_axes=(),
      core_axes=(),
      positive_fields=pos_f,
      nonneg_fields=nn_f,
    )
    cache_dict[ck] = canon_laws
    return _project_cached_laws(canon_laws, paths, pointwise_axes, core_axes)

  with _GLOBAL_COMBINER_LAW_CACHE_LOCK:
    cached = _GLOBAL_COMBINER_LAW_CACHE.get(ck)
  if cached is not None:
    return _project_cached_laws(cached, paths, pointwise_axes, core_axes)

  canon_paths = tuple(f"__L{i}__" for i in range(k))
  canon_laws = _analyze_combiner_ir_uncached(
    block,
    left_vars,
    right_vars,
    out_exprs,
    paths=canon_paths,
    pointwise_axes=(),
    core_axes=(),
    positive_fields=pos_f,
    nonneg_fields=nn_f,
  )
  with _GLOBAL_COMBINER_LAW_CACHE_LOCK:
    if len(_GLOBAL_COMBINER_LAW_CACHE) >= _GLOBAL_COMBINER_LAW_CACHE_LIMIT:
      _GLOBAL_COMBINER_LAW_CACHE.clear()
    _GLOBAL_COMBINER_LAW_CACHE[ck] = canon_laws
  return _project_cached_laws(canon_laws, paths, pointwise_axes, core_axes)


def _analyze_combiner_ir_uncached(
  block: list[ir.Stmt],
  left_vars: list[ir.Var],
  right_vars: list[ir.Var],
  out_exprs: list[ir.Expr],
  *,
  paths: tuple[str, ...],
  pointwise_axes: tuple[int, ...] = (),
  core_axes: tuple[int, ...] = (),
  positive_fields: frozenset[int] = frozenset(),
  nonneg_fields: frozenset[int] = frozenset(),
) -> tuple[CoupledGroupLaw, ...]:

  pure, impure_reason = _block_is_pure_scalar(block)
  if not pure:
    return (
      CoupledGroupLaw(
        leaf_paths=paths,
        kind="opaque",
        associative=False,
        commutative=False,
        idempotent=False,
        exactness=Exactness.APPROX,
        pointwise_axes=pointwise_axes,
        core_axes=core_axes,
        reason=impure_reason,
      ),
    )

  deps = _field_dependencies(block, left_vars, right_vars, out_exprs)
  groups = _partition_coupled_groups(deps)
  laws: list[CoupledGroupLaw] = []

  for grp in groups:
    g_paths = tuple(paths[i] for i in grp)
    g_left = [left_vars[i] for i in grp]
    g_right = [right_vars[i] for i in grp]
    g_outs = [out_exprs[i] for i in grp]
    # Live-slice `block` to statements needed by this coupled group (including nested If defs/uses)
    g_live: set[int] = {v.uid for e in g_outs for v in ir.walk_expr(e) if isinstance(v, ir.Var)}
    g_block: list[ir.Stmt] = []
    for st in reversed(block):
      defs_in_st = {v.uid for sub in ir.walk_stmts([st]) for v in ir.stmt_defs(sub)}
      if defs_in_st & g_live:
        g_block.append(st)
        for sub in ir.walk_stmts([st]):
          for ex in ir.stmt_exprs(sub):
            for v in ir.walk_expr(ex):
              if isinstance(v, ir.Var):
                g_live.add(v.uid)
    g_block.reverse()
    idx_map = {old_i: new_i for new_i, old_i in enumerate(grp)}
    g_deps = [{idx_map[j] for j in deps[old_i] if j in idx_map} for old_i in grp]
    g_pos = frozenset(idx_map[i] for i in grp if i in positive_fields)
    g_nn = frozenset(idx_map[i] for i in grp if i in nonneg_fields)

    # Fast path: single built-in associative primitive (derived from PRIMITIVE_AXIOMS)
    if len(grp) == 1:
      prim_op, prim_ex = _classify_single_primitive(g_block, g_left[0], g_right[0], g_outs[0])
      if prim_op is not None:
        ax = lookup_primitive_axiom(prim_op, g_left[0].type)
        assert ax is not None
        ident = ax.identity.value if ax.identity is not None else None
        laws.append(
          CoupledGroupLaw(
            leaf_paths=g_paths,
            kind="monoid",
            associative=ax.associative.holds,
            commutative=ax.commutative.holds,
            idempotent=ax.idempotent.holds,
            identity=(ident,) if ident is not None else None,
            exactness=prim_ex,
            pointwise_axes=pointwise_axes,
            core_axes=core_axes,
            canonical_op=prim_op,
            proof_method="primitive",
            stability=StabilityFacts(
              needs_wide_accumulator=(g_left[0].type is Float32 and prim_op == "add"),
            ),
          )
        )
        continue

    # 0. Structural sorted K-merge monoid proof (e.g. top-k / bottom-k 2-way merge networks)
    if len(grp) >= 2:
      sm_law = _prove_sorted_merge_monoid(g_block, g_left, g_right, g_outs, g_paths, pointwise_axes, core_axes, g_pos)
      if sm_law is not None:
        laws.append(sm_law)
        continue

    # 1. Fast concrete counterexample pre-probe (respecting ONLY explicitly proven domain bounds!)
    ce, maybe_comm, maybe_idem = _preprobe_combiner(
      g_block, g_left, g_right, g_outs, include_signed=True, positive_fields=g_pos, nonneg_fields=g_nn
    )
    if ce is not None:
      laws.append(
        CoupledGroupLaw(
          leaf_paths=g_paths,
          kind="opaque",
          associative=False,
          commutative=False,
          idempotent=False,
          exactness=Exactness.APPROX,
          pointwise_axes=pointwise_axes,
          core_axes=core_axes,
          proof_method="concrete_refutation",
          reason="failed associativity on concrete witness",
          counterexample=ce,
        )
      )
      continue

    # 2. Canonical symbolic proof: F(F(a, b), c) == F(a, F(b, c))
    try:
      sym_a = [
        _BoolExpr("var", (f"a_{i}",)) if v.type is Bool else _Rat(_Poly.atom(_SymVar(f"a_{i}")))
        for i, v in enumerate(g_left)
      ]
      sym_b = [
        _BoolExpr("var", (f"b_{i}",)) if v.type is Bool else _Rat(_Poly.atom(_SymVar(f"b_{i}")))
        for i, v in enumerate(g_left)
      ]
      sym_c = [
        _BoolExpr("var", (f"c_{i}",)) if v.type is Bool else _Rat(_Poly.atom(_SymVar(f"c_{i}")))
        for i, v in enumerate(g_left)
      ]

      def _eval_sym_range(
        xs: list[Any],
        ys: list[Any],
        rx: list[FloatRange] | None = None,
        ry: list[FloatRange] | None = None,
        positive_vars: frozenset[str] = frozenset(),
      ) -> tuple[list[Any], list[FloatRange]]:
        env = {v.uid: val for v, val in zip(g_left, xs, strict=True)}
        env.update({v.uid: val for v, val in zip(g_right, ys, strict=True)})
        eranges: dict[int, FloatRange] = {}
        for i, v in enumerate(g_left):
          eranges[v.uid] = rx[i] if rx is not None else FloatRange.from_sym(xs[i], v.type)
        for i, v in enumerate(g_right):
          eranges[v.uid] = ry[i] if ry is not None else FloatRange.from_sym(ys[i], v.type)
        return _eval_ir_block_sym_range(g_block, env, g_outs, env_ranges=eranges, positive_vars=positive_vars)

      ab, ab_rng = _eval_sym_range(sym_a, sym_b)
      bc, bc_rng = _eval_sym_range(sym_b, sym_c)
      lhs, _ = _eval_sym_range(ab, sym_c, rx=ab_rng)
      rhs, _ = _eval_sym_range(sym_a, bc, ry=bc_rng)

      # Only use caller-proven positive/nonneg field domain facts — never infer positivity from guards!
      pos_vars_abc = frozenset(f"{p}_{i}" for i in g_pos for p in ("a", "b", "c"))
      assoc, used_nz = _sym_equiv_all_worlds(lhs, rhs, positive_vars=pos_vars_abc)
      if not assoc and g_nn and len(g_nn) <= 2:
        # For proven nonnegative (>= 0) fields, verify EVERY zero-vs-positive boundary world!
        nn_list = sorted(g_nn)
        nn_slots = [(p, i) for i in nn_list for p in ("a", "b", "c")]
        all_ok = True
        any_nz = False
        for bits in itertools.product((False, True), repeat=len(nn_slots)):
          sa = list(sym_a)
          sb = list(sym_b)
          sc = list(sym_c)
          pos_w = set(pos_vars_abc)
          for (p_name, fi), is_pos in zip(nn_slots, bits, strict=True):
            if is_pos:
              pos_w.add(f"{p_name}_{fi}")
            else:
              if p_name == "a":
                sa[fi] = _RAT_ZERO
              elif p_name == "b":
                sb[fi] = _RAT_ZERO
              else:
                sc[fi] = _RAT_ZERO
          ab_w, ab_w_rng = _eval_sym_range(sa, sb)
          bc_w, bc_w_rng = _eval_sym_range(sb, sc)
          lhs_w, _ = _eval_sym_range(ab_w, sc, rx=ab_w_rng)
          rhs_w, _ = _eval_sym_range(sa, bc_w, ry=bc_w_rng)
          ok_w, nz_w = _sym_equiv_all_worlds(lhs_w, rhs_w, positive_vars=frozenset(pos_w))
          if not ok_w:
            all_ok = False
            break
          any_nz = any_nz or nz_w
        if all_ok:
          assoc = True
          used_nz = any_nz

      # When the combiner explicitly tests a float field against +/-inf, isinf/isfinite/isnan,
      # or float comparisons, verify associativity across all extended-IEEE sentinel worlds.
      inf_fields = _collect_inf_sentinel_fields(g_block, g_left, g_right, g_outs)
      if assoc and inf_fields:
        inf_slots: list[tuple[str, int, tuple[Any, ...]]] = [
          (p, fi, (None, *sorted(signs))) for fi, signs in sorted(inf_fields.items()) for p in ("a", "b", "c")
        ]
        total_inf_worlds = math.prod(len(opts) for _, _, opts in inf_slots)
        if total_inf_worlds > 64:
          assoc = False
        else:
          nn_list_inf = sorted(g_nn) if (g_nn and len(g_nn) <= 2) else []
          for combo in itertools.product(*(opts for _, _, opts in inf_slots)):
            if all(opt is None for opt in combo):
              continue
            sa, sb, sc = list(sym_a), list(sym_b), list(sym_c)
            sentinel_slots: set[tuple[str, int]] = set()
            for (p_name, fi, _), opt in zip(inf_slots, combo, strict=True):
              if opt is not None:
                sentinel_slots.add((p_name, fi))
                sv = _sym_sentinel(opt)
                if p_name == "a":
                  sa[fi] = sv
                elif p_name == "b":
                  sb[fi] = sv
                else:
                  sc[fi] = sv
            ok_w = False
            nz_w = False
            try:
              ab_w, ab_w_rng = _eval_sym_range(sa, sb, positive_vars=pos_vars_abc)
              bc_w, bc_w_rng = _eval_sym_range(sb, sc, positive_vars=pos_vars_abc)
              lhs_w, _ = _eval_sym_range(ab_w, sc, rx=ab_w_rng, positive_vars=pos_vars_abc)
              rhs_w, _ = _eval_sym_range(sa, bc_w, ry=bc_w_rng, positive_vars=pos_vars_abc)
              ok_w, nz_w = _sym_equiv_all_worlds(lhs_w, rhs_w, positive_vars=pos_vars_abc)
            except _SymOverflow:
              ok_w = False
            if not ok_w and nn_list_inf:
              sub_nn = [(p, fi) for fi in nn_list_inf for p in ("a", "b", "c") if (p, fi) not in sentinel_slots]
              if sub_nn:
                all_sub_ok = True
                for bits in itertools.product((False, True), repeat=len(sub_nn)):
                  sa2, sb2, sc2 = list(sa), list(sb), list(sc)
                  pos_w = set(pos_vars_abc)
                  for (p_name, fi), is_pos in zip(sub_nn, bits, strict=True):
                    if is_pos:
                      pos_w.add(f"{p_name}_{fi}")
                    elif p_name == "a":
                      sa2[fi] = _RAT_ZERO
                    elif p_name == "b":
                      sb2[fi] = _RAT_ZERO
                    else:
                      sc2[fi] = _RAT_ZERO
                  pos_wf = frozenset(pos_w)
                  try:
                    ab_s, ab_s_rng = _eval_sym_range(sa2, sb2, positive_vars=pos_wf)
                    bc_s, bc_s_rng = _eval_sym_range(sb2, sc2, positive_vars=pos_wf)
                    lhs_s, _ = _eval_sym_range(ab_s, sc2, rx=ab_s_rng, positive_vars=pos_wf)
                    rhs_s, _ = _eval_sym_range(sa2, bc_s, ry=bc_s_rng, positive_vars=pos_wf)
                    sub_ok, sub_nz = _sym_equiv_all_worlds(lhs_s, rhs_s, positive_vars=pos_wf)
                  except _SymOverflow:
                    sub_ok = False
                    sub_nz = False
                  if not sub_ok:
                    all_sub_ok = False
                    break
                  nz_w = nz_w or sub_nz
                ok_w = all_sub_ok
            if not ok_w:
              assoc = False
              break
            used_nz = used_nz or nz_w

      if not assoc:
        laws.append(
          CoupledGroupLaw(
            leaf_paths=g_paths,
            kind="opaque",
            associative=False,
            commutative=False,
            idempotent=False,
            exactness=Exactness.APPROX,
            pointwise_axes=pointwise_axes,
            core_axes=core_axes,
            proof_method="symbolic_unproven",
            reason="not proven associative by canonical symbolic prover",
          )
        )
        continue

      comm = False
      if maybe_comm:
        ba, _ = _eval_sym_range(sym_b, sym_a)
        pos_vars_ab = frozenset(f"{p}_{i}" for i in g_pos for p in ("a", "b"))
        comm, _ = _sym_equiv_all_worlds(ab, ba, positive_vars=pos_vars_ab)
        if not comm and g_nn and len(g_nn) <= 2:
          nn_list = sorted(g_nn)
          nn_slots_ab = [(p, i) for i in nn_list for p in ("a", "b")]
          all_ok_c = True
          for bits in itertools.product((False, True), repeat=len(nn_slots_ab)):
            sa = list(sym_a)
            sb = list(sym_b)
            pos_w = set(pos_vars_ab)
            for (p_name, fi), is_pos in zip(nn_slots_ab, bits, strict=True):
              if is_pos:
                pos_w.add(f"{p_name}_{fi}")
              elif p_name == "a":
                sa[fi] = _RAT_ZERO
              else:
                sb[fi] = _RAT_ZERO
            ok_w, _ = _sym_equiv_all_worlds(
              _eval_sym_range(sa, sb)[0], _eval_sym_range(sb, sa)[0], positive_vars=frozenset(pos_w)
            )
            if not ok_w:
              all_ok_c = False
              break
          comm = all_ok_c
        if comm and inf_fields:
          inf_slots_ab: list[tuple[str, int, tuple[Any, ...]]] = [
            (p, fi, (None, *sorted(signs))) for fi, signs in sorted(inf_fields.items()) for p in ("a", "b")
          ]
          if math.prod(len(opts) for _, _, opts in inf_slots_ab) > 32:
            comm = False
          else:
            nn_list_inf = sorted(g_nn) if (g_nn and len(g_nn) <= 2) else []
            for combo in itertools.product(*(opts for _, _, opts in inf_slots_ab)):
              if all(opt is None for opt in combo):
                continue
              sa, sb = list(sym_a), list(sym_b)
              sentinel_slots_ab: set[tuple[str, int]] = set()
              for (p_name, fi, _), opt in zip(inf_slots_ab, combo, strict=True):
                if opt is not None:
                  sentinel_slots_ab.add((p_name, fi))
                  sv = _sym_sentinel(opt)
                  if p_name == "a":
                    sa[fi] = sv
                  else:
                    sb[fi] = sv
              try:
                ok_w, _ = _sym_equiv_all_worlds(
                  _eval_sym_range(sa, sb, positive_vars=pos_vars_ab)[0],
                  _eval_sym_range(sb, sa, positive_vars=pos_vars_ab)[0],
                  positive_vars=pos_vars_ab,
                )
              except _SymOverflow:
                ok_w = False
              if not ok_w and nn_list_inf:
                sub_nn = [(p, fi) for fi in nn_list_inf for p in ("a", "b") if (p, fi) not in sentinel_slots_ab]
                if sub_nn:
                  all_sub_ok = True
                  for bits in itertools.product((False, True), repeat=len(sub_nn)):
                    sa2, sb2 = list(sa), list(sb)
                    pos_w = set(pos_vars_ab)
                    for (p_name, fi), is_pos in zip(sub_nn, bits, strict=True):
                      if is_pos:
                        pos_w.add(f"{p_name}_{fi}")
                      elif p_name == "a":
                        sa2[fi] = _RAT_ZERO
                      else:
                        sb2[fi] = _RAT_ZERO
                    pos_wf = frozenset(pos_w)
                    try:
                      sub_ok, _ = _sym_equiv_all_worlds(
                        _eval_sym_range(sa2, sb2, positive_vars=pos_wf)[0],
                        _eval_sym_range(sb2, sa2, positive_vars=pos_wf)[0],
                        positive_vars=pos_wf,
                      )
                    except _SymOverflow:
                      sub_ok = False
                    if not sub_ok:
                      all_sub_ok = False
                      break
                  ok_w = all_sub_ok
              if not ok_w:
                comm = False
                break

      idem = False
      if maybe_idem:
        aa, _ = _eval_sym_range(sym_a, sym_a)
        pos_vars_a = frozenset(f"a_{i}" for i in g_pos)
        idem, _ = _sym_equiv_all_worlds(aa, sym_a, positive_vars=pos_vars_a)
        if not idem and g_nn and len(g_nn) <= 2:
          nn_list = sorted(g_nn)
          all_ok_i = True
          for bits in itertools.product((False, True), repeat=len(nn_list)):
            sa = list(sym_a)
            pos_w = set(pos_vars_a)
            for fi, is_pos in zip(nn_list, bits, strict=True):
              if is_pos:
                pos_w.add(f"a_{fi}")
              else:
                sa[fi] = _RAT_ZERO
            ok_w, _ = _sym_equiv_all_worlds(_eval_sym_range(sa, sa)[0], sa, positive_vars=frozenset(pos_w))
            if not ok_w:
              all_ok_i = False
              break
          idem = all_ok_i
        if idem and inf_fields:
          inf_slots_a: list[tuple[int, tuple[Any, ...]]] = [
            (fi, (None, *sorted(signs))) for fi, signs in sorted(inf_fields.items())
          ]
          if math.prod(len(opts) for _, opts in inf_slots_a) > 16:
            idem = False
          else:
            nn_list_inf = sorted(g_nn) if (g_nn and len(g_nn) <= 2) else []
            for combo in itertools.product(*(opts for _, opts in inf_slots_a)):
              if all(opt is None for opt in combo):
                continue
              sa = list(sym_a)
              sentinel_slots_a: set[int] = set()
              for (fi, _), opt in zip(inf_slots_a, combo, strict=True):
                if opt is not None:
                  sentinel_slots_a.add(fi)
                  sa[fi] = _sym_sentinel(opt)
              try:
                ok_w, _ = _sym_equiv_all_worlds(
                  _eval_sym_range(sa, sa, positive_vars=pos_vars_a)[0], sa, positive_vars=pos_vars_a
                )
              except _SymOverflow:
                ok_w = False
              if not ok_w and nn_list_inf:
                sub_nn = [fi for fi in nn_list_inf if fi not in sentinel_slots_a]
                if sub_nn:
                  all_sub_ok = True
                  for bits in itertools.product((False, True), repeat=len(sub_nn)):
                    sa2 = list(sa)
                    pos_w = set(pos_vars_a)
                    for fi, is_pos in zip(sub_nn, bits, strict=True):
                      if is_pos:
                        pos_w.add(f"a_{fi}")
                      else:
                        sa2[fi] = _RAT_ZERO
                    pos_wf = frozenset(pos_w)
                    try:
                      sub_ok, _ = _sym_equiv_all_worlds(
                        _eval_sym_range(sa2, sa2, positive_vars=pos_wf)[0], sa2, positive_vars=pos_wf
                      )
                    except _SymOverflow:
                      sub_ok = False
                    if not sub_ok:
                      all_sub_ok = False
                      break
                  ok_w = all_sub_ok
              if not ok_w:
                idem = False
                break

      kind, ctrl, pay, can_op, ex, stab = _classify_group_kind(g_paths, g_left, g_deps, ab, comm, g_block, g_outs)
      if used_nz and not stab.division_guarded:
        stab = StabilityFacts(
          shift_invariant=stab.shift_invariant,
          needs_wide_accumulator=stab.needs_wide_accumulator,
          division_guarded=True,
        )
      ident = _synthesize_identity(g_block, g_left, g_right, g_outs, can_op, positive_fields=g_pos, nonneg_fields=g_nn)
      proof_method = (
        "logexp_canon"
        if any(isinstance(x, _LogRat) for x in ab) or kind == "rescaled_monoid"
        else (
          "piecewise_canon"
          if any(isinstance(x, (_Piecewise, _MaxSet, _MinSet, _BoolExpr)) for x in ab)
          else "rational_canon"
        )
      )
      laws.append(
        CoupledGroupLaw(
          leaf_paths=g_paths,
          kind=kind,
          associative=True,
          commutative=comm,
          idempotent=idem,
          identity=ident,
          exactness=ex,
          pointwise_axes=pointwise_axes,
          core_axes=core_axes,
          control_paths=ctrl,
          payload_paths=pay,
          canonical_op=can_op,
          proof_method=proof_method,
          stability=stab,
        )
      )
    except _SymOverflow:
      laws.append(
        CoupledGroupLaw(
          leaf_paths=g_paths,
          kind="opaque",
          associative=False,
          commutative=False,
          idempotent=False,
          exactness=Exactness.APPROX,
          pointwise_axes=pointwise_axes,
          core_axes=core_axes,
          proof_method="symbolic_overflow",
          reason="symbolic expression outside canonical algebra",
        )
      )

  return tuple(laws)


# ---------------------------------------------------------------------------
# General symbolic homomorphism, monoid equivalence & distributivity inference
# ---------------------------------------------------------------------------

_BITWISE_OPS = frozenset({"bitand", "bitor", "bitxor", "bitnot", "and", "or", "xor", "not"})
_ORDER_OPS = frozenset({"min", "max", "lt", "le", "gt", "ge"})
_WRAP_ARITH_OPS = frozenset({"add", "sub", "mul", "neg"})


def _sym_var_for_type(name: str, tp: ScalarType) -> Any:
  return _BoolExpr("var", (name,)) if tp is Bool else _Rat(_Poly.atom(_SymVar(name)))


def _sym_const_for_type(val: Any, tp: ScalarType) -> Any:
  if tp is Bool or isinstance(val, bool):
    return _BOOL_TRUE if bool(val) else _BOOL_FALSE
  return _Rat(_Poly.const(val))


def _expr_struct_key(e: ir.Expr) -> object:
  if isinstance(e, ir.Const):
    return ("c", e.value, e.type.name)
  if isinstance(e, ir.Var):
    return ("v", e.uid)
  if isinstance(e, ir.Load):
    return ("l", e.buf.uid if isinstance(e.buf, ir.Var) else id(e.buf), _expr_struct_key(e.index))
  if isinstance(e, ir.Cast):
    return ("cast", e.type.name, _expr_struct_key(e.arg))
  if isinstance(e, ir.Prim):
    return ("p", e.op, e.type.name, tuple(_expr_struct_key(a) for a in e.args))
  if isinstance(e, ir.RtCall):
    return ("rt", e.name, e.type.name, tuple(_expr_struct_key(a) for a in e.args))
  return ("o", id(e))


def _live_slice_block(block: list[ir.Stmt], roots: list[ir.Expr]) -> list[ir.Stmt]:
  live: set[int] = {v.uid for e in roots for v in ir.walk_expr(e) if isinstance(v, ir.Var)}
  sliced: list[ir.Stmt] = []
  for st in reversed(block):
    defs_in_st = {v.uid for sub in ir.walk_stmts([st]) for v in ir.stmt_defs(sub)}
    if defs_in_st & live:
      sliced.append(st)
      for sub in ir.walk_stmts([st]):
        for ex in ir.stmt_exprs(sub):
          for v in ir.walk_expr(ex):
            if isinstance(v, ir.Var):
              live.add(v.uid)
  sliced.reverse()
  return sliced


def _abstract_invariant_exprs(
  f_expr: ir.Expr,
  x_var: ir.Var,
  body_stmts: list[ir.Stmt],
) -> tuple[list[ir.Stmt], ir.Expr, list[ir.Var]] | None:
  """Live-slice `body_stmts` for `f_expr` and abstract loop-invariant loads/free vars
  into fresh symbolic parameter `ir.Var`s. Returns `None` if impure or data-dependent."""
  live = _live_slice_block(body_stmts, [f_expr])
  pure, _ = _block_is_pure_scalar(live)
  if not pure or not is_pure_expr(f_expr):
    return None

  local_defs: set[int] = set()
  dep_uids: set[int] = {x_var.uid}

  def _uses_dep(e: ir.Expr) -> bool:
    return any(isinstance(v, ir.Var) and v.uid in dep_uids for v in ir.walk_expr(e))

  def _track(stmts: list[ir.Stmt], cond_dep: bool) -> None:
    for st in stmts:
      if isinstance(st, ir.Assign):
        local_defs.add(st.var.uid)
        if cond_dep or _uses_dep(st.value):
          dep_uids.add(st.var.uid)
      elif isinstance(st, ir.If):
        cdep = cond_dep or _uses_dep(st.cond)
        _track(st.then, cdep)
        _track(st.orelse, cdep)

  _track(live, False)

  param_map: dict[object, ir.Var] = {}
  params: list[ir.Var] = []

  def _get_param(e: ir.Expr) -> ir.Var:
    key = _expr_struct_key(e)
    pv = param_map.get(key)
    if pv is None:
      pv = ir.Var(f"p_{len(params)}", e.type)
      param_map[key] = pv
      params.append(pv)
    return pv

  def _rewrite_expr(e: ir.Expr) -> ir.Expr:
    if isinstance(e, ir.Const):
      return e
    if isinstance(e, ir.Var):
      if e.uid == x_var.uid or e.uid in local_defs:
        return e
      return _get_param(e)
    if isinstance(e, ir.Load):
      if _uses_dep(e.index) or (isinstance(e.buf, ir.Var) and e.buf.uid in dep_uids):
        raise _SymOverflow
      return _get_param(e)
    if isinstance(e, ir.RtCall):
      if not e.pure or any(_uses_dep(a) for a in e.args):
        raise _SymOverflow
      return _get_param(e)
    if isinstance(e, ir.Cast):
      if not _is_lossless_sym_cast(e.arg.type, e.type):
        raise _SymOverflow
      return ir.Cast(_rewrite_expr(e.arg), e.type)
    if isinstance(e, ir.Prim):
      return ir.Prim(e.op, tuple(_rewrite_expr(a) for a in e.args), e.type)
    raise _SymOverflow

  def _rewrite_block(stmts: list[ir.Stmt]) -> list[ir.Stmt]:
    out: list[ir.Stmt] = []
    for st in stmts:
      if isinstance(st, ir.Assign):
        out.append(ir.Assign(st.var, _rewrite_expr(st.value)))
      elif isinstance(st, ir.If):
        out.append(ir.If(_rewrite_expr(st.cond), _rewrite_block(st.then), _rewrite_block(st.orelse)))
      elif isinstance(st, (ir.Comment, ir.Check)):
        continue
      else:
        raise _SymOverflow
    return out

  try:
    abs_stmts = _rewrite_block(live)
    abs_f = _rewrite_expr(f_expr)
  except _SymOverflow:
    return None
  return abs_stmts, abs_f, params


def _collect_block_ops(stmts: list[ir.Stmt], exprs: list[ir.Expr]) -> set[str]:
  ops_set: set[str] = set()
  all_e = [e for st in ir.walk_stmts(stmts) for e in ir.stmt_exprs(st)] + list(exprs)
  for ex in all_e:
    for node in ir.walk_expr(ex):
      if isinstance(node, ir.Prim):
        ops_set.add(node.op)
  return ops_set


def _eval_bitwise_expr_as_bool(e: ir.Expr, env: dict[int, _BoolExpr]) -> _BoolExpr:
  if isinstance(e, ir.Var):
    if e.uid not in env:
      raise _SymOverflow
    return env[e.uid]
  if isinstance(e, ir.Const):
    if isinstance(e.value, bool):
      return _BOOL_TRUE if e.value else _BOOL_FALSE
    if isinstance(e.value, int) and e.value in (0, -1):
      return _BOOL_FALSE if e.value == 0 else _BOOL_TRUE
    raise _SymOverflow
  if isinstance(e, ir.Cast):
    if not _is_lossless_sym_cast(e.arg.type, e.type):
      raise _SymOverflow
    return _eval_bitwise_expr_as_bool(e.arg, env)
  if isinstance(e, ir.Prim):
    op = e.op
    if op in ("and", "bitand"):
      return _bool_and(_eval_bitwise_expr_as_bool(e.args[0], env), _eval_bitwise_expr_as_bool(e.args[1], env))
    if op in ("or", "bitor"):
      return _bool_or(_eval_bitwise_expr_as_bool(e.args[0], env), _eval_bitwise_expr_as_bool(e.args[1], env))
    if op in ("xor", "bitxor"):
      return _bool_xor(_eval_bitwise_expr_as_bool(e.args[0], env), _eval_bitwise_expr_as_bool(e.args[1], env))
    if op in ("not", "bitnot"):
      return _bool_not(_eval_bitwise_expr_as_bool(e.args[0], env))
  raise _SymOverflow


def _eval_bitwise_block_as_bool(
  block: list[ir.Stmt],
  env: dict[int, _BoolExpr],
  out_exprs: list[ir.Expr],
) -> list[_BoolExpr]:
  cur = dict(env)
  for st in block:
    if isinstance(st, ir.Assign):
      cur[st.var.uid] = _eval_bitwise_expr_as_bool(st.value, cur)
    elif isinstance(st, (ir.Comment, ir.Check)):
      continue
    else:
      raise _SymOverflow
  return [_eval_bitwise_expr_as_bool(e, cur) for e in out_exprs]


def _fold_canonical_name(fold: ir.Fold, law: CoupledGroupLaw) -> str:
  if law.canonical_op and law.canonical_op != "structured":
    return law.canonical_op
  if fold.op and fold.op != "structured":
    return fold.op
  return "structured"


def folds_equivalent_ir(
  fold_1: ir.Fold,
  fold_2: ir.Fold,
  elt: ScalarType,
) -> tuple[bool, CoupledGroupLaw | None]:
  """Prove whether two scalar folds define mathematically equivalent commutative monoids."""
  if fold_1.carries or fold_2.carries:
    return False, None
  if fold_1.result.type is not elt or fold_2.result.type is not elt:
    return False, None

  laws_1 = analyze_combiner_ir(fold_1.combine, [fold_1.a], [fold_1.b], [fold_1.combined])
  if len(laws_1) != 1 or not (laws_1[0].associative and laws_1[0].commutative):
    return False, None
  law_1 = laws_1[0]

  # Fast path for identical primitive combiners
  if (
    not fold_1.combine
    and not fold_2.combine
    and fold_1.op is not None
    and fold_1.op == fold_2.op
    and is_associative_primitive(fold_1.op, elt)
    and law_1.canonical_op == fold_1.op
  ):
    laws_2 = analyze_combiner_ir(fold_2.combine, [fold_2.a], [fold_2.b], [fold_2.combined])
    if len(laws_2) == 1 and laws_2[0].associative and laws_2[0].commutative and laws_2[0].canonical_op == fold_1.op:
      return True, law_1

  laws_2 = analyze_combiner_ir(fold_2.combine, [fold_2.a], [fold_2.b], [fold_2.combined])
  if len(laws_2) != 1 or not (laws_2[0].associative and laws_2[0].commutative):
    return False, None

  try:
    sa = _sym_var_for_type("a", elt)
    sb = _sym_var_for_type("b", elt)
    e1 = _eval_ir_block_sym(fold_1.combine, {fold_1.a.uid: sa, fold_1.b.uid: sb}, [fold_1.combined])[0]
    e2 = _eval_ir_block_sym(fold_2.combine, {fold_2.a.uid: sa, fold_2.b.uid: sb}, [fold_2.combined])[0]
    ok, _ = _sym_equiv_all_worlds([e1], [e2])
    if ok:
      return True, law_1
  except _SymOverflow:
    pass
  return False, None


def infer_homomorphism_ir(
  f_expr: ir.Expr,
  x_var: ir.Var,
  fold_in: ir.Fold,
  fold_out: ir.Fold,
  elt_in: ScalarType,
  elt_out: ScalarType,
  body_stmts: list[ir.Stmt] | tuple[ir.Stmt, ...] = (),
) -> HomomorphismLaw | None:
  """Symbolically prove whether `f(a ⊕_in b) == f(a) ⊕_out f(b)` for any pure `f`
  and any two proven associative folds `fold_in` and `fold_out` (primitive or custom).

  Extra loop-invariant variables/loads referenced by `f_expr` are modeled as
  free symbolic parameters so distributivity laws such as `f(y; x) = x * y`,
  `f(y; x, c) = x + y + c`, or `f(y; x) = max(x, y)` are proved uniformly
  alongside cross-monoid homomorphisms like `exp: (+) -> (*)`, `neg: (min) -> (max)`,
  `not: (or) -> (and)`, and `1 / y: (*) -> (*)`.
  """
  if fold_in.carries or fold_out.carries:
    return None

  src = _analyze_associative_fold(fold_in)
  if src is None:
    return None
  dst = _analyze_associative_fold(fold_out)
  if dst is None:
    return None
  return _infer_homomorphism_from_folds(f_expr, x_var, src, dst, elt_in, elt_out, body_stmts)


def _analyze_associative_fold(fold: ir.Fold) -> tuple[ir.Fold, CoupledGroupLaw] | None:
  """Pair a fold with its law for immediate use while the IR is unchanged."""
  if fold.carries:
    return None
  laws = analyze_combiner_ir(fold.combine, [fold.a], [fold.b], [fold.combined])
  if len(laws) != 1 or not laws[0].associative:
    return None
  return fold, laws[0]


_FLOAT_MAX_EXP: dict[str, int] = {
  "float16": 15,
  "bfloat16": 127,
  "float32": 127,
  "float64": 1023,
}


def _cast_float_in_dtype(val: float, ty: ScalarType | None) -> float | None:
  """Round/evaluate `val` in the IR floating-point dtype `ty` (None if unavailable)."""
  if ty is None or ty.kind != "f" or ty.name == "float64":
    return float(val)
  if ty.name == "float32":
    with np.errstate(over="ignore", invalid="ignore"):
      return float(np.float32(val))
  if ty.name == "float16":
    with np.errstate(over="ignore", invalid="ignore"):
      return float(np.float16(val))
  if ty.name == "bfloat16":
    try:
      with np.errstate(over="ignore", invalid="ignore"):
        return float(ty.dtype.type(val))
    except Exception:  # noqa: BLE001
      return None
  return None


def _ext_from_const(val: Any, ty: ScalarType | None = None) -> tuple[str, Any]:
  if isinstance(val, bool):
    return ("const", bool(val))
  if ty is not None and ty.kind == "f" and isinstance(val, (int, float, np.integer, np.floating)):
    fv = _cast_float_in_dtype(float(val), ty)
    if fv is None or math.isnan(fv):
      return ("top", None)
    if math.isinf(fv):
      return ("pos_inf", None) if fv > 0 else ("neg_inf", None)
    return ("const", fv)
  if isinstance(val, (int, np.integer)):
    return ("const", int(val))
  if isinstance(val, (float, np.floating)):
    fv = float(val)
    if math.isnan(fv):
      return ("top", None)
    if math.isinf(fv):
      return ("pos_inf", None) if fv > 0 else ("neg_inf", None)
    return ("const", fv)
  return ("top", None)


def _ext_const_binop(op: str, va: Any, vb: Any, ty: ScalarType | None) -> tuple[str, Any]:
  """Evaluate a constant binary op in `ty` so float overflow yields `±inf` accurately."""
  if ty is not None and ty.kind == "f":
    try:
      with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if ty.name == "float64":
          a_v, b_v = float(va), float(vb)
        elif ty.name == "float32":
          a_v, b_v = np.float32(va), np.float32(vb)
        elif ty.name == "float16":
          a_v, b_v = np.float16(va), np.float16(vb)
        elif ty.name == "bfloat16":
          dt = ty.dtype.type
          a_v, b_v = dt(va), dt(vb)
        else:
          return ("top", None)
        if op == "add":
          res = a_v + b_v
        elif op == "mul":
          res = a_v * b_v
        elif op == "div":
          res = a_v / b_v
        else:
          return ("top", None)
      return _ext_from_const(float(res), ty)
    except Exception:  # noqa: BLE001
      return ("top", None)
  if op == "add":
    return _ext_from_const(va + vb, ty)
  if op == "mul":
    return _ext_from_const(va * vb, ty)
  if op == "div":
    return _ext_from_const(va / vb, ty) if vb != 0 else ("top", None)
  return ("top", None)


def _ext_neg(v: tuple[str, Any], ty: ScalarType | None = None) -> tuple[str, Any]:
  tag, val = v
  if tag == "pos_inf":
    return ("neg_inf", None)
  if tag == "neg_inf":
    return ("pos_inf", None)
  if tag == "const":
    return _ext_from_const(-val, ty)
  if tag == "finite":
    return ("finite", None)
  return ("top", None)


def _ext_add(a: tuple[str, Any], b: tuple[str, Any], ty: ScalarType | None = None) -> tuple[str, Any]:
  ta, va = a
  tb, vb = b
  if ta == "top" or tb == "top":
    return ("top", None)
  if ta == "pos_inf":
    return ("top", None) if tb == "neg_inf" else ("pos_inf", None)
  if ta == "neg_inf":
    return ("top", None) if tb == "pos_inf" else ("neg_inf", None)
  if tb in ("pos_inf", "neg_inf"):
    return (tb, None)
  if ta == "const" and tb == "const":
    return _ext_const_binop("add", va, vb, ty)
  if (ta == "const" and va == 0 and tb == "finite") or (tb == "const" and vb == 0 and ta == "finite"):
    return ("finite", None)
  if ty is not None and ty.kind in ("i", "u"):
    return ("finite", None)
  # Floating-point finite + finite (or finite + nonzero constant) can overflow to ±inf (#888).
  return ("top", None)


def _ext_mul(a: tuple[str, Any], b: tuple[str, Any], ty: ScalarType | None = None) -> tuple[str, Any]:
  ta, va = a
  tb, vb = b
  if ta == "top" or tb == "top":
    return ("top", None)
  if ta == "const" and tb == "const":
    return _ext_const_binop("mul", va, vb, ty)
  if ta in ("pos_inf", "neg_inf") and tb in ("pos_inf", "neg_inf"):
    return ("pos_inf", None) if ta == tb else ("neg_inf", None)
  # Finite runtime parameter times ±inf has unknown sign or zero (0 * inf = NaN) -> top.
  if ta in ("pos_inf", "neg_inf") and tb == "const":
    if vb == 0:
      return ("top", None)
    pos = (ta == "pos_inf") == (vb > 0)
    return ("pos_inf", None) if pos else ("neg_inf", None)
  if tb in ("pos_inf", "neg_inf") and ta == "const":
    if va == 0:
      return ("top", None)
    pos = (tb == "pos_inf") == (va > 0)
    return ("pos_inf", None) if pos else ("neg_inf", None)
  if ta == "finite" and tb == "const":
    if vb == 0:
      return ("const", 0.0 if (ty is not None and ty.kind == "f") else 0)
    if ty is not None and ty.kind in ("i", "u"):
      return ("finite", None)
    if isinstance(vb, (int, float)) and not isinstance(vb, bool) and abs(vb) <= 1.0:
      return ("finite", None)
    return ("top", None)
  if tb == "finite" and ta == "const":
    if va == 0:
      return ("const", 0.0 if (ty is not None and ty.kind == "f") else 0)
    if ty is not None and ty.kind in ("i", "u"):
      return ("finite", None)
    if isinstance(va, (int, float)) and not isinstance(va, bool) and abs(va) <= 1.0:
      return ("finite", None)
    return ("top", None)
  if ta == "finite" and tb == "finite" and ty is not None and ty.kind in ("i", "u"):
    return ("finite", None)
  # Floating-point finite * finite can overflow to ±inf (#888).
  return ("top", None)


def _ext_minmax(
  a: tuple[str, Any], b: tuple[str, Any], *, is_max: bool, ty: ScalarType | None = None
) -> tuple[str, Any]:
  ta, va = a
  tb, vb = b
  if ta == "top" or tb == "top":
    return ("top", None)
  dom = "pos_inf" if is_max else "neg_inf"
  sub = "neg_inf" if is_max else "pos_inf"
  if ta == dom or tb == dom:
    return (dom, None)
  if ta == sub:
    return b
  if tb == sub:
    return a
  if ta == "const" and tb == "const":
    return _ext_from_const(max(va, vb) if is_max else min(va, vb), ty)
  return ("finite", None)


def _eval_expr_ext_real(expr: ir.Expr, env: dict[int, tuple[str, Any]]) -> tuple[str, Any]:
  """Sound symbolic extended-real abstract interpreter (zero sampling).

  Free runtime parameters are modeled as arbitrary finite values of their IR dtype
  (`("finite", None)`); intermediate operations that can overflow to `±inf` in the
  IR dtype (or otherwise produce non-provable values) yield `("top", None)` so
  `preserves_identity = True` is never falsely proven (#849, #888).
  """
  if isinstance(expr, ir.Const):
    return _ext_from_const(expr.value, expr.type)
  if isinstance(expr, ir.Var):
    return env.get(expr.uid, ("top", None))
  if isinstance(expr, ir.Cast):
    v = _eval_expr_ext_real(expr.arg, env)
    if v[0] == "top":
      return ("top", None)
    if expr.type.kind == "f":
      if v[0] in ("pos_inf", "neg_inf"):
        return v
      if v[0] == "const":
        return _ext_from_const(v[1], expr.type)
      if v[0] == "finite":
        src_ty = expr.arg.type
        dst_ty = expr.type
        if src_ty.kind == "b":
          return ("finite", None)
        if src_ty.kind in ("i", "u"):
          if dst_ty.name in ("float32", "bfloat16", "float64") and src_ty.bits <= 64:
            return ("finite", None)
          if dst_ty.name == "float16" and (src_ty.bits <= 8 or (src_ty.kind == "i" and src_ty.bits <= 16)):
            return ("finite", None)
          return ("top", None)
        if src_ty.kind == "f":
          if _FLOAT_MAX_EXP.get(src_ty.name, 9999) <= _FLOAT_MAX_EXP.get(dst_ty.name, -1):
            return ("finite", None)
          return ("top", None)
    elif expr.type.kind in ("i", "u") and expr.arg.type.kind in ("b", "i", "u") and v[0] in ("finite", "const"):
      return ("finite", None)
    return ("top", None)
  if isinstance(expr, ir.Prim):
    op = expr.op
    ty = expr.type
    if op == "select" and len(expr.args) == 3:
      tv = _eval_expr_ext_real(expr.args[1], env)
      fv = _eval_expr_ext_real(expr.args[2], env)
      return tv if tv == fv and tv[0] != "top" else ("top", None)
    args = [_eval_expr_ext_real(a, env) for a in expr.args]
    if any(a[0] == "top" for a in args):
      return ("top", None)
    if op == "neg" and len(args) == 1:
      return _ext_neg(args[0], ty)
    if op == "abs" and len(args) == 1:
      t, v = args[0]
      if t in ("pos_inf", "neg_inf"):
        return ("pos_inf", None)
      if t == "const":
        return _ext_from_const(abs(v), ty)
      return ("finite", None)
    if op == "add" and len(args) == 2:
      return _ext_add(args[0], args[1], ty)
    if op == "sub" and len(args) == 2:
      return _ext_add(args[0], _ext_neg(args[1], ty), ty)
    if op == "mul" and len(args) == 2:
      return _ext_mul(args[0], args[1], ty)
    if op == "max" and len(args) == 2:
      return _ext_minmax(args[0], args[1], is_max=True, ty=ty)
    if op == "min" and len(args) == 2:
      return _ext_minmax(args[0], args[1], is_max=False, ty=ty)
    if op in ("exp", "exp2") and len(args) == 1:
      t, v = args[0]
      if t == "neg_inf":
        return ("const", 0.0)
      if t == "pos_inf":
        return ("pos_inf", None)
      if t == "const":
        try:
          return _ext_from_const(math.exp(v) if op == "exp" else math.pow(2.0, v), ty)
        except OverflowError:
          return ("pos_inf", None)
      return ("top", None)
    if op in ("log", "log2") and len(args) == 1:
      t, v = args[0]
      if t == "pos_inf":
        return ("pos_inf", None)
      if t == "const":
        if v == 0.0:
          return ("neg_inf", None)
        if v > 0.0:
          return _ext_from_const(math.log(v) if op == "log" else math.log2(v), ty)
      return ("top", None)
    if op == "log1p" and len(args) == 1:
      t, v = args[0]
      if t == "pos_inf":
        return ("pos_inf", None)
      if t == "const":
        if v == -1.0:
          return ("neg_inf", None)
        if v > -1.0:
          return _ext_from_const(math.log1p(v), ty)
      return ("top", None)
    if op == "div" and len(args) == 2:
      ta, va = args[0]
      tb, vb = args[1]
      if ta == "const" and tb == "const" and vb != 0:
        return _ext_const_binop("div", va, vb, ty)
      if ta in ("pos_inf", "neg_inf") and tb == "const" and vb != 0:
        pos = (ta == "pos_inf") == (vb > 0)
        return ("pos_inf", None) if pos else ("neg_inf", None)
      if ta in ("const", "finite") and tb in ("pos_inf", "neg_inf"):
        return ("const", 0.0)
      return ("top", None)
    return ("top", None)
  return ("top", None)


def _prove_nonfinite_identity_preservation(
  abs_stmts: Sequence[ir.Stmt],
  abs_f: ir.Expr,
  x_var: ir.Var,
  params: Sequence[ir.Var],
  e_in: Any,
  e_out: Any,
) -> bool:
  """Symbolically verify `f(e_in) == e_out` when either identity is non-finite.

  Never uses finite sampling to prove identity preservation: free parameters are
  modeled abstractly as arbitrary finite values, and closed expressions (no free
  parameters) fall back to single-point exact evaluation in the IR dtype only when
  unambiguous.
  """
  target = _ext_from_const(e_out, abs_f.type)
  if target[0] == "top":
    return False
  env: dict[int, tuple[str, Any]] = {x_var.uid: _ext_from_const(e_in, x_var.type)}
  for pv in params:
    env[pv.uid] = ("finite", None)
  for st in abs_stmts:
    if isinstance(st, ir.Assign):
      env[st.var.uid] = _eval_expr_ext_real(st.value, env)
    elif not isinstance(st, ir.Comment):
      return False
  got = _eval_expr_ext_real(abs_f, env)
  if got[0] != "top":
    if target[0] in ("pos_inf", "neg_inf"):
      return got[0] == target[0]
    if got[0] == "const" and target[0] == "const":
      return _concrete_close(got[1], target[1])
    return False
  # Closed unary expression (zero free parameters): single exact constant evaluation has no sampling risk.
  if not params:
    try:
      res = _eval_ir_block_concrete(list(abs_stmts), {x_var.uid: e_in}, [abs_f], exact_dtype=True)[0]
      return bool(_concrete_close(res, e_out))
    except Exception:  # noqa: BLE001
      return False
  return False


def _infer_homomorphism_from_folds(
  f_expr: ir.Expr,
  x_var: ir.Var,
  src: tuple[ir.Fold, CoupledGroupLaw],
  dst: tuple[ir.Fold, CoupledGroupLaw],
  elt_in: ScalarType,
  elt_out: ScalarType,
  body_stmts: list[ir.Stmt] | tuple[ir.Stmt, ...] = (),
) -> HomomorphismLaw | None:
  fold_in, in_law = src
  fold_out, out_law = dst
  prepared = _abstract_invariant_exprs(f_expr, x_var, list(body_stmts))
  if prepared is None:
    return None
  abs_stmts, abs_f, params = prepared

  f_ops = _collect_block_ops(abs_stmts, [abs_f])
  in_ops = _collect_block_ops(fold_in.combine, [fold_in.combined])
  out_ops = _collect_block_ops(fold_out.combine, [fold_out.combined])

  # Fixed-width integer wraparound soundness: order ops (min/max) do not distribute over
  # wrapping integer arithmetic (add/sub/mul/neg) modulo 2^W.
  if (elt_in.kind in ("i", "u") or elt_out.kind in ("i", "u")) and (
    ((in_ops | out_ops) & _ORDER_OPS) and (f_ops & _WRAP_ARITH_OPS)
  ):
    return None

  proven = False
  proof_method = "symbolic_homomorphism"
  used_bitwise = False

  try:
    sa = _sym_var_for_type("a", elt_in)
    sb = _sym_var_for_type("b", elt_in)
    param_sym_env = {pv.uid: _sym_var_for_type(pv.name, pv.type) for pv in params}

    def _eval_f(xv: Any) -> Any:
      env = dict(param_sym_env)
      env[x_var.uid] = xv
      return _eval_ir_block_sym(abs_stmts, env, [abs_f])[0]

    def _eval_in(u: Any, v: Any) -> Any:
      return _eval_ir_block_sym(fold_in.combine, {fold_in.a.uid: u, fold_in.b.uid: v}, [fold_in.combined])[0]

    def _eval_out(u: Any, v: Any) -> Any:
      return _eval_ir_block_sym(fold_out.combine, {fold_out.a.uid: u, fold_out.b.uid: v}, [fold_out.combined])[0]

    lhs = _eval_f(_eval_in(sa, sb))
    rhs = _eval_out(_eval_f(sa), _eval_f(sb))
    proven, _ = _sym_equiv_all_worlds([lhs], [rhs])
    if proven:
      if any(isinstance(x, _LogRat) for x in (lhs, rhs)):
        proof_method = "symbolic_homomorphism(logexp_canon)"
      elif any(isinstance(x, (_Piecewise, _MaxSet, _MinSet, _BoolExpr)) for x in (lhs, rhs)):
        proof_method = "symbolic_homomorphism(piecewise_canon)"
      else:
        proof_method = "symbolic_homomorphism(rational_canon)"
  except _SymOverflow:
    proven = False

  # Bit-slice boolean equivalence for pure bitwise integer expressions (bitand/bitor/bitxor/bitnot)
  if not proven and elt_in.kind in ("i", "u") and elt_out.kind in ("i", "u"):
    all_ops = f_ops | in_ops | out_ops
    if all_ops and all_ops <= _BITWISE_OPS:
      try:
        ba = _BoolExpr("var", ("a",))
        bb = _BoolExpr("var", ("b",))
        p_benv = {pv.uid: _BoolExpr("var", (pv.name,)) for pv in params}

        def _eval_fb(xv: _BoolExpr) -> _BoolExpr:
          env = dict(p_benv)
          env[x_var.uid] = xv
          return _eval_bitwise_block_as_bool(abs_stmts, env, [abs_f])[0]

        in_b = _eval_bitwise_block_as_bool(fold_in.combine, {fold_in.a.uid: ba, fold_in.b.uid: bb}, [fold_in.combined])[
          0
        ]
        lhs_b = _eval_fb(in_b)
        rhs_b = _eval_bitwise_block_as_bool(
          fold_out.combine,
          {fold_out.a.uid: _eval_fb(ba), fold_out.b.uid: _eval_fb(bb)},
          [fold_out.combined],
        )[0]
        proven, _ = _sym_equiv_all_worlds([lhs_b], [rhs_b])
        if proven:
          used_bitwise = True
          proof_method = "symbolic_homomorphism(bitwise_canon)"
      except _SymOverflow:
        proven = False

  if not proven:
    return None

  # Check identity preservation: f(e_in) == e_out when both monoid identities are known.
  preserves_identity = False
  if in_law.identity is not None and out_law.identity is not None:
    e_in = in_law.identity[0]
    e_out = out_law.identity[0]
    in_finite = not (isinstance(e_in, float) and not math.isfinite(e_in))
    out_finite = not (isinstance(e_out, float) and not math.isfinite(e_out))
    if used_bitwise:
      try:
        p_benv = {pv.uid: _BoolExpr("var", (pv.name,)) for pv in params}
        env = dict(p_benv)
        env[x_var.uid] = _BOOL_FALSE if e_in == 0 else _BOOL_TRUE
        fe_b = _eval_bitwise_block_as_bool(abs_stmts, env, [abs_f])[0]
        target_b = _BOOL_FALSE if e_out == 0 else _BOOL_TRUE
        preserves_identity, _ = _sym_equiv_all_worlds([fe_b], [target_b])
      except _SymOverflow:
        preserves_identity = False
    elif in_finite and out_finite:
      try:
        param_sym_env = {pv.uid: _sym_var_for_type(pv.name, pv.type) for pv in params}
        env = dict(param_sym_env)
        env[x_var.uid] = _sym_const_for_type(e_in, elt_in)
        fe = _eval_ir_block_sym(abs_stmts, env, [abs_f])[0]
        preserves_identity, _ = _sym_equiv_all_worlds([fe], [_sym_const_for_type(e_out, elt_out)])
      except _SymOverflow:
        preserves_identity = False
    else:
      preserves_identity = _prove_nonfinite_identity_preservation(abs_stmts, abs_f, x_var, params, e_in, e_out)

  # Determine exactness of the homomorphism law
  exactness = Exactness.join(in_law.exactness, out_law.exactness)
  if f_ops & {"exp", "exp2", "log", "log2", "log1p"}:
    exactness = Exactness.join(exactness, Exactness.FP_RESCALED)
  elif elt_in.kind == "f" or elt_out.kind == "f":
    if f_ops & {"add", "sub", "mul", "div", "pow"}:
      exactness = Exactness.join(exactness, Exactness.FP_REASSOC)

  return HomomorphismLaw(
    in_op=_fold_canonical_name(fold_in, in_law),
    out_op=_fold_canonical_name(fold_out, out_law),
    preserves_identity=preserves_identity,
    exactness=exactness,
    proof_method=proof_method,
  )


def _inline_pure_local_defs(
  expr: ir.Expr,
  defs: dict[int, ir.Expr],
  seen: frozenset[int] = frozenset(),
  *,
  max_nodes: int = 256,
) -> ir.Expr:
  """Recursively inline pure local scalar SSA definitions with a node budget guard."""
  budget = [max_nodes]

  def _go(e: ir.Expr, active: frozenset[int]) -> ir.Expr:
    budget[0] -= 1
    if budget[0] <= 0:
      return e
    if isinstance(e, ir.Var):
      if e.uid in defs and e.uid not in active:
        return _go(defs[e.uid], active | {e.uid})
      return e
    if isinstance(e, ir.Load):
      return ir.Load(e.buf, _go(e.index, active))
    if isinstance(e, ir.Prim):
      return ops.prim(e.op, tuple(_go(a, active) for a in e.args), e.type)
    if isinstance(e, ir.Cast):
      return ops.cast(_go(e.arg, active), e.type)
    return e

  return _go(expr, seen)


def _replace_expr_by_key(e: ir.Expr, repl: dict[object, ir.Expr]) -> ir.Expr:
  k = _expr_struct_key(e)
  if k in repl:
    return repl[k]
  if isinstance(e, ir.Prim):
    args = tuple(_replace_expr_by_key(a, repl) for a in e.args)
    return e if all(x is y for x, y in zip(args, e.args)) else ops.prim(e.op, args, e.type)
  if isinstance(e, ir.Cast):
    arg = _replace_expr_by_key(e.arg, repl)
    return e if arg is e.arg else ops.cast(arg, e.type)
  if isinstance(e, ir.Load):
    idx = _replace_expr_by_key(e.index, repl)
    return e if idx is e.index else ir.Load(e.buf, idx)
  return e


def _eval_binary_op_sym(
  op_spec: BinaryOpSpec,
  a_sym: Any,
  b_sym: Any,
  free_env: dict[int, Any],
) -> Any:
  env = dict(free_env)
  env[op_spec.lhs_var.uid] = a_sym
  env[op_spec.rhs_var.uid] = b_sym
  return _eval_ir_block_sym(list(op_spec.body_stmts), env, [op_spec.expr])[0]


def _collect_binary_free_vars(
  expr: ir.Expr,
  lhs_var: ir.Var,
  rhs_var: ir.Var,
  body_stmts: list[ir.Stmt] | tuple[ir.Stmt, ...],
) -> dict[int, ir.Var]:
  defined: set[int] = {lhs_var.uid, rhs_var.uid}
  for st in ir.walk_stmts(list(body_stmts)):
    for v in ir.stmt_defs(st):
      defined.add(v.uid)
  free: dict[int, ir.Var] = {}
  all_exprs = [e for st in ir.walk_stmts(list(body_stmts)) for e in ir.stmt_exprs(st)] + [expr]
  for ex in all_exprs:
    for v in ir.walk_expr(ex):
      if isinstance(v, ir.Var) and v.uid not in defined and v.uid not in free:
        free[v.uid] = v
  return free


def infer_binary_op_laws_ir(
  combine_expr: ir.Expr,
  lhs_var: ir.Var,
  rhs_var: ir.Var,
  elt: ScalarType,
  body_stmts: list[ir.Stmt] | tuple[ir.Stmt, ...] = (),
) -> tuple[bool, bool, Any | None]:
  """Symbolically prove `(associative, commutative, identity)` for a binary IR payload."""
  if (
    not body_stmts
    and isinstance(combine_expr, ir.Prim)
    and len(combine_expr.args) == 2
    and isinstance(combine_expr.args[0], ir.Var)
    and isinstance(combine_expr.args[1], ir.Var)
    and {combine_expr.args[0].uid, combine_expr.args[1].uid} == {lhs_var.uid, rhs_var.uid}
    and is_associative_primitive(combine_expr.op, elt)
  ):
    ax = lookup_primitive_axiom(combine_expr.op, elt)
    assert ax is not None
    return ax.associative.holds, ax.commutative.holds, (ax.identity.value if ax.identity is not None else None)

  free_vars = _collect_binary_free_vars(combine_expr, lhs_var, rhs_var, body_stmts)
  if not free_vars:
    laws = analyze_combiner_ir(list(body_stmts), [lhs_var], [rhs_var], [combine_expr])
    if len(laws) == 1:
      law = laws[0]
      ident = law.identity[0] if law.identity else None
      return law.associative, law.commutative, ident
    return False, False, None

  # With free loop-invariant variables (e.g. `c * x * y` or `x + y + c`), prove assoc & comm symbolically.
  spec = BinaryOpSpec(combine_expr, lhs_var, rhs_var, tuple(body_stmts))
  try:
    free_env = {uid: _sym_var_for_type(f"p_{uid}", v.type) for uid, v in free_vars.items()}
    sa = _sym_var_for_type("a", elt)
    sb = _sym_var_for_type("b", elt)
    sc = _sym_var_for_type("c", elt)
    ab = _eval_binary_op_sym(spec, sa, sb, free_env)
    bc = _eval_binary_op_sym(spec, sb, sc, free_env)
    lhs = _eval_binary_op_sym(spec, ab, sc, free_env)
    rhs = _eval_binary_op_sym(spec, sa, bc, free_env)
    assoc, _ = _sym_equiv_all_worlds([lhs], [rhs])
    if not assoc:
      return False, False, None
    ba = _eval_binary_op_sym(spec, sb, sa, free_env)
    comm, _ = _sym_equiv_all_worlds([ab], [ba])
    return True, comm, None
  except _SymOverflow:
    return False, False, None


def binary_ops_equivalent_ir(op1: BinaryOpSpec, op2: BinaryOpSpec, elt: ScalarType) -> bool:
  """Symbolically prove whether two `BinaryOpSpec` payloads define the same binary operation."""
  if op1.prim_op is not None and op2.prim_op is not None and not op1.body_stmts and not op2.body_stmts:
    return op1.prim_op == op2.prim_op
  try:
    f1 = _collect_binary_free_vars(op1.expr, op1.lhs_var, op1.rhs_var, op1.body_stmts)
    f2 = _collect_binary_free_vars(op2.expr, op2.lhs_var, op2.rhs_var, op2.body_stmts)
    all_free = {**f1, **f2}
    free_env = {uid: _sym_var_for_type(f"p_{uid}", v.type) for uid, v in all_free.items()}
    sa = _sym_var_for_type("a", elt)
    sb = _sym_var_for_type("b", elt)
    e1 = _eval_binary_op_sym(op1, sa, sb, free_env)
    e2 = _eval_binary_op_sym(op2, sa, sb, free_env)
    ok, _ = _sym_equiv_all_worlds([e1], [e2])
    return ok
  except _SymOverflow:
    return False


def _peel_single_invariant_wrapper(e: ir.Expr, coord_uids: set[int]) -> ir.Expr | None:
  """If `e` is a pure op applying an invariant-only wrapper around one coordinate-dependent child, return that child."""
  if isinstance(e, ir.Cast):
    return e.arg
  if isinstance(e, ir.Prim):
    if len(e.args) == 1:
      return e.args[0]
    if len(e.args) == 2:
      u0 = {v.uid for v in ir.walk_expr(e.args[0]) if isinstance(v, ir.Var)} & coord_uids
      u1 = {v.uid for v in ir.walk_expr(e.args[1]) if isinstance(v, ir.Var)} & coord_uids
      if u0 and not u1:
        return e.args[0]
      if u1 and not u0:
        return e.args[1]
  return None


def extract_binary_combine_candidates_ir(
  value_expr: ir.Expr,
  elt: ScalarType,
  *,
  lhs_coord: ir.Var | None = None,
  rhs_coord: ir.Var | None = None,
  forbid_in_combine: set[int] | None = None,
  axes_by_var: dict[int, int] | None = None,
) -> list[tuple[ir.Expr, ir.Expr, BinaryOpSpec]]:
  """Extract candidate `(a_expr, b_expr, BinaryOpSpec)` binary factor decompositions of `value_expr`.

  Supports two modes:
  1. **Coordinate-pair split** (`lhs_coord`, `rhs_coord` given, e.g. `reassociate.py`):
     finds the unique `lhs_coord`-only and `rhs_coord`-only factor leaves (first maximal,
     then peeling invariant wrappers / falling back to base `Load`s).
  2. **Axis-frontier split** (`axes_by_var` given, e.g. `index_network.py` / `algebraic_graph.py`):
     finds strict-subset-of-axes frontier leaves (and peels invariant wrappers or falls back to
     distinct `Load` leaves).
  """
  if not is_pure_expr(value_expr) or value_expr.type is not elt:
    return []

  candidates: list[tuple[ir.Expr, ir.Expr, BinaryOpSpec]] = []
  seen_cands: set[tuple[object, object]] = set()
  forbid = set(forbid_in_combine or ())

  def _add_candidate(a_e: ir.Expr, b_e: ir.Expr) -> None:
    if a_e.type is not elt or b_e.type is not elt:
      return
    ka, kb = _expr_struct_key(a_e), _expr_struct_key(b_e)
    if ka == kb or (ka, kb) in seen_cands:
      return
    lx, ry = ir.Var("lx", elt), ir.Var("ry", elt)
    comb = _replace_expr_by_key(value_expr, {ka: lx, kb: ry})
    if not is_pure_expr(comb) or comb.type is not elt:
      return
    comb_uids = {v.uid for v in ir.walk_expr(comb) if isinstance(v, ir.Var)}
    if lx.uid not in comb_uids or ry.uid not in comb_uids:
      return
    if comb_uids & forbid:
      return
    # Ensure no Load nodes remain inside the combining expression itself (all loads belong to factor leaves)
    if any(isinstance(n, ir.Load) for n in ir.walk_expr(comb)):
      return
    prim_op: str | None = None
    if (
      isinstance(comb, ir.Prim)
      and len(comb.args) == 2
      and isinstance(comb.args[0], ir.Var)
      and isinstance(comb.args[1], ir.Var)
      and {comb.args[0].uid, comb.args[1].uid} == {lx.uid, ry.uid}
    ):
      prim_op = comb.op
    seen_cands.add((ka, kb))
    candidates.append((a_e, b_e, BinaryOpSpec(comb, lx, ry, (), prim_op=prim_op)))

  if lhs_coord is not None and rhs_coord is not None:
    i_uid, j_uid = lhs_coord.uid, rhs_coord.uid
    forbid.update((i_uid, j_uid))
    coord_uids = {i_uid, j_uid}

    def _ij_flags(e: ir.Expr) -> tuple[bool, bool]:
      hi = hj = False
      for v in ir.walk_expr(e):
        if isinstance(v, ir.Var):
          if v.uid == i_uid:
            hi = True
          elif v.uid == j_uid:
            hj = True
          if hi and hj:
            break
      return hi, hj

    # Pass 1: maximal i-only and j-only frontier sub-expressions
    i_leaves: dict[object, ir.Expr] = {}
    j_leaves: dict[object, ir.Expr] = {}

    def _walk_ij(e: ir.Expr) -> None:
      hi, hj = _ij_flags(e)
      if hi and not hj:
        i_leaves.setdefault(_expr_struct_key(e), e)
        return
      if hj and not hi:
        j_leaves.setdefault(_expr_struct_key(e), e)
        return
      if not hi and not hj:
        return
      if isinstance(e, ir.Prim):
        for a in e.args:
          _walk_ij(a)
      elif isinstance(e, ir.Cast):
        _walk_ij(e.arg)

    _walk_ij(value_expr)
    if len(i_leaves) == 1 and len(j_leaves) == 1:
      a0 = next(iter(i_leaves.values()))
      b0 = next(iter(j_leaves.values()))
      _add_candidate(a0, b0)
      # Pass 1b: peel invariant-only wrappers (e.g. `(A[i,k] - 3)*(B[k,j] - 3) + 3`)
      pa, pb = a0, b0
      for _ in range(3):
        na = _peel_single_invariant_wrapper(pa, coord_uids)
        nb = _peel_single_invariant_wrapper(pb, coord_uids)
        if na is None and nb is None:
          break
        if na is not None:
          pa = na
        if nb is not None:
          pb = nb
        _add_candidate(pa, pb)

    # Pass 2: base Load leaves (handles arbitrary wrappers around a single i-Load and j-Load)
    i_loads: dict[object, ir.Expr] = {}
    j_loads: dict[object, ir.Expr] = {}
    mixed_load = False
    for node in ir.walk_expr(value_expr):
      if isinstance(node, ir.Load):
        hi, hj = _ij_flags(node)
        if hi and hj:
          mixed_load = True
          break
        if hi:
          i_loads.setdefault(_expr_struct_key(node), node)
        elif hj:
          j_loads.setdefault(_expr_struct_key(node), node)
    if not mixed_load and len(i_loads) == 1 and len(j_loads) == 1:
      _add_candidate(next(iter(i_loads.values())), next(iter(j_loads.values())))
    return candidates

  # Axis-frontier mode (used by index_network.py, algebraic_graph.py, algebraic_properties.py)
  coord_map = axes_by_var or {}
  coord_uids = set(coord_map)
  forbid.update(coord_uids)

  def _axes(e: ir.Expr) -> frozenset[int]:
    return frozenset(coord_map[v.uid] for v in ir.walk_expr(e) if isinstance(v, ir.Var) and v.uid in coord_map)

  full_axes = _axes(value_expr)
  if len(full_axes) >= 2:
    frontier: dict[object, ir.Expr] = {}

    def _walk_ax(e: ir.Expr) -> None:
      ax = _axes(e)
      if not ax:
        return
      if ax < full_axes:
        frontier.setdefault(_expr_struct_key(e), e)
        return
      if isinstance(e, ir.Prim):
        for a in e.args:
          _walk_ax(a)
      elif isinstance(e, ir.Cast):
        _walk_ax(e.arg)

    _walk_ax(value_expr)
    if len(frontier) == 2:
      f0, f1 = list(frontier.values())
      _add_candidate(f0, f1)
      # Peel matching invariant-only wrappers (e.g. `(A - 3)*(B - 3) + 3`)
      p0, p1 = f0, f1
      for _ in range(3):
        n0 = _peel_single_invariant_wrapper(p0, coord_uids)
        n1 = _peel_single_invariant_wrapper(p1, coord_uids)
        if n0 is None and n1 is None:
          break
        if n0 is not None:
          p0 = n0
        if n1 is not None:
          p1 = n1
        _add_candidate(p0, p1)

  # Distinct-Load fallback (handles 1D dot products like `sum_k (A[k]*B[k] + A[k] + B[k])`
  # and heavily-wrapped 2-Load expressions).
  loads: dict[object, ir.Expr] = {}
  for node in ir.walk_expr(value_expr):
    if isinstance(node, ir.Load):
      loads.setdefault(_expr_struct_key(node), node)
  if len(loads) == 2:
    l0, l1 = list(loads.values())
    _add_candidate(l0, l1)

  return candidates


def infer_reduction_semiring_ir(
  fold: ir.Fold,
  value_expr: ir.Expr,
  local_defs: dict[int, ir.Expr],
  elt: ScalarType,
  coord_vars: tuple[ir.Var, ...] | list[ir.Var] = (),
) -> SemiringLaw | None:
  """Infer the distributive semiring of a reduction body from its complete value expression.

  Passes the full binary `combine_expr` (never just the root primitive op name) to
  `infer_semiring_ir`, supporting both standard primitive semirings and custom polynomial
  or mixed-operator payloads like `(a + b + 1, x * y + x + y)`.
  """
  if fold.carries:
    return None
  inlined = _inline_pure_local_defs(value_expr, local_defs)
  if not is_pure_expr(inlined) or inlined.type is not elt:
    return None

  axes_by_var = {v.uid: i for i, v in enumerate(coord_vars)}
  # 1. Try complete binary combine candidates extracted from the full expression
  for _, _, spec in extract_binary_combine_candidates_ir(inlined, elt, axes_by_var=axes_by_var):
    sr = infer_semiring_ir(
      fold,
      elt=elt,
      combine_expr=spec.expr,
      lhs_var=spec.lhs_var,
      rhs_var=spec.rhs_var,
      body_stmts=spec.body_stmts,
    )
    if sr is not None:
      return sr

  # 2. Multi-factor primitive associative root (e.g. `A + B + C + D` under `logaddexp`):
  # verify that every top-level operand combines purely via `inlined.op`.
  if isinstance(inlined, ir.Prim) and len(inlined.args) == 2 and is_associative_primitive(inlined.op, elt):
    lx, ry = ir.Var("lx", elt), ir.Var("ry", elt)
    sr = infer_semiring_ir(
      fold,
      elt=elt,
      combine_expr=ops.prim(inlined.op, (lx, ry), elt),
      lhs_var=lx,
      rhs_var=ry,
    )
    if sr is not None:
      return sr
  return None


def infer_general_distributivity_ir(
  fold: ir.Fold,
  combine_expr: ir.Expr,
  lhs_var: ir.Var,
  rhs_var: ir.Var,
  elt: ScalarType,
  body_stmts: list[ir.Stmt] | tuple[ir.Stmt, ...] = (),
) -> SemiringLaw | None:
  """Symbolically prove left and right distributivity of an arbitrary pure binary expression
  `combine_expr(lhs_var, rhs_var)` over any proven commutative monoid `fold`."""
  if fold.carries:
    return None
  add_laws = analyze_combiner_ir(fold.combine, [fold.a], [fold.b], [fold.combined])
  if len(add_laws) != 1 or not (add_laws[0].associative and add_laws[0].commutative):
    return None
  add_law = add_laws[0]

  left_hom = infer_homomorphism_ir(combine_expr, lhs_var, fold, fold, elt, elt, body_stmts=body_stmts)
  if left_hom is None:
    return None
  right_hom = infer_homomorphism_ir(combine_expr, rhs_var, fold, fold, elt, elt, body_stmts=body_stmts)
  if right_hom is None:
    return None

  mul_op = "custom"
  if (
    not body_stmts
    and isinstance(combine_expr, ir.Prim)
    and len(combine_expr.args) == 2
    and isinstance(combine_expr.args[0], ir.Var)
    and isinstance(combine_expr.args[1], ir.Var)
    and {combine_expr.args[0].uid, combine_expr.args[1].uid} == {lhs_var.uid, rhs_var.uid}
  ):
    mul_op = combine_expr.op

  add_id = add_law.identity[0] if add_law.identity else None
  mul_assoc, mul_comm, mul_id = infer_binary_op_laws_ir(combine_expr, lhs_var, rhs_var, elt, body_stmts=body_stmts)
  annihilator = add_id if (left_hom.preserves_identity and right_hom.preserves_identity) else None
  exactness = Exactness.join(add_law.exactness, left_hom.exactness, right_hom.exactness)
  return SemiringLaw(
    add_op=_fold_canonical_name(fold, add_law),
    mul_op=mul_op,
    add_identity=add_id,
    mul_identity=mul_id,
    annihilator=annihilator,
    left_distributive=True,
    right_distributive=True,
    exactness=exactness,
    proof_method=f"symbolic_distributive({add_law.proof_method})",
    mul_associative=mul_assoc,
    mul_commutative=mul_comm,
  )


# ---------------------------------------------------------------------------
# Semiring inference (both built-in and custom structured folds / combiners)
# ---------------------------------------------------------------------------


def infer_semiring_ir(
  fold: ir.Fold,
  combine_op: str | None = None,
  elt: ScalarType | None = None,
  *,
  combine_expr: ir.Expr | None = None,
  lhs_var: ir.Var | None = None,
  rhs_var: ir.Var | None = None,
  body_stmts: list[ir.Stmt] | tuple[ir.Stmt, ...] = (),
) -> SemiringLaw | None:
  """Infer whether `(fold, combine_op)` or `(fold, combine_expr)` forms a commutative
  distributive semiring.

  Accepts either a primitive `combine_op` name OR an arbitrary pure binary IR expression
  `combine_expr` with `(lhs_var, rhs_var)` (zero hardcoded operator limitations).
  """
  if fold.carries:
    return None
  if elt is None:
    elt = fold.result.type

  # General expression mode: prove distributivity of an arbitrary pure binary expression
  if combine_expr is not None:
    if lhs_var is None or rhs_var is None:
      return None
    if (
      not body_stmts
      and not fold.combine
      and is_associative_primitive(fold.op, elt)
      and isinstance(combine_expr, ir.Prim)
      and len(combine_expr.args) == 2
      and isinstance(combine_expr.args[0], ir.Var)
      and isinstance(combine_expr.args[1], ir.Var)
      and {combine_expr.args[0].uid, combine_expr.args[1].uid} == {lhs_var.uid, rhs_var.uid}
    ):
      combine_op = combine_expr.op
    else:
      return infer_general_distributivity_ir(fold, combine_expr, lhs_var, rhs_var, elt, body_stmts=body_stmts)

  if combine_op is None:
    return None

  # 1. Memoized fast path for built-in primitive (fold.op, combine_op) pairs
  if not fold.combine and is_associative_primitive(fold.op, elt):
    law = (fold.op, combine_op)
    if law == ("add", "mul"):
      return SemiringLaw(
        add_op="add",
        mul_op="mul",
        add_identity=0.0 if elt.kind == "f" else 0,
        mul_identity=1.0 if elt.kind == "f" else 1,
        annihilator=0.0 if elt.kind == "f" else 0,
        left_distributive=True,
        right_distributive=True,
        exactness=Exactness.FP_REASSOC if elt.kind == "f" else Exactness.EXACT,
        proof_method="primitive",
      )
    if law in (("min", "add"), ("max", "add")):
      if elt.kind != "f":
        return None
      inf = float("inf") if fold.op == "min" else float("-inf")
      return SemiringLaw(
        add_op=fold.op,
        mul_op="add",
        add_identity=inf,
        mul_identity=0.0,
        annihilator=inf,
        left_distributive=True,
        right_distributive=True,
        exactness=Exactness.FP_REASSOC,
        proof_method="primitive",
      )
    if law in (("min", "max"), ("max", "min")):
      if elt.kind not in "iuf":
        return None
      add_id = (float("inf") if fold.op == "min" else float("-inf")) if elt.kind == "f" else None
      mul_id = (float("-inf") if fold.op == "min" else float("inf")) if elt.kind == "f" else None
      return SemiringLaw(
        add_op=fold.op,
        mul_op=combine_op,
        add_identity=add_id,
        mul_identity=mul_id,
        annihilator=add_id,
        left_distributive=True,
        right_distributive=True,
        exactness=Exactness.EXACT,
        proof_method="primitive",
      )
    if law in (("or", "and"), ("bitor", "bitand"), ("xor", "and"), ("bitxor", "bitand")):
      return SemiringLaw(
        add_op=fold.op,
        mul_op=combine_op,
        add_identity=False if elt is Bool else 0,
        mul_identity=True if elt is Bool else -1,
        annihilator=False if elt is Bool else 0,
        left_distributive=True,
        right_distributive=True,
        exactness=Exactness.EXACT,
        proof_method="primitive",
      )
    if law == ("and", "or"):
      return SemiringLaw(
        add_op="and",
        mul_op="or",
        add_identity=True,
        mul_identity=False,
        annihilator=True,
        left_distributive=True,
        right_distributive=True,
        exactness=Exactness.EXACT,
        proof_method="primitive",
      )
    if law == ("bitand", "bitor"):
      return SemiringLaw(
        add_op="bitand",
        mul_op="bitor",
        add_identity=-1,
        mul_identity=0,
        annihilator=-1,
        left_distributive=True,
        right_distributive=True,
        exactness=Exactness.EXACT,
        proof_method="primitive",
      )
    return None

  # 2. General symbolic distributivity proof for custom folds (zero hardcoded operator lists!)
  if not is_associative_primitive(combine_op, elt):
    return None
  lx, ry = ir.Var("lx", elt), ir.Var("ry", elt)
  return infer_general_distributivity_ir(fold, ops.prim(combine_op, (lx, ry), elt), lx, ry, elt)


# ---------------------------------------------------------------------------
# Batched / matrix-core algebraic combiner detection (A2 @ A1, A2 @ b1 + b2)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _MatTerm:
  """Recognized linear/bilinear array expression over batch (pointwise) + matrix (core) axes."""

  kind: str  # "matmul" | "matvec" | "add" | "var"
  args: tuple[Any, ...]
  pointwise_axes: tuple[int, ...]
  core_axes: tuple[int, ...]


def _match_matrix_ops_in_function(
  fn: ir.Function,
  param_paths: dict[int, str],
) -> dict[int, _MatTerm]:
  """Recognize batched matmul / matvec / matrix-add patterns in `fn.body` for container-transparent matrix laws."""
  facts = IndexFacts()
  out: dict[int, _MatTerm] = {}
  # Track buffer -> input param name or recognized _MatTerm
  buf_origin: dict[int, Any] = {}
  for p in fn.params:
    if isinstance(p, ir.ArrayParam) and p.buf.uid in param_paths:
      buf_origin[p.buf.uid] = param_paths[p.buf.uid]

  def _load_source(expr: ir.Expr, map_idx: tuple[ir.Var, ...], red_idx: tuple[ir.Var, ...]):
    """Return `(buf_uid, index_vars)` if `expr` is a strided affine load from a known buffer."""
    if not isinstance(expr, ir.Load) or not isinstance(expr.buf, ir.Var):
      return None
    if expr.buf.uid not in buf_origin:
      return None
    # Match which coordinate variables appear in the index expression (in outer-to-inner order)
    all_coords = {v.uid: v for v in (*map_idx, *red_idx)}
    used = [v for v in ir.walk_expr(expr.index) if isinstance(v, ir.Var) and v.uid in all_coords]
    # Deduplicate preserving order
    seen: set[int] = set()
    uniq = []
    for v in used:
      if v.uid not in seen:
        seen.add(v.uid)
        uniq.append(v)
    return expr.buf.uid, tuple(uniq)

  for stmt in fn.body:
    if isinstance(stmt, ir.Assign) and isinstance(stmt.value, ir.Var) and stmt.value.uid in buf_origin:
      buf_origin[stmt.var.uid] = buf_origin[stmt.value.uid]
      continue
    if not isinstance(stmt, ir.IndexMap):
      continue
    # Inspect single-store IndexMap producing a buffer
    stores = [s for s in stmt.body if isinstance(s, ir.Store)]
    if len(stores) != 1 or not isinstance(stores[0].buf, ir.Var):
      continue
    st = stores[0]
    defs = {s.var.uid: s.value for s in stmt.body if isinstance(s, ir.Assign)}
    reds = [s for s in stmt.body if isinstance(s, ir.IndexReduce)]
    val = st.value
    while isinstance(val, ir.Var) and val.uid in defs:
      val = defs[val.uid]

    # Case A: Batched matmul or matvec: single IndexReduce(add, mul(Load(A), Load(B)))
    if len(reds) == 1 and len(reds[0].folds) == 1 and len(reds[0].index) == 1:
      red = reds[0]
      f = red.folds[0]
      if f.op == "add" and not f.combine and not f.carries:
        rdefs = dict(defs)
        for rs in red.body:
          if isinstance(rs, ir.Assign):
            rdefs[rs.var.uid] = rs.value
        fv = f.value
        while isinstance(fv, ir.Var) and fv.uid in rdefs:
          fv = rdefs[fv.uid]
        if isinstance(fv, ir.Prim) and fv.op == "mul" and len(fv.args) == 2:
          a_arg, b_arg = fv.args
          while isinstance(a_arg, ir.Var) and a_arg.uid in rdefs:
            a_arg = rdefs[a_arg.uid]
          while isinstance(b_arg, ir.Var) and b_arg.uid in rdefs:
            b_arg = rdefs[b_arg.uid]
          la = _load_source(a_arg, stmt.index, red.index)
          lb = _load_source(b_arg, stmt.index, red.index)
          if la is not None and lb is not None:
            k_uid = red.index[0].uid
            a_buf, a_coords = la
            b_buf, b_coords = lb
            a_uids = {v.uid for v in a_coords}
            b_uids = {v.uid for v in b_coords}
            rank = len(stmt.index)
            if k_uid in a_uids and k_uid in b_uids:
              # Matmul: A[..., i, k] * B[..., k, j] -> out[..., i, j]
              if rank >= 2:
                i_uid, j_uid = stmt.index[-2].uid, stmt.index[-1].uid
                batch_uids = {v.uid for v in stmt.index[:-2]}
                if (
                  i_uid in a_uids
                  and j_uid not in a_uids
                  and j_uid in b_uids
                  and i_uid not in b_uids
                  and (a_uids - {i_uid, k_uid}) <= batch_uids
                  and (b_uids - {k_uid, j_uid}) <= batch_uids
                ):
                  pw = tuple(range(rank - 2))
                  cr = (rank - 2, rank - 1)
                  term = _MatTerm("matmul", (buf_origin[a_buf], buf_origin[b_buf]), pw, cr)
                  if isinstance(val, ir.Var) and val.uid == f.result.uid:
                    out[st.buf.uid] = term
                    buf_origin[st.buf.uid] = term
                    continue
                  if isinstance(val, ir.Prim) and val.op == "add" and len(val.args) == 2:
                    x0, x1 = val.args
                    other = (
                      x1
                      if (isinstance(x0, ir.Var) and x0.uid == f.result.uid)
                      else (x0 if (isinstance(x1, ir.Var) and x1.uid == f.result.uid) else None)
                    )
                    if other is not None:
                      while isinstance(other, ir.Var) and other.uid in defs:
                        other = defs[other.uid]
                      lo = _load_source(other, stmt.index, ())
                      if lo is not None:
                        add_t = _MatTerm("add", (term, buf_origin[lo[0]]), pw, cr)
                        out[st.buf.uid] = add_t
                        buf_origin[st.buf.uid] = add_t
                        continue
              # Matvec: A[..., i, k] * b[..., k] -> out[..., i]
              if rank >= 1:
                i_uid = stmt.index[-1].uid
                batch_uids = {v.uid for v in stmt.index[:-1]}
                if (
                  i_uid in a_uids
                  and i_uid not in b_uids
                  and (a_uids - {i_uid, k_uid}) <= batch_uids
                  and (b_uids - {k_uid}) <= batch_uids
                ):
                  pw = tuple(range(rank - 1))
                  cr = (rank - 1,)
                  term = _MatTerm("matvec", (buf_origin[a_buf], buf_origin[b_buf]), pw, cr)
                  if isinstance(val, ir.Var) and val.uid == f.result.uid:
                    out[st.buf.uid] = term
                    buf_origin[st.buf.uid] = term
                    continue
                  if isinstance(val, ir.Prim) and val.op == "add" and len(val.args) == 2:
                    x0, x1 = val.args
                    other = (
                      x1
                      if (isinstance(x0, ir.Var) and x0.uid == f.result.uid)
                      else (x0 if (isinstance(x1, ir.Var) and x1.uid == f.result.uid) else None)
                    )
                    if other is not None:
                      while isinstance(other, ir.Var) and other.uid in defs:
                        other = defs[other.uid]
                      lo = _load_source(other, stmt.index, ())
                      if lo is not None:
                        add_t = _MatTerm("add", (term, buf_origin[lo[0]]), pw, cr)
                        out[st.buf.uid] = add_t
                        buf_origin[st.buf.uid] = add_t
                        continue

    # Case B: Pure elementwise matrix/vector addition (e.g. (A2 @ b1) + b2 in a separate IndexMap)
    if not reds and isinstance(val, ir.Prim) and val.op == "add" and len(val.args) == 2:
      a_arg, b_arg = val.args
      while isinstance(a_arg, ir.Var) and a_arg.uid in defs:
        a_arg = defs[a_arg.uid]
      while isinstance(b_arg, ir.Var) and b_arg.uid in defs:
        b_arg = defs[b_arg.uid]
      la = _load_source(a_arg, stmt.index, ())
      lb = _load_source(b_arg, stmt.index, ())
      if la is not None and lb is not None:
        oa, ob = buf_origin[la[0]], buf_origin[lb[0]]
        if isinstance(oa, _MatTerm) or isinstance(ob, _MatTerm):
          ref = oa if isinstance(oa, _MatTerm) else ob
          term = _MatTerm("add", (oa, ob), ref.pointwise_axes, ref.core_axes)
          out[st.buf.uid] = term
          buf_origin[st.buf.uid] = term
  _ = facts
  return out


def _prove_matrix_combiner_law(
  left_paths: list[str],
  right_paths: list[str],
  out_paths: list[str],
  out_terms: list[_MatTerm | None],
  dtypes: list[str],
) -> tuple[CoupledGroupLaw, ...] | None:
  """Prove associativity of batched matrix/affine combiners (e.g. `(A2 @ A1, A2 @ b1 + b2)` or `A @ B`)."""
  if not all(t is not None for t in out_terms):
    return None
  # Case 1: Single matrix multiplication (A @ B or B @ A)
  if len(out_terms) == 1:
    t = out_terms[0]
    assert t is not None
    if t.kind == "matmul" and set(t.args) == {left_paths[0], right_paths[0]}:
      is_fp = "float" in dtypes[0]
      return (
        CoupledGroupLaw(
          leaf_paths=(out_paths[0],),
          kind="monoid",
          associative=True,
          commutative=False,
          idempotent=False,
          identity=None,
          exactness=Exactness.FP_REASSOC if is_fp else Exactness.EXACT,
          pointwise_axes=t.pointwise_axes,
          core_axes=t.core_axes,
          canonical_op="matmul",
          proof_method="matrix_ring",
        ),
      )
  # Case 2: Semidirect matrix-vector affine composition: (A2 @ A1, A2 @ b1 + b2) or (A1 @ A2, A1 @ b2 + b1)
  if len(out_terms) == 2:
    t0, t1 = out_terms[0], out_terms[1]
    assert t0 is not None and t1 is not None
    lA, lb = left_paths[0], left_paths[1]
    rA, rb = right_paths[0], right_paths[1]
    # Check both (A2 @ A1, A2 @ b1 + b2) and (A1 @ A2, A1 @ b2 + b1)
    for m_l, m_r, v_in, v_add in ((rA, lA, lb, rb), (lA, rA, rb, lb)):
      if t0.kind == "matmul" and t0.args == (m_l, m_r) and t1.kind == "add":
        add_a, add_b = t1.args
        mv_part = add_a if isinstance(add_a, _MatTerm) else (add_b if isinstance(add_b, _MatTerm) else None)
        vec_part = add_b if mv_part is add_a else add_a
        if mv_part is not None and mv_part.kind == "matvec" and mv_part.args == (m_l, v_in) and vec_part == v_add:
          is_fp = any("float" in d for d in dtypes)
          return (
            CoupledGroupLaw(
              leaf_paths=(out_paths[0], out_paths[1]),
              kind="semidirect",
              associative=True,
              commutative=False,
              idempotent=False,
              identity=None,
              exactness=Exactness.FP_REASSOC if is_fp else Exactness.EXACT,
              pointwise_axes=t0.pointwise_axes,
              core_axes=t0.core_axes,
              control_paths=(out_paths[0],),
              payload_paths=(out_paths[1],),
              canonical_op="affine_matmul",
              proof_method="matrix_ring",
            ),
          )
  return None


# ---------------------------------------------------------------------------
# Whole-function IR summarizer (Primary | Static | Tuple | Record + AxisRoles)
# ---------------------------------------------------------------------------


def _key_to_input_leaves(
  names: tuple[str, ...],
  arg_keys: tuple,
  params: list,
) -> tuple[TupleSummary, list[tuple[str, Any, int]]]:
  """Build input `ValueSummary` mirroring `arg_keys` and map each runtime leaf to its IR param index."""
  p_idx = [0]
  flat_leaves: list[tuple[str, Any, int]] = []  # (path, param_obj, param_index)

  def walk(key: tuple, path: str) -> ValueSummary:
    tag = key[0]
    if tag == "s":
      idx = p_idx[0]
      p_idx[0] += 1
      p = params[idx]
      flat_leaves.append((path, p, idx))
      return PrimarySummary(path=path, dtype=str(p.type), ndim=0, exactness=Exactness.EXACT)
    if tag == "a":
      idx = p_idx[0]
      p_idx[0] += 1
      p = params[idx]
      flat_leaves.append((path, p, idx))
      rank = len(p.shape)
      elt = p.buf.type.elt
      pw = tuple(AxisRole(ax, "pointwise") for ax in range(rank))
      return PrimarySummary(path=path, dtype=str(elt), ndim=rank, pointwise_axes=pw, exactness=Exactness.EXACT)
    if tag == "c":
      return StaticSummary(path=path, value=key[2] if len(key) > 2 else key[1])
    if tag == "n":
      return StaticSummary(path=path, value=None)
    if tag == "t":
      items = tuple(walk(k, f"{path}[{i}]") for i, k in enumerate(key[1:]))
      return TupleSummary(path=path, items=items)
    if tag == "rec":
      rec: Record = key[1]
      inner = key[2]
      inner_keys = inner[1:] if inner[0] == "t" else (inner,)
      fields_map: dict[str, ValueSummary] = {}
      for fname, fkey in zip(rec.names, inner_keys, strict=True):
        fields_map[fname] = walk(fkey, f"{path}.{fname}")
      invs = _detect_record_invariants(rec.cls, fields_map)
      return RecordSummary(path=path, record_type=rec.cls, fields=fields_map, invariants=invs)
    if tag == "r":
      idx0 = p_idx[0]
      p_idx[0] += 3
      items = tuple(PrimarySummary(path=f"{path}.{nm}", dtype="int64", ndim=0) for nm in ("start", "stop", "step"))
      for off, nm in enumerate(("start", "stop", "step")):
        flat_leaves.append((f"{path}.{nm}", params[idx0 + off], idx0 + off))
      return TupleSummary(path=path, items=items)
    return StaticSummary(path=path, value=key)

  items = tuple(walk(k, name) for name, k in zip(names, arg_keys, strict=True))
  return TupleSummary(path="args", items=items), flat_leaves


def _detect_record_invariants(cls: type, fields: dict[str, ValueSummary]) -> tuple[StructuralInvariant, ...]:
  """Recognize structural cross-field invariants on columnar / nullable / segmented Parakeet records."""
  cname = cls.__name__
  invs: list[StructuralInvariant] = []
  if cname == "MaskedArray" and "data" in fields and "valid" in fields:
    invs.append(StructuralInvariant("nullable_mask", ("data", "valid")))
  elif cname == "RaggedArray" and "values" in fields and "offsets" in fields:
    invs.append(StructuralInvariant("ragged_segments", ("values", "offsets")))
  elif cname in ("CompressedMatrix", "CSR", "CSC") and "data" in fields and "indptr" in fields:
    invs.append(StructuralInvariant("csr_segments", ("data", "indices", "indptr")))
  elif cname in ("Table", "DataFrame"):
    # Columns inside Table/DataFrame share row axis 0
    col_names = tuple(k for k, v in fields.items() if not isinstance(v, StaticSummary))
    if col_names:
      invs.append(StructuralInvariant("aligned_row_axis", col_names))
  return tuple(invs)


def _analyze_function_dataflow(
  fn: ir.Function,
  input_leaves: list[tuple[str, Any, int]],
):
  """Compute per-IR-result dependencies, operator kinds, axis roles, shared buffers, and semirings."""
  # Map input Var UIDs (scalar var or ArrayParam buf var) -> input leaf path
  uid_to_in: dict[int, set[str]] = {}
  param_buf_paths: dict[int, str] = {}
  for path, p, _ in input_leaves:
    if isinstance(p, ir.ArrayParam):
      uid_to_in[p.buf.uid] = {path}
      param_buf_paths[p.buf.uid] = path
      for d in p.shape:
        uid_to_in[d.uid] = {path}
    elif isinstance(p, ir.Var):
      uid_to_in[p.uid] = {path}

  uid_ops: dict[int, set[str]] = defaultdict(set)
  buf_axis_roles: dict[int, tuple[tuple[AxisRole, ...], tuple[AxisRole, ...]]] = {}
  buf_producer: dict[int, str] = {}
  buf_exactness: dict[int, Exactness] = {}
  buf_stability: dict[int, StabilityFacts] = {}
  all_op_kinds: set[str] = set()
  semirings: list[SemiringLaw] = []

  def expr_in_deps(e: ir.Expr) -> set[str]:
    out: set[str] = set()
    for v in ir.walk_expr(e):
      if isinstance(v, ir.Var) and v.uid in uid_to_in:
        out.update(uid_to_in[v.uid])
    return out

  def expr_ops(e: ir.Expr) -> set[str]:
    out: set[str] = set()
    for v in ir.walk_expr(e):
      if isinstance(v, ir.Var) and v.uid in uid_ops:
        out.update(uid_ops[v.uid])
    return out

  def walk_block(
    stmts: list[ir.Stmt],
    ambient_ops: set[str],
    ambient_deps: set[str],
    outer_coords: tuple[ir.Var, ...] = (),
    outer_defs: dict[int, ir.Expr] | None = None,
  ) -> None:
    cur_defs = dict(outer_defs) if outer_defs else {}
    for s in stmts:
      if isinstance(s, ir.Assign):
        uid_to_in[s.var.uid] = uid_to_in.get(s.var.uid, set()) | ambient_deps | expr_in_deps(s.value)
        uid_ops[s.var.uid] = uid_ops.get(s.var.uid, set()) | ambient_ops | expr_ops(s.value)
        if is_pure_expr(s.value):
          cur_defs[s.var.uid] = s.value
        else:
          cur_defs.pop(s.var.uid, None)
      elif isinstance(s, ir.Alloc):
        uid_to_in[s.var.uid] = set(ambient_deps) | expr_in_deps(s.count)
        uid_ops[s.var.uid] = set(ambient_ops)
      elif isinstance(s, ir.Store):
        if isinstance(s.buf, ir.Var):
          uid_to_in.setdefault(s.buf.uid, set()).update(ambient_deps | expr_in_deps(s.value) | expr_in_deps(s.index))
          uid_ops.setdefault(s.buf.uid, set()).update(ambient_ops | expr_ops(s.value) | expr_ops(s.index))
      elif isinstance(s, ir.IndexMap):
        all_op_kinds.add("IndexMap")
        walk_block(s.body, ambient_ops | {"IndexMap"}, ambient_deps, (*outer_coords, *s.index), cur_defs)
        # Analyze axis roles for stores directly inside this IndexMap
        has_red = any(isinstance(sub, ir.IndexReduce) for sub in s.body)
        has_scan = any(isinstance(sub, ir.IndexScan) for sub in s.body)
        rank = len(s.index)
        for sub in s.body:
          if isinstance(sub, ir.Store) and isinstance(sub.buf, ir.Var):
            buid = sub.buf.uid
            buf_producer[buid] = (
              "IndexMap+IndexReduce" if has_red else ("IndexMap+IndexScan" if has_scan else "IndexMap")
            )
            if buid not in buf_axis_roles:
              pw = tuple(AxisRole(i, "pointwise") for i in range(rank))
              buf_axis_roles[buid] = (pw, ())
      elif isinstance(s, ir.IndexReduce):
        all_op_kinds.add("IndexReduce")
        red_coords = (*outer_coords, *s.index)
        walk_block(s.body, ambient_ops | {"IndexReduce"}, ambient_deps, red_coords, cur_defs)
        local_defs = dict(cur_defs)
        for t in s.body:
          if isinstance(t, ir.Assign):
            if is_pure_expr(t.value):
              local_defs[t.var.uid] = t.value
            else:
              local_defs.pop(t.var.uid, None)
          elif not isinstance(t, (ir.Comment, ir.Check, ir.ReleaseScope, ir.Incref, ir.Release)):
            for sub_t in ir.walk_stmts([t]):
              for d in ir.stmt_defs(sub_t):
                local_defs.pop(d.uid, None)
        for f in s.folds:
          deps = ambient_deps | expr_in_deps(f.value)
          for cy in f.carries:
            deps |= expr_in_deps(cy.value)
          for t in ir.walk_stmts(s.body):
            for e in ir.stmt_exprs(t):
              deps |= expr_in_deps(e)
          uid_to_in[f.result.uid] = deps
          uid_ops[f.result.uid] = ambient_ops | {"IndexReduce"}
          for cy in f.carries:
            uid_to_in[cy.result.uid] = deps
            uid_ops[cy.result.uid] = ambient_ops | {"IndexReduce"}
          # Check for distributive semiring inside this reduction using complete pairwise expression
          sr = infer_reduction_semiring_ir(f, f.value, local_defs, f.result.type, coord_vars=red_coords)
          if sr is not None and sr not in semirings:
            semirings.append(sr)
      elif isinstance(s, ir.IndexScan):
        all_op_kinds.add("IndexScan")
        walk_block(s.body, ambient_ops | {"IndexScan"}, ambient_deps)
        deps = ambient_deps | expr_in_deps(s.fold.value)
        for t in ir.walk_stmts(s.body):
          for e in ir.stmt_exprs(t):
            deps |= expr_in_deps(e)
        uid_to_in[s.fold.result.uid] = deps
        uid_ops[s.fold.result.uid] = ambient_ops | {"IndexScan"}
        for cy in s.fold.carries:
          uid_to_in[cy.result.uid] = deps
          uid_ops[cy.result.uid] = ambient_ops | {"IndexScan"}
        walk_block(s.emit, ambient_ops | {"IndexScan"}, deps)
        for sub in s.emit:
          if isinstance(sub, ir.Store) and isinstance(sub.buf, ir.Var):
            buf_producer[sub.buf.uid] = "IndexScan"
            buf_axis_roles[sub.buf.uid] = ((), (AxisRole(0, "scan"),))
      elif isinstance(s, ir.IndexScatter):
        all_op_kinds.add("IndexScatter")
        walk_block(s.body, ambient_ops | {"IndexScatter"}, ambient_deps)
      elif isinstance(s, ir.IndexFilter):
        all_op_kinds.add("IndexFilter")
        walk_block(s.body, ambient_ops | {"IndexFilter"}, ambient_deps)
        uid_to_in[s.out.uid] = ambient_deps | expr_in_deps(s.keep)
        uid_ops[s.out.uid] = ambient_ops | {"IndexFilter"}
        buf_producer[s.out.uid] = "IndexFilter"
        buf_axis_roles[s.out.uid] = ((), (AxisRole(0, "indirect"),))
      elif isinstance(s, ir.IndexExpand):
        all_op_kinds.add("IndexExpand")
        walk_block(s.count_body, ambient_ops | {"IndexExpand"}, ambient_deps)
        walk_block(s.emit_body, ambient_ops | {"IndexExpand"}, ambient_deps)
      elif isinstance(s, ir.IndexWavefront):
        all_op_kinds.add("IndexWavefront")
        walk_block(s.body, ambient_ops | {"IndexWavefront"}, ambient_deps)
      elif isinstance(s, ir.ForRange):
        all_op_kinds.add("ForRange")
        walk_block(s.body, ambient_ops | {"ForRange"}, ambient_deps)
        for sub_s in ir.walk_stmts([s]):
          for d in ir.stmt_defs(sub_s):
            cur_defs.pop(d.uid, None)
      elif isinstance(s, ir.While):
        all_op_kinds.add("While")
        walk_block(s.body, ambient_ops | {"While"}, ambient_deps)
        for sub_s in ir.walk_stmts([s]):
          for d in ir.stmt_defs(sub_s):
            cur_defs.pop(d.uid, None)
      elif isinstance(s, ir.If):
        cdeps = ambient_deps | expr_in_deps(s.cond)
        walk_block(s.then, ambient_ops, cdeps)
        walk_block(s.orelse, ambient_ops, cdeps)
        for sub_s in ir.walk_stmts([s]):
          for d in ir.stmt_defs(sub_s):
            cur_defs.pop(d.uid, None)
      elif isinstance(s, (ir.ParLoop, ir.CallSub)):
        for sub_s in ir.walk_stmts([s]):
          for d in ir.stmt_defs(sub_s):
            cur_defs.pop(d.uid, None)

  walk_block(fn.body, set(), set())

  # Refine matrix/contraction axis roles using _match_matrix_ops_in_function
  mat_terms = _match_matrix_ops_in_function(fn, param_buf_paths)
  for buid, mt in mat_terms.items():
    pw = tuple(AxisRole(ax, "pointwise") for ax in mt.pointwise_axes)
    cr = tuple(AxisRole(ax, "contraction") for ax in mt.core_axes)
    buf_axis_roles[buid] = (pw, cr)

  # Detect shared intermediate buffers consumed by >= 2 outputs
  buf_readers: dict[int, set[int]] = defaultdict(set)
  for stmt in fn.body:
    if isinstance(stmt, ir.IndexMap):
      stores = [s for s in stmt.body if isinstance(s, ir.Store) and isinstance(s.buf, ir.Var)]
      written = {st.buf.uid for st in stores}
      loaded = {
        e.buf.uid
        for sub in ir.walk_stmts(stmt.body)
        for ex in ir.stmt_exprs(sub)
        for e in ir.walk_expr(ex)
        if isinstance(e, ir.Load) and isinstance(e.buf, ir.Var) and e.buf.uid in buf_producer
      }
      for lbuf in loaded:
        buf_readers[lbuf].update(written)

  return (
    uid_to_in,
    uid_ops,
    buf_axis_roles,
    buf_producer,
    buf_readers,
    buf_exactness,
    buf_stability,
    frozenset(all_op_kinds),
    tuple(semirings),
    mat_terms,
  )


def _extract_combiner_from_function(
  fn: ir.Function,
  input_leaves: list[tuple[str, Any, int]],
  output_paths: list[str],
  mat_terms: dict[int, _MatTerm],
) -> tuple[CoupledGroupLaw, ...] | None:
  """Detect combiner shape (`2*k` matching inputs -> `k` outputs) and prove its algebraic laws.

  Container-transparent: works identically whether the `2*k` inputs arrived as
  two records `(s1, s2)`, two tuples `((a1, b1), (a2, b2))`, or `2*k` loose
  scalar/array variables!
  """
  k = len(fn.results)
  if k == 0 or len(input_leaves) != 2 * k:
    return None

  left_params = [p for _, p, _ in input_leaves[:k]]
  right_params = [p for _, p, _ in input_leaves[k:]]
  left_paths = [path for path, _, _ in input_leaves[:k]]
  right_paths = [path for path, _, _ in input_leaves[k:]]

  # Case A: Pure scalar combiner (all k inputs on each side are scalars, all k results are scalars)
  if (
    all(isinstance(p, ir.Var) for p in left_params)
    and all(isinstance(p, ir.Var) for p in right_params)
    and all(isinstance(r, ir.Expr) for r in fn.results)
    and all(lp.type.strong is rp.type.strong for lp, rp in zip(left_params, right_params, strict=True))
    and all(r.type.strong is lp.type.strong for r, lp in zip(fn.results, left_params, strict=True))
  ):
    l_vars = list(left_params)
    r_vars = list(right_params)
    r_exprs = list(fn.results)
    # Strip trailing ReleaseScope/Comment/Incref statements
    body = [s for s in fn.body if not isinstance(s, (ir.ReleaseScope, ir.Comment, ir.Incref, ir.Release))]
    return analyze_combiner_ir(body, l_vars, r_vars, r_exprs, leaf_paths=tuple(output_paths))

  # Case B: Array-valued combiner (either pointwise-lifted scalar combiner OR batched matrix combiner!)
  if (
    all(isinstance(p, ir.ArrayParam) for p in left_params)
    and all(isinstance(p, ir.ArrayParam) for p in right_params)
    and all(isinstance(r, ir.ArrayResult) for r in fn.results)
    and all(
      lp.buf.type.elt is rp.buf.type.elt and len(lp.shape) == len(rp.shape)
      for lp, rp in zip(left_params, right_params, strict=True)
    )
    and all(
      r.elt is lp.buf.type.elt and len(r.shape) == len(lp.shape) for r, lp in zip(fn.results, left_params, strict=True)
    )
  ):
    # B1: Check batched matrix / semidirect matrix-vector combiner (e.g. A2 @ A1, A2 @ b1 + b2)
    out_mat_terms = [mat_terms.get(r.buf.uid) if isinstance(r.buf, ir.Var) else None for r in fn.results]
    if all(t is not None for t in out_mat_terms):
      mat_laws = _prove_matrix_combiner_law(
        left_paths,
        right_paths,
        output_paths,
        out_mat_terms,
        [str(r.elt) for r in fn.results],
      )
      if mat_laws is not None:
        return mat_laws

    # B2: Peel off pointwise/broadcast axes from elementwise IndexMap(s) to extract the scalar core combiner!
    return _extract_pointwise_array_combiner(fn, left_params, right_params, output_paths)

  # Case C: Mixed scalar + array state (e.g. FlashState with scalar or lower-rank (m, l) and higher-rank O!)
  if all(
    type(lp) is type(rp)
    and (
      (isinstance(lp, ir.Var) and lp.type is rp.type)
      or (isinstance(lp, ir.ArrayParam) and lp.buf.type.elt is rp.buf.type.elt and len(lp.shape) == len(rp.shape))
    )
    for lp, rp in zip(left_params, right_params, strict=True)
  ):
    return _extract_pointwise_array_combiner(fn, left_params, right_params, output_paths)

  return None


def _extract_pointwise_array_combiner(
  fn: ir.Function,
  left_params: list,
  right_params: list,
  output_paths: list[str],
) -> tuple[CoupledGroupLaw, ...] | None:
  """Peel pointwise/broadcast axes from pure IndexMap array computations to prove the scalar core combiner."""
  k = len(left_params)
  if len(fn.results) != k:
    return None

  # Map each input ArrayParam buf UID -> fresh scalar core Var, and ScalarParam var UID -> itself
  buf_to_core_var: dict[int, ir.Var] = {}
  left_core: list[ir.Var] = []
  right_core: list[ir.Var] = []
  for lp, rp in zip(left_params, right_params, strict=True):
    if isinstance(lp, ir.Var):
      left_core.append(lp)
      right_core.append(rp)
    elif isinstance(lp, ir.ArrayParam):
      lv = ir.Var(f"a_{lp.buf.name}", lp.buf.type.elt)
      rv = ir.Var(f"b_{rp.buf.name}", rp.buf.type.elt)
      buf_to_core_var[lp.buf.uid] = lv
      buf_to_core_var[rp.buf.uid] = rv
      left_core.append(lv)
      right_core.append(rv)
    else:
      return None

  # Inline pure IndexMap bodies (no reductions/scans/scatters/stencils) into a single flat scalar core block!
  core_block: list[ir.Stmt] = []
  buf_to_expr: dict[int, ir.Expr] = dict(buf_to_core_var)
  shared_pw_rank: int | None = None

  def _replace_loads(e: ir.Expr) -> ir.Expr | None:
    if isinstance(e, ir.Load):
      if isinstance(e.buf, ir.Var) and e.buf.uid in buf_to_expr:
        return buf_to_expr[e.buf.uid]
      return None
    if isinstance(e, (ir.Var, ir.Const)):
      return e
    if isinstance(e, ir.Cast):
      a = _replace_loads(e.arg)
      return None if a is None else ir.Cast(a, e.type)
    if isinstance(e, ir.Prim):
      new_args = []
      for arg in e.args:
        na = _replace_loads(arg)
        if na is None:
          return None
        new_args.append(na)
      return ir.Prim(e.op, tuple(new_args), e.type)
    return None

  def _is_pointwise_load(load: ir.Load, map_idx: tuple[ir.Var, ...]) -> bool:
    """Verify a load is pointwise or broadcast (no stencil offsets or cross-axis shifts)."""
    if not isinstance(load.buf, ir.Var) or load.buf.uid not in buf_to_expr:
      return False
    # Reject non-pointwise stencil arithmetic like `i - 1` or `i + 1` on map index vars
    idx_uids = {v.uid for v in map_idx}
    for sub in ir.walk_expr(load.index):
      if isinstance(sub, ir.Prim) and sub.op in ("sub", "floordiv", "mod"):
        if any(isinstance(v, ir.Var) and v.uid in idx_uids for v in ir.walk_expr(sub)):
          return False
    return True

  for s in fn.body:
    if isinstance(s, (ir.Alloc, ir.Check, ir.Comment, ir.Incref, ir.Release, ir.ReleaseScope)):
      continue
    if isinstance(s, ir.Assign):
      if isinstance(s.var.type, ir.BufType):
        if isinstance(s.value, ir.Var) and s.value.uid in buf_to_expr:
          buf_to_expr[s.var.uid] = buf_to_expr[s.value.uid]
        continue
      ne = _replace_loads(s.value)
      if ne is None:
        return None
      core_block.append(ir.Assign(s.var, ne))
      continue
    if isinstance(s, ir.IndexMap):
      # Must be pure pointwise (no nested IndexReduce/IndexScan/ForRange/While)
      if any(
        isinstance(sub, (ir.IndexReduce, ir.IndexScan, ir.IndexScatter, ir.IndexFilter, ir.ForRange, ir.While))
        for sub in ir.walk_stmts(s.body)
      ):
        return None
      rank = len(s.index)
      shared_pw_rank = rank if shared_pw_rank is None else min(shared_pw_rank, rank)
      for sub in s.body:
        if isinstance(sub, (ir.ReleaseScope, ir.Comment, ir.Check)):
          continue
        if isinstance(sub, ir.Assign):
          if isinstance(sub.var.type, ir.BufType):
            return None
          for e in ir.walk_expr(sub.value):
            if isinstance(e, ir.Load) and not _is_pointwise_load(e, s.index):
              return None
          ne = _replace_loads(sub.value)
          if ne is None:
            return None
          core_block.append(ir.Assign(sub.var, ne))
        elif isinstance(sub, ir.Store) and isinstance(sub.buf, ir.Var):
          for e in ir.walk_expr(sub.value):
            if isinstance(e, ir.Load) and not _is_pointwise_load(e, s.index):
              return None
          ne = _replace_loads(sub.value)
          if ne is None:
            return None
          v = ir.Var(f"core_{sub.buf.name}", ne.type)
          core_block.append(ir.Assign(v, ne))
          buf_to_expr[sub.buf.uid] = v
        elif isinstance(sub, ir.If):
          # Handle pure scalar If inside IndexMap
          def _rewrite_blk(blk: list[ir.Stmt]) -> list[ir.Stmt] | None:
            out_b: list[ir.Stmt] = []
            for st in blk:
              if isinstance(st, ir.Assign) and not isinstance(st.var.type, ir.BufType):
                ne2 = _replace_loads(st.value)
                if ne2 is None:
                  return None
                out_b.append(ir.Assign(st.var, ne2))
              elif isinstance(st, ir.If):
                nc2 = _replace_loads(st.cond)
                t2, e2 = _rewrite_blk(st.then), _rewrite_blk(st.orelse)
                if nc2 is None or t2 is None or e2 is None:
                  return None
                out_b.append(ir.If(nc2, t2, e2))
              elif isinstance(st, (ir.Comment, ir.Check)):
                continue
              else:
                return None
            return out_b

          nc = _replace_loads(sub.cond)
          t_b, e_b = _rewrite_blk(sub.then), _rewrite_blk(sub.orelse)
          if nc is None or t_b is None or e_b is None:
            return None
          core_block.append(ir.If(nc, t_b, e_b))
        else:
          return None
      continue
    return None

  out_exprs: list[ir.Expr] = []
  for r in fn.results:
    if isinstance(r, ir.Expr):
      out_exprs.append(r)
    elif isinstance(r, ir.ArrayResult) and isinstance(r.buf, ir.Var) and r.buf.uid in buf_to_expr:
      out_exprs.append(buf_to_expr[r.buf.uid])
    else:
      return None

  # Backward live-slice so dead stride/count shape computations are dropped before symbolic proof
  live: set[int] = {v.uid for e in out_exprs for v in ir.walk_expr(e) if isinstance(v, ir.Var)}
  sliced: list[ir.Stmt] = []
  for st in reversed(core_block):
    defs_in_st = {v.uid for sub in ir.walk_stmts([st]) for v in ir.stmt_defs(sub)}
    if defs_in_st & live:
      sliced.append(st)
      for sub in ir.walk_stmts([st]):
        for ex in ir.stmt_exprs(sub):
          for v in ir.walk_expr(ex):
            if isinstance(v, ir.Var):
              live.add(v.uid)
  sliced.reverse()

  pw_axes = tuple(range(shared_pw_rank)) if shared_pw_rank else ()
  return analyze_combiner_ir(
    sliced,
    left_core,
    right_core,
    out_exprs,
    leaf_paths=tuple(output_paths),
    pointwise_axes=pw_axes,
    core_axes=(),
  )


def summarize_function_ir(
  fn: ir.Function,
  names: tuple[str, ...],
  arg_keys: tuple,
  result_spec: tuple,
) -> FunctionAlgebraicSummary:
  """Build a complete `FunctionAlgebraicSummary` from elaborated operator IR."""
  inputs_summary, input_leaves = _key_to_input_leaves(names, arg_keys, fn.params)
  (
    uid_to_in,
    uid_ops,
    buf_axis_roles,
    buf_producer,
    buf_readers,
    _buf_ex,
    _buf_stab,
    all_op_kinds,
    semirings,
    mat_terms,
  ) = _analyze_function_dataflow(fn, input_leaves)

  # Build output ValueSummary tree mirroring result_spec
  r_idx = [0]
  output_paths: list[str] = []
  buf_to_out_paths: dict[int, list[str]] = defaultdict(list)

  def walk_res(spec: tuple, path: str) -> ValueSummary:
    tag = spec[0]
    if tag == "s":
      idx = r_idx[0]
      r_idx[0] += 1
      res = fn.results[idx]
      output_paths.append(path)
      deps = frozenset(uid_to_in.get(res.uid, set())) if isinstance(res, ir.Var) else frozenset()
      ops_used = frozenset(uid_ops.get(res.uid, set())) if isinstance(res, ir.Var) else frozenset()
      ex = Exactness.FP_REASSOC if (res.type.kind == "f" and "IndexReduce" in ops_used) else Exactness.EXACT
      return PrimarySummary(
        path=path,
        dtype=str(res.type),
        ndim=0,
        depends_on=deps,
        operator_kinds=ops_used,
        exactness=ex,
      )
    if tag == "a":
      idx = r_idx[0]
      r_idx[0] += 1
      res = fn.results[idx]
      assert isinstance(res, ir.ArrayResult)
      output_paths.append(path)
      buid = res.buf.uid if isinstance(res.buf, ir.Var) else -1
      buf_to_out_paths[buid].append(path)
      deps = frozenset(uid_to_in.get(buid, set()))
      ops_used = frozenset(uid_ops.get(buid, set()))
      if buid in buf_axis_roles:
        pw, cr = buf_axis_roles[buid]
      else:
        pw, cr = tuple(AxisRole(i, "pointwise") for i in range(len(res.shape))), ()
      ex = (
        Exactness.FP_REASSOC if (res.elt.kind == "f" and (ops_used & {"IndexReduce", "IndexScan"})) else Exactness.EXACT
      )
      return PrimarySummary(
        path=path,
        dtype=str(res.elt),
        ndim=len(res.shape),
        pointwise_axes=pw,
        core_axes=cr,
        depends_on=deps,
        operator_kinds=ops_used,
        exactness=ex,
      )
    if tag == "n":
      return StaticSummary(path=path, value=None)
    if tag == "static":
      return StaticSummary(path=path, value=spec[1])
    if tag == "t":
      items = tuple(walk_res(ch, f"{path}[{i}]") for i, ch in enumerate(spec[1:]))
      return TupleSummary(path=path, items=items)
    if tag == "rec":
      rec: Record = spec[1]
      inner = spec[2]
      inner_specs = inner[1:] if inner[0] == "t" else (inner,)
      fields_map: dict[str, ValueSummary] = {}
      for fname, fspec in zip(rec.names, inner_specs, strict=True):
        fields_map[fname] = walk_res(fspec, f"{path}.{fname}")
      invs = _detect_record_invariants(rec.cls, fields_map)
      return RecordSummary(path=path, record_type=rec.cls, fields=fields_map, invariants=invs)
    if tag == "r":
      idx0 = r_idx[0]
      r_idx[0] += 3
      items = tuple(PrimarySummary(path=f"{path}.{nm}", dtype="int64", ndim=0) for nm in ("start", "stop", "step"))
      for nm in ("start", "stop", "step"):
        output_paths.append(f"{path}.{nm}")
      _ = idx0
      return TupleSummary(path=path, items=items)
    return StaticSummary(path=path, value=spec)

  out_summary = walk_res(result_spec, "out")

  # Collect shared intermediates across sibling outputs
  shared: list[SharedIntermediate] = []
  for buid, reader_bufs in buf_readers.items():
    consumers: list[str] = []
    for rb in sorted(reader_bufs):
      consumers.extend(buf_to_out_paths.get(rb, ()))
    if len(consumers) >= 2:
      shared.append(SharedIntermediate(buf_producer.get(buid, "IndexMap"), tuple(sorted(set(consumers)))))

  # Infer combiner laws if the function has combiner shape (2*k -> k)
  combiner_laws = _extract_combiner_from_function(fn, input_leaves, output_paths, mat_terms) or ()

  # Project coupled_groups and shared_intermediates onto the root container summary
  if isinstance(out_summary, TupleSummary) and (combiner_laws or shared):
    out_summary = TupleSummary(
      path=out_summary.path,
      items=out_summary.items,
      coupled_groups=combiner_laws,
      shared_intermediates=tuple(shared),
    )
  elif isinstance(out_summary, RecordSummary) and (combiner_laws or shared):
    out_summary = RecordSummary(
      path=out_summary.path,
      record_type=out_summary.record_type,
      fields=out_summary.fields,
      coupled_groups=combiner_laws,
      shared_intermediates=tuple(shared),
      invariants=out_summary.invariants,
    )

  from .algebraic_graph import lift_algebraic_graph

  out_paths_by_uid: dict[int, str] = {}
  for res_item, opath in zip(fn.results, output_paths, strict=False):
    if isinstance(res_item, ir.ArrayResult) and isinstance(res_item.buf, ir.Var):
      out_paths_by_uid[res_item.buf.uid] = opath
    elif isinstance(res_item, ir.Var):
      out_paths_by_uid[res_item.uid] = opath
  alg_graph = lift_algebraic_graph(fn, input_leaves, out_paths_by_uid)

  return FunctionAlgebraicSummary(
    name=fn.name,
    inputs=inputs_summary,
    output=out_summary,
    combiner_laws=combiner_laws,
    semirings=semirings,
    shared_intermediates=tuple(shared),
    operator_kinds=all_op_kinds,
    graph=alg_graph,
  )


# ---------------------------------------------------------------------------
# Public entry point: inspect_algebraic_properties(fn, *args, **kwargs)
# (Elaborates to typed operator IR ONLY — zero JIT / C / CUDA compilation!)
# ---------------------------------------------------------------------------

_inspect_lock = threading.RLock()


def _unwrap_callable(fn: Any, n_args: int) -> pytypes.FunctionType:
  """Normalize plain Python functions, lambdas, `@par.jit` wrappers, or ufuncs into a FunctionType."""
  if hasattr(fn, "__parakeet_fn__"):
    fn = fn.__parakeet_fn__
  if isinstance(fn, pytypes.FunctionType):
    return fn
  if isinstance(fn, pytypes.MethodType):
    self_obj = fn.__self__
    underlying = fn.__func__
    if n_args == 1:
      return lambda a: underlying(self_obj, a)
    if n_args == 2:
      return lambda a, b: underlying(self_obj, a, b)
    return lambda *xs: underlying(self_obj, *xs)
  # NumPy ufunc or Parakeet prims.UFunc
  if callable(fn):
    if n_args == 1:
      return lambda a: fn(a)
    if n_args == 2:
      return lambda a, b: fn(a, b)
    if n_args == 3:
      return lambda a, b, c: fn(a, b, c)
    return lambda *xs: fn(*xs)
  raise TypeError(f"inspect_algebraic_properties expects a callable, got {type(fn).__name__}")


def _elaborate_no_jit(fn: pytypes.FunctionType, args: tuple, kwargs: dict):
  """Elaborate `fn` on example arguments to typed operator IR without compiling native code."""
  from ..backends.device import DeviceArray
  from ..frontend import signature as sig
  from ..frontend.elab import Elaborator, ElabState, Options, Restart

  bound = inspect.signature(fn).bind(*args, **kwargs)
  bound.apply_defaults()
  names = tuple(bound.arguments)
  values = list(bound.arguments.values())

  leaves: list = []
  fixups: list = []
  arg_keys = tuple(sig.classify(v, leaves, fixups) for v in values)
  fn_key = sig.classify(fn, leaves, fixups)
  cell_keys = fn_key[3] if isinstance(fn_key[3], tuple) else ()

  leaf_shapes = {
    i: (lv._host.shape if isinstance(lv, DeviceArray) else lv.shape)
    for i, lv in enumerate(leaves)
    if isinstance(lv, (np.ndarray, DeviceArray))
  }
  from ..config import config

  options = Options(
    bounds_check=False,
    parallel=True,
    fusion=True,
    tiling=False,
    blas=False,
    skip=tuple(sorted(config.skip_transforms)),
  )
  state = ElabState()

  def _rewrite_keys(ak, ck, static):
    if not static:
      return ak, ck
    pos = [0]
    a2 = tuple(sig.with_static_leaves(k, leaves, static, pos) for k in ak)
    c2 = tuple((n, sig.with_static_leaves(k, leaves, static, pos)) for n, k in ck)
    return a2, c2

  with _inspect_lock:
    while True:
      static = frozenset(state.static_leaves)
      ak2, ck2 = _rewrite_keys(arg_keys, cell_keys, static)
      try:
        elaborated = Elaborator(fn, (names, ak2, ck2), state, options, leaf_shapes=leaf_shapes).run()
        return elaborated, names, ak2
      except Restart:
        state.restarts += 1
        if state.restarts > 64:
          raise


def inspect_algebraic_properties(fn: Any, *example_args: Any, **example_kwargs: Any) -> FunctionAlgebraicSummary:
  """Infer algebraic properties and structural summaries for any Python function without JIT compilation.

  Works on plain Python functions, lambdas, `@par.jit` callables, NumPy /
  Parakeet ufuncs, and functions taking or returning scalars, NumPy arrays,
  tuples, dataclasses, `MaskedArray`s, `RaggedArray`s, `arrow.Table`s,
  or `DataFrame`s.
  """
  py_fn = _unwrap_callable(fn, len(example_args))
  elaborated, names, arg_keys = _elaborate_no_jit(py_fn, example_args, example_kwargs)
  summary = summarize_function_ir(elaborated.function, names, arg_keys, elaborated.result_spec)
  # Preserve user-facing name for lambdas/ufuncs
  display_name = getattr(fn, "__name__", summary.name)
  if display_name and display_name != summary.name:
    summary = FunctionAlgebraicSummary(
      name=display_name,
      inputs=summary.inputs,
      output=summary.output,
      combiner_laws=summary.combiner_laws,
      semirings=summary.semirings,
      shared_intermediates=summary.shared_intermediates,
      operator_kinds=summary.operator_kinds,
      graph=summary.graph,
    )
  return summary


# ---------------------------------------------------------------------------
# Post-specialization algebraic type signatures (AlgebraicSignature)
# ---------------------------------------------------------------------------


def _result_exprs(r: Any) -> Iterator[ir.Expr]:
  if isinstance(r, ir.Expr):
    yield r
  elif isinstance(r, ir.ArrayResult):
    if isinstance(r.offset, ir.Expr):
      yield r.offset
    for d in r.shape:
      if isinstance(d, ir.Expr):
        yield d
    if r.strides is not None:
      for s in r.strides:
        if isinstance(s, ir.Expr):
          yield s


def has_impure_rtcall(fn: ir.Function) -> bool:
  """Return `True` if `fn` or any nested subfunction contains an impure `RtCall`.

  Purity is determined solely from the IR node's `expr.pure` attribute (never
  a hardcoded allowlist or blocklist of runtime call names).
  """
  visited: set[int] = set()

  def _scan(f: ir.Function) -> bool:
    fid = id(f)
    if fid in visited:
      return False
    visited.add(fid)
    for st in ir.walk_stmts(f.body):
      for ex in ir.stmt_exprs(st):
        for node in ir.walk_expr(ex):
          if isinstance(node, ir.RtCall) and not node.pure:
            return True
    for r in f.results:
      for ex in _result_exprs(r):
        for node in ir.walk_expr(ex):
          if isinstance(node, ir.RtCall) and not node.pure:
            return True
    return any(_scan(sub) for sub in f.subfunctions)

  return _scan(fn)


def _expr_node_count(e: ir.Expr, limit: int) -> int:
  count = 0
  for _ in ir.walk_expr(e):
    count += 1
    if count > limit:
      return count
  return count


def _subst_scalar_expr(
  expr: ir.Expr,
  env: dict[int, ir.Expr | None],
  init_uids: frozenset[int] | set[int],
  *,
  max_nodes: int = 256,
) -> ir.Expr | None:
  """Substitute reaching definitions from `env` into scalar `expr`.

  Returns `None` if `expr` references an unresolved/invalidated variable,
  loads from memory, invokes an impure `RtCall`, or exceeds `max_nodes`.
  """
  budget = [max_nodes]

  def _go(e: ir.Expr) -> ir.Expr | None:
    budget[0] -= 1
    if budget[0] < 0:
      return None
    if isinstance(e, ir.Const):
      return e
    if isinstance(e, ir.Var):
      if e.uid in init_uids:
        return e
      val = env.get(e.uid)
      if val is None:
        return None
      cost = _expr_node_count(val, budget[0] + 1) - 1
      budget[0] -= cost
      if budget[0] < 0:
        return None
      return val
    if isinstance(e, ir.Cast):
      arg = _go(e.arg)
      if arg is None:
        return None
      return e if arg is e.arg else ir.Cast(arg, e.type)
    if isinstance(e, ir.Prim):
      args: list[ir.Expr] = []
      changed = False
      for a in e.args:
        na = _go(a)
        if na is None:
          return None
        if na is not a:
          changed = True
        args.append(na)
      return ir.Prim(e.op, tuple(args), e.type) if changed else e
    if isinstance(e, ir.RtCall):
      if not e.pure:
        return None
      args = []
      changed = False
      for a in e.args:
        na = _go(a)
        if na is None:
          return None
        if na is not a:
          changed = True
        args.append(na)
      return ir.RtCall(e.name, tuple(args), e.type, pure=True) if changed else e
    return None

  return _go(expr)


def _resolve_scalar_reaching_defs(
  stmts: Sequence[ir.Stmt],
  params: Sequence[ir.Var],
  *,
  max_nodes: int = 256,
) -> tuple[list[ir.Var], dict[int, ir.Expr | None]]:
  """Forward control-flow-sound reaching-definition analysis for scalar IR blocks.

  Assigns each entry parameter a fresh immutable symbolic `ir.Var` so
  reassignments to parameter variables (in straight-line code, branches, or
  loops) are never confused with the original entry value.
  """
  init_params = [ir.Var(p.name, p.type) for p in params]
  init_uids = frozenset(ip.uid for ip in init_params)
  init_env: dict[int, ir.Expr | None] = {p.uid: ip for p, ip in zip(params, init_params, strict=True)}

  def _walk(block: Sequence[ir.Stmt], cur_env: dict[int, ir.Expr | None]) -> tuple[dict[int, ir.Expr | None], bool]:
    for st in block:
      if isinstance(st, (ir.Comment, ir.ReleaseScope, ir.Incref, ir.Release, ir.Check)):
        continue
      if isinstance(st, (ir.Break, ir.Continue)):
        return cur_env, False
      if isinstance(st, ir.Assign):
        if isinstance(st.var.type, ir.BufType):
          cur_env[st.var.uid] = None
        else:
          cur_env[st.var.uid] = _subst_scalar_expr(st.value, cur_env, init_uids, max_nodes=max_nodes)
      elif isinstance(st, ir.If):
        t_env, t_ft = _walk(st.then, dict(cur_env))
        e_env, e_ft = _walk(st.orelse, dict(cur_env))
        if not t_ft and not e_ft:
          return cur_env, False
        if t_ft and not e_ft:
          cur_env = t_env
        elif e_ft and not t_ft:
          cur_env = e_env
        else:
          merged: dict[int, ir.Expr | None] = {}
          for uid in set(t_env) | set(e_env):
            tv = t_env.get(uid)
            ev = e_env.get(uid)
            if tv is not None and ev is not None and _expr_struct_key(tv) == _expr_struct_key(ev):
              merged[uid] = tv
            else:
              merged[uid] = None
          cur_env = merged
      else:
        for sub in ir.walk_stmts([st]):
          for d in ir.stmt_defs(sub):
            cur_env[d.uid] = None
    return cur_env, True

  final_env, _ = _walk(stmts, init_env)
  return init_params, final_env


def collect_operator_folds(fn: ir.Function) -> tuple[tuple[str, Any, tuple[ir.Stmt, ...]], ...]:
  """Collect lightweight immutable references to data-parallel operator folds in `fn`.

  Runs in O(statements) with zero algebraic analysis so `pipeline.py` can snapshot
  pre-lowering operators at essentially zero compile-time cost for lazy
  `algebraic_signature` inspection.
  """
  records: list[tuple[str, Any, tuple[ir.Stmt, ...]]] = []

  def _scan(f: ir.Function) -> None:
    for s in ir.walk_stmts(f.body):
      if isinstance(s, ir.IndexReduce):
        body_t = tuple(s.body)
        for fld in s.folds:
          records.append(("IndexReduce", fld, body_t))
      elif isinstance(s, ir.IndexScan):
        records.append(("IndexScan", s.fold, tuple(s.body)))
      elif isinstance(s, ir.IndexScatter):
        body_t = tuple(s.body)
        for upd in s.updates:
          if upd.op == "fold_carry":
            continue
          records.append(("IndexScatter", upd, body_t))
      elif isinstance(s, ir.IndexWavefront):
        records.append(("IndexWavefront", s, tuple(s.body)))
    for sub in f.subfunctions:
      _scan(sub)

  _scan(fn)
  return tuple(records)


def _format_ir_param_type(p: ir.Var | ir.ArrayParam) -> str:
  if isinstance(p, ir.ArrayParam):
    elt_name = p.buf.type.elt.strong.name if isinstance(p.buf.type, ir.BufType) else p.buf.type.strong.name
    dims = ", ".join("N" for _ in p.shape)
    return f"{elt_name}[{dims}]"
  if isinstance(p.type, ir.BufType):
    return f"buf[{p.type.elt.strong.name}]"
  return p.type.strong.name


def _format_ir_result_type(r: ir.Expr | ir.ArrayResult) -> str:
  if isinstance(r, ir.ArrayResult):
    dims = ", ".join("N" for _ in r.shape)
    return f"{r.elt.strong.name}[{dims}]"
  if isinstance(r.type, ir.BufType):
    return f"buf[{r.type.elt.strong.name}]"
  return r.type.strong.name


def _format_result_spec(result_spec: tuple, results: Sequence[ir.Expr | ir.ArrayResult]) -> tuple[str, ...]:
  idx = [0]

  def _walk(spec: tuple) -> str:
    tag = spec[0]
    if tag == "s":
      r = results[idx[0]]
      idx[0] += 1
      return _format_ir_result_type(r)
    if tag == "a":
      r = results[idx[0]]
      idx[0] += 1
      return _format_ir_result_type(r)
    if tag == "n":
      return "None"
    if tag == "static":
      return f"Static({spec[1]!r})"
    if tag == "t":
      return "(" + ", ".join(_walk(ch) for ch in spec[1:]) + ")"
    if tag == "rec":
      rec: Record = spec[1]
      inner = spec[2]
      inner_specs = inner[1:] if inner[0] == "t" else (inner,)
      fields_s = ", ".join(f"{nm}: {_walk(fs)}" for nm, fs in zip(rec.names, inner_specs, strict=True))
      return f"{rec.cls.__name__}({fields_s})"
    if tag == "r":
      idx[0] += 3
      return "range"
    return str(spec)

  if not result_spec:
    return tuple(_format_ir_result_type(r) for r in results)
  if result_spec[0] == "n":
    return ()
  return (_walk(result_spec),)


def _profile_operator_record(
  op_kind: str,
  item: Any,
  body: Sequence[ir.Stmt],
  *,
  fast_math: bool = False,
) -> OperatorAlgebraicProfile:
  if op_kind in ("IndexReduce", "IndexScan") and isinstance(item, ir.Fold):
    fs = analyze_fold_properties(item, body, fast_math=fast_math)
    field_dts = tuple(t.strong.name for t in (item.a.type, *(c.a.type for c in item.carries)))
    dt_s = field_dts[0] if len(field_dts) == 1 else f"({', '.join(field_dts)})"
    op_nm = fs.canonical_op or (item.op if item.op and item.op != "structured" else "custom")
    return OperatorAlgebraicProfile(
      op_kind=op_kind,
      op_name=op_nm,
      dtype=dt_s,
      associative=fs.associative,
      commutative=fs.commutative,
      idempotent=fs.idempotent,
      identity=fs.identity,
      absorbing=fs.absorbing,
      monoid_kind=fs.monoid_kind,
      is_multi_field=fs.is_multi_field,
      field_dtypes=field_dts,
      caveats=fs.caveats,
      counterexample=fs.counterexample,
    )

  if op_kind == "IndexScatter" and isinstance(item, ir.ScatterUpdate):
    if item.op == "fold" and item.fold is not None:
      fs = analyze_fold_properties(item.fold, body, fast_math=fast_math)
      field_dts = tuple(t.strong.name for t in (item.fold.a.type, *(c.a.type for c in item.fold.carries)))
      dt_s = field_dts[0] if len(field_dts) == 1 else f"({', '.join(field_dts)})"
      op_nm = fs.canonical_op or (item.fold.op if item.fold.op and item.fold.op != "structured" else "custom")
      return OperatorAlgebraicProfile(
        op_kind="IndexScatter",
        op_name=op_nm,
        dtype=dt_s,
        associative=fs.associative,
        commutative=fs.commutative,
        idempotent=fs.idempotent,
        identity=fs.identity,
        absorbing=fs.absorbing,
        monoid_kind=fs.monoid_kind,
        is_multi_field=fs.is_multi_field,
        field_dtypes=field_dts,
        caveats=fs.caveats,
        counterexample=fs.counterexample,
      )
    elt = item.buf.type.elt if isinstance(item.buf.type, ir.BufType) else item.buf.type
    dt_s = elt.strong.name
    if item.op == "assign":
      return OperatorAlgebraicProfile(
        op_kind="IndexScatter",
        op_name="assign",
        dtype=dt_s,
        associative=PropertyProof(True, "exact", (), "axiom", "right-zero"),
        commutative=PropertyProof(False, "exact", (), "axiom", "order-dependent"),
        idempotent=PropertyProof(True, "exact", (), "axiom"),
        identity=None,
        absorbing=None,
        monoid_kind="semigroup",
        field_dtypes=(dt_s,),
      )
    ax = lookup_primitive_axiom(item.op, elt, fast_math=fast_math)
    if ax is not None:
      mk = _classify_monoid_kind(
        ax.associative.holds,
        ax.commutative.holds,
        ax.idempotent.holds,
        ax.identity is not None,
      )
      cavs = _merge_caveats(
        ax.associative.caveats,
        ax.commutative.caveats,
        ax.idempotent.caveats,
        ax.identity.caveats if ax.identity is not None else (),
        ax.absorbing.caveats if ax.absorbing is not None else (),
      )
      return OperatorAlgebraicProfile(
        op_kind="IndexScatter",
        op_name=item.op,
        dtype=dt_s,
        associative=ax.associative,
        commutative=ax.commutative,
        idempotent=ax.idempotent,
        identity=ax.identity,
        absorbing=ax.absorbing,
        monoid_kind=mk,
        field_dtypes=(dt_s,),
        caveats=cavs,
      )
    return OperatorAlgebraicProfile(
      op_kind="IndexScatter",
      op_name=item.op,
      dtype=dt_s,
      associative=PropertyProof(item.associative, "unknown", (), "scatter_attr"),
      commutative=PropertyProof(item.commutative, "unknown", (), "scatter_attr"),
      idempotent=PropertyProof(False, "unknown", (), "scatter_attr"),
      monoid_kind="semigroup" if item.associative else "non_associative",
      field_dtypes=(dt_s,),
    )

  if op_kind == "IndexWavefront":
    return OperatorAlgebraicProfile(
      op_kind="IndexWavefront",
      op_name="wavefront",
      dtype="state",
      associative=PropertyProof(False, "unknown", (), "wavefront", "grid-dependent recurrence"),
      commutative=PropertyProof(False, "unknown", (), "wavefront"),
      idempotent=PropertyProof(False, "unknown", (), "wavefront"),
      monoid_kind="non_associative",
    )

  # ParLoop fallback
  return OperatorAlgebraicProfile(
    op_kind=op_kind,
    op_name=str(item),
    dtype="scalar",
    associative=PropertyProof(False, "unknown", (), "parloop"),
    commutative=PropertyProof(False, "unknown", (), "parloop"),
    idempotent=PropertyProof(False, "unknown", (), "parloop"),
    monoid_kind="non_associative",
  )


def _probe_unary_homomorphisms(
  f_expr: ir.Expr,
  x_var: ir.Var,
  scalar_body: list[ir.Stmt],
  *,
  fast_math: bool = False,
) -> tuple[HomomorphismLaw, ...]:
  """Probe standard monoid homomorphisms `f(a ⊕_in b) == f(a) ⊕_out f(b)` for a unary scalar IR function."""
  elt_in = x_var.type.strong
  elt_out = f_expr.type.strong
  pairs: list[tuple[str, str]] = []
  if elt_in.kind in ("i", "u", "f") and elt_out.kind in ("i", "u", "f"):
    pairs.extend(
      [
        ("add", "add"),
        ("mul", "mul"),
        ("max", "max"),
        ("min", "min"),
        ("add", "mul"),
        ("mul", "add"),
        ("min", "max"),
        ("max", "min"),
      ]
    )
    if elt_in.kind in ("i", "u") and elt_out.kind in ("i", "u"):
      pairs.extend([("bitand", "bitand"), ("bitor", "bitor"), ("bitxor", "bitxor")])
  elif elt_in.kind == "b" and elt_out.kind == "b":
    pairs.extend([("and", "and"), ("or", "or"), ("and", "or"), ("or", "and")])

  def _prim_fold(op: str, tp: ScalarType) -> ir.Fold:
    a, b, r = ir.Var("ha", tp), ir.Var("hb", tp), ir.Var("hr", tp)
    return ir.Fold(r, a, a, b, [], ops.prim(op, (a, b), tp), init=None, op=op)

  found: list[HomomorphismLaw] = []
  seen: set[tuple[str, str]] = set()
  for in_op, out_op in pairs:
    if (in_op, out_op) in seen:
      continue
    if not is_associative_primitive(in_op, elt_in, fast_math=fast_math):
      continue
    if not is_associative_primitive(out_op, elt_out, fast_math=fast_math):
      continue
    try:
      law = infer_homomorphism_ir(
        f_expr,
        x_var,
        _prim_fold(in_op, elt_in),
        _prim_fold(out_op, elt_out),
        elt_in,
        elt_out,
        body_stmts=scalar_body,
      )
    except Exception:  # noqa: BLE001
      law = None
    if law is not None:
      seen.add((in_op, out_op))
      found.append(law)
  return tuple(found)


def _check_nonassoc_commutativity(
  block: list[ir.Stmt],
  left_vars: list[ir.Var],
  right_vars: list[ir.Var],
  out_exprs: list[ir.Expr],
  *,
  fast_math: bool = False,
) -> PropertyProof:
  """Check commutativity `F(a, b) == F(b, a)` even when associativity failed."""
  types = [v.type.strong for v in left_vars]
  has_float = any(t.kind == "f" for t in types)
  try:
    sym_a = [_sym_var_for_type(f"a_{i}", t) for i, t in enumerate(types)]
    sym_b = [_sym_var_for_type(f"b_{i}", t) for i, t in enumerate(types)]
    env_ab = {lv.uid: sa for lv, sa in zip(left_vars, sym_a, strict=True)}
    env_ab.update({rv.uid: sb for rv, sb in zip(right_vars, sym_b, strict=True)})
    env_ba = {lv.uid: sb for lv, sb in zip(left_vars, sym_b, strict=True)}
    env_ba.update({rv.uid: sa for rv, sa in zip(right_vars, sym_a, strict=True)})
    ab = _eval_ir_block_sym(block, env_ab, out_exprs)
    ba = _eval_ir_block_sym(block, env_ba, out_exprs)
    ok, _ = _sym_equiv_all_worlds(ab, ba)
    if ok:
      cavs = ("nan-payload",) if has_float else ()
      ex = ("fast_math" if fast_math else "float_approx") if has_float else "exact"
      return PropertyProof(True, ex, cavs, "symbolic_commutativity")
    return PropertyProof(False, "exact", (), "symbolic_commutativity")
  except _SymOverflow:
    return PropertyProof(False, "unknown", (), "symbolic_commutativity")


def analyze_function_algebraic_signature(
  fn: ir.Function,
  *,
  arg_types: Sequence[str] | None = None,
  return_types: Sequence[str] | None = None,
  result_spec: tuple | None = None,
  fast_math: bool = False,
  op_folds: Sequence[tuple[str, Any, Sequence[ir.Stmt]]] | None = None,
  display_name: str | None = None,
) -> AlgebraicSignature:
  """Compute a post-specialization `AlgebraicSignature` for an IR `Function`.

  Automatically classifies and analyzes:

  * **Binary combiners** (2 identical-typed scalar parameters OR 2 structurally identical
    multi-field scalar tuple/record parameters returning the same state type): associativity,
    commutativity, idempotence, identity, absorbing element, monoid classification, exactness,
    caveats, and concrete counterexamples when disproven.
  * **Unary / general scalar functions**: purity, sign, compositional monotonicity, and
    monoid homomorphisms/linearity.
  * **Array / operator-bearing functions**: purity, input mutation, exception capability, and
    per-operator `OperatorAlgebraicProfile` entries for every `IndexReduce`,
    `IndexScan`, `IndexScatter`, and `IndexWavefront` in the function.
  """
  name = display_name or fn.name
  arg_t = tuple(arg_types) if arg_types is not None else tuple(_format_ir_param_type(p) for p in fn.params)
  if return_types is not None:
    ret_t = tuple(return_types)
  elif result_spec is not None:
    ret_t = _format_result_spec(result_spec, fn.results)
  else:
    ret_t = tuple(_format_ir_result_type(r) for r in fn.results)

  # Purity, input mutation, and exception checks across fn + subfunctions
  in_buf_uids = {
    (p.buf.uid if isinstance(p, ir.ArrayParam) else p.uid)
    for p in fn.params
    if isinstance(p, ir.ArrayParam) or (isinstance(p, ir.Var) and isinstance(p.type, ir.BufType))
  }
  mutates_inputs = any(isinstance(p, ir.ArrayParam) and p.writes for p in fn.params)
  may_raise = False
  pre_lower_impure = getattr(fn, "_pre_lower_impure_rtcall", None)
  has_impure = bool(pre_lower_impure) if pre_lower_impure is not None else False
  scan_rtcalls = pre_lower_impure is None
  visited_subs: set[tuple[int, frozenset[int]]] = set()

  def _scan_effects(f: ir.Function, tracked_bufs: frozenset[int]) -> None:
    nonlocal mutates_inputs, may_raise, has_impure
    key = (id(f), tracked_bufs)
    if key in visited_subs:
      return
    visited_subs.add(key)
    for st in ir.walk_stmts(f.body):
      if isinstance(st, ir.Check):
        may_raise = True
      elif isinstance(st, ir.Store) and isinstance(st.buf, ir.Var) and st.buf.uid in tracked_bufs:
        mutates_inputs = True
      elif isinstance(st, ir.IndexScatter):
        for upd in st.updates:
          if upd.buf.uid in tracked_bufs:
            mutates_inputs = True
      elif isinstance(st, ir.CallSub) and 0 <= st.sub_idx < len(f.subfunctions):
        sub = f.subfunctions[st.sub_idx]
        sub_tracked: set[int] = set()
        for arg, param in zip(st.args, sub.params):
          if isinstance(arg, ir.Var) and arg.uid in tracked_bufs:
            if isinstance(param, ir.ArrayParam):
              if param.writes:
                mutates_inputs = True
              sub_tracked.add(param.buf.uid)
            elif isinstance(param, ir.Var):
              sub_tracked.add(param.uid)
        _scan_effects(sub, frozenset(sub_tracked))
      if scan_rtcalls:
        for ex in ir.stmt_exprs(st):
          for node in ir.walk_expr(ex):
            if isinstance(node, ir.RtCall) and not node.pure:
              has_impure = True
    if scan_rtcalls:
      for r in f.results:
        for ex in _result_exprs(r):
          for node in ir.walk_expr(ex):
            if isinstance(node, ir.RtCall) and not node.pure:
              has_impure = True
    for sub in f.subfunctions:
      _scan_effects(sub, frozenset())

  _scan_effects(fn, frozenset(in_buf_uids))
  pure = (not mutates_inputs) and (not has_impure)
  effect_caveats = ("impure-runtime-call",) if has_impure else ()

  # Operator profiles: prefer explicitly provided op_folds, else pre-lowering fn._op_folds, else walk IR
  raw_folds = op_folds if op_folds is not None else getattr(fn, "_op_folds", None)
  if not raw_folds:
    raw_folds = collect_operator_folds(fn)
  op_profiles = tuple(_profile_operator_record(k, it, b, fast_math=fast_math) for k, it, b in raw_folds)

  has_arrays = any(
    isinstance(p, ir.ArrayParam) or (isinstance(p, ir.Var) and isinstance(p.type, ir.BufType)) for p in fn.params
  ) or any(
    isinstance(r, ir.ArrayResult) or (isinstance(r, ir.Expr) and isinstance(r.type, ir.BufType)) for r in fn.results
  )
  if has_arrays or op_profiles:
    cavs = _merge_caveats(*(p.caveats for p in op_profiles), effect_caveats)
    return AlgebraicSignature(
      name=name,
      arg_types=arg_t,
      return_types=ret_t,
      kind="array_kernel",
      pure=pure,
      mutates_inputs=mutates_inputs,
      may_raise=may_raise,
      operators=op_profiles,
      caveats=cavs,
      fast_math=fast_math,
    )

  # Pure / general scalar function classification
  scalar_params = [p for p in fn.params if isinstance(p, ir.Var)]
  scalar_results = [r for r in fn.results if isinstance(r, ir.Expr)]
  scalar_body = [st for st in fn.body if not isinstance(st, (ir.Comment, ir.ReleaseScope, ir.Incref, ir.Release))]

  # 1. Binary combiner shape: 2*k scalar params -> k scalar results with matching dtypes
  k = len(scalar_results)
  if (
    k >= 1
    and len(scalar_params) == 2 * k
    and all(
      scalar_params[i].type.strong is scalar_params[k + i].type.strong
      and scalar_params[i].type.strong is scalar_results[i].type.strong
      for i in range(k)
    )
  ):
    left_vars = scalar_params[:k]
    right_vars = scalar_params[k:]
    nn_f = frozenset(i for i, v in enumerate(left_vars) if v.type.strong.kind == "u")
    laws = analyze_combiner_ir(scalar_body, left_vars, right_vars, scalar_results, nonneg_fields=nn_f)
    fs = _qualify_combiner_summary(
      scalar_body,
      left_vars,
      right_vars,
      scalar_results,
      laws,
      fast_math=fast_math,
      nonneg_fields=nn_f,
    )
    comm_p = fs.commutative
    if not fs.associative.holds:
      comm_p = _check_nonassoc_commutativity(scalar_body, left_vars, right_vars, scalar_results, fast_math=fast_math)
    return AlgebraicSignature(
      name=name,
      arg_types=arg_t,
      return_types=ret_t,
      kind="binary_combiner",
      pure=pure,
      mutates_inputs=mutates_inputs,
      may_raise=may_raise,
      associative=fs.associative,
      commutative=comm_p,
      idempotent=fs.idempotent,
      identity=fs.identity,
      absorbing=fs.absorbing,
      monoid_kind=fs.monoid_kind,
      counterexample=fs.counterexample,
      canonical_op=fs.canonical_op,
      combiner_laws=fs.laws,
      caveats=_merge_caveats(fs.caveats, comm_p.caveats if comm_p.holds else (), effect_caveats),
      fast_math=fast_math,
    )

  # 2. Unary scalar function: 1 scalar param -> 1 scalar result
  if len(scalar_params) == 1 and len(scalar_results) == 1:
    x_var = scalar_params[0]
    res_expr = scalar_results[0]
    init_params, reaching_env = _resolve_scalar_reaching_defs(scalar_body, [x_var])
    init_x = init_params[0]
    resolved_res = _subst_scalar_expr(res_expr, reaching_env, {init_x.uid})
    if resolved_res is not None:
      sign_p = infer_expr_sign_proof(resolved_res, fast_math=fast_math)
      mono_p = infer_expr_monotonicity(resolved_res, init_x.uid)
    else:
      sign_p = PropertyProof(False, "unknown", (), "ir_sign", "unknown")
      mono_p = PropertyProof(False, "unknown", (), "compositional_monotonicity", "unknown")
    homs = _probe_unary_homomorphisms(res_expr, x_var, scalar_body, fast_math=fast_math) if pure else ()
    cavs = _merge_caveats(sign_p.caveats if sign_p.holds else (), mono_p.caveats, effect_caveats)
    return AlgebraicSignature(
      name=name,
      arg_types=arg_t,
      return_types=ret_t,
      kind="unary_scalar",
      pure=pure,
      mutates_inputs=mutates_inputs,
      may_raise=may_raise,
      sign=sign_p.detail if sign_p.holds else None,
      sign_proof=sign_p,
      monotonicity=mono_p,
      homomorphisms=homs,
      caveats=cavs,
      fast_math=fast_math,
    )

  # 3. General scalar function
  sign_p_gen: PropertyProof | None = None
  if len(scalar_results) == 1:
    init_params, reaching_env = _resolve_scalar_reaching_defs(scalar_body, scalar_params)
    init_uids = {ip.uid for ip in init_params}
    resolved_gen = _subst_scalar_expr(scalar_results[0], reaching_env, init_uids)
    if resolved_gen is not None:
      sign_p_gen = infer_expr_sign_proof(resolved_gen, fast_math=fast_math)
    else:
      sign_p_gen = PropertyProof(False, "unknown", (), "ir_sign", "unknown")
  return AlgebraicSignature(
    name=name,
    arg_types=arg_t,
    return_types=ret_t,
    kind="scalar_function",
    pure=pure,
    mutates_inputs=mutates_inputs,
    may_raise=may_raise,
    sign=sign_p_gen.detail if (sign_p_gen is not None and sign_p_gen.holds) else None,
    sign_proof=sign_p_gen,
    caveats=_merge_caveats(sign_p_gen.caveats if (sign_p_gen is not None and sign_p_gen.holds) else (), effect_caveats),
    fast_math=fast_math,
  )
