"""Thin adapters for ``einops`` (``rearrange``, ``repeat``, ``reduce``) and ``opt_einsum``.

All operations lower directly onto Parakeet's core zero-copy views
(``reshape``, ``transpose``, ``expand_dims``, ``broadcast_to``) and general
data-parallel reductions (``IndexMap`` / ``IndexReduce``), with pure-NumPy
eager execution outside ``@par.jit`` so they work even when the optional
third-party ``einops`` or ``opt_einsum`` packages are not installed.
"""

from __future__ import annotations

import inspect
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np

from .. import prims
from ..errors import StaticValueError, TypeInferenceError
from ..syntax import ops
from ..syntax.ir import Const, Expr, Var
from ..syntax.ops import ONE, ZERO, I, cmp, iadd, idiv, imod, iprod
from ..syntax.values import CHEAP_COST, ArrayVal, ListVal, Partial, PyFunc, describe
from . import numpy_lib
from .core import build_map, reduce_values, register, sub_view

_ELLIPSIS = "..."


@dataclass(frozen=True)
class _ParsedSide:
  """One side (LHS or RHS) of an einops pattern.

  Each entry in ``groups`` is either:
  - ``_ELLIPSIS`` (the literal ``"..."`` marker), or
  - a ``tuple[str | int, ...]`` representing the atomic axes in that group
    (a single named axis is ``("b",)``, an anonymous unit axis ``1`` or ``()``
    is ``(1,)`` or ``()``, and a parenthesized composition ``(h d)`` is
    ``("h", "d")``).
  """

  groups: tuple[str | tuple[str | int, ...], ...]
  has_ellipsis: bool
  named_axes: tuple[str, ...]


@dataclass(frozen=True)
class _ParsedPattern:
  lhs: _ParsedSide
  rhs: _ParsedSide


def _parse_atom(token: str) -> str | int:
  if token.isdigit():
    val = int(token)
    if val < 1:
      raise ValueError(f"einops pattern: axis length literal must be >= 1, got {token!r}")
    return val
  if token.isidentifier():
    return token
  raise ValueError(f"einops pattern: invalid axis name {token!r}")


def _parse_side(side: str, *, allow_grouped_ellipsis: bool = False) -> _ParsedSide:
  groups: list[str | tuple[str | int, ...]] = []
  named: list[str] = []
  seen_named: set[str] = set()
  has_ellipsis = False

  i = 0
  n = len(side)
  while i < n:
    ch = side[i]
    if ch.isspace():
      i += 1
      continue
    if ch == "(":
      j = side.find(")", i + 1)
      if j == -1:
        raise ValueError(f"einops pattern: unmatched '(' in {side!r}")
      inner = side[i + 1 : j]
      if "(" in inner:
        raise ValueError(f"einops pattern: nested parentheses are not allowed in {side!r}")
      atoms: list[str | int] = []
      k = 0
      m = len(inner)
      while k < m:
        if inner[k].isspace():
          k += 1
          continue
        if inner.startswith("...", k):
          if not allow_grouped_ellipsis:
            raise ValueError(f"einops pattern: ellipsis '...' cannot appear inside parentheses in {side!r}")
          if has_ellipsis:
            raise ValueError(f"einops pattern: multiple ellipses '...' in {side!r}")
          if k + 3 < m and inner[k + 3] == ".":
            raise ValueError(f"einops pattern: invalid ellipsis in {side!r}")
          has_ellipsis = True
          atoms.append(_ELLIPSIS)
          k += 3
          continue
        if inner[k] == ".":
          raise ValueError(f"einops pattern: stray '.' in {side!r}")
        end = k
        while end < m and not inner[end].isspace() and inner[end] != ".":
          end += 1
        atom = _parse_atom(inner[k:end])
        if isinstance(atom, str):
          if atom in seen_named:
            raise ValueError(f"einops pattern: duplicate axis name {atom!r} in {side!r}")
          seen_named.add(atom)
          named.append(atom)
        atoms.append(atom)
        k = end
      groups.append(tuple(atoms))
      i = j + 1
      continue
    if ch == ")":
      raise ValueError(f"einops pattern: unmatched ')' in {side!r}")
    if side.startswith("...", i):
      if has_ellipsis:
        raise ValueError(f"einops pattern: multiple ellipses '...' in {side!r}")
      # Ensure not '....'
      if i + 3 < n and side[i + 3] == ".":
        raise ValueError(f"einops pattern: invalid ellipsis in {side!r}")
      has_ellipsis = True
      groups.append(_ELLIPSIS)
      i += 3
      continue
    if ch == ".":
      raise ValueError(f"einops pattern: stray '.' in {side!r}")
    j = i
    while j < n and not side[j].isspace() and side[j] not in "().":
      j += 1
    tok = side[i:j]
    atom = _parse_atom(tok)
    if isinstance(atom, str):
      if atom in seen_named:
        raise ValueError(f"einops pattern: duplicate axis name {atom!r} in {side!r}")
      seen_named.add(atom)
      named.append(atom)
    groups.append((atom,))
    i = j

  return _ParsedSide(tuple(groups), has_ellipsis, tuple(named))


def _parse_pattern(pattern: str) -> _ParsedPattern:
  if not isinstance(pattern, str):
    raise TypeError(f"einops pattern must be a string, got {type(pattern).__name__}")
  parts = pattern.split("->")
  if len(parts) != 2:
    raise ValueError(f"einops pattern must contain exactly one '->', got {pattern!r}")
  lhs = _parse_side(parts[0], allow_grouped_ellipsis=False)
  rhs = _parse_side(parts[1], allow_grouped_ellipsis=True)
  if rhs.has_ellipsis and not lhs.has_ellipsis:
    raise ValueError(f"einops pattern: '...' on right-hand side requires '...' on left-hand side in {pattern!r}")
  return _ParsedPattern(lhs, rhs)


def _validate_pattern(parsed: _ParsedPattern, mode: str, axes_keys: set[str], pattern: str) -> None:
  lhs_set = set(parsed.lhs.named_axes)
  rhs_set = set(parsed.rhs.named_axes)
  if mode in ("rearrange", "repeat") and parsed.lhs.has_ellipsis and not parsed.rhs.has_ellipsis:
    raise ValueError(f"einops {mode}: '...' on left-hand side must also appear on right-hand side in {pattern!r}")

  if mode == "rearrange":
    if lhs_set != rhs_set:
      extra_rhs = sorted(rhs_set - lhs_set)
      missing_rhs = sorted(lhs_set - rhs_set)
      raise ValueError(f"einops rearrange: axis mismatch in {pattern!r} (added={extra_rhs}, dropped={missing_rhs})")
    for g in parsed.lhs.groups:
      if isinstance(g, tuple):
        for a in g:
          if isinstance(a, int) and a != 1:
            raise ValueError(f"einops rearrange: anonymous axis {a} > 1 is not allowed on left-hand side")
    for g in parsed.rhs.groups:
      if isinstance(g, tuple):
        for a in g:
          if isinstance(a, int) and a != 1:
            raise ValueError(f"einops rearrange: anonymous axis {a} > 1 is not allowed on right-hand side")
    unused = sorted(axes_keys - lhs_set)
    if unused:
      raise ValueError(f"einops rearrange: unknown axis lengths {unused}")
  elif mode == "repeat":
    dropped = sorted(lhs_set - rhs_set)
    if dropped:
      raise ValueError(f"einops repeat: cannot drop axes {dropped} in {pattern!r}")
    for g in parsed.lhs.groups:
      if isinstance(g, tuple):
        for a in g:
          if isinstance(a, int) and a != 1:
            raise ValueError(f"einops repeat: anonymous axis {a} > 1 is not allowed on left-hand side")
    added = rhs_set - lhs_set
    missing_len = sorted(added - axes_keys)
    if missing_len:
      raise ValueError(f"einops repeat: specify lengths for new axes {missing_len}")
    unused = sorted(axes_keys - rhs_set)
    if unused:
      raise ValueError(f"einops repeat: unknown axis lengths {unused}")
  elif mode == "reduce":
    added = sorted(rhs_set - lhs_set)
    if added:
      raise ValueError(f"einops reduce: cannot introduce new axes {added} in {pattern!r}")
    for g in parsed.rhs.groups:
      if isinstance(g, tuple):
        for a in g:
          if isinstance(a, int) and a != 1:
            raise ValueError(f"einops reduce: anonymous axis {a} > 1 is not allowed on right-hand side")
    unused = sorted(axes_keys - lhs_set)
    if unused:
      raise ValueError(f"einops reduce: unknown axis lengths {unused}")


def _is_axis_reduction_callable(fn) -> bool:
  """Return True when ``fn`` follows ``fn(arr, axis=...)`` rather than binary ``fn(a, b)``."""
  py_fn = fn.fn if isinstance(fn, PyFunc) else fn
  if isinstance(py_fn, (np.ufunc, prims.UFunc)):
    return False
  try:
    sig = inspect.signature(py_fn)
  except (TypeError, ValueError):
    return False
  return "axis" in sig.parameters


# ---------------------------------------------------------------------------
# Eager (standalone NumPy) implementations
# ---------------------------------------------------------------------------


def _eager_decompose_lhs(arr: np.ndarray, parsed: _ParsedPattern, axes_lengths: dict[str, int], mode: str):
  n_non_ell = sum(1 for g in parsed.lhs.groups if g != _ELLIPSIS)
  if parsed.lhs.has_ellipsis:
    if arr.ndim < n_non_ell:
      raise ValueError(f"einops {mode}: input has {arr.ndim} dimensions, pattern requires at least {n_non_ell}")
    ell_ndim = arr.ndim - n_non_ell
  else:
    if arr.ndim != n_non_ell:
      raise ValueError(f"einops {mode}: input has {arr.ndim} dimensions, pattern expects {n_non_ell}")
    ell_ndim = 0

  for k, v in axes_lengths.items():
    if not isinstance(v, (int, np.integer)) or isinstance(v, bool) or int(v) < 0:
      raise ValueError(f"einops {mode}: axis length for {k!r} must be a non-negative integer, got {v!r}")

  dims: dict[Any, int] = {}
  elem_axes: list[Any] = []
  elem_shape: list[int] = []
  anon_counter = 0
  in_axis = 0

  for g in parsed.lhs.groups:
    if g == _ELLIPSIS:
      for k in range(ell_ndim):
        key = ("__ell__", k)
        d = int(arr.shape[in_axis])
        dims[key] = d
        elem_axes.append(key)
        elem_shape.append(d)
        in_axis += 1
      continue

    dim_in = int(arr.shape[in_axis])
    in_axis += 1
    assert isinstance(g, tuple)
    if len(g) == 0 or (len(g) == 1 and g[0] == 1):
      if dim_in != 1:
        raise ValueError(f"einops {mode}: expected unit axis of length 1, got {dim_in}")
      continue

    unknown_idx: int | None = None
    known_prod = 1
    group_keys: list[Any] = []
    group_known: list[int | None] = []
    for atom in g:
      if isinstance(atom, int):
        if atom == 1:
          continue
        key = ("__anon_lhs__", anon_counter)
        anon_counter += 1
        group_keys.append(key)
        group_known.append(atom)
        known_prod *= atom
      else:
        group_keys.append(atom)
        if atom in axes_lengths:
          val = int(axes_lengths[atom])
          group_known.append(val)
          known_prod *= val
        else:
          if unknown_idx is not None:
            raise ValueError(f"einops {mode}: cannot infer multiple unknown axes in group {g!r}; pass axis lengths")
          unknown_idx = len(group_keys) - 1
          group_known.append(None)

    if not group_keys:
      if dim_in != 1:
        raise ValueError(f"einops {mode}: expected unit axis of length 1, got {dim_in}")
      continue

    if unknown_idx is None:
      if known_prod != dim_in:
        raise ValueError(f"einops {mode}: shape mismatch for group {g!r} (expected {known_prod}, got {dim_in})")
    else:
      if known_prod == 0 or dim_in % known_prod != 0:
        raise ValueError(f"einops {mode}: dimension {dim_in} is not divisible by {known_prod} for group {g!r}")
      group_known[unknown_idx] = dim_in // known_prod

    for key, val in zip(group_keys, group_known):
      assert val is not None
      dims[key] = val
      elem_axes.append(key)
      elem_shape.append(val)

  view = arr.reshape(elem_shape) if tuple(elem_shape) != arr.shape else arr
  return view, elem_axes, dims, ell_ndim


def _eager_rhs_shape(parsed: _ParsedPattern, dims: dict[Any, int], ell_ndim: int) -> tuple[int, ...]:
  out_shape: list[int] = []
  for g in parsed.rhs.groups:
    if g == _ELLIPSIS:
      for k in range(ell_ndim):
        out_shape.append(dims[("__ell__", k)])
      continue
    assert isinstance(g, tuple)
    prod_d = 1
    for atom in g:
      if atom == _ELLIPSIS:
        for k in range(ell_ndim):
          prod_d *= dims[("__ell__", k)]
      elif isinstance(atom, int):
        prod_d *= atom
      else:
        prod_d *= dims[atom]
    out_shape.append(prod_d)
  return tuple(out_shape)


def rearrange(tensor, pattern: str, **axes_lengths):
  """Rearrange tensor axes according to an ``einops`` pattern.

  Inside ``@par.jit`` this lowers to zero-copy ``reshape`` and ``transpose``
  views.  Outside ``@par.jit`` it runs directly on NumPy arrays without
  requiring the third-party ``einops`` package.

  Example::

      rearrange(x, "b t (h d) -> b h t d", h=4)
  """
  arr = np.asarray(tensor)
  parsed = _parse_pattern(pattern)
  _validate_pattern(parsed, "rearrange", set(axes_lengths), pattern)
  view, elem_axes, dims, ell_ndim = _eager_decompose_lhs(arr, parsed, axes_lengths, "rearrange")

  rhs_order: list[Any] = []
  for g in parsed.rhs.groups:
    if g == _ELLIPSIS:
      rhs_order.extend(("__ell__", k) for k in range(ell_ndim))
    else:
      assert isinstance(g, tuple)
      for atom in g:
        if atom == _ELLIPSIS:
          rhs_order.extend(("__ell__", k) for k in range(ell_ndim))
        elif isinstance(atom, str):
          rhs_order.append(atom)

  perm = [elem_axes.index(a) for a in rhs_order]
  if perm != list(range(len(perm))):
    view = np.transpose(view, perm)
  out_shape = _eager_rhs_shape(parsed, dims, ell_ndim)
  if out_shape != view.shape:
    view = view.reshape(out_shape)
  return view


def repeat(tensor, pattern: str, **axes_lengths):
  """Repeat and rearrange tensor axes according to an ``einops`` pattern.

  Inside ``@par.jit`` this lowers to zero-copy ``expand_dims`` / broadcast
  views (materializing only when merged across a broadcast axis or returned as
  a contiguous buffer).  Outside ``@par.jit`` it runs directly on NumPy arrays.

  Example::

      repeat(x, "h w -> b (h 2) (w 2)", b=4)
  """
  arr = np.asarray(tensor)
  parsed = _parse_pattern(pattern)
  _validate_pattern(parsed, "repeat", set(axes_lengths), pattern)
  view, elem_axes, dims, ell_ndim = _eager_decompose_lhs(arr, parsed, axes_lengths, "repeat")

  for k, v in axes_lengths.items():
    if k not in dims:
      dims[k] = int(v)

  rhs_elems: list[tuple[Any, int, bool]] = []
  anon_counter = 0
  for g in parsed.rhs.groups:
    if g == _ELLIPSIS:
      for k in range(ell_ndim):
        key = ("__ell__", k)
        rhs_elems.append((key, dims[key], True))
      continue
    assert isinstance(g, tuple)
    if len(g) == 0:
      rhs_elems.append((("__anon_rhs__", anon_counter), 1, False))
      anon_counter += 1
      continue
    for atom in g:
      if atom == _ELLIPSIS:
        for k in range(ell_ndim):
          key = ("__ell__", k)
          rhs_elems.append((key, dims[key], True))
      elif isinstance(atom, int):
        rhs_elems.append((("__anon_rhs__", anon_counter), atom, False))
        anon_counter += 1
      elif atom in elem_axes:
        rhs_elems.append((atom, dims[atom], True))
      else:
        rhs_elems.append((atom, dims[atom], False))

  existing_order = [key for key, _, is_existing in rhs_elems if is_existing]
  perm = [elem_axes.index(a) for a in existing_order]
  if perm != list(range(len(perm))):
    view = np.transpose(view, perm)

  new_positions = [idx for idx, (_, _, is_existing) in enumerate(rhs_elems) if not is_existing]
  if new_positions:
    view = np.expand_dims(view, axis=tuple(new_positions))
  target_elem_shape = tuple(size for _, size, _ in rhs_elems)
  if view.shape != target_elem_shape:
    view = np.broadcast_to(view, target_elem_shape)

  out_shape = _eager_rhs_shape(parsed, dims, ell_ndim)
  if out_shape != view.shape:
    view = view.reshape(out_shape)
  return view


def reduce(tensor, pattern: str, reduction, **axes_lengths):
  """Reduce and rearrange tensor axes according to an ``einops`` pattern.

  ``reduction`` may be ``"sum"``, ``"mean"``, ``"min"``, ``"max"``, ``"prod"``,
  ``"any"``, ``"all"``, an axis-reduction callable ``f(arr, axis=...)``, or any
  user-defined binary scalar combiner ``combine(acc, elem)``.

  Example::

      reduce(x, "b c (h 2) (w 2) -> b c h w", "max")
  """
  arr = np.asarray(tensor)
  parsed = _parse_pattern(pattern)
  _validate_pattern(parsed, "reduce", set(axes_lengths), pattern)
  view, elem_axes, dims, ell_ndim = _eager_decompose_lhs(arr, parsed, axes_lengths, "reduce")

  rhs_kept_order: list[Any] = []
  for g in parsed.rhs.groups:
    if g == _ELLIPSIS:
      rhs_kept_order.extend(("__ell__", k) for k in range(ell_ndim))
    else:
      assert isinstance(g, tuple)
      for atom in g:
        if atom == _ELLIPSIS:
          rhs_kept_order.extend(("__ell__", k) for k in range(ell_ndim))
        elif isinstance(atom, str):
          rhs_kept_order.append(atom)

  rhs_kept_set = set(rhs_kept_order)
  reduced_indices = tuple(i for i, a in enumerate(elem_axes) if a not in rhs_kept_set)
  kept_axes = [a for a in elem_axes if a in rhs_kept_set]

  if reduced_indices:
    if isinstance(reduction, str):
      eager_ops = {
        "sum": np.sum,
        "mean": np.mean,
        "min": np.min,
        "max": np.max,
        "prod": np.prod,
        "any": np.any,
        "all": np.all,
      }
      if reduction not in eager_ops:
        raise ValueError(
          f"einops reduce: unknown reduction {reduction!r}; pass one of {sorted(eager_ops)} or a callable"
        )
      res = eager_ops[reduction](view, axis=reduced_indices)
    elif callable(reduction):
      if _is_axis_reduction_callable(reduction):
        res = reduction(view, axis=reduced_indices)
      else:
        kept_indices = [i for i in range(view.ndim) if i not in reduced_indices]
        reordered = np.transpose(view, kept_indices + list(reduced_indices))
        kept_shape = tuple(view.shape[i] for i in kept_indices)
        flat_red = int(np.prod([view.shape[i] for i in reduced_indices]))
        if flat_red == 0:
          raise ValueError("einops reduce: zero-size reduction with custom binary combiner has no identity")
        reshaped = reordered.reshape((*kept_shape, flat_red))
        if isinstance(reduction, np.ufunc):
          res = reduction.reduce(reshaped, axis=-1)
        elif not kept_shape:
          acc = reshaped[0]
          for k in range(1, flat_red):
            acc = reduction(acc, reshaped[k])
          res = acc
        elif 0 in kept_shape:
          res = np.empty(kept_shape, dtype=view.dtype)
        else:
          out_vals = []
          for idx in np.ndindex(kept_shape):
            row = reshaped[idx]
            acc = row[0]
            for k in range(1, flat_red):
              acc = reduction(acc, row[k])
            out_vals.append(acc)
          res = np.asarray(out_vals).reshape(kept_shape)
    else:
      raise TypeError(f"einops reduce: reduction must be a string or callable, got {type(reduction).__name__}")
  else:
    res = view

  out_shape = _eager_rhs_shape(parsed, dims, ell_ndim)
  if np.ndim(res) == 0:
    if not out_shape:
      return res
    return np.asarray(res).reshape(out_shape)

  res_arr = np.asarray(res)
  perm = [kept_axes.index(a) for a in rhs_kept_order]
  if perm != list(range(len(perm))):
    res_arr = np.transpose(res_arr, perm)
  if out_shape != res_arr.shape:
    res_arr = res_arr.reshape(out_shape)
  return res_arr


# ---------------------------------------------------------------------------
# Staged (IR) implementations for @par.jit
# ---------------------------------------------------------------------------


def _staged_parse_and_validate(el, pattern, mode: str, axes_keys: set[str]) -> _ParsedPattern:
  pat = el.require_static(pattern, f"the pattern of {mode}")
  if not isinstance(pat, str):
    raise el.error(TypeInferenceError, f"{mode}: pattern must be a string, got {describe(pattern)}")
  try:
    parsed = _parse_pattern(pat)
    _validate_pattern(parsed, mode, axes_keys, pat)
  except (TypeError, ValueError) as exc:
    raise el.error(StaticValueError, str(exc)) from None
  return parsed


def _staged_decompose_lhs(el, arr: ArrayVal, parsed: _ParsedPattern, axes_lengths: dict[str, Any], mode: str):
  n_non_ell = sum(1 for g in parsed.lhs.groups if g != _ELLIPSIS)
  if parsed.lhs.has_ellipsis:
    if arr.rank < n_non_ell:
      raise el.error(
        TypeInferenceError,
        f"einops {mode}: input has {arr.rank} dimensions, pattern requires at least {n_non_ell}",
      )
    ell_ndim = arr.rank - n_non_ell
  else:
    if arr.rank != n_non_ell:
      raise el.error(
        TypeInferenceError,
        f"einops {mode}: input has {arr.rank} dimensions, pattern expects {n_non_ell}",
      )
    ell_ndim = 0

  axis_exprs: dict[str, Expr] = {}
  for k, v in axes_lengths.items():
    e = el.tmp(el.as_index(v, f"axis length {k!r}"), f"ax_{k}")
    if isinstance(e, Const):
      if e.value < 0:
        raise el.error(StaticValueError, f"einops {mode}: axis length {k}={e.value} must be non-negative")
    else:
      el.check(cmp("ge", e, 0), "ValueError", f"einops {mode}: axis length {k} must be non-negative ({{0}})", e)
      if isinstance(e, Var):
        el.nonneg.add(e.uid)
    axis_exprs[k] = e

  dims: dict[Any, Expr] = {}
  elem_axes: list[Any] = []
  elem_shape: list[Expr] = []
  anon_counter = 0
  in_axis = 0

  for g in parsed.lhs.groups:
    if g == _ELLIPSIS:
      for k in range(ell_ndim):
        key = ("__ell__", k)
        d = arr.shape[in_axis]
        dims[key] = d
        elem_axes.append(key)
        elem_shape.append(d)
        in_axis += 1
      continue

    dim_in = arr.shape[in_axis]
    in_axis += 1
    assert isinstance(g, tuple)
    if len(g) == 0 or (len(g) == 1 and g[0] == 1):
      if not el.dim_equal(dim_in, ONE):
        if isinstance(dim_in, Const):
          raise el.error(TypeInferenceError, f"einops {mode}: expected unit axis of length 1, got {dim_in.value}")
        el.check(
          cmp("eq", dim_in, 1), "ValueError", f"einops {mode}: expected unit axis of length 1, got {{0}}", dim_in
        )
        el.assume_equal(dim_in, ONE)
      continue

    unknown_idx: int | None = None
    known_factors: list[Expr] = []
    group_keys: list[Any] = []
    group_known: list[Expr | None] = []
    for atom in g:
      if isinstance(atom, int):
        if atom == 1:
          continue
        key = ("__anon_lhs__", anon_counter)
        anon_counter += 1
        c = Const(atom, I)
        group_keys.append(key)
        group_known.append(c)
        known_factors.append(c)
      else:
        group_keys.append(atom)
        if atom in axis_exprs:
          val = axis_exprs[atom]
          group_known.append(val)
          known_factors.append(val)
        else:
          if unknown_idx is not None:
            raise el.error(
              StaticValueError,
              f"einops {mode}: cannot infer multiple unknown axes in group {g!r}; pass axis lengths",
            )
          unknown_idx = len(group_keys) - 1
          group_known.append(None)

    if not group_keys:
      if not el.dim_equal(dim_in, ONE):
        if isinstance(dim_in, Const):
          raise el.error(TypeInferenceError, f"einops {mode}: expected unit axis of length 1, got {dim_in.value}")
        el.check(
          cmp("eq", dim_in, 1), "ValueError", f"einops {mode}: expected unit axis of length 1, got {{0}}", dim_in
        )
        el.assume_equal(dim_in, ONE)
      continue

    if unknown_idx is None:
      known_prod = el.tmp(iprod(known_factors), "known")
      if not el.dim_equal(known_prod, dim_in):
        if isinstance(known_prod, Const) and isinstance(dim_in, Const):
          raise el.error(
            TypeInferenceError,
            f"einops {mode}: shape mismatch for group {g!r} (expected {known_prod.value}, got {dim_in.value})",
          )
        el.check(
          cmp("eq", known_prod, dim_in),
          "ValueError",
          f"einops {mode}: shape mismatch for group {g!r} (expected {{0}}, got {{1}})",
          known_prod,
          dim_in,
        )
        el.assume_equal(known_prod, dim_in)
    else:
      if not known_factors:
        group_known[unknown_idx] = dim_in
      else:
        known_prod = el.tmp(iprod(known_factors), "known")
        if isinstance(known_prod, Const) and isinstance(dim_in, Const):
          if known_prod.value == 0 or dim_in.value % known_prod.value != 0:
            raise el.error(
              TypeInferenceError,
              f"einops {mode}: dimension {dim_in.value} is not divisible by {known_prod.value} for group {g!r}",
            )
          inferred: Expr = Const(dim_in.value // known_prod.value, I)
        else:
          el.check(
            ops.land(cmp("gt", known_prod, 0), cmp("eq", imod(dim_in, ops.imax(known_prod, 1)), 0)),
            "ValueError",
            f"einops {mode}: dimension {{0}} is not divisible by {{1}} for group {g!r}",
            dim_in,
            known_prod,
          )
          inferred = el.tmp(idiv(dim_in, ops.imax(known_prod, 1)), "dim")
          if isinstance(inferred, Var):
            el.nonneg.add(inferred.uid)
        group_known[unknown_idx] = inferred

    for key, val in zip(group_keys, group_known):
      assert val is not None
      dims[key] = val
      elem_axes.append(key)
      elem_shape.append(val)

  if len(elem_shape) != arr.rank or not all(el.dim_equal(a, b) for a, b in zip(elem_shape, arr.shape)):
    view = el.reshape(arr, tuple(elem_shape), checked=True)
  else:
    view = arr
  return view, elem_axes, dims, ell_ndim, axis_exprs


def _staged_rhs_shape(el, parsed: _ParsedPattern, dims: dict[Any, Expr], ell_ndim: int) -> tuple[Expr, ...]:
  out_shape: list[Expr] = []
  for g in parsed.rhs.groups:
    if g == _ELLIPSIS:
      for k in range(ell_ndim):
        out_shape.append(dims[("__ell__", k)])
      continue
    assert isinstance(g, tuple)
    factors: list[Expr] = []
    for atom in g:
      if atom == _ELLIPSIS:
        for k in range(ell_ndim):
          factors.append(dims[("__ell__", k)])
      elif isinstance(atom, int):
        if atom != 1:
          factors.append(Const(atom, I))
      else:
        factors.append(dims[atom])
    if not factors:
      out_shape.append(ONE)
    elif len(factors) == 1:
      out_shape.append(factors[0])
    else:
      d = el.tmp(iprod(factors), "dim")
      if isinstance(d, Var):
        el.nonneg.add(d.uid)
      out_shape.append(d)
  return tuple(out_shape)


@register(rearrange, name="einops.rearrange")
def _rearrange_staged(el, tensor, pattern, **axes_lengths):
  arr = numpy_lib._arr(el, tensor, "einops.rearrange")
  parsed = _staged_parse_and_validate(el, pattern, "rearrange", set(axes_lengths))
  view, elem_axes, dims, ell_ndim, _ = _staged_decompose_lhs(el, arr, parsed, axes_lengths, "rearrange")

  rhs_order: list[Any] = []
  for g in parsed.rhs.groups:
    if g == _ELLIPSIS:
      rhs_order.extend(("__ell__", k) for k in range(ell_ndim))
    else:
      assert isinstance(g, tuple)
      for atom in g:
        if atom == _ELLIPSIS:
          rhs_order.extend(("__ell__", k) for k in range(ell_ndim))
        elif isinstance(atom, str):
          rhs_order.append(atom)

  perm = [elem_axes.index(a) for a in rhs_order]
  if perm != list(range(len(perm))):
    view = el.transpose(view, perm)
  out_shape = _staged_rhs_shape(el, parsed, dims, ell_ndim)
  if len(out_shape) != view.rank or not all(el.dim_equal(a, b) for a, b in zip(out_shape, view.shape)):
    view = el.reshape(view, out_shape, checked=True)
  return view


@register(repeat, name="einops.repeat")
def _repeat_staged(el, tensor, pattern, **axes_lengths):
  arr = numpy_lib._arr(el, tensor, "einops.repeat")
  parsed = _staged_parse_and_validate(el, pattern, "repeat", set(axes_lengths))
  view, elem_axes, dims, ell_ndim, axis_exprs = _staged_decompose_lhs(el, arr, parsed, axes_lengths, "repeat")

  for k, expr in axis_exprs.items():
    if k not in dims:
      dims[k] = expr

  rhs_elems: list[tuple[Any, Expr, bool]] = []
  anon_counter = 0
  for g in parsed.rhs.groups:
    if g == _ELLIPSIS:
      for k in range(ell_ndim):
        key = ("__ell__", k)
        rhs_elems.append((key, dims[key], True))
      continue
    assert isinstance(g, tuple)
    if len(g) == 0:
      rhs_elems.append((("__anon_rhs__", anon_counter), ONE, False))
      anon_counter += 1
      continue
    for atom in g:
      if atom == _ELLIPSIS:
        for k in range(ell_ndim):
          key = ("__ell__", k)
          rhs_elems.append((key, dims[key], True))
      elif isinstance(atom, int):
        rhs_elems.append((("__anon_rhs__", anon_counter), Const(atom, I), False))
        anon_counter += 1
      elif atom in elem_axes:
        rhs_elems.append((atom, dims[atom], True))
      else:
        rhs_elems.append((atom, dims[atom], False))

  existing_order = [key for key, _, is_existing in rhs_elems if is_existing]
  perm = [elem_axes.index(a) for a in existing_order]
  if perm != list(range(len(perm))):
    view = el.transpose(view, perm)

  new_positions = [idx for idx, (_, _, is_existing) in enumerate(rhs_elems) if not is_existing]
  if new_positions:
    view = el.expand_dims(view, new_positions)
  target_elem_shape = tuple(size for _, size, _ in rhs_elems)
  if len(target_elem_shape) != view.rank or not all(el.dim_equal(a, b) for a, b in zip(target_elem_shape, view.shape)):
    view = el.broadcast_to(view, target_elem_shape, what="einops.repeat")

  out_shape = _staged_rhs_shape(el, parsed, dims, ell_ndim)
  if len(out_shape) != view.rank or not all(el.dim_equal(a, b) for a, b in zip(out_shape, view.shape)):
    view = el.reshape(view, out_shape, checked=True)
  return view


def _reduce_custom_binary(el, arr: ArrayVal, axes: list[int], reduction, what: str):
  """Lower an arbitrary user-defined binary combiner over ``axes`` via ``IndexMap`` / ``IndexReduce``."""
  for k in axes:
    el.check(cmp("gt", arr.shape[k], 0), "ValueError", f"zero-size array to {what}, which has no identity")

  def combine(a, b):
    return el.call(reduction, [a, b], {})

  def over(sub: ArrayVal):
    sub = numpy_lib._use(el, sub)
    return reduce_values(
      el,
      sub.shape,
      lambda idx: el.tmp(el.elem(sub, idx), "x"),
      combine,
      None,
      what,
      elem_type=sub.elt if sub.buf is not None else None,
    )

  if len(axes) == arr.rank:
    return over(arr)
  kept = [k for k in range(arr.rank) if k not in axes]
  reordered = el.transpose(arr, kept + axes)
  if reordered.buf is None and reordered.cost > CHEAP_COST:
    reordered = el.as_concrete(reordered)
  el.consume(reordered)
  return build_map(el, reordered.shape[: len(kept)], lambda idx: over(sub_view(el, reordered, idx)), what)


@register(reduce, name="einops.reduce")
def _reduce_staged(el, tensor, pattern, reduction, **axes_lengths):
  arr = numpy_lib._arr(el, tensor, "einops.reduce")
  parsed = _staged_parse_and_validate(el, pattern, "reduce", set(axes_lengths))
  view, elem_axes, dims, ell_ndim, _ = _staged_decompose_lhs(el, arr, parsed, axes_lengths, "reduce")

  rhs_kept_order: list[Any] = []
  for g in parsed.rhs.groups:
    if g == _ELLIPSIS:
      rhs_kept_order.extend(("__ell__", k) for k in range(ell_ndim))
    else:
      assert isinstance(g, tuple)
      for atom in g:
        if atom == _ELLIPSIS:
          rhs_kept_order.extend(("__ell__", k) for k in range(ell_ndim))
        elif isinstance(atom, str):
          rhs_kept_order.append(atom)

  rhs_kept_set = set(rhs_kept_order)
  reduced_indices = [i for i, a in enumerate(elem_axes) if a not in rhs_kept_set]
  kept_axes = [a for a in elem_axes if a in rhs_kept_set]

  if reduced_indices:
    axes_tuple = tuple(Const(i, I) for i in reduced_indices)
    is_str = isinstance(reduction, str) or (isinstance(reduction, Const) and isinstance(reduction.value, str))
    if is_str:
      red_name = el.require_static(reduction, "reduction of einops.reduce")
      named_ops = {
        "sum": numpy_lib.sum_,
        "mean": numpy_lib.mean,
        "min": numpy_lib.amin,
        "max": numpy_lib.amax,
        "prod": numpy_lib.prod,
        "any": numpy_lib.any_,
        "all": numpy_lib.all_,
      }
      fn = named_ops.get(red_name)
      if fn is None:
        raise el.error(
          StaticValueError,
          f"einops reduce: unknown reduction {red_name!r}; pass one of {sorted(named_ops)} or a callable",
        )
      res = fn(el, view, axis=axes_tuple)
    elif _is_axis_reduction_callable(reduction):
      res = el.call(reduction, [view], {"axis": axes_tuple})
    else:
      res = _reduce_custom_binary(el, view, reduced_indices, reduction, "einops.reduce")
  else:
    res = view

  out_shape = _staged_rhs_shape(el, parsed, dims, ell_ndim)
  if not isinstance(res, ArrayVal):
    if not out_shape:
      return res
    return el.reshape(el.as_array(res), out_shape, checked=True)

  if res.rank == 0:
    if not out_shape:
      return res
    return el.reshape(res, out_shape, checked=True)

  perm = [kept_axes.index(a) for a in rhs_kept_order]
  if perm != list(range(len(perm))):
    res = el.transpose(res, perm)
  if len(out_shape) != res.rank or not all(el.dim_equal(a, b) for a, b in zip(out_shape, res.shape)):
    res = el.reshape(res, out_shape, checked=True)
  return res


# ---------------------------------------------------------------------------
# parse_shape, pack, unpack (eager + staged)
# ---------------------------------------------------------------------------


def _parse_shape_tokens(pattern: str) -> tuple[list[str], bool]:
  if not isinstance(pattern, str):
    raise TypeError(f"einops parse_shape pattern must be a string, got {type(pattern).__name__}")
  tokens: list[str] = []
  seen: set[str] = set()
  has_ellipsis = False
  i = 0
  n = len(pattern)
  while i < n:
    if pattern[i].isspace():
      i += 1
      continue
    if pattern.startswith("...", i):
      if has_ellipsis:
        raise ValueError(f"einops parse_shape: multiple ellipses '...' in {pattern!r}")
      if i + 3 < n and pattern[i + 3] == ".":
        raise ValueError(f"einops parse_shape: invalid ellipsis in {pattern!r}")
      has_ellipsis = True
      tokens.append(_ELLIPSIS)
      i += 3
      continue
    if pattern[i] in "().":
      raise ValueError(f"einops parse_shape: invalid token in {pattern!r}")
    j = i
    while j < n and not pattern[j].isspace() and pattern[j] not in "().":
      j += 1
    tok = pattern[i:j]
    if tok != "_":
      if not tok.isidentifier():
        raise ValueError(f"einops parse_shape: invalid axis name {tok!r}")
      if tok in seen:
        raise ValueError(f"einops parse_shape: duplicate axis name {tok!r} in {pattern!r}")
      seen.add(tok)
    tokens.append(tok)
    i = j
  return tokens, has_ellipsis


def parse_shape(x, pattern: str) -> dict[str, int]:
  """Parse axis lengths of ``x`` according to an ``einops.parse_shape`` pattern."""
  arr = np.asarray(x)
  tokens, has_ellipsis = _parse_shape_tokens(pattern)
  n_non_ell = sum(1 for t in tokens if t != _ELLIPSIS)
  if has_ellipsis:
    if arr.ndim < n_non_ell:
      raise ValueError(f"einops parse_shape: input has {arr.ndim} dims, pattern requires at least {n_non_ell}")
    ell_ndim = arr.ndim - n_non_ell
  else:
    if arr.ndim != n_non_ell:
      raise ValueError(f"einops parse_shape: input has {arr.ndim} dims, pattern expects {n_non_ell}")
    ell_ndim = 0
  out: dict[str, int] = {}
  axis = 0
  for tok in tokens:
    if tok == _ELLIPSIS:
      axis += ell_ndim
    elif tok == "_":
      axis += 1
    else:
      out[tok] = int(arr.shape[axis])
      axis += 1
  return out


@register(parse_shape, name="einops.parse_shape")
def _parse_shape_staged(el, x, pattern):
  arr = numpy_lib._arr(el, x, "einops.parse_shape")
  pat_str = el.require_static(pattern, "pattern of einops.parse_shape")
  try:
    tokens, has_ellipsis = _parse_shape_tokens(pat_str)
  except (TypeError, ValueError) as exc:
    raise el.error(StaticValueError, str(exc)) from None
  n_non_ell = sum(1 for t in tokens if t != _ELLIPSIS)
  if has_ellipsis:
    if arr.rank < n_non_ell:
      raise el.error(
        StaticValueError,
        f"einops parse_shape: input has {arr.rank} dims, pattern requires at least {n_non_ell}",
      )
    ell_ndim = arr.rank - n_non_ell
  else:
    if arr.rank != n_non_ell:
      raise el.error(
        StaticValueError,
        f"einops parse_shape: input has {arr.rank} dims, pattern expects {n_non_ell}",
      )
    ell_ndim = 0
  out: dict[str, Expr] = {}
  axis = 0
  for tok in tokens:
    if tok == _ELLIPSIS:
      axis += ell_ndim
    elif tok == "_":
      axis += 1
    else:
      out[tok] = arr.shape[axis]
      axis += 1
  return out


def _parse_pack_pattern(pattern: str) -> tuple[int, int]:
  if not isinstance(pattern, str):
    raise TypeError(f"einops pack/unpack pattern must be a string, got {type(pattern).__name__}")
  tokens = pattern.split()
  stars = [i for i, t in enumerate(tokens) if t == "*"]
  if len(stars) != 1:
    raise ValueError(f"einops pack/unpack pattern must contain exactly one '*', got {pattern!r}")
  seen: set[str] = set()
  for tok in tokens:
    if tok == "*":
      continue
    if tok != "_":
      if not tok.isidentifier():
        raise ValueError(f"einops pack/unpack: invalid axis name {tok!r} in {pattern!r}")
      if tok in seen:
        raise ValueError(f"einops pack/unpack: duplicate axis name {tok!r} in {pattern!r}")
      seen.add(tok)
  pos = stars[0]
  return pos, len(tokens) - pos - 1


def pack(tensors, pattern: str):
  """Pack a sequence of tensors along the ``*`` axis per ``einops.pack``."""
  n_prefix, n_suffix = _parse_pack_pattern(pattern)
  arrs = [np.asarray(t) for t in tensors]
  if not arrs:
    raise ValueError("einops pack: tensors sequence cannot be empty")
  ref_prefix = None
  ref_suffix = None
  packed_shapes: list[tuple[int, ...]] = []
  reshaped: list[np.ndarray] = []
  for a in arrs:
    if a.ndim < n_prefix + n_suffix:
      raise ValueError(f"einops pack: tensor has rank {a.ndim}, pattern requires at least {n_prefix + n_suffix}")
    prefix = a.shape[:n_prefix]
    suffix = a.shape[a.ndim - n_suffix :] if n_suffix > 0 else ()
    if ref_prefix is None:
      ref_prefix, ref_suffix = prefix, suffix
    elif prefix != ref_prefix or suffix != ref_suffix:
      raise ValueError(f"einops pack: mismatched non-packed shapes {prefix}/{suffix} vs {ref_prefix}/{ref_suffix}")
    ps = a.shape[n_prefix : a.ndim - n_suffix] if n_suffix > 0 else a.shape[n_prefix:]
    packed_shapes.append(tuple(int(d) for d in ps))
    flat_star = int(np.prod(ps)) if ps else 1
    reshaped.append(a.reshape((*prefix, flat_star, *suffix)))
  return np.concatenate(reshaped, axis=n_prefix), packed_shapes


@register(pack, name="einops.pack")
def _pack_staged(el, tensors, pattern):
  pat_str = el.require_static(pattern, "pattern of einops.pack")
  try:
    n_prefix, n_suffix = _parse_pack_pattern(pat_str)
  except (TypeError, ValueError) as exc:
    raise el.error(StaticValueError, str(exc)) from None
  if isinstance(tensors, ListVal):
    items = tensors.items
  elif isinstance(tensors, (list, tuple)):
    items = list(tensors)
  elif isinstance(tensors, ArrayVal) and tensors.rank >= 1 and isinstance(tensors.shape[0], Const):
    items = [el.axis_view(tensors, 0, Const(i, I)) for i in range(tensors.shape[0].value)]
  else:
    raise el.error(TypeInferenceError, "einops.pack expects a sequence of arrays")
  if not items:
    raise el.error(StaticValueError, "einops pack: tensors sequence cannot be empty")
  arrs = [numpy_lib._arr(el, t, "einops.pack") for t in items]
  ref_prefix: tuple[Expr, ...] | None = None
  ref_suffix: tuple[Expr, ...] | None = None
  packed_shapes: list[tuple[Expr, ...]] = []
  reshaped: list[ArrayVal] = []
  for a in arrs:
    if a.rank < n_prefix + n_suffix:
      raise el.error(
        StaticValueError,
        f"einops pack: tensor has rank {a.rank}, pattern requires at least {n_prefix + n_suffix}",
      )
    prefix = a.shape[:n_prefix]
    suffix = a.shape[a.rank - n_suffix :] if n_suffix > 0 else ()
    if ref_prefix is None:
      ref_prefix, ref_suffix = prefix, suffix
    else:
      assert ref_suffix is not None
      for d1, d2 in zip(prefix, ref_prefix):
        if not el.dim_equal(d1, d2):
          el.check(cmp("eq", d1, d2), "ValueError", "einops pack: mismatched prefix dimensions")
      for d1, d2 in zip(suffix, ref_suffix):
        if not el.dim_equal(d1, d2):
          el.check(cmp("eq", d1, d2), "ValueError", "einops pack: mismatched suffix dimensions")
    ps = a.shape[n_prefix : a.rank - n_suffix] if n_suffix > 0 else a.shape[n_prefix:]
    packed_shapes.append(ps)
    flat_star = el.tmp(iprod(ps), "dim") if ps else ONE
    reshaped.append(el.reshape(a, (*prefix, flat_star, *suffix), checked=True))
  packed = numpy_lib.concatenate(el, tuple(reshaped), axis=Const(n_prefix, I))
  return (packed, tuple(packed_shapes))


def unpack(tensor, packed_shapes, pattern: str) -> list[np.ndarray]:
  """Unpack a packed tensor along the ``*`` axis per ``einops.unpack``."""
  n_prefix, n_suffix = _parse_pack_pattern(pattern)
  arr = np.asarray(tensor)
  if arr.ndim != n_prefix + 1 + n_suffix:
    raise ValueError(f"einops unpack: tensor has rank {arr.ndim}, pattern expects {n_prefix + 1 + n_suffix}")
  prefix = arr.shape[:n_prefix]
  suffix = arr.shape[arr.ndim - n_suffix :] if n_suffix > 0 else ()
  total = int(arr.shape[n_prefix])
  raw_shapes = [tuple(int(d) for d in s) for s in packed_shapes]
  unknown_slot: tuple[int, int] | None = None
  known_sum = 0
  for idx, ps in enumerate(raw_shapes):
    negs = [j for j, d in enumerate(ps) if d == -1]
    if len(negs) > 1 or (negs and unknown_slot is not None):
      raise ValueError("einops unpack: at most one -1 wildcard is allowed in packed_shapes")
    if negs:
      unknown_slot = (idx, negs[0])
    else:
      known_sum += int(np.prod(ps)) if ps else 1
  resolved_shapes = list(raw_shapes)
  if unknown_slot is not None:
    rem = total - known_sum
    idx, neg_pos = unknown_slot
    other = int(np.prod([d for j, d in enumerate(raw_shapes[idx]) if j != neg_pos])) if len(raw_shapes[idx]) > 1 else 1
    if rem < 0 or other <= 0 or rem % other != 0:
      raise ValueError("einops unpack: cannot infer wildcard dimension from packed tensor size")
    ps_list = list(raw_shapes[idx])
    ps_list[neg_pos] = rem // other
    resolved_shapes[idx] = tuple(ps_list)
  out: list[np.ndarray] = []
  offset = 0
  for ps in resolved_shapes:
    size = int(np.prod(ps)) if ps else 1
    slc = (slice(None),) * n_prefix + (slice(offset, offset + size),) + (slice(None),) * n_suffix
    out.append(arr[slc].reshape((*prefix, *ps, *suffix)))
    offset += size
  if offset != total:
    raise ValueError(f"einops unpack: packed_shapes total ({offset}) does not match axis size ({total})")
  return out


@register(unpack, name="einops.unpack")
def _unpack_staged(el, tensor, packed_shapes, pattern):
  arr = numpy_lib._arr(el, tensor, "einops.unpack")
  pat_str = el.require_static(pattern, "pattern of einops.unpack")
  try:
    n_prefix, n_suffix = _parse_pack_pattern(pat_str)
  except (TypeError, ValueError) as exc:
    raise el.error(StaticValueError, str(exc)) from None
  if arr.rank != n_prefix + 1 + n_suffix:
    raise el.error(
      StaticValueError,
      f"einops unpack: tensor has rank {arr.rank}, pattern expects {n_prefix + 1 + n_suffix}",
    )
  if isinstance(packed_shapes, ListVal):
    raw_entries = packed_shapes.items
  elif isinstance(packed_shapes, (list, tuple)):
    raw_entries = list(packed_shapes)
  elif isinstance(packed_shapes, ArrayVal) and packed_shapes.rank == 2 and isinstance(packed_shapes.shape[0], Const):
    raw_entries = [el.axis_view(packed_shapes, 0, Const(i, I)) for i in range(packed_shapes.shape[0].value)]
  else:
    raise el.error(TypeInferenceError, "einops.unpack expects a sequence of packed_shapes")

  parsed_shapes: list[list[Expr]] = []
  unknown_slot: tuple[int, int] | None = None
  known_sum: Expr = ZERO
  for idx, entry in enumerate(raw_entries):
    if isinstance(entry, ListVal):
      dims_raw = tuple(entry.items)
    elif isinstance(entry, (list, tuple)):
      dims_raw = tuple(entry)
    elif isinstance(entry, ArrayVal) and entry.rank == 1 and isinstance(entry.shape[0], Const):
      dims_raw = tuple(el.elem(entry, (Const(j, I),)) for j in range(entry.shape[0].value))
    else:
      raise el.error(TypeInferenceError, "einops.unpack: each entry of packed_shapes must be a shape tuple")
    dims_expr = [el.as_index(d, "packed_shapes") for d in dims_raw]
    negs = [j for j, d in enumerate(dims_expr) if isinstance(d, Const) and d.value == -1]
    if len(negs) > 1 or (negs and unknown_slot is not None):
      raise el.error(StaticValueError, "einops unpack: at most one -1 wildcard is allowed in packed_shapes")
    if negs:
      unknown_slot = (idx, negs[0])
    else:
      sz = el.tmp(iprod(dims_expr), "dim") if dims_expr else ONE
      known_sum = iadd(known_sum, sz)
    parsed_shapes.append(dims_expr)

  total = arr.shape[n_prefix]
  if unknown_slot is not None:
    idx, neg_pos = unknown_slot
    rem = el.tmp(ops.isub(total, known_sum), "rem")
    other_dims = [d for j, d in enumerate(parsed_shapes[idx]) if j != neg_pos]
    other = el.tmp(iprod(other_dims), "other") if other_dims else ONE
    el.check(
      ops.land(ops.land(cmp("ge", rem, 0), cmp("gt", other, 0)), cmp("eq", imod(rem, ops.imax(other, 1)), 0)),
      "ValueError",
      "einops unpack: cannot infer wildcard dimension from packed tensor size",
    )
    inferred = el.tmp(idiv(rem, ops.imax(other, 1)), "dim")
    if isinstance(inferred, Var):
      el.nonneg.add(inferred.uid)
    parsed_shapes[idx][neg_pos] = inferred

  prefix = arr.shape[:n_prefix]
  suffix = arr.shape[arr.rank - n_suffix :] if n_suffix > 0 else ()
  outputs: list[ArrayVal] = []
  offset: Expr = ZERO
  for dims_expr in parsed_shapes:
    size = el.tmp(iprod(dims_expr), "dim") if dims_expr else ONE
    mapping = [(k, offset if k == n_prefix else ZERO, ONE) for k in range(arr.rank)]
    slice_shape = (*prefix, size, *suffix)
    sliced = el.remap(arr, slice_shape, mapping)
    target_shape = (*prefix, *dims_expr, *suffix)
    if len(target_shape) != sliced.rank or not all(el.dim_equal(a, b) for a, b in zip(target_shape, sliced.shape)):
      sliced = el.reshape(sliced, target_shape, checked=True)
    outputs.append(sliced)
    offset = el.tmp(iadd(offset, size), "off")
  if not el.dim_equal(offset, total):
    el.check(cmp("eq", offset, total), "ValueError", "einops unpack: packed_shapes total does not match axis size")
  return tuple(outputs)


# ---------------------------------------------------------------------------
# Optional third-party registrations (einops & opt_einsum)
# ---------------------------------------------------------------------------


def _opt_einsum_contract_staged(
  el,
  *operands,
  optimize="auto",
  backend="numpy",
  memory_limit=None,
  out=None,
  dtype=None,
  order="K",
  casting="safe",
  use_blas=True,
):
  """Lower ``opt_einsum.contract`` directly onto Parakeet's ``einsum`` + ``index_network`` GVE."""
  _ = (optimize, backend, memory_limit, order, use_blas)
  if out is not None and not (isinstance(out, Const) and out.value is None):
    raise el.error(TypeInferenceError, "opt_einsum.contract: out= argument is not supported in compiled code")
  if not operands:
    raise el.error(TypeInferenceError, "opt_einsum.contract requires subscripts and at least one operand")
  return numpy_lib.einsum(el, operands[0], *operands[1:], optimize=True, dtype=dtype, casting=casting)


def _static_shape_for_path(el, val) -> tuple[int, ...]:
  if isinstance(val, ArrayVal):
    return tuple(int(d.value) if isinstance(d, Const) else 10 for d in val.shape)
  if isinstance(val, ListVal):
    return tuple(int(el.static_int(d, "shape")) for d in val.items)
  if isinstance(val, (tuple, list)):
    return tuple(int(el.static_int(d, "shape")) for d in val)
  raise el.error(TypeInferenceError, f"opt_einsum.contract_path: expected array or shape tuple, got {describe(val)}")


def _opt_einsum_contract_path_staged(
  el,
  *operands,
  optimize="greedy",
  use_blas=True,
  einsum_call=False,
  memory_limit=None,
  shapes=False,
):
  """Evaluate ``opt_einsum.contract_path`` at compile time from static ranks/shapes."""
  if not operands:
    raise el.error(TypeInferenceError, "opt_einsum.contract_path requires subscripts and at least one operand")
  opt_val = el.require_static(optimize, "optimize") if not isinstance(optimize, (str, bool, list, tuple)) else optimize
  if isinstance(opt_val, ListVal):
    opt_val = [el.require_static(x, "optimize") for x in opt_val.items]
  use_blas_val = el.static_bool(use_blas, "use_blas") if not isinstance(use_blas, bool) else use_blas
  einsum_call_val = el.static_bool(einsum_call, "einsum_call") if not isinstance(einsum_call, bool) else einsum_call
  mem_val = (
    None
    if (memory_limit is None or (isinstance(memory_limit, Const) and memory_limit.value is None))
    else el.require_static(memory_limit, "memory_limit")
  )
  _ = shapes

  shape_ops: list[Any] = []
  first = operands[0]
  if isinstance(first, str) or (isinstance(first, Const) and isinstance(first.value, str)):
    shape_ops.append(el.require_static(first, "subscripts"))
    for op in operands[1:]:
      shape_ops.append(_static_shape_for_path(el, op))
  else:
    i = 0
    while i < len(operands):
      if i == len(operands) - 1:
        sub = operands[i]
        if isinstance(sub, ListVal):
          shape_ops.append([el.require_static(x, "subscripts") for x in sub.items])
        elif isinstance(sub, (list, tuple)):
          shape_ops.append([el.require_static(x, "subscripts") for x in sub])
        else:
          shape_ops.append(el.require_static(sub, "subscripts"))
        break
      shape_ops.append(_static_shape_for_path(el, operands[i]))
      sub = operands[i + 1]
      if isinstance(sub, ListVal):
        shape_ops.append([el.require_static(x, "subscripts") for x in sub.items])
      elif isinstance(sub, (list, tuple)):
        shape_ops.append([el.require_static(x, "subscripts") for x in sub])
      else:
        shape_ops.append(el.require_static(sub, "subscripts"))
      i += 2

  oe = sys.modules.get("opt_einsum")
  if oe is not None:
    path, info = oe.contract_path(
      *shape_ops,
      optimize=opt_val,
      use_blas=use_blas_val,
      einsum_call=einsum_call_val,
      memory_limit=mem_val,
      shapes=True,
    )
  else:
    dummy = [shape_ops[0], *(np.empty(s, dtype=np.float32) for s in shape_ops[1:])]
    path, info = np.einsum_path(*dummy, optimize="greedy")
    path = list(path[1:])

  if einsum_call_val:
    return (shape_ops[0] if isinstance(shape_ops[0], str) else "", path)
  lifted_path = tuple(tuple(Const(int(k), I) for k in step) for step in path)
  return (lifted_path, info)


def _contract_expr_apply(subscripts, total_n, constants_map, *arrays, backend="numpy", out=None):
  raise AssertionError("_contract_expr_apply is only invoked in staged compilation")


@register(_contract_expr_apply, name="opt_einsum.ContractExpression")
def _contract_expr_apply_staged(el, subscripts, total_n, constants_map, *arrays, backend="numpy", out=None):
  _ = backend
  if out is not None and not (isinstance(out, Const) and out.value is None):
    raise el.error(TypeInferenceError, "opt_einsum.ContractExpression: out= argument is not supported in compiled code")
  expected_dyn = total_n - len(constants_map)
  if len(arrays) != expected_dyn:
    raise el.error(
      TypeInferenceError,
      f"opt_einsum.ContractExpression expected {expected_dyn} array arguments, got {len(arrays)}",
    )
  merged: list[Any] = []
  dyn_iter = iter(arrays)
  for idx in range(total_n):
    if idx in constants_map:
      merged.append(constants_map[idx])
    else:
      merged.append(next(dyn_iter))
  return numpy_lib.einsum(el, subscripts, *merged, optimize=True)


def _opt_einsum_contract_expression_staged(
  el,
  subscripts,
  *shapes,
  constants=None,
  optimize="greedy",
  memory_limit=None,
  use_blas=True,
):
  """Stage ``opt_einsum.contract_expression`` as a compile-time callable lowering to ``einsum``."""
  _ = (optimize, memory_limit, use_blas)
  sub_str = el.require_static(subscripts, "subscripts of opt_einsum.contract_expression")
  const_indices: set[int] = set()
  if constants is not None and not (isinstance(constants, Const) and constants.value is None):
    raw_c = constants.items if isinstance(constants, ListVal) else constants
    if isinstance(raw_c, (list, tuple, set, frozenset)):
      for c in raw_c:
        const_indices.add(int(el.static_int(c, "constants")))
    else:
      raise el.error(TypeInferenceError, "opt_einsum.contract_expression: constants must be a sequence of indices")
  constants_map: dict[int, Any] = {}
  for idx in sorted(const_indices):
    if not 0 <= idx < len(shapes):
      raise el.error(StaticValueError, f"opt_einsum.contract_expression: constant index {idx} out of range")
    constants_map[idx] = shapes[idx]
  return Partial(_contract_expr_apply, (sub_str, len(shapes), constants_map))


def _call_external_contract_expression(expr_obj):
  """Wrap an eagerly constructed ``opt_einsum.contract.ContractExpression`` for ``@par.jit``."""

  def _impl(el, *arrays, backend="numpy", out=None):
    _ = backend
    if out is not None and not (isinstance(out, Const) and out.value is None):
      raise el.error(
        TypeInferenceError, "opt_einsum.ContractExpression: out= argument is not supported in compiled code"
      )
    subs = getattr(expr_obj, "contraction", None)
    if not isinstance(subs, str):
      raise el.error(TypeInferenceError, "opt_einsum.ContractExpression is missing subscripts metadata")
    consts = getattr(expr_obj, "constants", None) or {}
    if consts:
      total_n = len(arrays) + len(consts)
      merged: list[Any] = []
      dyn_iter = iter(arrays)
      for idx in range(total_n):
        if idx in consts:
          merged.append(el.lift(consts[idx]))
        else:
          merged.append(next(dyn_iter))
      return numpy_lib.einsum(el, subs, *merged, optimize=True)
    return numpy_lib.einsum(el, subs, *arrays, optimize=True)

  return _impl


def _register_optional_einops() -> None:
  """Register ``einops`` helpers when ``einops`` is imported."""
  mod = sys.modules.get("einops")
  if mod is None:
    return
  for attr, impl in (
    ("rearrange", _rearrange_staged),
    ("repeat", _repeat_staged),
    ("reduce", _reduce_staged),
    ("parse_shape", _parse_shape_staged),
    ("pack", _pack_staged),
    ("unpack", _unpack_staged),
  ):
    fn = getattr(mod, attr, None)
    if fn is not None:
      register(fn, name=f"einops.{attr}")(impl)


def _register_optional_opt_einsum() -> None:
  """Register ``opt_einsum`` helpers when ``opt_einsum`` is imported."""
  mod = sys.modules.get("opt_einsum")
  if mod is None:
    return
  for attr, impl in (
    ("contract", _opt_einsum_contract_staged),
    ("contract_path", _opt_einsum_contract_path_staged),
    ("contract_expression", _opt_einsum_contract_expression_staged),
  ):
    fn = getattr(mod, attr, None)
    if fn is not None:
      register(fn, name=f"opt_einsum.{attr}")(impl)


# If third-party packages were already imported before parakeet, wire them immediately.
if "einops" in sys.modules:
  _register_optional_einops()
if "opt_einsum" in sys.modules:
  _register_optional_opt_einsum()
