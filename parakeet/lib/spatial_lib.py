"""Law 5 generalized: 3D Morton ordering, 3D AABB tile pruning, and CSR BlockMask sparse FlashAttention."""

from __future__ import annotations

import math

from ..errors import TypeInferenceError, UnsupportedError
from ..ndtypes import Bool, UInt64
from ..spatial import BlockMask
from ..syntax import ops
from ..syntax.ir import Assign, Const, Expr, ForRange, If, Load, Store, Var
from ..syntax.ops import ONE, ZERO, I, cast, cmp, iadd, idiv, imax, imin, imul
from ..syntax.values import ArrayVal, describe
from .adverbs import libfunction

# ---------------------------------------------------------------------------
# 1. 3D Morton (Z-order) spatial ordering
# ---------------------------------------------------------------------------


def _spread_bits_20(v: Expr) -> Expr:
  """Spread the lower 20 bits of ``v`` (uint64) so adjacent bits sit 3 positions apart."""
  u = ops.prim("bitand", (cast(v, UInt64), Const(0xFFFFF, UInt64)), UInt64)
  u = ops.prim(
    "bitand",
    (
      ops.prim("bitor", (u, ops.prim("lshift", (u, Const(32, UInt64)), UInt64)), UInt64),
      Const(0x001F00000000FFFF, UInt64),
    ),
    UInt64,
  )
  u = ops.prim(
    "bitand",
    (
      ops.prim("bitor", (u, ops.prim("lshift", (u, Const(16, UInt64)), UInt64)), UInt64),
      Const(0x001F0000FF0000FF, UInt64),
    ),
    UInt64,
  )
  u = ops.prim(
    "bitand",
    (
      ops.prim("bitor", (u, ops.prim("lshift", (u, Const(8, UInt64)), UInt64)), UInt64),
      Const(0x100F00F00F00F00F, UInt64),
    ),
    UInt64,
  )
  u = ops.prim(
    "bitand",
    (
      ops.prim("bitor", (u, ops.prim("lshift", (u, Const(4, UInt64)), UInt64)), UInt64),
      Const(0x10C30C30C30C30C3, UInt64),
    ),
    UInt64,
  )
  u = ops.prim(
    "bitand",
    (
      ops.prim("bitor", (u, ops.prim("lshift", (u, Const(2, UInt64)), UInt64)), UInt64),
      Const(0x1249249249249249, UInt64),
    ),
    UInt64,
  )
  return u


@libfunction("morton_order")
def morton_order(el, coords):
  """Return permutation indices ordering 3D ``coords`` ``(N, 3)`` along a 60-bit Morton Z-order curve."""
  c = el.as_concrete(el.as_array(coords, "coords"))
  if c.rank != 2 or c.elt.kind != "f":
    raise el.error(TypeInferenceError, f"morton_order() expects a 2D float array of shape (N, 3), got {describe(c)}")
  n = c.shape[0]
  if el.options.bounds_check:
    el.check(cmp("eq", c.shape[1], Const(3, I)), "ValueError", "morton_order() requires 3D coordinates (N, 3)")
  elt = c.elt
  # Compute finite bounding box per axis in O(N)
  from .numpy_lib import amax, amin

  lo = el.alloc_array(elt, (Const(3, I),), zero=True, label="m_lo")
  hi = el.alloc_array(elt, (Const(3, I),), zero=True, label="m_hi")
  zero_f = Const(0.0, elt)
  pos_inf = Const(math.inf, elt)
  neg_inf = Const(-math.inf, elt)
  bbox_blk: list = []
  with el.in_block(bbox_blk):
    for axis_k in range(3):
      col = el.getitem(c, (slice(None, None, None), Const(axis_k, I)))
      # Replace non-finite values with +inf for min and -inf for max so NaNs never skew finite bounds
      safe_min = el.delayed(
        elt,
        (n,),
        lambda idx, _col=col: ops.select(
          ops.prim("isfinite", (el.elem(_col, idx),), Bool), el.elem(_col, idx), pos_inf
        ),
        roots=el.get_roots(col),
        cost=2,
      )
      safe_max = el.delayed(
        elt,
        (n,),
        lambda idx, _col=col: ops.select(
          ops.prim("isfinite", (el.elem(_col, idx),), Bool), el.elem(_col, idx), neg_inf
        ),
        roots=el.get_roots(col),
        cost=2,
      )
      mn = el.tmp(el.as_scalar(amin(el, safe_min, None, keepdims=False)), "mn")
      mx = el.tmp(el.as_scalar(amax(el, safe_max, None, keepdims=False)), "mx")
      valid = ops.land(ops.prim("isfinite", (mn,), Bool), ops.prim("isfinite", (mx,), Bool))
      el.emit(Store(lo.buf, Const(axis_k, I), ops.select(valid, mn, zero_f)))
      el.emit(Store(hi.buf, Const(axis_k, I), ops.select(valid, mx, zero_f)))
  el.emit(If(cmp("gt", n, ZERO), bbox_blk, []))

  scale_max = Const(1048575.0, elt)  # 2^20 - 1
  eps = Const(1e-12, elt)
  codes = el.alloc_array(UInt64, (n,), label="morton_code")

  def encode_i(idx):
    i = idx[0]
    qs = []
    for k in range(3):
      ck = el.tmp(el.elem(c, (i, Const(k, I))), "ck")
      mn = Load(lo.buf, Const(k, I))
      mx = Load(hi.buf, Const(k, I))
      span = ops.prim("max", (ops.prim("sub", (mx, mn), elt), eps), elt)
      norm = ops.prim("div", (ops.prim("sub", (ck, mn), elt), span), elt)
      clamped = ops.prim("min", (ops.prim("max", (norm, Const(0.0, elt)), elt), Const(1.0, elt)), elt)
      safe = ops.select(ops.prim("isfinite", (ck,), Bool), clamped, Const(0.0, elt))
      q_int = cast(ops.prim("mul", (safe, scale_max), elt), UInt64)
      qs.append(_spread_bits_20(q_int))
    code = ops.prim(
      "bitor",
      (
        ops.prim("bitor", (qs[0], ops.prim("lshift", (qs[1], Const(1, UInt64)), UInt64)), UInt64),
        ops.prim("lshift", (qs[2], Const(2, UInt64)), UInt64),
      ),
      UInt64,
    )
    el.emit(Store(codes.buf, i, code))

  el.index_map((n,), encode_i, ordered=False)
  from .numpy_lib import argsort

  return argsort(el, codes, axis=-1)


# ---------------------------------------------------------------------------
# 2. Per-tile 3D AABB builder & AABB-pruned spatial cutoff operators
# ---------------------------------------------------------------------------


def _build_tile_aabbs(el, coords: ArrayVal, tile_size: int) -> tuple[ArrayVal, ArrayVal, ArrayVal, Expr]:
  """Build per-tile 3D AABBs ``(mins[T, 3], maxs[T, 3], has_nan[T], num_tiles)`` in O(N)."""
  n = coords.shape[0]
  elt = coords.elt
  bs = Const(tile_size, I)
  n_tiles = el.tmp(idiv(iadd(n, Const(tile_size - 1, I)), bs), "ntiles")
  mins = el.alloc_array(elt, (n_tiles, Const(3, I)), label="aabb_min")
  maxs = el.alloc_array(elt, (n_tiles, Const(3, I)), label="aabb_max")
  has_nan = el.alloc_array(Bool, (n_tiles,), label="aabb_nan")

  def build_t(idx):
    t = idx[0]
    t0 = el.tmp(imul(t, bs), "t0")
    t1 = el.tmp(imin(iadd(t0, bs), n), "t1")
    mn_x = Var("mnx", elt)
    mn_y = Var("mny", elt)
    mn_z = Var("mnz", elt)
    mx_x = Var("mxx", elt)
    mx_y = Var("mxy", elt)
    mx_z = Var("mxz", elt)
    nan_f = Var("nanf", Bool)
    for v in (mn_x, mn_y, mn_z, mx_x, mx_y, mx_z, nan_f):
      el.mutables.add(v.uid)
    el.emit(Assign(mn_x, Const(math.inf, elt)))
    el.emit(Assign(mn_y, Const(math.inf, elt)))
    el.emit(Assign(mn_z, Const(math.inf, elt)))
    el.emit(Assign(mx_x, Const(-math.inf, elt)))
    el.emit(Assign(mx_y, Const(-math.inf, elt)))
    el.emit(Assign(mx_z, Const(-math.inf, elt)))
    el.emit(Assign(nan_f, ops.FALSE))
    i = Var("i", I)
    el.nonneg.add(i.uid)
    sc = el.new_scope("loop")
    body: list = []
    with el.in_block(body, sc, loop=True):
      cx = el.tmp(el.elem(coords, (i, Const(0, I))), "cx")
      cy = el.tmp(el.elem(coords, (i, Const(1, I))), "cy")
      cz = el.tmp(el.elem(coords, (i, Const(2, I))), "cz")
      any_nan = ops.lor(
        ops.prim("isnan", (cx,), Bool),
        ops.lor(ops.prim("isnan", (cy,), Bool), ops.prim("isnan", (cz,), Bool)),
      )
      el.emit(Assign(nan_f, ops.lor(nan_f, any_nan)))
      el.emit(Assign(mn_x, ops.prim("min", (mn_x, cx), elt)))
      el.emit(Assign(mn_y, ops.prim("min", (mn_y, cy), elt)))
      el.emit(Assign(mn_z, ops.prim("min", (mn_z, cz), elt)))
      el.emit(Assign(mx_x, ops.prim("max", (mx_x, cx), elt)))
      el.emit(Assign(mx_y, ops.prim("max", (mx_y, cy), elt)))
      el.emit(Assign(mx_z, ops.prim("max", (mx_z, cz), elt)))
    el.emit(ForRange(i, t0, t1, ONE, body, sc))
    for k, (mnv, mxv) in enumerate(((mn_x, mx_x), (mn_y, mx_y), (mn_z, mx_z))):
      el.emit(Store(mins.buf, el.index_expr(mins, (t, Const(k, I))), mnv))
      el.emit(Store(maxs.buf, el.index_expr(maxs, (t, Const(k, I))), mxv))
    el.emit(Store(has_nan.buf, t, nan_f))

  el.index_map((n_tiles,), build_t, ordered=False)
  return mins, maxs, has_nan, n_tiles


def _aabb_may_interact(el, qmin, qmax, qnan, qt, kmin, kmax, knan, kt, r2: Expr, elt) -> Expr:
  """Return True if 3D AABBs ``(qt, kt)`` are within ``r2`` OR either tile contains a NaN."""
  zero_f = Const(0.0, elt)
  acc = zero_f
  for k in range(3):
    kc = Const(k, I)
    d1 = ops.prim("sub", (el.elem(qmin, (qt, kc)), el.elem(kmax, (kt, kc))), elt)
    d2 = ops.prim("sub", (el.elem(kmin, (kt, kc)), el.elem(qmax, (qt, kc))), elt)
    dk = ops.prim("max", (zero_f, ops.prim("max", (d1, d2), elt)), elt)
    acc = ops.prim("add", (acc, ops.prim("mul", (dk, dk), elt)), elt)
  any_nan = ops.lor(el.elem(qnan, (qt,)), el.elem(knan, (kt,)))
  return ops.lor(any_nan, ops.prim("le", (acc, r2), Bool))


@libfunction("spatial_cutoff_sum")
def spatial_cutoff_sum(el, coords_q, coords_k, values, cutoff, weight_fn, *, tile_size=32):
  """3D AABB-pruned pairwise cutoff reduction: ``out[i] = sum_{||x_i - y_j|| <= cutoff} weight_fn(d2) * values[j]``.

  Skips provably disjoint 3D AABB tiles (preserving exact NaN semantics and zero
  ``O(N * M)`` memory).
  """
  cq = el.as_concrete(el.as_array(coords_q, "coords_q"))
  ck = el.as_concrete(el.as_array(coords_k, "coords_k"))
  vals = el.as_concrete(el.as_array(values, "values"))
  if cq.rank != 2 or ck.rank != 2 or cq.elt.kind != "f" or ck.elt.kind != "f":
    raise el.error(TypeInferenceError, "spatial_cutoff_sum() expects (M, 3) and (N, 3) float coordinate arrays")
  if el.options.bounds_check:
    el.check(cmp("eq", cq.shape[1], Const(3, I)), "ValueError", "spatial_cutoff_sum() requires coords_q shape (M, 3)")
    el.check(cmp("eq", ck.shape[1], Const(3, I)), "ValueError", "spatial_cutoff_sum() requires coords_k shape (N, 3)")
    el.check(cmp("eq", vals.shape[0], ck.shape[0]), "ValueError", "spatial_cutoff_sum() values/coords_k lengths differ")
  elt = cq.elt
  if ck.elt is not elt:
    ck = el.as_concrete(el.cast_array(ck, elt))
  if vals.elt is not elt:
    vals = el.as_concrete(el.cast_array(vals, elt))
  ts = el.static_int(tile_size, "tile_size")
  if ts <= 0:
    raise el.error(TypeInferenceError, "tile_size must be positive")
  cut = el.tmp(cast(el.as_scalar(cutoff, "cutoff"), elt), "cut")
  if getattr(el, "_ssa_ad_ctx", None) is not None:
    raise el.error(UnsupportedError, "differentiating through spatial_cutoff_sum() is not supported")
  r2 = el.tmp(
    ops.select(cmp("lt", cut, Const(0.0, elt)), Const(-1.0, elt), ops.prim("mul", (cut, cut), elt)),
    "r2",
  )

  M, N = cq.shape[0], ck.shape[0]
  qmin, qmax, qnan, _ = _build_tile_aabbs(el, cq, ts)
  kmin, kmax, knan, n_ktiles = _build_tile_aabbs(el, ck, ts)

  trailing = vals.shape[1:]
  out = el.alloc_array(elt, (M, *trailing), label="sp_sum")
  bs = Const(ts, I)

  def eval_q(idx):
    qi = idx[0]
    t_idx = idx[1:]
    qt = el.tmp(idiv(qi, bs), "qt")
    qx = el.tmp(el.elem(cq, (qi, Const(0, I))), "qx")
    qy = el.tmp(el.elem(cq, (qi, Const(1, I))), "qy")
    qz = el.tmp(el.elem(cq, (qi, Const(2, I))), "qz")
    acc = Var("acc", elt)
    el.mutables.add(acc.uid)
    el.emit(Assign(acc, Const(0.0, elt)))

    kt = Var("kt", I)
    el.nonneg.add(kt.uid)
    kt_sc = el.new_scope("loop")
    kt_body: list = []
    with el.in_block(kt_body, kt_sc, loop=True):
      may = _aabb_may_interact(el, qmin, qmax, qnan, qt, kmin, kmax, knan, kt, r2, elt)
      tblk: list = []
      with el.in_block(tblk):
        k0 = el.tmp(imul(kt, bs), "k0")
        k1 = el.tmp(imin(iadd(k0, bs), N), "k1")
        kj = Var("kj", I)
        el.nonneg.add(kj.uid)
        kj_sc = el.new_scope("loop")
        kj_body: list = []
        with el.in_block(kj_body, kj_sc, loop=True):
          dx = ops.prim("sub", (qx, el.elem(ck, (kj, Const(0, I)))), elt)
          dy = ops.prim("sub", (qy, el.elem(ck, (kj, Const(1, I)))), elt)
          dz = ops.prim("sub", (qz, el.elem(ck, (kj, Const(2, I)))), elt)
          d2 = el.tmp(
            ops.prim(
              "add",
              (
                ops.prim("add", (ops.prim("mul", (dx, dx), elt), ops.prim("mul", (dy, dy), elt)), elt),
                ops.prim("mul", (dz, dz), elt),
              ),
              elt,
            ),
            "d2",
          )
          in_r = ops.prim("le", (d2, r2), Bool)
          w_blk: list = []
          with el.in_block(w_blk):
            w = cast(el.as_scalar(el.call(weight_fn, [d2]), "weight_fn"), elt)
            el.emit(Assign(acc, ops.prim("add", (acc, ops.prim("mul", (w, el.elem(vals, (kj, *t_idx))), elt)), elt)))
          el.emit(If(in_r, w_blk, []))
        el.emit(ForRange(kj, k0, k1, ONE, kj_body, kj_sc))
      el.emit(If(may, tblk, []))
    el.emit(ForRange(kt, ZERO, n_ktiles, ONE, kt_body, kt_sc))
    el.emit(Store(out.buf, el.index_expr(out, idx), acc))

  el.index_map((M, *trailing), eval_q, ordered=False)
  return out


# ---------------------------------------------------------------------------
# 3. CSR BlockMask block-sparse FlashAttention (Forward + Law 2 Backward)
# ---------------------------------------------------------------------------


def _normalize_qkv_3d_batch(el, x: ArrayVal, what: str) -> tuple[ArrayVal, tuple[Expr, ...]]:
  """Reshape ``(*batch, S, D)`` into ``(B_flat, S, D)``, returning ``(x3, batch_shape)``."""
  if x.rank < 2 or x.elt.kind != "f":
    raise el.error(TypeInferenceError, f"{what} must be >=2D floating-point array, got {describe(x)}")
  batch = x.shape[:-2]
  b_flat = ops.iprod(batch) if batch else ONE
  x3 = el.as_concrete(el.reshape(x, (b_flat, x.shape[-2], x.shape[-1]), checked=False))
  return x3, batch


@libfunction("block_sparse_attention")
def block_sparse_attention(el, q, k, v, block_mask, *, scale=None, causal=False, mask=None):
  """Law 5 CSR ``BlockMask`` sparse FlashAttention (forward + Law 2 ``D_i``-recomputed backward).

  Accepts ``q (*batch, M, K)``, ``k (*batch, N, K)``, ``v (*batch, N, D)`` and a
  :class:`~parakeet.BlockMask`.  Iterates only active CSR key blocks per query
  block, handles empty rows cleanly (output 0), supports optional fine-grained
  ``causal=True`` or elementwise boolean ``mask (M, N)`` inside boundary blocks,
  and differentiates via Law 2 ``D_i``-recomputed backward using CSC ``(col_ptr, row_idx)``.
  """
  if not isinstance(block_mask, BlockMask):
    raise el.error(TypeInferenceError, f"block_sparse_attention() expects a BlockMask, got {describe(block_mask)}")
  q_arr = el.as_array(q, "q")
  k_arr = el.as_array(k, "k")
  v_arr = el.as_array(v, "v")
  q3, batch = _normalize_qkv_3d_batch(el, q_arr, "q")
  k3, _ = _normalize_qkv_3d_batch(el, k_arr, "k")
  v3, _ = _normalize_qkv_3d_batch(el, v_arr, "v")
  elt = q3.elt
  if k3.elt is not elt:
    k3 = el.as_concrete(el.cast_array(k3, elt))
  if v3.elt is not elt:
    v3 = el.as_concrete(el.cast_array(v3, elt))

  B_flat, M, K_dim = q3.shape
  _, N, _ = k3.shape
  _, _, D_dim = v3.shape
  bq = el.static_int(block_mask.block_q, "block_q")
  bk = el.static_int(block_mask.block_k, "block_k")
  is_causal = el.static_bool(causal, "causal") if not isinstance(causal, bool) else causal
  mask_arr = None if mask is None else el.as_concrete(el.as_array(mask, "mask"))
  if el.options.bounds_check:
    el.check(cmp("eq", k3.shape[0], B_flat), "ValueError", "block_sparse_attention() q and k batch sizes differ")
    el.check(cmp("eq", v3.shape[0], B_flat), "ValueError", "block_sparse_attention() q and v batch sizes differ")
    el.check(cmp("eq", k3.shape[2], K_dim), "ValueError", "block_sparse_attention() q and k feature dims differ")
    el.check(cmp("eq", v3.shape[1], N), "ValueError", "block_sparse_attention() k and v sequence lengths differ")
    if mask_arr is not None:
      if mask_arr.rank != 2:
        raise el.error(TypeInferenceError, "block_sparse_attention() mask must be 2D (M, N)")
      el.check(cmp("eq", mask_arr.shape[0], M), "ValueError", "block_sparse_attention() mask rows != M")
      el.check(cmp("eq", mask_arr.shape[1], N), "ValueError", "block_sparse_attention() mask cols != N")
  if scale is None:
    sc = el.tmp(
      ops.select(
        cmp("gt", K_dim, ZERO),
        ops.prim("div", (Const(1.0, elt), ops.prim("sqrt", (cast(K_dim, elt),), elt)), elt),
        Const(0.0, elt),
      ),
      "scale",
    )
  else:
    sc = el.tmp(cast(el.as_scalar(scale, "scale"), elt), "scale")

  row_ptr = el.as_concrete(block_mask.row_ptr)
  col_idx = el.as_concrete(block_mask.col_idx)
  col_ptr = el.as_concrete(block_mask.col_ptr)
  row_idx = el.as_concrete(block_mask.row_idx)

  if getattr(el, "_ssa_ad_ctx", None) is not None:
    from ..ssa import frontend_ad as _fad

    inps = [q3, k3, v3, row_ptr, col_idx, col_ptr, row_idx, sc]
    if mask_arr is not None:
      inps.append(mask_arr)

    def _bsa_primal(*b_inps):
      b_q3, b_k3, b_v3, b_rp, b_ci, b_cp, b_ri, b_sc = b_inps[:8]
      b_mask = b_inps[8] if len(b_inps) > 8 else None
      fwd_o, fwd_lse = _block_sparse_attention_fwd(
        el, b_q3, b_k3, b_v3, b_rp, b_ci, bq, bk, b_sc, is_causal, b_mask, save_lse=True
      )
      res_items = (b_q3, b_k3, b_v3, b_rp, b_ci, b_cp, b_ri, fwd_o, fwd_lse, b_sc) + (
        () if b_mask is None else (b_mask,)
      )
      return fwd_o, res_items

    def _bsa_vjp(el_, res, g):
      r_q3, r_k3, r_v3, r_rp, r_ci, r_cp, r_ri, r_out, r_lse, r_sc = res[:10]
      r_mask = res[10] if len(res) > 10 else None
      dq, dk, dv = _block_sparse_attention_bwd(
        el_, r_q3, r_k3, r_v3, r_rp, r_ci, r_cp, r_ri, bq, bk, r_out, r_lse, r_sc, is_causal, r_mask, g
      )
      pad = (None,) * (len(inps) - 3)
      return (dq, dk, dv, *pad)

    out = _fad.trace_builtin_custom_ad(el, "block_sparse_attention", inps, _bsa_primal, vjp_fn=_bsa_vjp)
    return el.reshape(out, (*batch, M, D_dim), checked=False)

  out, _lse = _block_sparse_attention_fwd(
    el, q3, k3, v3, row_ptr, col_idx, bq, bk, sc, is_causal, mask_arr, save_lse=False
  )
  return el.reshape(out, (*batch, M, D_dim), checked=False)


def _block_sparse_attention_fwd(
  el, q3, k3, v3, row_ptr, col_idx, bq: int, bk: int, sc, is_causal: bool, mask_arr, *, save_lse: bool
):
  elt = q3.elt
  B_flat, M, K_dim = q3.shape
  _, N, _ = k3.shape
  _, _, D_dim = v3.shape
  out = el.alloc_array(elt, (B_flat, M, D_dim), zero=True, label="bsa_out")
  lse = el.alloc_array(elt, (B_flat, M), zero=True, label="bsa_lse") if save_lse else None
  bq_c = Const(bq, I)
  bk_c = Const(bk, I)

  def fwd_row(idx):
    b, qi = idx
    qb = el.tmp(idiv(qi, bq_c), "qb")
    ps = el.tmp(cast(el.elem(row_ptr, (qb,)), I), "ps")
    pe = el.tmp(cast(el.elem(row_ptr, (iadd(qb, ONE),)), I), "pe")

    m = Var("m", elt)
    l_acc = Var("l", elt)
    el.mutables.update((m.uid, l_acc.uid))
    el.emit(Assign(m, Const(-math.inf, elt)))
    el.emit(Assign(l_acc, Const(0.0, elt)))

    p = Var("p", I)
    el.nonneg.add(p.uid)
    psc = el.new_scope("loop")
    pbody: list = []
    with el.in_block(pbody, psc, loop=True):
      kb = el.tmp(cast(el.elem(col_idx, (p,)), I), "kb")
      k0 = el.tmp(imul(kb, bk_c), "k0")
      k1 = el.tmp(imin(iadd(k0, bk_c), N), "k1")
      if is_causal:
        k1 = el.tmp(imin(k1, iadd(qi, ONE)), "k1c")
      kj = Var("kj", I)
      el.nonneg.add(kj.uid)
      ksc = el.new_scope("loop")
      kbody: list = []
      with el.in_block(kbody, ksc, loop=True):
        inner_blk: list = []
        with el.in_block(inner_blk):
          dot = Var("dot", elt)
          el.mutables.add(dot.uid)
          el.emit(Assign(dot, Const(0.0, elt)))
          c = Var("c", I)
          el.nonneg.add(c.uid)
          csc = el.new_scope("loop")
          cb: list = []
          with el.in_block(cb, csc, loop=True):
            el.emit(
              Assign(
                dot,
                ops.prim("add", (dot, ops.prim("mul", (el.elem(q3, (b, qi, c)), el.elem(k3, (b, kj, c))), elt)), elt),
              )
            )
          el.emit(ForRange(c, ZERO, K_dim, ONE, cb, csc))
          score = el.tmp(ops.prim("mul", (dot, sc), elt), "score")
          m_new = el.tmp(ops.prim("max", (m, score), elt), "mn")
          alpha = el.tmp(ops.prim("exp", (ops.prim("sub", (m, m_new), elt),), elt), "alpha")
          beta = el.tmp(ops.prim("exp", (ops.prim("sub", (score, m_new), elt),), elt), "beta")
          el.emit(Assign(l_acc, ops.prim("add", (ops.prim("mul", (l_acc, alpha), elt), beta), elt)))
          el.emit(Assign(m, m_new))
          d = Var("d", I)
          el.nonneg.add(d.uid)
          dsc = el.new_scope("loop")
          db: list = []
          with el.in_block(db, dsc, loop=True):
            opos = el.index_expr(out, (b, qi, d))
            el.emit(
              Store(
                out.buf,
                opos,
                ops.prim(
                  "add",
                  (
                    ops.prim("mul", (Load(out.buf, opos), alpha), elt),
                    ops.prim("mul", (beta, el.elem(v3, (b, kj, d))), elt),
                  ),
                  elt,
                ),
              )
            )
          el.emit(ForRange(d, ZERO, D_dim, ONE, db, dsc))
        if mask_arr is not None:
          el.emit(If(cast(el.elem(mask_arr, (qi, kj)), Bool), inner_blk, []))
        else:
          el.block.extend(inner_blk)
      el.emit(ForRange(kj, k0, k1, ONE, kbody, ksc))
    el.emit(ForRange(p, ps, pe, ONE, pbody, psc))

    has_any = cmp("gt", l_acc, Const(0.0, elt))
    inv_l = el.tmp(ops.select(has_any, ops.prim("div", (Const(1.0, elt), l_acc), elt), Const(0.0, elt)), "inv_l")
    d2 = Var("d2", I)
    el.nonneg.add(d2.uid)
    d2sc = el.new_scope("loop")
    d2b: list = []
    with el.in_block(d2b, d2sc, loop=True):
      opos = el.index_expr(out, (b, qi, d2))
      el.emit(Store(out.buf, opos, ops.prim("mul", (Load(out.buf, opos), inv_l), elt)))
    el.emit(ForRange(d2, ZERO, D_dim, ONE, d2b, d2sc))
    if lse is not None:
      lse_v = ops.select(has_any, ops.prim("add", (m, ops.prim("log", (l_acc,), elt)), elt), Const(-math.inf, elt))
      el.emit(Store(lse.buf, el.index_expr(lse, (b, qi)), lse_v))

  el.index_map((B_flat, M), fwd_row, ordered=False)
  return out, lse


def _block_sparse_attention_bwd(
  el,
  q3,
  k3,
  v3,
  row_ptr,
  col_idx,
  col_ptr,
  row_idx,
  bq: int,
  bk: int,
  fwd_out,
  lse,
  sc,
  is_causal: bool,
  mask_arr,
  g: ArrayVal,
  *,
  need_q: bool = True,
  need_k: bool = True,
  need_v: bool = True,
):
  """Law 2 ``D_i``-recomputed CSR/CSC block-sparse FlashAttention backward (zero atomics)."""
  from ..transforms.ad_builders import emit_flash_dkv_pair, emit_flash_dq_pair, emit_row_dot

  g = el.as_concrete(el.cast_array(g, q3.elt))
  elt = q3.elt
  B_flat, M, K_dim = q3.shape
  _, N, D_dim = v3.shape
  bq_c = Const(bq, I)
  bk_c = Const(bk, I)

  d_vec = emit_row_dot(el, g, fwd_out)
  dq = None
  if need_q:
    dq = el.alloc_array(elt, q3.shape, zero=True, label="bsa_dQ")

    def compute_dq(idx):
      b, qi = idx
      qb = el.tmp(idiv(qi, bq_c), "qb")
      ps = el.tmp(cast(el.elem(row_ptr, (qb,)), I), "ps")
      pe = el.tmp(cast(el.elem(row_ptr, (iadd(qb, ONE),)), I), "pe")
      lse_i = el.tmp(el.elem(lse, (b, qi)), "lse_i")
      d_i = el.tmp(el.elem(d_vec, (b, qi)), "d_i")
      p = Var("p", I)
      el.nonneg.add(p.uid)
      psc = el.new_scope("loop")
      pbody: list = []
      with el.in_block(pbody, psc, loop=True):
        kb = el.tmp(cast(el.elem(col_idx, (p,)), I), "kb")
        k0 = el.tmp(imul(kb, bk_c), "k0")
        k1 = el.tmp(imin(iadd(k0, bk_c), N), "k1")
        if is_causal:
          k1 = el.tmp(imin(k1, iadd(qi, ONE)), "k1c")
        kj = Var("kj", I)
        el.nonneg.add(kj.uid)
        ksc = el.new_scope("loop")
        kbody: list = []
        with el.in_block(kbody, ksc, loop=True):
          inner: list = []
          with el.in_block(inner):
            emit_flash_dq_pair(el, q3, k3, v3, g, dq, (b, qi), (b, kj), lse_i, d_i, sc, K_dim, D_dim, elt)
          if mask_arr is not None:
            el.emit(If(cast(el.elem(mask_arr, (qi, kj)), Bool), inner, []))
          else:
            el.block.extend(inner)
        el.emit(ForRange(kj, k0, k1, ONE, kbody, ksc))
      el.emit(ForRange(p, ps, pe, ONE, pbody, psc))

    el.index_map((B_flat, M), compute_dq, ordered=False)

  dk = None
  dv = None
  if need_k or need_v:
    dk = el.alloc_array(elt, k3.shape, zero=True, label="bsa_dK") if need_k else None
    dv = el.alloc_array(elt, v3.shape, zero=True, label="bsa_dV") if need_v else None

    def compute_dkv(idx):
      b, kj = idx
      kb = el.tmp(idiv(kj, bk_c), "kb")
      ps = el.tmp(cast(el.elem(col_ptr, (kb,)), I), "ps")
      pe = el.tmp(cast(el.elem(col_ptr, (iadd(kb, ONE),)), I), "pe")
      p = Var("p", I)
      el.nonneg.add(p.uid)
      psc = el.new_scope("loop")
      pbody: list = []
      with el.in_block(pbody, psc, loop=True):
        qb = el.tmp(cast(el.elem(row_idx, (p,)), I), "qb")
        q0 = el.tmp(imul(qb, bq_c), "q0")
        q1 = el.tmp(imin(iadd(q0, bq_c), M), "q1")
        if is_causal:
          q0 = el.tmp(imax(q0, kj), "q0c")
        qi = Var("qi", I)
        el.nonneg.add(qi.uid)
        qsc = el.new_scope("loop")
        qbody: list = []
        with el.in_block(qbody, qsc, loop=True):
          inner: list = []
          with el.in_block(inner):
            emit_flash_dkv_pair(el, q3, k3, v3, g, lse, d_vec, dk, dv, (b, qi), (b, kj), sc, K_dim, D_dim, elt)
          if mask_arr is not None:
            el.emit(If(cast(el.elem(mask_arr, (qi, kj)), Bool), inner, []))
          else:
            el.block.extend(inner)
        el.emit(ForRange(qi, q0, q1, ONE, qbody, qsc))
      el.emit(ForRange(p, ps, pe, ONE, pbody, psc))

    el.index_map((B_flat, N), compute_dkv, ordered=False)
  return dq, dk, dv


# ---------------------------------------------------------------------------
# 4. 3D distance-biased Invariant Point Attention (AlphaFold2/3 IPA / SE(3))
# ---------------------------------------------------------------------------


def emit_ipa_attention(
  el,
  q: ArrayVal,
  k: ArrayVal,
  v: ArrayVal,
  coords_q: ArrayVal,
  coords_k: ArrayVal,
  gamma: Expr,
  *,
  scale: Expr | None = None,
  bias: ArrayVal | None = None,
  _return_lse: bool = False,
):
  """Emit 1-pass Law 1 SRAM-tiled 3D distance-biased IPA attention + Law 2 AD node."""
  from ..syntax.ir import IndexTile, MonoidalTilePlan, ReleaseScope, Scope, Stmt, TileStage
  from ..transforms.ad_builders import (
    emit_row_dot,
    emit_stage_axpy,
    emit_stage_axpy_pair,
    emit_stage_dot,
  )
  from ..transforms.ad_builders import (
    inline_stage as _inline_stage,
  )
  from ..transforms.ad_builders import (
    reduce_broadcast_grad as _reduce_broadcast_grad,
  )
  from ..transforms.ad_builders import (
    stage_from_array as _stage_from_array,
  )
  from ..transforms.ad_builders import (
    stage_from_broadcast_array as _stage_from_broadcast_array,
  )
  from ..transforms.lowering import row_major_index

  if q.rank < 2 or k.rank != q.rank or v.rank != q.rank:
    raise el.error(TypeInferenceError, "ipa_attention() requires q, k, v with matching rank >= 2")
  if coords_q.rank < 2 or coords_k.rank < 2 or coords_q.rank > q.rank or coords_k.rank > k.rank:
    raise el.error(TypeInferenceError, "ipa_attention() coords_q/coords_k must have rank in [2, q.rank]")
  elt = q.elt.strong
  if elt.kind != "f":
    raise el.error(TypeInferenceError, "ipa_attention() requires floating-point inputs")
  batch_shape = q.shape[:-2]
  m_dim, k_dim = q.shape[-2], q.shape[-1]
  n_dim, d_dim = k.shape[-2], v.shape[-1]
  c_dim = coords_q.shape[-1]

  for bq_d, bk_d, bv_d in zip(batch_shape, k.shape[:-2], v.shape[:-2]):
    el.check(cmp("eq", bk_d, bq_d), "ValueError", "q and k batch dimensions must match")
    el.check(cmp("eq", bv_d, bq_d), "ValueError", "q and v batch dimensions must match")
  el.check(cmp("eq", k.shape[-1], k_dim), "ValueError", "q and k feature dimensions must match")
  el.check(cmp("eq", v.shape[-2], n_dim), "ValueError", "k and v sequence lengths must match")
  el.check(cmp("eq", coords_q.shape[-2], m_dim), "ValueError", "coords_q length must match q")
  el.check(cmp("eq", coords_k.shape[-2], n_dim), "ValueError", "coords_k length must match k")
  el.check(cmp("eq", coords_k.shape[-1], c_dim), "ValueError", "coords_q and coords_k coordinate dims must match")

  if k.elt.strong is not elt:
    k = el.cast_array(k, elt)
  if v.elt.strong is not elt:
    v = el.cast_array(v, elt)
  if coords_q.elt.strong is not elt:
    coords_q = el.cast_array(coords_q, elt)
  if coords_k.elt.strong is not elt:
    coords_k = el.cast_array(coords_k, elt)
  if bias is not None and bias.elt.strong is not elt:
    bias = el.cast_array(bias, elt)

  q_c = el.as_concrete(q) if q.buf is None else q
  k_c = el.as_concrete(k) if k.buf is None else k
  v_c = el.as_concrete(v) if v.buf is None else v
  xq_c = el.as_concrete(coords_q) if coords_q.buf is None else coords_q
  xk_c = el.as_concrete(coords_k) if coords_k.buf is None else coords_k
  b_c = None if bias is None else (el.as_concrete(bias) if bias.buf is None else bias)

  scale_c = (
    cast(scale, elt)
    if scale is not None
    else ops.select(
      cmp("gt", k_dim, ZERO),
      ops.prim("div", (Const(1.0, elt), ops.prim("sqrt", (cast(k_dim, elt),), elt)), elt),
      Const(0.0, elt),
    )
  )
  gamma_c = cast(gamma, elt)

  if getattr(el, "_ssa_ad_ctx", None) is not None:
    from ..ssa import frontend_ad as _fad

    has_bias = b_c is not None
    inps = [q_c, k_c, v_c, xq_c, xk_c, scale_c, gamma_c] + ([b_c] if has_bias else [])

    def _ipa_primal(*b_inps):
      bq_, bk_, bv_, bxq_, bxk_, bsc_, bgm_ = b_inps[:7]
      bb_ = b_inps[7] if has_bias else None
      o_out, lse_out = emit_ipa_attention(el, bq_, bk_, bv_, bxq_, bxk_, bgm_, scale=bsc_, bias=bb_, _return_lse=True)
      res_items = (bq_, bk_, bv_, bxq_, bxk_, o_out, lse_out, bsc_, bgm_) + ((bb_,) if has_bias else ())
      return o_out, res_items

    def _ipa_vjp(el_, res, g):
      rq, rk, rv, rxq, rxk, ro, rlse, rsc, rgm = res[:9]
      rb = res[9] if has_bias else None
      g_c = el_.as_concrete(el_.cast_array(g, elt))
      d_arr = emit_row_dot(el_, g_c, ro)
      r_bshp = rq.shape[:-2]
      rm, rk_d = rq.shape[-2], rq.shape[-1]
      rn, rd_d = rk.shape[-2], rv.shape[-1]
      rc_d = rxq.shape[-1]

      dq_arr = el_.alloc_array(elt, (*r_bshp, rm, rk_d), zero=True, label="ipa_dq")
      dk_arr = el_.alloc_array(elt, (*r_bshp, rn, rk_d), zero=True, label="ipa_dk")
      dv_arr = el_.alloc_array(elt, (*r_bshp, rn, rd_d), zero=True, label="ipa_dv")
      dxq_arr = el_.alloc_array(elt, (*r_bshp, rm, rc_d), zero=True, label="ipa_dxq")
      dxk_arr = el_.alloc_array(elt, (*r_bshp, rn, rc_d), zero=True, label="ipa_dxk")
      db_arr = el_.alloc_array(elt, (*r_bshp, rm, rn), zero=True, label="ipa_db") if rb is not None else None

      t_all = (*r_bshp, rn) if r_bshp else (rn,)
      t_shp: tuple[Expr | None, ...] = (*(ONE,) * len(r_bshp), None) if r_bshp else (rn,)
      b_orig = tuple(Var("ibo", I) for _ in t_all)
      b_ext = tuple(Var("ibe", I) for _ in t_all)
      bv_vars = b_orig[:-1] if r_bshp else ()

      q_st = _stage_from_array(el_, rq, bv_vars, "ibq")
      k_st = _stage_from_array(el_, rk, bv_vars, "ibk")
      v_st = _stage_from_array(el_, rv, bv_vars, "ibv")
      do_st = _stage_from_array(el_, g_c, bv_vars, "ibdo")
      xq_st = _stage_from_broadcast_array(el_, rxq, bv_vars, r_bshp, "ibxq")
      xk_st = _stage_from_broadcast_array(el_, rxk, bv_vars, r_bshp, "ibxk")
      bias_st = _stage_from_broadcast_array(el_, rb, bv_vars, r_bshp, "ibbias") if rb is not None else None

      b_body: list[Stmt] = []
      b_scope = Scope("loop")
      z_c = Const(0.0, elt)
      neg2_g = ops.prim("mul", (Const(-2.0, elt), rgm), elt)
      j_lp = Var("ibj", I)
      j_blk: list[Stmt] = []
      i_lp = Var("ibi", I)
      i_blk: list[Stmt] = []

      s_acc = emit_stage_dot(i_blk, rk_d, q_st, i_lp, k_st, j_lp, elt, "ibs", _inline_stage)
      c_lp = Var("ibc", I)
      sq_acc = Var("ibsq", elt)
      i_blk.append(Assign(sq_acc, z_c))
      c_blk: list[Stmt] = []
      xqv = _inline_stage(xq_st, (i_lp, c_lp), c_blk)
      xkv = _inline_stage(xk_st, (j_lp, c_lp), c_blk)
      cdf = Var("ibcdf", elt)
      c_blk.append(Assign(cdf, ops.prim("sub", (xqv, xkv), elt)))
      c_blk.append(Assign(sq_acc, ops.prim("add", (sq_acc, ops.prim("mul", (cdf, cdf), elt)), elt)))
      i_blk.append(ForRange(c_lp, ZERO, rc_d, ONE, c_blk, Scope("loop"), simd=True, reduction=("add", [sq_acc])))

      s_eff: Expr = ops.prim("sub", (ops.prim("mul", (s_acc, rsc), elt), ops.prim("mul", (rgm, sq_acc), elt)), elt)
      if bias_st is not None:
        s_eff = ops.prim("add", (s_eff, cast(_inline_stage(bias_st, (i_lp, j_lp), i_blk), elt)), elt)

      row_i = row_major_index((*bv_vars, i_lp), (*r_bshp, rm))
      row_j = row_major_index((*bv_vars, j_lp), (*r_bshp, rn))
      lse_i = Load(rlse.buf, iadd(rlse.offset, row_i))
      d_i = Load(d_arr.buf, iadd(d_arr.offset, row_i))
      p_ij = Var("ibp", elt)
      i_blk.append(Assign(p_ij, ops.prim("exp", (ops.prim("sub", (s_eff, lse_i), elt),), elt)))
      dp_acc = emit_stage_dot(i_blk, rd_d, do_st, i_lp, v_st, j_lp, elt, "ibdp", _inline_stage)
      ds_u = Var("ibds_u", elt)
      i_blk.append(Assign(ds_u, ops.prim("mul", (p_ij, ops.prim("sub", (dp_acc, d_i), elt)), elt)))
      if db_arr is not None:
        i_blk.append(Store(db_arr.buf, iadd(imul(row_i, rn), j_lp), ds_u))
      ds_ij = Var("ibds", elt)
      i_blk.append(Assign(ds_ij, ops.prim("mul", (ds_u, rsc), elt)))
      emit_stage_axpy(i_blk, rd_d, dv_arr, row_j, do_st, i_lp, p_ij, elt, "idv", _inline_stage)
      emit_stage_axpy_pair(
        i_blk, rk_d, dq_arr, row_i, dk_arr, row_j, q_st, i_lp, k_st, j_lp, ds_ij, elt, "idk", True, True, _inline_stage
      )
      dc_coef = Var("idc_coef", elt)
      i_blk.append(Assign(dc_coef, ops.prim("mul", (neg2_g, ds_u), elt)))
      dxq_b = Var("idxq_b", I)
      dxk_b = Var("idxk_b", I)
      i_blk.append(Assign(dxq_b, imul(row_i, rc_d)))
      i_blk.append(Assign(dxk_b, imul(row_j, rc_d)))
      dc_c = Var("idcc", I)
      dc_blk: list[Stmt] = []
      xqv2 = _inline_stage(xq_st, (i_lp, dc_c), dc_blk)
      xkv2 = _inline_stage(xk_st, (j_lp, dc_c), dc_blk)
      gc = Var("ibgc", elt)
      dc_blk.append(Assign(gc, ops.prim("mul", (dc_coef, ops.prim("sub", (xqv2, xkv2), elt)), elt)))
      pos_q = iadd(dxq_b, dc_c)
      dc_blk.append(Store(dxq_arr.buf, pos_q, ops.prim("add", (Load(dxq_arr.buf, pos_q), gc), elt)))
      pos_k = iadd(dxk_b, dc_c)
      dc_blk.append(Store(dxk_arr.buf, pos_k, ops.prim("sub", (Load(dxk_arr.buf, pos_k), gc), elt)))
      i_blk.append(ForRange(dc_c, ZERO, rc_d, ONE, dc_blk, Scope("loop"), simd=True))
      j_blk.append(ForRange(i_lp, ZERO, rm, ONE, i_blk, Scope("loop")))
      b_body.append(ForRange(j_lp, ZERO, rn, ONE, j_blk, Scope("loop")))
      b_body.append(ReleaseScope(b_scope))

      out_bufs_b: dict[str, Var] = {
        "dq": dq_arr.buf,
        "dk": dk_arr.buf,
        "dv": dv_arr.buf,
        "dxq": dxq_arr.buf,
        "dxk": dxk_arr.buf,
      }
      if db_arr is not None:
        out_bufs_b["db"] = db_arr.buf
      stages_b: dict[str, TileStage] = {"q": q_st, "k": k_st, "v": v_st, "do": do_st, "xq": xq_st, "xk": xk_st}
      if bias_st is not None:
        stages_b["bias"] = bias_st
      aux_b: dict[str, Expr] = {
        "lse_buf": rlse.buf,
        "lse_offset": rlse.offset,
        "d_buf": d_arr.buf,
        "d_offset": d_arr.offset,
        "active_q": Const(1, I),
        "active_k": Const(1, I),
        "active_v": Const(1, I),
        "active_b": Const(1 if db_arr is not None else 0, I),
        "bias_sign": Const(1.0, elt),
        "ipa_gamma": rgm,
        "ipa_c_dim": rc_d,
        "active_xq": Const(1, I),
        "active_xk": Const(1, I),
      }
      b_plan = MonoidalTilePlan(
        kind="flash_monoid_bwd",
        elt=elt,
        batch_shape=r_bshp,
        batch_index=bv_vars,
        m_dim=rm,
        n_dim=rn,
        k_dim=rk_d,
        d_dim=rd_d,
        stages=stages_b,
        score_op="dot",
        score_scale=rsc,
        out_bufs=out_bufs_b,
        aux_exprs=aux_b,
      )
      el_.emit(
        IndexTile(
          shape=t_all,
          tile_shape=t_shp,
          origin=b_orig,
          extent=b_ext,
          stages=[],
          body=b_body,
          scope=b_scope,
          level="shared",
          parallel=True,
          loc=el_.loc(),
          monoidal_tile=b_plan,
        )
      )
      dxq_r = _reduce_broadcast_grad(el_, dxq_arr, rxq)
      dxk_r = _reduce_broadcast_grad(el_, dxk_arr, rxk)
      if db_arr is not None and rb is not None:
        db_r = _reduce_broadcast_grad(el_, db_arr, rb)
        return (dq_arr, dk_arr, dv_arr, dxq_r, dxk_r, None, None, db_r)
      return (dq_arr, dk_arr, dv_arr, dxq_r, dxk_r, None, None)

    return _fad.trace_builtin_custom_ad(el, "ipa_attention", inps, _ipa_primal, vjp_fn=_ipa_vjp)

  want_ad = _return_lse

  o_arr = el.alloc_array(elt, (*batch_shape, m_dim, d_dim), zero=False, label="ipa_o")
  lse_arr = el.alloc_array(elt, (*batch_shape, m_dim), zero=False, label="ipa_lse") if want_ad else None

  shape = (*batch_shape, m_dim)
  tile_shape: tuple[Expr | None, ...] = (ONE,) * len(shape)
  origin = tuple(Var("io", I) for _ in shape)
  extent = tuple(Var("ie", I) for _ in shape)
  b_vars = origin[:-1]
  i_var = origin[-1]

  q_st = _stage_from_array(el, q_c, b_vars, "iq")
  k_st = _stage_from_array(el, k_c, b_vars, "ik")
  v_st = _stage_from_array(el, v_c, b_vars, "iv")
  xq_st = _stage_from_broadcast_array(el, xq_c, b_vars, batch_shape, "ixq")
  xk_st = _stage_from_broadcast_array(el, xk_c, b_vars, batch_shape, "ixk")
  bias_st = _stage_from_broadcast_array(el, b_c, b_vars, batch_shape, "ibias") if b_c is not None else None

  body: list[Stmt] = []
  scope = Scope("loop")
  row_flat = row_major_index((*b_vars, i_var), shape)
  o_row_base = Var("io_base", I)
  body.append(Assign(o_row_base, imul(row_flat, d_dim)))
  zero_c = Const(0.0, elt)
  one_c = Const(1.0, elt)
  d0 = Var("id0", I)
  body.append(
    ForRange(d0, ZERO, d_dim, ONE, [Store(o_arr.buf, iadd(o_row_base, d0), zero_c)], Scope("loop"), simd=True)
  )

  m_acc = Var("im_acc", elt)
  l_acc = Var("il_acc", elt)
  body.append(Assign(m_acc, Const(float("-inf"), elt)))
  body.append(Assign(l_acc, zero_c))

  j_lp = Var("ij", I)
  j_blk: list[Stmt] = []
  s_acc = emit_stage_dot(j_blk, k_dim, q_st, i_var, k_st, j_lp, elt, "is", _inline_stage)

  c_lp = Var("ic", I)
  sq_acc = Var("isq_acc", elt)
  j_blk.append(Assign(sq_acc, zero_c))
  c_blk: list[Stmt] = []
  xqv = _inline_stage(xq_st, (i_var, c_lp), c_blk)
  xkv = _inline_stage(xk_st, (j_lp, c_lp), c_blk)
  cdf = Var("icdf", elt)
  c_blk.append(Assign(cdf, ops.prim("sub", (xqv, xkv), elt)))
  c_blk.append(Assign(sq_acc, ops.prim("add", (sq_acc, ops.prim("mul", (cdf, cdf), elt)), elt)))
  j_blk.append(ForRange(c_lp, ZERO, c_dim, ONE, c_blk, Scope("loop"), simd=True, reduction=("add", [sq_acc])))

  s_val: Expr = ops.prim("sub", (ops.prim("mul", (s_acc, scale_c), elt), ops.prim("mul", (gamma_c, sq_acc), elt)), elt)
  if bias_st is not None:
    bv = cast(_inline_stage(bias_st, (i_var, j_lp), j_blk), elt)
    s_val = ops.prim("add", (s_val, bv), elt)
  s_cur = Var("is_cur", elt)
  j_blk.append(Assign(s_cur, s_val))

  m_new = Var("im_new", elt)
  alpha = Var("ialpha", elt)
  beta = Var("ibeta", elt)
  is_first = cmp("eq", j_lp, ZERO)
  j_blk.append(Assign(m_new, ops.select(is_first, s_cur, ops.prim("max", (m_acc, s_cur), elt))))
  j_blk.append(
    Assign(alpha, ops.select(is_first, zero_c, ops.prim("exp", (ops.prim("sub", (m_acc, m_new), elt),), elt)))
  )
  j_blk.append(Assign(beta, ops.select(is_first, one_c, ops.prim("exp", (ops.prim("sub", (s_cur, m_new), elt),), elt))))
  j_blk.append(Assign(l_acc, ops.prim("add", (ops.prim("mul", (l_acc, alpha), elt), beta), elt)))
  j_blk.append(Assign(m_acc, m_new))

  d_lp = Var("id", I)
  d_blk: list[Stmt] = []
  vv = _inline_stage(v_st, (j_lp, d_lp), d_blk)
  o_pos = iadd(o_row_base, d_lp)
  d_blk.append(
    Store(
      o_arr.buf,
      o_pos,
      ops.prim("add", (ops.prim("mul", (Load(o_arr.buf, o_pos), alpha), elt), ops.prim("mul", (beta, vv), elt)), elt),
    )
  )
  j_blk.append(ForRange(d_lp, ZERO, d_dim, ONE, d_blk, Scope("loop"), simd=True))
  body.append(ForRange(j_lp, ZERO, n_dim, ONE, j_blk, Scope("loop")))

  inv_l = Var("iinv_l", elt)
  has_any = cmp("gt", l_acc, zero_c)
  body.append(Assign(inv_l, ops.select(has_any, ops.prim("div", (one_c, l_acc), elt), zero_c)))
  d_end = Var("id_end", I)
  end_pos = iadd(o_row_base, d_end)
  body.append(
    ForRange(
      d_end,
      ZERO,
      d_dim,
      ONE,
      [Store(o_arr.buf, end_pos, ops.prim("mul", (Load(o_arr.buf, end_pos), inv_l), elt))],
      Scope("loop"),
      simd=True,
    )
  )
  out_bufs: dict[str, Var] = {"o": o_arr.buf}
  if lse_arr is not None:
    lse_val = ops.select(
      has_any, ops.prim("add", (m_acc, ops.prim("log", (l_acc,), elt)), elt), Const(float("-inf"), elt)
    )
    body.append(Store(lse_arr.buf, row_flat, lse_val))
    out_bufs["lse"] = lse_arr.buf
  body.append(ReleaseScope(scope))

  stages: dict[str, TileStage] = {"q": q_st, "k": k_st, "v": v_st, "xq": xq_st, "xk": xk_st}
  if bias_st is not None:
    stages["bias"] = bias_st
  plan = MonoidalTilePlan(
    kind="flash_monoid",
    elt=elt,
    batch_shape=batch_shape,
    batch_index=b_vars,
    m_dim=m_dim,
    n_dim=n_dim,
    k_dim=k_dim,
    d_dim=d_dim,
    stages=stages,
    score_op="dot",
    score_scale=scale_c,
    out_bufs=out_bufs,
    aux_exprs={"ipa_gamma": gamma_c, "ipa_c_dim": c_dim},
    split_k=False,
  )
  el.emit(
    IndexTile(
      shape=shape,
      tile_shape=tile_shape,
      origin=origin,
      extent=extent,
      stages=[],
      body=body,
      scope=scope,
      level="shared",
      parallel=True,
      loc=el.loc(),
      monoidal_tile=plan,
    )
  )
  el.record_store(o_arr)
  if lse_arr is not None:
    el.record_store(lse_arr)

  if _return_lse:
    assert lse_arr is not None
    return (o_arr, lse_arr)
  return o_arr
