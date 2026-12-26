"""Algebraic index simplification for lowered loop bodies.

Eliminates redundant integer floor-divisions and div-mod round-trips introduced
by lowering reshaped/transposed operators (e.g. ``(row * W + j) // W -> row``
for ``0 <= j < W``, ``q * T + (x - q * T) -> x``, and collapsing degenerate
chunk-unravel loops into flat ``ForRange(start, stop)`` when only the flat
index survives).
"""

from __future__ import annotations

from collections import Counter

from ..ndtypes import BufType, Int64
from ..syntax import ir
from ..syntax.ir import (
  Alloc,
  ArrayParam,
  Assign,
  Break,
  Cast,
  Check,
  Const,
  Expr,
  ForRange,
  If,
  Load,
  ParLoop,
  Prim,
  RtCall,
  Store,
  Var,
  While,
)
from ..syntax.ops import ONE, iadd, isub

_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1


def _is_int64(e: Expr) -> bool:
  t = e.type
  return not isinstance(t, BufType) and t.kind == "i" and t.bits == 64


def _ekey(e: Expr) -> tuple:
  if isinstance(e, Var):
    return ("v", e.uid)
  if isinstance(e, Const):
    return ("c", e.type.kind, e.type.bits, e.value)
  if isinstance(e, Cast):
    if _is_int64(e) and _is_int64(e.arg):
      return _ekey(e.arg)
    return ("cast", e.type.kind, e.type.bits, _ekey(e.arg))
  if isinstance(e, Prim):
    if e.op in ("add", "mul") and len(e.args) == 2:
      k0, k1 = _ekey(e.args[0]), _ekey(e.args[1])
      return ("p", e.op, k0, k1) if k0 <= k1 else ("p", e.op, k1, k0)
    return ("p", e.op, tuple(_ekey(a) for a in e.args))
  if isinstance(e, Load):
    return ("l", e.buf.uid, _ekey(e.index))
  return ("o", id(e))


def _strip_i64_cast(e: Expr) -> Expr:
  while isinstance(e, Cast) and _is_int64(e) and _is_int64(e.arg):
    e = e.arg
  return e


def _is_pure_scalar_expr(e: Expr) -> bool:
  return all(isinstance(x, (Const, Var, Cast, Prim)) and not isinstance(x.type, BufType) for x in ir.walk_expr(e))


def _expr_vars(e: Expr) -> set[int]:
  return {x.uid for x in ir.walk_expr(e) if isinstance(x, Var)}


class _IndexEnv:
  __slots__ = (
    "defs",
    "div_defs",
    "rem_defs",
    "bounded_in",
    "le_bounds",
    "const_bounds",
    "safe_bags",
    "pos_keys",
    "nonneg",
    "deps",
  )

  def __init__(self) -> None:
    self.defs: dict[int, Expr] = {}
    self.div_defs: dict[int, tuple[Expr, Expr]] = {}  # q_uid -> (x, d)
    self.rem_defs: dict[int, tuple[Expr, Expr, int]] = {}  # r_uid -> (x, d, q_uid)
    self.bounded_in: dict[int, set[tuple]] = {}  # v_uid -> {ekey(d)} where 0 <= v < d
    self.le_bounds: dict[int, set[tuple]] = {}  # v_uid -> {ekey(d)} where v <= d
    self.const_bounds: dict[int, tuple[int, int]] = {}  # v_uid -> (lo, hi) inclusive
    self.safe_bags: list[Counter[tuple]] = []  # factor bags whose product is proven <= INT64_MAX
    self.pos_keys: set[tuple] = set()  # ekey(x) proven >= 1 at current program point
    self.nonneg: set[int] = set()
    self.deps: dict[int, set[int]] = {}

  def copy(self) -> _IndexEnv:
    out = _IndexEnv()
    out.defs = dict(self.defs)
    out.div_defs = dict(self.div_defs)
    out.rem_defs = dict(self.rem_defs)
    out.bounded_in = {k: set(v) for k, v in self.bounded_in.items()}
    out.le_bounds = {k: set(v) for k, v in self.le_bounds.items()}
    out.const_bounds = dict(self.const_bounds)
    out.safe_bags = [Counter(b) for b in self.safe_bags]
    out.pos_keys = set(self.pos_keys)
    out.nonneg = set(self.nonneg)
    out.deps = {k: set(v) for k, v in self.deps.items()}
    return out

  def invalidate(self, uids: set[int]) -> None:
    if not uids:
      return
    gone = set(uids)
    changed = True
    while changed:
      changed = False
      for k, dv in list(self.deps.items()):
        if k not in gone and (dv & gone):
          gone.add(k)
          changed = True
    gone_keys = {("v", g) for g in gone}
    for g in gone:
      self.defs.pop(g, None)
      self.div_defs.pop(g, None)
      self.rem_defs.pop(g, None)
      self.bounded_in.pop(g, None)
      self.le_bounds.pop(g, None)
      self.const_bounds.pop(g, None)
      self.nonneg.discard(g)
      self.deps.pop(g, None)
    if gone_keys:
      self.pos_keys.difference_update(gone_keys)
      self.safe_bags = [b for b in self.safe_bags if not (gone_keys & b.keys())]

  def record_assign(self, var: Var, val: Expr) -> None:
    self.invalidate({var.uid})
    if not _is_int64(var):
      return
    v_clean = _strip_i64_cast(val)
    if isinstance(v_clean, Cast) and not isinstance(v_clean.arg.type, BufType):
      at = v_clean.arg.type
      if at.kind == "b":
        self.nonneg.add(var.uid)
        self.const_bounds[var.uid] = (0, 1)
      elif at.kind == "u" and at.bits < 64:
        self.nonneg.add(var.uid)
        self.const_bounds[var.uid] = (0, (1 << at.bits) - 1)
    if not _is_pure_scalar_expr(val):
      return
    vs = _expr_vars(v_clean)
    if var.uid in vs:
      return
    self.defs[var.uid] = v_clean
    self.deps[var.uid] = vs
    if isinstance(v_clean, Var):
      if v_clean.uid in self.div_defs:
        self.div_defs[var.uid] = self.div_defs[v_clean.uid]
      if v_clean.uid in self.rem_defs:
        self.rem_defs[var.uid] = self.rem_defs[v_clean.uid]
      if v_clean.uid in self.bounded_in:
        self.bounded_in[var.uid] = set(self.bounded_in[v_clean.uid])
      if v_clean.uid in self.le_bounds:
        self.le_bounds[var.uid] = set(self.le_bounds[v_clean.uid])
      if v_clean.uid in self.const_bounds:
        self.const_bounds[var.uid] = self.const_bounds[v_clean.uid]
      if v_clean.uid in self.nonneg:
        self.nonneg.add(var.uid)
      if ("v", v_clean.uid) in self.pos_keys:
        self.pos_keys.add(("v", var.uid))
      return
    if isinstance(v_clean, Const):
      iv = int(v_clean.value)
      self.const_bounds[var.uid] = (iv, iv)
      if iv >= 0:
        self.nonneg.add(var.uid)
      if iv > 0:
        self.pos_keys.add(("v", var.uid))
      return
    if isinstance(v_clean, Prim) and v_clean.op == "floordiv" and len(v_clean.args) == 2:
      x_e, d_e = _strip_i64_cast(v_clean.args[0]), _strip_i64_cast(v_clean.args[1])
      self.div_defs[var.uid] = (x_e, d_e)
      if _is_nonneg_expr(x_e, self) and _is_pos_expr(d_e, self):
        self.nonneg.add(var.uid)
        xb = _expr_const_bounds(x_e, self)
        if xb is not None and isinstance(d_e, Const) and int(d_e.value) > 0:
          dv = int(d_e.value)
          self.const_bounds[var.uid] = (xb[0] // dv, xb[1] // dv)
      return
    if isinstance(v_clean, Prim) and v_clean.op == "sub" and len(v_clean.args) == 2:
      # r = x - q * d  where q = floordiv(x, d)
      x_e = _strip_i64_cast(v_clean.args[0])
      rhs = _strip_i64_cast(v_clean.args[1])
      if isinstance(rhs, Prim) and rhs.op == "mul" and len(rhs.args) == 2:
        m0, m1 = _strip_i64_cast(rhs.args[0]), _strip_i64_cast(rhs.args[1])
        for q_cand, d_cand in ((m0, m1), (m1, m0)):
          if isinstance(q_cand, Var) and q_cand.uid in self.div_defs:
            qx, qd = self.div_defs[q_cand.uid]
            if _ekey(qx) == _ekey(x_e) and _ekey(qd) == _ekey(d_cand):
              self.rem_defs[var.uid] = (x_e, d_cand, q_cand.uid)
              if _is_pos_expr(d_cand, self):
                self.bounded_in.setdefault(var.uid, set()).add(_ekey(d_cand))
                self.nonneg.add(var.uid)
                if isinstance(d_cand, Const) and int(d_cand.value) > 0:
                  self.const_bounds[var.uid] = (0, int(d_cand.value) - 1)
              return
    if isinstance(v_clean, Prim) and v_clean.op == "mod" and len(v_clean.args) == 2:
      d_cand = _strip_i64_cast(v_clean.args[1])
      if _is_pos_expr(d_cand, self):
        self.bounded_in.setdefault(var.uid, set()).add(_ekey(d_cand))
        self.nonneg.add(var.uid)
        if isinstance(d_cand, Const) and int(d_cand.value) > 0:
          self.const_bounds[var.uid] = (0, int(d_cand.value) - 1)


def _is_nonneg_expr(e: Expr, env: _IndexEnv) -> bool:
  e = _strip_i64_cast(e)
  if isinstance(e, Const):
    return isinstance(e.value, int) and e.value >= 0
  if isinstance(e, Var):
    return e.uid in env.nonneg
  if isinstance(e, Cast) and not isinstance(e.arg.type, BufType):
    at = e.arg.type
    if at.kind == "b" or (at.kind == "u" and at.bits < 64):
      return True
  return False


def _is_pos_expr(e: Expr, env: _IndexEnv) -> bool:
  e = _strip_i64_cast(e)
  if isinstance(e, Const):
    return isinstance(e.value, int) and e.value > 0
  return _ekey(e) in env.pos_keys


def _expr_const_bounds(e: Expr, env: _IndexEnv) -> tuple[int, int] | None:
  e = _strip_i64_cast(e)
  if isinstance(e, Const) and isinstance(e.value, int):
    iv = int(e.value)
    return (iv, iv)
  if isinstance(e, Cast) and not isinstance(e.arg.type, BufType):
    at = e.arg.type
    if at.kind == "b":
      return (0, 1)
    if at.kind == "u" and at.bits < 64:
      return (0, (1 << at.bits) - 1)
  if isinstance(e, Var):
    if e.uid in env.const_bounds:
      return env.const_bounds[e.uid]
    if e.uid in env.nonneg:
      best_hi: int | None = None
      for bk in env.bounded_in.get(e.uid, ()):
        if bk[0] == "c" and isinstance(bk[3], int) and bk[3] > 0:
          hi = int(bk[3]) - 1
          best_hi = hi if best_hi is None else min(best_hi, hi)
      if best_hi is not None:
        return (0, best_hi)
  return None


def _factor_bag(e: Expr, env: _IndexEnv) -> Counter[tuple]:
  fs: list[Expr] = []
  _mul_factors(e, fs, env)
  bag: Counter[tuple] = Counter()
  for f in fs:
    k = _ekey(f)
    if k[0] == "c" and k[3] == 1:
      continue
    bag[k] += 1
  return bag


def _key_factor_bag(key: tuple, env: _IndexEnv) -> Counter[tuple]:
  if key[0] == "c" and key[3] == 1:
    return Counter()
  if key[0] == "v" and key[1] in env.defs:
    return _factor_bag(env.defs[key[1]], env)
  return Counter([key])


def _bag_contains(sup: Counter[tuple], sub: Counter[tuple]) -> bool:
  return all(sup[k] >= cnt for k, cnt in sub.items())


def _is_pos_key(key: tuple, env: _IndexEnv) -> bool:
  if key[0] == "c":
    return isinstance(key[3], int) and key[3] > 0
  return key in env.pos_keys


def _record_safe_product(env: _IndexEnv, exprs, *, positive: bool = False) -> None:
  bag: Counter[tuple] = Counter()
  all_nonneg = True
  for ex in exprs:
    ex_c = _strip_i64_cast(ex)
    fs: list[Expr] = []
    _mul_factors(ex_c, fs, env)
    for f in fs:
      if not _is_nonneg_expr(f, env):
        all_nonneg = False
      k = _ekey(f)
      if k[0] == "c" and k[3] == 1:
        continue
      bag[k] += 1
  if not bag or not all_nonneg:
    return
  if bag not in env.safe_bags:
    env.safe_bags.append(bag)
  if positive:
    for k in bag:
      env.pos_keys.add(k)


def _mul_no_overflow(
  q_part: Expr,
  den: Expr,
  env: _IndexEnv,
  *,
  with_rem: bool,
  rem: Expr | None = None,
) -> bool:
  """Return True only when ``q_part * den (+ rem)`` is proven free of signed int64 overflow."""
  q_c = _strip_i64_cast(q_part)
  d_c = _strip_i64_cast(den)
  d_key = _ekey(d_c)

  # 1. Exact constant interval proof when denominator is a positive constant.
  if isinstance(d_c, Const) and isinstance(d_c.value, int) and d_c.value > 0:
    qb = _expr_const_bounds(q_c, env)
    if qb is not None:
      dv = int(d_c.value)
      rem_max = dv - 1 if with_rem else 0
      if qb[0] * dv >= _INT64_MIN and qb[1] * dv + rem_max <= _INT64_MAX:
        return True

  # 2. Direct cancellation: (qx // d) * d <= qx <= INT64_MAX when qx >= 0, d > 0, no remainder.
  if not with_rem and isinstance(q_c, Var) and q_c.uid in env.div_defs:
    qx, qd = env.div_defs[q_c.uid]
    if _ekey(qd) == d_key and _is_nonneg_expr(qx, env) and _is_pos_expr(d_c, env):
      return True

  # 3. Safe-product proof: 0 <= q_c < U and U * d_c divides a proven-safe product whose extra factors are >= 1.
  # With rem in [0, d_c - 1], we have 0 <= q_c * d_c + rem <= U * d_c - 1 < INT64_MAX.
  if isinstance(q_c, Var) and q_c.uid in env.nonneg and (with_rem or _is_pos_expr(d_c, env)):
    d_bag = _factor_bag(d_c, env)
    for u_key in env.bounded_in.get(q_c.uid, ()):
      need = _key_factor_bag(u_key, env) + d_bag
      if not need:
        continue
      for s_bag in env.safe_bags:
        if _bag_contains(s_bag, need):
          extra = s_bag - need
          if all(_is_pos_key(k, env) for k in extra):
            return True

  # 4. Quotient of a bounded nonneg index: q_c = qx // d_c where 0 <= qx < B, d_c divides B,
  #    and B divides a proven-safe product with positive extra factors.
  if isinstance(q_c, Var) and q_c.uid in env.div_defs and (with_rem or _is_pos_expr(d_c, env)):
    qx, qd = env.div_defs[q_c.uid]
    if _ekey(qd) == d_key and isinstance(qx, Var) and qx.uid in env.nonneg:
      d_bag = _factor_bag(d_c, env)
      for u_key in env.bounded_in.get(qx.uid, ()):
        u_bag = _key_factor_bag(u_key, env)
        if not u_bag or not _bag_contains(u_bag, d_bag):
          continue
        for s_bag in env.safe_bags:
          if _bag_contains(s_bag, u_bag):
            extra = s_bag - u_bag
            if all(_is_pos_key(k, env) for k in extra):
              return True

  # 5. Direct upper bound from chunked remainder: q_c = qx // d_c (qx >= 0, d_c > 0)
  #    and 0 <= rem < S - q_c * d_c for some int64 S >= 0, so
  #    0 <= q_c * d_c + rem < S <= INT64_MAX.
  if with_rem and isinstance(rem, Var) and isinstance(q_c, Var) and q_c.uid in env.div_defs:
    qx, qd = env.div_defs[q_c.uid]
    if _ekey(qd) == d_key and _is_nonneg_expr(qx, env) and _is_pos_expr(d_c, env):
      mul_key = _ekey(Prim("mul", (q_c, d_c), Int64))
      for ub_key in env.bounded_in.get(rem.uid, ()):
        if ub_key[0] == "p" and ub_key[1] == "sub" and len(ub_key[2]) == 2:
          s_key, rhs_key = ub_key[2]
          if rhs_key == mul_key and (
            (s_key[0] == "v" and s_key[1] in env.nonneg)
            or (s_key[0] == "c" and isinstance(s_key[3], int) and s_key[3] >= 0)
          ):
            return True

  return False


def _upper_bounds(e: Expr, env: _IndexEnv, depth: int = 4) -> set[tuple]:
  """Return keys ``ekey(d)`` for expressions ``d`` proven ``e <= d``."""
  if depth <= 0:
    return set()
  e = _strip_i64_cast(e)
  out = {_ekey(e)}
  if isinstance(e, Var):
    out |= env.le_bounds.get(e.uid, set())
    if e.uid in env.defs:
      e_def = env.defs[e.uid]
      out |= _upper_bounds(e_def, env, depth - 1)
  elif isinstance(e, Prim) and e.op == "select" and len(e.args) == 3:
    cond, t_val, f_val = e.args
    if isinstance(cond, Prim) and cond.op in ("lt", "le") and len(cond.args) == 2:
      a, b = _strip_i64_cast(cond.args[0]), _strip_i64_cast(cond.args[1])
      tv, fv = _strip_i64_cast(t_val), _strip_i64_cast(f_val)
      if _ekey(a) == _ekey(tv) and _ekey(b) == _ekey(fv):
        # select(a < b, a, b) == min(a, b) <= a and <= b
        out.add(_ekey(a))
        out.add(_ekey(b))
    elif isinstance(cond, Prim) and cond.op in ("gt", "ge") and len(cond.args) == 2:
      a, b = _strip_i64_cast(cond.args[0]), _strip_i64_cast(cond.args[1])
      tv, fv = _strip_i64_cast(t_val), _strip_i64_cast(f_val)
      if _ekey(a) == _ekey(fv) and _ekey(b) == _ekey(tv):
        out.add(_ekey(a))
        out.add(_ekey(b))
  elif isinstance(e, Prim) and e.op == "min" and len(e.args) == 2:
    out.add(_ekey(_strip_i64_cast(e.args[0])))
    out.add(_ekey(_strip_i64_cast(e.args[1])))
  return out


def _flatten_sum(e: Expr, sign: int, pos: list[Expr], neg: list[Expr], depth: int = 12) -> None:
  e = _strip_i64_cast(e)
  if depth > 0 and isinstance(e, Prim) and _is_int64(e):
    if e.op == "add" and len(e.args) == 2:
      _flatten_sum(e.args[0], sign, pos, neg, depth - 1)
      _flatten_sum(e.args[1], sign, pos, neg, depth - 1)
      return
    if e.op == "sub" and len(e.args) == 2:
      _flatten_sum(e.args[0], sign, pos, neg, depth - 1)
      _flatten_sum(e.args[1], -sign, pos, neg, depth - 1)
      return
    if e.op == "neg" and len(e.args) == 1:
      _flatten_sum(e.args[0], -sign, pos, neg, depth - 1)
      return
  if isinstance(e, Const) and e.value == 0:
    return
  if sign > 0:
    pos.append(e)
  else:
    neg.append(e)


def _rebuild_sum(pos: list[Expr], neg: list[Expr], typ) -> Expr:
  if not pos and not neg:
    return Const(0, typ)
  acc: Expr | None = None
  for t in pos:
    acc = t if acc is None else iadd(acc, t)
  for t in neg:
    acc = isub(Const(0, typ), t) if acc is None else isub(acc, t)
  assert acc is not None
  return acc


def _mul_factors(e: Expr, out: list[Expr], env: _IndexEnv | None = None, depth: int = 8) -> None:
  e = _strip_i64_cast(e)
  if depth > 0:
    if isinstance(e, Prim) and e.op == "mul" and len(e.args) == 2 and _is_int64(e):
      _mul_factors(e.args[0], out, env, depth - 1)
      _mul_factors(e.args[1], out, env, depth - 1)
      return
    if isinstance(e, Var) and env is not None and e.uid in env.defs:
      dval = _strip_i64_cast(env.defs[e.uid])
      if isinstance(dval, Prim) and dval.op == "mul" and len(dval.args) == 2 and _is_int64(dval):
        _mul_factors(dval.args[0], out, env, depth - 1)
        _mul_factors(dval.args[1], out, env, depth - 1)
        return
  out.append(e)


def _mul_key(e: Expr, env: _IndexEnv | None = None) -> tuple:
  fs: list[Expr] = []
  _mul_factors(e, fs, env)
  return tuple(sorted(_ekey(f) for f in fs))


def _build_mul(factors: list[Expr]) -> Expr:
  acc = factors[0]
  for f in factors[1:]:
    acc = Prim("mul", (acc, f), Int64)
  return acc


def _cancel_sum(pos: list[Expr], neg: list[Expr], env: _IndexEnv) -> tuple[list[Expr], list[Expr], bool]:
  """Cancel matching positive/negative terms and expand ``rem_defs`` when it triggers cancellation."""
  changed = False
  # Expand a remainder var r = x - q * d (or r * F = x * F - q * d * F) if +q*d(*F) or -x(*F) is present.
  for _ in range(8):
    # First cancel direct matches (canonicalized across associative/commutative mul trees)
    p_keys = [_mul_key(t, env) for t in pos]
    n_keys = [_mul_key(t, env) for t in neg]
    used_p = [False] * len(pos)
    used_n = [False] * len(neg)
    did_cancel = False
    for pi, pk in enumerate(p_keys):
      for ni, nk in enumerate(n_keys):
        if not used_n[ni] and pk == nk:
          used_p[pi] = True
          used_n[ni] = True
          did_cancel = True
          changed = True
          break
    if did_cancel:
      pos = [t for pi, t in enumerate(pos) if not used_p[pi]]
      neg = [t for ni, t in enumerate(neg) if not used_n[ni]]

    # Check if expanding a rem_def (bare or multiplied by common factors) triggers cancellation
    p_set = {_mul_key(t, env) for t in pos}
    n_set = {_mul_key(t, env) for t in neg}
    expanded = False
    for pi, t in enumerate(pos):
      if isinstance(t, Var) and t.uid in env.rem_defs:
        rx, rd, rq_uid = env.rem_defs[t.uid]
        qd_key = tuple(sorted([("v", rq_uid), *_mul_key(rd, env)]))
        if qd_key in p_set or _mul_key(rx, env) in n_set:
          pos.pop(pi)
          _flatten_sum(env.defs[t.uid], 1, pos, neg)
          expanded = True
          changed = True
          break
      elif isinstance(t, Prim) and t.op == "mul" and len(t.args) == 2 and _is_int64(t):
        fs: list[Expr] = []
        _mul_factors(t, fs, env)
        for fi, f in enumerate(fs):
          if isinstance(f, Var) and f.uid in env.rem_defs:
            rx, rd, rq_uid = env.rem_defs[f.uid]
            rest = [x for idx_f, x in enumerate(fs) if idx_f != fi]
            rest_keys = [k for x in rest for k in _mul_key(x, env)]
            qd_key = tuple(sorted([("v", rq_uid), *_mul_key(rd, env), *rest_keys]))
            rx_key = tuple(sorted([*_mul_key(rx, env), *rest_keys]))
            if qd_key in p_set or rx_key in n_set:
              # Replace +(r * rest) with +(rx * rest) - (q * rd * rest)
              # Look up actual q Var from env.defs[f.uid] = sub(rx, mul(q, rd))
              dval = env.defs[f.uid]
              q_expr: Expr | None = None
              if isinstance(dval, Prim) and dval.op == "sub":
                rhs = _strip_i64_cast(dval.args[1])
                if isinstance(rhs, Prim) and rhs.op == "mul":
                  for cand in rhs.args:
                    c_clean = _strip_i64_cast(cand)
                    if isinstance(c_clean, Var) and c_clean.uid == rq_uid:
                      q_expr = c_clean
                      break
              if q_expr is not None:
                pos.pop(pi)
                pos.append(_build_mul([rx, *rest]))
                neg.append(_build_mul([q_expr, rd, *rest]))
                expanded = True
                changed = True
                break
        if expanded:
          break
      elif isinstance(t, Var) and t.uid in env.defs:
        dval = env.defs[t.uid]
        if isinstance(dval, Prim) and dval.op in ("add", "sub") and _is_int64(dval):
          tp: list[Expr] = []
          tn: list[Expr] = []
          _flatten_sum(dval, 1, tp, tn)
          if any(_mul_key(x, env) in n_set for x in tp) or any(_mul_key(x, env) in p_set for x in tn):
            pos.pop(pi)
            pos.extend(tp)
            neg.extend(tn)
            expanded = True
            changed = True
            break
    if expanded:
      continue
    for ni, t in enumerate(neg):
      if isinstance(t, Var) and t.uid in env.rem_defs:
        rx, rd, rq_uid = env.rem_defs[t.uid]
        qd_key = tuple(sorted([("v", rq_uid), *_mul_key(rd, env)]))
        if qd_key in n_set or _mul_key(rx, env) in p_set:
          neg.pop(ni)
          _flatten_sum(env.defs[t.uid], -1, pos, neg)
          expanded = True
          changed = True
          break
    if not expanded:
      break
  return pos, neg, changed


def _match_mul_by(term: Expr, d_key: tuple) -> Expr | None:
  t = _strip_i64_cast(term)
  if isinstance(t, Prim) and t.op == "mul" and len(t.args) == 2:
    a, b = _strip_i64_cast(t.args[0]), _strip_i64_cast(t.args[1])
    if _ekey(a) == d_key:
      return b
    if _ekey(b) == d_key:
      return a
  return None


def _simplify_expr(e: Expr, env: _IndexEnv) -> Expr:
  if isinstance(e, Const):
    return e
  if isinstance(e, Var):
    # Copy-propagate simple single-def integer variable aliases (e.g. si0 = q, q1 = row)
    cur = e
    seen: set[int] = set()
    while cur.uid in env.defs and cur.uid not in seen:
      seen.add(cur.uid)
      nxt = env.defs[cur.uid]
      if isinstance(nxt, Var) and (nxt.type == cur.type or (_is_int64(nxt) and _is_int64(cur))):
        cur = nxt
      else:
        break
    return cur
  if isinstance(e, Cast):
    arg = _simplify_expr(e.arg, env)
    if arg.type == e.type:
      return arg
    if _is_int64(e) and _is_int64(arg):
      return arg
    return e if arg is e.arg else Cast(arg, e.type)
  if isinstance(e, Load):
    idx = _simplify_expr(e.index, env)
    return e if idx is e.index else Load(e.buf, idx)
  if isinstance(e, RtCall):
    args = tuple(_simplify_expr(a, env) for a in e.args)
    return e if all(a is b for a, b in zip(args, e.args)) else RtCall(e.name, args, e.type, e.pure)
  if not isinstance(e, Prim):
    return e

  args = tuple(_simplify_expr(a, env) for a in e.args)
  op = e.op

  if _is_int64(e):
    if op in ("add", "sub") and len(args) == 2:
      a, b = args
      if op == "add":
        if isinstance(a, Const) and a.value == 0:
          return b
        if isinstance(b, Const) and b.value == 0:
          return a
      elif op == "sub":
        if isinstance(b, Const) and b.value == 0:
          return a
        if _ekey(a) == _ekey(b):
          return Const(0, e.type)
      pos: list[Expr] = []
      neg: list[Expr] = []
      _flatten_sum(Prim(op, args, e.type), 1, pos, neg)
      pos2, neg2, changed = _cancel_sum(pos, neg, env)
      if changed:
        return _rebuild_sum(pos2, neg2, e.type)
      return e if all(x is y for x, y in zip(args, e.args)) else Prim(op, args, e.type)

    if op == "mul" and len(args) == 2:
      a, b = args
      if isinstance(a, Const):
        if a.value == 0:
          return Const(0, e.type)
        if a.value == 1:
          return b
      if isinstance(b, Const):
        if b.value == 0:
          return Const(0, e.type)
        if b.value == 1:
          return a
      return e if all(x is y for x, y in zip(args, e.args)) else Prim(op, args, e.type)

    if op == "floordiv" and len(args) == 2:
      num, den = _strip_i64_cast(args[0]), _strip_i64_cast(args[1])
      if isinstance(den, Const) and den.value == 1:
        return num
      d_key = _ekey(den)
      # Expand a single-def var numerator once so flat = row * W + j is visible.
      num_exp = env.defs.get(num.uid, num) if isinstance(num, Var) else num
      pos_n: list[Expr] = []
      neg_n: list[Expr] = []
      _flatten_sum(num_exp, 1, pos_n, neg_n)
      pos_n, neg_n, _ = _cancel_sum(pos_n, neg_n, env)
      if not neg_n and len(pos_n) == 2:
        t0, t1 = pos_n
        for mul_t, rem_t in ((t0, t1), (t1, t0)):
          q_part = _match_mul_by(mul_t, d_key)
          if (
            q_part is not None
            and isinstance(rem_t, Var)
            and d_key in env.bounded_in.get(rem_t.uid, ())
            and _mul_no_overflow(q_part, den, env, with_rem=True, rem=rem_t)
          ):
            return q_part
      elif not neg_n and len(pos_n) == 1:
        q_part = _match_mul_by(pos_n[0], d_key)
        if q_part is not None and _mul_no_overflow(q_part, den, env, with_rem=False):
          return q_part
      return e if all(x is y for x, y in zip(args, e.args)) else Prim(op, args, e.type)

  return e if all(x is y for x, y in zip(args, e.args)) else Prim(op, args, e.type)


def _mutated_in_stmts(stmts: list) -> set[int]:
  out: set[int] = set()
  for s in ir.walk_stmts(stmts):
    if isinstance(s, Assign):
      out.add(s.var.uid)
    elif isinstance(s, ForRange):
      out.add(s.var.uid)
  return out


def _match_chunk_while_invariant(
  prev_assign: Assign,
  while_stmt: While,
  env: _IndexEnv,
) -> tuple[Var, Expr] | None:
  """Recognize a ``Loops.chunk`` unravel loop of arbitrary rank >= 2:

  ``flat = start`` (with ``start >= 0``) followed by::

    while True:
      if flat >= stop: break
      row = floordiv(flat, W)
      j0 = flat - row * W
      j1 = min(W, stop - row * W)
      ... (body not mutating flat, row, j0, j1, stop, W) ...
      flat = j1 + row * W

  When ``start >= 0``, ``stop >= 0``, and ``W > 0``, ``0 <= flat < stop`` is an
  inductive loop invariant on every iteration after the break guard.
  Returns ``(flat_var, stop_expr)`` if proven, else ``None``.
  """
  flat_v = prev_assign.var
  if not _is_int64(flat_v) or not _is_nonneg_expr(prev_assign.value, env):
    return None
  wbody = while_stmt.body
  if len(wbody) < 5:
    return None
  st_brk, st_row, st_j0, st_j1 = wbody[0], wbody[1], wbody[2], wbody[3]
  st_adv = wbody[-1]
  if not (
    isinstance(st_brk, If)
    and not st_brk.orelse
    and len(st_brk.then) == 1
    and isinstance(st_brk.then[0], Break)
    and isinstance(st_brk.cond, Prim)
    and st_brk.cond.op == "ge"
    and len(st_brk.cond.args) == 2
    and _strip_i64_cast(st_brk.cond.args[0]) is flat_v
  ):
    return None
  stop_e = _strip_i64_cast(st_brk.cond.args[1])
  if not _is_nonneg_expr(stop_e, env):
    return None
  if not isinstance(st_row, Assign):
    return None
  row_v = st_row.var
  row_val = _strip_i64_cast(st_row.value)
  if not (
    isinstance(row_val, Prim)
    and row_val.op == "floordiv"
    and len(row_val.args) == 2
    and _strip_i64_cast(row_val.args[0]) is flat_v
  ):
    return None
  w_e = _strip_i64_cast(row_val.args[1])
  if not _is_pos_expr(w_e, env):
    return None
  row_w_key = _ekey(Prim("mul", (row_v, w_e), Int64))
  # Verify j0 = flat - row * W
  if not isinstance(st_j0, Assign):
    return None
  j0_v = st_j0.var
  j0_val = _strip_i64_cast(st_j0.value)
  if not (
    isinstance(j0_val, Prim)
    and j0_val.op == "sub"
    and len(j0_val.args) == 2
    and _strip_i64_cast(j0_val.args[0]) is flat_v
    and _ekey(_strip_i64_cast(j0_val.args[1])) == row_w_key
  ):
    return None
  # Verify j1 = min(W, stop - row * W) OR pre-simplification min(W, j0 + (stop - flat))
  if not isinstance(st_j1, Assign):
    return None
  j1_v = st_j1.var
  j1_ubs = _upper_bounds(st_j1.value, env)
  rem_stop_key = _ekey(Prim("sub", (stop_e, Prim("mul", (row_v, w_e), Int64)), Int64))
  rem_stop_pre_key = _ekey(Prim("add", (j0_v, Prim("sub", (stop_e, flat_v), Int64)), Int64))
  if _ekey(w_e) not in j1_ubs or (rem_stop_key not in j1_ubs and rem_stop_pre_key not in j1_ubs):
    return None
  # Verify st_adv: flat = j1 + row * W (post-simplification) OR flat = flat + (j1 - j0) (pre-simplification)
  if not (isinstance(st_adv, Assign) and st_adv.var is flat_v):
    return None
  adv_val = _strip_i64_cast(st_adv.value)
  if not (isinstance(adv_val, Prim) and adv_val.op == "add" and len(adv_val.args) == 2):
    return None
  a0, a1 = _strip_i64_cast(adv_val.args[0]), _strip_i64_cast(adv_val.args[1])
  sub_j1_j0_key = _ekey(Prim("sub", (j1_v, j0_v), Int64))
  is_post_adv = (a0 is j1_v and _ekey(a1) == row_w_key) or (a1 is j1_v and _ekey(a0) == row_w_key)
  is_pre_adv = (a0 is flat_v and _ekey(a1) == sub_j1_j0_key) or (a1 is flat_v and _ekey(a0) == sub_j1_j0_key)
  if not (is_post_adv or is_pre_adv):
    return None
  # Verify neither the control vars nor stop/W are mutated inside the inner body wbody[4:-1]
  guarded = {flat_v.uid, row_v.uid, j0_v.uid, j1_v.uid} | _expr_vars(stop_e) | _expr_vars(w_e)
  if guarded & _mutated_in_stmts(wbody[4:-1]):
    return None
  return flat_v, stop_e


def _simplify_block(stmts: list, env: _IndexEnv) -> None:
  prev_assign: Assign | None = None
  for s in stmts:
    if isinstance(s, Assign):
      s.value = _simplify_expr(s.value, env)
      env.record_assign(s.var, s.value)
      prev_assign = s
      continue
    if isinstance(s, While):
      mut = _mutated_in_stmts(s.body)
      inner = env.copy()
      inner.invalidate(mut)
      if prev_assign is not None:
        chunk_inv = _match_chunk_while_invariant(prev_assign, s, env)
        if chunk_inv is not None:
          flat_v, stop_e = chunk_inv
          inner.nonneg.add(flat_v.uid)
          inner.bounded_in[flat_v.uid] = _upper_bounds(stop_e, env)
      _simplify_block(s.body, inner)
      env.invalidate(mut)
      prev_assign = None
      continue
    prev_assign = None
    if isinstance(s, Alloc):
      s.count = _simplify_expr(s.count, env)
      if not s.stack:
        _record_safe_product(env, [s.count], positive=False)
    elif isinstance(s, Store):
      s.index = _simplify_expr(s.index, env)
      s.value = _simplify_expr(s.value, env)
    elif isinstance(s, Check):
      s.cond = _simplify_expr(s.cond, env)
      s.args = tuple(_simplify_expr(a, env) for a in s.args)
    elif isinstance(s, If):
      s.cond = _simplify_expr(s.cond, env)
      mut = _mutated_in_stmts(s.then) | _mutated_in_stmts(s.orelse)
      e_then = env.copy()
      e_else = env.copy()
      _simplify_block(s.then, e_then)
      _simplify_block(s.orelse, e_else)
      env.invalidate(mut)
    elif isinstance(s, ForRange):
      s.start = _simplify_expr(s.start, env)
      s.stop = _simplify_expr(s.stop, env)
      s.step = _simplify_expr(s.step, env)
      mut = _mutated_in_stmts(s.body) | {s.var.uid}
      inner = env.copy()
      inner.invalidate(mut)
      if isinstance(s.step, Const) and s.step.value > 0 and _is_nonneg_expr(s.start, env):
        inner.nonneg.add(s.var.uid)
        ubs = _upper_bounds(s.stop, env)
        if ubs:
          inner.bounded_in[s.var.uid] = ubs
        sb = _expr_const_bounds(s.start, env)
        eb = _expr_const_bounds(s.stop, env)
        if sb is not None and eb is not None and sb[0] < eb[1]:
          inner.const_bounds[s.var.uid] = (sb[0], eb[1] - 1)
        # Body only executes when stop > start >= 0, so stop >= 1 and every nonneg factor of stop is >= 1.
        fs_stop: list[Expr] = []
        _mul_factors(s.stop, fs_stop, env)
        if fs_stop and all(_is_nonneg_expr(f, env) for f in fs_stop):
          for f in fs_stop:
            inner.pos_keys.add(_ekey(f))
      _simplify_block(s.body, inner)
      env.invalidate(mut)
    elif isinstance(s, ParLoop):
      s.total = _simplify_expr(s.total, env)
      s.nchunks = _simplify_expr(s.nchunks, env)
      if (
        s.shared_tile is None
        and s.monoidal_tile is None
        and s.warp_reduce is None
        and s.column_reduce is None
        and s.block_reduce is None
        and s.block_filter is None
        and s.block_scatter is None
      ):
        inner = env.copy()
        inner.invalidate(_mutated_in_stmts(s.body))
        inner.nonneg.add(s.chunk.uid)
        inner.nonneg.add(s.start.uid)
        inner.nonneg.add(s.stop.uid)
        inner.le_bounds.setdefault(s.stop.uid, set()).add(_ekey(_strip_i64_cast(s.total)))
        _record_safe_product(inner, [s.total], positive=True)
        _simplify_block(s.body, inner)
        _dce_parloop_body(s)
        _collapse_chunk_while(s)
        _dce_parloop_body(s)
      elif s.shared_tile is not None:
        st = s.shared_tile
        ep_env = env.copy()
        ep_env.invalidate(_mutated_in_stmts(st.after) | _mutated_in_stmts(st.before))
        for idx_v, dim_e in zip(st.index, st.shape):
          dim_c = _strip_i64_cast(dim_e)
          ep_env.nonneg.add(idx_v.uid)
          ep_env.bounded_in.setdefault(idx_v.uid, set()).add(_ekey(dim_c))
          if isinstance(dim_c, Var):
            ep_env.nonneg.add(dim_c.uid)
        _record_safe_product(ep_env, st.shape, positive=True)
        if st.before:
          _simplify_block(st.before, ep_env.copy())
        if st.after:
          _simplify_block(st.after, ep_env)
          _dce_stmt_list(st.after)


def _prune_dead_assigns(blk: list, used: set[int]) -> bool:
  ch = False
  out: list = []
  for s in blk:
    if (
      isinstance(s, Assign)
      and s.var.uid not in used
      and not isinstance(s.var.type, BufType)
      and _is_pure_scalar_expr(s.value)
    ):
      ch = True
      continue
    for sub in ir.sub_blocks(s):
      ch |= _prune_dead_assigns(sub, used)
    out.append(s)
  blk[:] = out
  return ch


def _dce_stmt_list(stmts: list) -> None:
  """Drop dead pure local scalar assigns inside a closed statement list."""
  local_assigned: set[int] = set()
  for s in ir.walk_stmts(stmts):
    if isinstance(s, Assign):
      local_assigned.add(s.var.uid)
  if not local_assigned:
    return

  for _ in range(4):
    used: set[int] = set()
    for s in ir.walk_stmts(stmts):
      if isinstance(s, Assign):
        used.update(_expr_vars(s.value))
      else:
        for e in ir.stmt_exprs(s):
          used.update(_expr_vars(e))

    if not _prune_dead_assigns(stmts, used):
      break


def _dce_parloop_body(pl: ParLoop) -> None:
  """Drop dead pure local scalar assigns inside ``pl.body``."""
  _dce_stmt_list(pl.body)


def _replace_flat_pair(e: Expr, row_uid: int, inner_key: tuple, j_uid: int, flat_var: Var) -> Expr:
  """Replace ``row * inner + j`` (or ``j + row * inner``) with ``flat_var``."""
  if isinstance(e, (Const, Var)):
    return e
  if isinstance(e, Cast):
    a = _replace_flat_pair(e.arg, row_uid, inner_key, j_uid, flat_var)
    return e if a is e.arg else Cast(a, e.type)
  if isinstance(e, Load):
    idx = _replace_flat_pair(e.index, row_uid, inner_key, j_uid, flat_var)
    return e if idx is e.index else Load(e.buf, idx)
  if isinstance(e, RtCall):
    args = tuple(_replace_flat_pair(a, row_uid, inner_key, j_uid, flat_var) for a in e.args)
    return e if all(a is b for a, b in zip(args, e.args)) else RtCall(e.name, args, e.type, e.pure)
  if isinstance(e, Prim):
    args = tuple(_replace_flat_pair(a, row_uid, inner_key, j_uid, flat_var) for a in e.args)
    if e.op == "add" and len(args) == 2 and _is_int64(e):
      a0, a1 = _strip_i64_cast(args[0]), _strip_i64_cast(args[1])
      for mul_t, j_t in ((a0, a1), (a1, a0)):
        if isinstance(j_t, Var) and j_t.uid == j_uid:
          q_part = _match_mul_by(mul_t, inner_key)
          if isinstance(q_part, Var) and q_part.uid == row_uid:
            return flat_var
    return e if all(a is b for a, b in zip(args, e.args)) else Prim(e.op, args, e.type)
  return e


def _rewrite_stmts_flat(blk: list, row_uid: int, inner_key: tuple, j_uid: int, flat_var: Var) -> list:
  """Return a cloned block with ``row * inner + j`` rewritten to ``flat_var``."""
  out: list = []
  for s in blk:
    if isinstance(s, Assign):
      out.append(Assign(s.var, _replace_flat_pair(s.value, row_uid, inner_key, j_uid, flat_var)))
    elif isinstance(s, Store):
      out.append(
        Store(
          s.buf,
          _replace_flat_pair(s.index, row_uid, inner_key, j_uid, flat_var),
          _replace_flat_pair(s.value, row_uid, inner_key, j_uid, flat_var),
          s.atomic,
          s.atomic_fold,
        )
      )
    elif isinstance(s, Check):
      out.append(
        Check(
          _replace_flat_pair(s.cond, row_uid, inner_key, j_uid, flat_var),
          s.err,
          tuple(_replace_flat_pair(a, row_uid, inner_key, j_uid, flat_var) for a in s.args),
        )
      )
    elif isinstance(s, If):
      out.append(
        If(
          _replace_flat_pair(s.cond, row_uid, inner_key, j_uid, flat_var),
          _rewrite_stmts_flat(s.then, row_uid, inner_key, j_uid, flat_var),
          _rewrite_stmts_flat(s.orelse, row_uid, inner_key, j_uid, flat_var),
        )
      )
    elif isinstance(s, ForRange):
      out.append(
        ForRange(
          s.var,
          _replace_flat_pair(s.start, row_uid, inner_key, j_uid, flat_var),
          _replace_flat_pair(s.stop, row_uid, inner_key, j_uid, flat_var),
          _replace_flat_pair(s.step, row_uid, inner_key, j_uid, flat_var),
          _rewrite_stmts_flat(s.body, row_uid, inner_key, j_uid, flat_var),
          s.scope,
          s.simd,
          s.reduction,
        )
      )
    elif isinstance(s, While):
      out.append(While(_rewrite_stmts_flat(s.body, row_uid, inner_key, j_uid, flat_var), s.scope))
    else:
      out.append(s)
  return out


def _collapse_cpu_fast_chunk(body: list, i: int) -> bool:
  """Collapse ``if start < stop and inner > 0: row = start // inner; j0 = start - row * inner; rem = stop - start; while ...``
  (emitted by ``Loops.chunk(..., cpu_fast=True)``) into ``for flat_i in [start, stop): body'``
  whenever only ``row * inner + j`` survives in ``body``."""
  st_if = body[i]
  if not (isinstance(st_if, If) and not st_if.orelse and len(st_if.then) == 4):
    return False
  if not (isinstance(st_if.cond, Prim) and st_if.cond.op == "and" and len(st_if.cond.args) == 2):
    return False
  c_lt, c_gt = st_if.cond.args
  if not (isinstance(c_lt, Prim) and c_lt.op == "lt" and isinstance(c_gt, Prim) and c_gt.op == "gt"):
    return False
  start_e, stop_e = c_lt.args[0], c_lt.args[1]
  if not (isinstance(c_gt.args[1], Const) and c_gt.args[1].value == 0):
    return False
  st_row, st_j0, st_rem, st_while = st_if.then
  if not (
    isinstance(st_row, Assign)
    and isinstance(st_j0, Assign)
    and isinstance(st_rem, Assign)
    and isinstance(st_while, While)
  ):
    return False
  if not (
    isinstance(st_row.value, Prim)
    and st_row.value.op == "floordiv"
    and _ekey(_strip_i64_cast(st_row.value.args[0])) == _ekey(_strip_i64_cast(start_e))
  ):
    return False
  row_v, j0_v, rem_v = st_row.var, st_j0.var, st_rem.var
  inner_e = _strip_i64_cast(st_row.value.args[1])
  inner_key = _ekey(inner_e)
  if _ekey(_strip_i64_cast(c_gt.args[0])) != inner_key:
    return False
  wbody = st_while.body
  if len(wbody) != 6:
    return False
  st_brk, st_j1, st_for, st_adv_rem, st_adv_row, st_rst_j0 = wbody
  if not (
    isinstance(st_brk, If)
    and not st_brk.orelse
    and len(st_brk.then) == 1
    and isinstance(st_brk.then[0], Break)
    and isinstance(st_brk.cond, Prim)
    and st_brk.cond.op == "le"
    and st_brk.cond.args[0] is rem_v
  ):
    return False
  if not (isinstance(st_j1, Assign) and isinstance(st_for, ForRange)):
    return False
  j1_v = st_j1.var
  if not (st_for.start is j0_v and st_for.stop is j1_v and isinstance(st_for.step, Const) and st_for.step.value == 1):
    return False
  if not (
    isinstance(st_adv_rem, Assign)
    and st_adv_rem.var is rem_v
    and isinstance(st_adv_row, Assign)
    and st_adv_row.var is row_v
    and isinstance(st_rst_j0, Assign)
    and st_rst_j0.var is j0_v
  ):
    return False
  j_v = st_for.var
  flat_i = Var("flat_i", Int64)
  rewritten = _rewrite_stmts_flat(st_for.body, row_v.uid, inner_key, j_v.uid, flat_i)
  dead_uids = {row_v.uid, j0_v.uid, rem_v.uid, j1_v.uid, j_v.uid}
  for s in ir.walk_stmts(rewritten):
    for e in ir.stmt_exprs(s):
      if _expr_vars(e) & dead_uids:
        return False
  for tail_s in ir.walk_stmts(body[i + 1 :]):
    for e in ir.stmt_exprs(tail_s):
      if _expr_vars(e) & dead_uids:
        return False
  body[i : i + 1] = [ForRange(flat_i, start_e, stop_e, ONE, rewritten, st_for.scope, st_for.simd, st_for.reduction)]
  return True


def _collapse_chunk_while(pl: ParLoop) -> None:
  """Collapse ``flat = start_e; while flat < stop: row = flat // W; j0 = ...; j1 = ...; for j in [j0, j1): body``
  (or the division-free CPU ``if start < stop and W > 0: ... while ...`` form)
  into ``for flat_i in [start_e, stop): body'`` whenever only ``row * W + j`` survives in ``body``."""
  body = pl.body
  i = 0
  while i < len(body):
    if _collapse_cpu_fast_chunk(body, i):
      i += 1
      continue
    if i + 1 >= len(body):
      break
    s0, s1 = body[i], body[i + 1]
    if not (isinstance(s0, Assign) and isinstance(s1, While)):
      i += 1
      continue
    flat_v = s0.var
    start_e = s0.value
    wbody = s1.body
    if len(wbody) != 6:
      i += 1
      continue
    st_brk, st_row, st_j0, st_j1, st_for, st_adv = wbody
    if not (
      isinstance(st_brk, If)
      and not st_brk.orelse
      and len(st_brk.then) == 1
      and isinstance(st_brk.then[0], Break)
      and isinstance(st_brk.cond, Prim)
      and st_brk.cond.op == "ge"
      and st_brk.cond.args[0] is flat_v
    ):
      i += 1
      continue
    stop_e = st_brk.cond.args[1]
    if not (
      isinstance(st_row, Assign)
      and isinstance(st_row.value, Prim)
      and st_row.value.op == "floordiv"
      and st_row.value.args[0] is flat_v
    ):
      i += 1
      continue
    row_v = st_row.var
    inner_e = _strip_i64_cast(st_row.value.args[1])
    inner_key = _ekey(inner_e)
    if not (isinstance(st_j0, Assign) and isinstance(st_j1, Assign) and isinstance(st_for, ForRange)):
      i += 1
      continue
    j0_v, j1_v = st_j0.var, st_j1.var
    if not (st_for.start is j0_v and st_for.stop is j1_v and isinstance(st_for.step, Const) and st_for.step.value == 1):
      i += 1
      continue
    if not (isinstance(st_adv, Assign) and st_adv.var is flat_v):
      i += 1
      continue
    j_v = st_for.var
    flat_i = Var("flat_i", Int64)
    rewritten = _rewrite_stmts_flat(st_for.body, row_v.uid, inner_key, j_v.uid, flat_i)
    dead_uids = {flat_v.uid, row_v.uid, j0_v.uid, j1_v.uid, j_v.uid}
    # Ensure none of dead_uids survive in rewritten body OR in any remaining stmts of pl.body
    still_used = False
    for s in ir.walk_stmts(rewritten):
      for e in ir.stmt_exprs(s):
        if _expr_vars(e) & dead_uids:
          still_used = True
          break
      if still_used:
        break
    if not still_used:
      for tail_s in ir.walk_stmts(body[i + 2 :]):
        for e in ir.stmt_exprs(tail_s):
          if _expr_vars(e) & dead_uids:
            still_used = True
            break
        if still_used:
          break
    if still_used:
      i += 1
      continue
    body[i : i + 2] = [ForRange(flat_i, start_e, stop_e, ONE, rewritten, st_for.scope, st_for.simd, st_for.reduction)]
    i += 1


def simplify_lowered_indices(fn: ir.Function) -> None:
  """Simplify redundant integer div-mod index arithmetic in lowered ``fn``."""
  env = _IndexEnv()
  for p in fn.params:
    if isinstance(p, ArrayParam):
      for d in p.shape:
        env.nonneg.add(d.uid)
      if p.shape:
        _record_safe_product(env, p.shape, positive=False)
  _simplify_block(fn.body, env)
  for sub in fn.subfunctions:
    simplify_lowered_indices(sub)
