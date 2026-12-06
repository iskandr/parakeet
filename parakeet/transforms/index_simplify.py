"""Algebraic index simplification for lowered loop bodies.

Eliminates redundant integer floor-divisions and div-mod round-trips introduced
by lowering reshaped/transposed operators (e.g. ``(row * W + j) // W -> row``
for ``0 <= j < W``, ``q * T + (x - q * T) -> x``, and collapsing degenerate
chunk-unravel loops into flat ``ForRange(start, stop)`` when only the flat
index survives).
"""

from __future__ import annotations

from ..ndtypes import BufType, Int64
from ..syntax import ir
from ..syntax.ir import (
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
  __slots__ = ("defs", "div_defs", "rem_defs", "bounded_in", "nonneg", "deps")

  def __init__(self) -> None:
    self.defs: dict[int, Expr] = {}
    self.div_defs: dict[int, tuple[Expr, Expr]] = {}  # q_uid -> (x, d)
    self.rem_defs: dict[int, tuple[Expr, Expr, int]] = {}  # r_uid -> (x, d, q_uid)
    self.bounded_in: dict[int, set[tuple]] = {}  # v_uid -> {ekey(d)} where 0 <= v < d
    self.nonneg: set[int] = set()
    self.deps: dict[int, set[int]] = {}

  def copy(self) -> _IndexEnv:
    out = _IndexEnv()
    out.defs = dict(self.defs)
    out.div_defs = dict(self.div_defs)
    out.rem_defs = dict(self.rem_defs)
    out.bounded_in = {k: set(v) for k, v in self.bounded_in.items()}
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
    for g in gone:
      self.defs.pop(g, None)
      self.div_defs.pop(g, None)
      self.rem_defs.pop(g, None)
      self.bounded_in.pop(g, None)
      self.nonneg.discard(g)
      self.deps.pop(g, None)

  def record_assign(self, var: Var, val: Expr) -> None:
    self.invalidate({var.uid})
    if not _is_int64(var) or not _is_pure_scalar_expr(val):
      return
    v_clean = _strip_i64_cast(val)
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
      if v_clean.uid in self.nonneg:
        self.nonneg.add(var.uid)
      return
    if isinstance(v_clean, Const) and v_clean.value >= 0:
      self.nonneg.add(var.uid)
      return
    if isinstance(v_clean, Prim) and v_clean.op == "floordiv" and len(v_clean.args) == 2:
      x_e, d_e = _strip_i64_cast(v_clean.args[0]), _strip_i64_cast(v_clean.args[1])
      self.div_defs[var.uid] = (x_e, d_e)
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
              self.bounded_in.setdefault(var.uid, set()).add(_ekey(d_cand))
              self.nonneg.add(var.uid)
              return
    if isinstance(v_clean, Prim) and v_clean.op == "mod" and len(v_clean.args) == 2:
      d_cand = _strip_i64_cast(v_clean.args[1])
      self.bounded_in.setdefault(var.uid, set()).add(_ekey(d_cand))
      self.nonneg.add(var.uid)


def _is_nonneg_expr(e: Expr, env: _IndexEnv) -> bool:
  e = _strip_i64_cast(e)
  if isinstance(e, Const):
    return isinstance(e.value, int) and e.value >= 0
  if isinstance(e, Var):
    return e.uid in env.nonneg
  return False


def _upper_bounds(e: Expr, env: _IndexEnv, depth: int = 4) -> set[tuple]:
  """Return keys ``ekey(d)`` for expressions ``d`` proven ``e <= d``."""
  if depth <= 0:
    return set()
  e = _strip_i64_cast(e)
  out = {_ekey(e)}
  if isinstance(e, Var) and e.uid in env.defs:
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
          if q_part is not None and isinstance(rem_t, Var) and d_key in env.bounded_in.get(rem_t.uid, ()):
            return q_part
      elif not neg_n and len(pos_n) == 1:
        q_part = _match_mul_by(pos_n[0], d_key)
        if q_part is not None and isinstance(den, Const) and den.value > 0:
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


def _simplify_block(stmts: list, env: _IndexEnv) -> None:
  for s in stmts:
    if isinstance(s, Assign):
      s.value = _simplify_expr(s.value, env)
      env.record_assign(s.var, s.value)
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
      _simplify_block(s.body, inner)
      env.invalidate(mut)
    elif isinstance(s, While):
      mut = _mutated_in_stmts(s.body)
      inner = env.copy()
      inner.invalidate(mut)
      _simplify_block(s.body, inner)
      env.invalidate(mut)
    elif isinstance(s, ParLoop):
      s.total = _simplify_expr(s.total, env)
      s.nchunks = _simplify_expr(s.nchunks, env)
      if s.shared_tile is None and s.monoidal_tile is None and s.warp_reduce is None and s.column_reduce is None:
        inner = env.copy()
        inner.invalidate(_mutated_in_stmts(s.body))
        inner.nonneg.add(s.chunk.uid)
        inner.nonneg.add(s.start.uid)
        inner.nonneg.add(s.stop.uid)
        _simplify_block(s.body, inner)
        _dce_parloop_body(s)
        _collapse_chunk_while(s)
        _dce_parloop_body(s)
      elif s.shared_tile is not None:
        st = s.shared_tile
        ep_env = env.copy()
        ep_env.invalidate(_mutated_in_stmts(st.after) | _mutated_in_stmts(st.before))
        for idx_v, dim_e in zip(st.index, st.shape):
          ep_env.nonneg.add(idx_v.uid)
          ep_env.bounded_in.setdefault(idx_v.uid, set()).add(_ekey(_strip_i64_cast(dim_e)))
        if st.before:
          _simplify_block(st.before, ep_env.copy())
        if st.after:
          _simplify_block(st.after, ep_env)
          _dce_stmt_list(st.after)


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

    def _prune(blk: list) -> bool:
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
          ch |= _prune(sub)
        out.append(s)
      blk[:] = out
      return ch

    if not _prune(stmts):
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


def _collapse_chunk_while(pl: ParLoop) -> None:
  """Collapse ``flat = start_e; while flat < stop: row = flat // W; j0 = ...; j1 = ...; for j in [j0, j1): body``
  into ``for flat_i in [start_e, stop): body'`` whenever only ``row * W + j`` survives in ``body``."""
  body = pl.body
  i = 0
  while i + 1 < len(body):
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
  _simplify_block(fn.body, env)
  for sub in fn.subfunctions:
    simplify_lowered_indices(sub)
