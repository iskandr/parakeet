"""Cooperative 1-CTA-per-lane block-resident CUDA kernel emitter.

Promotes lane-private ``Alloc`` buffers (<= 32 KiB) into CTA ``__shared__`` memory,
executes inner unordered ``IndexMap`` loops cooperatively across all CTA threads,
and parallelizes general rolling-row 2-D DP ``ForRange`` nests along anti-diagonals
using 3 rolling shared-memory buffers.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..ndtypes import BufType, ScalarType
from ..syntax import ir
from ..syntax.clone import Cloner
from .cfamily import CFamilyEmitter, defined_vars
from .device import KernelPlan
from .monoid_reduce_gpu import _c_zero_literal, _emit_c_decl_locals_simple, _emit_c_unravel_coords

BLOCK_RESIDENT_SMEM_BUDGET = 32768


@dataclass
class _WavefrontMatch:
  i_var: ir.Var
  i_start: ir.Expr
  i_stop: ir.Expr
  j_var: ir.Var
  j_start: ir.Expr
  j_stop: ir.Expr
  prefix_stmts: list[ir.Stmt]  # pure scalar/check prefix (excluding left_store)
  left_val: ir.Expr | None  # value written to curr[0] per row (may reference i_var)
  jbody: list[ir.Stmt]
  curr_buf: ir.Var
  prev_buf: ir.Var
  load_kinds: dict[int, str]  # id(Load) -> "prev_j" | "curr_jm1" | "prev_jm1"
  store_stmt_id: int


def _resolve_affine_j(e: ir.Expr, j_uid: int, local_defs: dict[int, ir.Expr], depth: int = 0) -> int | None:
  """Return ``0`` if ``e`` equals ``j``, ``-1`` if ``e`` equals ``j - 1`` (looking through
  negative-index normalization ``select(x < 0, x + dim, x)`` and straight-line assigns),
  else ``None``."""
  if depth > 12:
    return None
  if isinstance(e, ir.Var):
    if e.uid == j_uid:
      return 0
    rhs = local_defs.get(e.uid)
    if rhs is not None:
      return _resolve_affine_j(rhs, j_uid, local_defs, depth + 1)
    return None
  if isinstance(e, ir.Cast):
    return _resolve_affine_j(e.arg, j_uid, local_defs, depth + 1)
  if isinstance(e, ir.Prim):
    if e.op == "select" and len(e.args) == 3:
      cond, _tval, fval = e.args
      # select(x < 0, x + dim, x) when x = j - 1 and j >= 1 -> always evaluates to x = j - 1
      if (
        isinstance(cond, ir.Prim)
        and cond.op == "lt"
        and len(cond.args) == 2
        and isinstance(cond.args[1], ir.Const)
        and cond.args[1].value == 0
      ):
        c_off = _resolve_affine_j(cond.args[0], j_uid, local_defs, depth + 1)
        f_off = _resolve_affine_j(fval, j_uid, local_defs, depth + 1)
        if c_off is not None and c_off == f_off and c_off in (0, -1):
          return c_off
      return None
    if e.op == "sub" and len(e.args) == 2 and isinstance(e.args[1], ir.Const) and e.args[1].value == 1:
      base = _resolve_affine_j(e.args[0], j_uid, local_defs, depth + 1)
      return -1 if base == 0 else None
    if e.op == "add" and len(e.args) == 2:
      if isinstance(e.args[1], ir.Const) and e.args[1].value == -1:
        base = _resolve_affine_j(e.args[0], j_uid, local_defs, depth + 1)
        return -1 if base == 0 else None
      if isinstance(e.args[0], ir.Const) and e.args[0].value == -1:
        base = _resolve_affine_j(e.args[1], j_uid, local_defs, depth + 1)
        return -1 if base == 0 else None
  return None


def _match_row_copy_map(st: ir.Stmt, curr_uid: int, prev_uid: int) -> bool:
  """True iff ``st`` is an ``IndexMap`` copying ``curr[k] -> prev[k]``."""
  if not isinstance(st, ir.IndexMap) or st.ordered or len(st.shape) != 1 or len(st.index) != 1:
    return False
  k_uid = st.index[0].uid
  local_defs: dict[int, ir.Expr] = {}
  stores: list[ir.Store] = []
  for sub in st.body:
    if isinstance(sub, (ir.Comment, ir.ReleaseScope)):
      continue
    if isinstance(sub, ir.Assign):
      local_defs[sub.var.uid] = sub.value
    elif isinstance(sub, ir.Store):
      stores.append(sub)
    else:
      return False
  if len(stores) != 1:
    return False
  sto = stores[0]
  if sto.buf.uid != prev_uid or not (isinstance(sto.index, ir.Var) and sto.index.uid == k_uid):
    return False
  val = sto.value
  while isinstance(val, ir.Var) and val.uid in local_defs:
    val = local_defs[val.uid]
  return (
    isinstance(val, ir.Load) and val.buf.uid == curr_uid and isinstance(val.index, ir.Var) and val.index.uid == k_uid
  )


def match_rolling_row_wavefront(s: ir.ForRange, smem_uids: set[int]) -> _WavefrontMatch | None:
  """Match a general 2-row rolling 2-D DP ``ForRange(i) -> [prefix, ForRange(j), copy(curr->prev)]``
  whose cell recurrence only depends on ``(prev[j], prev[j-1], curr[j-1])``."""
  if not (isinstance(s.step, ir.Const) and s.step.value == 1):
    return None
  # Partition s.body into prefix, inner_for, suffix
  inner_idx = -1
  for idx, st in enumerate(s.body):
    if isinstance(st, ir.ForRange):
      if inner_idx >= 0:
        return None
      inner_idx = idx
  if inner_idx < 0:
    return None
  inner = s.body[inner_idx]
  assert isinstance(inner, ir.ForRange)
  if not (isinstance(inner.step, ir.Const) and inner.step.value == 1):
    return None
  if not (isinstance(inner.start, ir.Const) and inner.start.value == 1):
    return None

  prefix_raw = s.body[:inner_idx]
  suffix_raw = s.body[inner_idx + 1 :]

  # Find single store in inner.body
  disallowed = (ir.ForRange, ir.While, ir.Alloc, ir.ParLoop, ir.CallSub, *ir.OPERATORS)
  inner_stores: list[ir.Store] = []
  for st in ir.walk_stmts(inner.body):
    if isinstance(st, disallowed):
      return None
    if isinstance(st, ir.Store):
      inner_stores.append(st)
  if len(inner_stores) != 1:
    return None
  sto = inner_stores[0]
  curr_buf = sto.buf
  if curr_buf.uid not in smem_uids:
    return None
  if not (isinstance(sto.index, ir.Var) and sto.index.uid == inner.var.uid):
    return None
  # Ensure inner.body has no scalar loop-carried state (every var written is local to inner.body)
  inner_defs = set(defined_vars(inner.body, into_parloops=True))
  outer_defs = {s.var.uid} | set(defined_vars(prefix_raw, into_parloops=True))
  if inner_defs & outer_defs:
    return None
  # Check store is at top-level of inner.body (unconditional)
  if sto not in inner.body:
    return None

  def _is_check_only_if(st: ir.Stmt) -> bool:
    return (
      isinstance(st, ir.If)
      and not st.orelse
      and bool(st.then)
      and all(isinstance(t, ir.Check) or _is_check_only_if(t) for t in st.then)
    )

  # Check prefix: only Assign, Check, check-only If, Comment, and at most one Store(curr_buf, Const(0), left_val)
  prefix_stmts: list[ir.Stmt] = []
  left_val: ir.Expr | None = None
  for st in prefix_raw:
    if isinstance(st, (ir.Assign, ir.Check, ir.Comment)) or _is_check_only_if(st):
      prefix_stmts.append(st)
    elif (
      isinstance(st, ir.Store)
      and st.buf.uid == curr_buf.uid
      and isinstance(st.index, ir.Const)
      and st.index.value == 0
      and left_val is None
    ):
      left_val = st.value
    else:
      return None

  # Check suffix: pure Assign/Comment/ReleaseScope plus one copy IndexMap curr -> prev
  prev_buf: ir.Var | None = None
  copy_maps = [st for st in suffix_raw if isinstance(st, ir.IndexMap)]
  if len(copy_maps) != 1:
    return None
  for st in suffix_raw:
    if isinstance(st, (ir.Assign, ir.Comment, ir.ReleaseScope)):
      continue
    if st is copy_maps[0]:
      continue
    return None
  # Identify prev_buf from copy map
  for sub in copy_maps[0].body:
    if isinstance(sub, ir.Store) and sub.buf.uid in smem_uids and sub.buf.uid != curr_buf.uid:
      prev_buf = sub.buf
      break
  if prev_buf is None or not _match_row_copy_map(copy_maps[0], curr_buf.uid, prev_buf.uid):
    return None
  if prev_buf.type.elt != curr_buf.type.elt:
    return None

  # Prefix must not load from prev_buf or curr_buf
  for st in prefix_raw:
    for e in ir.stmt_exprs(st):
      for x in ir.walk_expr(e):
        if isinstance(x, ir.Load) and x.buf.uid in (curr_buf.uid, prev_buf.uid):
          return None

  # Classify every Load from curr_buf / prev_buf inside inner.body
  local_defs: dict[int, ir.Expr] = {}
  load_kinds: dict[int, str] = {}
  for st in ir.walk_stmts(inner.body):
    if isinstance(st, ir.Assign):
      local_defs[st.var.uid] = st.value
    for e in ir.stmt_exprs(st):
      for x in ir.walk_expr(e):
        if isinstance(x, ir.Load) and x.buf.uid in (curr_buf.uid, prev_buf.uid):
          off = _resolve_affine_j(x.index, inner.var.uid, local_defs)
          if x.buf.uid == curr_buf.uid:
            if off != -1:
              return None
            load_kinds[id(x)] = "curr_jm1"
          else:
            if off == 0:
              load_kinds[id(x)] = "prev_j"
            elif off == -1:
              load_kinds[id(x)] = "prev_jm1"
            else:
              return None
  if not load_kinds:
    return None
  if left_val is None and any(k in ("curr_jm1", "prev_jm1") for k in load_kinds.values()):
    # Left boundary must be known if j-1 is read at j == 1; still allow reading prev[0] / curr[0]
    pass

  # Resolve j_start / j_stop through i_var-independent prefix Assigns (e.g. stop_24 = xs_n1 + 1)
  prefix_defs: dict[int, ir.Expr] = {}
  for st in prefix_stmts:
    if isinstance(st, ir.Assign):
      rhs = st.value
      for _ in range(8):
        if isinstance(rhs, ir.Var) and rhs.uid in prefix_defs:
          rhs = prefix_defs[rhs.uid]
        else:
          break
      if not any(isinstance(x, ir.Var) and x.uid == s.var.uid for x in ir.walk_expr(rhs)):
        prefix_defs[st.var.uid] = rhs
  from ..syntax.clone import subst_expr

  j_start_ext = subst_expr(inner.start, prefix_defs)
  j_stop_ext = subst_expr(inner.stop, prefix_defs)
  # Ensure j_start_ext and j_stop_ext do not reference i_var or any prefix-defined var
  prefix_def_uids = {s.var.uid} | {st.var.uid for st in prefix_stmts if isinstance(st, ir.Assign)}
  for bound_e in (j_start_ext, j_stop_ext):
    if any(isinstance(x, ir.Var) and x.uid in prefix_def_uids for x in ir.walk_expr(bound_e)):
      return None

  return _WavefrontMatch(
    i_var=s.var,
    i_start=s.start,
    i_stop=s.stop,
    j_var=inner.var,
    j_start=j_start_ext,
    j_stop=j_stop_ext,
    prefix_stmts=prefix_stmts,
    left_val=left_val,
    jbody=inner.body,
    curr_buf=curr_buf,
    prev_buf=prev_buf,
    load_kinds=load_kinds,
    store_stmt_id=id(sto),
  )


def find_wavefront_extra_bufs(
  stmts: list[ir.Stmt], smem_uids: set[int], alloc_counts: dict[int, ir.Expr]
) -> list[tuple[ScalarType, ir.Expr]]:
  """Return any extra SMEM rolling buffers ``(elt, count_expr)`` needed by matched
  rolling-row 2-D wavefront loops inside ``stmts``, using uniform outer ``alloc_counts``."""
  extra: list[tuple[ScalarType, ir.Expr]] = []
  for st in ir.walk_stmts(stmts):
    if isinstance(st, ir.ForRange):
      wf = match_rolling_row_wavefront(st, smem_uids)
      if wf is not None:
        elt = wf.curr_buf.type.elt
        cnt = alloc_counts[wf.curr_buf.uid]
        extra.extend([(elt, cnt), (elt, cnt), (elt, cnt)])
        break  # one shared 3-row ring can be reused across any sequential wavefront loops
  return extra


class _WavefrontExprEmitter:
  """Wrapper around ``em`` that rewrites classified ``Load``s from ``prev``/``curr``
  to the 3-ring anti-diagonal SMEM buffers."""

  def __init__(
    self,
    em: CFamilyEmitter,
    wf: _WavefrontMatch,
    prev_d: str,
    d1_r: str,
    d2_r: str,
    left_cur_expr: str,
    left_prev_expr: str,
  ):
    self.em = em
    self.wf = wf
    self.prev_d = prev_d
    self.d1_r = d1_r
    self.d2_r = d2_r
    self.left_cur_expr = left_cur_expr
    self.left_prev_expr = left_prev_expr

  def expr(self, e: ir.Expr) -> str:
    kind = self.wf.load_kinds.get(id(e))
    if kind is not None:
      assert isinstance(e, ir.Load)
      j = self.wf.j_var.name
      if kind == "prev_j":
        return f"((parakeet_wf_ii == 0LL) ? {self.prev_d}[{j}] : {self.d1_r}[{j}])"
      if kind == "curr_jm1":
        return f"((parakeet_wf_jj == 0LL) ? ({self.left_cur_expr}) : {self.d1_r}[{j} - 1LL])"
      if kind == "prev_jm1":
        return (
          f"((parakeet_wf_ii == 0LL) ? {self.prev_d}[{j} - 1LL] : "
          f"((parakeet_wf_jj == 0LL) ? ({self.left_prev_expr}) : {self.d2_r}[{j} - 1LL]))"
        )
    if isinstance(e, ir.Const):
      return self.em.const(e)
    if isinstance(e, ir.Var):
      return self.em.var(e)
    if isinstance(e, ir.Load):
      return f"{self.em.data(e.buf)}[{self.expr(e.index)}]"
    if isinstance(e, ir.Cast):
      src, dst = e.arg.type, e.type
      x = self.expr(e.arg)
      if src.name == dst.name:
        return x
      x = self.em.unpack(x, src)
      if dst.low_precision:
        return self.em.pack(x, dst, src)
      ct = self.em.ctype(dst)
      if dst.kind == "b":
        return f"({x} != 0)"
      if src.kind == "f" and dst.kind in "iu":
        return self.em.float_to_int(x, src, dst)
      return f"(({ct}){x})"
    if isinstance(e, ir.Prim):
      # Temporarily delegate by formatting children if no special load inside
      if not any(id(x) in self.wf.load_kinds for x in ir.walk_expr(e)):
        return self.em.expr(e)
      op, t = e.op, e.type
      args = [self.em.unpack(self.expr(a), a.type) for a in e.args]
      if t.low_precision:
        from ..ndtypes import Float32

        t = Float32
      ct = self.em.ctype(t)
      from .cfamily import _CMP

      if op in _CMP:
        res = f"({args[0]} {_CMP[op]} {args[1]})"
      elif op == "and":
        res = f"({args[0]} && {args[1]})"
      elif op == "or":
        res = f"({args[0]} || {args[1]})"
      elif op == "not":
        res = f"(!{args[0]})"
      elif op == "select":
        res = f"({args[0]} ? {args[1]} : {args[2]})"
      elif t.kind == "f":
        res = self.em.float_prim(op, args, t)
      else:
        res = self.em.int_prim(op, args, t, ct)
      return self.em.pack(res, e.type)
    return self.em.expr(e)

  def emit_block(self, stmts: list[ir.Stmt], out: list[str], indent: int, cur_r: str, curr_d: str) -> None:
    pad = "  " * indent
    for s in stmts:
      if isinstance(s, ir.Assign):
        out.append(f"{pad}{s.var.name} = {self.expr(s.value)};")
      elif isinstance(s, ir.Store) and id(s) == self.wf.store_stmt_id:
        ct = self.em.ctype(self.wf.curr_buf.type.elt)
        j = self.wf.j_var.name
        val = self.expr(s.value)
        out.append(f"{pad}{{")
        out.append(f"{pad}  const {ct} parakeet_wf_v = ({ct})({val});")
        out.append(f"{pad}  {cur_r}[{j}] = parakeet_wf_v;")
        out.append(f"{pad}  if (parakeet_wf_ii == parakeet_wf_M - 1LL) {{")
        out.append(f"{pad}    {self.prev_d}[{j}] = parakeet_wf_v;")
        out.append(f"{pad}    {curr_d}[{j}] = parakeet_wf_v;")
        out.append(f"{pad}  }}")
        out.append(f"{pad}}}")
      elif isinstance(s, ir.If):
        out.append(f"{pad}if ({self.expr(s.cond)}) {{")
        self.emit_block(s.then, out, indent + 1, cur_r, curr_d)
        if s.orelse:
          out.append(f"{pad}}} else {{")
          self.emit_block(s.orelse, out, indent + 1, cur_r, curr_d)
        out.append(f"{pad}}}")
      elif isinstance(s, ir.Check):
        eid = self.em.error_id(s.err)
        args = [self.expr(a) for a in s.args[:4]]
        args += ["0"] * (4 - len(args))
        args = [f"(long long)({a})" for a in args]
        out.append(
          f"{pad}if (!({self.expr(s.cond)})) "
          f"{{ parakeet_fail(parakeet_flag, parakeet_info, {eid}, {', '.join(args)}); return; }}"
        )
      elif isinstance(s, (ir.Comment, ir.ReleaseScope)):
        continue
      else:
        self.em.stmt(s, out, indent)


def generate_block_resident_cuda_kernel(
  loop: ir.ParLoop,
  free: list[ir.Var],
  em: CFamilyEmitter,
  prelude: str,
) -> KernelPlan | None:
  """Emit a 1-CTA-per-lane cooperative block-resident CUDA kernel with SMEM-promoted
  lane-private buffers, parallel inner ``IndexMap``s, and anti-diagonal wavefront DP."""
  plan = loop.block_resident
  if plan is None:
    return None

  scalars = [v for v in free if not isinstance(v.type, BufType)]
  bufs = [v for v in free if isinstance(v.type, BufType)]
  smem_uids = {bv.uid for bv, _cnt, _z in plan.allocs}
  # Ensure none of the SMEM-promoted buffers leaked into free bufs
  bufs = [b for b in bufs if b.uid not in smem_uids]

  params = ["long long parakeet_total", "long long parakeet_csize"]
  params += [f"{em.ctype(v.type)} {v.name}" for v in scalars]
  params += ["int* parakeet_flag", "long long* parakeet_info"]
  params += [f"{em.ctype(v.type.elt)}* {v.name}_d" for v in bufs]

  lines: list[str] = [
    prelude,
    f'extern "C" __global__ PARAKEET_LAUNCH_BOUNDS({plan.threads}, 2) void parakeet_kernel({", ".join(params)}) {{',
    "  (void)parakeet_total; (void)parakeet_csize; (void)parakeet_flag; (void)parakeet_info;",
    "  PARAKEET_EXTERN_SMEM(parakeet_smem_raw);",
    "  unsigned char* parakeet_smem_ptr = (unsigned char*)parakeet_smem_raw;",
    "  const int parakeet_tid = (int)threadIdx.x;",
    f"  const long long {plan.lane_var.name} = (long long)blockIdx.x;",
    f"  if ({plan.lane_var.name} >= (long long)({em.expr(plan.n_lanes)})) return;",
    "  size_t parakeet_smem_off = 0u;",
  ]

  # Promote lane-private Allocs to 8-byte-aligned dynamic SMEM slices
  alloc_counts: dict[int, ir.Expr] = {}
  for bv, cnt_e, zero in plan.allocs:
    alloc_counts[bv.uid] = cnt_e
    ct = em.ctype(bv.type.elt)
    lines.append(f"  {ct}* {bv.name}_d = ({ct}*)(parakeet_smem_ptr + parakeet_smem_off);")
    lines.append("  {")
    lines.append(f"    const long long parakeet_cnt = (long long)({em.expr(cnt_e)});")
    if zero:
      zlit = _c_zero_literal(em, bv.type.elt)
      lines.append(
        f"    for (long long parakeet_zi = (long long)parakeet_tid; parakeet_zi < parakeet_cnt; "
        f"parakeet_zi += (long long)blockDim.x) {{ {bv.name}_d[parakeet_zi] = {zlit}; }}"
      )
    lines.append(f"    const size_t parakeet_nb = (size_t)(parakeet_cnt > 0LL ? parakeet_cnt : 0LL) * sizeof({ct});")
    lines.append("    parakeet_smem_off += (parakeet_nb + 7u) & ~((size_t)7u);")
    lines.append("  }")
  lines.append("  __syncthreads();")

  # Declare all non-IndexMap scalar locals defined in plan.body at top of kernel
  declared_uids: set[int] = {
    plan.lane_var.uid,
    *(v.uid for v in scalars),
    *(b.uid for b in bufs),
    *smem_uids,
  }
  outer_locals: dict[int, ir.Var] = {}

  def _collect_outer_locals(stmts: list[ir.Stmt]) -> None:
    for st in stmts:
      if isinstance(st, ir.IndexMap):
        continue
      for v in ir.stmt_defs(st):
        if v.uid not in declared_uids and not isinstance(v.type, BufType):
          outer_locals[v.uid] = v
      for blk in ir.sub_blocks(st):
        _collect_outer_locals(blk)

  _collect_outer_locals(plan.body)
  for uid, v in sorted(outer_locals.items()):
    ct = em.ctype(v.type)
    lines.append(f"  {ct} {v.name} = {_c_zero_literal(em, v.type)};")
    declared_uids.add(uid)

  wf_counter = [0]

  def _emit_coop_stmts(stmts: list[ir.Stmt], indent: int) -> None:
    pad = "  " * indent
    for s in stmts:
      if isinstance(s, (ir.Comment, ir.ReleaseScope, ir.Release, ir.Alloc)):
        continue
      if isinstance(s, ir.IndexMap) and not s.ordered:
        lines.append(f"{pad}__syncthreads();")
        lines.append(f"{pad}{{")
        ip = pad + "  "
        if len(s.shape) == 1:
          tot_e = em.expr(s.shape[0])
          iv = s.index[0]
          lines.append(f"{ip}const long long parakeet_mtot = (long long)({tot_e});")
          lines.append(
            f"{ip}for (long long {iv.name} = (long long)parakeet_tid; {iv.name} < parakeet_mtot; "
            f"{iv.name} += (long long)blockDim.x) {{"
          )
          m_body = [t for t in s.body if not isinstance(t, ir.ReleaseScope)]
          _emit_c_decl_locals_simple(em, m_body, declared_uids | {iv.uid}, lines, ip + "  ")
          em.block(m_body, lines, indent + 2)
          lines.append(f"{ip}}}")
        else:
          dims_str = " * ".join(f"(long long)({em.expr(d)})" for d in s.shape)
          lines.append(f"{ip}const long long parakeet_mtot = {dims_str};")
          lines.append(
            f"{ip}for (long long parakeet_mf = (long long)parakeet_tid; parakeet_mf < parakeet_mtot; "
            f"parakeet_mf += (long long)blockDim.x) {{"
          )
          _emit_c_unravel_coords(em, "parakeet_mf", s.index, s.shape, lines, ip + "  ")
          m_body = [t for t in s.body if not isinstance(t, ir.ReleaseScope)]
          _emit_c_decl_locals_simple(em, m_body, declared_uids | {v.uid for v in s.index}, lines, ip + "  ")
          em.block(m_body, lines, indent + 2)
          lines.append(f"{ip}}}")
        lines.append(f"{pad}}}")
        lines.append(f"{pad}__syncthreads();")
        continue

      if isinstance(s, ir.ForRange):
        wf = match_rolling_row_wavefront(s, smem_uids)
        if wf is not None:
          wid = wf_counter[0]
          wf_counter[0] += 1
          ct = em.ctype(wf.curr_buf.type.elt)
          prev_d = f"{wf.prev_buf.name}_d"
          curr_d = f"{wf.curr_buf.name}_d"
          r0 = f"parakeet_wf_r0_{wid}"
          r1 = f"parakeet_wf_r1_{wid}"
          r2 = f"parakeet_wf_r2_{wid}"
          cur_r = f"parakeet_wf_cur_{wid}"
          d1_r = f"parakeet_wf_d1_{wid}"
          d2_r = f"parakeet_wf_d2_{wid}"
          lines.append(f"{pad}__syncthreads();")
          lines.append(f"{pad}{{")
          ip = pad + "  "
          lines.append(f"{ip}const long long parakeet_wf_i0 = (long long)({em.expr(wf.i_start)});")
          lines.append(f"{ip}const long long parakeet_wf_i1 = (long long)({em.expr(wf.i_stop)});")
          lines.append(f"{ip}const long long parakeet_wf_j0 = (long long)({em.expr(wf.j_start)});")
          lines.append(f"{ip}const long long parakeet_wf_j1 = (long long)({em.expr(wf.j_stop)});")
          lines.append(f"{ip}const long long parakeet_wf_M = parakeet_wf_i1 - parakeet_wf_i0;")
          lines.append(f"{ip}const long long parakeet_wf_N = parakeet_wf_j1 - parakeet_wf_j0;")
          row_cnt_e = em.expr(alloc_counts[wf.curr_buf.uid])
          lines.append(
            f"{ip}const size_t parakeet_wf_rowb = ((size_t)((long long)({row_cnt_e}) > 0LL ? (long long)({row_cnt_e}) : 0LL) * sizeof({ct}) + 7u) & ~((size_t)7u);"
          )
          lines.append(f"{ip}{ct}* {r0} = ({ct}*)(parakeet_smem_ptr + parakeet_smem_off);")
          lines.append(f"{ip}{ct}* {r1} = ({ct}*)(parakeet_smem_ptr + parakeet_smem_off + parakeet_wf_rowb);")
          lines.append(f"{ip}{ct}* {r2} = ({ct}*)(parakeet_smem_ptr + parakeet_smem_off + 2u * parakeet_wf_rowb);")
          lines.append(f"{ip}if (parakeet_wf_M > 0LL && parakeet_wf_N > 0LL) {{")
          if wf.left_val is not None:
            left_cur_str = em.expr(wf.left_val)
            # For prev[0] when ii > 0, jj == 0: row i - 1's left boundary
            cl_prev = Cloner({wf.i_var.uid: ir.Prim("sub", (wf.i_var, ir.Const(1, wf.i_var.type)), wf.i_var.type)})
            left_prev_str = em.expr(cl_prev.expr(wf.left_val))
          else:
            left_cur_str = f"{curr_d}[0]"
            left_prev_str = f"{prev_d}[0]"
          wfe = _WavefrontExprEmitter(em, wf, prev_d, d1_r, d2_r, left_cur_str, left_prev_str)
          lines.append(
            f"{ip}  for (long long parakeet_wf_d = 0LL; parakeet_wf_d < parakeet_wf_M + parakeet_wf_N - 1LL; ++parakeet_wf_d) {{"
          )
          lines.append(
            f"{ip}    const long long parakeet_wf_jlo = (parakeet_wf_d - (parakeet_wf_M - 1LL) > 0LL) ? (parakeet_wf_d - (parakeet_wf_M - 1LL)) : 0LL;"
          )
          lines.append(
            f"{ip}    const long long parakeet_wf_jhi = (parakeet_wf_d < parakeet_wf_N - 1LL) ? parakeet_wf_d : (parakeet_wf_N - 1LL);"
          )
          lines.append(f"{ip}    const int parakeet_wf_slot = (int)(parakeet_wf_d % 3LL);")
          lines.append(
            f"{ip}    {ct}* {cur_r} = (parakeet_wf_slot == 0) ? {r0} : ((parakeet_wf_slot == 1) ? {r1} : {r2});"
          )
          lines.append(
            f"{ip}    {ct}* {d1_r} = (parakeet_wf_slot == 0) ? {r2} : ((parakeet_wf_slot == 1) ? {r0} : {r1});"
          )
          lines.append(
            f"{ip}    {ct}* {d2_r} = (parakeet_wf_slot == 0) ? {r1} : ((parakeet_wf_slot == 1) ? {r2} : {r0});"
          )
          lines.append(
            f"{ip}    for (long long parakeet_wf_jj = parakeet_wf_jlo + (long long)parakeet_tid; "
            f"parakeet_wf_jj <= parakeet_wf_jhi; parakeet_wf_jj += (long long)blockDim.x) {{"
          )
          lines.append(f"{ip}      const long long parakeet_wf_ii = parakeet_wf_d - parakeet_wf_jj;")
          lines.append(f"{ip}      {wf.i_var.name} = parakeet_wf_i0 + parakeet_wf_ii;")
          lines.append(f"{ip}      {wf.j_var.name} = parakeet_wf_j0 + parakeet_wf_jj;")
          em.block(wf.prefix_stmts, lines, indent + 4)
          wfe.emit_block(wf.jbody, lines, indent + 4, cur_r, curr_d)
          lines.append(f"{ip}    }}")
          lines.append(f"{ip}    __syncthreads();")
          lines.append(f"{ip}  }}")
          if wf.left_val is not None:
            lines.append(f"{ip}  if (parakeet_tid == 0) {{")
            lines.append(f"{ip}    {wf.i_var.name} = parakeet_wf_i1 - 1LL;")
            lines.append(f"{ip}    const {ct} parakeet_wf_lv = ({ct})({left_cur_str});")
            lines.append(f"{ip}    {prev_d}[0] = parakeet_wf_lv; {curr_d}[0] = parakeet_wf_lv;")
            lines.append(f"{ip}  }}")
            lines.append(f"{ip}  __syncthreads();")
          lines.append(f"{ip}}}")
          lines.append(f"{pad}}}")
          continue

        # Standard lockstep ForRange across all CTA threads
        i_name = s.var.name
        start_s, stop_s, step_s = em.expr(s.start), em.expr(s.stop), em.expr(s.step)
        if isinstance(s.step, ir.Const):
          if s.step.value > 0:
            cond = f"{i_name} < {stop_s}"
            inc = f"++{i_name}" if s.step.value == 1 else f"{i_name} += {step_s}"
          else:
            cond = f"{i_name} > {stop_s}"
            inc = f"--{i_name}" if s.step.value == -1 else f"{i_name} += {step_s}"
        else:
          cond = f"({step_s} > 0) ? ({i_name} < {stop_s}) : ({i_name} > {stop_s})"
          inc = f"{i_name} += {step_s}"
        lines.append(f"{pad}for ({i_name} = {start_s}; {cond}; {inc}) {{")
        _emit_coop_stmts(s.body, indent + 1)
        lines.append(f"{pad}}}")
        continue

      if isinstance(s, ir.If):
        lines.append(f"{pad}if ({em.expr(s.cond)}) {{")
        _emit_coop_stmts(s.then, indent + 1)
        if s.orelse:
          lines.append(f"{pad}}} else {{")
          _emit_coop_stmts(s.orelse, indent + 1)
        lines.append(f"{pad}}}")
        continue

      if isinstance(s, ir.While):
        lines.append(f"{pad}for (;;) {{")
        _emit_coop_stmts(s.body, indent + 1)
        lines.append(f"{pad}}}")
        continue

      if isinstance(s, ir.Store):
        # Uniform scalar store outside IndexMap: execute on tid == 0, sync if targeting SMEM
        lines.append(f"{pad}if (parakeet_tid == 0) {{")
        em.store(s, lines, pad + "  ")
        lines.append(f"{pad}}}")
        if s.buf.uid in smem_uids:
          lines.append(f"{pad}__syncthreads();")
        continue

      if isinstance(s, ir.Check):
        lines.append(f"{pad}if (parakeet_tid == 0) {{")
        em.check(s, lines, pad + "  ")
        lines.append(f"{pad}}}")
        continue

      em.stmt(s, lines, indent)

  _emit_coop_stmts(plan.body, 1)
  lines.append("}")

  n_dim = ("c", int(plan.n_lanes.value)) if isinstance(plan.n_lanes, ir.Const) else ("v", plan.n_lanes.name)
  meta = {
    "bm": 1,
    "bn": 1,
    "bk": 1,
    "tm": 1,
    "tn": 1,
    "threads": plan.threads,
    "dynamic_smem_bytes": plan.smem_budget,
    "shape": [("c", 1), n_dim],
  }
  written = {st.buf.uid for st in ir.walk_stmts(plan.body) if isinstance(st, ir.Store) and st.buf.uid not in smem_uids}
  return KernelPlan(
    loop=loop,
    source="\n".join(lines),
    scalars=scalars,
    bufs=bufs,
    errors=em.errors,
    written={v.uid for v in bufs if v.uid in written},
    extra={"tiled": meta},
  )


__all__ = [
  "BLOCK_RESIDENT_SMEM_BUDGET",
  "find_wavefront_extra_bufs",
  "generate_block_resident_cuda_kernel",
  "match_rolling_row_wavefront",
]
