"""Thin stateless CUDA C++ & C++17 Simulator emitter over verified :mod:`kernel_ir` (#761).

Consumes verified :class:`~parakeet.backends.kernel_ir.KernelFn` trees and prints
exact CUDA C++ source that compiles cleanly under both NVRTC/NVCC (``sm_70`` through
``sm_121a``) and ``PARAKEET_CUDA_SIMULATE=1`` host C++17 compilation.
"""

from __future__ import annotations

from collections.abc import Sequence

from ..ndtypes import BufType, Float32, ScalarType
from ..syntax import ir
from ..syntax.clone import Cloner
from .cfamily import _CMP, CFamilyEmitter, Unsupported, defined_vars
from .device import KernelPlan
from .kernel_ir import (
  AntiDiagonalWavefront,
  BlockScope,
  BufferArg,
  CoopIndexMap,
  CpAsyncCommit,
  CpAsyncCopy,
  CpAsyncWait,
  EpochBarrier,
  EpochBarrierArg,
  ErrorFlagArg,
  ForLoop,
  GridStrideLoop,
  IfBranch,
  IRStmtBlock,
  IssueScope,
  KernelFn,
  KernelParam,
  KernelStmt,
  MegakernelStage,
  MegakernelTaskTape,
  PackedNullUnpack,
  PageCounterArg,
  PageCounterBarrier,
  ReturnGuard,
  ScalarArg,
  ScalarDecl,
  ScopeGuard,
  SmemSliceDecl,
  SyncThreads,
  TensorMapArg,
  WarpReduce,
  WhileLoop,
  WorkQueueArg,
)
from .kernel_verify import verify_kernel_ir


def c_zero_literal(em: CFamilyEmitter, t: ScalarType) -> str:
  """Return a typed C zero literal for scalar type ``t``."""
  if t.name == "bool":
    return "false"
  return f"({em.ctype(t)})0"


def emit_c_decl_locals_simple(
  em: CFamilyEmitter,
  stmts: Sequence[ir.Stmt],
  declared: set[int] | frozenset[int],
  lines: list[str],
  pad: str,
) -> None:
  """Declare scalar locals defined in ``stmts`` not already present in ``declared``."""
  for uid, v in sorted(defined_vars(list(stmts), into_parloops=True).items()):
    if uid in declared:
      continue
    if isinstance(v.type, BufType):
      raise Unsupported("local buffer inside GPU kernel")
    ct = em.ctype(v.type)
    lines.append(f"{pad}{ct} {v.name} = {c_zero_literal(em, v.type)};")


def emit_c_unravel_coords(
  em: CFamilyEmitter,
  flat_name: str,
  indices: tuple[ir.Var, ...],
  shape: tuple[ir.Expr, ...],
  lines: list[str],
  pad: str,
) -> None:
  """Unravel ``flat_name`` into row-major coordinates ``indices`` over ``shape``."""
  if len(indices) == 1:
    lines.append(f"{pad}const long long {indices[0].name} = {flat_name};")
    return
  dims = [em.expr(d) for d in shape]
  lines.append(f"{pad}long long parakeet_coord = {flat_name};")
  for axis in reversed(range(1, len(indices))):
    stride = f"(({dims[axis]}) > 0 ? ({dims[axis]}) : 1LL)"
    lines.append(f"{pad}const long long {indices[axis].name} = parakeet_coord % {stride};")
    lines.append(f"{pad}parakeet_coord /= {stride};")
  lines.append(f"{pad}const long long {indices[0].name} = parakeet_coord;")


class _WavefrontExprPrinter:
  """Rewrites classified ``Load``s from ``prev``/``curr`` to 3-ring anti-diagonal SMEM buffers."""

  def __init__(
    self,
    em: CFamilyEmitter,
    wf: AntiDiagonalWavefront,
    prev_d: str,
    d1_r: str,
    d2_r: str,
    left_cur_expr: str,
    left_prev_expr: str,
  ) -> None:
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
      if not any(id(x) in self.wf.load_kinds for x in ir.walk_expr(e)):
        return self.em.expr(e)
      op, t = e.op, e.type
      args = [self.em.unpack(self.expr(a), a.type) for a in e.args]
      if t.low_precision:
        t = Float32
      ct = self.em.ctype(t)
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

  def emit_block(self, stmts: Sequence[ir.Stmt], out: list[str], indent: int, cur_r: str, curr_d: str) -> None:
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


def _format_expr(em: CFamilyEmitter, e: str | ir.Expr) -> str:
  return e if isinstance(e, str) else em.expr(e)


def _emit_param_decls(em: CFamilyEmitter, params: Sequence[KernelParam]) -> list[str]:
  decls: list[str] = []
  for p in params:
    if isinstance(p, ScalarArg):
      ct = "long long" if p.is_runtime_extent else em.ctype(p.scalar_type)
      decls.append(f"{ct} {p.name}")
    elif isinstance(p, BufferArg):
      ct = em.ctype(p.elt_type)
      const_q = "const " if (p.const and not p.written) else ""
      restr_q = "__restrict__ " if p.restrict else ""
      decls.append(f"{const_q}{ct}* {restr_q}{p.emitted_name}")
    elif isinstance(p, TensorMapArg):
      decls.append(f"const __grid_constant__ parakeet_tmap_t {p.name}")
    elif isinstance(p, WorkQueueArg):
      decls.append(f"unsigned int* {p.name}")
    elif isinstance(p, EpochBarrierArg):
      decls.append(f"unsigned int* {p.arrive_ctr_name}")
      decls.append(f"unsigned int* {p.epoch_gen_name}")
    elif isinstance(p, PageCounterArg):
      decls.append(f"unsigned int* {p.name}")
    elif isinstance(p, ErrorFlagArg):
      decls.append(f"int* {p.flag_name}")
      decls.append(f"long long* {p.info_name}")
    else:
      raise Unsupported(f"unsupported KernelParam in CUDA emitter: {type(p).__name__}")
  return decls


def _emit_stmt(
  st: KernelStmt,
  em: CFamilyEmitter,
  lines: list[str],
  indent: int,
  epoch_params: dict[str, EpochBarrierArg],
) -> None:
  pad = "  " * indent

  if isinstance(st, IRStmtBlock):
    em.block(list(st.stmts), lines, indent)
    return

  if isinstance(st, ScalarDecl):
    vtype = st.scalar_type if st.scalar_type is not None else (st.var.type if isinstance(st.var, ir.Var) else None)
    assert vtype is not None, "ScalarDecl requires ir.Var or explicit scalar_type"
    vname = st.var.name if isinstance(st.var, ir.Var) else st.var
    ct = em.ctype(vtype)
    const_q = "const " if st.const else ""
    if st.raw_c_init is not None:
      init_s = st.raw_c_init
    elif st.init_expr is not None:
      init_s = em.expr(st.init_expr)
    else:
      init_s = c_zero_literal(em, vtype)
    lines.append(f"{pad}{const_q}{ct} {vname} = {init_s};")
    return

  if isinstance(st, SmemSliceDecl):
    ct = em.ctype(st.buf.type.elt)
    align_mask = max(1, st.align_bytes) - 1
    lines.append(f"{pad}{ct}* {st.buf.name}_d = ({ct}*)(parakeet_smem_ptr + parakeet_smem_off);")
    lines.append(f"{pad}{{")
    lines.append(f"{pad}  const long long parakeet_cnt = (long long)({em.expr(st.count_expr)});")
    if st.zero_init:
      zlit = c_zero_literal(em, st.buf.type.elt)
      lines.append(
        f"{pad}  for (long long parakeet_zi = (long long)parakeet_tid; parakeet_zi < parakeet_cnt; "
        f"parakeet_zi += (long long)blockDim.x) {{ {st.buf.name}_d[parakeet_zi] = {zlit}; }}"
      )
    lines.append(f"{pad}  const size_t parakeet_nb = (size_t)(parakeet_cnt > 0LL ? parakeet_cnt : 0LL) * sizeof({ct});")
    lines.append(f"{pad}  parakeet_smem_off += (parakeet_nb + {align_mask}u) & ~((size_t){align_mask}u);")
    lines.append(f"{pad}}}")
    return

  if isinstance(st, SyncThreads):
    if st.scope == IssueScope.CTA_PAIR_2SM:
      lines.append(f"{pad}parakeet_cluster_sync();")
    else:
      lines.append(f"{pad}__syncthreads();")
    return

  if isinstance(st, ReturnGuard):
    lines.append(f"{pad}if ({_format_expr(em, st.cond_expr)}) return;")
    return

  if isinstance(st, ScopeGuard):
    if st.pred_expr is not None:
      cond = _format_expr(em, st.pred_expr)
    elif st.scope == IssueScope.LANE:
      cond = f"parakeet_lane == {st.lane_id}"
    elif st.scope == IssueScope.ELECTED_LEADER:
      cond = "parakeet_elect_one_sync()"
    elif st.scope == IssueScope.CTA:
      cond = f"parakeet_tid == {st.lane_id}"
    else:
      cond = f"parakeet_tid == {st.lane_id}"
    lines.append(f"{pad}if ({cond}) {{")
    for sub in st.body:
      _emit_stmt(sub, em, lines, indent + 1, epoch_params)
    lines.append(f"{pad}}}")
    return

  if isinstance(st, BlockScope):
    lines.append(f"{pad}{{")
    for sub in st.body:
      _emit_stmt(sub, em, lines, indent + 1, epoch_params)
    lines.append(f"{pad}}}")
    return

  if isinstance(st, IfBranch):
    lines.append(f"{pad}if ({_format_expr(em, st.cond)}) {{")
    for sub in st.then_body:
      _emit_stmt(sub, em, lines, indent + 1, epoch_params)
    if st.else_body:
      lines.append(f"{pad}}} else {{")
      for sub in st.else_body:
        _emit_stmt(sub, em, lines, indent + 1, epoch_params)
    lines.append(f"{pad}}}")
    return

  if isinstance(st, WhileLoop):
    lines.append(f"{pad}for (;;) {{")
    for sub in st.body:
      _emit_stmt(sub, em, lines, indent + 1, epoch_params)
    lines.append(f"{pad}}}")
    return

  if isinstance(st, ForLoop):
    vname = st.var.name if isinstance(st.var, ir.Var) else st.var
    start_s = _format_expr(em, st.start)
    stop_s = _format_expr(em, st.stop)
    step_s = _format_expr(em, st.step)
    cmp_op = "<=" if st.inclusive else "<"
    if isinstance(st.step, ir.Const):
      if st.step.value > 0:
        cond = f"{vname} {cmp_op} {stop_s}"
        inc = f"++{vname}" if st.step.value == 1 else f"{vname} += {step_s}"
      else:
        cmp_rev = ">=" if st.inclusive else ">"
        cond = f"{vname} {cmp_rev} {stop_s}"
        inc = f"--{vname}" if st.step.value == -1 else f"{vname} += {step_s}"
    elif isinstance(st.step, str) and st.step == "1":
      cond = f"{vname} {cmp_op} {stop_s}"
      inc = f"++{vname}"
    elif isinstance(st.step, str) and st.step.isdigit():
      cond = f"{vname} {cmp_op} {stop_s}"
      inc = f"{vname} += {step_s}"
    else:
      cond = f"({step_s} > 0) ? ({vname} {cmp_op} {stop_s}) : ({vname} > {stop_s})"
      inc = f"{vname} += {step_s}"
    if st.unroll is True:
      lines.append(f"{pad}#pragma unroll")
    elif isinstance(st.unroll, int) and st.unroll > 0:
      lines.append(f"{pad}#pragma unroll {st.unroll}")
    decl_prefix = ""
    if st.declare_var:
      vt = st.var_type or (st.var.type if isinstance(st.var, ir.Var) else None)
      decl_prefix = f"{em.ctype(vt)} " if vt is not None else "long long "
    lines.append(f"{pad}for ({decl_prefix}{vname} = {start_s}; {cond}; {inc}) {{")
    for lv in st.local_decls:
      lines.append(f"{pad}  {em.ctype(lv.type)} {lv.name} = {c_zero_literal(em, lv.type)};")
    for sub in st.body:
      _emit_stmt(sub, em, lines, indent + 1, epoch_params)
    lines.append(f"{pad}}}")
    return

  if isinstance(st, GridStrideLoop):
    tot_s = _format_expr(em, st.total_expr)
    if st.warp_level:
      shift = st.subgroup_size.bit_length() - 1
      lines.append(
        f"{pad}const long long parakeet_tid0 = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> {shift};"
      )
      lines.append(f"{pad}const long long parakeet_gstride = ((long long)gridDim.x * blockDim.x) >> {shift};")
    else:
      lines.append(f"{pad}const long long parakeet_tid0 = (long long)blockIdx.x * blockDim.x + threadIdx.x;")
      lines.append(f"{pad}const long long parakeet_gstride = (long long)gridDim.x * blockDim.x;")
    if st.kind == "flat":
      lines.append(
        f"{pad}for (long long {st.iv.name} = parakeet_tid0; {st.iv.name} < {tot_s}; {st.iv.name} += parakeet_gstride) {{"
      )
    else:
      assert st.row_var is not None and st.width_expr is not None
      w_c = em.expr(st.width_expr)
      lines.append(
        f"{pad}for (long long parakeet_flat = parakeet_tid0; parakeet_flat < {tot_s}; parakeet_flat += parakeet_gstride) {{"
      )
      lines.append(f"{pad}  const long long {st.row_var.name} = parakeet_cuda_floordiv(parakeet_flat, {w_c});")
      lines.append(f"{pad}  const long long {st.iv.name} = parakeet_flat - {st.row_var.name} * ({w_c});")
    for sub in st.body:
      _emit_stmt(sub, em, lines, indent + 1, epoch_params)
    lines.append(f"{pad}}}")
    return

  if isinstance(st, WarpReduce):
    half = st.subgroup_size // 2
    lines.append(f"{pad}#pragma unroll")
    lines.append(f"{pad}for (int delta = {half}; delta > 0; delta >>= 1) {{")
    for av, pv in zip(st.acc_vars, st.peer_vars, strict=True):
      lines.append(f"{pad}  const {em.ctype(pv.type)} {pv.name} = parakeet_shfl_down({av.name}, delta);")
    if st.combiner_stmts:
      em.block(list(st.combiner_stmts), lines, indent + 1)
    for av, ce in zip(st.acc_vars, st.combiner_exprs, strict=True):
      lines.append(f"{pad}  {av.name} = {em.expr(ce)};")
    lines.append(f"{pad}}}")
    if st.broadcast_lane0:
      for av in st.acc_vars:
        lines.append(f"{pad}{av.name} = parakeet_shfl_bcast({av.name}, 0);")
    return

  if isinstance(st, CoopIndexMap):
    lines.append(f"{pad}__syncthreads();")
    lines.append(f"{pad}{{")
    ip = pad + "  "
    if len(st.shape) == 1:
      tot_e = em.expr(st.shape[0])
      iv = st.index_vars[0]
      lines.append(f"{ip}const long long parakeet_mtot = (long long)({tot_e});")
      lines.append(
        f"{ip}for (long long {iv.name} = (long long)parakeet_tid; {iv.name} < parakeet_mtot; "
        f"{iv.name} += (long long)blockDim.x) {{"
      )
      m_body = [t for t in st.body if not isinstance(t, ir.ReleaseScope)]
      emit_c_decl_locals_simple(em, m_body, st.declared_uids | {iv.uid}, lines, ip + "  ")
      em.block(m_body, lines, indent + 2)
      lines.append(f"{ip}}}")
    else:
      dims_str = " * ".join(f"(long long)({em.expr(d)})" for d in st.shape)
      lines.append(f"{ip}const long long parakeet_mtot = {dims_str};")
      lines.append(
        f"{ip}for (long long parakeet_mf = (long long)parakeet_tid; parakeet_mf < parakeet_mtot; "
        f"parakeet_mf += (long long)blockDim.x) {{"
      )
      emit_c_unravel_coords(em, "parakeet_mf", st.index_vars, st.shape, lines, ip + "  ")
      m_body = [t for t in st.body if not isinstance(t, ir.ReleaseScope)]
      emit_c_decl_locals_simple(em, m_body, st.declared_uids | {v.uid for v in st.index_vars}, lines, ip + "  ")
      em.block(m_body, lines, indent + 2)
      lines.append(f"{ip}}}")
    lines.append(f"{pad}}}")
    lines.append(f"{pad}__syncthreads();")
    return

  if isinstance(st, AntiDiagonalWavefront):
    wid = st.wavefront_id
    ct = em.ctype(st.curr_buf.type.elt)
    prev_d = f"{st.prev_buf.name}_d"
    curr_d = f"{st.curr_buf.name}_d"
    r0 = f"parakeet_wf_r0_{wid}"
    r1 = f"parakeet_wf_r1_{wid}"
    r2 = f"parakeet_wf_r2_{wid}"
    cur_r = f"parakeet_wf_cur_{wid}"
    d1_r = f"parakeet_wf_d1_{wid}"
    d2_r = f"parakeet_wf_d2_{wid}"
    lines.append(f"{pad}__syncthreads();")
    lines.append(f"{pad}{{")
    ip = pad + "  "
    lines.append(f"{ip}const long long parakeet_wf_i0 = (long long)({em.expr(st.i_start)});")
    lines.append(f"{ip}const long long parakeet_wf_i1 = (long long)({em.expr(st.i_stop)});")
    lines.append(f"{ip}const long long parakeet_wf_j0 = (long long)({em.expr(st.j_start)});")
    lines.append(f"{ip}const long long parakeet_wf_j1 = (long long)({em.expr(st.j_stop)});")
    lines.append(f"{ip}const long long parakeet_wf_M = parakeet_wf_i1 - parakeet_wf_i0;")
    lines.append(f"{ip}const long long parakeet_wf_N = parakeet_wf_j1 - parakeet_wf_j0;")
    row_cnt_e = em.expr(st.row_count_expr)
    lines.append(
      f"{ip}const size_t parakeet_wf_rowb = ((size_t)((long long)({row_cnt_e}) > 0LL ? (long long)({row_cnt_e}) : 0LL) * sizeof({ct}) + 7u) & ~((size_t)7u);"
    )
    lines.append(f"{ip}{ct}* {r0} = ({ct}*)(parakeet_smem_ptr + parakeet_smem_off);")
    lines.append(f"{ip}{ct}* {r1} = ({ct}*)(parakeet_smem_ptr + parakeet_smem_off + parakeet_wf_rowb);")
    lines.append(f"{ip}{ct}* {r2} = ({ct}*)(parakeet_smem_ptr + parakeet_smem_off + 2u * parakeet_wf_rowb);")
    lines.append(f"{ip}if (parakeet_wf_M > 0LL && parakeet_wf_N > 0LL) {{")
    if st.left_val is not None:
      left_cur_str = em.expr(st.left_val)
      cl_prev = Cloner({st.i_var.uid: ir.Prim("sub", (st.i_var, ir.Const(1, st.i_var.type)), st.i_var.type)})
      left_prev_str = em.expr(cl_prev.expr(st.left_val))
    else:
      left_cur_str = f"{curr_d}[0]"
      left_prev_str = f"{prev_d}[0]"
    wfe = _WavefrontExprPrinter(em, st, prev_d, d1_r, d2_r, left_cur_str, left_prev_str)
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
    lines.append(f"{ip}    {ct}* {cur_r} = (parakeet_wf_slot == 0) ? {r0} : ((parakeet_wf_slot == 1) ? {r1} : {r2});")
    lines.append(f"{ip}    {ct}* {d1_r} = (parakeet_wf_slot == 0) ? {r2} : ((parakeet_wf_slot == 1) ? {r0} : {r1});")
    lines.append(f"{ip}    {ct}* {d2_r} = (parakeet_wf_slot == 0) ? {r1} : ((parakeet_wf_slot == 1) ? {r2} : {r0});")
    lines.append(
      f"{ip}    for (long long parakeet_wf_jj = parakeet_wf_jlo + (long long)parakeet_tid; "
      f"parakeet_wf_jj <= parakeet_wf_jhi; parakeet_wf_jj += (long long)blockDim.x) {{"
    )
    lines.append(f"{ip}      const long long parakeet_wf_ii = parakeet_wf_d - parakeet_wf_jj;")
    lines.append(f"{ip}      {st.i_var.name} = parakeet_wf_i0 + parakeet_wf_ii;")
    lines.append(f"{ip}      {st.j_var.name} = parakeet_wf_j0 + parakeet_wf_jj;")
    em.block(list(st.prefix_stmts), lines, indent + 4)
    wfe.emit_block(st.jbody, lines, indent + 4, cur_r, curr_d)
    lines.append(f"{ip}    }}")
    lines.append(f"{ip}    __syncthreads();")
    lines.append(f"{ip}  }}")
    if st.left_val is not None:
      lines.append(f"{ip}  if (parakeet_tid == 0) {{")
      lines.append(f"{ip}    {st.i_var.name} = parakeet_wf_i1 - 1LL;")
      lines.append(f"{ip}    const {ct} parakeet_wf_lv = ({ct})({left_cur_str});")
      lines.append(f"{ip}    {prev_d}[0] = parakeet_wf_lv; {curr_d}[0] = parakeet_wf_lv;")
      lines.append(f"{ip}  }}")
      lines.append(f"{ip}  __syncthreads();")
    lines.append(f"{ip}}}")
    lines.append(f"{pad}}}")
    return

  if isinstance(st, PackedNullUnpack):
    idx_s = _format_expr(em, st.index_expr)
    off_s = _format_expr(em, st.bit_offset_expr)
    lines.append(
      f"{pad}const bool {st.out_valid_var} = ((({st.bitmap_buf}_d[(({idx_s}) + ({off_s})) >> 3] >> "
      f"((({idx_s}) + ({off_s})) & 7)) & 1u) != 0u);"
    )
    return

  if isinstance(st, CpAsyncCopy):
    if st.pred_expr is not None:
      lines.append(f"{pad}if ({st.pred_expr}) {{")
      lines.append(f"{pad}  parakeet_cp_async_cg({st.dst_smem}, {st.src_global}, {st.nbytes});")
      lines.append(f"{pad}}}")
    else:
      lines.append(f"{pad}parakeet_cp_async_cg({st.dst_smem}, {st.src_global}, {st.nbytes});")
    return

  if isinstance(st, CpAsyncCommit):
    lines.append(f"{pad}parakeet_cp_async_commit();")
    return

  if isinstance(st, CpAsyncWait):
    if st.wait_group == 0:
      lines.append(f"{pad}parakeet_cp_async_wait();")
    elif st.wait_group == 1:
      lines.append(f"{pad}parakeet_cp_async_wait_1();")
    else:
      lines.append(f"{pad}parakeet_cp_async_wait_n<{st.wait_group}>();")
    return

  if isinstance(st, EpochBarrier):
    ep = epoch_params[st.barrier_param]
    lines.append(
      f"{pad}parakeet_grid_epoch_barrier({ep.arrive_ctr_name}, {ep.epoch_gen_name}, "
      f"{st.n_ctas_expr}, &{st.local_epoch_var});"
    )
    return

  if isinstance(st, MegakernelStage):
    lines.append(f"{pad}/* MegakernelStage {st.stage_id}: {st.name} */")
    lines.append(f"{pad}{{")
    for sub in st.body:
      _emit_stmt(sub, em, lines, indent + 1, epoch_params)
    lines.append(f"{pad}}}")
    if st.barrier_after is not None:
      _emit_stmt(st.barrier_after, em, lines, indent, epoch_params)
    return

  if isinstance(st, PageCounterBarrier):
    if st.op == "signal":
      lines.append(f"{pad}__syncthreads();")
      lines.append(f"{pad}if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {{")
      lines.append(
        f"{pad}  parakeet_page_signal(&{st.counter_param}[{st.page_id}], (unsigned int)({st.expected_val}));"
      )
      lines.append(f"{pad}}}")
    else:
      lines.append(f"{pad}if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {{")
      lines.append(f"{pad}  parakeet_page_wait(&{st.counter_param}[{st.page_id}], (unsigned int)({st.expected_val}));")
      lines.append(f"{pad}}}")
      lines.append(f"{pad}__syncthreads();")
    return

  if isinstance(st, MegakernelTaskTape):
    for task in st.tasks:
      lines.append(f"{pad}/* Task {task.task_id} */")
      for wt in task.wait_deps:
        _emit_stmt(wt, em, lines, indent, epoch_params)
      lines.append(f"{pad}{{")
      for sub in task.body:
        _emit_stmt(sub, em, lines, indent + 1, epoch_params)
      lines.append(f"{pad}}}")
      for sig in task.signal_deps:
        _emit_stmt(sig, em, lines, indent, epoch_params)
    return

  raise Unsupported(f"KernelStmt `{type(st).__name__}` not yet supported in CUDA C++ printer")


def emit_cuda_kernel(
  fn: KernelFn,
  em: CFamilyEmitter,
  prelude: str,
  *,
  verify: bool = True,
) -> str:
  """Verify ``fn`` via :func:`verify_kernel_ir` and print CUDA C++ / C++17 simulator source."""
  if verify:
    verify_kernel_ir(fn)

  lc = fn.launch_contract
  param_decls = _emit_param_decls(em, fn.params)
  epoch_params = {p.name: p for p in fn.params if isinstance(p, EpochBarrierArg)}

  if fn.use_launch_bounds:
    if lc.min_blocks_per_sm > 0:
      lb = f"PARAKEET_LAUNCH_BOUNDS({lc.threads_per_block}, {lc.min_blocks_per_sm}) "
    else:
      lb = f"__launch_bounds__({lc.threads_per_block}) "
  else:
    lb = ""

  lines: list[str] = [
    prelude,
    f'extern "C" __global__ {lb}void {fn.name}({", ".join(param_decls)}) {{',
  ]

  # Silence unused-parameter warnings for standard Parakeet runtime ABI params
  unused_std: list[str] = []
  for p in fn.params:
    if isinstance(p, ScalarArg) and p.name in ("parakeet_total", "parakeet_csize"):
      unused_std.append(f"(void){p.name};")
    elif isinstance(p, ErrorFlagArg):
      unused_std.append(f"(void){p.flag_name}; (void){p.info_name};")
  if unused_std:
    lines.append("  " + " ".join(unused_std))

  if fn.uses_dynamic_smem:
    lines.append("  PARAKEET_EXTERN_SMEM(parakeet_smem_raw);")
    lines.append("  unsigned char* parakeet_smem_ptr = (unsigned char*)parakeet_smem_raw;")
    lines.append("  size_t parakeet_smem_off = 0u;")

  for buf_var, count in fn.stack_bufs:
    lines.append(f"  {em.ctype(buf_var.type.elt)} {buf_var.name}_d[{count}];")

  for decl in fn.local_decls:
    _emit_stmt(decl, em, lines, 1, epoch_params)

  for st in fn.body:
    _emit_stmt(st, em, lines, 1, epoch_params)

  lines.append("}")
  return "\n".join(lines)


def emit_cuda_kernel_plan(
  loop: ir.ParLoop,
  fn: KernelFn,
  em: CFamilyEmitter,
  prelude: str,
  *,
  scalars: list[ir.Var],
  bufs: list[ir.Var],
  written: set[int],
  extra: dict | None = None,
  verify: bool = True,
) -> KernelPlan:
  """Verify and emit ``fn`` (plus any ``fallback_variant``) into a :class:`KernelPlan`."""
  source = emit_cuda_kernel(fn, em, prelude, verify=verify)
  plan_extra = dict(extra) if extra else {}
  if fn.fallback_variant is not None:
    fb_src = emit_cuda_kernel(fn.fallback_variant, em, prelude, verify=verify)
    tiled = plan_extra.setdefault("tiled", {})
    if isinstance(tiled, dict):
      tiled["non_cluster_fallback"] = {"source": fb_src}
  return KernelPlan(
    loop=loop,
    source=source,
    scalars=scalars,
    bufs=bufs,
    errors=em.errors,
    written=written,
    extra=plan_extra,
  )


__all__ = [
  "c_zero_literal",
  "emit_c_decl_locals_simple",
  "emit_c_unravel_coords",
  "emit_cuda_kernel",
  "emit_cuda_kernel_plan",
]
