"""Tests for homogeneous repeated-block outlining (#213)."""

from __future__ import annotations

import numpy as np
import parakeet as par
from examples.nanogpt_functional import init_params, loss


def test_deep_transformer_outlining_scales_o1_and_matches_gradients():
  rng = np.random.default_rng(7)
  tokens = rng.integers(0, 32, size=(2, 8), dtype=np.int64)
  targets = rng.integers(0, 32, size=(2, 8), dtype=np.int64)
  mask = np.tril(np.ones((8, 8), dtype=np.bool_))

  jloss = par.jit(loss)
  p6 = init_params(32, 8, 16, 6, rng)
  p12 = init_params(32, 8, 16, 12, rng)

  spec6 = jloss.specialize(p6, tokens, targets, mask)
  spec12 = jloss.specialize(p12, tokens, targets, mask)

  # Repeated Transformer layers outline into a single shared sub-function
  assert spec6.ir.count("def sub_") >= 1
  assert spec6.ir.count("call_sub[") >= 4
  assert spec12.ir.count("def sub_") == spec6.ir.count("def sub_")
  assert spec12.ir.count("call_sub[") >= 10

  # O(1) IR growth from L=6 to L=12 (only extra CallSub lines, not unrolled layer bodies)
  ir6_lines = spec6.ir.count("\n")
  ir12_lines = spec12.ir.count("\n")
  assert ir12_lines - ir6_lines < 200

  # Exact forward + VJP gradient parity against un-outlined execution
  v_out, g_out = par.value_and_grad(loss)(p6, tokens, targets, mask)
  with par.options(skip_transforms=("block outlining",)):
    v_ref, g_ref = par.value_and_grad(loss)(p6, tokens, targets, mask)
  np.testing.assert_allclose(v_out, v_ref, rtol=1e-5, atol=1e-5)
  for k in ("wte", "wpe", "gf", "bf", "head"):
    np.testing.assert_allclose(g_out[k], g_ref[k], rtol=1e-4, atol=1e-5)
  for i in range(6):
    for k in g_out["blocks"][i]:
      np.testing.assert_allclose(g_out["blocks"][i][k], g_ref["blocks"][i][k], rtol=1e-4, atol=1e-5)


def test_algebraic_graph_lifts_outlined_subfunctions():
  from parakeet.transforms.algebraic_graph import lift_algebraic_graph
  from parakeet.transforms.algebraic_properties import _elaborate_no_jit
  from parakeet.transforms.outline import outline_repeated_blocks

  rng = np.random.default_rng(11)
  tokens = rng.integers(0, 32, size=(2, 8), dtype=np.int64)
  targets = rng.integers(0, 32, size=(2, 8), dtype=np.int64)
  mask = np.tril(np.ones((8, 8), dtype=np.bool_))
  p6 = init_params(32, 8, 16, 6, rng)

  with par.options(skip_transforms=("modular subfunctions",)):
    el, arg_names, arg_keys = _elaborate_no_jit(loss, (p6, tokens, targets, mask), {})
  assert outline_repeated_blocks(el.function)
  assert len(el.function.subfunctions) >= 1
  leaves = [(f"p_{i}", p, 0) for i, p in enumerate(el.function.params)]
  graph = lift_algebraic_graph(el.function, leaves, {})
  assert any(k.startswith("sub_") for k in graph.nodes)


def test_wavefront_distinct_boundaries_get_distinct_outlining_keys():
  from parakeet.ndtypes import Int64
  from parakeet.syntax import ir
  from parakeet.transforms.outline import _canonical_slice

  def _make_wf(boundary_const: int):
    sc = ir.Scope("loop")
    n = ir.Var("n", Int64)
    i, j = ir.Var("i", Int64), ir.Var("j", Int64)
    p0 = ir.Var("p0", Int64)
    res = ir.Var("res", Int64)
    wf = ir.IndexWavefront(
      shape=(n, n),
      coords=(i, j),
      offsets=((1, 0),),
      predecessors=((p0,),),
      boundaries=((ir.Const(boundary_const, Int64),),),
      initial=(ir.Const(0, Int64),),
      body=[],
      next_vals=(p0,),
      results=(res,),
      scope=sc,
    )
    return wf, {i.uid, j.uid, p0.uid, res.uid}, [res]

  wf0, defs0, esc0 = _make_wf(0)
  wf1, defs1, esc1 = _make_wf(1)
  k0, _ = _canonical_slice([wf0], defs0, esc0, [])
  k1, _ = _canonical_slice([wf1], defs1, esc1, [])
  assert k0 != k1


def test_index_network_plan_handles_outlined_subfunction_without_dim_facts():
  from parakeet.ndtypes import Int64
  from parakeet.syntax import ir
  from parakeet.transforms.index_network import _plan

  n = ir.Var("n", Int64)
  sub = ir.Function(name="sub_0", params=[], body=[], results=[], scope=ir.Scope("fn"))
  sub.dim_samples[n.uid] = 64
  # Outlined subfunctions carry dim_samples without dim_facts; _plan must decline
  # gracefully instead of raising KeyError.
  assert _plan(sub, [(0, 1), (1, 2), (2, 3)], [n, n, n, n], [0, 3], None) is None


def test_fact_undo_log_rollback_and_replay():
  from parakeet.frontend.elab import Elaborator, ElabState, Options

  def dummy(x):
    return x

  el = Elaborator(dummy, (("x",), (("s", "i64"),), ()), ElabState(), Options())
  el.facts[1] = 2
  el.nonneg.add(10)
  el.not_one.add(20)
  assert el._fact_depth == 0
  assert el.facts._log is None

  # Nested LIFO rollback via in_block
  with el.in_block([]):
    el.facts[1] = 3
    el.facts[4] = 5
    el.nonneg.add(11)
    el.not_one.update((20, 21))
    assert el.facts == {1: 3, 4: 5}
    assert el.nonneg == {10, 11}
    assert el.not_one == {20, 21}
    with el.in_block([]):
      el.facts[4] = 9
      el.nonneg.add(12)
      assert el.facts[4] == 9 and 12 in el.nonneg
    assert el.facts[4] == 5 and 12 not in el.nonneg
  assert el.facts == {1: 2}
  assert el.nonneg == {10}
  assert el.not_one == {20}
  assert el._fact_depth == 0
  assert el.facts._log is None

  # Branch delta capture & replay (as used by exec_If / _finish_branch)
  mark = el._push_fact_scope()
  el.facts[7] = 8
  el.nonneg.add(77)
  then_delta = el._fact_log[mark:]
  el._undo_facts_to(mark)
  assert 7 not in el.facts and 77 not in el.nonneg
  el.facts[9] = 10
  el._undo_facts_to(mark)
  el._replay_facts(then_delta)
  el._pop_fact_scope(mark, rollback=False)
  assert el.facts == {1: 2, 7: 8}
  assert el.nonneg == {10, 77}
  assert el._fact_depth == 0


def test_reduce_values_fast_path_known_associative_combiners():
  from parakeet import prims
  from parakeet.lib.core import _fast_associative_combiner
  from parakeet.ndtypes import Bool, Float32, Int64, WeakInt

  assert _fast_associative_combiner(prims.UFUNCS["add"], WeakInt, Float32) == (Float32, True, "add")
  assert _fast_associative_combiner(prims.UFUNCS["add"], Bool, Bool) == (Bool, True, "or")
  assert _fast_associative_combiner(prims.UFUNCS["mul"], Float32, Float32) == (Float32, True, "mul")
  assert _fast_associative_combiner(prims.UFUNCS["max"], Float32, Float32) == (Float32, True, "max")
  assert _fast_associative_combiner(prims.UFUNCS["min"], Int64, Int64) == (Int64, True, "min")
  assert _fast_associative_combiner(prims.UFUNCS["bitand"], Int64, Int64) == (Int64, True, "bitand")
  assert _fast_associative_combiner(prims.UFUNCS["bitor"], Int64, Int64) == (Int64, True, "bitor")
  assert _fast_associative_combiner(prims.UFUNCS["bitxor"], Int64, Int64) == (Int64, True, "bitxor")
  assert _fast_associative_combiner(prims.UFUNCS["logaddexp"], Float32, Float32) == (Float32, True, "structured")
  assert _fast_associative_combiner(prims.UFUNCS["sub"], Float32, Float32) is None


def test_lazy_specialization_operators_and_wide_pk_entry_pragma():
  @par.jit
  def fused_sum(x):
    return np.sum(x * 2.0 + 1.0)

  x = np.arange(8, dtype=np.float32)
  spec = fused_sum.specialize(x)
  # Operators IR is not formatted eagerly during compilation
  assert spec.elaborated.operators is None
  ops_text = spec.operators
  assert "reduce " in ops_text and "fold(add" in ops_text
  # Cached after first access
  assert spec.elaborated.operators is ops_text
  assert spec.elaborated._operators_thunk is None

  # Wide outlined forward NanoGPT has no direct CPU inner loops in parakeet_entry
  rng = np.random.default_rng(13)
  tokens = rng.integers(0, 32, size=(2, 8), dtype=np.int64)
  targets = rng.integers(0, 32, size=(2, 8), dtype=np.int64)
  mask = np.tril(np.ones((8, 8), dtype=np.bool_))
  p6 = init_params(32, 8, 16, 6, rng)
  spec6 = par.jit(loss).specialize(p6, tokens, targets, mask)
  assert len(spec6.function.subfunctions) >= 1
  assert len(spec6.function.params) > 48
  assert "#pragma clang optimize off" in spec6.source
  # Ensure pragma wraps only parakeet_entry (after all parakeet_sub_* definitions)
  assert spec6.source.index("parakeet_sub_0(") < spec6.source.index("#pragma clang optimize off")
  assert spec6.source.index("#pragma clang optimize off") < spec6.source.index(
    "PARAKEET_EXPORT int32_t parakeet_entry("
  )


def test_outlining_rejects_non_ssa_outer_var_reassignment():
  """_slice_live_io must reject slices that reassign an outer variable defined before start."""
  from parakeet.ndtypes import Int64
  from parakeet.syntax import ir, ops
  from parakeet.transforms.outline import _slice_live_io

  fn_scope = ir.Scope("function")
  x = ir.Var("x", Int64)
  y = ir.Var("y", Int64)
  body = [
    ir.Assign(x, ir.Const(10, Int64)),
    # Slice [1:3] reads outer x and reassigns x (non-SSA)
    ir.Assign(x, ops.iadd(x, ir.Const(1, Int64))),
    ir.Assign(y, ops.imul(x, ir.Const(2, Int64))),
  ]
  fn = ir.Function("non_ssa", [], body, [y], fn_scope)
  assert _slice_live_io(fn, 1, 3, set()) is None

  # Reassignment of a function parameter inside a slice must also be rejected
  p = ir.Var("p", Int64)
  z = ir.Var("z", Int64)
  fn2 = ir.Function(
    "non_ssa_param",
    [p],
    [ir.Assign(p, ops.iadd(p, ir.Const(1, Int64))), ir.Assign(z, p)],
    [z],
    ir.Scope("function"),
  )
  assert _slice_live_io(fn2, 0, 2, set()) is None


def test_outlining_reparents_all_nested_scopes_and_releases_escaping_on_error():
  """Outlining must recursively re-parent nested scopes (If, ForRange, IndexExpand, IndexReduce.home),
  and HostEmitter must release locally allocated escaping BufType results on parakeet_fail_sub_*."""
  from parakeet.backends.c import HostEmitter
  from parakeet.ndtypes import Bool, BufType, Float32, Int64
  from parakeet.syntax import ir, ops
  from parakeet.transforms.outline import outline_repeated_blocks

  fn_scope = ir.Scope("function")
  n = ir.Var("n", Int64)
  flag = ir.Var("flag", Bool)
  x_buf = ir.Var("x", BufType(Float32))
  x_off = ir.Var("x_off", Int64)
  body: list[ir.Stmt] = []
  last_buf = x_buf

  # Build 4 identical repeated blocks (>=25 stmts each, total >= 100 >= 80) containing nested If -> ForRange,
  # IndexMap -> IndexReduce (testing home + nested scope), and IndexExpand (count_scope + emit_scope)
  for rep in range(4):
    out_buf = ir.Var(f"out_{rep}", BufType(Float32))
    tmp_buf = ir.Var(f"tmp_{rep}", BufType(Float32))
    fn_scope.owned.extend([out_buf, tmp_buf])
    body.append(ir.Alloc(tmp_buf, n, False))
    body.append(ir.Alloc(out_buf, n, False))
    # Pad with pure scalar assigns so each block >= 24 stmts
    acc_v = ir.Var(f"c_{rep}_0", Int64)
    body.append(ir.Assign(acc_v, ops.iadd(n, ir.Const(0, Int64))))
    for k in range(1, 20):
      nxt_v = ir.Var(f"c_{rep}_{k}", Int64)
      body.append(ir.Assign(nxt_v, ops.iadd(acc_v, ir.Const(0, Int64))))
      acc_v = nxt_v

    # Nested If -> ForRange (parent is fn_scope!)
    for_sc = ir.Scope("loop", fn_scope)
    fi = ir.Var(f"fi_{rep}", Int64)
    body.append(
      ir.If(
        flag,
        [
          ir.ForRange(
            fi, ir.Const(0, Int64), n, ir.Const(1, Int64), [ir.Store(tmp_buf, fi, ir.Load(last_buf, fi))], for_sc
          )
        ],
        [
          ir.ForRange(
            ir.Var(f"fj_{rep}", Int64),
            ir.Const(0, Int64),
            n,
            ir.Const(1, Int64),
            [ir.Store(tmp_buf, ir.Const(0, Int64), ir.Const(0.0, Float32))],
            ir.Scope("loop", fn_scope),
          )
        ],
      )
    )

    # IndexMap -> nested IndexReduce (checks both nested scope parent AND red.home)
    map_sc = ir.Scope("loop", fn_scope)
    mi = ir.Var(f"mi_{rep}", Int64)
    ri = ir.Var(f"ri_{rep}", Int64)
    r_res = ir.Var(f"rres_{rep}", Float32)
    r_a, r_b = ir.Var(f"ra_{rep}", Float32), ir.Var(f"rb_{rep}", Float32)
    red_sc = ir.Scope("loop", map_sc)
    red = ir.IndexReduce(
      (n,),
      (ri,),
      [],
      [
        ir.Fold(
          r_res,
          ir.Load(tmp_buf, ri),
          r_a,
          r_b,
          [],
          ops.prim("add", (r_a, r_b), Float32),
          ir.Const(0.0, Float32),
          "add",
          None,
        )
      ],
      red_sc,
      map_sc,
    )
    body.append(ir.IndexMap((n,), (mi,), [red, ir.Store(out_buf, mi, r_res), ir.ReleaseScope(map_sc)], map_sc))

    # IndexExpand with count_scope and emit_scope (both parented at fn_scope!)
    ex_i = ir.Var(f"exi_{rep}", Int64)
    ex_e = ir.Var(f"exe_{rep}", Int64)
    ex_off = ir.Var(f"exoff_{rep}", BufType(Int64))
    ex_val = ir.Var(f"exval_{rep}", BufType(Float32))
    ex_tot = ir.Var(f"extot_{rep}", Int64)
    fn_scope.owned.extend([ex_off, ex_val])
    ex_c_sc = ir.Scope("loop", fn_scope)
    ex_e_sc = ir.Scope("loop", fn_scope)
    body.append(
      ir.IndexExpand(
        n,
        ex_i,
        [],
        ir.Const(1, Int64),
        ex_e,
        [],
        [(ex_val, ir.Load(out_buf, ex_e))],
        ex_off,
        ex_tot,
        ex_c_sc,
        ex_e_sc,
      )
    )
    last_buf = out_buf

  fn = ir.Function(
    "nested_scopes",
    [ir.ArrayParam(x_buf, x_off, (n,), None), flag],
    body,
    [ir.ArrayResult(last_buf, ir.Const(0, Int64), (n,), (ir.Const(1, Int64),), Float32)],
    fn_scope,
  )

  assert outline_repeated_blocks(fn) is True
  assert len(fn.subfunctions) == 1
  sub = fn.subfunctions[0]

  # Collect ALL scopes inside sub.body and verify none point to fn_scope (or any outer scope)
  outer_scopes = {id(fn.scope)}
  for st in ir.walk_stmts(fn.body):
    for attr in ("scope", "count_scope", "emit_scope", "home"):
      sc = getattr(st, attr, None)
      if isinstance(sc, ir.Scope):
        outer_scopes.add(id(sc))

  checked_scopes = 0
  for st in ir.walk_stmts(sub.body):
    for attr in ("scope", "count_scope", "emit_scope", "home"):
      sc = getattr(st, attr, None)
      if isinstance(sc, ir.Scope):
        checked_scopes += 1
        cur = sc
        while cur is not None:
          assert id(cur) not in outer_scopes, f"cloned {attr} still points to outer scope!"
          if cur.parent is None:
            assert cur is sub.scope
            assert cur.depth == 0
          else:
            assert cur.depth == cur.parent.depth + 1
          cur = cur.parent
  assert checked_scopes >= 5

  # Verify HostEmitter releases locally allocated escaping BufType results on parakeet_fail_sub_0 error path
  sub_escaping_bufs = [r for r in sub.results if isinstance(r, ir.Var) and isinstance(r.type, BufType)]
  assert len(sub_escaping_bufs) >= 1
  # Build a minimal lowered-IR subfunction for HostEmitter to emit C for
  lo_fn_sc = ir.Scope("function")
  lo_sub_sc = ir.Scope("function")
  p_in = ir.Var("pin", BufType(Float32))
  p_n = ir.Var("pn", Int64)
  r_esc = ir.Var("resc", BufType(Float32))
  r_loc = ir.Var("rloc", BufType(Float32))
  lo_sub_sc.owned.append(r_loc)
  lo_sub = ir.Function(
    "sub_0",
    [p_in, p_n],
    [
      ir.Alloc(r_esc, p_n, False),
      ir.Alloc(r_loc, p_n, False),
      ir.Check(ops.cmp("gt", p_n, ir.Const(0, Int64)), ir.ErrorInfo("ValueError", "bad n"), ()),
    ],
    [r_esc, p_in],  # r_esc is locally allocated (MUST release on error); p_in is a param (MUST NOT release!)
    lo_sub_sc,
  )
  caller_out = ir.Var("cout", BufType(Float32))
  caller_passthru = ir.Var("cpass", BufType(Float32))
  lo_fn_sc.owned.append(caller_out)
  lo_in = ir.Var("xin", BufType(Float32))
  lo_off = ir.Var("xoff", Int64)
  lo_n = ir.Var("xn", Int64)
  lo_fn = ir.Function(
    "caller",
    [ir.ArrayParam(lo_in, lo_off, (lo_n,), None)],
    [ir.CallSub(0, (lo_in, lo_n), (caller_out, caller_passthru))],
    [ir.ArrayResult(caller_out, ir.Const(0, Int64), (lo_n,), (ir.Const(1, Int64),), Float32)],
    lo_fn_sc,
    subfunctions=[lo_sub],
  )
  c_src = HostEmitter(lo_fn).module()
  fail_block = c_src.split("parakeet_fail_sub_0:")[1].split("}")[0]
  assert f"parakeet_release(&{r_esc.name});" in fail_block, fail_block
  assert f"parakeet_release(&{r_loc.name});" in fail_block, fail_block
  assert f"parakeet_release(&{p_in.name});" not in fail_block, fail_block


def test_index_tile_cloning_and_outlining_canonical_key():
  """Cloner and outlining canonicalization must preserve IndexTile.monoidal_tile plans."""
  from parakeet.ndtypes import BufType, Float32, Int64
  from parakeet.syntax import clone, ir, ops
  from parakeet.transforms.outline import _canonical_slice

  def _make_tile(kind: str):
    b_dim = ir.Var("b", Int64)
    m_dim = ir.Var("m", Int64)
    k_dim = ir.Var("k", Int64)
    o0, o1 = ir.Var("o0", Int64), ir.Var("o1", Int64)
    e0, e1 = ir.Var("e0", Int64), ir.Var("e1", Int64)
    q_buf = ir.Var("q", BufType(Float32))
    out_buf = ir.Var("out", BufType(Float32))
    qi, qk = ir.Var("qi", Int64), ir.Var("qk", Int64)
    st_q = ir.TileStage(
      ir.Var("st_q", BufType(Float32)),
      (m_dim, k_dim),
      (qi, qk),
      [],
      ir.Load(q_buf, ops.iadd(ops.imul(qi, k_dim), qk)),
      ir.Scope("stage"),
    )
    mp = ir.MonoidalTilePlan(
      kind=kind,
      elt=Float32,
      batch_shape=(b_dim,),
      batch_index=(o0,),
      m_dim=m_dim,
      n_dim=m_dim,
      k_dim=k_dim,
      stages={"q": st_q},
      out_bufs={"dq": out_buf},
    )
    tile = ir.IndexTile(
      shape=(b_dim, m_dim),
      tile_shape=(ir.Const(1, Int64), None),
      origin=(o0, o1),
      extent=(e0, e1),
      stages=[],
      body=[],
      scope=ir.Scope("loop"),
      level="shared",
      parallel=True,
      monoidal_tile=mp,
    )
    defs = {v.uid for v in ir.stmt_defs(tile)}
    return tile, defs, b_dim, q_buf, out_buf

  t1, defs1, b1, q1, out1 = _make_tile("flash_monoid_bwd")
  t2, defs2, _, _, _ = _make_tile("flash_monoid_bwd")
  t3, defs3, _, _, _ = _make_tile("cce_bwd")

  k1, _ = _canonical_slice([t1], defs1, [], [])
  k2, _ = _canonical_slice([t2], defs2, [], [])
  k3, _ = _canonical_slice([t3], defs3, [], [])
  assert k1 == k2
  assert k1 != k3

  # Verify Cloner preserves monoidal_tile and substitutes outer vars inside it
  b_new = ir.Var("b_new", Int64)
  q_new = ir.Var("q_new", BufType(Float32))
  out_new = ir.Var("out_new", BufType(Float32))
  cl = clone.Cloner({b1.uid: b_new, q1.uid: q_new, out1.uid: out_new})
  cloned = cl.block([t1])[0]
  assert isinstance(cloned, ir.IndexTile)
  assert cloned.monoidal_tile is not None
  assert cloned.monoidal_tile.kind == "flash_monoid_bwd"
  assert cloned.monoidal_tile.batch_shape == (b_new,)
  assert cloned.monoidal_tile.batch_index[0] is cloned.origin[0]
  assert cloned.monoidal_tile.out_bufs["dq"] is out_new
  assert isinstance(cloned.monoidal_tile.stages["q"].value, ir.Load)
  assert cloned.monoidal_tile.stages["q"].value.buf is q_new


def test_nanogpt_outlining_preserves_flash_attention_and_fusion_on_cuda():
  """Outlining repeated Transformer layers must preserve FlashAttention (fwd & bwd),
  surrounding fusion, and O(1) compile scaling across depth L (#245)."""
  import inspect
  import time
  from collections import Counter

  from benchmarks.nanogpt_bench import DEFAULT_CONFIGS, GPTConfig, init_gpt, loss_batched
  from parakeet.frontend import signature as sig
  from parakeet.frontend.elab import Elaborator, ElabState, Options, Restart
  from parakeet.syntax import ir
  from parakeet.target import MatrixUnit, TargetProfile
  from parakeet.transforms import pipeline

  a100 = TargetProfile(
    kind="cuda",
    name="A100",
    num_compute_units=108,
    vector_width=32,
    shared_mem_bytes=164 * 1024,
    max_threads_per_block=1024,
    unified_memory=False,
    supports_float64=True,
    compute_capability=(8, 0),
    matrix_unit=MatrixUnit("wmma", 16, 16, 8, ("float32", "float16", "bfloat16"), ("float32",)),
    prefer_interchange=False,
    tensor_cores=True,
  )
  vg = par.value_and_grad(loss_batched)

  def _vg_wrap(m, tok, tgt, mask, nh):
    return vg(m, tok, tgt, mask, nh)

  def _compile_cuda_ir(cfg: GPTConfig, skip: tuple[str, ...] = ()):
    model = init_gpt(cfg, seed=0)
    rng = np.random.default_rng(0)
    tokens = rng.integers(0, cfg.vocab, size=(cfg.batch, cfg.context), dtype=np.int64)
    targets = rng.integers(0, cfg.vocab, size=(cfg.batch, cfg.context), dtype=np.int64)
    causal = np.tril(np.ones((cfg.context, cfg.context), dtype=np.bool_))
    args = (model, tokens, targets, causal, cfg.heads)
    opts = Options(bounds_check=True, parallel=True, fusion=True, tiling=True, blas=False, target=a100, skip=skip)

    t0 = time.perf_counter()
    bound = inspect.signature(_vg_wrap).bind(*args)
    bound.apply_defaults()
    names = tuple(bound.arguments)
    values = list(bound.arguments.values())
    leaves: list = []
    fixups: list = []
    arg_keys = tuple(sig.classify(v, leaves, fixups) for v in values)
    fn_key = sig.classify(_vg_wrap, leaves, fixups)
    cell_keys = fn_key[3] if isinstance(fn_key[3], tuple) else ()
    leaf_shapes = {i: lv.shape for i, lv in enumerate(leaves) if isinstance(lv, np.ndarray)}
    state = ElabState()
    while True:
      static = frozenset(state.static_leaves)
      if not static:
        ak2, ck2 = arg_keys, cell_keys
      else:
        pos = [0]
        ak2 = tuple(sig.with_static_leaves(k, leaves, static, pos) for k in arg_keys)
        ck2 = tuple((n, sig.with_static_leaves(k, leaves, static, pos)) for n, k in cell_keys)
      try:
        el = Elaborator(_vg_wrap, (names, ak2, ck2), state, opts, leaf_shapes=leaf_shapes).run()
        break
      except Restart:
        state.restarts += 1
    fn = el.function
    pipeline.run(fn, opts)
    elapsed = time.perf_counter() - t0

    def _walk(f: ir.Function, mult: int = 1) -> tuple[int, Counter[str]]:
      parloops = 0
      monoids: Counter[str] = Counter()
      calls: Counter[int] = Counter()
      for s in ir.walk_stmts(f.body):
        if isinstance(s, ir.ParLoop):
          parloops += mult
          if s.monoidal_tile is not None:
            monoids[s.monoidal_tile.kind] += mult
        elif isinstance(s, ir.CallSub):
          calls[s.sub_idx] += mult
      for idx, cnt in calls.items():
        p2, m2 = _walk(fn.subfunctions[idx], cnt)
        parloops += p2
        monoids.update(m2)
      return parloops, monoids

    dyn_parloops, monoids = _walk(fn)
    total_calls = sum(1 for s in ir.walk_stmts(fn.body) if isinstance(s, ir.CallSub))
    return fn, dyn_parloops, dict(monoids), total_calls, elapsed

  cfg4 = DEFAULT_CONFIGS["medium"]
  _, ref_parloops, ref_monoids, _, _ = _compile_cuda_ir(cfg4, skip=("block outlining",))
  fn4, out_parloops, out_monoids, calls4, _ = _compile_cuda_ir(cfg4, skip=())

  assert len(fn4.subfunctions) >= 2
  assert calls4 >= 4
  assert out_monoids == ref_monoids
  assert out_monoids["flash_monoid"] == 4
  assert out_monoids["flash_monoid_bwd"] == 4
  # Forward logits are materialized in nanoGPT, so fuse_cce_bwd reuses them instead of recomputing cce_bwd.
  assert out_monoids.get("cce_bwd", 0) == 0
  # Dynamic ParLoop count with outlining ON must stay within 5% of un-outlined (no +42 explosion)
  assert out_parloops <= int(ref_parloops * 1.05), f"out={out_parloops} vs ref={ref_parloops}"

  # O(1) subfunction count and fast compile time at L=12 with full 12x FlashAttention fwd + bwd
  cfg12 = GPTConfig("med_B32_T128_C256_L12", batch=32, context=128, width=256, heads=4, layers=12)
  fn12, _, monoids12, calls12, elapsed12 = _compile_cuda_ir(cfg12, skip=())
  assert len(fn12.subfunctions) == len(fn4.subfunctions)
  assert calls12 >= 20
  assert monoids12["flash_monoid"] == 12
  assert monoids12["flash_monoid_bwd"] == 12
  assert monoids12.get("cce_bwd", 0) == 0
  assert elapsed12 < 20.0, f"L=12 elab+pipeline took {elapsed12:.2f}s (expected fast O(1) scaling)"


def test_nanogpt_outlining_cuda_sim_parity_and_monoid_tiles(tmp_path):
  """End-to-end CUDA simulator execution of outlined nanoGPT L=4 value_and_grad
  matches un-outlined loss and all parameter gradients while preserving all FlashAttention tiles (#245)."""
  import os
  import subprocess
  import sys

  import pytest

  if sys.platform == "win32":
    pytest.skip("CUDA simulator requires POSIX C++ toolchain")

  code = """
from collections import Counter
import numpy as np
import parakeet as par
from benchmarks.nanogpt_bench import GPTConfig, init_gpt, loss_batched
from parakeet.syntax import ir

par.config.device_fallback = "error"
par.config.device_threshold = 1
par.config.tensor_cores = True
par.config.blas = False

cfg = GPTConfig("sim_L4", batch=2, context=16, width=32, heads=2, layers=4, vocab=17)
model = init_gpt(cfg, seed=19)
rng = np.random.default_rng(19)
tokens = rng.integers(0, cfg.vocab, size=(cfg.batch, cfg.context), dtype=np.int64)
targets = rng.integers(0, cfg.vocab, size=(cfg.batch, cfg.context), dtype=np.int64)
causal = np.tril(np.ones((cfg.context, cfg.context), dtype=np.bool_))

vg = par.value_and_grad(loss_batched)

@par.jit(backend="cuda")
def run_out(m, tok, tgt, mask, nh):
  return vg(m, tok, tgt, mask, nh)

@par.jit(backend="cuda")
def run_ref(m, tok, tgt, mask, nh):
  return vg(m, tok, tgt, mask, nh)

v_out, g_out = run_out(model, tokens, targets, causal, cfg.heads)
with par.options(skip_transforms=("block outlining",)):
  v_ref, g_ref = run_ref(model, tokens, targets, causal, cfg.heads)

def stats(spec):
  fn = spec.function
  def walk(f, mult=1):
    p = 0
    mc = Counter()
    calls = Counter()
    for s in ir.walk_stmts(f.body):
      if isinstance(s, ir.ParLoop):
        p += mult
        if s.monoidal_tile is not None:
          mc[s.monoidal_tile.kind] += mult
      elif isinstance(s, ir.CallSub):
        calls[s.sub_idx] += mult
    for idx, c in calls.items():
      p2, m2 = walk(fn.subfunctions[idx], c)
      p += p2
      mc.update(m2)
    return p, mc
  p, mc = walk(fn)
  return p, dict(mc), len(fn.subfunctions)

p_out, m_out, n_sub = stats(run_out.specializations[0])
p_ref, m_ref, _ = stats(run_ref.specializations[0])
assert n_sub >= 2, n_sub
assert m_out == m_ref, (m_out, m_ref)
assert m_out["flash_monoid"] == 4 and m_out["flash_monoid_bwd"] == 4 and m_out.get("cce_bwd", 0) == 0
assert p_out <= int(p_ref * 1.05), (p_out, p_ref)

np.testing.assert_allclose(np.asarray(v_out), np.asarray(v_ref), rtol=1e-4, atol=1e-4)
for attr in ("wte", "wpe", "head"):
  np.testing.assert_allclose(np.asarray(getattr(g_out, attr)), np.asarray(getattr(g_ref, attr)), rtol=1e-3, atol=1e-4)
for attr in ("gain", "bias"):
  np.testing.assert_allclose(np.asarray(getattr(g_out.ln_f, attr)), np.asarray(getattr(g_ref.ln_f, attr)), rtol=1e-3, atol=1e-4)
for li in range(cfg.layers):
  bo, br = g_out.blocks[li], g_ref.blocks[li]
  for attr in ("wq", "wk", "wv", "wo", "w1", "b1", "w2", "b2"):
    np.testing.assert_allclose(np.asarray(getattr(bo, attr)), np.asarray(getattr(br, attr)), rtol=1e-3, atol=1e-4)
  for ln in ("ln1", "ln2"):
    for attr in ("gain", "bias"):
      np.testing.assert_allclose(
        np.asarray(getattr(getattr(bo, ln), attr)), np.asarray(getattr(getattr(br, ln), attr)), rtol=1e-3, atol=1e-4
      )
print("OUTLINE_CUDA_SIM_OK")
"""
  script = tmp_path / "test_outline_cuda_sim.py"
  script.write_text(code)
  env = os.environ.copy()
  env.setdefault("PARAKEET_CUDA_SIMULATE", "1")
  proc = subprocess.run(
    [sys.executable, str(script)], env=env, capture_output=True, text=True, timeout=300, check=False
  )
  assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
  assert "OUTLINE_CUDA_SIM_OK" in proc.stdout
