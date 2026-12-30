"""Tests for transparent par.RecordArray SoA container, recursive nested distribution,
unified LiveFields dead-field elimination, zero-copy device-resident call-graph
percolation (CPU & CUDA simulator), and selective alias-safe AoS writeback (#762 Phase 2A)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pytest

import parakeet as par
from parakeet.backends.device import DeviceArray
from parakeet.frontend.signature import _DeferredCopy


@dataclass(frozen=True)
class Point:
  x: object
  y: object


@dataclass(frozen=True)
class Edge:
  src: object
  dst: object
  w: object


@par.record
class Particle:
  def __init__(self, mass, vx, vy, tag):
    self.mass = mass
    self.vx = vx
    self.vy = vy
    self.tag = tag


class PairNT(NamedTuple):
  a: object
  b: object


class PlainVec:
  def __init__(self, u, v):
    self.u = u
    self.v = v


# ---------------------------------------------------------------------------
# 1. Runtime RecordArray SoA container & recursive nested record distribution
# ---------------------------------------------------------------------------


def test_record_array_nested_soa_and_python_semantics():
  edges_py = [
    Edge(Point(1.0, 2.0), Point(4.0, 6.0), 0.5),
    Edge(Point(-1.0, 0.0), Point(2.0, 4.0), 1.5),
    Edge(Point(0.0, 3.0), Point(3.0, 7.0), 2.0),
    Edge(Point(2.0, 1.0), Point(5.0, 5.0), 3.0),
  ]
  edges = par.RecordArray.from_records(edges_py)
  assert isinstance(edges, par.RecordArray)
  assert edges.cls is Edge
  assert edges.shape == (4,) and edges.ndim == 1 and edges.size == 4 and len(edges) == 4

  # Recursive distribution: Edge.src and Edge.dst are themselves contiguous SoA RecordArrays!
  assert isinstance(edges.src, par.RecordArray) and edges.src.cls is Point
  assert isinstance(edges.dst, par.RecordArray) and edges.dst.cls is Point
  assert isinstance(edges.src.x, np.ndarray) and edges.src.x.flags.c_contiguous
  assert isinstance(edges.w, np.ndarray) and edges.w.flags.c_contiguous
  assert edges["src"] is edges.src
  assert edges.src["x"] is edges.src.x
  np.testing.assert_allclose(edges.src.x, [1.0, -1.0, 0.0, 2.0])
  np.testing.assert_allclose(edges.dst.y, [6.0, 4.0, 7.0, 5.0])
  np.testing.assert_allclose(edges.w, [0.5, 1.5, 2.0, 3.0])

  # Lazy scalar element construction reading only index i
  e1 = edges[1]
  assert isinstance(e1, Edge) and isinstance(e1.src, Point) and isinstance(e1.dst, Point)
  assert e1.src.x == -1.0 and e1.src.y == 0.0 and e1.dst.x == 2.0 and e1.dst.y == 4.0 and e1.w == 1.5

  # Zero-copy slice returns RecordArray sharing underlying leaf memory
  sub = edges[1:3]
  assert isinstance(sub, par.RecordArray) and sub.shape == (2,)
  assert np.shares_memory(sub.w, edges.w)
  assert np.shares_memory(sub.src.x, edges.src.x)
  assert [e.w for e in sub] == [1.5, 2.0]

  # Lazy np.asarray() materialization into nested structured NumPy AoS array
  aos = np.asarray(edges)
  assert isinstance(aos, np.ndarray) and aos.dtype.names == ("src", "dst", "w")
  assert aos["src"].dtype.names == ("x", "y")
  np.testing.assert_allclose(aos["src"]["x"], [1.0, -1.0, 0.0, 2.0])
  np.testing.assert_allclose(aos["w"], [0.5, 1.5, 2.0, 3.0])

  # Round-trip from_structured -> RecordArray
  rt = par.RecordArray.from_structured(aos, Edge)
  assert isinstance(rt, par.RecordArray) and rt.shape == (4,)
  assert isinstance(rt.src, par.RecordArray)
  np.testing.assert_allclose(rt.dst.x, edges.dst.x)
  np.testing.assert_allclose(rt.w, edges.w)


def test_record_array_supports_par_record_namedtuple_and_plain_class():
  parts = par.RecordArray.from_records([Particle(1.0, 2.0, 3.0, np.int64(10)), Particle(2.0, -1.0, 4.0, np.int64(20))])
  assert isinstance(parts[0], Particle) and parts[0].mass == 1.0 and parts[1].tag == 20

  pairs = par.RecordArray.from_records([PairNT(1.0, 2.0), PairNT(3.0, 4.0)])
  assert isinstance(pairs[1], PairNT) and pairs[1] == PairNT(3.0, 4.0)

  vecs = par.RecordArray.from_records([PlainVec(1.0, 5.0), PlainVec(2.0, 6.0)])
  assert isinstance(vecs[0], PlainVec) and vecs[0].u == 1.0 and vecs[0].v == 5.0

  @par.jit
  def kinetic_energy(ps):
    total = 0.0
    for p in ps:
      total += 0.5 * p.mass * (p.vx * p.vx + p.vy * p.vy)
    return total

  ke = kinetic_energy(parts)
  ref = 0.5 * 1.0 * (4.0 + 9.0) + 0.5 * 2.0 * (1.0 + 16.0)
  np.testing.assert_allclose(ke, ref)


# ---------------------------------------------------------------------------
# 2. Unified LiveFields dead-field elimination (RecordArray + external AoS)
# ---------------------------------------------------------------------------


def test_dead_field_elimination_in_ir_and_external_aos_deinterleave(monkeypatch):
  # Part A: RecordArray dead-field elimination in IR
  n = 32
  edges = par.RecordArray(
    Edge,
    src=par.RecordArray(Point, x=np.arange(n, dtype=np.float64), y=np.ones(n, dtype=np.float64)),
    dst=par.RecordArray(Point, x=np.full(n, 2.0), y=np.full(n, 3.0)),
    w=np.linspace(1.0, 4.0, n, dtype=np.float64),
  )

  @par.jit
  def sum_weights_only(es):
    total = 0.0
    for e in es:
      total += e.w
    return total

  spec = sum_weights_only.specialize(edges)
  # 5 leaf buffer params: src.x (0), src.y (1), dst.x (2), dst.y (3), w (4)
  assert spec.live_fields.live_buf_params == frozenset({4})
  assert spec.live_fields.dead_buf_params == frozenset({0, 1, 2, 3})
  # Dead fields are NEVER loaded in compiled IR!
  for dead_idx in (0, 1, 2, 3):
    dead_name = spec.function.params[dead_idx].buf.name
    assert f"{dead_name}[" not in spec.ir
  np.testing.assert_allclose(sum_weights_only(edges), np.sum(edges.w))

  # Part B: External unaligned NumPy structured AoS array skips copying/deinterleaving dead fields!
  unaligned_dt = np.dtype(
    [("dead_vec", np.float64, (4,)), ("charge", np.float64), ("dead_flag", np.uint8)],
    align=False,
  )
  atoms = np.zeros(64, dtype=unaligned_dt)
  atoms["dead_vec"] = np.arange(256, dtype=np.float64).reshape(64, 4)
  atoms["charge"] = np.linspace(-2.0, 3.0, 64, dtype=np.float64)
  atoms["dead_flag"] = np.uint8(7)

  @par.jit
  def sum_charge_aos(a):
    s = 0.0
    for i in range(len(a)):
      s += a["charge"][i]
    return s

  # Track every _DeferredCopy.materialize call!
  materialized_shapes: list[tuple[tuple[int, ...], np.dtype]] = []
  orig_mat = _DeferredCopy.materialize

  def spy_mat(self):
    materialized_shapes.append((self.shape, self.dtype))
    return orig_mat(self)

  monkeypatch.setattr(_DeferredCopy, "materialize", spy_mat)
  got = sum_charge_aos(atoms)
  np.testing.assert_allclose(got, np.sum(atoms["charge"]), rtol=1e-12)

  # ONLY `charge` (shape (64,), float64) was materialized; `dead_vec` (64, 4) and `dead_flag` (uint8) were skipped!
  assert materialized_shapes == [((64,), np.dtype(np.float64))]
  aos_spec = sum_charge_aos.specialize(atoms)
  assert aos_spec.live_fields.live_buf_params == frozenset({1})
  assert aos_spec.live_fields.dead_buf_params == frozenset({0, 2})
  assert 0 in aos_spec.live_fields.shape_only_params  # len(a) uses field 0's shape without loading its buffer!


# ---------------------------------------------------------------------------
# 3. Zero-copy g(f(xs)) call-graph percolation on CPU & CUDA simulator
# ---------------------------------------------------------------------------


def test_zero_copy_call_graph_percolation_cpu():
  n = 16
  edges = par.RecordArray(
    Edge,
    src=par.RecordArray(Point, x=np.arange(n, dtype=np.float32), y=np.arange(n, dtype=np.float32) * 2.0),
    dst=par.RecordArray(Point, x=np.arange(n, dtype=np.float32) + 1.0, y=np.arange(n, dtype=np.float32) + 3.0),
    w=np.ones(n, dtype=np.float32),
  )

  @par.jit
  def scale_edges(es, alpha):
    return par.RecordArray(
      Edge,
      src=par.RecordArray(Point, x=es.src.x, y=es.src.y),
      dst=par.RecordArray(Point, x=es.dst.x, y=es.dst.y),
      w=es.w * alpha,
    )

  @par.jit
  def weighted_dx_sum(es):
    return np.sum((es.dst.x - es.src.x) * es.w)

  mid = scale_edges(edges, np.float32(3.0))
  assert isinstance(mid, par.RecordArray) and mid.cls is Edge
  assert isinstance(mid.src, par.RecordArray) and mid.src.cls is Point
  # Unchanged fields pass straight through zero-copy!
  assert mid.src.x is edges.src.x
  assert mid.dst.x is edges.dst.x

  # Run g(f(xs)) twice to also verify MRU fast-path cache hit for RecordArray!
  out1 = weighted_dx_sum(mid)
  out2 = weighted_dx_sum(scale_edges(edges, np.float32(3.0)))
  ref = float(np.sum((edges.dst.x - edges.src.x) * (edges.w * np.float32(3.0))))
  np.testing.assert_allclose(out1, ref, rtol=1e-5)
  np.testing.assert_allclose(out2, ref, rtol=1e-5)
  assert weighted_dx_sum._mru is not None


@pytest.mark.skipif(os.name != "posix", reason="CUDA simulator requires POSIX")
def test_zero_copy_device_resident_percolation_cuda_simulator(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  n = 32
  pts_host = par.RecordArray(
    Point,
    x=np.linspace(0.0, 1.0, n, dtype=np.float32),
    y=np.linspace(1.0, 2.0, n, dtype=np.float32),
  )

  with par.options(backend="cuda"):
    pts_dev = par.to_device(pts_host, backend="cuda")
    assert isinstance(pts_dev, par.RecordArray)
    assert isinstance(pts_dev.x, DeviceArray) and isinstance(pts_dev.y, DeviceArray)
    assert pts_dev.on_device is True and pts_dev.device == "cuda"

    @par.jit(backend="cuda")
    def step_f(ps):
      return par.RecordArray(Point, x=ps.x * np.float32(2.0), y=ps.y + np.float32(1.0))

    @par.jit(backend="cuda")
    def step_g(ps):
      return par.RecordArray(Point, x=ps.x + ps.y, y=ps.y * np.float32(0.5))

    # Warm up compilation
    _ = step_g(step_f(pts_dev))

    # Measure device uploads/downloads during warm g(f(pts_dev)): ZERO host transfers!
    dev = pts_dev.x._device
    up0, dn0 = dev.uploads, dev.downloads
    mid = step_f(pts_dev)
    out = step_g(mid)
    up1, dn1 = dev.uploads, dev.downloads

    assert isinstance(mid, par.RecordArray) and mid.on_device is True
    assert isinstance(out, par.RecordArray) and out.on_device is True
    assert isinstance(out.x, DeviceArray) and isinstance(out.y, DeviceArray)
    assert up1 == up0, f"expected 0 H2D uploads in g(f(xs)), got {up1 - up0}"
    assert dn1 == dn0, f"expected 0 D2H downloads in g(f(xs)), got {dn1 - dn0}"

    out_host = par.to_host(out)
    assert isinstance(out_host, par.RecordArray) and isinstance(out_host.x, np.ndarray)
    np.testing.assert_allclose(out_host.x, pts_host.x * 2.0 + (pts_host.y + 1.0), rtol=1e-5)
    np.testing.assert_allclose(out_host.y, (pts_host.y + 1.0) * 0.5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 4. Mutable AoS selective writeback & aliasing parity
# ---------------------------------------------------------------------------


def test_selective_writeback_and_aliasing_parity_on_unaligned_aos(monkeypatch):
  # Struct size = 16 + 8 + 8 + 1 = 33 bytes (not divisible by 8!), so all three
  # 8-byte fields (`dead_pad`, `id`, `val`) have unaligned stride 33 % 8 != 0.
  packed_dt = np.dtype(
    [("dead_pad", np.float64, (2,)), ("id", np.int64), ("val", np.float64), ("tag", np.uint8)],
    align=False,
  )
  recs = np.zeros(8, dtype=packed_dt)
  recs["dead_pad"] = np.arange(16, dtype=np.float64).reshape(8, 2)
  recs["id"] = np.arange(8, dtype=np.int64)
  recs["val"] = np.arange(8, dtype=np.float64)

  @par.jit
  def scale_even_vals(r):
    for i in range(len(r)):
      if r["id"][i] % 2 == 0:
        r["val"][i] = r["val"][i] * 10.0 + 1.0

  @par.jit
  def sum_ids_readonly(r):
    s = np.int64(0)
    for i in range(len(r)):
      s += r["id"][i]
    return s

  copyto_targets: list[tuple[tuple[int, ...], np.dtype]] = []
  orig_copyto = np.copyto

  def spy_copyto(dst, src, *args, **kwargs):
    copyto_targets.append((dst.shape, dst.dtype))
    return orig_copyto(dst, src, *args, **kwargs)

  monkeypatch.setattr(np, "copyto", spy_copyto)

  # 1. Read-only function: ZERO np.copyto writebacks even though `id` was deinterleaved!
  total_id = sum_ids_readonly(recs)
  assert total_id == int(np.sum(recs["id"]))
  assert copyto_targets == []

  # 2. Mutating only `val`: ONLY `val` (float64) is copied back, NOT read-only `id` or dead `dead_pad`!
  scale_even_vals(recs)
  expected_val = np.array([1.0, 1.0, 21.0, 3.0, 41.0, 5.0, 61.0, 7.0], dtype=np.float64)
  np.testing.assert_allclose(recs["val"], expected_val)
  assert copyto_targets == [((8,), np.dtype(np.float64))]

  # 3. Aliasing: passing the exact same structured AoS array twice (mutating via a, reading via b)
  recs_alias = np.zeros(6, dtype=packed_dt)
  recs_alias["id"] = np.arange(6, dtype=np.int64)

  @par.jit
  def mutate_and_read_alias(a, b):
    acc = 0.0
    for i in range(len(a)):
      a["val"][i] = float(i + 1)
      acc += b["val"][i]
    return acc

  copyto_targets.clear()
  acc_out = mutate_and_read_alias(recs_alias, recs_alias)
  np.testing.assert_allclose(acc_out, 21.0)
  np.testing.assert_allclose(recs_alias["val"], np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64))
  # Deduplicated writeback: written back once (never clobbered by read-only alias)!
  assert copyto_targets == [((6,), np.dtype(np.float64))]

  # 4. Aliasing: overlapping slices of the same structured AoS array (a = recs[0:6], b = recs[2:8])
  recs_ov = np.zeros(8, dtype=packed_dt)
  recs_ov["val"] = np.arange(1.0, 9.0, dtype=np.float64)
  recs_ov_ref = recs_ov.copy()

  @par.jit
  def overlap_shift(a, b):
    # Write a[2] = 99.0 (which aliases b[0]!) and read b[0]
    a["val"][2] = 99.0
    return b["val"][0]

  copyto_targets.clear()
  got_ov = overlap_shift(recs_ov[0:6], recs_ov[2:8])
  recs_ov_ref[0:6]["val"][2] = 99.0
  np.testing.assert_allclose(got_ov, recs_ov_ref[2:8]["val"][0])
  np.testing.assert_allclose(got_ov, 99.0)
  np.testing.assert_allclose(recs_ov["val"], recs_ov_ref["val"])
  # Only the mutated slice `a` writes back (not read-only overlapping slice `b`)!
  assert copyto_targets == [((6,), np.dtype(np.float64))]

  # 5. Backward compatibility: slicing a NumPy structured array still returns a structured np.ndarray
  @par.jit
  def slice_aos(r):
    return r[1:5]

  sliced = slice_aos(recs)
  assert isinstance(sliced, np.ndarray) and sliced.dtype == packed_dt
  np.testing.assert_array_equal(sliced, recs[1:5])


def test_live_fields_interprocedural_through_callsub():
  """Verify analyze_live_fields propagates live and written params through CallSub."""
  from parakeet.ndtypes import BufType, Float32, Int64
  from parakeet.syntax import ir, ops
  from parakeet.transforms.live_fields import analyze_live_fields

  sub_sc = ir.Scope("sub")
  sn = ir.Var("sn", Int64)
  s_live = ir.Var("s_live", BufType(Float32))
  s_dead = ir.Var("s_dead", BufType(Float32))
  s_mut = ir.Var("s_mut", BufType(Float32))
  si = ir.Var("si", Int64)
  ml = ir.Scope("loop", sub_sc)
  sub_fn = ir.Function(
    "sub_work",
    [
      ir.ArrayParam(s_live, ir.Var("so0", Int64), (sn,), None),
      ir.ArrayParam(s_dead, ir.Var("so1", Int64), (sn,), None),
      ir.ArrayParam(s_mut, ir.Var("so2", Int64), (sn,), None, writes=True),
    ],
    [ir.IndexMap((sn,), (si,), [ir.Store(s_mut, si, ir.Load(s_live, si)), ir.ReleaseScope(ml)], ml)],
    [],
    sub_sc,
  )

  top_sc = ir.Scope("function")
  tn = ir.Var("tn", Int64)
  t_live = ir.Var("t_live", BufType(Float32))
  t_dead = ir.Var("t_dead", BufType(Float32))
  t_mut = ir.Var("t_mut", BufType(Float32))
  top_fn = ir.Function(
    "top_work",
    [
      ir.ArrayParam(t_live, ir.Var("to0", Int64), (tn,), None),
      ir.ArrayParam(t_dead, ir.Var("to1", Int64), (tn,), None),
      ir.ArrayParam(t_mut, ir.Var("to2", Int64), (tn,), None, writes=True),
    ],
    [ir.CallSub(0, (t_live, t_dead, t_mut), ())],
    [],
    top_sc,
    subfunctions=[sub_fn],
  )
  info = analyze_live_fields(top_fn)
  assert info.read_buf_params == frozenset({0})
  assert info.written_buf_params == frozenset({2})
  assert info.dead_buf_params == frozenset({1})
  assert info.live_buf_params == frozenset({0, 2})


# ---------------------------------------------------------------------------
# 5. Data-parallel adverbs & autodiff over RecordArray
# ---------------------------------------------------------------------------


def test_adverbs_map_filter_scan_reduce_treemap_and_grad_over_record_array():
  pts = par.RecordArray(
    Point,
    x=np.array([1.0, -2.0, 3.0, -4.0, 5.0], dtype=np.float64),
    y=np.array([0.5, 1.5, 2.5, 3.5, 4.5], dtype=np.float64),
  )

  # 1. par.map returning RecordArray (record output) and scalar ArrayVal
  @par.jit
  def map_shift(ps):
    return par.map(lambda p: Point(p.x * 2.0, p.y + 1.0), ps)

  @par.jit
  def map_norm2(ps):
    return par.map(lambda p: p.x * p.x + p.y * p.y, ps)

  shifted = map_shift(pts)
  assert isinstance(shifted, par.RecordArray) and shifted.cls is Point
  np.testing.assert_allclose(shifted.x, pts.x * 2.0)
  np.testing.assert_allclose(shifted.y, pts.y + 1.0)
  np.testing.assert_allclose(map_norm2(pts), pts.x * pts.x + pts.y * pts.y)

  # 2. par.filter returning RecordArray
  @par.jit
  def filter_pos_x(ps):
    return par.filter(lambda p: p.x > 0.0, ps)

  kept = filter_pos_x(pts)
  assert isinstance(kept, par.RecordArray) and kept.cls is Point and len(kept) == 3
  np.testing.assert_allclose(kept.x, [1.0, 3.0, 5.0])
  np.testing.assert_allclose(kept.y, [0.5, 2.5, 4.5])

  # 3. par.scan returning RecordArray
  @par.jit
  def scan_points(ps):
    return par.scan(lambda a, b: Point(a.x + b.x, a.y + b.y), ps)

  scanned = scan_points(pts)
  assert isinstance(scanned, par.RecordArray) and scanned.cls is Point
  np.testing.assert_allclose(scanned.x, np.cumsum(pts.x))
  np.testing.assert_allclose(scanned.y, np.cumsum(pts.y))

  # 4. par.reduce (homogeneous Point combiner AND heterogeneous scalar accumulator)
  @par.jit
  def reduce_points(ps):
    return par.reduce(lambda a, b: Point(a.x + b.x, a.y + b.y), ps)

  @par.jit
  def reduce_dot(ps):
    return par.reduce(lambda acc, p: acc + p.x * p.y, ps, init=0.0)

  red_pt = reduce_points(pts)
  assert isinstance(red_pt, Point)
  np.testing.assert_allclose(red_pt.x, np.sum(pts.x))
  np.testing.assert_allclose(red_pt.y, np.sum(pts.y))
  np.testing.assert_allclose(reduce_dot(pts), np.sum(pts.x * pts.y))

  # 5. par.tree_map over nested RecordArray (Python & @par.jit)
  edges = par.RecordArray(
    Edge,
    src=pts,
    dst=par.RecordArray(Point, x=pts.x + 1.0, y=pts.y - 1.0),
    w=np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64),
  )
  doubled_py = par.tree_map(lambda a: a * 2.0, edges)
  assert isinstance(doubled_py, par.RecordArray) and isinstance(doubled_py.src, par.RecordArray)
  np.testing.assert_allclose(doubled_py.src.x, edges.src.x * 2.0)

  @par.jit
  def double_jit(es):
    return par.tree_map(lambda a: a * 2.0, es)

  doubled_jit = double_jit(edges)
  assert isinstance(doubled_jit, par.RecordArray) and isinstance(doubled_jit.dst, par.RecordArray)
  np.testing.assert_allclose(doubled_jit.dst.y, edges.dst.y * 2.0)
  np.testing.assert_allclose(doubled_jit.w, edges.w * 2.0)

  # 6. par.grad & par.value_and_grad over nested RecordArray!
  def edge_energy(es):
    dx = es.dst.x - es.src.x
    dy = es.dst.y - es.src.y
    return np.sum(es.w * (dx * dx + dy * dy))

  val, g_edges = par.value_and_grad(edge_energy)(edges)
  assert isinstance(g_edges, par.RecordArray) and g_edges.cls is Edge
  assert isinstance(g_edges.src, par.RecordArray) and g_edges.src.cls is Point
  dx_ref = edges.dst.x - edges.src.x
  dy_ref = edges.dst.y - edges.src.y
  np.testing.assert_allclose(val, np.sum(edges.w * (dx_ref**2 + dy_ref**2)))
  np.testing.assert_allclose(g_edges.src.x, -2.0 * edges.w * dx_ref)
  np.testing.assert_allclose(g_edges.src.y, -2.0 * edges.w * dy_ref)
  np.testing.assert_allclose(g_edges.dst.x, 2.0 * edges.w * dx_ref)
  np.testing.assert_allclose(g_edges.dst.y, 2.0 * edges.w * dy_ref)
  np.testing.assert_allclose(g_edges.w, dx_ref**2 + dy_ref**2)


def test_overlapping_structured_views_mixed_and_negative_strides():
  """#786: Overlapping AoS views with different, negative, or 2-D strides stay alias-safe on cold and cached calls."""
  dt = np.dtype([("pad", "u1"), ("val", "f8")])

  @par.jit(backend="c")
  def change(a, b):
    a["val"][2] = 99.0
    return b["val"][0]

  for _call in range(2):
    for step in (2, -1, 1):
      r = np.zeros(8, dtype=dt)
      got = change(r, r[2::step])
      assert got == 99.0, f"step={step}: expected 99.0, got {got}"
      assert r["val"][2] == 99.0

  # Write through the strided/reversed view and read through the full view.
  @par.jit(backend="c")
  def change_rev(a, b):
    b["val"][0] = 77.0
    return a["val"][2]

  for _call in range(2):
    for step in (2, -1, 1):
      r = np.zeros(8, dtype=dt)
      got = change_rev(r, r[2::step])
      assert got == 77.0
      assert r["val"][2] == 77.0

  # 2-D overlapping structured views (normal vs transposed)
  @par.jit(backend="c")
  def change_2d(a, b):
    a["val"][1, 2] = 42.0
    return b["val"][2, 1]

  for _call in range(2):
    r2 = np.zeros((3, 4), dtype=dt)
    got2 = change_2d(r2, r2.T)
    assert got2 == 42.0
    assert r2["val"][1, 2] == 42.0


def test_record_array_multidim_boolean_mask_and_surplus_domain_indices():
  """#787: RecordArray matches NumPy structured-array indexing for N-D bool masks, ellipsis, newaxis, and surplus indices."""
  a = np.zeros((2, 3), dtype=[("v", "f8", (3,)), ("s", "i8")])
  a["v"] = np.arange(18, dtype=np.float64).reshape(2, 3, 3)
  a["s"] = np.arange(6, dtype=np.int64).reshape(2, 3)
  r = par.RecordArray.from_structured(a)

  mask = np.array([[True, False, True], [False, True, True]], dtype=bool)
  for idx in (
    mask,
    np.ones(a.shape, dtype=bool),
    (None, mask),
    (mask, None),
    (Ellipsis, 1),
    (0, Ellipsis),
    (None, Ellipsis, 2),
    True,
    ([[True, False, True], [False, True, False]],),
  ):
    idx_arg = idx[0] if isinstance(idx, tuple) and len(idx) == 1 and isinstance(idx[0], list) else idx
    expected = a[idx_arg]
    got = r[idx_arg]
    assert isinstance(got, par.RecordArray)
    assert got.shape == expected.shape
    np.testing.assert_array_equal(got["v"], expected["v"])
    np.testing.assert_array_equal(got["s"], expected["s"])

  # Scalar-field-only RecordArray with 2-D boolean mask
  a_scalar = np.zeros((2, 3), dtype=[("x", "f8"), ("y", "i8")])
  a_scalar["x"] = np.arange(6, dtype=np.float64).reshape(2, 3)
  a_scalar["y"] = np.arange(10, 16, dtype=np.int64).reshape(2, 3)
  r_scalar = par.RecordArray.from_structured(a_scalar)
  assert r_scalar[mask].shape == a_scalar[mask].shape
  np.testing.assert_array_equal(r_scalar[mask]["x"], a_scalar[mask]["x"])

  # Surplus domain index must NOT spill into trailing subarray field axes
  with pytest.raises(IndexError):
    _ = r[0, 1, 2]
  with pytest.raises(IndexError):
    _ = r[mask, 0]
  with pytest.raises(IndexError):
    _ = r[0, 1, :]


@pytest.mark.parametrize("width", [2, 3])
@pytest.mark.parametrize("separator", [(), (Ellipsis,), (None,)])
def test_record_array_zero_width_ellipsis_index_order_828(width, separator):
  """#828: RecordArray preserves NumPy advanced-index axis order when an ellipsis spans zero axes."""
  a = np.zeros((2, 3, 4), dtype=[("x", "i8"), ("z", "f8", (2,))])
  a["x"] = np.arange(a.size).reshape(a.shape)
  a["z"] = np.stack((a["x"], -a["x"]), axis=-1)
  records = par.RecordArray.from_structured(a)
  idx = (slice(None), np.arange(width), *separator, np.arange(width) + 1)
  expected = a[idx]
  got = records[idx]
  assert isinstance(got, par.RecordArray)
  assert got.shape == expected.shape
  for field in ("x", "z"):
    np.testing.assert_array_equal(got[field], expected[field], strict=True)


@pytest.mark.parametrize("offsets, size", [([0, 8], 16), ([0, 0], 9), ([1, 1], 9)])
def test_overlapping_mixed_dtype_structured_fields_831(offsets, size):
  """#831: Overlapping structured fields with different dtypes observe live written bytes inside JIT."""

  @par.jit(backend="c")
  def write_and_read(a, b, value):
    a["val"][1] = value
    return b["r"][1]

  dt = np.dtype({"names": ["val", "r"], "formats": ["f8", "u8"], "offsets": offsets, "itemsize": size})
  actual = np.zeros(3, dtype=dt)
  expected = np.zeros(3, dtype=dt)
  for value in (42.0, 3.25):
    expected["val"][1] = value
    seen = write_and_read(actual, actual.view(), value)
    assert int(seen) == int(expected["r"][1])
    assert actual.tobytes() == expected.tobytes()
