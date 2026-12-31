"""Tests for dead record/dict field pruning and order-independent dict specialization (#895)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, NamedTuple

import numpy as np
import pytest

import parakeet as par


@dataclass(frozen=True)
class _Batch895:
  starts: Any
  ends: Any
  tags: Any = None
  qname: Any = None
  extra: Any = None

  def total_span(self):
    return np.sum(self.ends - self.starts)


class _HitNT895(NamedTuple):
  score: Any
  index: Any
  unused: Any


class _PlainBox895:
  def __init__(self, x, **kw):
    self.x = x
    for k, v in kw.items():
      setattr(self, k, v)


def test_unused_dataclass_fields_and_tags_dict_share_single_specialization():
  @par.jit
  def coverage_sum(batch):
    return np.sum(batch.ends - batch.starts)

  st1 = np.array([10, 20, 30], dtype=np.int64)
  en1 = np.array([15, 28, 34], dtype=np.int64)
  b1 = _Batch895(st1, en1, tags={"SA": np.arange(5, dtype=np.int32), "NM": np.ones(3, dtype=np.int32)})
  assert int(coverage_sum(b1)) == 17
  spec1 = coverage_sum.specialize(b1)
  assert len(coverage_sum.specializations) == 1
  # Dead fields (tags arrays) were compacted out of the compiled IR params!
  assert len(spec1.function.params) == 2

  # Reversed tag key order -> exact same specialization
  b2 = _Batch895(st1 + 1, en1 + 2, tags={"NM": np.ones(3, dtype=np.int32), "SA": np.arange(5, dtype=np.int32)})
  assert int(coverage_sum(b2)) == 20
  assert coverage_sum.specialize(b2) is spec1
  assert len(coverage_sum.specializations) == 1

  # Completely different tag set, dtypes, and populated RaggedArray qname -> still spec1!
  ra = par.RaggedArray(np.array([65, 66, 67], dtype=np.uint8), np.array([0, 1, 2, 3], dtype=np.int64))
  b3 = _Batch895(
    np.array([0, 5, 10, 15], dtype=np.int64),
    np.array([3, 7, 14, 20], dtype=np.int64),
    tags={"XS": np.float64(3.5), "RG": "lane1"},
    qname=ra,
    extra=np.zeros((4, 4), dtype=np.float32),
  )
  assert int(coverage_sum(b3)) == 14
  assert coverage_sum.specialize(b3) is spec1
  assert len(coverage_sum.specializations) == 1

  # Empty tags dict + unclassifiable Python object in unused field -> still hits spec1 via MRU/mask!
  b4 = _Batch895(st1, en1, tags={}, qname=None, extra=object())
  assert int(coverage_sum(b4)) == 17
  assert len(coverage_sum.specializations) == 1


def test_unordered_dict_key_access_canonicalizes_order_and_prunes_extra_keys():
  @par.jit
  def score_tags(d):
    return d["SA"] * 2.0 + d["NM"]

  a = np.array([1.0, 2.0, 3.0], dtype=np.float64)
  b = np.array([10.0, 20.0, 30.0], dtype=np.float64)
  d1 = {"SA": a, "NM": b}
  np.testing.assert_allclose(score_tags(d1), a * 2.0 + b)
  spec1 = score_tags.specialize(d1)
  assert len(score_tags.specializations) == 1

  # Reversed insertion order reuses spec1 (0 recompilations)
  d2 = {"NM": b + 1.0, "SA": a + 2.0}
  np.testing.assert_allclose(score_tags(d2), (a + 2.0) * 2.0 + (b + 1.0))
  assert score_tags.specialize(d2) is spec1
  assert len(score_tags.specializations) == 1

  # Extra unused keys of unrelated types also reuse spec1
  d3 = {"XS": np.zeros(7, dtype=np.int8), "NM": b * 3.0, "RG": "r1", "SA": a * 4.0}
  np.testing.assert_allclose(score_tags(d3), (a * 4.0) * 2.0 + (b * 3.0))
  assert score_tags.specialize(d3) is spec1
  assert len(score_tags.specializations) == 1

  # Nested dict inside dataclass: read batch.tags["NM"], ignore batch.tags["SA"] and batch.qname
  @par.jit
  def read_nested_nm(batch):
    return batch.starts + batch.tags["NM"]

  st = np.array([1, 2, 3], dtype=np.int64)
  nm = np.array([4, 5, 6], dtype=np.int64)
  nb1 = _Batch895(st, st + 10, tags={"SA": np.zeros(2, dtype=np.float32), "NM": nm})
  nb2 = _Batch895(st * 2, st + 100, tags={"NM": nm * 3, "XS": "unused"}, qname="read1")
  np.testing.assert_array_equal(read_nested_nm(nb1), st + nm)
  sp_nb = read_nested_nm.specialize(nb1)
  np.testing.assert_array_equal(read_nested_nm(nb2), st * 2 + nm * 3)
  assert read_nested_nm.specialize(nb2) is sp_nb
  assert len(read_nested_nm.specializations) == 1


def test_dict_get_and_in_absent_and_present_guards_stay_sound():
  @par.jit
  def with_default(d):
    return d["base"] + d.get("NM", 0.0)

  x = np.array([1.0, 2.0, 3.0], dtype=np.float64)
  np.testing.assert_allclose(with_default({"base": x, "unused": np.ones(4)}), x)
  sp_absent = with_default.specialize({"base": x, "unused": np.ones(4)})
  # Still absent with different extra keys -> hits sp_absent
  np.testing.assert_allclose(with_default({"other": "abc", "base": x * 2.0}), x * 2.0)
  assert with_default.specialize({"other": "abc", "base": x * 2.0}) is sp_absent
  assert len(with_default.specializations) == 1

  # Now "NM" IS present -> must miss absent guard and re-specialize!
  w = np.array([10.0, 20.0, 30.0], dtype=np.float64)
  np.testing.assert_allclose(with_default({"base": x, "NM": w}), x + w)
  assert len(with_default.specializations) == 2

  @par.jit
  def check_membership(d):
    if "flag" in d:
      return d["x"] * 2.0
    return d["x"]

  np.testing.assert_allclose(check_membership({"x": x, "flag": np.ones(2, dtype=np.int32)}), x * 2.0)
  sp_in = check_membership.specialize({"x": x, "flag": np.ones(2, dtype=np.int32)})
  # "flag" is present with completely different value type, unused -> still hits sp_in!
  np.testing.assert_allclose(check_membership({"flag": "yes", "x": x + 1.0, "extra": 99}), (x + 1.0) * 2.0)
  assert check_membership.specialize({"flag": "yes", "x": x + 1.0, "extra": 99}) is sp_in
  # "flag" absent -> re-specializes!
  np.testing.assert_allclose(check_membership({"x": x}), x)
  assert len(check_membership.specializations) == 2


def test_order_and_schema_sensitive_dict_operations_respecialize():
  # 1. Key iteration order (for k in d) MUST distinguish insertion order
  @par.jit
  def weighted_by_order(d):
    acc = np.zeros_like(d["a"])
    w = 1.0
    for k in d:
      acc = acc + d[k] * w
      w = w * 10.0
    return acc

  a = np.array([1.0, 2.0], dtype=np.float64)
  b = np.array([3.0, 4.0], dtype=np.float64)
  np.testing.assert_allclose(weighted_by_order({"a": a, "b": b}), a * 1.0 + b * 10.0)
  np.testing.assert_allclose(weighted_by_order({"b": b, "a": a}), b * 1.0 + a * 10.0)
  assert len(weighted_by_order.specializations) == 2

  # 2. d.values() order MUST distinguish insertion order
  @par.jit
  def first_val(d):
    vals = d.values()
    return vals[0]

  np.testing.assert_allclose(first_val({"a": a, "b": b}), a)
  np.testing.assert_allclose(first_val({"b": b, "a": a}), b)
  assert len(first_val.specializations) == 2

  # 3. len(d) MUST distinguish extra keys
  @par.jit
  def dict_len_plus(d):
    return d["a"] + float(len(d))

  np.testing.assert_allclose(dict_len_plus({"a": a}), a + 1.0)
  np.testing.assert_allclose(dict_len_plus({"a": a, "b": b}), a + 2.0)
  assert len(dict_len_plus.specializations) == 2

  # 4. Returning the whole dict MUST preserve every key and insertion order
  @par.jit
  def echo_dict(d):
    return d

  r1 = echo_dict({"a": a, "b": b})
  r2 = echo_dict({"b": b, "a": a, "c": a + b})
  assert list(r1.keys()) == ["a", "b"]
  assert list(r2.keys()) == ["b", "a", "c"]
  np.testing.assert_allclose(r2["c"], a + b)


def test_namedtuple_plain_class_methods_and_helpers():
  # NamedTuple attribute & static index access prune dead fields
  @par.jit
  def nt_score(h):
    return h.score + h[1].astype(np.float64)

  s = np.array([1.5, 2.5], dtype=np.float64)
  idx = np.array([3, 4], dtype=np.int64)
  h1 = _HitNT895(s, idx, unused=np.zeros(10, dtype=np.float32))
  h2 = _HitNT895(s * 2.0, idx + 1, unused={"a": 1, "b": 2})
  np.testing.assert_allclose(nt_score(h1), s + idx)
  sp_nt = nt_score.specialize(h1)
  np.testing.assert_allclose(nt_score(h2), s * 2.0 + (idx + 1))
  assert nt_score.specialize(h2) is sp_nt
  assert len(nt_score.specializations) == 1

  # Method call & helper function inlining preserve dead-field pruning
  def _helper(batch):
    return batch.total_span()

  @par.jit
  def via_helper(batch):
    return _helper(batch)

  st = np.array([1, 2, 3], dtype=np.int64)
  en = np.array([5, 6, 9], dtype=np.int64)
  hb1 = _Batch895(st, en, tags={"SA": np.zeros(3)})
  hb2 = _Batch895(st + 1, en + 3, tags={"NM": np.ones(8), "XS": "abc"})
  assert int(via_helper(hb1)) == 14
  sp_h = via_helper.specialize(hb1)
  assert int(via_helper(hb2)) == 20
  assert via_helper.specialize(hb2) is sp_h
  assert len(via_helper.specializations) == 1

  # Plain class & SimpleNamespace with hasattr / getattr default
  @par.jit
  def plain_opt(box):
    if hasattr(box, "scale"):
      return box.x * box.scale
    return box.x

  x = np.array([2.0, 4.0], dtype=np.float64)
  b_no = _PlainBox895(x, ignored=np.zeros(5))
  b_no2 = _PlainBox895(x + 1.0, other_ignored="hello")
  b_yes = _PlainBox895(x, scale=3.0, ignored=123)
  np.testing.assert_allclose(plain_opt(b_no), x)
  sp_no = plain_opt.specialize(b_no)
  np.testing.assert_allclose(plain_opt(b_no2), x + 1.0)
  assert plain_opt.specialize(b_no2) is sp_no
  np.testing.assert_allclose(plain_opt(b_yes), x * 3.0)
  assert len(plain_opt.specializations) == 2

  @par.jit
  def ns_x(ns):
    return ns.x + 1.0

  ns1 = SimpleNamespace(x=x, dead=np.ones(9))
  ns2 = SimpleNamespace(x=x * 3.0, other_dead="str")
  np.testing.assert_allclose(ns_x(ns1), x + 1.0)
  sp_ns = ns_x.specialize(ns1)
  np.testing.assert_allclose(ns_x(ns2), x * 3.0 + 1.0)
  assert ns_x.specialize(ns2) is sp_ns


def test_alignment_batch_kernel_ignores_optional_qname_and_aux():
  @par.jit
  def sum_pos_and_cigar_ops(batch):
    return np.sum(batch.pos) + batch.cigar.values.shape[0]

  def _make_batch(nrows, with_meta):
    cigar = par.RaggedArray(
      np.full(nrows * 2, (10 << 4), dtype=np.uint32),
      np.arange(0, (nrows + 1) * 2, 2, dtype=np.int64),
    )
    seq = par.RaggedArray(np.zeros(nrows * 4, dtype=np.uint8), np.arange(0, (nrows + 1) * 4, 4, dtype=np.int64))
    qual = par.RaggedArray(np.full(nrows * 8, 30, dtype=np.uint8), np.arange(0, (nrows + 1) * 8, 8, dtype=np.int64))
    meta_ra = (
      par.RaggedArray(np.full(nrows * 3, 65, dtype=np.uint8), np.arange(0, (nrows + 1) * 3, 3, dtype=np.int64))
      if with_meta
      else None
    )
    return par.AlignmentBatch(
      chrom_id=np.zeros(nrows, dtype=np.int32),
      pos=np.arange(nrows, dtype=np.int64),
      mapq=np.full(nrows, 60, dtype=np.uint8),
      flag=np.zeros(nrows, dtype=np.uint16),
      tlen=np.zeros(nrows, dtype=np.int64),
      rnext=np.full(nrows, -1, dtype=np.int32),
      pnext=np.full(nrows, -1, dtype=np.int64),
      cigar=cigar,
      seq=seq,
      lengths=np.full(nrows, 8, dtype=np.int32),
      qual=qual,
      has_seq=np.ones(nrows, dtype=np.bool_),
      has_qual=np.ones(nrows, dtype=np.bool_),
      references=("chr1",),
      qname=meta_ra,
      aux=meta_ra,
    )

  b_lean = _make_batch(16, with_meta=False)
  b_full = _make_batch(25, with_meta=True)
  assert int(sum_pos_and_cigar_ops(b_lean)) == 120 + 32
  sp = sum_pos_and_cigar_ops.specialize(b_lean)
  assert int(sum_pos_and_cigar_ops(b_full)) == 300 + 50
  assert sum_pos_and_cigar_ops.specialize(b_full) is sp
  assert len(sum_pos_and_cigar_ops.specializations) == 1


def test_dead_field_pruning_cross_process_disk_cache(tmp_path):
  cache_dir = tmp_path / "cache"
  mod_file = tmp_path / "dc_mod_895.py"
  mod_file.write_text(
    "from dataclasses import dataclass\n"
    "from typing import Any\n"
    "import numpy as np\n"
    "import parakeet as par\n"
    "\n"
    "@dataclass(frozen=True)\n"
    "class WindowBatch:\n"
    "  starts: Any\n"
    "  ends: Any\n"
    "  tags: Any = None\n"
    "  note: Any = None\n"
    "\n"
    "@par.jit(backend='c')\n"
    "def span_sum(b):\n"
    "  return np.sum(b.ends - b.starts)\n"
    "\n"
    "@par.jit(backend='c')\n"
    "def dict_score(d):\n"
    "  return d['SA'] + d['NM'] * 3.0\n",
    encoding="utf-8",
  )

  runner = (
    "import json, sys, numpy as np, parakeet as par\n"
    f"sys.path.insert(0, {str(tmp_path)!r})\n"
    "import dc_mod_895 as m\n"
    "mode = sys.argv[1]\n"
    "with par.measure_compilation() as rep:\n"
    "  if mode == 'p1':\n"
    "    b = m.WindowBatch(np.array([1, 2, 3], dtype=np.int64), np.array([5, 7, 9], dtype=np.int64), "
    "tags={'SA': np.ones(4, dtype=np.int32)}, note=None)\n"
    "    out1 = int(m.span_sum(b))\n"
    "    out2 = m.dict_score({'SA': np.array([1.0, 2.0]), 'NM': np.array([3.0, 4.0])}).tolist()\n"
    "  else:\n"
    "    b = m.WindowBatch(np.array([10, 20, 30, 40], dtype=np.int64), np.array([12, 25, 33, 44], dtype=np.int64), "
    "tags={'NM': np.zeros(2, dtype=np.float32), 'XS': 'extra'}, note='populated')\n"
    "    out1 = int(m.span_sum(b))\n"
    "    out2 = m.dict_score({'XS': 99, 'NM': np.array([5.0, 6.0]), 'SA': np.array([2.0, 1.0])}).tolist()\n"
    "    sp_ir = m.span_sum.specialize(b).ir\n"
    "    assert 'span_sum' in sp_ir\n"
    "print(json.dumps({'out1': out1, 'out2': out2, 'hits': rep['spec_disk_cache_hits'], 'misses': rep['spec_disk_cache_misses']}))\n"
  )

  env = {
    **os.environ,
    "PARAKEET_CACHE_DIR": str(cache_dir),
    "PARAKEET_DISK_CACHE": "1",
    "PARAKEET_VERIFY_CONTRACTS": "0",
    "PARAKEET_VERIFY_ANALYSIS": "0",
    "PYTHONPATH": str(os.getcwd()),
  }
  p1 = subprocess.run([sys.executable, "-c", runner, "p1"], env=env, capture_output=True, text=True)
  assert p1.returncode == 0, f"stdout={p1.stdout}\nstderr={p1.stderr}"
  d1 = json.loads(p1.stdout.strip().splitlines()[-1])
  assert d1["out1"] == 15
  assert d1["out2"] == pytest.approx([10.0, 14.0])

  p2 = subprocess.run([sys.executable, "-c", runner, "p2"], env=env, capture_output=True, text=True)
  assert p2.returncode == 0, f"stdout={p2.stdout}\nstderr={p2.stderr}"
  d2 = json.loads(p2.stdout.strip().splitlines()[-1])
  assert d2["out1"] == 14
  assert d2["out2"] == pytest.approx([17.0, 19.0])
  assert d2["hits"] == 2
  assert d2["misses"] == 0


def test_masked_specialization_algebra_and_streaming_plan_introspection():
  from parakeet.arrow import Table
  from parakeet.transforms.streaming_plan import analyze_stream_plan

  @par.jit
  def table_sum_x(t):
    return np.sum(t["x"])

  x = np.array([1.0, 2.0, 3.0], dtype=np.float64)
  dead = np.array([9.0, 8.0, 7.0], dtype=np.float64)
  tbl = Table({"x": x, "dead": dead})
  spec = table_sum_x.specialize(tbl)
  assert spec.input_mask is not None
  # Specialization.algebra re-elaborates with raw unmasked keys cleanly
  alg = spec.algebra
  assert alg is not None
  # Direct analyze_stream_plan(spec) sees all table columns and identifies live column "x"
  plan = analyze_stream_plan(spec, column_names=("x", "dead"))
  assert plan.live_columns == ("x",)

  # Non-commutative dict access under reordered keys preserves exact key->value binding via MRU
  @par.jit
  def dict_diff(d):
    return d["a"] - d["b"]

  a = np.array([10.0, 20.0], dtype=np.float64)
  b = np.array([1.0, 2.0], dtype=np.float64)
  np.testing.assert_allclose(dict_diff({"a": a, "b": b}), a - b)
  assert dict_diff._mru is not None
  hit = dict_diff._check_mru(dict_diff._mru, ({"b": b, "a": a, "extra": a * 0.0},), None)
  assert hit is not None
  np.testing.assert_allclose(dict_diff({"b": b, "a": a, "extra": a * 0.0}), a - b)
  assert len(dict_diff.specializations) == 1


def test_adapted_inputs_hit_masked_cache_without_recompiling(tmp_path):
  """Adapted inputs (list[str], pandas DataFrame/Series/Categorical, Arrow) must hit
  the masked specialization cache on warm calls without recompiling (#895)."""

  @par.jit
  def sum_str_bytes(strs):
    return np.sum(strs.values)

  s1 = ["ACGT", "TGCA", "GGGG"]
  s2 = ["AA", "CCCC", "TTT"]
  assert int(sum_str_bytes(s1)) == sum(sum(x.encode("ascii")) for x in s1)
  sp_s = sum_str_bytes.specialize(s1)
  with par.measure_compilation() as rep:
    assert int(sum_str_bytes(s1)) == sum(sum(x.encode("ascii")) for x in s1)
    assert int(sum_str_bytes(s2)) == sum(sum(x.encode("ascii")) for x in s2)
  assert rep["specializations"] == 0
  assert sum_str_bytes.specialize(s2) is sp_s
  assert len(sum_str_bytes.specializations) == 1

  # Cross-process disk cache hit for adapted list[str]
  cache_dir = tmp_path / "adapted_cache"
  mod_file = tmp_path / "adapted_mod_895.py"
  mod_file.write_text(
    "import numpy as np\n"
    "import parakeet as par\n\n"
    "@par.jit(backend='c')\n"
    "def sum_bytes(strs):\n"
    "  return np.sum(strs.values)\n",
    encoding="utf-8",
  )
  runner = (
    "import json, sys, parakeet as par\n"
    f"sys.path.insert(0, {str(tmp_path)!r})\n"
    "import adapted_mod_895 as m\n"
    "with par.measure_compilation() as rep:\n"
    "  val = int(m.sum_bytes(['ACGT', 'TT']))\n"
    "  val2 = int(m.sum_bytes(['GGGG']))\n"
    "print(json.dumps({'v1': val, 'v2': val2, 'specs': len(m.sum_bytes.specializations), "
    "'hits': rep['spec_disk_cache_hits'], 'misses': rep['spec_disk_cache_misses']}))\n"
  )
  env = {
    **os.environ,
    "PARAKEET_CACHE_DIR": str(cache_dir),
    "PARAKEET_DISK_CACHE": "1",
    "PARAKEET_VERIFY_CONTRACTS": "0",
    "PARAKEET_VERIFY_ANALYSIS": "0",
    "PYTHONPATH": str(os.getcwd()),
  }
  p1 = subprocess.run([sys.executable, "-c", runner], env=env, capture_output=True, text=True)
  assert p1.returncode == 0, f"stdout={p1.stdout}\nstderr={p1.stderr}"
  d1 = json.loads(p1.stdout.strip().splitlines()[-1])
  assert d1["specs"] == 1
  p2 = subprocess.run([sys.executable, "-c", runner], env=env, capture_output=True, text=True)
  assert p2.returncode == 0, f"stdout={p2.stdout}\nstderr={p2.stderr}"
  d2 = json.loads(p2.stdout.strip().splitlines()[-1])
  assert d2["specs"] == 1
  assert d2["hits"] == 1
  assert d2["misses"] == 0

  pd = pytest.importorskip("pandas")

  @par.jit
  def sum_df_col(df):
    return np.sum(df["a"])

  df1 = pd.DataFrame({"a": np.array([1.0, 2.0, 3.0]), "dead1": np.zeros(3)})
  df2 = pd.DataFrame({"a": np.array([4.0, 5.0, 6.0, 7.0]), "dead2": np.ones(4), "dead3": np.arange(4)})
  assert float(sum_df_col(df1)) == pytest.approx(6.0)
  sp_df = sum_df_col.specialize(df1)
  with par.measure_compilation() as rep_df:
    assert float(sum_df_col(df1)) == pytest.approx(6.0)
    assert float(sum_df_col(df2)) == pytest.approx(22.0)
  assert rep_df["specializations"] == 0
  assert sum_df_col.specialize(df2) is sp_df
  assert len(sum_df_col.specializations) == 1

  @par.jit
  def cat_code_sum(cat):
    return np.sum(cat.codes)

  cat1 = pd.Categorical(["x", "y", "x", "z"])
  cat2 = pd.Categorical(["a", "b", "b", "a", "c"])
  c1 = int(cat_code_sum(cat1))
  sp_cat = cat_code_sum.specialize(cat1)
  with par.measure_compilation() as rep_cat:
    assert int(cat_code_sum(cat1)) == c1
    assert int(cat_code_sum(cat2)) == int(np.sum(cat2.codes))
  assert rep_cat["specializations"] == 0
  assert cat_code_sum.specialize(cat2) is sp_cat
  assert len(cat_code_sum.specializations) == 1
