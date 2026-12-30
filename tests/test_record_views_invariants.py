"""Differential view-equivalence and byte-aliasing invariant tests for RecordArray
and structured NumPy arrays (#828, #831)."""

from __future__ import annotations

import os

import numpy as np
import pytest

import parakeet as par
from parakeet.api import _PYTHON_FALLBACK


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _assert_record_view_matches_numpy(got, expected, field_names: tuple[str, ...]) -> None:
  """Assert exact structural, shape, dtype, and value parity against NumPy."""
  if isinstance(expected, np.void):
    assert not isinstance(got, par.RecordArray), f"expected scalar Record, got {got!r}"
    for name in field_names:
      exp_f = expected[name]
      got_f = getattr(got, name)
      if isinstance(exp_f, np.void) or exp_f.dtype.names is not None:
        _assert_record_view_matches_numpy(got_f, exp_f, tuple(exp_f.dtype.names))
      else:
        np.testing.assert_array_equal(got_f, exp_f, strict=True)
    return

  assert isinstance(got, par.RecordArray), f"expected RecordArray, got {type(got).__name__}"
  assert got.shape == expected.shape
  for name in field_names:
    exp_f = expected[name]
    got_f = got[name]
    if exp_f.dtype.names is not None:
      _assert_record_view_matches_numpy(got_f, exp_f, tuple(exp_f.dtype.names))
    else:
      np.testing.assert_array_equal(got_f, exp_f, strict=True)


def _seeded_structured(
  shape: tuple[int, ...] | int, dt: np.dtype, *, seed_mul: int = 37, seed_add: int = 13
) -> np.ndarray:
  """Allocate a structured array whose raw bytes (including padding) hold a non-zero sentinel pattern."""
  arr = np.zeros(shape, dtype=dt)
  raw = arr.view(np.uint8)
  raw[...] = ((np.arange(raw.size, dtype=np.uint32) * seed_mul + seed_add) & 0xFF).astype(np.uint8).reshape(raw.shape)
  return arr


# ---------------------------------------------------------------------------
# #828: RecordArray indexing equivalence with NumPy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("width", [2, 3])
@pytest.mark.parametrize("separator", [(), (Ellipsis,), (None,), (Ellipsis, None), (None, Ellipsis)])
def test_index_order_828_scalar_and_subarray(width, separator):
  a = np.zeros((2, 3, 4), dtype=[("x", "i8"), ("z", "f8", (2,))])
  a["x"] = np.arange(a.size).reshape(a.shape)
  a["z"] = np.stack((a["x"], -a["x"]), axis=-1)
  records = par.RecordArray.from_structured(a)
  idx = (slice(None), np.arange(width), *separator, np.arange(width) + 1)
  _assert_record_view_matches_numpy(records[idx], a[idx], ("x", "z"))


def test_differential_record_array_indexing_nested_and_subarrays():
  """Systematic differential check across shapes, zero/multi-axis Ellipsis, None, bool masks,
  0-D/scalar selections, nested records, and subarray payload axes."""
  nested_dt = np.dtype(
    [
      ("x", "i8"),
      ("pt", [("u", "i8"), ("v", "f8")], (2,)),
      ("tag", [("a", "i4"), ("b", "f4")]),
      ("z", "f8", (2, 3)),
    ]
  )
  a = np.zeros((2, 3, 4), dtype=nested_dt)
  a["x"] = np.arange(24).reshape(2, 3, 4)
  a["pt"]["u"] = np.arange(48).reshape(2, 3, 4, 2)
  a["pt"]["v"] = -a["pt"]["u"].astype(np.float64) * 0.5
  a["tag"]["a"] = np.arange(100, 124, dtype=np.int32).reshape(2, 3, 4)
  a["tag"]["b"] = np.linspace(-1.0, 1.0, 24, dtype=np.float32).reshape(2, 3, 4)
  a["z"] = np.arange(24 * 6, dtype=np.float64).reshape(2, 3, 4, 2, 3)
  r = par.RecordArray.from_structured(a)
  names = ("x", "pt", "tag", "z")

  mask_1d_3 = np.array([True, False, True])
  mask_1d_4 = np.array([True, False, True, False])
  mask_2d = np.array([[True, False, True], [False, True, False]])

  cases = [
    # Zero-width Ellipsis between fancy indices, integers, and bool masks
    (slice(None), [0, 1], Ellipsis, [1, 2]),
    (slice(None), [0, 1, 2], Ellipsis, [1, 2, 3]),
    (slice(None), 1, Ellipsis, [0, 1, 2]),
    (slice(None), [0, 1, 2], Ellipsis, 1),
    (slice(None), mask_1d_3, Ellipsis, [0, 2]),
    (slice(None), mask_1d_3, Ellipsis, mask_1d_4),
    (mask_2d, Ellipsis, [0, 1, 2]),
    (mask_2d, [0, 1, 2]),
    # Non-zero-width Ellipsis (1 axis) and adjacent fancy indices
    ([0, 1], Ellipsis, [1, 2]),
    (Ellipsis, [0, 1], [1, 2]),
    ([0, 1], [1, 2], Ellipsis),
    (None, [0, 1], Ellipsis, [1, 2]),
    (slice(None), [0, 1], None, [1, 2]),
    (Ellipsis, 1),
    (0, Ellipsis, 1),
    (0, 1),
    # 0-D RecordArray (Ellipsis) vs scalar Record (pure integer selection)
    (0, 1, Ellipsis, 2),
    (0, 1, 2, Ellipsis),
    (Ellipsis, 0, 1, 2),
    (0, 1, 2),
    (np.int64(1), 2, np.int32(3)),
    (np.array(0), 1, 2),
    (np.array(0), np.array(1), np.array(2)),
    (np.array(0), Ellipsis, 1, 2),
    # Multi-D integer fancy index, nested tuple index, empty fancy index, scalar bools, full slices
    (np.array([[0, 1], [1, 0]]), Ellipsis, [1, 2]),
    ((0, 1),),
    (),
    Ellipsis,
    (Ellipsis, slice(None)),
    (slice(None), Ellipsis),
    (True, False),
    (np.array(True), np.array(0), 1, 2),
    (np.array(False), np.array(0), 1, 2),
    (np.array([], dtype=int), Ellipsis, np.array([], dtype=int)),
  ]

  for idx in cases:
    _assert_record_view_matches_numpy(r[idx], a[idx], names)

  # 4-D domain: Ellipsis spanning 0, 1, and 2 axes
  a4 = np.zeros((2, 2, 3, 4), dtype=[("x", "i8"), ("z", "f8", (2,))])
  a4["x"] = np.arange(a4.size).reshape(a4.shape)
  a4["z"] = np.stack((a4["x"], a4["x"] * 2), axis=-1)
  r4 = par.RecordArray.from_structured(a4)
  for idx in [
    (slice(None), slice(None), [0, 1, 2], Ellipsis, [1, 2, 3]),  # 0-axis Ellipsis
    (slice(None), [0, 1], Ellipsis, [1, 2]),  # 1-axis Ellipsis
    ([0, 1], Ellipsis, [1, 2]),  # 2-axis Ellipsis
    (slice(None), [0, 1], None, Ellipsis, [1, 2]),  # None + 1-axis Ellipsis
  ]:
    _assert_record_view_matches_numpy(r4[idx], a4[idx], ("x", "z"))

  # 0-D domain RecordArray
  a0 = np.zeros((), dtype=[("x", "i8"), ("z", "f8", (2,))])
  a0["x"] = 7
  a0["z"] = [1.5, -2.5]
  r0 = par.RecordArray.from_structured(a0)
  for idx in [(), Ellipsis, None, True, False, (None, Ellipsis, None)]:
    _assert_record_view_matches_numpy(r0[idx], a0[idx], ("x", "z"))

  # Surplus domain indices & multiple ellipses must still raise IndexError
  for bad_idx in [
    (0, 1, 2, 0),
    (0, 1, 2, slice(None)),
    (mask_2d, 0, 0),
    (0, 1, 2, Ellipsis, 0),
    (Ellipsis, Ellipsis),
  ]:
    with pytest.raises(IndexError):
      _ = r[bad_idx]


@pytest.mark.parametrize("width", [2, 3])
@pytest.mark.parametrize("use_record_array", [True, False])
def test_jit_zero_width_ellipsis_index_order_828(width, use_record_array):
  """Zero-width Ellipsis between advanced indices preserves NumPy axis order inside @par.jit too."""

  @par.jit(backend="c")
  def select_zero_ell(rec, i1, i2):
    sub = rec[:, i1, ..., i2]
    return sub["x"], sub["z"]

  @par.jit(backend="c")
  def select_adj(rec, i1, i2):
    sub = rec[:, i1, i2]
    return sub["x"], sub["z"]

  a = np.zeros((2, 3, 4), dtype=[("x", "i8"), ("z", "f8", (2,))])
  a["x"] = np.arange(a.size).reshape(a.shape)
  a["z"] = np.stack((a["x"], -a["x"]), axis=-1)
  inp = par.RecordArray.from_structured(a) if use_record_array else a
  i1 = np.arange(width, dtype=np.int64)
  i2 = np.arange(width, dtype=np.int64) + 1

  exp_ell = a[:, i1, ..., i2]
  gx, gz = select_zero_ell(inp, i1, i2)
  np.testing.assert_array_equal(gx, exp_ell["x"], strict=True)
  np.testing.assert_array_equal(gz, exp_ell["z"], strict=True)

  exp_adj = a[:, i1, i2]
  ax, az = select_adj(inp, i1, i2)
  np.testing.assert_array_equal(ax, exp_adj["x"], strict=True)
  np.testing.assert_array_equal(az, exp_adj["z"], strict=True)


@pytest.mark.skipif(os.name != "posix", reason="CUDA simulator requires POSIX")
def test_device_backed_record_array_ellipsis_and_trivial_slices(monkeypatch):
  """Device-backed RecordArray keeps trivial full slices on-device and matches NumPy for zero-width Ellipsis."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  a = np.zeros((2, 3, 4), dtype=[("x", "i8"), ("z", "f8", (2,))])
  a["x"] = np.arange(a.size).reshape(a.shape)
  a["z"] = np.stack((a["x"], -a["x"]), axis=-1)
  r_host = par.RecordArray.from_structured(a)

  with par.options(backend="cuda"):
    r_dev = r_host.to_device("cuda")
    dev = r_dev["x"]._device
    dn0 = dev.downloads
    for trivial in (slice(None), Ellipsis, (Ellipsis, slice(None)), (slice(None), Ellipsis), ()):
      view = r_dev[trivial]
      assert isinstance(view, par.RecordArray) and view.on_device is True
    assert dev.downloads == dn0, "trivial full slices should not trigger device downloads"

    idx = (slice(None), np.arange(3), Ellipsis, np.arange(3) + 1)
    got = r_dev[idx]
    _assert_record_view_matches_numpy(got, a[idx], ("x", "z"))


# ---------------------------------------------------------------------------
# #831: Byte-level aliasing across overlapping structured fields
# ---------------------------------------------------------------------------


@par.jit(backend="c")
def _write_f8_read_u8(a, b, value):
  a["val"][1] = value
  return b["r"][1]


@par.jit(backend="c")
def _write_u8_read_f8(a, b, bits):
  a["r"][1] = bits
  return b["val"][1]


@pytest.mark.parametrize(
  "offsets, size, expect_compiled",
  [
    ([0, 8], 16, True),  # aligned disjoint control
    ([0, 0], 9, True),  # #831: same offset, unaligned record stride 9
    ([1, 1], 9, True),  # #831: unaligned offset 1, record stride 9
    ([0, 0], 16, True),  # aligned same offset, live zero-copy
    ([1, 1], 16, True),  # unaligned base offset, aligned record stride 16
    ([0, 4], 16, False),  # unrepresentable ABI overlap (4 % 8 != 0) -> safe fallback
    ([0, 1], 10, False),  # unrepresentable ABI overlap (1 % 8 != 0) -> safe fallback
  ],
)
def test_alias_visibility_both_directions_831(offsets, size, expect_compiled):
  dt = np.dtype({"names": ["val", "r"], "formats": ["f8", "u8"], "offsets": offsets, "itemsize": size})

  # Forward direction: write f8, read u8 (cold + warm + sentinel padding preservation)
  actual = _seeded_structured(4, dt)
  expected = actual.copy()
  for value in (42.0, 3.25, -0.0):
    _, _, fix = _write_f8_read_u8._prepare((actual, actual.view(), value), {}, "c", allow_fallback=True)
    assert (fix is not _PYTHON_FALLBACK) is expect_compiled
    expected["val"][1] = value
    seen = _write_f8_read_u8(actual, actual.view(), value)
    assert int(seen) == int(expected["r"][1])
    assert actual.tobytes() == expected.tobytes()

  # Reverse direction: write u8 (including signaling NaN bit pattern), read f8
  actual_rev = _seeded_structured(4, dt, seed_mul=29, seed_add=7)
  expected_rev = actual_rev.copy()
  for bits in (np.uint64(0x4045000000000000), np.uint64(0xBFF8000000000000), np.uint64(0x7FF0000000000001)):
    _, _, fix = _write_u8_read_f8._prepare((actual_rev, actual_rev.view(), bits), {}, "c", allow_fallback=True)
    assert (fix is not _PYTHON_FALLBACK) is expect_compiled
    expected_rev["r"][1] = bits
    seen_f = _write_u8_read_f8(actual_rev, actual_rev.view(), bits)
    assert np.float64(seen_f).tobytes() == np.float64(expected_rev["val"][1]).tobytes()
    assert actual_rev.tobytes() == expected_rev.tobytes()


def test_alias_writeback_deduplicated_once_831(monkeypatch):
  """Write back each changed span once even when aliased views are passed as separate args."""
  dt = np.dtype({"names": ["val", "r"], "formats": ["f8", "u8"], "offsets": [1, 1], "itemsize": 9})
  actual = _seeded_structured(3, dt)
  expected = actual.copy()

  copyto_calls: list[tuple[tuple[int, ...], np.dtype]] = []
  orig_copyto = np.copyto

  def spy_copyto(dst, src, *args, **kwargs):
    copyto_calls.append((dst.shape, dst.dtype))
    return orig_copyto(dst, src, *args, **kwargs)

  monkeypatch.setattr(np, "copyto", spy_copyto)
  for value in (42.0, 3.25):
    copyto_calls.clear()
    expected["val"][1] = value
    seen = _write_f8_read_u8(actual, actual.view(), value)
    assert int(seen) == int(expected["r"][1])
    assert actual.tobytes() == expected.tobytes()
    assert len(copyto_calls) == 1

  # Both overlapping fields written on the same byte span: still writes back once!
  @par.jit(backend="c")
  def write_both_same_span(a, b, v0, u1):
    a["val"][0] = v0
    b["r"][1] = u1
    return a["r"][0], b["val"][1]

  actual2 = _seeded_structured(3, dt)
  expected2 = actual2.copy()
  copyto_calls.clear()
  u1 = np.uint64(0x400A000000000000)  # 3.25
  expected2["val"][0] = 42.0
  expected2["r"][1] = u1
  r0, f1 = write_both_same_span(actual2, actual2.view(), 42.0, u1)
  assert int(r0) == int(expected2["r"][0])
  assert float(f1) == float(expected2["val"][1]) == 3.25
  assert actual2.tobytes() == expected2.tobytes()
  assert len(copyto_calls) == 1


def test_transitive_three_field_overlap_and_negative_stride_831():
  """Transitive overlap across three fields (`lo`-[1..5), `hi`-[5..9), `wide`-[1..9))
  including a negative-stride view compiles natively and matches NumPy bytes exactly."""

  @par.jit(backend="c")
  def write_halves_read_wide(a, b, c_rev, lo_v, hi_v):
    b["lo"][1] = lo_v
    c_rev["hi"][2] = hi_v  # len=4 -> c_rev[2] aliases record 1!
    return a["wide"][1]

  @par.jit(backend="c")
  def write_wide_read_halves(a, b, c_rev, v):
    a["wide"][1] = v
    return b["lo"][1], c_rev["hi"][2]

  dt = np.dtype({"names": ["wide", "lo", "hi"], "formats": ["f8", "u4", "u4"], "offsets": [1, 1, 5], "itemsize": 11})
  actual = _seeded_structured(4, dt)
  expected = actual.copy()
  for fv in (42.0, -123.625):
    bits = int(np.float64(fv).view(np.uint64))
    lo_v = np.uint32(bits & 0xFFFFFFFF)
    hi_v = np.uint32(bits >> 32)
    _, _, fix = write_halves_read_wide._prepare(
      (actual, actual.view(), actual[::-1], lo_v, hi_v), {}, "c", allow_fallback=True
    )
    assert fix is not _PYTHON_FALLBACK
    seen = write_halves_read_wide(actual, actual.view(), actual[::-1], lo_v, hi_v)
    want = write_halves_read_wide.fn(expected, expected.view(), expected[::-1], lo_v, hi_v)
    assert float(seen) == float(want) == fv
    assert actual.tobytes() == expected.tobytes()

  for fv in (7.5, 99.125):
    _, _, fix = write_wide_read_halves._prepare((actual, actual.view(), actual[::-1], fv), {}, "c", allow_fallback=True)
    assert fix is not _PYTHON_FALLBACK
    seen_lo, seen_hi = write_wide_read_halves(actual, actual.view(), actual[::-1], fv)
    want_lo, want_hi = write_wide_read_halves.fn(expected, expected.view(), expected[::-1], fv)
    assert (int(seen_lo), int(seen_hi)) == (int(want_lo), int(want_hi))
    assert actual.tobytes() == expected.tobytes()


def test_mixed_live_ndarray_and_deferred_copy_overlap_831():
  """A directly representable leaf (e.g. `u1` subarray or `u1` byte field) overlapping an
  unaligned `_DeferredCopy` leaf shares one aligned span, while disjoint fields stay untouched."""

  @par.jit(backend="c")
  def write_val_read_raw(a, b, value):
    a["val"][1] = value
    return b["raw"][1, 8]

  @par.jit(backend="c")
  def write_raw_read_val(a, b, byte_val):
    a["raw"][1, 8] = byte_val
    return b["val"][1]

  dt_raw = np.dtype({"names": ["raw", "val"], "formats": [("u1", (9,)), "f8"], "offsets": [0, 1], "itemsize": 9})
  actual = _seeded_structured(3, dt_raw)
  expected = actual.copy()
  for fv in (42.0, -3.25):
    _, _, fix = write_val_read_raw._prepare((actual, actual.view(), fv), {}, "c", allow_fallback=True)
    assert fix is not _PYTHON_FALLBACK
    seen = write_val_read_raw(actual, actual.view(), fv)
    want = write_val_read_raw.fn(expected, expected.view(), fv)
    assert int(seen) == int(want)
    assert actual.tobytes() == expected.tobytes()

  for bv in (np.uint8(0x40), np.uint8(0xC0)):
    _, _, fix = write_raw_read_val._prepare((actual, actual.view(), bv), {}, "c", allow_fallback=True)
    assert fix is not _PYTHON_FALLBACK
    seen = write_raw_read_val(actual, actual.view(), bv)
    want = write_raw_read_val.fn(expected, expected.view(), bv)
    assert np.float64(seen).tobytes() == np.float64(want).tobytes()
    assert actual.tobytes() == expected.tobytes()

  # Overlapping component (`val`, `b7`) alongside a DISJOINT live mutated field (`tag` @ offset 8)
  @par.jit(backend="c")
  def write_overlap_and_disjoint_tag(a, value, tag_val):
    a["val"][1] = value
    a["tag"][1] = tag_val
    return a["b7"][1]

  dt_tag = np.dtype({"names": ["val", "b7", "tag"], "formats": ["f8", "u1", "u1"], "offsets": [0, 7, 8], "itemsize": 9})
  act_t = _seeded_structured(3, dt_tag)
  exp_t = act_t.copy()
  for fv, tv in ((42.0, np.uint8(0x99)), (3.25, np.uint8(0x33))):
    seen = write_overlap_and_disjoint_tag(act_t, fv, tv)
    want = write_overlap_and_disjoint_tag.fn(exp_t, fv, tv)
    assert int(seen) == int(want)
    assert act_t.tobytes() == exp_t.tobytes()


@pytest.mark.parametrize("size", [9, 12, 16])
@pytest.mark.parametrize("use_kwargs", [False, True])
def test_packed_overlapping_writeback_preserved_on_exception_886(size, use_kwargs):
  """Regression for #886: runtime exceptions flush earlier writes to packed structured spans
  and preserve padding bytes and original exception notes across cold/warm/recovery calls."""

  @par.jit(backend="c")
  def write_then_check(a, ok):
    a["val"][1] = 42.0
    a["tag"][1] = 17
    assert ok, "stop_after"
    return a["b7"][1]

  @par.jit(backend="c")
  def check_then_write(a, ok):
    assert ok, "stop_before"
    a["val"][1] = 42.0
    a["tag"][1] = 17
    return a["b7"][1]

  dt = np.dtype({"names": ["val", "b7", "tag"], "formats": ["f8", "u1", "u1"], "offsets": [0, 7, 8], "itemsize": size})

  # 1. Check AFTER stores: cold and warm failures preserve exact backing bytes (including padding) and notes.
  for _call in ("cold", "warm"):
    act = _seeded_structured(3, dt)
    exp = act.copy()
    with pytest.raises(AssertionError, match="stop_after"):
      write_then_check.fn(exp, False)
    with pytest.raises(AssertionError, match="stop_after") as jit_exc:
      if use_kwargs:
        write_then_check(act, ok=False)
      else:
        write_then_check(act, False)
    assert jit_exc.value.args == ("stop_after",)
    assert getattr(jit_exc.value, "__notes__", ())
    assert act.tobytes() == exp.tobytes()

  # 2. Check BEFORE stores: cold and warm failures leave all backing bytes untouched.
  for _call in ("cold", "warm"):
    act = _seeded_structured(3, dt)
    exp = act.copy()
    with pytest.raises(AssertionError, match="stop_before"):
      check_then_write.fn(exp, False)
    with pytest.raises(AssertionError, match="stop_before") as jit_exc:
      if use_kwargs:
        check_then_write(act, ok=False)
      else:
        check_then_write(act, False)
    assert getattr(jit_exc.value, "__notes__", ())
    assert act.tobytes() == exp.tobytes()

  # 3. Successful call after earlier failures commits cleanly and matches Python byte-for-byte.
  act_ok = _seeded_structured(3, dt)
  exp_ok = act_ok.copy()
  got_b7 = write_then_check(act_ok, ok=True) if use_kwargs else write_then_check(act_ok, True)
  want_b7 = write_then_check.fn(exp_ok, True)
  assert int(got_b7) == int(want_b7)
  assert act_ok.tobytes() == exp_ok.tobytes()


def test_2d_subarray_single_element_and_partial_overlap_cases_831():
  """Cover 2-D transposed views, overlapping subarray fields, shape=(1,), same-dtype partial
  overlap, non-native endianness, read-only overlapping controls, and multicore backend."""

  # 1. 2-D transposed views with unaligned offset & itemsize=9
  @par.jit(backend="c")
  def wr_2d(a, b, value):
    a["val"][1, 2] = value
    return b["r"][2, 1]

  dt9 = np.dtype({"names": ["val", "r"], "formats": ["f8", "u8"], "offsets": [1, 1], "itemsize": 9})
  act2d = _seeded_structured((3, 4), dt9)
  exp2d = act2d.copy()
  for fv in (42.0, -7.25):
    _, _, fix = wr_2d._prepare((act2d, act2d.T, fv), {}, "c", allow_fallback=True)
    assert fix is not _PYTHON_FALLBACK
    seen = wr_2d(act2d, act2d.T, fv)
    want = wr_2d.fn(exp2d, exp2d.T, fv)
    assert int(seen) == int(want)
    assert act2d.tobytes() == exp2d.tobytes()

  # 2. Subarray field overlapping two scalar fields (itemsize=17)
  @par.jit(backend="c")
  def wr_subarr(a, b, value):
    a["vec"][1, 1] = value
    return b["y"][1]

  dt_sub = np.dtype(
    {"names": ["vec", "x", "y"], "formats": [("f8", (2,)), "u8", "u8"], "offsets": [0, 0, 8], "itemsize": 17}
  )
  act_s = _seeded_structured(3, dt_sub)
  exp_s = act_s.copy()
  for fv in (42.0, 3.25):
    _, _, fix = wr_subarr._prepare((act_s, act_s.view(), fv), {}, "c", allow_fallback=True)
    assert fix is not _PYTHON_FALLBACK
    seen = wr_subarr(act_s, act_s.view(), fv)
    want = wr_subarr.fn(exp_s, exp_s.view(), fv)
    assert int(seen) == int(want)
    assert act_s.tobytes() == exp_s.tobytes()

  # 3. Single-element shape=(1,) with unaligned offset [1, 1], itemsize=9
  @par.jit(backend="c")
  def wr_len1(a, b, value):
    a["val"][0] = value
    return b["r"][0]

  act1 = _seeded_structured(1, dt9)
  exp1 = act1.copy()
  for fv in (42.0, 3.25):
    seen = wr_len1(act1, act1.view(), fv)
    want = wr_len1.fn(exp1, exp1.view(), fv)
    assert int(seen) == int(want)
    assert act1.tobytes() == exp1.tobytes()

  # 4. Same-dtype partial overlap (f8 @ 0 and f8 @ 4, itemsize=12) -> safe fallback, never stale!
  @par.jit(backend="c")
  def wr_same_partial(a, b, value):
    a["x"][1] = value
    return b["y"][1]

  dt_sp = np.dtype({"names": ["x", "y"], "formats": ["f8", "f8"], "offsets": [0, 4], "itemsize": 12})
  act_sp = _seeded_structured(3, dt_sp)
  exp_sp = act_sp.copy()
  for fv in (42.0, 3.25):
    seen = wr_same_partial(act_sp, act_sp.view(), fv)
    want = wr_same_partial.fn(exp_sp, exp_sp.view(), fv)
    assert np.float64(seen).tobytes() == np.float64(want).tobytes()
    assert act_sp.tobytes() == exp_sp.tobytes()

  # 5. Non-native endian overlapping native endian -> safe fallback, exact bytes!
  dt_end = np.dtype({"names": ["val", "r"], "formats": [">f8", "<u8"], "offsets": [0, 0], "itemsize": 9})
  act_e = _seeded_structured(3, dt_end)
  exp_e = act_e.copy()
  for fv in (42.0, 3.25):
    seen = _write_f8_read_u8(act_e, act_e.view(), fv)
    want = _write_f8_read_u8.fn(exp_e, exp_e.view(), fv)
    assert int(seen) == int(want)
    assert act_e.tobytes() == exp_e.tobytes()

  # 6. Read-only function on an unrepresentable overlap STILL compiles natively!
  @par.jit(backend="c")
  def read_only_unrep(a, b):
    return a["val"][1], b["r"][1]

  dt_unrep = np.dtype({"names": ["val", "r"], "formats": ["f8", "u8"], "offsets": [0, 4], "itemsize": 16})
  act_u = _seeded_structured(3, dt_unrep)
  act_u["val"][1] = 42.0
  _, _, fix = read_only_unrep._prepare((act_u, act_u.view()), {}, "c", allow_fallback=True)
  assert fix is not _PYTHON_FALLBACK
  got_f, got_u = read_only_unrep(act_u, act_u.view())
  assert float(got_f) == float(act_u["val"][1]) and int(got_u) == int(act_u["r"][1])

  # 7. Read-only view aliasing a writable view preserves writeability checks!
  ro = act1.view()
  ro.setflags(write=False)
  seen_ro = wr_len1(act1, ro, 19.5)
  assert int(seen_ro) == int(np.float64(19.5).view(np.uint64))
  with pytest.raises(ValueError, match="read-only"):
    wr_len1(ro, act1, 1.0)

  # 8. Multicore backend parity
  @par.jit(backend="multicore")
  def wr_multicore(a, b, value):
    a["val"][1] = value
    return b["r"][1]

  act_mc = _seeded_structured(4, dt9)
  exp_mc = act_mc.copy()
  for fv in (42.0, 3.25):
    seen_mc = wr_multicore(act_mc, act_mc.view(), fv)
    want_mc = wr_multicore.fn(exp_mc, exp_mc.view(), fv)
    assert int(seen_mc) == int(want_mc)
    assert act_mc.tobytes() == exp_mc.tobytes()


_GLOBAL_ALIAS_REC: np.ndarray | None = None


@par.jit(backend="c")
def _write_arg_read_global(a, value):
  a["val"][1] = value
  return _GLOBAL_ALIAS_REC["r"][1]


def test_global_and_closure_overlapping_structured_fields_831():
  """Overlapping structured fields across argument + implicit global or closure cell stay exact."""
  global _GLOBAL_ALIAS_REC
  dt = np.dtype({"names": ["val", "r"], "formats": ["f8", "u8"], "offsets": [1, 1], "itemsize": 9})
  _GLOBAL_ALIAS_REC = _seeded_structured(3, dt)
  exp_g = _GLOBAL_ALIAS_REC.copy()
  try:
    for fv in (42.0, 3.25):
      seen = _write_arg_read_global(_GLOBAL_ALIAS_REC, fv)
      exp_g["val"][1] = fv
      assert int(seen) == int(exp_g["r"][1])
      assert _GLOBAL_ALIAS_REC.tobytes() == exp_g.tobytes()
  finally:
    _GLOBAL_ALIAS_REC = None

  # Closure-captured structured array aliasing explicit argument
  closed = _seeded_structured(3, dt)
  exp_c = closed.copy()

  @par.jit(backend="c")
  def write_arg_read_closure(a, value):
    a["val"][1] = value
    return closed["r"][1]

  for fv in (42.0, 3.25):
    seen = write_arg_read_closure(closed, fv)
    exp_c["val"][1] = fv
    assert int(seen) == int(exp_c["r"][1])
    assert closed.tobytes() == exp_c.tobytes()
