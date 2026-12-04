"""Tests for Parakeet's compile-time and runtime error diagnostics.

Locks in four diagnostic guarantees:
1. Compile-time ``SourceLocation`` frames, caret alignment, hints, and
   ``while compiling ...`` context notes attached by ``api.py``.
2. Multi-frame ``call_chain`` stacks (outermost-first on the exception,
   innermost-to-outermost ``called from`` unwinding in ``str(exc)``).
3. Early, loud compile-time rejection of unsupported syntax and semantics
   before native backend code generation runs.
4. Runtime exceptions raised by compiled CPU code carry the standard Python
   exception class plus ``__notes__`` pointing back to the offending Python
   source file, line number, function name, and source line.
"""

from __future__ import annotations

import inspect
import os

import numpy as np
import pytest

import parakeet as par
from parakeet.api import get_backend
from parakeet.errors import (
  CompileError,
  InternalError,
  SourceLocation,
  StaticValueError,
  TypeInferenceError,
  UnsupportedError,
)


# ---------------------------------------------------------------------------
# Diagnostic inspection helpers
# ---------------------------------------------------------------------------


def _line_of(fn, snippet: str) -> int:
  """Return the exact 1-based line number of ``snippet`` inside ``fn``."""
  raw_fn = getattr(fn, "fn", fn)
  lines, first_lineno = inspect.getsourcelines(raw_fn)
  matches = [first_lineno + idx for idx, line in enumerate(lines) if snippet in line]
  assert len(matches) == 1, f"expected 1 match for {snippet!r} in {raw_fn.__name__}, found {matches}"
  return matches[0]


def _caret_underlined_text(rendered: str, source_snippet: str) -> str:
  """Extract the substring directly underlined by the ``^`` caret line."""
  lines = rendered.splitlines()
  for idx, line in enumerate(lines):
    if source_snippet in line and idx + 1 < len(lines):
      caret_line = lines[idx + 1]
      first = caret_line.find("^")
      if first != -1:
        last = caret_line.rfind("^")
        assert set(caret_line[first : last + 1]) == {"^"}, f"non-contiguous carets: {caret_line!r}"
        return line[first : last + 1]
  raise AssertionError(f"could not find source line {source_snippet!r} followed by a caret in:\n{rendered}")


def _assert_compile_frame(
  exc: CompileError,
  *,
  fn,
  snippet: str,
  expected_underlined: str | None = None,
) -> None:
  """Assert ``exc.location`` and rendered frame + caret accurately match ``snippet`` in ``fn``."""
  raw_fn = getattr(fn, "fn", fn)
  expected_lineno = _line_of(raw_fn, snippet)
  loc = exc.location
  assert isinstance(loc, SourceLocation)
  assert os.path.samefile(loc.filename, __file__)
  assert loc.lineno == expected_lineno
  assert loc.function == raw_fn.__name__

  rendered = str(exc)
  expected_header = f'  File "{loc.filename}", line {expected_lineno}, in {raw_fn.__name__}'
  assert expected_header in rendered
  assert snippet.strip() in rendered
  underlined = _caret_underlined_text(rendered, snippet.strip())
  assert underlined, f"caret did not underline anything in:\n{rendered}"
  if expected_underlined is not None:
    assert underlined == expected_underlined


def _assert_compile_note(exc: BaseException, fn_name: str) -> None:
  """Assert ``api.py`` attached the ``while compiling <fn>(...)`` note."""
  notes = getattr(exc, "__notes__", [])
  assert any(n.startswith("while compiling ") and fn_name in n for n in notes), (
    f"expected 'while compiling ...{fn_name}...' in __notes__, got {notes!r}"
  )


def _assert_runtime_note(exc: BaseException, *, fn, snippet: str) -> None:
  """Assert a runtime exception from compiled code carries the source-location note."""
  raw_fn = getattr(fn, "fn", fn)
  expected_lineno = _line_of(raw_fn, snippet)
  notes = getattr(exc, "__notes__", [])
  expected_prefix = f"raised by compiled code at {__file__}:{expected_lineno} (in {raw_fn.__name__})"
  assert any(expected_prefix in n for n in notes), f"expected {expected_prefix!r} in __notes__, got {notes!r}"
  assert any(snippet.strip() in n for n in notes), (
    f"expected offending source line {snippet.strip()!r} in __notes__, got {notes!r}"
  )


# ---------------------------------------------------------------------------
# 1. Compile-time SourceLocation frames, carets, hints & compile notes
# ---------------------------------------------------------------------------


@par.jit(backend="c")
def _unsupported_print_fn(x):
  y = x + 1.0
  print(y)
  return y


@par.jit(backend="c")
def _unsupported_try_fn(x):
  try:
    return x[0]
  except IndexError:
    return 0.0


@par.jit(backend="c")
def _unsupported_recursive_fn(n):
  if n <= 0:
    return 0
  return n + _unsupported_recursive_fn(n - 1)


@par.jit(backend="c")
def _type_error_array_truth_fn(x):
  if x:
    return 1.0
  return 0.0


@par.jit(backend="c")
def _type_error_float_index_fn(x, idx):
  return x[idx]


@par.jit(backend="c")
def _static_error_runtime_axis_fn(x):
  ax = int(x[0])
  return np.sum(x, axis=ax)


@par.jit(backend="c")
def _static_error_zero_slice_step_fn(x):
  return x[::0]


@par.jit(backend="c")
def _static_error_runtime_shape_array_fn(shape_arr):
  return np.zeros(shape_arr)


def test_compile_time_unsupported_error_frame_caret_hint_and_note():
  with pytest.raises(UnsupportedError) as info:
    _unsupported_print_fn(np.ones(4, dtype=np.float64))
  exc = info.value
  _assert_compile_frame(exc, fn=_unsupported_print_fn, snippet="print(y)", expected_underlined="print(y)")
  assert exc.hint is not None
  assert f"hint: {exc.hint}" in str(exc)
  assert "print" in exc.hint
  _assert_compile_note(exc, "_unsupported_print_fn")


def test_compile_time_unsupported_try_statement_frame_and_caret():
  with pytest.raises(UnsupportedError) as info:
    _unsupported_try_fn(np.ones(4, dtype=np.float64))
  exc = info.value
  _assert_compile_frame(exc, fn=_unsupported_try_fn, snippet="try:")
  assert exc.hint is None
  assert "\nhint:" not in str(exc)
  _assert_compile_note(exc, "_unsupported_try_fn")


def test_compile_time_unsupported_recursion_hint():
  with pytest.raises(UnsupportedError) as info:
    _unsupported_recursive_fn(5)
  exc = info.value
  _assert_compile_frame(
    exc,
    fn=_unsupported_recursive_fn,
    snippet="_unsupported_recursive_fn(n - 1)",
    expected_underlined="_unsupported_recursive_fn(n - 1)",
  )
  assert exc.hint is not None
  assert f"hint: {exc.hint}" in str(exc)
  assert "recursion" in exc.hint
  _assert_compile_note(exc, "_unsupported_recursive_fn")


def test_compile_time_type_inference_error_frame_caret_hint_and_note():
  with pytest.raises(TypeInferenceError) as info:
    _type_error_array_truth_fn(np.ones(4, dtype=np.float64))
  exc = info.value
  assert isinstance(exc, TypeError)
  _assert_compile_frame(exc, fn=_type_error_array_truth_fn, snippet="if x:", expected_underlined="x")
  assert exc.hint is not None
  assert f"hint: {exc.hint}" in str(exc)
  assert "np.any" in exc.hint
  _assert_compile_note(exc, "_type_error_array_truth_fn")


def test_compile_time_type_inference_error_float_index_frame_and_caret():
  with pytest.raises(TypeInferenceError) as info:
    _type_error_float_index_fn(np.ones(4, dtype=np.float64), np.array([0.5, 1.5], dtype=np.float64))
  exc = info.value
  assert isinstance(exc, TypeError)
  _assert_compile_frame(exc, fn=_type_error_float_index_fn, snippet="return x[idx]", expected_underlined="x[idx]")
  assert exc.hint is None
  assert "\nhint:" not in str(exc)
  _assert_compile_note(exc, "_type_error_float_index_fn")


def test_compile_time_static_value_error_frame_caret_hint_and_note():
  with pytest.raises(StaticValueError) as info:
    _static_error_runtime_axis_fn(np.zeros(4, dtype=np.float64))
  exc = info.value
  assert isinstance(exc, ValueError)
  _assert_compile_frame(
    exc,
    fn=_static_error_runtime_axis_fn,
    snippet="return np.sum(x, axis=ax)",
    expected_underlined="np.sum(x, axis=ax)",
  )
  assert exc.hint is not None
  assert f"hint: {exc.hint}" in str(exc)
  assert "literal" in exc.hint
  _assert_compile_note(exc, "_static_error_runtime_axis_fn")


def test_compile_time_static_value_error_zero_step_and_shape_hint():
  with pytest.raises(StaticValueError) as step_info:
    _static_error_zero_slice_step_fn(np.arange(6, dtype=np.float64))
  _assert_compile_frame(
    step_info.value,
    fn=_static_error_zero_slice_step_fn,
    snippet="return x[::0]",
    expected_underlined="x[::0]",
  )
  _assert_compile_note(step_info.value, "_static_error_zero_slice_step_fn")

  with pytest.raises(StaticValueError) as shape_info:
    _static_error_runtime_shape_array_fn(np.array([2, 3], dtype=np.int64))
  shape_exc = shape_info.value
  _assert_compile_frame(
    shape_exc,
    fn=_static_error_runtime_shape_array_fn,
    snippet="return np.zeros(shape_arr)",
    expected_underlined="np.zeros(shape_arr)",
  )
  assert shape_exc.hint is not None
  assert f"hint: {shape_exc.hint}" in str(shape_exc)
  _assert_compile_note(shape_exc, "_static_error_runtime_shape_array_fn")


def test_compile_error_str_section_order():
  """``str(CompileError)`` renders message, optional hint, location frame, then call chain."""
  loc_inner = SourceLocation(__file__, 10, 2, 10, "inner")
  loc_mid = SourceLocation(__file__, 20, 2, 10, "middle")
  loc_outer = SourceLocation(__file__, 30, 2, 10, "outer")
  err = UnsupportedError(
    "boom",
    location=loc_inner,
    call_chain=(loc_outer, loc_mid),
    hint="try something else",
  )
  rendered = str(err)
  pos_msg = rendered.index("boom")
  pos_hint = rendered.index("hint: try something else")
  pos_inner = rendered.index("in inner")
  pos_called_1 = rendered.index("called from", pos_inner)
  pos_mid = rendered.index("in middle", pos_called_1)
  pos_called_2 = rendered.index("called from", pos_mid)
  pos_outer = rendered.index("in outer", pos_called_2)
  assert pos_msg < pos_hint < pos_inner < pos_called_1 < pos_mid < pos_called_2 < pos_outer


# ---------------------------------------------------------------------------
# 2. Multi-frame call_chain stacks ("called from")
# ---------------------------------------------------------------------------


def _chain_unsupported_inner(z):
  print(z)
  return z + 1.0


def _chain_unsupported_middle(y):
  return _chain_unsupported_inner(y * 2.0)


def _chain_unsupported_outer(x):
  return _chain_unsupported_middle(x + 1.0)


def _chain_type_inner(z, idx):
  return z[idx]


def _chain_type_middle(y, idx):
  return _chain_type_inner(y + 1.0, idx)


def _chain_type_outer(x, idx):
  return _chain_type_middle(x * 2.0, idx)


def _chain_static_inner(z):
  ax = int(z[0])
  return np.sum(z, axis=ax)


def _chain_static_middle(y):
  return _chain_static_inner(y + 1.0)


def _chain_static_outer(x):
  return _chain_static_middle(x * 2.0)


def _chain_gen_inner(z):
  yield z[0]


def _chain_gen_middle(y):
  return _chain_gen_inner(y)


def _chain_gen_outer(x):
  return _chain_gen_middle(x)


def _assert_three_frame_chain(
  exc: CompileError,
  *,
  outer_fn,
  middle_fn,
  inner_fn,
  outer_call_snippet: str,
  middle_call_snippet: str,
  inner_snippet: str,
) -> None:
  """Assert 3-level ``outer -> middle -> inner`` location, call_chain, and unwinding order."""
  assert exc.location is not None
  assert exc.location.function == inner_fn.__name__
  assert exc.location.lineno == _line_of(inner_fn, inner_snippet)
  assert os.path.samefile(exc.location.filename, __file__)

  assert len(exc.call_chain) == 2
  assert [site.function for site in exc.call_chain] == [outer_fn.__name__, middle_fn.__name__]
  assert exc.call_chain[0].lineno == _line_of(outer_fn, outer_call_snippet)
  assert exc.call_chain[1].lineno == _line_of(middle_fn, middle_call_snippet)
  assert all(os.path.samefile(site.filename, __file__) for site in exc.call_chain)

  rendered = str(exc)
  pos_inner = rendered.index(f"in {inner_fn.__name__}")
  pos_called_mid = rendered.index("called from", pos_inner)
  pos_mid = rendered.index(f"in {middle_fn.__name__}", pos_called_mid)
  pos_called_outer = rendered.index("called from", pos_mid)
  pos_outer = rendered.index(f"in {outer_fn.__name__}", pos_called_outer)
  assert pos_inner < pos_called_mid < pos_mid < pos_called_outer < pos_outer

  # Each frame carries its source snippet and a caret underneath it.
  assert _caret_underlined_text(rendered, inner_snippet.strip())
  assert _caret_underlined_text(rendered, middle_call_snippet.strip())
  assert _caret_underlined_text(rendered, outer_call_snippet.strip())
  _assert_compile_note(exc, outer_fn.__name__)


def test_call_chain_three_levels_unsupported_error():
  jitted = par.jit(_chain_unsupported_outer, backend="c")
  with pytest.raises(UnsupportedError) as info:
    jitted(np.ones(4, dtype=np.float64))
  _assert_three_frame_chain(
    info.value,
    outer_fn=_chain_unsupported_outer,
    middle_fn=_chain_unsupported_middle,
    inner_fn=_chain_unsupported_inner,
    outer_call_snippet="_chain_unsupported_middle(x + 1.0)",
    middle_call_snippet="_chain_unsupported_inner(y * 2.0)",
    inner_snippet="print(z)",
  )


def test_call_chain_three_levels_type_inference_error():
  jitted = par.jit(_chain_type_outer, backend="c")
  with pytest.raises(TypeInferenceError) as info:
    jitted(np.ones(4, dtype=np.float64), np.array([0.5, 1.5], dtype=np.float64))
  _assert_three_frame_chain(
    info.value,
    outer_fn=_chain_type_outer,
    middle_fn=_chain_type_middle,
    inner_fn=_chain_type_inner,
    outer_call_snippet="_chain_type_middle(x * 2.0, idx)",
    middle_call_snippet="_chain_type_inner(y + 1.0, idx)",
    inner_snippet="return z[idx]",
  )


def test_call_chain_three_levels_static_value_error():
  jitted = par.jit(_chain_static_outer, backend="c")
  with pytest.raises(StaticValueError) as info:
    jitted(np.zeros(4, dtype=np.float64))
  exc = info.value
  assert exc.hint is not None
  assert f"hint: {exc.hint}" in str(exc)
  _assert_three_frame_chain(
    exc,
    outer_fn=_chain_static_outer,
    middle_fn=_chain_static_middle,
    inner_fn=_chain_static_inner,
    outer_call_snippet="_chain_static_middle(x * 2.0)",
    middle_call_snippet="_chain_static_inner(y + 1.0)",
    inner_snippet="return np.sum(z, axis=ax)",
  )


def test_call_chain_nested_local_outer_middle_inner():
  """3-level local call chain (outer -> middle -> inner) unwinds innermost-to-outermost."""

  def inner(z):
    try:
      return z[0]
    except IndexError:
      return 0.0

  def middle(y):
    return inner(y + 1.0)

  @par.jit(backend="c")
  def outer(x):
    return middle(x * 2.0)

  with pytest.raises(UnsupportedError) as info:
    outer(np.ones(4, dtype=np.float64))
  _assert_three_frame_chain(
    info.value,
    outer_fn=outer.fn,
    middle_fn=middle,
    inner_fn=inner,
    outer_call_snippet="middle(x * 2.0)",
    middle_call_snippet="inner(y + 1.0)",
    inner_snippet="try:",
  )


def test_call_chain_generator_callee_attaches_caller_location():
  """Calling a generator helper from nested functions attaches the call site and outer chain."""
  jitted = par.jit(_chain_gen_outer, backend="c")
  with pytest.raises(UnsupportedError, match="generator or coroutine") as info:
    jitted(np.ones(4, dtype=np.float64))
  exc = info.value
  assert exc.location is not None
  assert exc.location.function == "_chain_gen_middle"
  assert exc.location.lineno == _line_of(_chain_gen_middle, "_chain_gen_inner(y)")
  assert [site.function for site in exc.call_chain] == ["_chain_gen_outer"]
  rendered = str(exc)
  assert rendered.index("in _chain_gen_middle") < rendered.index("called from") < rendered.index("in _chain_gen_outer")


# ---------------------------------------------------------------------------
# 3. Early / loud syntax & semantic rejections (before native codegen)
# ---------------------------------------------------------------------------

_HOST_DICT = {"a": 1.0}


def _reject_try_except(x):
  try:
    return x[0]
  except IndexError:
    return 0.0


def _reject_generator(x):
  for i in range(len(x)):
    yield x[i]


def _reject_eval(x):
  return eval("1 + 2") + x


def _reject_global_dict_mutation(x):
  _HOST_DICT["b"] = 2.0
  return x


def _reject_incompatible_dtype_op(x):
  return x + "not_a_number"


def _reject_incompatible_branch_rank(flag, x_1d, x_2d):
  if flag:
    out = x_1d
  else:
    out = x_2d
  return out


def _reject_static_broadcast_mismatch(x):
  return np.zeros(3) + np.zeros(4)


def _reject_non_static_axis(x):
  ax = int(x[0])
  return np.sum(x, axis=ax)


def _reject_non_static_shape(shape_arr):
  return np.zeros(shape_arr)


def _reject_multiple_unknown_reshape_dims(x):
  return x.reshape((-1, -1))


@pytest.mark.parametrize(
  ("fn", "args", "expected_exc"),
  [
    (_reject_try_except, (np.ones(4),), UnsupportedError),
    (_reject_generator, (np.ones(4),), UnsupportedError),
    (_reject_eval, (np.ones(4),), UnsupportedError),
    (_reject_global_dict_mutation, (np.ones(4),), UnsupportedError),
    (_reject_incompatible_dtype_op, (np.ones(4),), TypeInferenceError),
    (_reject_incompatible_branch_rank, (True, np.ones(4), np.ones((2, 2))), CompileError),
    (_reject_static_broadcast_mismatch, (np.ones(4),), TypeInferenceError),
    (_reject_non_static_axis, (np.zeros(4),), StaticValueError),
    (_reject_non_static_shape, (np.array([2, 3], dtype=np.int64),), StaticValueError),
    (_reject_multiple_unknown_reshape_dims, (np.ones(6),), StaticValueError),
  ],
)
def test_early_compile_time_rejection_before_native_codegen(monkeypatch, fn, args, expected_exc):
  """Unsupported syntax and semantic errors fail during elaboration before C codegen runs."""
  c_backend = get_backend("c")

  def _fail_if_codegen_runs(*_a, **_kw):
    raise AssertionError("native backend build() must not run for compile-time rejections")

  monkeypatch.setattr(c_backend, "build", _fail_if_codegen_runs)
  before_dict = dict(_HOST_DICT)

  jitted = par.jit(fn, backend="c")
  with pytest.raises(expected_exc) as info:
    jitted(*args)

  exc = info.value
  assert isinstance(exc, CompileError)
  assert not isinstance(exc, InternalError)
  assert str(exc).strip()
  _assert_compile_note(exc, fn.__name__)
  assert jitted.specializations == []
  assert _HOST_DICT == before_dict


# ---------------------------------------------------------------------------
# 4. Runtime compiled error notes (__notes__) on CPU backend
# ---------------------------------------------------------------------------


def _rt_oob_index(x, i):
  return x[i]


def _rt_broadcast_add(a, b):
  return a + b


def _rt_reshape_explicit(x, r, c):
  return x.reshape((r, c))


def _rt_reshape_inferred(x, k):
  return x.reshape((-1, k))


def _rt_assert_positive(x):
  assert x[0] > 0.0, "input must be positive"
  return x[0] * 2.0


def _rt_int_floordiv(a, b):
  return a // b


def _rt_float_truediv(a, b):
  return a / b


def _rt_explicit_raise(x, bad):
  if bad:
    raise ValueError("explicit runtime rejection")
  return x + 1.0


def _rt_oob_helper(arr, idx):
  return arr[idx] * 3.0


def _rt_oob_caller(arr, idx):
  return _rt_oob_helper(arr, idx) + 1.0


@pytest.mark.parametrize("bad_index", [4, 10, -5])
def test_runtime_out_of_bounds_index_error_note(bad_index):
  jitted = par.jit(_rt_oob_index, backend="c")
  x = np.arange(4, dtype=np.float64)
  assert jitted(x, 2) == 2.0

  with pytest.raises(IndexError) as info:
    jitted(x, bad_index)
  _assert_runtime_note(info.value, fn=_rt_oob_index, snippet="return x[i]")


def test_runtime_broadcast_mismatch_value_error_note():
  jitted = par.jit(_rt_broadcast_add, backend="c")
  # Warm up on valid matching shapes, then invoke with mismatched runtime shapes.
  np.testing.assert_array_equal(jitted(np.ones(3), np.ones(3)), np.full(3, 2.0))

  with pytest.raises(ValueError, match="broadcast") as info:
    jitted(np.ones(3), np.ones(4))
  _assert_runtime_note(info.value, fn=_rt_broadcast_add, snippet="return a + b")


def test_runtime_invalid_reshape_value_error_notes():
  jitted_explicit = par.jit(_rt_reshape_explicit, backend="c")
  assert jitted_explicit(np.arange(6, dtype=np.float64), 2, 3).shape == (2, 3)

  with pytest.raises(ValueError, match="cannot reshape") as info:
    jitted_explicit(np.arange(6, dtype=np.float64), 4, 4)
  _assert_runtime_note(info.value, fn=_rt_reshape_explicit, snippet="return x.reshape((r, c))")

  jitted_inferred = par.jit(_rt_reshape_inferred, backend="c")
  assert jitted_inferred(np.arange(6, dtype=np.float64), 3).shape == (2, 3)

  with pytest.raises(ValueError, match="cannot reshape") as info2:
    jitted_inferred(np.arange(6, dtype=np.float64), 4)
  _assert_runtime_note(info2.value, fn=_rt_reshape_inferred, snippet="return x.reshape((-1, k))")


def test_runtime_assert_failure_note():
  jitted = par.jit(_rt_assert_positive, backend="c")
  assert jitted(np.array([3.0])) == 6.0

  with pytest.raises(AssertionError, match="input must be positive") as info:
    jitted(np.array([-1.0]))
  _assert_runtime_note(info.value, fn=_rt_assert_positive, snippet='assert x[0] > 0.0, "input must be positive"')


def test_runtime_zero_division_error_note():
  jitted_int = par.jit(_rt_int_floordiv, backend="c")
  assert jitted_int(10, 2) == 5

  with pytest.raises(ZeroDivisionError, match="division by zero") as info:
    jitted_int(10, 0)
  _assert_runtime_note(info.value, fn=_rt_int_floordiv, snippet="return a // b")

  jitted_float = par.jit(_rt_float_truediv, backend="c")
  assert jitted_float(10.0, 2.0) == 5.0

  with pytest.raises(ZeroDivisionError, match="float division by zero") as info2:
    jitted_float(10.0, 0.0)
  _assert_runtime_note(info2.value, fn=_rt_float_truediv, snippet="return a / b")


def test_runtime_explicit_raise_value_error_note():
  jitted = par.jit(_rt_explicit_raise, backend="c")
  np.testing.assert_array_equal(jitted(np.array([1.0, 2.0]), False), np.array([2.0, 3.0]))

  with pytest.raises(ValueError, match="explicit runtime rejection") as info:
    jitted(np.array([1.0, 2.0]), True)
  _assert_runtime_note(info.value, fn=_rt_explicit_raise, snippet='raise ValueError("explicit runtime rejection")')


def test_runtime_error_in_inlined_helper_points_to_helper_line():
  jitted = par.jit(_rt_oob_caller, backend="c")
  x = np.arange(4, dtype=np.float64)
  assert jitted(x, 1) == 4.0

  with pytest.raises(IndexError) as info:
    jitted(x, 9)
  _assert_runtime_note(info.value, fn=_rt_oob_helper, snippet="return arr[idx] * 3.0")


def _non_ascii_print(x):
  café = x
  return café + print(café)


def test_non_ascii_identifier_caret_alignment():
  """UTF-8 multi-byte identifiers before the failing expression must not shift
  the caret right in ``SourceLocation.frame()``."""
  jitted = par.jit(_non_ascii_print, backend="c")
  with pytest.raises(UnsupportedError) as info:
    jitted(np.ones(4, dtype=np.float64))
  exc = info.value
  assert exc.location is not None
  assert exc.location.function == "_non_ascii_print"
  rendered = str(exc)
  lines = rendered.splitlines()
  src_idx = next(i for i, ln in enumerate(lines) if "return café + print(café)" in ln)
  src_line = lines[src_idx]
  caret_line = lines[src_idx + 1]
  start = caret_line.index("^")
  end = caret_line.rindex("^") + 1
  highlighted = src_line[start:end]
  assert highlighted == "print(café)", f"Expected caret on 'print(café)', got {highlighted!r}\n{rendered}"
