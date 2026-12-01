import numpy as np
import pytest

from benchmarks.training_parity import compare_step, first_step


def test_compare_full_first_update_and_applied_gradient():
  weight = np.ones(4, "f")
  original = {"layer": (weight,)}
  snapshot = first_step(original, {"layer": (weight - 0.003,)}, {"layer": (0.1 * weight,)}, gradient_scale=0.1)
  np.testing.assert_equal(snapshot["layer.0"][0], weight)
  assert not compare_step(snapshot, snapshot, tf32=False)["failed"]
  for index, kind in enumerate(("gradient", "update")):
    wrong = [a.copy() for a in snapshot["layer.0"]]
    wrong[index][2] *= -1
    result = compare_step(snapshot, {"layer.0": wrong}, tf32=True)
    assert result["failed"] == [f"layer.0.{kind}"]
    assert "FirstStepMismatch" in result["error"]


def test_nonfinite_or_missing_parameters_fail():
  g = np.array([0.0])
  ref = {"x": (g, g)}
  assert compare_step(ref, {"x": (g, np.array([np.nan]))}, tf32=False)["failed"] == ["x.update"]
  with pytest.raises(ValueError):
    compare_step(ref, {}, tf32=False)
