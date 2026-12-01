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
    assert f"layer.0.{kind}" in result["failed"]
    assert "FirstStepMismatch" in result["error"]


def test_nonfinite_or_missing_parameters_fail():
  g = np.array([0.0])
  ref = {"x": (g, g)}
  assert compare_step(ref, {"x": (g, np.array([np.nan]))}, tf32=False)["failed"] == ["x"]
  with pytest.raises(ValueError):
    compare_step(ref, {}, tf32=False)


def test_adam_sign_change_at_negligible_gradient_is_identified():
  # One nearly-zero gradient crosses zero. The whole model and all stable
  # coordinates agree. The independently computed updates are both correct.
  shape = (2048,)
  ref = np.ones(shape) * 0.001
  ref[0] = 1e-7
  g = ref.copy()
  g[0] *= -1

  def step(x):
    return -0.003 * x / (abs(x) + 1e-8)

  r = compare_step({"p": (ref, step(ref))}, {"p": (g, step(g))}, tf32=True)
  assert not r["failed"]
  assert r["leaves"]["p"]["adam"]["worst_index"] == [0]
  bad = step(g)
  bad[0] = 0.0
  assert "p.update" in compare_step({"p": (ref, step(ref))}, {"p": (g, bad)}, tf32=True)["failed"]


def test_training_gate_needs_all_sizes_time_launches_and_updates():
  from benchmarks.nanogpt_bench import DEFAULT_CONFIGS, training_failures

  rows = {}
  old = {}
  for cfg in DEFAULT_CONFIGS.values():
    rows[cfg.name] = {
      "jax_tuned_tf32": {"median_ms": 3, "first_step": {"failed": []}},
      "parakeet_resident_tf32": {
        "median_ms": 2,
        "launches_per_step": 5,
        "first_step": {"failed": []},
        "first_step_vs_tuned": {"failed": []},
      },
    }
    old[cfg.name] = {"parakeet_batched_tf32": {"launches_per_step": 6}}
  assert training_failures({"configs": rows}, {"configs": old}) == []
  rows[DEFAULT_CONFIGS["medium"].name]["parakeet_resident_tf32"]["median_ms"] = 4
  rows[DEFAULT_CONFIGS["large"].name]["parakeet_resident_tf32"]["launches_per_step"] = 6
  rows[DEFAULT_CONFIGS["small"].name]["parakeet_resident_tf32"]["first_step_vs_tuned"]["failed"] = ["weights"]
  assert len(training_failures({"configs": rows}, {"configs": old})) == 3
