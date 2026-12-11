"""Tests for steady-state sample collection in benchmarks/nanogpt_bench.py (#390)."""

from __future__ import annotations

from benchmarks.nanogpt_bench import collect_steady_state_samples


def test_steady_state_collector_excludes_adaptive_abba_probe_steps():
  """Warm samples and counter deltas must come strictly from settled calls after ABBA probing."""
  # Deterministic schedule matching PR #389's stream-wins sequence:
  # step 1: initial call (gl=0)
  # steps 2..5: initial graph capture/replay before probe triggers (gl=1, tuning)
  # steps 6..9: G1, S1, S2, G2 adaptive probes (gl=[1, 0, 0, 1], tuning)
  # steps 10+: settled stream dispatch (gl=0, settled)
  gl_schedule = {1: 0, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1, 7: 0, 8: 0, 9: 1}
  seen_steps: list[int] = []
  counters = {"graph_launches": 0, "kernel_launches": 0}
  first_step_captured = []

  def run_step(step_idx: int, state: int):
    seen_steps.append(step_idx)
    gl = gl_schedule.get(step_idx, 0)
    counters["graph_launches"] += gl
    counters["kernel_launches"] += 0 if gl else 10
    return float(step_idx), state + 1

  def is_tuning() -> bool:
    # Settled once step 9 finishes the 4-step ABBA probe.
    return len(seen_steps) < 9

  res = collect_steady_state_samples(
    run_step,
    lambda: None,
    (0,),
    steps=15,
    min_warmup=2,
    is_tuning=is_tuning,
    on_first_step=lambda loss0, st: first_step_captured.append((loss0, st[0])),
    read_counters=lambda: (counters["graph_launches"], counters["kernel_launches"]),
  )

  # First step, fixed warmup (steps 2-3), and tuning steps (steps 4-9) are separately attributed.
  assert first_step_captured == [(1.0, 1)]
  assert res["warmup_steps"] == 2
  assert res["tuning_steps"] == 6
  assert res["sample_start_step"] == 10
  assert res["sample_end_step"] == 24
  assert len(res["times_ms"]) == 15
  assert seen_steps == list(range(1, 25))

  # Counter deltas span strictly the 15 settled stream steps (zero graph launches, 150 kernel launches).
  gl_delta = res["counters_after"][0] - res["counters_before"][0]
  kl_delta = res["counters_after"][1] - res["counters_before"][1]
  assert gl_delta == 0
  assert kl_delta == 150


def test_steady_state_collector_preserves_fast_path_when_tuning_disabled():
  """When adaptive tuning is disabled or inapplicable, zero extra steps run."""
  calls: list[int] = []

  def run_step(step_idx: int, state: int):
    calls.append(step_idx)
    return 0.5, state + 1

  for is_tuning in (None, lambda: False):
    calls.clear()
    res = collect_steady_state_samples(run_step, lambda: None, (0,), steps=5, min_warmup=2, is_tuning=is_tuning)
    assert calls == [1, 2, 3, 4, 5, 6, 7, 8]
    assert res["warmup_steps"] == 2
    assert res["tuning_steps"] == 0
    assert res["sample_start_step"] == 4
    assert res["sample_end_step"] == 8
    assert len(res["times_ms"]) == 5
