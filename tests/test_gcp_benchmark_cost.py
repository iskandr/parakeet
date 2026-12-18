import pytest

from tools.gcp_benchmark_cost import estimate


def test_share_vm_minimum_disk_and_setup_across_sequential_runs():
  result = estimate(
    {"default": 10, "compiled": 30},
    vm_seconds=50,
    vm_usd_hour=3.60,
    disk_seconds=90,
    disk_gib=80,
    disk_usd_gib_hour=0.001,
    other_usd=0.008,
  )
  assert result["compute_usd"] == pytest.approx(0.06)
  assert result["disk_usd"] == pytest.approx(0.002)
  assert result["runs"]["default"]["active_vm_usd"] == pytest.approx(0.01)
  assert result["runs"]["default"]["estimated_usd"] == pytest.approx(0.025)
  assert result["runs"]["compiled"]["estimated_usd"] == pytest.approx(0.045)
  assert result["estimated_total_usd"] == pytest.approx(0.07)


@pytest.mark.parametrize("runs", [{}, {"a": -1}, {"a": float("nan")}, {"a": 50, "b": 60}])
def test_invalid_timings(runs):
  with pytest.raises(ValueError):
    estimate(runs, vm_seconds=100, vm_usd_hour=2, disk_seconds=100, disk_gib=10, disk_usd_gib_hour=0.001)
