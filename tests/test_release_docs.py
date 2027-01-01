"""Keep the release report tied to the package, changelog and recorded checkouts."""

import json
import re
from pathlib import Path

import pytest

from tools.mkdocs_source_links import on_config
from tools.render_release_benchmarks import (
  _publish,
  collect,
  compact_sizes,
  figure_path,
  render_hardware,
  shape_text,
  stamp_release_references,
  validate_release,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def bundles():
  return [
    json.loads((ROOT / "docs" / "assets" / f"suite-{tier}.json").read_text(encoding="utf-8"))
    for tier in ("a100", "cpu32")
  ]


def test_release_site_header():
  from parakeet import __version__

  assert on_config({})["site_name"] == f"Parakeet v{__version__}"


def test_stamp_release_references_preserves_historical_tags():
  """Regression #926: bumping current release references updates headers and blob/tree
  source links while leaving historical release-tag links and captions pinned."""
  sample = (
    "Parakeet v2.5.0 was measured on an NVIDIA A100 and a 32-core CPU.\n"
    "[`nanogpt.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/examples/nanogpt.py#L47)\n"
    "[Release source](https://github.com/iskandr/parakeet/tree/v2.5.0/benchmarks)\n"
    "This separate [v2.1.0 comparison](https://github.com/iskandr/parakeet/releases/tag/v2.1.0)\n"
    "In the [v1.54.2 paired A100 runs](https://github.com/iskandr/parakeet/releases/tag/v1.54.2),\n"
  )
  bumped = stamp_release_references(sample, "v2.6.0")
  assert "Parakeet v2.6.0 was measured" in bumped
  assert "https://github.com/iskandr/parakeet/blob/v2.6.0/examples/nanogpt.py#L47" in bumped
  assert "https://github.com/iskandr/parakeet/tree/v2.6.0/benchmarks" in bumped
  assert "[v2.1.0 comparison](https://github.com/iskandr/parakeet/releases/tag/v2.1.0)" in bumped
  assert "[v1.54.2 paired A100 runs](https://github.com/iskandr/parakeet/releases/tag/v1.54.2)" in bumped
  # Idempotent on repeated render
  assert stamp_release_references(bumped, "v2.6.0") == bumped
  # Live docs/benchmark-results.md must keep the v2.1.0 GPU generations link pinned
  results_md = (ROOT / "docs" / "benchmark-results.md").read_text(encoding="utf-8")
  assert "[v2.1.0 comparison](https://github.com/iskandr/parakeet/releases/tag/v2.1.0)" in results_md


def test_compact_workload_sizes():
  assert compact_sizes("50,000,000 rows × 250,000 features") == "50M rows × 250k features"
  assert compact_sizes("5,500,000 × 2000000") == "5.5M × 2M"
  assert compact_sizes("22.6 MB, 300,000 records") == "22.6 MB, 300k records"
  assert compact_sizes("16,777,216 indices from 33M symbols") == "≈16.78M indices from 33M symbols"
  assert shape_text([[16_000_000]] * 3) == "3 inputs · 16M each"
  assert shape_text([[1_024, 32], [4_096, 32]]) == "1,024 × 32 · 4,096 × 32"


def test_highlights_are_a_subset_of_the_complete_results(bundles):
  groups = collect(bundles)
  expected = [figure_path(group, key) for group, workloads in groups.items() for key in workloads]

  def charts(page):
    markdown = (ROOT / "docs" / page).read_text(encoding="utf-8")
    return re.findall(r"!\[[^\]]*\]\(assets/([^)]+\.svg)\)", markdown)

  highlights = charts("release-benchmarks.md")
  assert 0 < len(highlights) == len(set(highlights))
  assert set(highlights) < set(expected)
  assert sorted(charts("benchmark-results.md")) == sorted(expected)


def test_check_never_rewrites_stale_figures(tmp_path):
  path = tmp_path / "plot.svg"
  _publish(path, "original", check=False)
  _publish(path, "original", check=True)
  with pytest.raises(ValueError, match="plot.svg"):
    _publish(path, "changed", check=True)
  assert path.read_text() == "original"


def test_release_inputs(bundles):
  version = bundles[0]["release"].removeprefix("v")
  heading = f"# Changelog\n\n## {version}"
  validate_release(bundles, version, heading)
  with pytest.raises(ValueError, match="changelog"):
    validate_release(bundles, version, "## 0.0.0")
  with pytest.raises(ValueError, match="bundle"):
    validate_release(bundles, "0.0.0", "## 0.0.0")
  bundles[1]["runs"]["pandas"]["revision"] = "a" * 40
  with pytest.raises(ValueError, match="pandas"):
    validate_release(bundles, version, heading)


def test_release_rejects_stale_stage_even_if_bundle_was_relabelled(bundles):
  version = bundles[0]["release"].removeprefix("v")
  prov = bundles[0]["runs"]["pandas"]["provenance"]
  prov.update(gcp={"machine_type": "a2-highgpu-1g", "zone": "us-east1-b"}, git_sha="00000000")
  with pytest.raises(ValueError, match="checkout"):
    validate_release(bundles, version, f"## {version}")


def test_report_uses_actual_gcp_allocation(bundles):
  bundles[1]["provenance"].update(physical_cores=32, gcp={"machine_type": "n2-standard-64", "zone": "us-east1-b"})
  hardware = render_hardware(bundles)
  assert "32 physical cores" in hardware and "n2-standard-64" in hardware and "us-east1-b" in hardware


def test_invalid_measurement_blocks_publication(bundles):
  version = bundles[0]["release"].removeprefix("v")
  bundles[0]["stages"]["pandas"]["error"] = "numeric mismatch"
  with pytest.raises(ValueError, match="pandas"):
    validate_release(bundles, version, f"## {version}")
