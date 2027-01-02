"""Refresh the benchmark highlights, full results and performance guide.

Run with `python -m tools.render_release_benchmarks` after collecting both
release bundles. Preserve the surrounding hand-written discussion and anchors.
"""

from __future__ import annotations

import argparse
import json
import re
import runpy
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median

from benchmarks.registry import BENCHMARKS
from tools import benchmark_charts as figures

DOCS = Path(__file__).resolve().parents[1] / "docs"
DEVICES = ("A100", "32-core CPU")
ARRAYS = {
  "nn": "Exact 1-NN search",
  "rbf": "Gaussian RBF kernel regression",
  "causal": "Causal self-attention",
  "split": "GBDT histogram split",
  "cce": "Linear cross-entropy",
}


@dataclass
class Workload:
  title: str
  subtitle: str = ""
  arms: dict = field(default_factory=lambda: defaultdict(dict))


def method_label(key):
  if key.startswith(("parakeet_", "torch_", "jax_")):
    return (
      key.replace("parakeet_", "Parakeet ")
      .replace("torch_sdpa_compile", "torch.compile SDPA")
      .replace("torch_compile", "torch.compile")
      .replace("torch_eager", "PyTorch eager")
      .replace("jax_jit", "JAX jit")
      .replace("jax_tuned", "JAX tuned (QKV + SDPA)")
      .replace("nn_module", "par.nn.Module")
      .replace("batched", "NumPy functional")
      .replace("_", " ")
      .replace("tf32", "TF32")
      .replace("fp32", "FP32")
      .replace("nvrtc", "NVRTC")
      .replace("ptx", "PTX")
    )
  return figures._clean_suite_method_label(key)


def compact_count(n: int) -> str:
  """Keep small dimensions exact and flag rounding on large counts."""
  for scale, unit in ((10**9, "B"), (10**6, "M")):
    if n >= scale:
      prefix = "≈" if n % (scale // 100) else ""
      return f"{prefix}{round(n / scale, 2):g}{unit}"
  if n >= 1000 and n % 1000 == 0:
    return f"{n // 1000}k"
  return f"{n:,}"


def compact_sizes(label: str) -> str:
  """Format only size labels, leaving measurements and stored inputs untouched."""
  return re.sub(
    r"(?<![\w.])(?:\d{1,3}(?:,\d{3})+|\d{4,})(?!\w|[.,]\d)",
    lambda match: compact_count(int(match[0].replace(",", ""))),
    label,
  )


def shape_text(shapes):
  dimensions = [" × ".join(compact_count(d) for d in s) for s in shapes]
  if len(dimensions) > 1 and len(set(dimensions)) == 1:
    return f"{len(dimensions)} inputs · {dimensions[0]} each"
  return " · ".join(dimensions)


def training_title(config: str) -> str:
  shape = re.fullmatch(r"\w+_B(\d+)_T(\d+)_C(\d+)_L(\d+)", config)
  if not shape:
    return f"nanoGPT training · {config.replace('_', ' ')}"
  batch, tokens, width, layers = shape.groups()
  return f"nanoGPT · {layers} layers (batch {batch}, {tokens} tokens, width {width})"


def collect(bundles):
  groups = defaultdict(dict)

  def workload(group, key, title, subtitle=""):
    return groups[group].setdefault(key, Workload(title, subtitle))

  def add_method(w, device, key, row):
    label = method_label(key)
    if label in w.arms[device]:
      raise ValueError(f"Duplicate implementation label {label} in {w.title} on {device}")
    w.arms[device][label] = row

  for device, bundle in zip(DEVICES, bundles, strict=True):
    stages = bundle["stages"]
    for r in stages["array"]["rows"]:
      task = r["task"]
      w = workload(task, task, ARRAYS[task], shape_text(r["shapes"]))
      add_method(w, device, r["method"], r)
    for stage in (
      "diverse",
      "scientific",
      "bio",
      "isovar",
      "cigar_walk",
      "pandas",
      "index_networks",
      "segmented_normalization",
      "wavefront_stencils",
      "dictionary_columns",
      "packed_sequences",
      "torch_interop",
      "labeled_arrays",
      "columnar_inputs",
      "local_containers",
      "atomistic_inputs",
      "ragged_inputs",
      "json_parsing",
    ):
      for raw_key, w in stages.get(stage, {}).get("workloads", {}).items():
        key = raw_key.removesuffix("_gpu")
        group = key.split("_")[0] if stage == "diverse" else stage
        title = compact_sizes(w["label"].replace(", GPU)", ")"))
        title = title.replace("@par.record Portfolio Class", "Portfolio valuation")
        title = title.replace("Filter + GroupBy 4-Agg", "Salary statistics by department")
        row = workload(group, key, title)
        row.arms[device].update(w["arms"])
    trees_stage = stages.get("trees", {})
    trees_sub = (
      f"{compact_count(trees_stage.get('n_samples', 50_000))} rows × "
      f"{trees_stage.get('n_features', 16)} features, depth {trees_stage.get('max_depth', 6)}"
    )
    for key, arms in trees_stage.get("datasets", {}).items():
      row = workload("trees", key, f"Single-tree training on {key} data", trees_sub)
      row.arms[device].update(arms)
    for stage in ("nanogpt", "cuda_compilers"):
      for config, arms in stages.get(stage, {}).get("configs", {}).items():
        row = workload(stage, config, training_title(config))
        for key, arm in arms.items():
          add_method(row, device, key, arm)
    for row in stages.get("pairwise", {}).get("rows", []):
      n = row["references"]
      w = workload(
        "pairwise",
        str(n),
        f"Exact 1-NN · {compact_count(n)} reference points",
        f"{compact_count(row['queries'])} queries × {row['features']} features",
      )
      style = {"numpy": "NumPy style", "dsl": "combinators"}[row["source"]]
      label = f"Parakeet ({style}) · {'tiled' if row['enabled'] else 'untiled'}"
      w.arms[device][label] = row
    for row in stages.get("shape_reuse", {}).get("rows", []):
      task = row["task"]
      shape = shape_text(row["shapes"])
      key = f"{task}-" + "-".join(str(d) for d in row["shapes"][0])
      w = workload("shape_reuse", key, ARRAYS[task], shape)
      add_method(w, device, row["method"], row)
  return groups


def status(row, *, other_ran: bool = False, is_parakeet: bool = False):
  if not row:
    return "Not run on this backend" if (other_ran and is_parakeet) else "—"
  if row.get("samples_ms"):
    if row.get("first_step", {}).get("error"):
      err = str(row["first_step"]["error"]).splitlines()[0].replace("|", " / ")[:100]
      return f"Failed first-step check ({err})"
    if "loss_mismatch_vs_ref" in row:
      return f"{row['median_ms']:,.3f} (initial loss differs by {row['loss_mismatch_vs_ref']:g})"
    return f"{row['median_ms']:,.3f}"
  reason = str(row.get("error") or row.get("skipped") or row.get("unsupported") or "No samples")
  first_line = reason.splitlines()[0].replace("|", " / ")
  if "MemoryError" in reason or "out of memory" in reason.lower():
    return "Memory limit"
  if "BackendUnavailable" in reason or row.get("unsupported"):
    return f"Failed ({first_line[:110]})"
  return f"Failed ({first_line[:110]})"


def table_label(label: str) -> str:
  return (
    label.replace("|", " / ")
    .replace("par.nn.Module", "[`par.nn.Module`](api.md#parakeet.nn)")
    .replace("@par.record", "[`@par.record`](api.md#parakeet.record)")
  )


def compilation_table(workload):
  """Show the parts of first-call latency only for measurements that recorded them."""
  rows = []
  for device in DEVICES:
    for label, arm in workload.arms[device].items():
      timing = arm.get("first_call_compilation")
      if not timing or not label.lower().startswith("parakeet"):
        continue
      values = [table_label(label), device]
      values.extend(f"{timing[k]:,.3f}" for k in ("total_compile_ms", "deferred_cuda_ms", "combined_compile_ms"))
      values.extend(str(timing[k]) for k in ("cuda_kernel_cache_hits", "cuda_binary_cache_hits"))
      rows.append("    | " + " | ".join(values) + " |")
  if not rows:
    return []
  return [
    "",
    '??? note "Compilation during the first call"',
    "",
    "    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |",
    "    |---|---|---:|---:|---:|---:|---:|",
    *rows,
  ]


def first_call(row):
  val = row.get("first_call_s", row.get("compile_s"))
  return "—" if val is None else f"{val:,.3f}"


def figure_path(group, key):
  """Keep established figure URLs when the workload and hardware tier match."""
  if group in (*ARRAYS, "bilateral", "logreg", "lorenz", "sinkhorn"):
    return f"bench-suite-{'1nn' if group == 'nn' else group}-gpu-cpu.svg"
  if group == "trees":
    return f"bench-trees-{key}-cpu32.svg"
  if group == "scientific":
    short = "blackscholes" if key.startswith("black_scholes") else key.split("_")[0]
    return f"bench-sci-{short}-gpu-cpu.svg"
  if group == "isovar":
    return "bench-bio-isovar-cpu32.svg"
  if group == "bio":
    legacy = {
      "gotoh": "gotoh-cpu32",
      "patro": "rna-cpu32",
      "tanimoto": "tanimoto-gpu-cpu",
      "bam": "pileup-gpu-cpu",
      "ramachandran": "ramachandran-gpu-cpu",
      "contact": "contact-gpu-cpu",
    }
    prefix = key.split("_")[0]
    if prefix in legacy:
      return f"bench-bio-{legacy[prefix]}.svg"
  if group == "nanogpt":
    return f"bench-suite-nanogpt-{key.split('_')[0]}-a100.svg"
  if group == "cuda_compilers":
    return f"bench-a100-compilers-{key.split('_')[0]}.svg"
  return f"release/{group}-{key}.svg"


def _publish(path, text, check):
  if check:
    if not path.is_file() or path.read_text(encoding="utf-8") != text:
      raise ValueError(f"{path.name} is stale. Run python -m tools.render_release_benchmarks")
  else:
    path.write_text(text, encoding="utf-8")


def render(group, key, w, assets, release, *, check=False):
  title, _, details = w.title.partition(" (")
  subtitle = w.subtitle or details.removesuffix(")")
  depth = (
    "####" if group in {"pairwise", "cuda_compilers", "shape_reuse", "dictionary_columns", "index_networks"} else "###"
  )
  lines = [] if group == key and group in ARRAYS else [f"{depth} {w.title}", ""]
  if w.subtitle:
    lines.extend([w.subtitle, ""])
  series = []
  for device in DEVICES:
    timed_arms = []
    failed_arms = []
    for label, row in w.arms[device].items():
      color, is_pk = figures._classify_arm_color(label)
      if row.get("samples_ms") and not row.get("error") and not row.get("first_step", {}).get("error"):
        timed_arms.append((label, row["samples_ms"], color, is_pk))
      else:
        failed_arms.append((label, status(row), color, is_pk))
    timed_arms.sort(key=lambda arm: median(arm[1]))
    failed_arms.sort(key=lambda arm: arm[0])
    series.append([*timed_arms, *failed_arms])

  if any(series):
    name = figure_path(group, key)
    if group in {"cuda_compilers", "shape_reuse"}:
      is_gpu = group == "cuda_compilers"
      device = DEVICES[0 if is_gpu else 1]
      field_name = "compile_s" if is_gpu else "first_call_s"
      rows = [
        (label, w.arms[device][label].get(field_name), samples, color, pk)
        for label, samples, color, pk in series[0 if is_gpu else 1]
        if isinstance(samples, str) or field_name in w.arms[device][label]
      ]
      svg = figures._make_compiler_two_panel_svg(
        title=title,
        subtitle=subtitle or device,
        rows=rows,
        footer=f"{release} · {device}",
        first_call_label="Cold compile time (s)" if is_gpu else "First call at this shape (s)",
      )
    else:
      svg = figures._make_combined_gpu_cpu_dot_svg(
        title=title,
        subtitle=subtitle,
        gpu_arms=series[0],
        cpu_arms=series[1],
        cpu_label="CPU · 32 cores",
        footer=f"{release} · Bars show median latency. Each dot represents one timed call.",
      )
    _publish(assets / name, svg, check)
    lines.extend([f"![{w.title}](assets/{name})", ""])

  devices = [d for d in DEVICES if w.arms[d]]
  header = ["Implementation", *(f"{d} median (ms)" for d in devices), *(f"{d} first call (s)" for d in devices)]
  if group == "nanogpt" and any(row.get("first_step") for d in devices for row in w.arms[d].values()):
    header.extend(f"{d} update RMS" for d in devices)
    header.append("A100 launches/step")
  if group == "pairwise":
    header.extend(["Temporary global storage (KiB)", "Shared score tile (KiB/block)"])
  lines.extend(["| " + " | ".join(header) + " |", "|---" + "|---:" * (len(header) - 1) + "|"])
  for label in dict.fromkeys(label for d in devices for label in w.arms[d]):
    rows = [w.arms[d].get(label, {}) for d in devices]
    is_pk = label.lower().startswith("parakeet")
    any_ran = any(bool(r.get("samples_ms")) for r in rows)
    values = [status(row, other_ran=any_ran, is_parakeet=is_pk) for row in rows] + [first_call(row) for row in rows]
    if group == "nanogpt" and "A100 launches/step" in header:
      for row in rows:
        check = row.get("first_step", {})
        rms = check.get("model_update_rms")
        outliers = check.get("raw_update_outlier_leaves", [])
        values.append(
          "—"
          if rms is None
          else f"{rms:.2g}"
          + (f" ({len(outliers)} outlier {'leaf' if len(outliers) == 1 else 'leaves'})" if outliers else "")
        )
      count = w.arms["A100"].get(label, {}).get("launches_per_step")
      values.append("—" if count is None else f"{count:g}")
    if group == "pairwise":
      scratch = rows[0].get("ir_scratch", [])
      for shared in (False, True):
        size = sum(item["bytes"] for item in scratch if item["shared_score_tile"] == shared)
        values.append(f"{size / 1024:,.1f}")
    lines.append("| " + " | ".join([table_label(label), *values]) + " |")
  lines.extend(compilation_table(w))
  return "\n".join(lines)


def render_failure_summary(bundles):
  """Render an explicit cross-backend failure and parity audit table."""
  from benchmarks.__main__ import cross_backend_audit

  audit = cross_backend_audit(dict(zip(DEVICES, bundles, strict=True)))
  failures = audit["arm_failures"]
  gaps = audit["cross_backend_gaps"]
  lines = ["### Failures and coverage", ""]
  if not failures:
    lines.append("No unexpected failures. Expected baseline memory limits appear in the tables.")
  else:
    lines.extend(
      [
        f"Recorded **{len(failures)}** arm failure(s):",
        "",
        "| Backend | Stage / path | Arm | Error |",
        "|---|---|---|---|",
      ]
    )
    for item in failures:
      path = " / ".join(str(p) for p in item.get("path", ()))
      arm = str(item.get("method") or "—").replace("|", " / ")
      err = str(item.get("error", "")).splitlines()[0].replace("|", " / ")[:140]
      lines.append(f"| {item['device']} | `{path}` | {arm} | {err} |")
  lines.append("")
  if not gaps:
    lines.append("All shared Parakeet implementations ran on both devices.")
  else:
    lines.extend(
      [
        f"Cross-backend Parakeet coverage gaps (**{len(gaps)}** arm(s) succeeded on one backend and failed or did not run on another):",
        "",
        "| Stage | Workload | Parakeet arm | Succeeded on | Failed / missing on | Reason |",
        "|---|---|---|---|---|---|",
      ]
    )
    for g in gaps:
      ok = ", ".join(g["succeeded_on"])
      reason = str(g["reason"]).replace("|", " / ")[:120]
      lines.append(
        f"| `{g['stage']}` | `{g['workload']}` | {g['arm']} | {ok} | {g['failed_or_missing_on']} | {reason} |"
      )
  return "\n".join(lines)


def render_hardware(bundles):
  revision = bundles[0]["revision"]
  blocks = [
    f"Measured commit [`{revision[:12]}`](https://github.com/iskandr/parakeet/commit/{revision}).",
    "| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |",
    "|---|---|---|---|---|---|",
  ]
  jobs = []
  for device, bundle in zip(DEVICES, bundles, strict=True):
    runs = bundle["runs"]
    provenance = [m["provenance"] for m in runs.values() if "provenance" in m]
    versions = [", ".join(sorted({m["python"] for m in provenance}))]
    versions.extend(
      ", ".join(sorted({m["packages"].get(pkg, "—") for m in provenance})) for pkg in ("numpy", "torch", "jax")
    )
    hardware = ", ".join(sorted({m["gpu"].split(",")[0] for m in runs.values() if "gpu" in m}))
    if device == "32-core CPU":
      cores = bundle["provenance"].get("physical_cores")
      colab = bundle["provenance"].get("colab")
      if cores:
        hardware = f"{cores} physical cores"
      elif colab and colab.get("threads"):
        hardware = f"{colab['threads']} threads ({bundle['provenance']['cpu_count']} logical CPUs)"
      else:
        hardware = f"{bundle['provenance']['cpu_count']} logical CPUs per worker"
    if gcp := bundle["provenance"].get("gcp"):
      hardware += f" · GCP `{gcp['machine_type']}` in `{gcp['zone']}`"
    elif colab := bundle["provenance"].get("colab"):
      hardware += f" · Google Colab ({colab.get('accelerator', 'runtime')})"
    blocks.append("| " + " | ".join([device, hardware, *versions]) + " |")
    links = [f"[{key.replace(',', ', ')}]({m['run_url']})" for key, m in runs.items() if m.get("run_url")]
    if links:
      jobs.append(f"{device} runs · " + " · ".join(links))
  blocks.insert(1, "")
  return "\n\n".join(["\n".join(blocks), *jobs, render_failure_summary(bundles)])


def stamp_release_references(text: str, release: str) -> str:
  """Update only current-release prose markers and repository blob/tree source links.

  Leaves historical release tag links (e.g. `releases/tag/v2.1.0`) and
  historical comparison labels untouched.
  """
  text = re.sub(r"(?<=Parakeet )v\d+\.\d+\.\d+(?= was measured)", release, text)
  text = re.sub(
    r"(?<=https://github\.com/iskandr/parakeet/(?:blob|tree)/)v\d+\.\d+\.\d+(?=/)",
    release,
    text,
  )
  return text


def render_guide(bundles, *, check=False):
  gpu, cpu = (b["stages"]["guide"] for b in bundles)
  page = DOCS / "performance.md"
  release = bundles[0]["release"]
  if bundles[1]["release"] != release or bundles[1]["revision"] != bundles[0]["revision"]:
    raise ValueError("Both hardware tiers must have the same release and revision")
  text = stamp_release_references(
    re.sub(r"v\d+\.\d+\.\d+(?= A100 and 32-core CPU results| CPU run uses)", release, page.read_text()),
    release,
  )

  def table(marker, columns, rows):
    nonlocal text
    body = ["| " + " | ".join(columns) + " |", "|---" + "|---:" * (len(columns) - 1) + "|"]
    for name, *values in rows:
      cells = ["—" if x is None else f"{x:,.2f}" for x in values]
      body.append("| " + " | ".join([name, *cells]) + " |")
    opening, closing = f"<!-- {marker} -->", f"<!-- end {marker} -->"
    before, rest = text.split(opening)
    _, after = rest.split(closing)
    text = before + opening + "\n\n" + "\n".join(body) + "\n\n" + closing + after

  micro_rows = cpu["microbenchmarks"]
  micro_has_nb = any(r.get("numba") is not None for r in micro_rows)
  micro_has_tc = any(r.get("torch") is not None for r in micro_rows)
  micro_has_jx = any(r.get("jax") is not None for r in micro_rows)
  micro_cols = ["Workload", "NumPy (ms)", "1 core (ms)", "32 cores (ms)"]
  if micro_has_nb:
    micro_cols.append("Numba (ms)")
  if micro_has_tc:
    micro_cols.append("PyTorch (ms)")
  if micro_has_jx:
    micro_cols.append("JAX (ms)")
  table(
    "CPU microbenchmarks",
    micro_cols,
    [
      (
        r["name"],
        r["numpy"],
        r["c"],
        r["multicore"],
        *([r.get("numba")] if micro_has_nb else []),
        *([r.get("torch")] if micro_has_tc else []),
        *([r.get("jax")] if micro_has_jx else []),
      )
      for r in micro_rows
    ],
  )
  gpu_rows = {r["kernel"]: r for r in gpu["showcase"]}
  show_has_nb = any(r.get("numba") is not None for r in cpu["showcase"])
  show_has_tc_cpu = any(r.get("torch") is not None for r in cpu["showcase"])
  show_has_jx_cpu = any(r.get("jax") is not None for r in cpu["showcase"])
  show_has_tc_gpu = any(r.get("torch") is not None for r in gpu["showcase"])
  show_has_jx_gpu = any(r.get("jax") is not None for r in gpu["showcase"])
  show_cols = ["Kernel and size", "NumPy (ms)", "1 core (ms)", "32 cores (ms)"]
  if show_has_nb:
    show_cols.append("Numba 32c (ms)")
  if show_has_tc_cpu:
    show_cols.append("PyTorch 32c (ms)")
  if show_has_jx_cpu:
    show_cols.append("JAX 32c (ms)")
  show_cols.append("A100 (ms)")
  if show_has_tc_gpu:
    show_cols.append("PyTorch A100 (ms)")
  if show_has_jx_gpu:
    show_cols.append("JAX A100 (ms)")
  table(
    "GPU showcase",
    show_cols,
    [
      (
        r["kernel"] + " · " + compact_sizes(r.get("size", gpu_rows[r["kernel"]].get("size", ""))).replace(" x ", " × "),
        r.get("numpy"),
        r.get("c"),
        r.get("multicore"),
        *([r.get("numba")] if show_has_nb else []),
        *([r.get("torch")] if show_has_tc_cpu else []),
        *([r.get("jax")] if show_has_jx_cpu else []),
        gpu_rows[r["kernel"]].get("cuda"),
        *([gpu_rows[r["kernel"]].get("torch")] if show_has_tc_gpu else []),
        *([gpu_rows[r["kernel"]].get("jax")] if show_has_jx_gpu else []),
      )
      for r in cpu["showcase"]
    ],
  )
  t = cpu["tiling"]
  table(
    "CPU tiling",
    ["Schedule", "1 core (ms)", "32-core worker (ms)"],
    [
      ("Untiled", t["untiled c"], t["untiled multicore"]),
      ("Tiled", t["tiled c"], t["tiled multicore"]),
      ("NumPy BLAS", None, t["NumPy BLAS"]),
    ],
  )
  _publish(page, text, check)


def validate_release(bundles, version, changelog):
  """Reject stale or mixed results before touching any published measurements."""
  from benchmarks.__main__ import _row_failures, comparator_coverage_audit, cross_backend_audit

  heading = re.search(r"^## (\S+)", changelog, re.M)
  if not heading or heading[1] != version:
    raise ValueError(f"First changelog entry must be {version}")
  revision = bundles[0]["revision"]
  if not re.fullmatch("[0-9a-f]{40}", revision):
    raise ValueError("Expected a full measured Git commit")
  for bundle, device in zip(bundles, ("cuda", "cpu"), strict=True):
    if bundle["release"] != f"v{version}" or bundle["revision"] != revision:
      raise ValueError(f"Expected {device} bundle for v{version} at {revision}")
    if bundle["scale"] != "suite" or bundle["failures"]:
      raise ValueError(f"Expected a complete, successful {device} release suite")
    if error := next(_row_failures(bundle["stages"]), None):
      raise ValueError(f"Unexpected {device} measurement failure at {error['path']}")
    if set(bundle["runs"]) != set(bundle["stages"]):
      raise ValueError(f"Missing or extra {device} stage records")
    for name, record in [("bundle", bundle), *bundle["runs"].items()]:
      prov = record["provenance"]
      if record["revision"] != revision or prov["device"] != device or prov["packages"]["parakeet"] != version:
        raise ValueError(f"Wrong {device} revision, device or package version in {name}")
      sha = prov.get("git_sha", "")
      if (prov.get("gcp") or sha != "unknown") and (len(sha) < 7 or not revision.startswith(sha)):
        raise ValueError(f"Measured {device} checkout does not match {revision} in {name}")
      if device == "cpu":
        colab = prov.get("colab") or {}
        eff_cores = colab.get("threads") if colab else prov.get("physical_cores", prov.get("cpu_count"))
        if eff_cores != 32:
          raise ValueError(f"Expected a 32-core CPU allocation in {name}")
    if device == "cuda" and any("A100" not in run.get("gpu", "") for run in bundle["runs"].values()):
      raise ValueError("Expected an A100 for every CUDA stage")
    supported = {
      b.suite for b in BENCHMARKS if b.default_in_all and (b.supports_gpu if device == "cuda" else b.supports_cpu)
    }
    required = supported | {"guide", "pairwise" if device == "cuda" else "shape_reuse"}
    # Archived releases through 2.7 predate the CPU alignment stage.
    if tuple(map(int, version.split(".")[:2])) <= (2, 7):
      required.discard("cigar_walk")
    missing = required.difference(bundle["stages"])
    if missing:
      raise ValueError(f"{device} release bundle is missing {sorted(missing)}")
  by_device = dict(zip(("cuda", "cpu"), bundles, strict=True))
  audit = cross_backend_audit(by_device)
  for failures in audit.values():
    if failures:
      raise ValueError(f"Inconsistent release measurements: {failures[0]}")
  missing_comparators = comparator_coverage_audit(by_device)["missing_comparators"]
  if missing_comparators:
    raise ValueError(f"Missing release comparators: {missing_comparators[0]}")


def main(*, check=False):
  assets = DOCS / "assets"
  bundles = [json.loads((assets / f"suite-{name}.json").read_text()) for name in ("a100", "cpu32")]
  version = runpy.run_path(str(DOCS.parent / "parakeet" / "_version.py"))["__version__"]
  validate_release(bundles, version, (DOCS.parent / "CHANGELOG.md").read_text(encoding="utf-8"))
  if not check:
    (assets / "release").mkdir(exist_ok=True)
  groups = collect(bundles)
  page = DOCS / "benchmark-results.md"
  included = set()

  def replace(match):
    names = match[1].split(",")
    if "bio" in names and "cigar_walk" in groups and "cigar_walk" not in names:
      names.append("cigar_walk")
    blocks = []
    for name in names:
      if not groups.get(name):
        raise ValueError(f"Missing release measurements for {name}")
      included.add(name)
      for key, w in groups[name].items():
        blocks.append(render(name, key, w, assets, bundles[0]["release"], check=check))
    return match[0].split("\n", 1)[0] + "\n\n" + "\n\n".join(blocks) + "\n\n<!-- end measurements -->"

  rendered = re.sub(
    r"<!-- measurements ([\w,]+) -->.*?<!-- end measurements -->", replace, page.read_text(), flags=re.S
  )
  if set(groups) != included:
    raise ValueError(f"Missing sections for {set(groups) - included}")
  rendered = re.sub(
    r"<!-- hardware records -->.*?<!-- end hardware records -->",
    lambda _: "<!-- hardware records -->\n\n" + render_hardware(bundles) + "\n\n<!-- end hardware records -->",
    rendered,
    flags=re.S,
  )
  release = bundles[0]["release"]
  rendered = stamp_release_references(rendered, release)
  _publish(page, rendered, check)
  overview = DOCS / "release-benchmarks.md"
  _publish(overview, stamp_release_references(overview.read_text(), release), check)
  readme = DOCS.parent / "README.md"
  _publish(readme, re.sub(r"v\d+\.\d+\.\d+(?= release report)", release, readme.read_text(encoding="utf-8")), check)
  render_guide(bundles, check=check)
  for path, marker in (
    (readme, f"{release} release report"),
    (overview, f"Parakeet {release} was measured"),
    (page, f"Parakeet {release} was measured"),
    (DOCS / "performance.md", f"{release} CPU run uses"),
  ):
    if marker not in path.read_text(encoding="utf-8"):
      raise ValueError(f"Missing current release reference in {path.name}")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--check", action="store_true", help="Fail on stale release files without writing to the checkout"
  )
  main(check=parser.parse_args().check)
