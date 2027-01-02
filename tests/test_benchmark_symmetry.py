"""Regression tests enforcing CPU/GPU benchmark symmetry (Issue #156)."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

from benchmarks import diverse_suite, nanogpt_bench
from tools import gen_benchmark_figures

ROOT = Path(__file__).resolve().parent.parent


def test_scientific_suite_unified_cpu_gpu_runner():
  """scientific_suite routes both run_all and run_gpu through one shared _run_suite."""
  from benchmarks import scientific_suite

  assert "_run_suite" in inspect.getsource(scientific_suite.run_all)
  assert "_run_suite" in inspect.getsource(scientific_suite.run_gpu)
  src = inspect.getsource(scientific_suite._run_suite)
  for token in (
    "PyTorch (torch.compile)",
    "JAX (jit)",
    "JAX (associative_scan)",
    "Numba (parallel)",
    "_build_torch_ema_fn",
  ):
    assert token in src, f"scientific_suite._run_suite missing {token}"


def test_array_diverse_graph_baseline_coverage():
  """release_comparison, diverse_suite, and graph_sequence_gpu wire full cross-framework arms."""
  from benchmarks import graph_sequence_gpu, release_comparison

  nb_src = inspect.getsource(release_comparison._numba_cpu_adapter)
  for task in ('"nn"', '"rbf"', '"split"', '"causal"', '"cce"'):
    assert task in nb_src, f"_numba_cpu_adapter missing {task}"
  adapters_src = inspect.getsource(release_comparison.adapters)
  torch_src = inspect.getsource(release_comparison._torch_comparisons)
  assert adapters_src.count("_torch_comparisons(") >= 2 and adapters_src.count("_jax_comparisons(") >= 2
  for token in ("torch-blocked-gemm", "torch-compile-blocked", "torch-compile"):
    assert token in torch_src, f"_torch_comparisons missing {token}"

  for shared_name in (
    "torch_pagerank_run",
    "jax_pagerank_fn",
    "torch_bilateral_run",
    "jax_bilateral_fn",
    "torch_sinkhorn_step",
    "jax_sinkhorn_fn",
    "torch_lorenz_step",
    "jax_lorenz_fn",
    "torch_logreg_step_run",
    "jax_logreg_fn",
    "torch_dtw_step",
    "jax_dtw_diagonals",
    "torch_viterbi_step",
    "jax_viterbi",
  ):
    assert callable(getattr(diverse_suite, shared_name)), f"diverse_suite missing shared {shared_name}"

  for fn in (
    diverse_suite.bench_bilateral,
    diverse_suite.bench_sinkhorn,
    diverse_suite.bench_logreg,
    diverse_suite.bench_dtw,
    diverse_suite.bench_viterbi,
    diverse_suite.bench_lorenz,
  ):
    assert "PyTorch (torch.compile)" in inspect.getsource(fn), f"{fn.__name__} missing CPU torch.compile"
  gpu_div_src = inspect.getsource(diverse_suite.run_gpu_suite)
  assert gpu_div_src.count("PyTorch (CUDA torch.compile)") >= 4, "run_gpu_suite missing GPU torch.compile arms"

  gs_src = inspect.getsource(graph_sequence_gpu.run_graph_sequence)
  for token in (
    'PARAKEET_VARIANTS["pagerank"]',
    'PARAKEET_VARIANTS["dtw"]',
    'PARAKEET_VARIANTS["viterbi"]',
    "CuPy (CSR SpMV)",
    "PyTorch (CUDA sparse CSR mm)",
    "PyTorch (CUDA anti-diagonals)",
    "PyTorch (CUDA batched vectorized)",
    "PyTorch (CUDA torch.compile)",
    "torch_pagerank_run",
    "torch_dtw_step",
    "torch_viterbi_step",
  ):
    assert token in gs_src, f"graph_sequence_gpu missing {token}"


def _measured_bio(tier):
  data = json.loads((ROOT / "docs" / "assets" / f"suite-{tier}.json").read_text(encoding="utf-8"))
  return {
    key.removesuffix("_gpu"): {
      name for name, row in case["arms"].items() if row.get("samples_ms") and not row.get("error")
    }
    for key, case in data["stages"]["bio"]["workloads"].items()
  }


def test_bio_trees_isovar_baseline_coverage():
  """bio_head_to_head, bio_gpu_kernels, tree_models, and isovar_bench wire symmetric comparators."""
  from benchmarks import bio_gpu_kernels, bio_head_to_head, isovar_bench, tree_models

  for fn_name in (
    "build_myers_cuda",
    "build_gotoh_cuda",
    "build_fastq_kmers_cuda",
    "build_patro_cuda",
    "build_rnaseq_em_cuda",
    "build_isovar_cuda",
  ):
    assert callable(getattr(bio_gpu_kernels, fn_name)), f"missing {fn_name}"

  cpu_bio, gpu_bio = _measured_bio("cpu32"), _measured_bio("a100")
  for shared_bio in (
    "_bio_torch_tanimoto",
    "_bio_jax_tanimoto",
    "_bio_torch_kabsch",
    "_bio_jax_kabsch",
    "_bio_torch_pileup",
    "_bio_jax_pileup",
    "_bio_torch_ramachandran",
    "_bio_jax_ramachandran",
    "_bio_torch_contact_map",
    "_bio_jax_contact_mask",
  ):
    assert callable(getattr(bio_head_to_head, shared_bio)), f"bio_head_to_head missing {shared_bio}"

  for key, comparators in {
    "tanimoto_256x8192": ("JAX (jit float32)", "PyTorch (torch.compile float32)"),
    "kabsch_rmsd_2000x128": ("JAX (jit batched SVD)", "PyTorch (batched SVD)"),
    "bam_pileup_2m": ("JAX (jit scatter)", "PyTorch (scatter_add)"),
    "ramachandran_500x256": ("JAX (jit)", "PyTorch (torch.compile)"),
    "contact_map_4096": ("JAX (jit pairwise + nonzero)", "PyTorch (cdist + nonzero)"),
  }.items():
    assert set(comparators) <= cpu_bio[key] & gpu_bio[key], key

  from benchmarks import gpu_showcase, run as bench_run

  assert callable(bench_run._torch_micro_fn) and callable(bench_run._jax_micro_fn)
  assert callable(gpu_showcase._torch_showcase_run) and callable(gpu_showcase._build_jax_showcase_fn)
  assert "Numba (parallel)" in cpu_bio["kabsch_rmsd_2000x128"]
  for token in (
    "CuPy RawKernel (Myers 64-bit)",
    "CuPy RawKernel (Gotoh affine DP)",
    "CuPy RawKernel (rolling 21-mer)",
    "CuPy RawKernel (unitig scoring)",
    "CuPy RawKernel (rolling EC + EM)",
  ):
    assert any(token in labels for labels in gpu_bio.values()), f"bio run_gpu missing {token}"

  tree_src = inspect.getsource(tree_models.run_benchmark)
  assert "CatBoost (CUDA, 1 tree)" in tree_src and "CatBoost (CPU, 1 tree)" in tree_src
  assert "suite" in tree_models.SCALE_CONFIGS
  assert "CuPy RawKernel (partition + assemble + translate)" in inspect.getsource(isovar_bench.main)


def test_specialized_domain_suites_baseline_coverage():
  """Specialized domain suites (Sections 17-27) expose SCALE_CONFIGS and full comparator arms."""
  import ast

  expected_tokens = {
    "index_networks": ("PyTorch (factored)", "PyTorch (torch.compile)", "Numba (parallel)", "JAX jit (factored)"),
    "segmented_normalization": ("PyTorch (scatter_reduce + autograd)", "Numba (parallel)", "JAX jit"),
    "wavefront_stencils": ("PyTorch (rolling hyperplanes)", "Numba (parallel wavefront)", "JAX jit"),
    "dictionary_columns": ("Polars (Categorical)", "PyArrow (compute)", "cuDF (GPU Categorical)", "Numba (parallel)"),
    "packed_sequences": ("PyTorch (packed gather)", "PyTorch (torch.compile)", "Numba (parallel)", "JAX jit"),
    "torch_interop": ("torch.compile", "JAX (jit)", "JAX (jit value_and_grad)"),
    "labeled_arrays": ("JAX (jit)", "PyTorch (eager)", "PyTorch (torch.compile)", "Numba (parallel)"),
    "columnar_inputs": ("PyTorch (sparse CSR)", "JAX (jit segment_sum)", "JAX (jit)", "Numba (parallel)"),
    "local_containers": ("PyTorch (unique + bincount)", "JAX (jit sort + segment_sum)", "Numba (parallel)"),
    "atomistic_inputs": ("PyTorch (autograd)", "JAX (jit value_and_grad)", "JAX (jit popcount)", "Numba (parallel)"),
    "ragged_inputs": ("PyTorch (grouped matmul)", "PyTorch (torch.compile)", "JAX (jit)", "Numba (parallel)"),
  }
  for mod_name, tokens in expected_tokens.items():
    path = ROOT / "benchmarks" / f"{mod_name}.py"
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))
    scales = None
    for node in tree.body:
      targets = (
        node.targets if isinstance(node, ast.Assign) else ([node.target] if isinstance(node, ast.AnnAssign) else [])
      )
      if any(isinstance(t, ast.Name) and t.id == "SCALE_CONFIGS" for t in targets) and isinstance(node.value, ast.Dict):
        scales = {k.value for k in node.value.keys if isinstance(k, ast.Constant)}
        break
    assert scales is not None and scales >= {"default", "suite"}, f"{mod_name} missing default/suite SCALE_CONFIGS"
    for tok in tokens:
      assert tok in src, f"benchmarks.{mod_name} missing {tok!r}"


def test_pandas_suite_modern_tabular_baselines():
  """pandas_suite wires Polars, DuckDB, PyArrow, Numba, PyTorch, JAX, and cuDF baselines."""
  from benchmarks import pandas_suite, tabular_baselines

  assert set(pandas_suite.SCALE_CONFIGS) >= {"tiny", "default", "suite"}
  tb_src = inspect.getsource(tabular_baselines)
  for token in (
    '"Polars"',
    '"DuckDB"',
    '"PyArrow (compute)"',
    '"cuDF (GPU)"',
    '"PyTorch (torch.compile)"',
    '"JAX (jit)"',
    '"Numba (parallel)"',
  ):
    assert token in tb_src, f"tabular_baselines missing {token}"
  pd_src = inspect.getsource(pandas_suite.run_all)
  for fn_name in (
    "add_groupby_baselines",
    "add_multikey_groupby_baselines",
    "add_join_topk_baselines",
    "add_merge_asof_baselines",
    "add_timeseries_baselines",
    "add_ewm_expanding_baselines",
    "add_string_ops_baselines",
    "add_clean_rank_baselines",
    "add_cut_groupby_baselines",
    "add_portfolio_baselines",
    "add_gc_content_baselines",
    "add_alignment_query_indicator_baselines",
  ):
    assert fn_name in pd_src, f"pandas_suite.run_all missing {fn_name}"


def test_diverse_suite_shared_parakeet_variants():
  """CPU and GPU runners in diverse_suite and graph_sequence_gpu share one PARAKEET_VARIANTS registry."""
  from benchmarks import graph_sequence_gpu

  gpu_div_workloads = {"bilateral", "sinkhorn", "lorenz", "logreg"}
  graph_seq_workloads = {"pagerank", "dtw", "viterbi"}
  expected_workloads = gpu_div_workloads | graph_seq_workloads
  assert set(diverse_suite.PARAKEET_VARIANTS) == expected_workloads
  for wl, variants in diverse_suite.PARAKEET_VARIANTS.items():
    assert len(variants) >= (2 if wl in (gpu_div_workloads | {"pagerank"}) else 1)
    labels = [lbl for lbl, _ in variants]
    assert len(labels) == len(set(labels)), f"Duplicate variant labels in {wl}"
    assert all(lbl.startswith("Parakeet (") for lbl in labels)

  # Both CPU functions and GPU runners iterate over PARAKEET_VARIANTS.
  gpu_src = inspect.getsource(diverse_suite.run_gpu_suite)
  for wl in gpu_div_workloads:
    assert f'PARAKEET_VARIANTS["{wl}"]' in gpu_src
  gs_src = inspect.getsource(graph_sequence_gpu.run_graph_sequence)
  for wl in graph_seq_workloads:
    assert f'PARAKEET_VARIANTS["{wl}"]' in gs_src

  for fn, wl in [
    (diverse_suite.bench_bilateral, "bilateral"),
    (diverse_suite.bench_sinkhorn, "sinkhorn"),
    (diverse_suite.bench_lorenz, "lorenz"),
    (diverse_suite.bench_logreg, "logreg"),
    (diverse_suite.bench_pagerank, "pagerank"),
    (diverse_suite.bench_dtw, "dtw"),
    (diverse_suite.bench_viterbi, "viterbi"),
  ]:
    assert f'PARAKEET_VARIANTS["{wl}"]' in inspect.getsource(fn)


def test_cross_device_parakeet_variants_intuitive_and_symmetric():
  """CPU and GPU benchmarks run identical Parakeet variants with intuitive (non-jargon) labels."""
  from benchmarks import isovar_bench, scientific_suite, tree_models

  forbidden_labels = (
    "Parakeet (NumPy precomputed C)",
    "Parakeet (par.parfor)",
    "Parakeet (online parfor",
    "Parakeet (fused 1-pass parfor)",
    "Parakeet (rolling parfor)",
    "Parakeet (par.map)",
    "Parakeet (par.scan)",
    "Parakeet (par.allpairs)",
    "Parakeet (par.value_and_grad)",
    "Parakeet (scatter_add)",
    "Parakeet (filter_pairs)",
    "Parakeet (loop, 1T)",
  )
  checked_modules = (
    ROOT / "benchmarks" / "diverse_suite.py",
    ROOT / "benchmarks" / "graph_sequence_gpu.py",
    ROOT / "benchmarks" / "scientific_suite.py",
    ROOT / "benchmarks" / "bio_head_to_head.py",
    ROOT / "benchmarks" / "isovar_bench.py",
    ROOT / "benchmarks" / "tree_models.py",
    ROOT / "benchmarks" / "pandas_suite.py",
  )
  for path in checked_modules:
    text = path.read_text(encoding="utf-8")
    for bad in forbidden_labels:
      assert bad not in text, f"Found unintuitive/legacy arm label {bad!r} in {path.name}"

  # Bio CPU and GPU run identical algorithmic variants (including naive DP, full traceback, cell list, etc.)
  cpu_bio, gpu_bio = _measured_bio("cpu32"), _measured_bio("a100")
  assert cpu_bio.keys() == gpu_bio.keys()
  required = {
    "edit_distance_1000x256": ("Myers 64-bit", "naive DP"),
    "gotoh_align_200x128": ("score-only", "full traceback"),
    "tanimoto_256x8192": ("tiled", "NumPy bitwise_count"),
    "kabsch_rmsd_2000x128": ("per-structure map", "comprehension"),
    "bam_pileup_2m": ("parallel pileup", "NumPy np.add.at"),
    "ramachandran_500x256": ("per-chain loop", "array expressions"),
    "contact_map_4096": ("cell list", "pair filter"),
    "fastq_kmers_10k": ("rolling hash", "read comprehension"),
    "rnaseq_quant_100k": ("rolling EC + EM", "k-mer + EM"),
    "patro_longread_rna": ("packed input to result", "list[str] to result"),
  }
  for task, expected in required.items():
    cpu_impl = {label for label in cpu_bio[task] if label.startswith("Parakeet")}
    gpu_impl = {label for label in gpu_bio[task] if label.startswith("Parakeet")}
    assert {f"Parakeet ({name})" for name in expected} <= cpu_impl == gpu_impl, task

  # Isovar runs both staged and joint pipelines on CPU and GPU.
  iso_src = inspect.getsource(isovar_bench)
  assert iso_src.count('"Parakeet (staged pipeline)"') >= 2
  assert iso_src.count('"Parakeet (joint pipeline)"') >= 2

  # Tree models and scientific suite omit CPU-only 1T Parakeet rows.
  assert ", 1T)" not in inspect.getsource(tree_models.run_benchmark)
  assert "Parakeet (1T)" not in inspect.getsource(scientific_suite._run_suite)


def test_nanogpt_bench_runs_symmetric_tiers():
  """nanogpt_bench includes functional & nn.Module Parakeet + PyTorch + JAX on CPU and CUDA."""
  src = inspect.getsource(nanogpt_bench.run_benchmark)
  for token in (
    "parakeet_batched_fp32",
    "parakeet_nn_module_fp32",
    "torch_eager_fp32",
    "torch_compile_fp32",
    "jax_jit_fp32",
  ):
    assert token in src


def test_modal_suite_runs_nanogpt_on_both_gpu_and_cpu():
  """tools/modal_suite_bench.py and benchmarks/__main__.py run nanogpt on both GPU and CPU."""
  modal_src = (ROOT / "tools" / "modal_suite_bench.py").read_text(encoding="utf-8")
  assert '"cuda"' in modal_src and '"cpu"' in modal_src
  assert '"benchmarks"' in modal_src
  cli_src = (ROOT / "benchmarks" / "__main__.py").read_text(encoding="utf-8")
  assert "benchmarks.nanogpt_bench" in cli_src
  assert "args.device" in cli_src


def test_benchmark_registry_source_links_resolve():
  """Every source reference in benchmarks/registry.py resolves to a real file and AST symbol."""
  from benchmarks.registry import BENCHMARKS, REPO_ROOT, resolve_source_url, resolve_symbol_line

  assert len(BENCHMARKS) >= 14
  for spec in BENCHMARKS:
    assert spec.parakeet_sources, f"{spec.id} missing Parakeet source links"
    assert spec.comparator_sources, f"{spec.id} missing comparator source links"
    if not spec.supports_gpu:
      assert spec.cpu_only_reason, f"CPU-only benchmark {spec.id} must explain why"
    for ref in (*spec.parakeet_sources, *spec.comparator_sources):
      assert (REPO_ROOT / ref.path).exists(), f"Missing source file {ref.path} for {spec.id}"
      if ref.symbol is not None:
        line = resolve_symbol_line(ref.path, ref.symbol)
        assert line is not None and line > 0, f"Symbol {ref.symbol} not found in {ref.path}"
      url = resolve_source_url(ref)
      assert url.startswith("https://github.com/iskandr/parakeet/blob/master/")


def test_benchmark_registry_comparator_contract():
  """Every BenchmarkSpec declares a valid category and valid comparator families."""
  from benchmarks.registry import (
    BENCHMARKS,
    CATEGORIES,
    COMPARATOR_FAMILIES,
    classify_comparator_families,
    not_applicable_for_workload,
    required_comparators_for_workload,
  )

  valid_categories = set(CATEGORIES)
  valid_families = set(COMPARATOR_FAMILIES)
  for spec in BENCHMARKS:
    assert spec.category in valid_categories, f"{spec.id} invalid category {spec.category!r}"
    assert set(spec.required_gpu_comparators) <= valid_families, f"{spec.id} invalid GPU comparator"
    assert set(spec.required_cpu_comparators) <= valid_families, f"{spec.id} invalid CPU comparator"
    if spec.supports_gpu:
      assert spec.required_gpu_comparators, f"{spec.id} must declare GPU comparators"
    if spec.supports_cpu:
      assert spec.required_cpu_comparators, f"{spec.id} must declare CPU comparators"
    for tier, fam, reason in spec.not_applicable_reasons:
      assert tier in ("gpu", "cpu", "both"), f"{spec.id} invalid N/A tier {tier!r}"
      assert fam in valid_families, f"{spec.id} invalid N/A family {fam!r}"
      assert reason.strip(), f"{spec.id} empty N/A reason"
    for rule in spec.workload_rules:
      assert rule.workload_prefixes, f"{spec.id} rule missing prefixes"
      assert set(rule.required_gpu) <= valid_families
      assert set(rule.required_cpu) <= valid_families
      for tier, fam, reason in rule.not_applicable_reasons:
        assert tier in ("gpu", "cpu", "both") and fam in valid_families and reason.strip()

  # Workload-level overrides split numeric bio vs irregular sequence bio cleanly.
  assert "pytorch" in required_comparators_for_workload("bio", "tanimoto_256x8192", "gpu")
  assert "jax" in required_comparators_for_workload("bio", "tanimoto_256x8192", "gpu")
  assert "triton_raw_gpu" in required_comparators_for_workload("bio", "gotoh_align_200x128", "gpu")
  assert "jax" in not_applicable_for_workload("bio", "gotoh_align_200x128", "gpu")
  assert "polars" in required_comparators_for_workload("pandas", "groupby_500k", "cpu")
  assert "jax" in required_comparators_for_workload("pandas", "gc_content_10m", "gpu")

  # Classifier maps arm labels cleanly and ignores Parakeet arms.
  assert classify_comparator_families("Parakeet (par.parfor)") == set()
  assert classify_comparator_families("torch.compile (CUDA)") == {"pytorch", "torch_compile"}
  assert classify_comparator_families("PyTorch eager") == {"pytorch"}
  assert classify_comparator_families("JAX jit (blocked GEMM)") == {"jax"}
  assert classify_comparator_families("Numba (parallel)") == {"numba"}
  assert classify_comparator_families("Numba-CUDA kernel") == {"triton_raw_gpu"}
  assert classify_comparator_families("Triton (fused scan)") == {"triton_raw_gpu"}
  assert classify_comparator_families("Polars (lazy)") == {"polars"}
  assert classify_comparator_families("DuckDB (SQL)") == {"duckdb"}
  assert classify_comparator_families("cuDF (GPU)") == {"cudf"}
  assert classify_comparator_families("CatBoost (CUDA)") == {"domain"}


def test_no_legacy_pk_env_vars_or_method_ids():
  """User-facing benchmark configs, docs, and remote launchers use PARAKEET_ / parakeet- names."""
  checked_files = [
    ROOT / "tools" / "modal_suite_bench.py",
    ROOT / "tools" / "modal_cuda_test.py",
    ROOT / "tools" / "colab_full_bench.py",
    ROOT / "tools" / "colab_job.py",
    ROOT / "tools" / "colab_nanogpt_bench.py",
    ROOT / "tools" / "colab_gallery_bench.py",
    ROOT / "tools" / "colab_jax_inspect.py",
    ROOT / "docs" / "release-benchmarks.md",
    ROOT / "docs" / "benchmark-results.md",
    ROOT / "docs" / "backends.md",
  ]
  for path in checked_files:
    text = path.read_text(encoding="utf-8")
    assert "PK_" not in text, f"Found legacy PK_ identifier in {path}"
    assert "/tmp/pk-" not in text, f"Found legacy /tmp/pk- path in {path}"

  rc_src = (ROOT / "benchmarks" / "release_comparison.py").read_text(encoding="utf-8")
  assert '("pk-' not in rc_src, "release_comparison.py should register parakeet-* method IDs"
  assert "Parakeet (closed-form grad)" in (ROOT / "benchmarks" / "diverse_suite.py").read_text(encoding="utf-8")


def test_benchmarks_cli_list():
  """python -m benchmarks --list runs cleanly and prints registered workloads."""
  import subprocess
  import sys

  proc = subprocess.run([sys.executable, "-m", "benchmarks", "--list"], cwd=ROOT, capture_output=True, text=True)
  assert proc.returncode == 0, proc.stderr
  assert "Parakeet Benchmark Registry" in proc.stdout
  assert "cuda_compilers" in proc.stdout
  assert "bio_gpu" in proc.stdout


def test_check_parakeet_variant_symmetry_helper():
  """Verify symmetry checker flags mismatches and passes symmetric arms."""
  gpu_arms = [("Parakeet (A)", [1.0], "#0d9488", True), ("JAX jit", [2.0], "#7c3aed", False)]
  cpu_arms = [("Parakeet (A)", [10.0], "#0d9488", True), ("Numba", [12.0], "#2563eb", False)]
  assert gen_benchmark_figures.check_parakeet_variant_symmetry(gpu_arms, cpu_arms) == (set(), set())

  asym_cpu = [("Parakeet (A)", [10.0], "#0d9488", True), ("Parakeet (B)", [11.0], "#0d9488", True)]
  assert gen_benchmark_figures.check_parakeet_variant_symmetry(gpu_arms, asym_cpu) == (set(), {"Parakeet (B)"})


def test_array_suite_json_parakeet_symmetry():
  """Recorded unified suite JSONs register identical Parakeet variant sets on A100 and 32-core CPU."""
  gpu_p = ROOT / "docs" / "assets" / "suite-a100.json"
  cpu_p = ROOT / "docs" / "assets" / "suite-cpu32.json"
  if not gpu_p.exists() or not cpu_p.exists():
    return
  gpu_d = json.loads(gpu_p.read_text())
  cpu_d = json.loads(cpu_p.read_text())
  gpu_arr = gpu_d.get("stages", {}).get("array") or {}
  cpu_arr = cpu_d.get("stages", {}).get("array") or {}
  for task in ("nn", "rbf", "causal", "split", "cce"):
    g_pk = {
      r["method"]
      for r in gpu_arr.get("rows", [])
      if r.get("task") == task and (r["method"].startswith("pk-") or r["method"].lower().startswith("parakeet"))
    }
    c_pk = {
      r["method"]
      for r in cpu_arr.get("rows", [])
      if r.get("task") == task and (r["method"].startswith("pk-") or r["method"].lower().startswith("parakeet"))
    }
    assert g_pk == c_pk, f"Array task {task}: only_gpu={g_pk - c_pk}, only_cpu={c_pk - g_pk}"

  # nanoGPT stage is present on both GPU and CPU with matched configs and external comparators.
  gpu_ng = (gpu_d.get("stages", {}).get("nanogpt") or {}).get("configs", {})
  cpu_ng = (cpu_d.get("stages", {}).get("nanogpt") or {}).get("configs", {})
  assert set(gpu_ng) == set(cpu_ng) and len(gpu_ng) >= 2
  for cfg_name in gpu_ng:
    assert "parakeet_batched_fp32" in gpu_ng[cfg_name]
    assert "parakeet_nn_module_fp32" in gpu_ng[cfg_name]
    assert "parakeet_batched_tf32" in gpu_ng[cfg_name]
    assert "parakeet_nn_module_tf32" in gpu_ng[cfg_name]
    assert "parakeet_batched_fp32" in cpu_ng[cfg_name]
    assert "parakeet_nn_module_fp32" in cpu_ng[cfg_name]
    assert "torch_compile_fp32" in gpu_ng[cfg_name] and "torch_compile_fp32" in cpu_ng[cfg_name]
    assert "jax_jit_fp32" in gpu_ng[cfg_name] and "jax_jit_fp32" in cpu_ng[cfg_name]


def test_benchmark_svgs_render_failures_and_ooms_visibly():
  """SVG plot helpers never hide failed or OOM arms."""
  svg = gen_benchmark_figures._make_combined_gpu_cpu_dot_svg(
    title="Failure visibility test",
    subtitle="Both OOM and hard failure rows must appear in the chart",
    gpu_arms=[
      ("Parakeet (FP32)", [1.2, 1.3], "#0d9488", True),
      ("Comparator OOM", "Memory limit", "#2563eb", False),
      ("Comparator Broken", "Failed (RuntimeError: boom)", "#64748b", False),
    ],
    cpu_arms=[
      ("Parakeet (FP32)", [8.5, 8.7], "#0d9488", True),
    ],
    footer="test",
  )
  assert "Failed / OOM" in svg
  assert "Comparator OOM" in svg and "Memory limit" in svg and ">OOM<" in svg
  assert "Comparator Broken" in svg and "Failed (RuntimeError: boom)" in svg and ">FAILED<" in svg

  two_panel = gen_benchmark_figures._make_compiler_two_panel_svg(
    title="Two-panel failure test",
    subtitle="Keep failed arms visible in two-panel plots",
    footer="test",
    rows=[
      ("Parakeet (NVRTC)", 2.1, [1.5, 1.6], "#0d9488", True),
      ("Broken Compiler", None, "Failed (compile crash)", "#2563eb", False),
      ("OOM Compiler", None, "Memory limit", "#64748b", False),
    ],
  )
  assert "Broken Compiler" in two_panel and ">FAILED<" in two_panel
  assert "OOM Compiler" in two_panel and ">OOM<" in two_panel


def test_batched_gotoh_full_traceback_forward_cigar_cpu_and_cuda_sim(monkeypatch):
  """Verify _batched_gotoh_scores returns forward-order RLE CIGAR matching gotoh_global_align
  on asymmetric sequences and multi-pair batches across both CPU and CUDA simulator."""
  import os

  import numpy as np

  import parakeet as par
  from benchmarks.bio_head_to_head import _batched_gotoh_scores, _check_gotoh_traceback
  from examples.bio_algorithms import gotoh_global_align

  # Asymmetric pair [0, 1, 2] vs [0, 1]: forward CIGAR must be ops=[0, 1], lens=[2, 1], score=-1.
  a_asym = np.array([[0, 1, 2]], dtype=np.uint8)
  b_asym = np.array([[0, 1]], dtype=np.uint8)
  ref_sc, ref_ops, ref_lens = gotoh_global_align(a_asym[0], b_asym[0])
  assert int(ref_sc) == -1
  assert list(ref_ops) == [0, 1]
  assert list(ref_lens) == [2, 1]

  out_cpu = _batched_gotoh_scores(a_asym, b_asym, _backend="multicore")
  _check_gotoh_traceback(out_cpu, a_asym, b_asym, np.array([ref_sc], dtype=np.int32))
  sc, ops, lens, cnts = (np.asarray(x) for x in out_cpu)
  assert int(cnts[0]) == 2
  assert ops[0, :2].tolist() == [0, 1]
  assert lens[0, :2].tolist() == [2, 1]

  # Multi-pair random batch parity against gotoh_global_align
  rng = np.random.default_rng(757)
  sa = rng.integers(0, 4, size=(6, 19), dtype=np.uint8)
  sb = rng.integers(0, 4, size=(6, 17), dtype=np.uint8)
  refs = np.array([gotoh_global_align(sa[i], sb[i])[0] for i in range(len(sa))], dtype=np.int32)
  _check_gotoh_traceback(_batched_gotoh_scores(sa, sb, _backend="multicore"), sa, sb, refs)

  if os.name == "posix":
    monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
    from parakeet.backends.cuda import CudaDevice

    def _reset():
      par.api._backends.pop("cuda", None)
      CudaDevice._instance = None

    _reset()
    try:
      with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
        _check_gotoh_traceback(
          _batched_gotoh_scores(a_asym, b_asym), a_asym, b_asym, np.array([ref_sc], dtype=np.int32)
        )
        _check_gotoh_traceback(_batched_gotoh_scores(sa, sb), sa, sb, refs)
    finally:
      _reset()


def test_rnaseq_quant_gpu_uses_separate_multicore_references():
  """CUDA rnaseq_quant_kmer_em and rnaseq_quant_kmer_em_rolling must validate against their
  own matching multicore reference AND pass the shared Pearson-r truth check."""
  import numpy as np

  from benchmarks import bio_head_to_head
  from examples.bio_extended import (
    build_kmer_tx_index,
    make_rnaseq_dataset,
    rnaseq_quant_kmer_em,
    rnaseq_quant_kmer_em_rolling,
  )

  gpu_src = inspect.getsource(bio_head_to_head.run_gpu)
  assert "abundances_rolling = rnaseq_quant_kmer_em_rolling(" in gpu_src
  assert "abundances_kmer = rnaseq_quant_kmer_em(" in gpu_src
  assert "check=_check_quant(abundances_rolling)" in gpu_src
  assert "check=_check_quant(abundances_kmer)" in gpu_src

  tx, sr, truth = make_rnaseq_dataset(n_genes=10, isoforms_per_gene=2, n_reads=4_000, read_len=100, seed=7)
  kidx = build_kmer_tx_index(tx, k=21)
  qargs = tuple(kidx[k] for k in ("ht", "post_offs", "post_tx", "eff_lens", "n_tx"))
  ab_roll = rnaseq_quant_kmer_em_rolling(sr, *qargs, _backend="multicore")
  ab_kmer = rnaseq_quant_kmer_em(sr, *qargs, _backend="multicore")
  assert np.corrcoef(truth, ab_roll)[0, 1] >= 0.98
  assert np.corrcoef(truth, ab_kmer)[0, 1] >= 0.98
