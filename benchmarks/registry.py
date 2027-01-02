"""Declarative registry of all Parakeet benchmarks, device support, and source links.

Every benchmark section in ``docs/benchmark-results.md`` maps to one or more
:class:`BenchmarkSpec` entries here so CLI runners, remote launchers (Modal and
``runplz`` Colab), figure generators, and source-link verification tests share
a single source of truth.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
GITHUB_BLOB_BASE = "https://github.com/iskandr/parakeet/blob/master"


CATEGORIES: tuple[str, ...] = (
  "dense_tensor",
  "tabular",
  "irregular_systems",
  "compiler_ablation",
)

COMPARATOR_FAMILIES: tuple[str, ...] = (
  "pytorch",
  "torch_compile",
  "jax",
  "numba",
  "numpy_scipy",
  "cupy",
  "pandas",
  "polars",
  "duckdb",
  "pyarrow",
  "cudf",
  "triton_raw_gpu",
  "domain",
)

_DOMAIN_TOKENS: tuple[str, ...] = (
  "faiss",
  "keops",
  "pykeops",
  "sklearn",
  "scikit",
  "xgboost",
  "lightgbm",
  "catboost",
  "rdkit",
  "biotite",
  "biopython",
  "parasail",
  "edlib",
  "rapidfuzz",
  "isovar",
  "orjson",
  "xarray",
  "salmon",
)


def classify_comparator_families(arm_label: str) -> set[str]:
  """Map a benchmark arm label to canonical comparator family tags.

  Returns an empty set for Parakeet arms.
  """
  low = arm_label.strip().lower()
  if not low or low.startswith(("parakeet", "pk-", "pk_")):
    return set()

  families: set[str] = set()
  if "triton" in low or "rawkernel" in low or "raw kernel" in low or "numba-cuda" in low or "numba cuda" in low:
    families.add("triton_raw_gpu")
  if "torch" in low:
    families.add("pytorch")
    if "compile" in low or "inductor" in low:
      families.add("torch_compile")
  if "jax" in low:
    families.add("jax")
  if "numba" in low and "cuda" not in low:
    families.add("numba")
  if "numpy" in low or "scipy" in low:
    families.add("numpy_scipy")
  if "cupy" in low and "triton_raw_gpu" not in families:
    families.add("cupy")
  if "pandas" in low and "cudf" not in low:
    families.add("pandas")
  if "polars" in low:
    families.add("polars")
  if "duckdb" in low:
    families.add("duckdb")
  if "pyarrow" in low:
    families.add("pyarrow")
  if "cudf" in low:
    families.add("cudf")
  if any(tok in low for tok in _DOMAIN_TOKENS):
    families.add("domain")
  return families


@dataclass(frozen=True)
class SourceRef:
  """A clickable link to a concrete implementation function or file in this repo."""

  label: str
  path: str
  symbol: str | None = None


@dataclass(frozen=True)
class WorkloadComparatorRule:
  """Per-workload comparator override when a suite mixes workload paradigms."""

  workload_prefixes: tuple[str, ...]
  required_gpu: tuple[str, ...]
  required_cpu: tuple[str, ...]
  not_applicable_reasons: tuple[tuple[str, str, str], ...] = ()


@dataclass(frozen=True)
class BenchmarkSpec:
  """Metadata for one benchmark workload or section."""

  id: str
  suite: str
  section: int
  title: str
  supports_gpu: bool
  supports_cpu: bool
  parakeet_sources: tuple[SourceRef, ...]
  comparator_sources: tuple[SourceRef, ...]
  cpu_only_reason: str | None = None
  category: str = "dense_tensor"
  required_gpu_comparators: tuple[str, ...] = ()
  required_cpu_comparators: tuple[str, ...] = ()
  not_applicable_reasons: tuple[tuple[str, str, str], ...] = ()
  workload_rules: tuple[WorkloadComparatorRule, ...] = ()
  default_in_all: bool = True


SUITES: tuple[str, ...] = (
  "array",
  "nanogpt",
  "diverse",
  "scientific",
  "bio",
  "trees",
  "pandas",
  "isovar",
  "cuda_compilers",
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
  "cigar_walk",
)


BENCHMARKS: tuple[BenchmarkSpec, ...] = (
  BenchmarkSpec(
    id="json_parsing",
    suite="json_parsing",
    section=28,
    title="Data-parallel JSON and NDJSON parsing",
    supports_gpu=True,
    supports_cpu=True,
    category="tabular",
    required_gpu_comparators=("cupy", "triton_raw_gpu"),
    required_cpu_comparators=("numpy_scipy", "numba"),
    workload_rules=(
      WorkloadComparatorRule(
        workload_prefixes=("structural_index",),
        required_gpu=("cupy", "pytorch", "jax"),
        required_cpu=("numpy_scipy", "numba", "pytorch", "jax"),
      ),
      WorkloadComparatorRule(
        workload_prefixes=("ndjson_columns",),
        required_gpu=("triton_raw_gpu", "cudf"),
        required_cpu=("pandas", "polars", "pyarrow", "numba"),
      ),
      WorkloadComparatorRule(
        workload_prefixes=("nested_json",),
        required_gpu=("domain",),
        required_cpu=("pandas", "domain"),
        not_applicable_reasons=(
          ("both", "pytorch", "Arbitrary-key nested JSON decoding has no native PyTorch op"),
          ("both", "jax", "Arbitrary-key nested JSON decoding has no native JAX op"),
          ("gpu", "cudf", "cuDF lacks nested arbitrary-key-order JSON normalization"),
        ),
      ),
    ),
    parakeet_sources=(
      SourceRef("Structural token index", "benchmarks/json_parsing.py", "json_structural_index"),
      SourceRef("NDJSON columnar parser", "benchmarks/json_parsing.py", "parse_ndjson_columns"),
      SourceRef("Nested JSON extractor", "benchmarks/json_parsing.py", "parse_nested_json_array"),
    ),
    comparator_sources=(SourceRef("Vectorized NumPy & columnar baselines", "benchmarks/json_parsing.py", "run"),),
    default_in_all=True,
  ),
  BenchmarkSpec(
    id="irregular_events_tokens",
    suite="ragged_inputs",
    section=27,
    title="Irregular histories, packed tokens and grouped products",
    supports_gpu=True,
    supports_cpu=True,
    category="dense_tensor",
    required_gpu_comparators=("jax", "pytorch"),
    required_cpu_comparators=("jax", "pytorch", "numba"),
    parakeet_sources=(
      SourceRef("Event windows", "benchmarks/ragged_inputs.py", "windowed"),
      SourceRef("Token counts", "benchmarks/ragged_inputs.py", "token_sum"),
      SourceRef("Grouped products", "parakeet/lib/ragged_lib.py", "grouped_matmul"),
    ),
    comparator_sources=(
      SourceRef("Vectorized event sums", "benchmarks/ragged_inputs.py", "event_ref"),
      SourceRef("JAX ragged dot", "benchmarks/ragged_inputs.py", "measure_grouped"),
    ),
  ),
  BenchmarkSpec(
    id="periodic_atoms_and_molecules",
    suite="atomistic_inputs",
    section=26,
    title="Periodic atomistic and molecular workloads",
    supports_gpu=True,
    supports_cpu=True,
    category="dense_tensor",
    required_gpu_comparators=("jax", "pytorch"),
    required_cpu_comparators=("jax", "pytorch", "numba"),
    workload_rules=(
      WorkloadComparatorRule(
        workload_prefixes=("ingest",),
        required_gpu=("domain",),
        required_cpu=("domain",),
        not_applicable_reasons=(
          ("both", "pytorch", "SMILES parsing into Morgan fingerprints is an RDKit domain operation"),
          ("both", "jax", "SMILES parsing into Morgan fingerprints is an RDKit domain operation"),
        ),
      ),
      WorkloadComparatorRule(
        workload_prefixes=("resident",),
        required_gpu=("domain", "jax", "pytorch"),
        required_cpu=("domain", "jax", "pytorch", "numba"),
      ),
    ),
    parakeet_sources=(
      SourceRef("Periodic image enumeration", "parakeet/atomistic.py", "periodic_neighbors"),
      SourceRef("Lennard-Jones energy", "parakeet/atomistic.py", "pair_energy"),
    ),
    comparator_sources=(SourceRef("Vectorized and RDKit comparisons", "benchmarks/atomistic_inputs.py", "run"),),
  ),
  BenchmarkSpec(
    id="local_postings",
    suite="local_containers",
    section=25,
    title="Document frequency from term postings",
    supports_gpu=True,
    supports_cpu=True,
    category="irregular_systems",
    required_gpu_comparators=("cupy", "jax", "pytorch"),
    required_cpu_comparators=("numpy_scipy", "numba", "jax", "pytorch"),
    parakeet_sources=(SourceRef("Compiled postings", "benchmarks/local_containers.py", "grouped_queries"),),
    comparator_sources=(SourceRef("Vectorized grouping", "benchmarks/local_containers.py", "vectorized"),),
  ),
  BenchmarkSpec(
    id="sparse_and_alignment",
    suite="columnar_inputs",
    section=24,
    title="Sparse products and alignment coverage",
    supports_gpu=True,
    supports_cpu=True,
    category="tabular",
    required_gpu_comparators=("cupy", "pytorch", "jax"),
    required_cpu_comparators=("numpy_scipy", "numba", "pytorch", "jax"),
    parakeet_sources=(
      SourceRef("CSR row normalization", "parakeet/sparse.py", "normalize_rows"),
      SourceRef("Aligned-base coverage", "parakeet/alignment.py", "coverage"),
    ),
    comparator_sources=(SourceRef("Sparse and columnar references", "benchmarks/columnar_inputs.py", "run"),),
  ),
  BenchmarkSpec(
    id="named_climate",
    suite="labeled_arrays",
    section=23,
    title="Labeled climate arrays",
    supports_gpu=True,
    supports_cpu=True,
    category="dense_tensor",
    required_gpu_comparators=("domain", "jax", "pytorch"),
    required_cpu_comparators=("domain", "jax", "pytorch", "numba"),
    parakeet_sources=(SourceRef("Named temperature differences", "benchmarks/labeled_arrays.py", "tendency"),),
    comparator_sources=(SourceRef("Native xarray", "benchmarks/labeled_arrays.py", "run"),),
  ),
  BenchmarkSpec(
    id="torch_tensor",
    suite="torch_interop",
    section=22,
    title="One PyTorch function across compilers",
    supports_gpu=True,
    supports_cpu=True,
    category="dense_tensor",
    required_gpu_comparators=("pytorch", "torch_compile", "jax"),
    required_cpu_comparators=("pytorch", "torch_compile", "jax"),
    not_applicable_reasons=(("cpu", "numba", "Evaluates PyTorch tensor interop and autodiff compilers"),),
    parakeet_sources=(SourceRef("Shared projection", "benchmarks/torch_interop.py", "projection"),),
    comparator_sources=(SourceRef("torch.compile and eager", "benchmarks/torch_interop.py", "run"),),
  ),
  BenchmarkSpec(
    id="subbyte_gather",
    suite="packed_sequences",
    section=21,
    title="Two-bit reference windows",
    supports_gpu=True,
    supports_cpu=True,
    category="dense_tensor",
    required_gpu_comparators=("jax", "pytorch", "torch_compile"),
    required_cpu_comparators=("jax", "pytorch", "numba"),
    parakeet_sources=(SourceRef("2-bit indexed gather", "benchmarks/packed_sequences.py", "gather"),),
    comparator_sources=(SourceRef("JAX packed gather", "benchmarks/packed_sequences.py", "run"),),
  ),
  BenchmarkSpec(
    id="dictionary_labels",
    suite="dictionary_columns",
    section=20,
    title="Filter orders by status",
    supports_gpu=True,
    supports_cpu=True,
    category="tabular",
    required_gpu_comparators=("jax", "pytorch"),
    required_cpu_comparators=("jax", "pytorch", "numba"),
    workload_rules=(
      WorkloadComparatorRule(
        workload_prefixes=("native",),
        required_gpu=("cudf",),
        required_cpu=("pandas", "polars", "pyarrow"),
        not_applicable_reasons=(
          ("both", "jax", "Native pandas Categorical / Arrow DictionaryArray ingestion has no JAX type"),
          ("both", "pytorch", "Native pandas Categorical / Arrow DictionaryArray ingestion has no PyTorch type"),
        ),
      ),
    ),
    parakeet_sources=(SourceRef("Label equality", "benchmarks/dictionary_columns.py", "matches"),),
    comparator_sources=(SourceRef("pandas and JAX", "benchmarks/dictionary_columns.py", "run"),),
  ),
  BenchmarkSpec(
    id="causal_stencil",
    suite="wavefront_stencils",
    section=19,
    title="3D Poisson sweep and sensitivity",
    supports_gpu=True,
    supports_cpu=True,
    category="dense_tensor",
    required_gpu_comparators=("jax", "pytorch"),
    required_cpu_comparators=("jax", "pytorch", "numba"),
    parakeet_sources=(SourceRef("3D stencil", "benchmarks/wavefront_stencils.py", "sweep"),),
    comparator_sources=(SourceRef("JAX rolling hyperplanes", "benchmarks/wavefront_stencils.py", "run"),),
  ),
  BenchmarkSpec(
    id="nested_log_pool",
    suite="segmented_normalization",
    section=18,
    title="Nested CSR log pooling and gradient",
    supports_gpu=True,
    supports_cpu=True,
    category="dense_tensor",
    required_gpu_comparators=("jax", "pytorch"),
    required_cpu_comparators=("jax", "pytorch", "numba"),
    parakeet_sources=(SourceRef("Two-level log pooling", "benchmarks/segmented_normalization.py", "pool"),),
    comparator_sources=(SourceRef("Sorted JAX segment reductions", "benchmarks/segmented_normalization.py", "run"),),
  ),
  BenchmarkSpec(
    id="index_order",
    suite="index_networks",
    section=17,
    title="Graph paths, expected rewards and Q/K/V projections",
    supports_gpu=True,
    supports_cpu=True,
    category="dense_tensor",
    required_gpu_comparators=("jax", "pytorch", "torch_compile"),
    required_cpu_comparators=("jax", "pytorch", "numba"),
    parakeet_sources=(
      SourceRef("Product, reachability and bottleneck programs", "benchmarks/index_networks.py", "cases"),
    ),
    comparator_sources=(SourceRef("Factored JAX calculations", "benchmarks/index_networks.py", "run"),),
  ),
  BenchmarkSpec(
    id="1nn",
    suite="array",
    section=1,
    title="Exact 1-NN search",
    supports_gpu=True,
    supports_cpu=True,
    category="dense_tensor",
    required_gpu_comparators=("pytorch", "torch_compile", "jax", "cupy", "domain"),
    required_cpu_comparators=("pytorch", "torch_compile", "jax", "numba", "numpy_scipy", "domain"),
    parakeet_sources=(
      SourceRef("nearest_numpy / comp / par / exact_1nn", "examples/algebraic_gallery.py", "nearest_numpy"),
    ),
    comparator_sources=(
      SourceRef("Faiss / PyTorch / JAX / PyKeOps / Numba harness", "benchmarks/release_comparison.py", "adapters"),
    ),
  ),
  BenchmarkSpec(
    id="rbf",
    suite="array",
    section=2,
    title="Gaussian / RBF kernel regression",
    supports_gpu=True,
    supports_cpu=True,
    category="dense_tensor",
    required_gpu_comparators=("pytorch", "torch_compile", "jax", "cupy", "domain"),
    required_cpu_comparators=("pytorch", "torch_compile", "jax", "numba", "numpy_scipy", "domain"),
    parakeet_sources=(
      SourceRef("rbf_regression_numpy / helpers / comp / par", "examples/algebraic_gallery.py", "rbf_regression_numpy"),
    ),
    comparator_sources=(
      SourceRef("PyTorch / JAX / PyKeOps / Numba harness", "benchmarks/release_comparison.py", "adapters"),
    ),
  ),
  BenchmarkSpec(
    id="causal",
    suite="array",
    section=3,
    title="Causal self-attention",
    supports_gpu=True,
    supports_cpu=True,
    category="dense_tensor",
    required_gpu_comparators=("pytorch", "torch_compile", "jax", "cupy"),
    required_cpu_comparators=("pytorch", "torch_compile", "jax", "numba", "numpy_scipy"),
    parakeet_sources=(
      SourceRef("causal_attention_numpy / helpers / par", "examples/algebraic_gallery.py", "causal_attention_numpy"),
    ),
    comparator_sources=(
      SourceRef("PyTorch SDPA / JAX / CuPy harness", "benchmarks/release_comparison.py", "adapters"),
    ),
  ),
  BenchmarkSpec(
    id="split",
    suite="array",
    section=4,
    title="GBDT histogram split",
    supports_gpu=True,
    supports_cpu=True,
    category="dense_tensor",
    required_gpu_comparators=("pytorch", "torch_compile", "jax", "cupy"),
    required_cpu_comparators=("pytorch", "torch_compile", "jax", "numba", "numpy_scipy"),
    parakeet_sources=(
      SourceRef("gbdt_split_numpy / comp / par / loop", "examples/algebraic_gallery.py", "gbdt_split_numpy"),
    ),
    comparator_sources=(
      SourceRef("JAX / PyTorch / Numba / CuPy harness", "benchmarks/release_comparison.py", "adapters"),
    ),
  ),
  BenchmarkSpec(
    id="trees",
    suite="trees",
    section=4,
    title="GBDT decision-tree training",
    supports_gpu=True,
    supports_cpu=True,
    category="irregular_systems",
    required_gpu_comparators=("domain",),
    required_cpu_comparators=("domain",),
    not_applicable_reasons=(
      (
        "both",
        "pytorch",
        "Histogram decision-tree induction uses dedicated GBDT libraries (XGBoost/LightGBM/CatBoost)",
      ),
      ("both", "jax", "Histogram decision-tree induction uses dedicated GBDT libraries (XGBoost/LightGBM/CatBoost)"),
    ),
    parakeet_sources=(
      SourceRef("Parakeet BFS / BFS->DFS tree builders", "examples/cudatree_gbdt.py", "fit_cudatree_gbdt"),
    ),
    comparator_sources=(
      SourceRef("XGBoost / LightGBM / scikit-learn harness", "benchmarks/tree_models.py", "run_benchmark"),
    ),
  ),
  BenchmarkSpec(
    id="cce",
    suite="array",
    section=5,
    title="Linear cross-entropy",
    supports_gpu=True,
    supports_cpu=True,
    category="dense_tensor",
    required_gpu_comparators=("pytorch", "torch_compile", "jax", "cupy"),
    required_cpu_comparators=("pytorch", "torch_compile", "jax", "numba", "numpy_scipy"),
    parakeet_sources=(
      SourceRef("cross_entropy_numpy / helpers / par", "examples/algebraic_gallery.py", "cross_entropy_numpy"),
    ),
    comparator_sources=(SourceRef("PyTorch / JAX / CuPy harness", "benchmarks/release_comparison.py", "adapters"),),
  ),
  BenchmarkSpec(
    id="nanogpt",
    suite="nanogpt",
    section=6,
    title="End-to-end nanoGPT training",
    supports_gpu=True,
    supports_cpu=True,
    category="dense_tensor",
    required_gpu_comparators=("pytorch", "torch_compile", "jax"),
    required_cpu_comparators=("pytorch", "torch_compile", "jax"),
    not_applicable_reasons=(("cpu", "numba", "Full Transformer reverse-mode AD + Adam step has no native Numba AD"),),
    parakeet_sources=(
      SourceRef("NanoGPT model", "examples/nanogpt.py", "loss"),
      SourceRef("batched & nn.Module train_step", "benchmarks/nanogpt_bench.py", "loss_batched"),
    ),
    comparator_sources=(
      SourceRef("PyTorch / torch.compile / JAX harness", "benchmarks/nanogpt_bench.py", "bench_torch"),
    ),
  ),
  BenchmarkSpec(
    id="cuda_compilers",
    suite="cuda_compilers",
    section=6,
    title="CUDA compiler backends (NVRTC vs. nvcc vs. direct PTX)",
    supports_gpu=True,
    supports_cpu=False,
    category="compiler_ablation",
    required_gpu_comparators=("pytorch", "torch_compile", "jax"),
    required_cpu_comparators=(),
    default_in_all=False,
    parakeet_sources=(
      SourceRef("direct PTX emitter", "parakeet/backends/ptx.py", None),
      SourceRef("CUDA driver & NVRTC/nvcc pipeline", "parakeet/backends/cuda.py", "CuPyDriver"),
    ),
    comparator_sources=(
      SourceRef("nanoGPT compiler comparison runner", "benchmarks/nanogpt_bench.py", "bench_parakeet"),
    ),
  ),
  BenchmarkSpec(
    id="bilateral",
    suite="diverse",
    section=7,
    title="2D bilateral image filter",
    supports_gpu=True,
    supports_cpu=True,
    category="dense_tensor",
    required_gpu_comparators=("pytorch", "torch_compile", "jax"),
    required_cpu_comparators=("pytorch", "torch_compile", "jax", "numba"),
    parakeet_sources=(
      SourceRef("bilateral_filter_par / comp", "examples/diverse_algorithms.py", "bilateral_filter_par"),
    ),
    comparator_sources=(
      SourceRef("PyTorch / JAX / Numba / scikit-image harness", "benchmarks/diverse_suite.py", "bench_bilateral"),
    ),
  ),
  BenchmarkSpec(
    id="sinkhorn",
    suite="diverse",
    section=8,
    title="Sinkhorn optimal transport",
    supports_gpu=True,
    supports_cpu=True,
    category="dense_tensor",
    required_gpu_comparators=("pytorch", "torch_compile", "jax"),
    required_cpu_comparators=("pytorch", "torch_compile", "jax", "numba"),
    not_applicable_reasons=(
      (
        "cpu",
        "numpy_scipy",
        "SciPy cdist+logsumexp is >50x slower at suite scale and skipped in favor of JIT baselines",
      ),
    ),
    parakeet_sources=(
      SourceRef(
        "sinkhorn_precomp_numpy / sinkhorn_online_par", "examples/diverse_algorithms.py", "sinkhorn_precomp_numpy"
      ),
    ),
    comparator_sources=(
      SourceRef("PyTorch / JAX / Numba / NumPy harness", "benchmarks/diverse_suite.py", "bench_sinkhorn"),
    ),
  ),
  BenchmarkSpec(
    id="lorenz",
    suite="diverse",
    section=9,
    title="Lorenz-63 RK4 chaotic ODE ensemble",
    supports_gpu=True,
    supports_cpu=True,
    category="dense_tensor",
    required_gpu_comparators=("pytorch", "torch_compile", "jax"),
    required_cpu_comparators=("pytorch", "torch_compile", "jax", "numba"),
    not_applicable_reasons=(
      ("cpu", "numpy_scipy", "NumPy RK4 loop is >500x slower at suite scale and skipped in favor of JIT baselines"),
    ),
    parakeet_sources=(
      SourceRef("lorenz_rk4_par / lorenz_rk4_numpy", "examples/diverse_algorithms.py", "lorenz_rk4_par"),
    ),
    comparator_sources=(
      SourceRef("JAX / PyTorch / Numba / NumPy harness", "benchmarks/diverse_suite.py", "bench_lorenz"),
    ),
  ),
  BenchmarkSpec(
    id="logreg",
    suite="diverse",
    section=10,
    title="L2-regularized logistic regression",
    supports_gpu=True,
    supports_cpu=True,
    category="dense_tensor",
    required_gpu_comparators=("pytorch", "torch_compile", "jax"),
    required_cpu_comparators=("pytorch", "torch_compile", "jax", "numba", "numpy_scipy", "domain"),
    parakeet_sources=(
      SourceRef("logreg_train_fused_par / manual / grad", "examples/diverse_algorithms.py", "logreg_train_grad"),
    ),
    comparator_sources=(
      SourceRef("JAX / PyTorch / Numba / scikit-learn harness", "benchmarks/diverse_suite.py", "bench_logreg"),
    ),
  ),
  BenchmarkSpec(
    id="graph_dp",
    suite="diverse",
    section=11,
    title="Sparse graph PageRank, DTW, and HMM Viterbi",
    supports_gpu=True,
    supports_cpu=True,
    category="dense_tensor",
    required_gpu_comparators=("pytorch", "jax"),
    required_cpu_comparators=("pytorch", "jax", "numba"),
    parakeet_sources=(
      SourceRef("pagerank_csr_par", "examples/diverse_algorithms.py", "pagerank_csr_par"),
      SourceRef("dtw_batch_par / viterbi_batch_par", "examples/diverse_algorithms.py", "dtw_batch_par"),
    ),
    comparator_sources=(
      SourceRef("SciPy sparse / Numba / PyTorch / JAX harness", "benchmarks/diverse_suite.py", "bench_pagerank"),
      SourceRef(
        "Resident CUDA inputs and independent references", "benchmarks/graph_sequence_gpu.py", "run_graph_sequence"
      ),
    ),
  ),
  BenchmarkSpec(
    id="scientific",
    suite="scientific",
    section=12,
    title="Scientific computing (Black-Scholes, Mandelbrot, N-Body, Jacobi, EMA, K-Means)",
    supports_gpu=True,
    supports_cpu=True,
    category="dense_tensor",
    required_gpu_comparators=("pytorch", "torch_compile", "jax"),
    required_cpu_comparators=("pytorch", "torch_compile", "jax", "numba"),
    parakeet_sources=(
      SourceRef(
        "Black-Scholes / Mandelbrot / N-Body / Jacobi / EMA / K-Means",
        "benchmarks/scientific_suite.py",
        "black_scholes_numpy",
      ),
    ),
    comparator_sources=(
      SourceRef("Numba / PyTorch / JAX / CuPy / SciPy harness", "benchmarks/scientific_suite.py", "run_all"),
    ),
  ),
  BenchmarkSpec(
    id="bio_gpu",
    suite="bio",
    section=13,
    title="Bioinformatics & structural biology (data-parallel GPU + CPU)",
    supports_gpu=True,
    supports_cpu=True,
    category="dense_tensor",
    required_gpu_comparators=("pytorch", "jax"),
    required_cpu_comparators=("pytorch", "jax", "numba"),
    workload_rules=(
      WorkloadComparatorRule(
        workload_prefixes=("gotoh", "edit_distance"),
        required_gpu=("triton_raw_gpu",),
        required_cpu=("numba", "domain"),
        not_applicable_reasons=(
          ("both", "pytorch", "Bit-parallel Myers edit distance & affine Gotoh DP use custom kernels/C SIMD libraries"),
          ("both", "jax", "Bit-parallel Myers edit distance & affine Gotoh DP use custom kernels/C SIMD libraries"),
        ),
      ),
    ),
    parakeet_sources=(
      SourceRef("myers / gotoh / kabsch_rmsd", "examples/bio_algorithms.py", "myers_edit_distance"),
      SourceRef("tanimoto / single_pass_pileup", "examples/bio_gallery.py", "tanimoto_nearest_hit"),
      SourceRef("dihedral_backbone / contact_map", "examples/bio_extended.py", "dihedral_backbone_comp"),
    ),
    comparator_sources=(
      SourceRef(
        "rapidfuzz / edlib / parasail / Biotite / RDKit / Numba / PyTorch / CuPy",
        "benchmarks/bio_head_to_head.py",
        "run_all",
      ),
    ),
  ),
  BenchmarkSpec(
    id="bio_cpu_seq",
    suite="bio",
    section=13,
    title="Bioinformatics k-mer indexing, FASTQ, and RNA-seq EM",
    supports_gpu=True,
    supports_cpu=True,
    category="irregular_systems",
    required_gpu_comparators=("triton_raw_gpu",),
    required_cpu_comparators=("numba",),
    not_applicable_reasons=(
      ("both", "pytorch", "Open-addressed k-mer hash tables and rolling FASTQ parsers have no native PyTorch op"),
      ("both", "jax", "Open-addressed k-mer hash tables and rolling FASTQ parsers have no native JAX primitive"),
    ),
    parakeet_sources=(
      SourceRef("stream_map_long_reads", "examples/patro_longread_rna.py", "stream_map_long_reads"),
      SourceRef("fastq_kmers / rnaseq_quant_kmer_em", "examples/bio_extended.py", "fastq_kmers_rolling"),
    ),
    comparator_sources=(
      SourceRef("matched Numba scoring / salmon / Biotite harness", "benchmarks/bio_head_to_head.py", "run_all"),
    ),
  ),
  BenchmarkSpec(
    id="isovar",
    suite="isovar",
    section=13,
    title="OpenVax Isovar RNA-seq variant assembly & translation",
    supports_gpu=True,
    supports_cpu=True,
    category="irregular_systems",
    required_gpu_comparators=("triton_raw_gpu",),
    required_cpu_comparators=("numba", "domain"),
    not_applicable_reasons=(
      ("both", "pytorch", "Variable-length contig overlap assembly & codon translation has no dense tensor equivalent"),
      ("both", "jax", "Variable-length contig overlap assembly & codon translation has no dense tensor equivalent"),
    ),
    parakeet_sources=(
      SourceRef("partition / assemble / translate", "examples/isovar_assembly.py", "run_isovar_parakeet"),
    ),
    comparator_sources=(SourceRef("Numba / pure Python / openvax-isovar harness", "benchmarks/isovar_bench.py", None),),
  ),
  BenchmarkSpec(
    id="cigar_walk",
    suite="cigar_walk",
    section=13,
    title="100k-read CIGAR geometry, multi-locus projection & BAM aux tag extraction",
    supports_gpu=False,
    supports_cpu=True,
    cpu_only_reason="Ragged binary BAM auxiliary tag scanning and variable-length CIGAR projection target CPU alignment ingestion pipelines.",
    category="irregular_systems",
    required_cpu_comparators=("numba",),
    not_applicable_reasons=(
      (
        "cpu",
        "pytorch",
        "Variable-length CIGAR block geometry and BAM binary tag parsing have no dense tensor equivalent",
      ),
      ("cpu", "jax", "Variable-length CIGAR block geometry and BAM binary tag parsing have no dense tensor equivalent"),
    ),
    parakeet_sources=(
      SourceRef("cigar_geometry / project_loci / decode_bases", "parakeet/alignment.py", "cigar_geometry"),
      SourceRef("integer_tag / float_tag / string_tag", "parakeet/alignment.py", "integer_tag"),
    ),
    comparator_sources=(
      SourceRef("matched Numba / pure Python CIGAR & BAM aux harness", "benchmarks/cigar_walk.py", "run_benchmark"),
    ),
    default_in_all=True,
  ),
  BenchmarkSpec(
    id="pandas",
    suite="pandas",
    section=14,
    title="Tabular / pandas and idiomatic Python styles",
    supports_gpu=True,
    supports_cpu=True,
    category="tabular",
    required_gpu_comparators=("cudf",),
    required_cpu_comparators=("pandas", "polars", "duckdb"),
    not_applicable_reasons=(
      (
        "both",
        "pytorch",
        "Relational joins, merge_asof, and string pipelines use DataFrame engines (Polars/DuckDB/cuDF)",
      ),
      ("both", "jax", "Relational joins, merge_asof, and string pipelines use DataFrame engines (Polars/DuckDB/cuDF)"),
    ),
    workload_rules=(
      WorkloadComparatorRule(
        workload_prefixes=("record_portfolio", "gc_content"),
        required_gpu=("pytorch", "jax"),
        required_cpu=("pytorch", "jax", "numba", "numpy_scipy"),
        not_applicable_reasons=(
          ("both", "cudf", "Idiomatic array/record micro-workload uses array/JIT baselines rather than DataFrame SQL"),
          ("cpu", "duckdb", "Idiomatic array/record micro-workload uses array/JIT baselines rather than DataFrame SQL"),
        ),
      ),
      WorkloadComparatorRule(
        workload_prefixes=("index_alignment", "range_alignment"),
        required_gpu=("cudf",),
        required_cpu=("pandas", "polars"),
        not_applicable_reasons=(("cpu", "duckdb", "pandas Series index alignment is a DataFrame-library operation"),),
      ),
      WorkloadComparatorRule(
        workload_prefixes=("timeseries", "ewm_expanding"),
        required_gpu=("cudf",),
        required_cpu=("pandas", "polars"),
        not_applicable_reasons=(("cpu", "duckdb", "SQL lacks a native exponential moving average window function"),),
      ),
      WorkloadComparatorRule(
        workload_prefixes=("merge_asof",),
        required_gpu=(),
        required_cpu=("pandas", "polars", "duckdb"),
        not_applicable_reasons=(("gpu", "cudf", "cuDF does not implement merge_asof"),),
      ),
    ),
    parakeet_sources=(SourceRef("parakeet.pandas compiler adapter", "parakeet/pandas.py", None),),
    comparator_sources=(
      SourceRef("pandas / pyarrow / Parakeet tabular harness", "benchmarks/pandas_suite.py", "run_all"),
    ),
  ),
)

BENCHMARKS_BY_ID: dict[str, BenchmarkSpec] = {b.id: b for b in BENCHMARKS}
BENCHMARKS_BY_SUITE: dict[str, tuple[BenchmarkSpec, ...]] = {
  s: tuple(b for b in BENCHMARKS if b.suite == s) for s in SUITES
}
DEFAULT_SUITES: tuple[str, ...] = tuple(
  s for s in SUITES if any(b.default_in_all for b in BENCHMARKS_BY_SUITE.get(s, ()))
)


def _spec_and_rule_for_workload(
  stage: str, workload: str
) -> tuple[BenchmarkSpec | None, WorkloadComparatorRule | None]:
  specs = BENCHMARKS_BY_SUITE.get(stage, ())
  if not specs:
    return None, None
  spec = specs[0]
  low = workload.lower()
  if len(specs) > 1:
    if stage == "array":
      match_id = "1nn" if low == "nn" else low
      spec = BENCHMARKS_BY_ID.get(match_id, spec)
    elif stage == "diverse":
      if low.startswith(("pagerank", "dtw", "viterbi")):
        spec = BENCHMARKS_BY_ID["graph_dp"]
      else:
        spec = BENCHMARKS_BY_ID.get(low.split("_", 1)[0], spec)
    elif stage == "bio":
      spec = BENCHMARKS_BY_ID["bio_cpu_seq" if low.startswith(("fastq", "patro", "rnaseq")) else "bio_gpu"]
  for rule in spec.workload_rules:
    if any(low.startswith(pfx) for pfx in rule.workload_prefixes):
      return spec, rule
  return spec, None


def required_comparators_for_workload(stage: str, workload: str, device: str) -> tuple[str, ...]:
  """Return required comparator families for ``(stage, workload)`` on ``device`` (``'gpu'`` or ``'cpu'``)."""
  spec, rule = _spec_and_rule_for_workload(stage, workload)
  if spec is None:
    return ()
  if rule is not None:
    return rule.required_gpu if device == "gpu" else rule.required_cpu
  return spec.required_gpu_comparators if device == "gpu" else spec.required_cpu_comparators


def not_applicable_for_workload(stage: str, workload: str, device: str) -> dict[str, str]:
  """Return ``{family: reason}`` for comparators explicitly marked N/A on ``device``."""
  spec, rule = _spec_and_rule_for_workload(stage, workload)
  if spec is None:
    return {}
  reasons = rule.not_applicable_reasons if rule is not None else spec.not_applicable_reasons
  return {family: reason for tier, family, reason in reasons if tier in ("both", device)}


@lru_cache(maxsize=64)
def _symbol_lines(rel_path: str) -> dict[str, int]:
  path = REPO_ROOT / rel_path
  tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
  found: dict[str, int] = {}
  for node in ast.walk(tree):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
      found.setdefault(node.name, int(node.lineno))
  return found


def resolve_symbol_line(rel_path: str, symbol: str | None) -> int | None:
  """Return the 1-based definition line of ``symbol`` in ``rel_path``, or ``None``."""
  if symbol is None:
    return None
  return _symbol_lines(rel_path).get(symbol)


def resolve_source_url(ref: SourceRef) -> str:
  """Return the canonical GitHub blob URL for ``ref`` (with ``#L<line>`` when available)."""
  line = resolve_symbol_line(ref.path, ref.symbol)
  if line is not None:
    return f"{GITHUB_BLOB_BASE}/{ref.path}#L{line}"
  return f"{GITHUB_BLOB_BASE}/{ref.path}"
