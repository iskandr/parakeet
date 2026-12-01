"""Declarative registry of all Parakeet benchmarks, device support, and source links.

Every benchmark section in ``docs/release-benchmarks.md`` maps to one or more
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


@dataclass(frozen=True)
class SourceRef:
  """A clickable link to a concrete implementation function or file in this repo."""

  label: str
  path: str
  symbol: str | None = None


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
)


BENCHMARKS: tuple[BenchmarkSpec, ...] = (
  BenchmarkSpec(
    id="irregular_events_tokens",
    suite="ragged_inputs",
    section=27,
    title="Irregular event histories and packed token batches",
    supports_gpu=True,
    supports_cpu=True,
    parakeet_sources=(
      SourceRef("Event windows", "benchmarks/ragged_inputs.py", "windowed"),
      SourceRef("Token counts", "benchmarks/ragged_inputs.py", "token_sum"),
    ),
    comparator_sources=(SourceRef("Vectorized event sums", "benchmarks/ragged_inputs.py", "event_ref"),),
  ),
  BenchmarkSpec(
    id="periodic_atoms_and_molecules",
    suite="atomistic_inputs",
    section=26,
    title="Periodic atomistic and molecular workloads",
    supports_gpu=True,
    supports_cpu=True,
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
    title="Typed postings and parallel lookups",
    supports_gpu=True,
    supports_cpu=True,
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
    parakeet_sources=(SourceRef("Shared projection", "benchmarks/torch_interop.py", "projection"),),
    comparator_sources=(SourceRef("torch.compile and eager", "benchmarks/torch_interop.py", "run"),),
  ),
  BenchmarkSpec(
    id="subbyte_gather",
    suite="packed_sequences",
    section=21,
    title="Sub-byte sequence indexing",
    supports_gpu=True,
    supports_cpu=True,
    parakeet_sources=(SourceRef("2-bit indexed gather", "benchmarks/packed_sequences.py", "gather"),),
    comparator_sources=(SourceRef("JAX packed gather", "benchmarks/packed_sequences.py", "run"),),
  ),
  BenchmarkSpec(
    id="dictionary_labels",
    suite="dictionary_columns",
    section=20,
    title="Dictionary label comparisons",
    supports_gpu=True,
    supports_cpu=True,
    parakeet_sources=(SourceRef("Label equality", "benchmarks/dictionary_columns.py", "matches"),),
    comparator_sources=(SourceRef("pandas and JAX", "benchmarks/dictionary_columns.py", "run"),),
  ),
  BenchmarkSpec(
    id="causal_stencil",
    suite="wavefront_stencils",
    section=19,
    title="N-dimensional causal wavefronts",
    supports_gpu=True,
    supports_cpu=True,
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
    parakeet_sources=(SourceRef("Two-level log pooling", "benchmarks/segmented_normalization.py", "pool"),),
    comparator_sources=(SourceRef("Sorted JAX segment reductions", "benchmarks/segmented_normalization.py", "run"),),
  ),
  BenchmarkSpec(
    id="index_order",
    suite="index_networks",
    section=17,
    title="Distributive index-network planning",
    supports_gpu=True,
    supports_cpu=True,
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
    supports_gpu=False,
    supports_cpu=True,
    cpu_only_reason="Recursive histogram tree construction uses dynamic per-node split queues on host CPU.",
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
    supports_gpu=False,
    supports_cpu=True,
    cpu_only_reason="Ragged variable-length byte sequences and dynamic open-addressing k-mer hash tables run on CPU.",
    parakeet_sources=(
      SourceRef("stream_map_long_reads", "examples/patro_longread_rna.py", "stream_map_long_reads"),
      SourceRef("fastq_kmers / rnaseq_quant_kmer_em", "examples/bio_extended.py", "fastq_kmers_rolling"),
    ),
    comparator_sources=(
      SourceRef("minimap2 / salmon / Biotite / Numba harness", "benchmarks/bio_head_to_head.py", "run_all"),
    ),
  ),
  BenchmarkSpec(
    id="isovar",
    suite="isovar",
    section=13,
    title="OpenVax Isovar RNA-seq variant assembly & translation",
    supports_gpu=False,
    supports_cpu=True,
    cpu_only_reason="Multi-contig greedy overlap string assembly uses variable-length per-locus contig buffers on CPU.",
    parakeet_sources=(
      SourceRef("partition / assemble / translate", "examples/isovar_assembly.py", "run_isovar_parakeet"),
    ),
    comparator_sources=(SourceRef("Numba / pure Python / openvax-isovar harness", "benchmarks/isovar_bench.py", None),),
  ),
  BenchmarkSpec(
    id="pandas",
    suite="pandas",
    section=14,
    title="Tabular / pandas and idiomatic Python styles",
    supports_gpu=False,
    supports_cpu=True,
    cpu_only_reason="Arrow C Data Interface tables, variable-length string columns, and DataFrame joins run on CPU.",
    parakeet_sources=(SourceRef("parakeet.pandas compiler adapter", "parakeet/pandas.py", None),),
    comparator_sources=(
      SourceRef("pandas / pyarrow / Parakeet tabular harness", "benchmarks/pandas_suite.py", "run_all"),
    ),
  ),
)

BENCHMARKS_BY_ID: dict[str, BenchmarkSpec] = {b.id: b for b in BENCHMARKS}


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
