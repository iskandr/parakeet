"""Parakeet: a runtime compiler for numerical Python.

Decorate an array-oriented function with :func:`jit` and Parakeet compiles a
type-specialised native version the first time it is called::

    import numpy as np
    import parakeet as par

    @par.jit
    def scaled_tanh(x, alpha=0.5, beta=0.3):
        return np.tanh(x * alpha) + beta

Array expressions are fused into single loops and run on every core (or on a
GPU with ``backend="metal"`` / ``backend="cuda"``).
"""

from __future__ import annotations

import math as _math

import numpy as _np

from . import (
  arrow,
  core_ops,
  dsl,
  einops,
  errors,
  frontend,
  lib,
  ndtypes,
  nn,
  numpy,
  optim,
  pandas,
  prims,
  ssa,
  syntax,
  transforms,
)
from ._version import __version__
from .alignment import (
  AlignmentBatch,
  AlignmentGeometry,
  CigarGeometry,
  LocusProjection,
  array_tag,
  char_tag,
  cigar_geometry,
  decode_bases,
  float_tag,
  from_alignment_arrow,
  from_packed_columns,
  from_pysam,
  integer_tag,
  iter_pysam,
  project_loci,
  soft_clip_bounds,
  splice_junctions,
  string_tag,
)
from .api import (
  DeviceArray,
  Specialization,
  TargetProfile,
  algebraic_signature,
  available_backends,
  jit,
  record,
  run,
  run_python_fn,
  seed,
  specialize,
  target_profile,
  to_device,
  to_host,
  typed_repr,
)
from .arrow import (
  ArrowStreamSource,
  DictionaryRemapper,
  MaskedArray,
  PackedValidityColumn,
  Table,
  from_arrow,
  from_arrow_stream,
  scan_parquet,
  to_arrow,
  to_arrow_stream,
)
from .atomistic import AtomTable, MolGraph, Neighbors, from_atoms, from_fingerprint, from_graph, from_molecules
from .compilation import measure_compilation
from .config import config, options
from .core_ops import prewarm_core
from .dlpack import from_dlpack
from .dsl import RewriteReport, show_rewrite
from .encoded import EncodedArray, SymbolArray, TokenBatch, from_biotite_sequence, rolling_symbol_ids
from .errors import (
  BackendError,
  BackendUnavailable,
  CompileError,
  FallbackWarning,
  ParakeetError,
  StaticValueError,
  TypeInferenceError,
  UnsupportedError,
)
from .frontend.decorators import macro
from .frontend.diagnose import find_broken_transform
from .index import FrozenHashTable, SortedIndex
from .lib.adverbs import (
  allpairs,
  checkpoint,
  custom_jvp,
  custom_vjp,
  each,
  filter,  # noqa: A004
  filter_reduce,
  fixed_list,
  fold,
  grad,
  hessian,
  hvp,
  imap,
  ipa_attention,
  ireduce,
  jacfwd,
  jacrev,
  jvp,
  jvp_for,
  linear_transpose,
  linearize,
  map,  # noqa: A004
  outer_map,
  parfor,
  reduce,
  scan,
  scatter_add,
  scatter_reduce,
  stop_gradient,
  tanimoto_topk,
  topk,
  topk_fold,
  value_and_grad,
  vjp,
  vjp_for,
)
from .lib.bytes_lib import parse_float32, parse_float64, parse_int64, split_bytes
from .lib.expand_lib import filter_pairs, flatmap
from .lib.pure import pmap1 as _pmap1
from .lib.pure import pmap2 as _pmap2
from .lib.pure import pmap2_trim as _pmap2_trim
from .lib.ragged_lib import (
  grouped_matmul,
  nested_segmented_logsumexp,
  partition_by_size,
  ragged_matmul,
  ragged_partition,
  segment_ids,
  segmented_histogram2d,
  segmented_log_softmax,
  segmented_logsumexp,
  segmented_map,
  segmented_parfor,
  segmented_reduce,
  segmented_scan,
  segmented_softmax,
  varlen_flash_attention,
)
from .lib.spatial_lib import block_sparse_attention, morton_order, spatial_cutoff_sum
from .lib.wavefront_lib import batched_wavefront, soft_align, wavefront
from .ndtypes import (
  Bool,
  Float32,
  Float64,
  Int8,
  Int16,
  Int32,
  Int64,
  StaticInt,
  UInt8,
  UInt16,
  UInt32,
  UInt64,
)
from .packed import BitPackedArray, PackedRows, packed_hamming, packed_tanimoto, reverse_complement_words, rolling_codes
from .ragged import RaggedArray
from .record_array import RecordArray
from .sequence_inputs import (
  EventStream,
  Intervals,
  SequenceAlignment,
  SequenceReads,
  from_awkward,
  from_sequence_alignment,
  from_sequence_rows,
  read_sequences,
)
from .sparse import AnnotatedMatrix, CompressedMatrix, from_anndata, from_scipy, normalize_rows
from .spatial import BlockMask
from .target import MatrixUnit
from .torch import torch_op
from .transforms.algebraic_graph import (
  AlgebraicGraph,
  BoundaryAction,
  BoundaryProfile,
  CallNode,
  CondExpr,
  CoordNode,
  EqualReduction,
  ExpandExpr,
  Extent,
  FrontierPort,
  InputNode,
  LoopExpr,
  MapExpr,
  Normalized,
  OpaqueOp,
  RecurrenceExpr,
  ReduceExpr,
  ScatterExpr,
  SegmentedAxis,
  Separable,
  SharedInputs,
  StreamedAxis,
  classify_call_boundary,
  compute_boundary_profile,
)
from .transforms.algebraic_properties import (
  PRIMITIVE_AXIOMS,
  AlgebraicSignature,
  AxisRole,
  CoupledGroupLaw,
  ElementProof,
  Exactness,
  FoldAlgebraicSummary,
  FunctionAlgebraicSummary,
  OperatorAlgebraicProfile,
  PrimarySummary,
  PrimitiveAxiom,
  PropertyProof,
  RecordSummary,
  SemiringLaw,
  SharedIntermediate,
  StabilityFacts,
  StaticSummary,
  StructuralInvariant,
  TupleSummary,
  inspect_algebraic_properties,
)
from .transforms.live_fields import LiveFieldsInfo, analyze_live_fields
from .transforms.memory_budget import FootprintReport, estimate_memory_footprint
from .transforms.verify import (
  LoweringLevel,
  TargetHullViolation,
  check_target_hull,
  verify,
  verify_level,
  verify_target_hull,
)
from .tree import tree_array_leaves, tree_leaves, tree_map, tree_map_arrays
from .vocab import Alphabet, Vocab

pmap1 = jit(_pmap1)
"""Compiled parallel 1-argument map helper (legacy alias around :func:`map`)."""
pmap2 = jit(_pmap2)
"""Compiled parallel 2-argument map helper over equal-length arrays."""
pmap2_trim = jit(_pmap2_trim)
"""Compiled parallel 2-argument map helper truncating to the shorter input length."""
scatter = scatter_reduce
"""Alias for :func:`scatter_reduce`: accumulate values into an output array (or tuple/record of arrays) by index."""
iscan = scan
"""Alias for :func:`scan`: running associative prefix fold along an axis."""
iscatter = scatter_reduce
"""Alias for :func:`scatter_reduce`: accumulate values into an output array (or tuple/record of arrays) by index."""
ifilter_reduce = filter_reduce
"""Alias for :func:`filter_reduce`: fused guarded reduction over elements matching a predicate."""

# Element-wise primitives usable as first-class functions, e.g. reduce(add, x)
from .prims import (  # noqa: E402
  add,
  bf16_to_f32,
  bitwise_and,
  bitwise_not,
  bitwise_or,
  bitwise_xor,
  bswap,
  clz,
  ctz,
  divide,
  equal,
  f32_to_bf16,
  floor_divide,
  fmod,
  greater,
  greater_equal,
  less,
  less_equal,
  logical_and,
  logical_not,
  logical_or,
  logical_xor,
  maximum,
  minimum,
  mod,
  multiply,
  negative,
  not_equal,
  popcount,
  power,
  remainder,
  rotl,
  rotr,
  subtract,
  true_divide,
)

# NumPy functions and dtypes re-exported for convenience (and compatibility
# with earlier versions): inside compiled code they are the compiled versions,
# outside they are plain NumPy.
for _name in (
  "abs sqrt exp exp2 expm1 log log2 log10 log1p sin cos tan arcsin arccos arctan arctan2 sinh cosh "
  "tanh arcsinh arccosh arctanh floor ceil trunc rint round square sign reciprocal hypot "
  "zeros ones empty full zeros_like ones_like empty_like full_like arange linspace eye identity "
  "array asarray copy sum prod mean std var min max argmin argmax any all cumsum cumprod dot vdot "
  "inner outer transpose ravel reshape where clip diff concatenate stack vstack hstack bincount "
  "sort argsort unique searchsorted "
  "int8 int16 int32 int64 uint8 uint16 uint32 uint64 float32 float64 complex64 complex128 bool_ "
  "rad2deg deg2rad logaddexp logaddexp2 isnan isinf isfinite "
  "tile real imag conj angle conjugate shape size ndim"
).split():
  globals()[_name] = getattr(_np, _name)
del _name
rank = _np.ndim  # the name Parakeet has always used for the number of dimensions
norm = _np.linalg.norm
erf, erfc = _math.erf, _math.erfc


def __getattr__(name: str):
  if name == "openmp_available":  # finding out needs the C compiler, so only on request
    from . import api

    return api.openmp_available
  if name == "scipy":  # lazy submodule so `import parakeet` never pays scipy startup cost
    import importlib

    mod = importlib.import_module(".scipy", __name__)
    globals()["scipy"] = mod
    return mod
  raise AttributeError(f"module 'parakeet' has no attribute {name!r}")


def clear_cache(include_core: bool = False) -> int:
  """Remove compiled user modules from ``PARAKEET_CACHE_DIR/user/`` (and legacy flat files).

  Preserves ``PARAKEET_CACHE_DIR/core/`` (runtime libraries, precompiled
  headers, support objects, core GPU binaries, and Tier-1 ``@core_op``
  binaries) unless ``include_core=True``.
  """
  from .backends import toolchain

  return toolchain.clear_cache(include_core=include_core)


def inspect_cache_entry(path) -> dict:
  """Inspect a Parakeet binary cache entry (``.idx``, ``.spec``, or compiled
  ``.so``/``.dylib``/``.dll`` with embedded ``parakeet_spec_meta``).

  Returns a dictionary with the ``PRK1`` envelope header, CRC32 validation
  status, and decoded specialization metadata.
  """
  from .backends.spec_cache import inspect_cache_entry as _inspect

  return _inspect(path)


__all__ = [
  "EventStream", "Intervals", "SequenceAlignment", "SequenceReads", "from_awkward", "from_sequence_alignment", "from_sequence_rows", "read_sequences",
  "AtomTable", "MolGraph", "Neighbors", "from_atoms", "from_fingerprint", "from_graph", "from_molecules",
  "AlignmentBatch", "AlignmentGeometry", "AnnotatedMatrix", "CigarGeometry", "CompressedMatrix", "LocusProjection", "array_tag", "char_tag", "cigar_geometry", "decode_bases", "float_tag", "from_alignment_arrow", "from_anndata", "from_packed_columns", "from_pysam", "from_scipy", "integer_tag", "iter_pysam", "normalize_rows", "project_loci", "soft_clip_bounds", "splice_junctions", "string_tag",
  "from_dlpack",
  "torch_op",
  "AlgebraicGraph", "BoundaryAction", "BoundaryProfile", "CallNode", "CondExpr", "CoordNode", "EqualReduction",
  "ExpandExpr", "Extent", "FrontierPort", "InputNode", "LiveFieldsInfo", "LoopExpr",
  "MapExpr", "Normalized", "OpaqueOp", "RecurrenceExpr", "ReduceExpr", "ScatterExpr", "SegmentedAxis", "Separable",
  "SharedInputs", "StreamedAxis", "analyze_live_fields", "classify_call_boundary", "compute_boundary_profile",
  "PRIMITIVE_AXIOMS", "AlgebraicSignature", "AxisRole", "CoupledGroupLaw", "ElementProof", "Exactness",
  "FoldAlgebraicSummary", "FunctionAlgebraicSummary", "OperatorAlgebraicProfile", "PrimarySummary",
  "PrimitiveAxiom", "PropertyProof", "RecordSummary",
  "SemiringLaw", "SharedIntermediate", "StabilityFacts", "StaticSummary", "StructuralInvariant", "TupleSummary",
  "algebraic_signature", "inspect_algebraic_properties", "FootprintReport", "estimate_memory_footprint",
    "Alphabet", "ArrowStreamSource", "BackendError", "BackendUnavailable", "BitPackedArray", "DictionaryRemapper", "PackedRows", "PackedValidityColumn", "StaticInt", "packed_hamming", "packed_tanimoto", "reverse_complement_words", "rolling_codes", "BlockMask", "CompileError", "DeviceArray", "EncodedArray", "SymbolArray", "TokenBatch", "rolling_symbol_ids", "from_biotite_sequence", "FallbackWarning",
    "FrozenHashTable", "MaskedArray", "MatrixUnit", "ParakeetError", "RaggedArray", "RecordArray", "RewriteReport", "SortedIndex",
    "Specialization", "StaticValueError", "Table", "TargetHullViolation", "TargetProfile",
    "TypeInferenceError", "UnsupportedError", "Vocab", "__version__",
    "allpairs", "arrow", "available_backends", "batched_wavefront", "bf16_to_f32", "block_sparse_attention",
    "bswap", "check_target_hull", "checkpoint", "clear_cache", "clz", "config", "core_ops", "ctz", "custom_jvp", "custom_vjp", "each", "einops", "errors",
    "f32_to_bf16", "filter", "filter_pairs", "filter_reduce", "fixed_list", "flatmap", "fold", "from_arrow", "from_arrow_stream", "hessian", "hvp", "ifilter_reduce",
    "imap", "inspect_cache_entry", "ipa_attention", "ireduce", "iscan", "iscatter", "jacfwd", "jacrev", "jit", "jvp", "jvp_for", "lib",
    "linear_transpose", "linearize", "map", "measure_compilation", "morton_order", "nn", "numpy", "optim",
    "options", "outer_map", "pandas", "parfor", "parse_float32", "parse_float64", "parse_int64", "partition_by_size", "pmap1", "pmap2",
    "pmap2_trim", "popcount", "prewarm_core", "ragged_matmul", "ragged_partition", "record", "reduce", "rotl", "rotr", "run", "scan", "scan_parquet", "scatter", "scatter_add", "scatter_reduce", "scipy", "seed",
    "grouped_matmul", "segment_ids", "segmented_histogram2d", "segmented_map", "segmented_parfor", "segmented_reduce", "segmented_scan", "segmented_softmax", "nested_segmented_logsumexp", "segmented_log_softmax", "segmented_logsumexp",
    "show_rewrite", "soft_align", "spatial_cutoff_sum", "split_bytes", "stop_gradient", "tanimoto_topk", "topk", "topk_fold",
    "to_arrow", "to_arrow_stream", "tree_array_leaves", "tree_leaves", "tree_map", "tree_map_arrays",
    "varlen_flash_attention", "LoweringLevel", "verify", "verify_level", "verify_target_hull", "vjp", "vjp_for", "wavefront",
    "ndtypes", "openmp_available", "prims", "run_python_fn", "specialize", "target_profile",
    "to_device", "to_host", "typed_repr",
    "find_broken_transform", "frontend", "macro", "ssa", "syntax", "transforms", "grad", "value_and_grad",
    "Bool", "Float32", "Float64", "Int8", "Int16", "Int32", "Int64", "UInt8", "UInt16", "UInt32", "UInt64",
]  # fmt: skip
