"""Parakeet: a runtime compiler for numerical Python.

Decorate an array-oriented function with `jit` and Parakeet compiles a
type-specialised native version the first time it is called:

```python
import numpy as np
import parakeet as par

@par.jit
def scaled_tanh(x, alpha=0.5, beta=0.3):
    return np.tanh(x * alpha) + beta
```

Array expressions are fused into single loops and run on every core (or on a
GPU with `backend="metal"` / `backend="cuda"`).
"""

from __future__ import annotations

import math as _math

import numpy as _np

from . import (
  alignment,
  arrow,
  atomistic,
  einops,
  errors,
  nn,
  numpy,
  optim,
  sparse,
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
from .transforms.algebraic_properties import inspect_algebraic_properties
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
"""Compiled parallel 1-argument map helper (legacy alias around `map`)."""
pmap2 = jit(_pmap2)
"""Compiled parallel 2-argument map helper over equal-length arrays."""
pmap2_trim = jit(_pmap2_trim)
"""Compiled parallel 2-argument map helper truncating to the shorter input length."""
scatter = scatter_reduce
"""Alias for `scatter_reduce`: accumulate values into an output array (or tuple/record of arrays) by index."""
iscan = scan
"""Alias for `scan`: running associative prefix fold along an axis."""
iscatter = scatter_reduce
"""Alias for `scatter_reduce`: accumulate values into an output array (or tuple/record of arrays) by index."""
ifilter_reduce = filter_reduce
"""Alias for `filter_reduce`: fused guarded reduction over elements matching a predicate."""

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


# Public user-facing submodules loaded lazily on attribute access (avoiding
# startup cost for optional/large adapters until actually referenced).
_LAZY_PUBLIC_SUBMODULES = frozenset({"compiler", "pandas", "scipy", "testing", "torch", "xarray"})

# Internal compiler subpackages kept importable as `parakeet.<name>` for
# backward compatibility, but intentionally omitted from `__all__` / `dir()`.
_LAZY_INTERNAL_SUBMODULES = frozenset(
  {"backends", "core_ops", "dsl", "frontend", "lib", "ndtypes", "prims", "runtime", "ssa", "syntax", "transforms"}
)

# Compiler-inspection / algebraic-graph types whose canonical public home is
# `parakeet.compiler`, kept lazily accessible on `parakeet.<Name>` for compatibility.
_LAZY_COMPILER_EXPORTS = frozenset(
  {
    "AlgebraicGraph",
    "AlgebraicSignature",
    "AxisRole",
    "BoundaryAction",
    "BoundaryProfile",
    "CallNode",
    "CondExpr",
    "CoordNode",
    "CoupledGroupLaw",
    "ElementProof",
    "EqualReduction",
    "Exactness",
    "ExpandExpr",
    "Extent",
    "FoldAlgebraicSummary",
    "FrontierPort",
    "FunctionAlgebraicSummary",
    "InputNode",
    "LiveFieldsInfo",
    "LoopExpr",
    "MapExpr",
    "Normalized",
    "OpaqueOp",
    "OperatorAlgebraicProfile",
    "PRIMITIVE_AXIOMS",
    "PrimarySummary",
    "PrimitiveAxiom",
    "PropertyProof",
    "RecordSummary",
    "RecurrenceExpr",
    "ReduceExpr",
    "ScatterExpr",
    "SegmentedAxis",
    "SemiringLaw",
    "Separable",
    "SharedInputs",
    "SharedIntermediate",
    "StabilityFacts",
    "StaticSummary",
    "StreamedAxis",
    "StructuralInvariant",
    "TupleSummary",
    "analyze_live_fields",
    "classify_call_boundary",
    "compute_boundary_profile",
  }
)


def __getattr__(name: str):
  if name == "openmp_available":  # finding out needs the C compiler, so only on request
    from . import api

    return api.openmp_available
  if name == "torch_op":  # lazy so `import parakeet` never loads parakeet.torch / parakeet.scipy
    from .torch import torch_op

    globals()["torch_op"] = torch_op
    return torch_op
  if name in _LAZY_PUBLIC_SUBMODULES or name in _LAZY_INTERNAL_SUBMODULES:
    import importlib

    mod = importlib.import_module(f".{name}", __name__)
    globals()[name] = mod
    return mod
  if name in _LAZY_COMPILER_EXPORTS:
    import importlib

    comp = importlib.import_module(".compiler", __name__)
    val = getattr(comp, name)
    globals()[name] = val
    return val
  raise AttributeError(f"module 'parakeet' has no attribute {name!r}")


def __dir__() -> list[str]:
  return sorted(set(__all__))


def clear_cache(include_core: bool = False) -> int:
  """Remove compiled user modules from `PARAKEET_CACHE_DIR/user/` (and legacy flat files).
  Preserves `PARAKEET_CACHE_DIR/core/` (runtime libraries, precompiled
  headers, support objects, core GPU binaries, and Tier-1 `@core_op`
  binaries) unless `include_core=True`.
  """
  from .backends import toolchain

  return toolchain.clear_cache(include_core=include_core)


def inspect_cache_entry(path) -> dict:
  """Inspect a Parakeet binary cache entry (`.idx`, `.spec`, or compiled
  `.so`/`.dylib`/`.dll` with embedded `parakeet_spec_meta`).

  Returns a dictionary with the `PRK1` envelope header, CRC32 validation
  status, and decoded specialization metadata.
  """
  from .backends.spec_cache import inspect_cache_entry as _inspect

  return _inspect(path)


__all__ = [
  # Public user-facing submodules
  "alignment", "arrow", "atomistic", "compiler", "einops", "errors", "nn", "numpy", "optim",
  "pandas", "scipy", "sparse", "testing", "torch", "xarray",
  # Core compilation, configuration & runtime
  "__version__", "DeviceArray", "FootprintReport", "LoweringLevel", "MatrixUnit", "RewriteReport",
  "Specialization", "TargetHullViolation", "TargetProfile",
  "algebraic_signature", "available_backends", "check_target_hull", "clear_cache", "config",
  "estimate_memory_footprint", "find_broken_transform", "from_dlpack", "inspect_algebraic_properties",
  "inspect_cache_entry", "jit", "macro", "measure_compilation", "openmp_available", "options",
  "prewarm_core", "record", "run", "run_python_fn", "seed", "show_rewrite", "specialize",
  "target_profile", "to_device", "to_host", "typed_repr", "verify", "verify_level", "verify_target_hull",
  # Automatic differentiation
  "checkpoint", "custom_jvp", "custom_vjp", "grad", "hessian", "hvp", "jacfwd", "jacrev",
  "jvp", "jvp_for", "linear_transpose", "linearize", "stop_gradient", "value_and_grad", "vjp", "vjp_for",
  # Data-parallel operators & primitives
  "allpairs", "batched_wavefront", "block_sparse_attention", "each", "filter", "filter_pairs",
  "filter_reduce", "fixed_list", "flatmap", "fold", "grouped_matmul", "ifilter_reduce", "imap",
  "ipa_attention", "ireduce", "iscan", "iscatter", "map", "morton_order", "nested_segmented_logsumexp",
  "outer_map", "parfor", "partition_by_size", "pmap1", "pmap2", "pmap2_trim", "ragged_matmul",
  "ragged_partition", "reduce", "scan", "scatter", "scatter_add", "scatter_reduce", "segment_ids",
  "segmented_histogram2d", "segmented_log_softmax", "segmented_logsumexp", "segmented_map",
  "segmented_parfor", "segmented_reduce", "segmented_scan", "segmented_softmax", "soft_align",
  "spatial_cutoff_sum", "tanimoto_topk", "topk", "topk_fold", "varlen_flash_attention", "wavefront",
  # Bitwise, sequence & parsing helpers
  "bf16_to_f32", "bswap", "clz", "ctz", "f32_to_bf16", "packed_hamming", "packed_tanimoto",
  "parse_float32", "parse_float64", "parse_int64", "popcount", "reverse_complement_words",
  "rolling_codes", "rolling_symbol_ids", "rotl", "rotr", "split_bytes",
  # Trees, containers & boundary adapters
  "AlignmentBatch", "AlignmentGeometry", "Alphabet", "AnnotatedMatrix", "ArrowStreamSource",
  "AtomTable", "BitPackedArray", "BlockMask", "CigarGeometry", "CompressedMatrix",
  "DictionaryRemapper", "EncodedArray", "EventStream", "FrozenHashTable", "Intervals",
  "LocusProjection", "MaskedArray", "MolGraph", "Neighbors", "PackedRows", "PackedValidityColumn",
  "RaggedArray", "RecordArray", "SequenceAlignment", "SequenceReads", "SortedIndex", "SymbolArray",
  "Table", "TokenBatch", "Vocab",
  "array_tag", "char_tag", "cigar_geometry", "decode_bases", "float_tag", "from_alignment_arrow",
  "from_anndata", "from_arrow", "from_arrow_stream", "from_atoms", "from_awkward",
  "from_biotite_sequence", "from_fingerprint", "from_graph", "from_molecules", "from_packed_columns",
  "from_pysam", "from_scipy", "from_sequence_alignment", "from_sequence_rows", "integer_tag",
  "iter_pysam", "normalize_rows", "project_loci", "read_sequences", "scan_parquet",
  "soft_clip_bounds", "splice_junctions", "string_tag", "to_arrow", "to_arrow_stream", "torch_op",
  "tree_array_leaves", "tree_leaves", "tree_map", "tree_map_arrays",
  # Scalar types & exceptions
  "Bool", "Float32", "Float64", "Int8", "Int16", "Int32", "Int64", "StaticInt",
  "UInt8", "UInt16", "UInt32", "UInt64",
  "BackendError", "BackendUnavailable", "CompileError", "FallbackWarning", "ParakeetError",
  "StaticValueError", "TypeInferenceError", "UnsupportedError",
]  # fmt: skip
