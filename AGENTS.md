# Parakeet Engineering Rules

These rules are non-negotiable architectural invariants for every change in this repository.

## 1. Never Hard-Wire Fixed Operators or Payloads

No part of Parakeet — frontend adverbs, IR nodes, optimization passes, AD rules, or CPU/GPU backends — may ever be hard-wired for a fixed list of scalar operators or payloads.

- **Operators always accept general user-defined payloads.** Every data-parallel operator (`Map`, `Reduce`, `Recur`, `Expand`, `Scatter`, `par.reduce`, `par.scan`, `par.scatter_reduce`, `par.map`, etc.) must support arbitrary user-defined callables, expression trees, and multi-field state — never reject valid user payloads by checking against a closed allowlist like `("add", "mul", "min", "max")`.
- **Properties come from general IR analysis, not hardcoded tables.** Associativity, commutativity, idempotence, distributivity, linearity, and identities must be inferred from the user's payload IR via `parakeet/transforms/algebraic_properties.py` (`analyze_combiner_ir`) and `parakeet/transforms/algebraic_graph.py`.
- **Hardware dispatch is an optimization, never a semantic restriction.** Recognizing that a user-defined combiner happens to match a native hardware instruction (e.g. `atomicAdd`, warp shuffle, matrix-unit MMA, or cuBLASLt) is strictly a lowering optimization on top of the general path; arbitrary user-defined combiners must still compile and execute efficiently (via thread-privatized parallel merge, lock-free CAS, or deterministic sequential fallback when non-commutative/non-associative).

## 2. Speed Up the Compiled Path (Never Use Vendor Libraries as a Crutch)

- Vendor libraries (cuBLASLt, OpenBLAS, Accelerate, MPS) are optional late-stage accelerators for plain dense contractions, never an excuse for slow compiled code.
- Fused user-defined payloads (custom activations, prologues, epilogues, FlashAttention, custom semirings, fused losses, custom scatter combiners) must compile to competitive native CPU/GPU kernels (`cp.async`, `mma.sync`, Split-K, SMEM tiling, vectorization).
- When benchmarking GPU or CPU workloads, measure both the default path and the pure-compiled (`blas=False`) path so compiled-kernel performance never silently degrades.

## 3. Documentation, Naming, and Release Gates

- **Headings say "Data-Parallel", not "Algebraic".** You may emphasize the algebraic nature of the analyses and compiler in prose descriptions, but page titles, navigation items, and section headings should frame Parakeet as a **data-parallel** compiler (e.g. *Data-Parallel Optimization*, *Data-Parallel Analysis & Fusion*).
- **Link operators and keep docs self-contained.** Every mention of an IR or user-facing operator (`Map`, `Reduce`, `Recur`, `Expand`, `Scatter`, `Index*`, `par.*`) in documentation should link to its reference anchor. Every API and IR reference entry must have a clear plain-English description, concrete example where helpful, and clickable GitHub source link.
- **No two-column supported/unsupported tables.** Always split supported and unsupported features into separate tables/sections.
- **Forbidden naming & jargon.** Never use `pk_` / `PK_` prefixes for new symbols, and never use internal session jargon (`Wave N`, `sidecar`, `ecosystem`, `No Separate indexify Pass`) in code, comments, diagrams, or documentation.
- **No backward-compat `SSA*` aliases.**
- **Release gates:** `ruff check`, `ruff format --check`, `mkdocs build --strict`, full pytest 0 failures, 17/17 CI green, and matched runtime/compile-time benchmarks with 0 regressions before merging or releasing.
