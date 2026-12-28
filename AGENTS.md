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

### Evaluating compile time and warm performance

- Keep warm execution free of regressions. Investigate slower measurements with repeated, matched runs and report variability. Check each workload and hardware configuration separately so aggregate gains cannot hide a slowdown.
- A small one-time compilation cost is acceptable when the same workload runs substantially faster after compilation and realistic reuse pays back the cost. Report the absolute and percentage changes in compile time, first-call latency, and warm runtime, along with the change in total suite compile time. Compare like-for-like results with default settings and with `blas=False`.
- Estimate the number of warm calls needed to recover the extra first-call latency by dividing it by the time saved per warm call and rounding up. First-call latency already includes compilation. Account for recompilation when shapes or specializations change. Document the tradeoff in the PR or release notes. Unrelated compile regressions still need to be resolved.

## 3. Documentation, Naming, and Release Gates

- **Headings say "Data-Parallel", not "Algebraic".** You may emphasize the algebraic nature of the analyses and compiler in prose descriptions, but page titles, navigation items, and section headings should frame Parakeet as a **data-parallel** compiler (e.g. *Data-Parallel Optimization*, *Data-Parallel Analysis & Fusion*).
- **Link operators and keep docs self-contained.** Every mention of an IR or user-facing operator (`Map`, `Reduce`, `Recur`, `Expand`, `Scatter`, `Index*`, `par.*`) in documentation should link to its reference anchor. Every API and IR reference entry must have a clear plain-English description, concrete example where helpful, and clickable GitHub source link.
- **No two-column supported/unsupported tables.** Always split supported and unsupported features into separate tables/sections.
- **Forbidden naming & jargon.** Never use `pk_` / `PK_` prefixes for new symbols, and never use internal session jargon (`Wave N`, `sidecar`, `ecosystem`, `No Separate indexify Pass`) in code, comments, diagrams, or documentation.
- **No backward-compat `SSA*` aliases.**
- **Fine-grained versioned releases with fresh benchmarks and full docs updates:** Cut a new version (`parakeet/_version.py`, `CHANGELOG.md`, `README.md`, git tag) at fine granularity — for each landed feature, compiler capability, or standalone performance/bugfix PR rather than batching many PRs across sessions. Every release must include fresh, matched NVIDIA A100 + 32-physical-core CPU benchmark bundles on Google Cloud Compute Engine (`docs/assets/suite-a100.json`, `docs/assets/suite-cpu32.json`), regenerated figures/tables (`python -m tools.render_release_benchmarks`) measured at the release commit under the performance criteria above, and **fully updated documentation** for the new version (`docs/release-benchmarks.md`, `docs/performance.md`, `docs/supported.md` via `python tools/gen_supported.py`, `docs/api.md`, `docs/ir-reference.md`, user guides/version references, and `mkdocs build --strict` clean).
- **GCP benchmark costs.** Follow the [release benchmark procedure](benchmarks/README.md#release-benchmarks-on-google-cloud). Report USD for each CPU and A100 run, including default and BLAS-disabled runs, and the combined cost to the user with each release. Include retries. Distinguish measured billing charges from estimates and include the pricing source, machine type, region, provisioning model, elapsed time and shared costs. Verify temporary VMs and disks have been deleted.
- **Local test & process discipline:** Never run uncapped `pytest -n auto` on a developer laptop (multiple sessions and nested CUDA-simulator / C-compiler subprocesses can exhaust RAM). Run targeted suites serially or cap local xdist workers (`-n 2`, or `-n 4` only when the machine is otherwise idle), and use GitHub Actions CI for the full cross-OS matrix.
- **Release gates:** `ruff check`, `ruff format --check`, `mkdocs build --strict`, full pytest 0 failures, all CI jobs green, and matched runtime and compile-time benchmarks meeting the performance criteria above before merging or releasing.
- **Publication.** A release is complete only when the tag, GitHub release, docs and [PyPI package](https://pypi.org/project/parakeet/) are live. Follow [the publication steps](RELEASING.md) to upload the same wheel and source distribution to both sites, verify their SHA-256 digests and check that a clean, unpinned pip install selects the new version. Report any incomplete step before calling a release finished.
