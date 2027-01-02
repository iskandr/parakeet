# Changelog

## 2.8.0

- Measure 100k reads across 32 loci on CPU. Compare projection and decoding separately from BAM tag extraction. Add reference windows, a Poisson correction and its derivative, document queries, order filtering, routing and grouped-query projections ([#904](https://github.com/iskandr/parakeet/issues/904)).
- Reject mismatched dimensions, empty samples and missing comparator families before publishing a report. Keep diagnostic measurements in the full report and write historical charts to a separate directory ([#925](https://github.com/iskandr/parakeet/issues/925), [#929](https://github.com/iskandr/parakeet/issues/929)).
- Use one sampling policy for biology and sequence workloads. Compute quartiles by inclusive interpolation and count CUDA launches for each recorded warm sample ([#928](https://github.com/iskandr/parakeet/issues/928)).

The [release measurements](https://rubinsteyn.com/parakeet/benchmark-results/) compare `e0350770` with v2.7.0. The table sums warm medians for 193 matched CPU32 implementations and 181 A100 implementations. Compile and first-call totals cover the 193 CPU32 and 169 A100 implementations that report both. First calls include compilation. The comparison excludes new or redesigned workloads. The paired runs also compare both compilers on the new inputs.

| Hardware and mode | Compile time | First calls | Warm medians |
|---|---:|---:|---:|
| CPU32 default | 79.770 s (-0.267 s, -0.33%) | 90.454 s (-0.394 s, -0.43%) | 3,853.63 ms (-7.90 ms, -0.20%) |
| CPU32 BLAS disabled | 78.614 s (+0.531 s, +0.68%) | 98.973 s (-0.182 s, -0.18%) | 13,903.63 ms (-117.82 ms, -0.84%) |
| A100 default | 171.775 s (+1.089 s, +0.64%) | 190.642 s (+1.008 s, +0.53%) | 3,620.63 ms (+3.93 ms, +0.11%) |
| A100 BLAS disabled | 133.854 s (-6.768 s, -4.81%) | 150.656 s (-6.683 s, -4.25%) | 3,649.20 ms (+13.24 ms, +0.36%) |

The compiler source is unchanged from v2.7.0 apart from the version number. On CPU32, projecting and decoding 100k reads across 32 loci took 2.154 s on the first call, including 1.977 s compiling six specializations. Warm calls took 3.10 ms (IQR 0.03 ms), versus 21.34 ms for the fastest Numba variant and 1.39 s for Python. Extracting three BAM tags took 0.84 ms warm.

We repeated all 217 CPU implementations, then reversed version order and requested a 400 ms sampling window. With default BLAS, the first compiler measured in each pair took longer to compile the suite. The candidate went from 7.59% faster to 11.22% slower when it ran first. Seven warm differences above 5% persisted across three comparisons. For example, the default multikey group took 8.03 vs 5.55 ms in the reversed run (IQR 0.68 vs 0.19 ms). With BLAS disabled, indicator columns took 0.60 vs 0.33 ms (IQR 0.03 vs 0.02 ms). These differences occurred even with identical compiler code.

For default runs that reported nonzero compilation, the median was 236 ms on CPU32 and 435 ms on A100. Compilation took over one second for 27 of 193 CPU and 48 of 182 GPU implementations. The longest was 8.74 s for a nanoGPT training step on A100. The full suite also includes calls that reuse earlier specializations.

On A100, the cross-entropy helper was the only unchanged implementation slower by over 5% across both comparisons with BLAS disabled. It took 15.96 vs 13.13 ms in the paired run (IQR 0.09 vs 0.06 ms). With default BLAS the same comparison was 12.48 vs 15.79 ms. No A100 compile-time increase above 5% repeated. All 94 implementations that recorded per-sample CUDA launches now have one count for each timed sample in each mode. The previous suite had 27 mismatches per mode.

The [benchmark archive](https://github.com/iskandr/parakeet/releases/download/v2.8.0/parakeet-v2.8.0-benchmarks.tar.gz) includes per-implementation changes, sample spreads and warm calls needed to recover extra first-call latency. A new shape or specialization can incur that cost again.

## 2.7.0

- Accumulate derivatives from every use of a repeated reduction result. Preserve fractional updates until each indexed store and respect runtime repeat counts and slice steps ([#921–924](https://github.com/iskandr/parakeet/pull/940)).
- Preserve block scope and conditional assignments in direct PTX. Keep explicit reads and local index dependencies intact during scatter fusion. Protect live values and strided views during buffer export ([#927](https://github.com/iskandr/parakeet/issues/927), [#931–933](https://github.com/iskandr/parakeet/pull/940)).
- Preserve nested results under memory limits. Intersect rectangular causal attention with the supplied mask and return zero for fully masked rows. Apply normalization vectors along the selected axis ([#934–936](https://github.com/iskandr/parakeet/pull/940)).
- Recheck cache entries before eviction, bound lock-file growth and reuse identity probes within each search ([#937–939](https://github.com/iskandr/parakeet/pull/940)).
- Reuse the loaded LLVM OpenMP runtime on macOS to prevent a process abort when Torch and Parakeet share a Python process.
- Keep conditional consumers with pending bounds checks available for fusion. Borrow read-only inputs in custom derivatives after checking for later writes. The causal attention examples now handle rectangular inputs, empty keys and extreme scores.
- Avoid a redundant copy before sorting and looking up rows when the sort uses private buffers and the lookup only reads its inputs.

The [release measurements](https://rubinsteyn.com/parakeet/benchmark-results/) compare `03d70bda` with v2.6.0. The table sums warm medians for 213 matched CPU32 implementations and 202 A100 implementations. Compile and first-call totals cover the 213 CPU32 and 190 A100 implementations that report both. First calls include compilation.

| Hardware and mode | Compile time | First calls | Warm medians |
|---|---:|---:|---:|
| CPU32 default | 86.289 s (+0.673 s, +0.79%) | 97.929 s (+0.890 s, +0.92%) | 4,000.17 ms (-5.12 ms, -0.13%) |
| CPU32 BLAS disabled | 84.650 s (+3.252 s, +3.99%) | 106.528 s (+4.086 s, +3.99%) | 14,196.86 ms (+77.32 ms, +0.55%) |
| A100 default | 182.435 s (+2.413 s, +1.34%) | 206.588 s (+2.571 s, +1.26%) | 3,814.66 ms (-16.58 ms, -0.43%) |
| A100 BLAS disabled | 152.019 s (+13.071 s, +9.41%) | 173.779 s (+12.785 s, +7.94%) | 3,846.49 ms (-30.87 ms, -0.80%) |

The CPU32 attention helper saved 5.95 ms per call by the main default measurement. The extra 6 ms on the first call pays back in two warm calls. The small module-based training step compiled 132 ms slower (+6.4%) and ran 4.56 ms faster (−33.1%), recovering its 143 ms first-call increase in 32 calls. With BLAS disabled, its extra 291 ms of compilation (+13.5%) had no observed payback. The module now handles fully masked rows and checks normalization dimensions.

We repeated all 213 CPU implementations on the same workers, then swapped version order and requested a 400 ms sampling window. In that last run, the default join took 2.51 vs 2.48 ms (IQR 0.35 ms for each). Native nanoGPT took 9.46 vs 9.75 ms. Default parallel split search was slower at 2.80 vs 2.25 ms, as was BLAS-disabled Viterbi at 2.29 vs 1.90 ms. These differences persisted across three runs. Local generated sources for those two kernels matched byte for byte. The archive includes the individual timings and source comparisons.

No default A100 warm slowdown above 5% repeated on the paired run. With BLAS disabled, both bilateral filters and the nested wavefront derivative stayed slower across two comparisons. The paired pixel loop took 5.18 vs 4.41 ms (IQR 0.02 vs 0.04 ms). The derivative took 7.57 vs 6.58 ms (IQR 0.06 vs 0.04 ms). The small TF32 training module added 656 ms of compilation (+11.8%) and 664 ms on the first call by default, with no observed payback. The large module recovered 36 ms in 24 calls in the main run, but the paired run showed no payback. With BLAS disabled, paired compilation costs rose 0.90 s and 1.61 s (+23% and +35%) for the two modules, with no observed payback. These are costs to consider when using the corrected attention and normalization paths.

The [benchmark archive](https://github.com/iskandr/parakeet/releases/download/v2.7.0/parakeet-v2.7.0-benchmarks.tar.gz) includes per-implementation changes, sample spreads and warm calls needed to recover extra first-call latency. A new shape or specialization can incur that cost again.

## 2.6.0

- Preserve live array values when writing a computed result directly into an existing buffer. Keep per-update destination indices and scheduling hints when cloning indexed accumulations. Nested verification now checks the enclosing parallel context ([#915](https://github.com/iskandr/parakeet/issues/915), [#907](https://github.com/iskandr/parakeet/issues/907), [#908](https://github.com/iskandr/parakeet/issues/908)).
- Check associativity on the actual combiner with its domain assumptions. This removes a dependency on the order of previous compilations ([#913](https://github.com/iskandr/parakeet/issues/913)).
- Serialize concurrent updates to ordinary and masked specialization indexes. Compare derivatives with analytical results and finite differences in the autodiff tests ([#911](https://github.com/iskandr/parakeet/issues/911), [#910](https://github.com/iskandr/parakeet/issues/910)).
- Preserve historical release links when regenerating the [benchmark report](https://rubinsteyn.com/parakeet/benchmark-results/) ([#926](https://github.com/iskandr/parakeet/issues/926)).

The [release measurements](https://rubinsteyn.com/parakeet/benchmark-results/) compare `6892e750` with v2.5.0 on the same 213 CPU and 202 A100 implementations. The table sums compilation and first calls where recorded (213 CPU and 190 A100 rows) and one warm median per implementation. First calls include compilation. Totals include shape variants, so they describe the suite rather than a single application.

| Hardware and mode | Compile time | First calls | Warm medians |
|---|---:|---:|---:|
| CPU32 default | 85.616 s (−1.129 s, −1.30%) | 97.040 s (−1.466 s, −1.49%) | 4,005.28 ms (−60.70 ms, −1.49%) |
| CPU32 BLAS disabled | 81.398 s (−1.458 s, −1.76%) | 102.442 s (−1.855 s, −1.78%) | 14,119.53 ms (−170.22 ms, −1.19%) |
| A100 default | 180.022 s (−0.872 s, −0.48%) | 204.017 s (−1.038 s, −0.51%) | 3,831.24 ms (−1.03 ms, −0.03%) |
| A100 BLAS disabled | 138.947 s (−9.899 s, −6.65%) | 160.994 s (−9.704 s, −5.69%) | 3,877.36 ms (+4.86 ms, +0.13%) |

Individual timings vary. For example, on the A100 the native module training benchmark added 36.8 ms to its first call and saved 0.4384 ms per warm call, breaking even after 84 warm calls for that specialization. The release archive includes per-implementation changes, sample spreads and payback estimates. Both default bundles passed the strict comparator audit. The BLAS-disabled runs omit external baselines by design. All four bundles had zero recorded errors and zero cross-device Parakeet coverage gaps.

## 2.5.0

- **General `BitPackedArray` indexing, arbitrary-rank & arbitrary-ufunc `np.<ufunc>.at`, variable-length `np.repeat`, and nested-reduce VJP soundness fix (`parakeet/packed.py`, `parakeet/lib/numpy_lib.py`, `parakeet/frontend/elab.py`, `parakeet/ssa/autodiff.py`, `tests/test_packed_and_nd_ufunc_at.py`):**
  - Generalized [`BitPackedArray.__getitem__`](https://rubinsteyn.com/parakeet/api/#parakeet.BitPackedArray) to support N-D integer array indexing, boolean masks, and slices (including negative steps) in both plain Python and `@par.jit`, lifting `view[indices]` directly to parallel `IndexMap` on CPU and CUDA.
  - Generalized [`np.<ufunc>.at`](https://rubinsteyn.com/parakeet/api/) to arbitrary-rank concrete destination arrays (`>= 1`), tuple indices (including full `:` slices), NumPy broadcasting, view-safe `dest_size`, N-D reverse- and forward-mode AD, and arbitrary binary ufuncs analyzed via `analyze_combiner_ir` (supporting `np.logaddexp.at`, `np.subtract.at`, `np.bitwise_*.at`, and `np.logical_*.at` without a fixed operator allowlist).
  - Generalized `np.repeat(a, repeats, axis=None)` to support 1-D integer array `repeats` via `IndexExpand` for both 1-D and N-D arrays along any axis (CPU, CUDA, and AD).
  - Fixed a silent reverse-mode AD bug in `parakeet/ssa/autodiff.py` (`_vjp_map`) where sequential nested `ssa.Reduce` operations inside an outer `ssa.Map` (such as `m = np.max(col); m + np.log(np.sum(np.exp(col - m)))` inside a comprehension) omitted cotangents flowing from later reductions back into earlier materialized reductions ([#903](https://github.com/iskandr/parakeet/issues/903)).
- **Idiomatic Python / NumPy / `@dataclass` / comprehension benchmark arms (`benchmarks/{atomistic_inputs,ragged_inputs,segmented_normalization,packed_sequences,wavefront_stencils,pandas_suite,bio_head_to_head,diverse_suite,columnar_inputs}.py`, `examples/{bio_gallery,diverse_algorithms}.py`):** added symmetric CPU and CUDA idiomatic Python arms across 9 suites alongside existing helper/`par.*` variants, verifying that plain NumPy (`np.add.at`, `np.maximum.at`, `np.bitwise_count`, `np.repeat`), standard library `@dataclass`, plain `view[indices]`, list comprehensions, and plain 3-D nested `for` loops (auto-lifted to blocked `IndexWavefront` + `par.jvp`) compile natively and match or beat specialized helpers ([#903](https://github.com/iskandr/parakeet/issues/903)).
- Matched release benchmarks (`v2.4.0 → v2.5.0`, measured commit `60f4a26bc20b`; strict audit **`0` failures, `0` row failures, `0` cross-backend parity gaps** across all 22 suites in both default and `PARAKEET_BLAS=0`):
  - **NVIDIA A100 (`a2-highgpu-1g`, `us-central1-a`, Flex-start):** across 148 matched Parakeet arms, warm geomean was `1.0081×` (median `+0.47%`, identical to External `1.0101×`, median `+0.47%`), matched compile `67.73 → 69.24 s` (`+2.23%`), matched first-call `173.48 → 176.40 s` (`+1.68%`), and total suite first-call (including 18 new idiomatic arms) `185.47 s` default / `158.97 s` `PARAKEET_BLAS=0`. Headline A100 idiomatic parity: `bio.bam_pileup_2m` plain 4-line `np.add.at` **`0.726 ms`** (`1.62×` faster than `single_pass_pileup` `1.174 ms`), `atomistic_inputs.angular` plain `np.add.at` + `value_and_grad` **`0.482 ms`** (exact tie with helper `0.482 ms`), `packed_sequences.gather2` plain `view[indices]` **`0.356 ms`** (exact tie with `par.imap` `0.356 ms`), `ragged_inputs.histories` comprehension **`0.524 ms`** (vs. `par.imap` `0.547 ms`), `pandas.record_portfolio` stdlib `@dataclass` **`0.477 ms`** (vs. `@par.record` `0.480 ms`), `diverse.dtw` comprehension **`0.624 ms`** (vs. `par.parfor` `0.648 ms`), `diverse.viterbi` comprehension **`4.034 ms`** (vs. `4.013 ms`), and `wavefront_stencils` plain 3-D nested loop **`3.709 / 6.427 ms`** (vs. `par.wavefront` `3.369 / 6.033 ms`).
  - **32-core Ice Lake CPU (`n2-standard-64 --threads-per-core=1`, `us-east1-b`, standard):** across 141 matched Parakeet arms, warm median was `+3.20%` vs. External `+2.72%` (geomean `1.0611×` vs. External `1.0241×`), matched compile `18.64 → 19.01 s` (`+2.02%`), matched first-call `76.60 → 77.83 s` (`+1.60%`), and total suite first-call (including new idiomatic arms) `81.80 s` default / `83.00 s` `PARAKEET_BLAS=0`. Headline CPU32 idiomatic wins: `atomistic_inputs.messages` plain `np.add.at` **`2.006 ms`** (`2.47×` faster than `message_sum` `4.964 ms`), `columnar_inputs.coverage` plain NumPy (`np.repeat` + `np.add.at`) **`2.832 ms`** (`1.88×` faster than `alignment.coverage` `5.333 ms`), `atomistic_inputs.resident` plain `np.bitwise_count` **`0.043 ms`** (vs. `0.121 ms`), `packed_sequences.gather2` plain `view[indices]` **`2.356 ms`** (vs. `2.436 ms`), `ragged_inputs` per-group loop **`5.594 ms`** / histories comprehension **`2.521 ms`**, and `pandas.record_portfolio` stdlib `@dataclass` **`4.472 ms`** (vs. `4.487 ms`).
  - **Estimated GCP benchmark cost (not a measured billing export; pricing source: GCP Compute Engine list rates in `tools/gcp_release_bench.py`, `n2-standard-64` standard `$3.10784/hr` in `us-east1-b` + `100 GiB` balanced PD, `a2-highgpu-1g` Flex-start `$2.40/hr` in `us-central1-a` + `200 GiB` balanced PD `$0.10/GiB-mo`):** CPU32 3-shard run (`60f4a26b`, `2,571.41` VM-s total) **`$2.2297`** (`$1.5114` default + `$0.7182` `BLAS=0` incl. `$0.0098` disk + shared provisioning/teardown) + A100 run (`60f4a26b`, `5,469.0` VM-s total including `~47.5 min` idle wait after completion while awaiting `gcloud auth login` reauthentication prior to `scp`/deletion) **`$3.6876`** (`$0.7451` `verify_pytest` + `$1.7325` default + `$1.2099` `BLAS=0` incl. `$0.0416` disk + shared provisioning/idle/teardown; 0 retries) = **`$5.92`** estimated combined total. Verified `0` temporary `parakeet-bench-*` VMs and `0` temporary disks remaining via `gcloud`.

## 2.4.0

- **Compute-dominated `--scale suite` benchmark sizing (`benchmarks/{atomistic_inputs,torch_interop,labeled_arrays,ragged_inputs,index_networks,bio_inputs,bio_head_to_head,pandas_suite,columnar_inputs,dictionary_columns,diverse_suite,graph_sequence_gpu}.py`, `docs/release-benchmarks.md`):** scaled up sub-millisecond `--scale suite` benchmark inputs across 10 suites so release workloads run in a compute-dominated regime on both 32-core Ice Lake CPU and NVIDIA A100 while preserving matched cross-device shapes and fast `--scale default` runs ([#902](https://github.com/iskandr/parakeet/issues/902)):
  - `atomistic_inputs`: `grid=16` (`4,096` atoms), `1,024` SMILES for `ingest`, `8,192` molecules × `64` features for `messages` (widening float32 accumulation tolerance for `PARAKEET_BLAS=0` FMA order), and `65,536` resident fingerprints.
  - `torch_interop`: `projection` `8,192 × 1,024 × 1,024`, `dense_float16` `1,280³`, `dense_bfloat16` `2,048³`, `batched_float16` `64 × 128 × 256 × 128`, `batched_bfloat16` `64 × 256 × 256 × 256`.
  - `labeled_arrays`: `tendency` `192 × 512 × 512` and `datetime_blocks` `512 × 512 × 384` (slicing 256 timesteps).
  - `ragged_inputs`: `128` groups × `512 × 256` weights (`grouped_products`) and `524,288` rows (`histories`, `tokens`).
  - `bio`: added `SCALE_CONFIGS["suite"]` threaded symmetrically across CPU and CUDA (`4,000 × 256` edit distance, `800 × 128` Gotoh, `512 × 32,768` Tanimoto, `16,000 × 128` Kabsch, `8M` BAM pileup, `2,000 × 256` Ramachandran, `8,192`-atom contact map with density-preserving box).
  - `pandas`: `200M` bp `gc_content`, `20M` rows `record_portfolio` and `indicator_columns`, `4M` vs. `6M` `range_alignment`.
  - `columnar_inputs`, `dictionary_columns`, `index_networks`, and `diverse`: `131,072 × 65,536` CSR (`width=48`, `features=64`), `262,144` alignment records × `524,288` positions, `64M`-row dictionary scans, `4,096`-width chain / `2,048 × 1,024 × 1,536` path / `32,768 × 512` projections / `256 × 512 × 512` moments, and `8,000 × 128 × 16` batched HMM Viterbi.
- Matched release benchmarks (`v2.3.0 → v2.4.0`, measured commits `1da9595dbd23` + `df7d23a907fb`; strict audit **`0` failures, `0` row failures, `0` cross-backend parity gaps** across all 22 suites in both default and `PARAKEET_BLAS=0`):
  - **32-core Ice Lake CPU (`n2-standard-64 --threads-per-core=1`, `us-east1-b`, standard):** sub-0.5 ms workloads dropped from 25+ to 6 of 75 (`atomistic_inputs.neighbors` `0.78 → 6.93 ms`, `atomistic_inputs.messages` `0.22 → 4.89 ms`, `bio.tanimoto` `0.50 → 3.55 ms`, `bio.kabsch_rmsd` `0.29 → 2.03 ms`, `columnar_inputs.sparse` `0.55 → 4.16 ms`, `dictionary_columns.packed` `0.10 → 1.17 ms`, `diverse.viterbi` `0.46 → 1.91 ms`, `labeled_arrays.datetime_blocks` `0.03 → 1.63 ms`, `pandas.gc_content` `0.34 → 3.31 ms`, `ragged_inputs.histories` `0.19 → 2.41 ms`, `torch_interop.dense_bfloat16` `2.19 → 8.28 ms`). Across 43 matched unchanged Parakeet arms, warm geomean was `0.9595×` (`-4.05%`, median `-1.91%`; External `1.0044×`, median `+0.15%`), unchanged compile `18.54 → 18.64 s` (`+0.50%`), full-suite first-call `76.69 → 76.88 s` (`+0.25%`), and `PARAKEET_BLAS=0` first-call `77.42 s`.
  - **NVIDIA A100 (`a2-highgpu-1g`, `us-central1-a`, Flex-start):** scaled workloads shifted cleanly out of launch-overhead regimes (`bio.tanimoto` `0.22 → 0.87 ms`, `bio.kabsch_rmsd` `0.63 → 2.10 ms`, `bio.bam_pileup` `0.45 → 1.18 ms`, `columnar_inputs.sparse` `0.47 → 2.69 ms`, `columnar_inputs.coverage` `0.54 → 1.96 ms`, `diverse.viterbi` `1.20 → 4.02 ms`, `ragged_inputs.grouped_products` `0.25 → 0.83 ms`, `torch_interop.projection` `0.51 → 2.22 ms`). Across 49 matched unchanged Parakeet arms, warm geomean was `0.9809×` (`-1.91%`, median `-0.40%`; External `0.9870×`, median `-0.33%`), unchanged compile `69.41 → 67.73 s` (`-2.41%`), full-suite first-call `175.50 → 173.48 s` (`-1.15%`), and `PARAKEET_BLAS=0` first-call `141.17 s`.
  - **Estimated GCP benchmark cost (not a measured billing export; pricing source: GCP Compute Engine list rates in `tools/gcp_release_bench.py`, `n2-standard-64` standard `$3.10784/hr` in `us-east1-b` + `100 GiB` balanced PD, `a2-highgpu-1g` Flex-start `$2.40/hr` in `us-central1-a` + `200 GiB` balanced PD `$0.10/GiB-mo`):** initial CPU32 3-shard run (`1da9595d`, `2,471.90` VM-s total) **`$2.1434`** (`$1.4619` default + `$0.6814` `BLAS=0` incl. `$0.0094` disk + shared provisioning/teardown) + A100 run (`1da9595d`, `2,625.02` VM-s total) **`$1.7700`** (`$0.1207` `verify_pytest` + `$1.0825` default + `$0.5668` `BLAS=0` incl. `$0.0200` disk + shared provisioning/teardown) + single-VM CPU32 `atomistic_inputs` retry (`df7d23a9`, `253.97` VM-s) **`$0.2202`** (`$0.1210` default + `$0.0993` `BLAS=0` incl. `$0.0010` disk + shared provisioning/teardown) = **`$4.13`** estimated combined total. Verified `0` temporary `parakeet-bench-*` VMs and `0` temporary disks remaining via `gcloud`.

## 2.3.0

- **Frontend `@par.jit` specialization disk cache with bounded LRU & portable cache isolation (`parakeet/backends/spec_cache.py`, `parakeet/api.py`, `parakeet/backends/c.py`, `parakeet/backends/cuda.py`, `parakeet/backends/metal.py`, `parakeet/backends/toolchain.py`, `parakeet/compilation.py`):** added persistent on-disk specialization caching (`512 MiB` bounded LRU under `PARAKEET_CACHE_DIR/user/spec_cache/`) with embedded C metadata and `BackendArtifactCodec` roundtripping for CPU, CUDA (including direct-PTX bodies and lazy `defer_cublas` plans), and Metal, reporting `spec_disk_cache_hits`, `spec_disk_cache_misses`, and `spec_disk_cache_load_ms` via [`par.measure_compilation`](https://rubinsteyn.com/parakeet/api/#parakeet.measure_compilation), and fixed portable compilation reusing native `-march=native` specializations ([#870](https://github.com/iskandr/parakeet/issues/870), [#885](https://github.com/iskandr/parakeet/issues/885), [#891](https://github.com/iskandr/parakeet/pull/891)).
- **Dead record/dict field pruning before specialization, `DimInfo` guard coalescing & `@par.jit(shape_specialization=False)` (`parakeet/frontend/input_mask.py`, `parakeet/frontend/elab.py`, `parakeet/api.py`, `parakeet/shape_lattice.py`, `parakeet/py.typed`):** pruned unused dataclass, record, and fixed-key dictionary fields via `InputMask` before `@par.jit` specialization (sharing one specialization across varying unused metadata/tag schemas and arbitrary key insertion orders, including adapted inputs such as `pandas.DataFrame`, `pandas.Categorical`, Arrow tables, Biotite objects, and `list[str]`), coalesced `DimInfo` shape-bucket guards to eliminate redundant re-specializations on batch-row changes, added `@par.jit(shape_specialization=False)` per-function override, added emit-free axis [`par.fold`](https://rubinsteyn.com/parakeet/api/#parakeet.fold) lowering, and shipped PEP 561 `parakeet/py.typed` ([#872](https://github.com/iskandr/parakeet/issues/872), [#895](https://github.com/iskandr/parakeet/issues/895), [#899](https://github.com/iskandr/parakeet/pull/899), [#900](https://github.com/iskandr/parakeet/pull/900)).
- **Columnar alignment ingestion (`par.alignment`), compiled BAM aux tag extractors & multi-locus CIGAR primitives (`parakeet/alignment.py`, `benchmarks/cigar_walk.py`, `benchmarks/registry.py`, `.github/workflows/ci.yml`):** optimized pure-Python [`par.from_pysam`](https://rubinsteyn.com/parakeet/api/#parakeet.from_pysam) (`~11–19×` faster via header-identity short-circuiting and flat 256-byte LUT sequence packing while preserving full validation), added byte- and read-bounded streaming [`par.iter_pysam`](https://rubinsteyn.com/parakeet/api/#parakeet.iter_pysam), lean [`AlignmentGeometry`](https://rubinsteyn.com/parakeet/api/#parakeet.AlignmentGeometry) views, optional raw QNAME and BAM auxiliary byte retention, general `@par.jit`-compiled BAM tag extractors ([`integer_tag`](https://rubinsteyn.com/parakeet/api/#parakeet.integer_tag), [`float_tag`](https://rubinsteyn.com/parakeet/api/#parakeet.float_tag), [`char_tag`](https://rubinsteyn.com/parakeet/api/#parakeet.char_tag), [`string_tag`](https://rubinsteyn.com/parakeet/api/#parakeet.string_tag), [`array_tag`](https://rubinsteyn.com/parakeet/api/#parakeet.array_tag)), composable multi-locus CIGAR primitives ([`cigar_geometry`](https://rubinsteyn.com/parakeet/api/#parakeet.cigar_geometry), [`project_loci`](https://rubinsteyn.com/parakeet/api/#parakeet.project_loci), [`soft_clip_bounds`](https://rubinsteyn.com/parakeet/api/#parakeet.soft_clip_bounds), [`splice_junctions`](https://rubinsteyn.com/parakeet/api/#parakeet.splice_junctions), [`decode_bases`](https://rubinsteyn.com/parakeet/api/#parakeet.decode_bases)), a 100k-read CIGAR benchmark (`benchmarks/cigar_walk.py`), and a dedicated pysam/PyArrow alignment CI job ([#868](https://github.com/iskandr/parakeet/issues/868), [#298](https://github.com/iskandr/parakeet/issues/298), [#869](https://github.com/iskandr/parakeet/issues/869), [#894](https://github.com/iskandr/parakeet/pull/894), [#896](https://github.com/iskandr/parakeet/pull/896)).
- **Toolchain hardening, checked homomorphism rewrite & compiler soundness fixes (`parakeet/backends/toolchain.py`, `parakeet/backends/cuda_rt.py`, `parakeet/transforms/algebraic_properties.py`, `parakeet/transforms/algebraic_rewrites.py`, `parakeet/transforms/streaming_plan.py`, `parakeet/runtime/engine.py`, `parakeet/api.py`, `parakeet/core_ops/registry.py`, `tools/gcp_release_bench.py`):** folded resolved CPU ISA, platform, machine, and libc into `toolchain_fingerprint()` (protecting shared NFS HPC caches), added macOS `-arch` enforcement, `noexec` cache fallback, explicit `compile_shared(..., cache_key=...)`, and reusable `toolchain.load_c_bridge(...)` (migrating `cublas_lt.c`; [#873](https://github.com/iskandr/parakeet/issues/873)–[#877](https://github.com/iskandr/parakeet/issues/877), [#878](https://github.com/iskandr/parakeet/pull/878)); added the checked reduction homomorphism rewrite and symbolic overflow-safe `preserves_identity` verification ([#862](https://github.com/iskandr/parakeet/issues/862) PR 2, [#849](https://github.com/iskandr/parakeet/issues/849), [#887](https://github.com/iskandr/parakeet/issues/887)–[#889](https://github.com/iskandr/parakeet/issues/889), [#879](https://github.com/iskandr/parakeet/pull/879)); fixed scheduled streaming filtered row positions, direct outputs, empty reductions, mixed/multi-emit outputs, and assertion ordering ([#880](https://github.com/iskandr/parakeet/issues/880)–[#884](https://github.com/iskandr/parakeet/issues/884), [#892](https://github.com/iskandr/parakeet/pull/892)); fixed packed structured writeback flushing on exception and `@core_op` cached error source-location rebinding ([#886](https://github.com/iskandr/parakeet/issues/886), [#890](https://github.com/iskandr/parakeet/issues/890), [#893](https://github.com/iskandr/parakeet/pull/893)); and hardened `tools/gcp_release_bench.py` against Ubuntu `unattended-upgrades` NVIDIA driver mismatches mid-run.
- **Package layout cleanup, Markdown docstrings & README logo (`parakeet/__init__.py`, `parakeet/compiler.py`, `parakeet/frontend/{labeled_time,table_index,torch_modules}.py`, `README.md`, `docs/api.md`, `docs/internals.md`, `tools/self_check.py`):** restored `docs/assets/logo.png` to `README.md`, converted all 8,290 rST double-backtick spans and 788 Sphinx `:role:` spans across `parakeet/` docstrings to clean Markdown (eliminating 218 broken role strings on the docs site and enforcing it in `tools/self_check.py`; [#897](https://github.com/iskandr/parakeet/pull/897)), foregrounded user submodules (`par.nn`, `par.optim`, `par.einops`, `par.numpy`, `par.errors`, `par.testing`) and lazy library/domain namespaces (`par.arrow`, `par.pandas`, `par.scipy`, `par.torch`, `par.xarray`, `par.alignment`, `par.atomistic`, `par.sparse`), grouped compiler inspection APIs under `par.compiler` (trimming `par.__all__` from 253 to a focused user surface), tucked internal helper modules under `parakeet/frontend/`, and documented the package layout in `docs/api.md` and `docs/internals.md` ([#898](https://github.com/iskandr/parakeet/pull/898)).
- Matched release benchmarks (`v2.2.0 → v2.3.0`, measured commit `e7a05a4b7490`; strict 85-workload audit **`0` failures, `0` row failures, `0` cross-backend parity gaps** across default and `PARAKEET_BLAS=0`):
  - **NVIDIA A100 (`a2-highgpu-1g`, `us-central1-a`, Flex-start):** across 170 matched Parakeet arms, warm geomean improved **`-0.75%` (`0.9925×`)** and warm median improved **`-0.36%`** (External `0.9915×`, median `-0.24%`). Headline A100 wins: `nanogpt.small` (`parakeet_nn_module_tf32` `3.546 → 2.867 ms`, `-19.1%`, `BLAS=0` `2.472 ms`, beating `torch_sdpa_compile_tf32` `4.546 ms` and `torch_compile_tf32` `5.224 ms`, `775` payback calls), `nanogpt.large` (`parakeet_batched_tf32` `17.868 → 16.967 ms`, `-5.0%`, beating `torch_sdpa_compile_tf32` `17.422 ms` and `jax_jit_tf32` `19.637 ms`), `array.split` (`parakeet-comp` `0.823 → 0.722 ms`, `-12.3%`, `BLAS=0` `0.742 ms`; `parakeet-par` `0.814 → 0.715 ms`, `-12.1%`, `BLAS=0` `0.768 ms`), `diverse.logreg_suite_gpu` (`autodiff` `31.739 → 28.009 ms`, `-11.8%`, `BLAS=0` `28.029 ms`, `7` payback), `pandas.join_topk_200k` (`direct pd.DataFrame` `14.010 → 12.656 ms`, `-9.7%`, `BLAS=0` `12.318 ms`, `0` payback), `pandas.index_alignment` (`native pandas` `5.092 → 4.657 ms`, `-8.5%`, `0` payback), `array.nn` (`parakeet-numpy` `9.989 → 9.154 ms`, `-8.4%`, `61` payback), `dictionary_columns.native` (`Arrow input` `21.921 → 20.146 ms`, `-8.1%`, `0` payback; `pandas Categorical` `7.708 → 7.278 ms`, `-5.6%`, `0` payback), `columnar_inputs.coverage` (`0.590 → 0.543 ms`, `-7.9%`, `0` payback), `isovar.isovar_assembly` (`joint` `23.825 → 22.132 ms`, `-7.1%`, `9` payback), `bio.kabsch_rmsd` (`Biotite` `2.583 → 2.408 ms`, `-6.8%`, `0` payback), and `bio.rnaseq_quant_100k` (`list[str]` `29.600 → 27.712 ms`, `-6.4%`, `7` payback). Matched clean-cache suite compile changed `+3.13%` default (`166.39 → 171.60 s`, `+5.20 s`; first-call sum `189.60 → 194.97 s`, `+2.83%`, `+5.37 s`; `PARAKEET_BLAS=0` compile `140.90 s`, first-call sum `162.05 s`), reflecting one-time cold-miss serialization for the new `#870` frontend specialization disk cache (`nanogpt` `+2.00 s`, `json_parsing` `+1.11 s`, `ragged_inputs` `+0.80 s`), which pays back on the very first fresh-process reload (cutting repeat-process startup by `>80%`). Note: `nanogpt.med` `parakeet_batched_fp32` (`10.266 → 12.341 ms`, while `torch_compile_fp32` rose `+14.8%` `8.736 → 10.032 ms` and `parakeet_nn_module_fp32` improved `-2.7%` `12.896 → 12.544 ms`) and `diverse.sinkhorn_suite_gpu` streaming (`42.630 → 51.240 ms`, matching `v1.55.15`'s `50.698 ms` on identical CUDA code while materialized stayed flat `3.479 → 3.484 ms`) showed normal Flex-start boost variance.
  - **32-core Ice Lake CPU (`n2-standard-64 --threads-per-core=1`, `us-east1-b`, standard):** across 183 matched Parakeet arms, warm geomean was `1.0345×` (`+3.45%`, median `+2.20%`) vs External `1.0886×` (`+8.86%`, median `+0.34%`). Headline CPU improvements: `bio.tanimoto_256x8192` (`tiled` `0.950 → 0.498 ms`, `-47.6%`, first call `-0.51 s`, `0` payback), `diverse.pagerank_100k` (`8.601 → 5.668 ms`, `-34.1%`, `BLAS=0` `5.486 ms`, `0` payback), `pandas.record_portfolio_500k` (`0.782 → 0.525 ms`, `-32.9%`, `32` payback), `packed_sequences.gather2` (`3.446 → 2.315 ms`, `-32.8%`, `36` payback), `nanogpt.small` (`par.nn.Module` `9.540 → 6.596 ms`, `-30.9%`, `39` payback), `nanogpt.med` (`batched_fp32` `95.293 → 66.589 ms`, `-30.1%`, `0` payback; `par.nn.Module` `74.165 → 56.882 ms`, `-23.3%`, `0` payback), `bio.ramachandran_500x256` (`Biotite` `2.021 → 1.466 ms`, `-27.5%`, `0` payback), `trees.skewed` (`BFS->DFS` `19.107 → 14.330 ms`, `-25.0%`, `0` payback), `segmented_normalization.nested` (`1.640 → 1.289 ms`, `-21.4%`, `45` payback), `ragged_inputs.histories` (`0.236 → 0.186 ms`, `-21.1%`), and `diverse.dtw_1000x128` (`2.186 → 1.749 ms`, `-20.0%`, `12` payback). Clean-cache suite compile changed `+4.02%` default (`75.26 → 78.28 s`, `+3.02 s`; first-call sum `85.72 → 89.22 s`, `+4.08%`, `+3.50 s`; `PARAKEET_BLAS=0` compile `74.47 s`, first-call sum `95.29 s`), with `pandas` compile dropping **`-10.9%` (`9.79 → 8.72 s`, `-1.07 s`)** from `#895` dead-column pruning and `#870` cold-miss disk-cache writes adding `+0.6–0.7 s` on first-time `json_parsing`/`isovar`/`ragged_inputs` builds. Verified via IR diff against `v2.2.0` and repeated Attempt 1 vs Final runs that isolated CPU host-jitter outliers (`scientific.jacobi_2d_1024 [comprehension]` `2.816 ms` Attempt 1 vs `6.523 ms` Final, `bio.ramachandran [array]` `0.604 ms` Attempt 1 / `0.662 ms` same-VM `BLAS=0` vs `1.417 ms` default, `torch_interop.batched_bfloat16` `0.334 ms` Attempt 1 vs `0.917 ms` Final, `torch_interop.native_nanogpt` `11.224 ms` Attempt 1 vs `16.718 ms` Final) were `us-east1-b` multi-tenant variance on identical IR.
  - **Estimated GCP benchmark cost (not a measured billing export; pricing source: GCP Compute Engine list rates in `tools/gcp_release_bench.py`, `n2-standard-64` standard `$3.10784/hr` in `us-east1-b` + `100 GiB` balanced PD, `a2-highgpu-1g` Flex-start `$2.40/hr` in `us-central1-a` + `200 GiB` balanced PD `$0.10/GiB-mo`):** final release commit (`e7a05a4b`) **`$3.94`** (`$2.2509` CPU32 across 3 shards [`2,595.87` VM-s total: `$1.5012` default + `$0.7497` `BLAS=0` incl. shared provisioning/teardown/disk] + `$1.6938` A100 [`2,511.99 s`: `$0.1055` `verify_pytest` + `$1.0530` default + `$0.5353` `BLAS=0` incl. shared provisioning/teardown/disk]); combined total including 3 prior pre-fix/retry runs (`$2.1620` CPU32 + `$0.7289` aborted A100 on `0d9e43ad` that surfaced the adapted-input `InputMask` cache-miss fix, plus `$1.3014` A100 on `e7a05a4b` interrupted by Ubuntu `unattended-upgrades` NVIDIA driver mismatch during `BLAS=0`, retries subtotal `$4.1923`) = **`$8.14`** estimated. Verified `0` temporary `parakeet-bench-*` VMs and `0` temporary disks remaining via `gcloud`.

## 2.2.0

- **Unified typed GPU `KernelIR`, static verifier, shared semantics, Direct PTX & Blackwell/Hopper Phase 2–3 lowering (`parakeet/backends/kernel_ir.py`, `parakeet/backends/kernel_verify.py`, `parakeet/backends/kernel_semantics.py`, `parakeet/backends/kernel_emit_cuda.py`, `parakeet/backends/kernel_emit_ptx.py`, `parakeet/backends/kernel_lower_{slice,coop,monoid_reduce,tiled,monoidal,megakernel}.py`, `parakeet/backends/gpu_megakernel.py`, `parakeet/backends/metal.py`):** consolidated all legacy raw-string GPU emitters (`slice_cuda.py`, `coop_block_gpu.py`, `monoid_reduce_gpu.py`, `tiled_gpu.py`, `gpu_modern_mma.py`, `monoidal_gpu.py`, and `ptx.py`) onto one typed, statically verified `KernelIR` with shared C/PTX expression precedence, collective participation, loop-bound, memory-scope, and uint32 task-tape forward-progress semantics (`kernel_semantics.py`, [#834](https://github.com/iskandr/parakeet/issues/834)–[#837](https://github.com/iskandr/parakeet/issues/837), [#844](https://github.com/iskandr/parakeet/issues/844)); added Blackwell `cta_group::2`, 2×TMEM accumulator ping-pong, and FlashAttention-4 WS-TMA ([#751](https://github.com/iskandr/parakeet/issues/751) Phase 2), live persistent megakernels with dual-bank sense-reversing global epoch barriers and `MegakernelTaskTape`/`PageCounterBarrier` ([#752](https://github.com/iskandr/parakeet/issues/752) Phases 2–3), Direct PTX emission directly from verified `KernelIR` ([#761](https://github.com/iskandr/parakeet/issues/761), [#763](https://github.com/iskandr/parakeet/issues/763)), and fixed a missing `threadgroup` pointer qualifier in Metal `simdgroup_matrix` monoidal kernels (`kernel_lower_monoidal.py`) with a permanent headless MSL address-space CI regression gate.
- **Hierarchical data-parallel graph, modular `SubFunction` elaboration/AD, `par.RecordArray` SoA & `LiveFields` (`parakeet/transforms/algebraic_graph.py`, `parakeet/transforms/boundary_peel.py`, `parakeet/transforms/live_fields.py`, `parakeet/transforms/outline.py`, `parakeet/frontend/modular.py`, `parakeet/record_array.py`, `parakeet/api.py`, `parakeet/transforms/algebraic_properties.py`, `parakeet/transforms/algebraic_rewrites.py`):** added persistent incremental `AlgebraicGraphState`, transparent `BoundaryProfile` subfunction peeling, modular `SubFunction` elaboration and AD with `Root` attachment on subfunction `ArrayVal` parameters/outputs and `prune_dead_subfunction_results` (preserving `111/111` `cuBLASLt` GEMMs, single-kernel `LayerNorm 2` backward, and monolithic CUDA Graphs on `nanogpt`; [#866](https://github.com/iskandr/parakeet/pull/866)), per-item structural signatures for modular unrolling (restoring `pandas.groupby_500k` CPU speed; [#848](https://github.com/iskandr/parakeet/pull/848)), transparent `par.RecordArray` SoA with single `LiveFields` dead-field pruning and byte-granular overlapping structured-view alias safety ([#762](https://github.com/iskandr/parakeet/issues/762), [#828](https://github.com/iskandr/parakeet/issues/828), [#831](https://github.com/iskandr/parakeet/issues/831), [#863](https://github.com/iskandr/parakeet/pull/863)), and fold-law reuse in `_rewrite_reduce_homomorphism` eliminating redundant combiner law lookups (`-12%` to `-76%` pass time, bit-identical IR; [#862](https://github.com/iskandr/parakeet/issues/862) PR 1, [#867](https://github.com/iskandr/parakeet/pull/867)).
- **Precompiled C Host Plan Executor, unified 2-namespace disk cache & Tier-1 `@core_op` registry (`parakeet/backends/host_plan_exec.py`, `parakeet/backends/toolchain.py`, `parakeet/core_ops/`):** added zero-gcc loop-free host command-buffer execution via `parakeet_host_plan_exec` in `PARAKEET_CACHE_DIR/core/`, unified call-tree kernel descriptor validation, unified `_CallbackBoundary` exception propagation across worker/CUDA/BLAS callbacks, and link-time `ErrorInfo` relocation across `@core_op` boundaries (`CORE_OP_ABI_VER = "core_op_abi_v3"`, [#763](https://github.com/iskandr/parakeet/issues/763), [#764](https://github.com/iskandr/parakeet/issues/764), [#829](https://github.com/iskandr/parakeet/issues/829), [#830](https://github.com/iskandr/parakeet/issues/830), [#846](https://github.com/iskandr/parakeet/issues/846), [#857](https://github.com/iskandr/parakeet/pull/857)); split the disk cache into `PARAKEET_CACHE_DIR/core/` (surviving `par.clear_cache()`) and `PARAKEET_CACHE_DIR/user/`, with transitive callable dependency fingerprinting preventing stale `@core_op` cache hits after helper edits ([#806](https://github.com/iskandr/parakeet/issues/806)).
- **Data-parallel disk-to-GPU streaming (`StreamedAxis`), lazy `ArrowStreamSource`, 3-stage overlap & correctness hardening (`parakeet/arrow.py`, `parakeet/transforms/streaming_plan.py`, `parakeet/runtime/engine.py`, `parakeet/scipy.py`, `docs/data-parallel-formalism.md`):** shipped `StreamedAxis` decomposition (`init`, `update_chunk`, `merge_states`, `finalize`), lazy `ArrowStreamSource` with `LiveFields` Parquet column pushdown, 3-stage H2D/compute/D2H overlap and dynamic `GroupMap` spilling in `ExecutionOrchestrator` ([#765](https://github.com/iskandr/parakeet/issues/765), [#291](https://github.com/iskandr/parakeet/issues/291) Phase B), formalized the architecture in `docs/data-parallel-formalism.md` ([#760](https://github.com/iskandr/parakeet/pull/760)), fixed `scipy.signal.lfilter` host-touch and branch-local device allocation (`ema_scan_10m` `29.6×` faster on A100; [#848](https://github.com/iskandr/parakeet/pull/848)), and resolved all 65 soundness, Arrow/streaming schema, execution-schedule, ordered-combiner, AD, and aliasing issues from two full compiler audits ([#776](https://github.com/iskandr/parakeet/issues/776)–[#813](https://github.com/iskandr/parakeet/issues/813), [#821](https://github.com/iskandr/parakeet/issues/821)–[#847](https://github.com/iskandr/parakeet/issues/847), [#864](https://github.com/iskandr/parakeet/pull/864), [#865](https://github.com/iskandr/parakeet/pull/865)) with permanent differential invariant suites (`tests/test_streaming_invariants.py`, `tests/test_kernel_semantics_invariants.py`, `tests/test_record_views_invariants.py`).
- Matched release benchmarks (`v2.1.0 → v2.2.0`, measured commit `0ae6fca74903`; strict 85-workload audit **`0` failures, `0` row failures, `0` cross-backend parity gaps** across default and `PARAKEET_BLAS=0`):
  - **32-core Ice Lake CPU (`n2-standard-64 --threads-per-core=1`, `us-east1-b`, standard):** across 193 matched Parakeet arms, warm geomean improved **`-5.51%` (`0.9449×`)** and warm median improved **`-1.51%`** (External `-1.21%`), with matched suite compile essentially flat at `78.73 → 79.19 s` (`+0.59%`, `+0.46 s`; first-call sum `88.47 → 89.80 s`, `+1.50%`) and `PARAKEET_BLAS=0` compile dropping to `77.31 s` (`97.88 s` first call). Headline CPU improvements: `shape_reuse.rbf_256x3` (`parakeet-numpy` `0.921 → 0.321 ms`, `-65.2%`; `parakeet-comp` `0.168 → 0.096 ms`, `-42.7%`, `0` payback), `array.split` (`parakeet-numpy` `4.639 → 1.939 ms`, `-58.2%`, `BLAS=0` `2.119 ms`), `bio.ramachandran_500x256` (`comprehension` `0.856 → 0.406 ms`, `-52.5%`, `BLAS=0` `0.393 ms`), `local_containers.postings` (`0.937 → 0.505 ms`, `-46.1%`), `nanogpt.small` (`batched_fp32` `12.930 → 7.744 ms`, `-40.1%`, beating `torch.compile` `10.395 ms` and JAX `16.371 ms`), `nanogpt.med` (`par.nn.Module` `115.50 → 74.165 ms`, `-35.8%`, compile `-52 ms`), and `pandas.groupby_500k` locked at `1.829–2.007 ms` (`3.5×` vs DuckDB, `10.2×` vs Polars, `79.4×` vs pandas). Isolated default-pass host jitter (`array.split` `parakeet-par` `2.923 ms`, `pagerank_100k` `8.601 ms`, `lorenz_suite` `75.84 ms`, `segmented_normalization` `1.640 ms`, `clean_rank_200k` `14.93 ms`) returned directly to baseline on the same-VM `PARAKEET_BLAS=0` pass (`2.231 ms`, `6.861 ms`, `62.01 ms`, `1.377 ms`, `11.84 ms`); `nanogpt.med` `batched_fp32` (`95.29 ms` vs `66.00 ms` on prior `e95e6dc6` run) reflected OpenBLAS thread-scheduling noise on identical C kernels.
  - **NVIDIA A100 (`a2-highgpu-1g`, `us-central1-a`, Flex-start):** across 182 matched Parakeet arms, warm geomean improved **`-1.17%` (`0.9883×`)** with warm median `+0.55%` (External `1.0029×`, median `+0.02%`). Headline A100 wins: `scientific.ema_scan_10m` (`Parakeet (SciPy lfilter)`) **`64.357 → 2.173 ms` (`-96.6%`, `29.6×` speedup**, `BLAS=0` `2.167 ms`, first call `0.369 → 0.300 s`, `0` payback), `diverse.lorenz_suite_gpu` (`per-trajectory loop` `6.656 → 5.292 ms`, `-20.5%`, `BLAS=0` `5.354 ms`), `nanogpt.med` (`batched_fp32` `12.619 → 10.266 ms`, `-18.6%`, first call `5.49 → 4.95 s`, `0` payback; `batched_tf32` `5.999 ms` with first call dropping `6.12 → 4.68 s` `-23.5%`, beating `torch.compile` `7.222 ms` and SDPA `7.805 ms`; `par.nn.Module TF32` `6.144 ms`), `nanogpt.large` (`batched_tf32` `17.868 ms` default and **`25.69 → 23.003 ms` `-10.5%` under `PARAKEET_BLAS=0`**; `par.nn.Module TF32` `19.865 ms` with compile `5.02 → 4.36 s` `-13.1%`, beating JAX `20.355 ms`), `bio.ramachandran_500x256` (`comprehension` `0.176 → 0.145 ms`, `-17.5%`), `bio.edit_distance_1000x256` (`25.715 → 22.699 ms`, `-11.7%`), and `atomistic_inputs.angular` (`0.475 → 0.422 ms`, `-11.1%`). Total A100 matched compile changed `+3.62%` (`160.58 → 166.39 s`, `+5.81 s`; first-call sum `181.86 → 189.60 s`, `+4.25%`; `PARAKEET_BLAS=0` compile `138.36 s`, first call `159.44 s`), with `+4.20 s` concentrated in clean-cache `nanogpt.small` where `parakeet_host_plan_exec` (`#763`), `core/core_ops/` (`#764`), and `kernel_verify.py` (`#761`) initialize once before paying off on later stages (`nanogpt.med` `-1.47 s`, `nanogpt.large` `-0.66 s`, `bio.contact_map` `-0.38 s`, `pandas.merge_asof` `-0.24 s`). Note: `diverse.bilateral_suite_gpu` (`4.51 → 5.16 ms` / `4.61 → 5.31 ms`, matching `v2.0.0`'s `5.30 ms` and remaining `2.5×` faster than JAX `13.33 ms` and `5.4×` faster than `torch.compile` `28.54 ms`) and `wavefront_stencils` (`causal_3d` `3.61 → 3.97 ms`, `jvp_3d` `6.46 → 7.11 ms` alongside JAX `+8.9%` `4.59 → 5.00 ms`) saw modest A100 shifts across both `e95e6dc6` and `0ae6fca7`.
  - **Estimated GCP benchmark cost (not a measured billing export; pricing source: GCP Compute Engine list rates in `tools/gcp_release_bench.py`, `n2-standard-64` standard `$3.10784/hr` in `us-east1-b` + `100 GiB` balanced PD, `a2-highgpu-1g` Flex-start `$2.40/hr` in `us-central1-a` + `200 GiB` balanced PD `$0.10/GiB-mo`):** final release commit (`0ae6fca7`) **`$4.03`** (`$2.1825` CPU32 across 3 shards [`2,517.0` VM-s total: `$1.4688` default + `$0.7137` `BLAS=0` incl. shared provisioning/teardown] + `$1.8502` A100 [`2,743.9 s`: `$0.1516` `verify_pytest` + `$1.1128` default + `$0.5858` `BLAS=0` incl. shared provisioning/teardown]); combined total including 6 prior pre-fix/retry runs across the `v2.2.0` development cycle (`$2.0706` CPU + `$1.1463` aborted A100 on `80a30879`, `$2.1062` CPU + `$2.1091` interrupted-IAP A100 on `56450daa`, `$2.1220` CPU + `$1.7094` A100 on `e95e6dc6`, subtotal `$11.2636`) = **`$15.30`** estimated. Verified `0` temporary `parakeet-*` VMs and `0` temporary `parakeet-*` disks remaining via `gcloud`.

## 2.1.0

- **Real-silicon SM90a/SM100a fixes & unified hardware-agnostic CUDA pipeline (`parakeet/backends/cuda_rt.py`, `parakeet/backends/cuda.py`, `parakeet/backends/device.py`, `parakeet/backends/gpu_pipeline.py`, `parakeet/backends/gpu_modern_mma.py`, `parakeet/backends/tiled_gpu.py`, `parakeet/backends/monoidal_gpu.py`, `parakeet/api.py`, `parakeet/lib/numpy_lib.py`, `tools/gcp_release_bench.py`):** fixed stale `rt->py_fallback` callbacks across `CudaDevice` resets, replaced reusable `id(spec)` keys in `BoundPins` and `CudaDevice._call_key` with monotonic `spec_uid()`, fixed empty `cp.async.commit_group` ring-buffer races on short-K and Split-K tail slices, added hardware-agnostic `select_cuda_matrix_unit_backend` + L2 snake tile swizzling (`PARAKEET_CUDA_MODERN_MMA=auto`), matched NumPy 2.6 unary `einsum` dtype casting semantics ([#369](https://github.com/iskandr/parakeet/issues/369)), added `tests/test_cuda_hardware_agnostic.py` (verified green on A100, H100, H200, B200, and CUDA simulator), and generalized `tools/gcp_release_bench.py` with `gpu_bundle_slug`, multi-zone fallback, `isovar`/`orjson` package installation, and quoted heredoc release stamping ([#753](https://github.com/iskandr/parakeet/pull/753)).
- **Pipelined WS-TMA, Lock-Free Split-K, hardware RTNE TF32 & automatic Blackwell `tcgen05` GEMMs (`parakeet/backends/gpu_modern_mma.py`, `parakeet/backends/gpu_tma.py`, `parakeet/backends/gpu_layout.py`, `parakeet/backends/gpu_schedule.py`, `parakeet/backends/tiled_gpu.py`, `parakeet/backends/cuda.py`, `parakeet/backends/cuda_rt.py`):** implemented multi-slab 128B swizzled staging and Blackwell `sm_100a` MN-major TF32 (`CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B`, `Swizzle<2, 5, 2>`), hardware round-to-nearest-even TF32 (`tfloat32` TMA + `cvt.rna.tf32.f32` fallback matching `cuBLASLt` RMS), overlapped `wgmma.wait_group 1` / async `tcgen05` mbarrier stages, Lock-Free Split-K with safe atomic fallback propagation (`tiled_sk = atom_sk`) and exact-size TMA range invalidation, `float2`/`half2` vectorized fused epilogues, monolithic CUDA Graph capture/replay for 1-CTA WS-TMA and compiled non-cluster fallback kernels (raising `PARAKEET_TMA_CACHE_CAP` to `1024`), and automatic `"auto"` promotion of `tcgen05` on eligible Blackwell GEMMs ([#751](https://github.com/iskandr/parakeet/issues/751), [#754](https://github.com/iskandr/parakeet/pull/754)).
- **TargetProfile persistent GPU megakernel planner, epoch barrier emitter & static audit (`parakeet/backends/gpu_megakernel.py`, `parakeet/backends/gpu_static_audit.py`, `parakeet/api.py`):** added an operator-agnostic GPU megakernel planner parameterized by `TargetProfile` capabilities and exact per-CC SM occupancy limits (`cuda_sm_occupancy_limits`), global-memory epoch barriers (`parakeet_epoch_barrier`) with C++17 CUDA-simulator support, hard trip-count guards across fused loops, static deadlock auditing (`audit_megakernel_barriers`), and `PARAKEET_CUDA_MEGAKERNEL` cache-key integration ([#752](https://github.com/iskandr/parakeet/issues/752), [#756](https://github.com/iskandr/parakeet/pull/756)).
- **Data-parallel JSON & NDJSON parsing benchmark (`benchmarks/json_parsing.py`, `benchmarks/registry.py`, `tests/test_json_parsing_benchmark.py`):** added three new registered CPU & CUDA workloads (`structural_index`, `ndjson_columns`, `nested_json`) built purely from general data-parallel operators ([`par.scan`](https://rubinsteyn.com/parakeet/operators/#scan), [`IndexFilter`](https://rubinsteyn.com/parakeet/ir-reference/#parakeet.syntax.ir.IndexFilter), [`par.parfor`](https://rubinsteyn.com/parakeet/operators/#parfor)) with zero parser intrinsics, RFC 9923 64-bit FNV-1a + escape decoding, vectorized CuPy `flatnonzero`+`cumsum` parity, and head-to-head comparators against `json.loads`, `orjson`, `pandas`, `PyArrow`, `Polars`, `Numba`, `CuPy`, `cuDF`, `PyTorch`, and `JAX` ([#750](https://github.com/iskandr/parakeet/issues/750), [#755](https://github.com/iskandr/parakeet/pull/755)).
- **Unified CPU/GPU Parakeet benchmark parity & intuitive arm naming (`benchmarks/bio_head_to_head.py`, `benchmarks/diverse_suite.py`, `benchmarks/graph_sequence_gpu.py`, `benchmarks/index_networks.py`, `benchmarks/isovar_bench.py`, `benchmarks/pandas_suite.py`, `benchmarks/scientific_suite.py`, `benchmarks/tree_models.py`, `tools/gen_benchmark_figures.py`):** unified every cross-device benchmark so CPU and GPU run the exact same Parakeet Python functions under descriptive labels (removing legacy `NumPy C` / `parfor` / `fused C` names), fixed forward-order RLE CIGAR traceback and separate rolling vs. k-mer RNA-seq references in `bio_head_to_head.py`, and restored the `isovar` (openvax Python) baseline in GCP CPU runs ([#757](https://github.com/iskandr/parakeet/pull/757)).
- Matched release benchmarks (`v2.0.0 → v2.1.0`, measured commit `857e64ca7b14`; strict 85-workload audit **`0` failures, `0` row failures, `0` cross-backend parity gaps** across default and `PARAKEET_BLAS=0`):
  - **NVIDIA A100 (`a2-highgpu-1g`, `us-central1-a`, Flex-start):** across 146 matched Parakeet arms, matched suite compile time dropped **`-2.11%` (`137.37 → 134.48 s`, `-2.90 s`)** and matched first-call sum dropped **`-1.85%` (`157.53 → 154.62 s`, `-2.91 s`)**; total 85-workload suite (including new `json_parsing` and unified arms) compiled in `160.58 s` (`181.86 s` first call) default and `131.16 s` (`149.30 s` first call) under `PARAKEET_BLAS=0`. Matched warm geomean was `1.0115×` (median `+0.80%` vs External `+0.35%`), with speedups on `pairwise.1024` untiled (`9.435 → 7.527 ms`, `-20.2%`, `0` payback), `bio.gotoh_align` (`14.088 → 12.101 ms`, `-14.1%`, `0` payback), `bilateral` comprehension (`5.297 → 4.608 ms`, `-13.0%`, `0` payback), `isovar` joint (`25.847 → 23.044 ms`, `-10.8%`, `0` payback), `causal` (`-7.3%` to `-7.6%`, `0` payback), and `nanogpt.med` TF32 (`5.47 ms` beating `torch.compile` `7.08 ms` and JAX `5.74 ms`). Repeated matched runs (`512e644f` Attempt 1 + `857e64ca` Final + same-VM `PARAKEET_BLAS=0`) confirmed isolated default-pass slowdowns were A100 Flex-start clock jitter (`split` `0.692–0.733 ms`, `ramachandran` `0.1475 ms`, `angular` `0.4092 ms` on same-VM `BLAS=0`; `nanogpt.large` TF32 `15.97 ms` in Attempt 1 vs `17.47 ms` in Final where `torch.compile` SDPA simultaneously rose `+16.2%` `14.92 → 17.36 ms`). New A100 `json_parsing`: `ndjson_columns` **`0.690 ms` (`40.2 GB/s`, `1.18×` vs CuPy RawKernel `0.814 ms`, `46.5×` vs cuDF `32.10 ms`)**, `structural_index` **`5.562 ms` (`4.07 GB/s`, `1.44×` vs JAX `8.030 ms`, `1.94×` vs CuPy `10.79 ms`, `20.5×` vs PyTorch `114.1 ms`)**, `nested_json` **`7.291 ms` (`3.10 GB/s`, `86.9×` vs orjson `633.5 ms`)**.
  - **32-core Ice Lake CPU (`n2-standard-64 --threads-per-core=1`, `us-east1-b`, standard):** no CPU backend code changed; across 157 matched Parakeet arms, warm median was `+0.01%` (External `+0.00%`, geomean `1.0106×`), matched compile was `61.29 → 62.40 s` (`+1.80%`), and total 85-workload suite compile was `78.73 s` (`88.47 s` first call) default and `77.94 s` (`97.37 s` first call) under `PARAKEET_BLAS=0`. Same-VM `PARAKEET_BLAS=0` and Attempt 1 matched runs confirmed transient shard-1 host contention caused the isolated default-pass spikes (`bio.tanimoto_256x8192`: `0.484 ms` Attempt 1 and `0.487 ms` same-VM `BLAS=0` vs `1.619 ms` default when `torch.compile` spiked `7.7×` to `24.98 ms`; `split` array expressions: `2.206 ms` Attempt 1 and `2.243 ms` same-VM `BLAS=0`). New CPU32 `json_parsing`: `ndjson_columns` **`2.929 ms` (`9.46 GB/s`, `6.52×` vs Numba `19.11 ms`, `6.76×` vs Polars `19.80 ms`, `9.52×` vs PyArrow `27.90 ms`, `149×` vs orjson, `519×` vs `json.loads`)**, `structural_index` **`62.08 ms` (`1.48×` vs Numba, `3.77×` vs JAX, `10.1×` vs NumPy)**, `nested_json` **`64.85 ms` (`7.24×` vs orjson, `37.7×` vs `pandas.json_normalize`)**. Fixed `isovar` baseline: Parakeet joint **`1.257 ms`** / staged **`1.337 ms`** vs `isovar` (openvax Python) **`8,332.5 ms` (`6,627×` faster)** and Numba 32T `41.99 ms` (`33.4×`).
  - **Multi-GPU scaling (Modal `H100`, `H200`, `B200`, CUDA 12.9, identical unmodified Parakeet code, `0` Parakeet failures):** on Blackwell **B200 (`sm_100a`)**, automatic pipelined WS-TMA + Split-K `tcgen05` accelerates pure-compiled `nanogpt.large` TF32 (`PARAKEET_BLAS=0`) **`2.72×` vs A100 (`25.69 → 9.45 ms`, first call `2.65 s`)**, `nanogpt.small` TF32 hits **`0.88 ms`** (`BLAS=0`: `0.93 ms`, `1.64×` vs `torch.compile` `1.44 ms`, `1.66×` vs JAX `1.46 ms`), `nanogpt.med` TF32 hits **`2.13 ms`** (`BLAS=0`: `2.71 ms`, beating `torch.compile` `2.38 ms`, SDPA `3.11 ms`, and JAX `4.18 ms`), `ndjson_columns` hits **`0.255 ms` (`108.9 GB/s`, `1.44×` vs CuPy RawKernel `0.366 ms`, `65.9×` vs cuDF `16.80 ms`)**, `1-NN` scales **`2.87×` (`9.59 → 3.35 ms`)**, and `Lorenz-63 RK4` scales **`4.84×` (`6.66 → 1.38 ms`)**. On Hopper **H100 (`sm_90a`)**, `nanogpt.med` TF32 hits **`2.77 ms`** (`1.38×` vs `torch.compile` `3.81 ms`, `1.26×` vs JAX `3.48 ms`).
  - **Estimated cloud benchmark cost (not measured billing export):** final GCP run at `857e64ca` `$7.91` (`$2.20` 3× `n2-standard-64` standard CPU32 + `$5.71` `a2-highgpu-1g` Flex-start A100 including idle wait); `$11.97` combined GCP including Attempt 1 (`$4.06` on `512e644f` that caught the CuPy `maximum.accumulate` fix); plus `$15.14` Modal multi-GPU (`H100`/`H200`/`B200` full suite + `json_parsing` verification) and `~$2.01` PR #754 Modal verification (`~$29.12` total across all runs). All temporary GCP VMs and disks verified deleted.

## 2.0.0

- **Capability-parameterized GPU target profiles & modern CUDA/PTX arch targeting (`parakeet/target.py`, `parakeet/backends/cuda.py`, `parakeet/backends/ptx.py`, `parakeet/backends/metal.py`, `parakeet/backends/gpu_static_audit.py`, `tools/check_cuda_ptxas.py`, `.github/workflows/ci.yml`):** expanded [`TargetProfile`](https://rubinsteyn.com/parakeet/api/#parakeet.TargetProfile) across SM 7.0 (Volta) through SM 12.1 (Blackwell) with `matrix_units`, `optin_shared_mem_bytes`, shared-memory bank geometry, per-SM register file capacity, Blackwell TMEM columns, `async_copy_kind`, `barrier_kind`, `supports_tma_store`, `supports_stmatrix`, `max_cluster_size`, `has_dsmem`, `supports_setmaxnreg`, `scheduler_kind` / `scheduler_override`, `ptx_version`, and `ptx_target`, automatic arch-accelerated (`sm_90a`, `sm_100a`, `sm_103a`, `sm_110a`, `sm_120a`, `sm_121a`) NVRTC/PTX compilation with shared minimum PTX ISA enforcement (`7.0`–`9.0`), and a CI `cuda-static` job compiling and verifying generated CUDA/PTX kernels with NVIDIA NVRTC 12.9 and `ptxas` across `sm_80`, `sm_90a`, and `sm_100a` ([#726](https://github.com/iskandr/parakeet/issues/726), [#736](https://github.com/iskandr/parakeet/pull/736)).
- **Unified GPU SMEM layouts, XOR swizzle algebra, hardware atoms & analytic N-stage ring buffers (`parakeet/backends/gpu_layout.py`, `parakeet/backends/gpu_pipeline.py`, `parakeet/target.py`, `parakeet/backends/tiled_gpu.py`, `parakeet/backends/monoidal_gpu.py`):** replaced per-kernel hand-coded padding and fixed 2/3-stage loops with declarative `StageLayout`, `SwizzleSpec`, and `LoadAtom`/`MmaAtom`/`StoreAtom` contracts plus analytic SMEM ring-buffer budgeting (`choose_pipeline_budget`) and unified `1`–`4`-stage circular-buffer pipelining (`bar_sync`, `cp_async_group`, `mbarrier`) with exact aligned SMEM footprint accounting across `SharedTilePlan` and `MonoidalTilePlan` kernels ([#725](https://github.com/iskandr/parakeet/issues/725), [#728](https://github.com/iskandr/parakeet/issues/728), [#737](https://github.com/iskandr/parakeet/pull/737), [#739](https://github.com/iskandr/parakeet/pull/739)).
- **Coalesced SMEM-staged, `stmatrix` & double-buffered TMA epilogue writeout (`parakeet/backends/tiled_gpu.py`, `parakeet/backends/cuda.py`):** reused dead input shared memory in matrix-unit `SharedTilePlan` kernels for coalesced 128-bit vectorized output stores (`smem_vec128`) and Hopper+ `stmatrix.sync.aligned` with double-buffered TMA bulk shared-to-global epilogue stores (`smem_tma_pipelined`) across full and edge tiles ([#727](https://github.com/iskandr/parakeet/issues/727), [#740](https://github.com/iskandr/parakeet/pull/740)).
- **Parametric 2D CTA/L2 snake & Gilbert swizzling, occupancy-aware tile selection & persistent CTA scheduling (`parakeet/backends/gpu_schedule.py`, `parakeet/backends/cuda_rt.py`, `parakeet/backends/cuda.py`, `parakeet/backends/tiled_gpu.py`, `parakeet/backends/monoidal_gpu.py`):** added L2-capacity-derived snake grouping and generalized 2D Gilbert curve CTA swizzling (with deferred active-safe LUT eviction), occupancy- and L2-aware C/Python tile-variant selection, static persistent CTA loops for regular contractions, dynamic atomic persistent work queues (with 32-bit work-counter wraparound guards) for irregular mask-pruned FlashAttention workloads, and Blackwell SM100 Cluster Launch Control (CLC) helper scaffolding ([#729](https://github.com/iskandr/parakeet/issues/729), [#730](https://github.com/iskandr/parakeet/issues/730), [#738](https://github.com/iskandr/parakeet/pull/738), [#741](https://github.com/iskandr/parakeet/pull/741)).
- **Direct PTX dynamic SMEM, multi-stage `cp.async`, XOR swizzling, warp-specialized TMA/clusters & opt-in Hopper `wgmma` / Blackwell `tcgen05` + TMEM lowering (`parakeet/backends/ptx.py`, `parakeet/backends/gpu_tma.py`, `parakeet/backends/gpu_modern_mma.py`, `parakeet/backends/cuda_rt.py`, `parakeet/backends/cuda.py`, `parakeet/backends/tiled_gpu.py`, `parakeet/backends/monoidal_gpu.py`):** upgraded Direct PTX with dynamic SMEM, multi-stage `cp.async`, XOR swizzling, arch-aware `mbarrier` wait/test helpers, and SM75–SM121 instruction verification; added warp-specialized TMA producer/consumer pipelines and CTA cluster multicast with native C `cuTensorMapEncodeTiled` descriptor caching (keyed including element strides), `cuLaunchKernelEx` cluster dispatch, and automatic non-cluster / non-TMA fallback kernels; and added opt-in (`PARAKEET_CUDA_MODERN_MMA=1`) Hopper `wgmma.mma_async` (`sm_90a`) and Blackwell `tcgen05.mma` + TMEM accumulator-ring (`sm_100a`) lowering with `tcgen05.fence::after_thread_sync` ordering and lane-for-lane `PARAKEET_CUDA_SIMULATE=1` parity ([#731](https://github.com/iskandr/parakeet/issues/731), [#732](https://github.com/iskandr/parakeet/issues/732), [#733](https://github.com/iskandr/parakeet/issues/733), [#742](https://github.com/iskandr/parakeet/pull/742), [#743](https://github.com/iskandr/parakeet/pull/743), [#744](https://github.com/iskandr/parakeet/pull/744)).
- Matched release benchmarks (`v1.55.15 → v2.0.0`, commit `51b1b195`; strict 82-workload audit `0` failures, `0` parity gaps across default and `PARAKEET_BLAS=0`):
  - **NVIDIA A100 (`a2-highgpu-1g`, `us-central1-a`, Flex-start):** across all 173 Parakeet arms, warm geomean was `1.0001×` (`+0.01%`, median `+0.17%`; External `1.0031×`, median `-0.07%`) with total first-call latency unchanged (`110.91 → 110.91 s`, `+0.00%`) and total suite compile `154.25 → 155.54 s` (`+0.83%`, `+1.29 s`); under `PARAKEET_BLAS=0`, warm geomean was `1.0094×` (`+0.94%`, median `+0.56%`), compile `124.59 → 128.29 s` (`+2.97%`), and first-call sum `81.72 → 83.93 s` (`+2.71%`). Headline pure-compiled & persistent-scheduling A100 wins: `causal` FlashAttention (`par.* combinators`) `5.432 → 4.110 ms` default (`-24.3%`, `1.32×`, `80` payback calls) and **`5.416 → 3.737 ms` (`-31.0%`, `1.45×`, `0` payback) under `PARAKEET_BLAS=0`** (`par.nn helpers` `5.462 → 4.880 ms`, `-10.7%`, `0` payback), `nn` exact 1-NN (`PARAKEET_BLAS=0`, all 4 arms) `10.025 → 8.339 ms` (`-16.8%`), `9.998 → 8.329 ms` (`-16.7%`), `10.006 → 8.371 ms` (`-16.3%`, `0` payback, matching JAX blocked GEMM `8.320 ms`), `nanogpt.large` `NumPy functional TF32` `16.054 → 15.768 ms` default (`-1.8%`, beating `torch.compile TF32` `15.926 ms` and `JAX TF32` `19.744 ms`) and **`27.086 → 23.531 ms` (`-13.1%`, `0` payback) under `PARAKEET_BLAS=0`** (`par.nn.Module TF32` `19.893 → 19.599 ms` default, `27.726 → 27.168 ms` `BLAS=0`), `cce` (`par.nn helpers`, `BLAS=0`) `13.474 → 12.286 ms` (`-8.8%`, `0` payback), `lorenz_suite` `6.671 → 5.428 ms` (`-18.6%`, `0` payback), `logreg_suite` (`par.value_and_grad`) `31.785 → 27.809 ms` (`-12.5%`, `0` payback), `split` (all 4 arms) `-10.5%` to `-12.0%` (`0`–`12` payback), `wavefront_stencils` (`jvp_3d` `-10.2%`, `causal_3d` `-9.8%`), `pagerank_100k` (`-8.7%` to `-8.9%`), `pairwise.4096` tiled (`-6.5%` to `-7.9%`), and `rbf` (`-5.6%` to `-6.3%`). Note: isolated boost-clock variance appeared on `nanogpt.med` FP32 (`11.55 → 13.02 ms`, IQR `0.99 ms`, on the same run where `torch.compile FP32` shifted `+24.2%` `8.57 → 10.64 ms`, while `par.nn.Module FP32` stayed flat at `12.02 → 12.24 ms`) and on tiny `pairwise.1024` untiled (`7.50 → 9.44 ms`, while `4096`/`16384` untiled stayed within `0.6%` and tiled `1024`/`4096`/`16384` improved `-2.2%` to `-7.9%`).
  - **32-core Ice Lake CPU (`n2-standard-64 --threads-per-core=1`, `us-east1-b`, standard):** no CPU backend code changed; across all 215 Parakeet arms, `PARAKEET_BLAS=0` warm geomean was `0.9977×` (`-0.23%`, median `+0.74%`, compile `80.20 → 81.81 s` `+2.01%`, first-call `79.35 → 80.62 s` `+1.60%`), and default warm median was `+2.61%` vs External `+2.07%` (non-contended shards flat within `1%`: `bio` `-0.9%`, `pandas` `+0.9%`; shard 0 saw transient multi-tenant host noise with External `+17.5%` on `nanogpt` and `+22.7%` on `torch_interop`), with default suite compile `82.82 → 83.61 s` (`+0.96%`) and first-call sum `77.88 → 78.88 s` (`+1.29%`).
  - **Estimated GCP benchmark cost:** `$3.90` combined (`$2.1886` for 3× `n2-standard-64` standard CPU shards in `us-east1-b` + `$1.7092` for 1× `a2-highgpu-1g` Flex-start A100 in `us-central1-a`, 0 retries). All temporary VMs and disks verified deleted.

## 1.55.15

- Added zero-cost declarative pass contracts, lightweight abstract-interpretation verification, static IR/AST audits, symbolic bounds/algebra verification, and a randomized differential fuzzer (`parakeet/transforms/contracts.py`, `parakeet/transforms/pipeline.py`, `parakeet/config.py`, `tools/self_check.py`): every SSA, IR, schedule, and lowering pass now declares an explicit `PassContract` (enabled with `config.verify_contracts = True` / `PARAKEET_VERIFY_CONTRACTS=1`, zero cost when disabled, active across the CI suite), catching signed-vs-shape lattice leaks, unguarded div/mod by zero, uninitialized buffer reads, dropped output writes, and effect/ordering violations, and fixed 20+ latent compiler soundness bugs across multi-root aliasing, fixed-width divmod, signed-zero CSE, mutable extents, tile zero-elision, coupled `IndexScatter` dead-code elimination, `Loops.unravel(0)`, side-effecting `par.imap`, EWM NaN propagation, and AD DAG expression bloat ([#710](https://github.com/iskandr/parakeet/pull/710), [#718](https://github.com/iskandr/parakeet/pull/718), [#721](https://github.com/iskandr/parakeet/pull/721), [#722](https://github.com/iskandr/parakeet/pull/722)).
- Eliminated elaboration restarts, `O(N²)` analysis invalidation, worker PCH header bloat, and inlined SVD/eigh compile bottlenecks (`parakeet/frontend/source.py`, `parakeet/frontend/elab.py`, `parakeet/frontend/arrays.py`, `parakeet/transforms/analysis.py`, `parakeet/transforms/outline.py`, `parakeet/transforms/map_distribution.py`, `parakeet/lib/linalg_lib.py`, `parakeet/backends/c.py`, `parakeet/backends/runtime_c.py`, `parakeet/backends/toolchain.py`, `parakeet/backends/cuda.py`, `parakeet/backends/metal.py`, `parakeet/transforms/private_storage.py`): added zero-restart static multi-use eager hints with fresh-producer absorption (preserving single-residual `cuBLASLt` GEMM epilogue fusion across residual blocks without restarts), `INF_COST` reshape materialization, `O(1)` incremental `IndexFacts` invalidation, unified header-trimmed GCC/Clang `PARAKEET_WORKER_UNIT` PCHs (shrinking serialized PCH size by ~614 KB), incremental on-demand `parakeet_gemm.o` and `parakeet_linalg.o` `-O3` support objects, lowered loop-free dispatch split-entry threshold (`8 KiB`), and outlined strided-buffer Jacobi `np.linalg.svd` / `np.linalg.eigh` cores with analytical JVP/VJP rules across CPU, CUDA, and Metal ([#685](https://github.com/iskandr/parakeet/pull/685), [#735](https://github.com/iskandr/parakeet/pull/735), [#745](https://github.com/iskandr/parakeet/pull/745)).
- Added holistic CPU and GPU data-parallel optimizations (`parakeet/transforms/lowering.py`, `parakeet/transforms/tiling.py`, `parakeet/transforms/normalize.py`, `parakeet/transforms/loop_lift.py`, `parakeet/transforms/memoize_gather.py`, `parakeet/transforms/fusion.py`, `parakeet/backends/c.py`, `parakeet/backends/runtime_c.py`, `parakeet/backends/cuda.py`, `parakeet/backends/cuda_rt.py`, `parakeet/backends/monoid_reduce_gpu.py`, `parakeet/backends/ptx.py`): parallel CPU SIMD GEMV dispatch (`M=1`/`N=1`), 1-D broadcast-reduction and unified N-D row-outer SIMD loop interchange, exact 1-exp online log-sum-exp (CPU & GPU), 2-pass segmented normalization, warp row pipelines with nested reductions, SIMD `select` math hoisting and `f64`/non-positive `expf` SIMD math, multi-target `IndexScatter` fusion (`ScatterUpdate.target`), general identity `Scatter -> Map` lowering, dead-output `IndexFilter -> Reduce`, GPU radix `argsort` dispatch fix and scan-based `Series.rank()`, zero-copy `CustomAD` residuals, `O(1)` GPU scalar reads, parallel CPU zero-allocation (`>= 2 MiB`), false-sharing-free CPU thread-pool wakes, fast CPU `float16` GEMM and `grouped_matmul`, `Vec`-append pre-sizing/DOALL lifting, dense bitmask/direct-map `GroupMap`, general `memoize_gather`, Bool SIMD, division-free chunking, `-fno-trapping-math`, multi-var stencil bounds elimination, ordered encoded matching (`#602`), and PTX `clz`/`ctz` ([#694](https://github.com/iskandr/parakeet/pull/694), [#695](https://github.com/iskandr/parakeet/pull/695), [#702](https://github.com/iskandr/parakeet/pull/702), [#704](https://github.com/iskandr/parakeet/pull/704), [#705](https://github.com/iskandr/parakeet/pull/705), [#707](https://github.com/iskandr/parakeet/pull/707), [#709](https://github.com/iskandr/parakeet/pull/709), [#719](https://github.com/iskandr/parakeet/pull/719), [#720](https://github.com/iskandr/parakeet/pull/720), [#723](https://github.com/iskandr/parakeet/pull/723), [#724](https://github.com/iskandr/parakeet/pull/724)).
- Expanded automatic differentiation and NumPy/SciPy/pandas coverage (`parakeet/ssa/autodiff.py`, `parakeet/ssa/frontend_ad.py`, `parakeet/lib/numpy_lib.py`, `parakeet/lib/linalg_lib.py`, `parakeet/lib/special_lib.py`, `parakeet/pandas.py`): added `np.linalg.slogdet`, full `np.histogram`, `np.median(axis=...)`, `np.nanmedian`, `np.nanprod`, `np.interp(..., period=...)`, `scipy.special.digamma` and `gamma`/`gammaln` AD, `np.convolve` AD, `par.map(par.scan)` AD, float-carry `break`/`continue` AD, N-D axis `par.scan` AD, higher-order `CustomAD`, dynamic-shape and view-strided tensor `Phi` AD in `ssa.If`, dependent-shape ragged/sparse reduction AD, nested-loop remat AD fixes, multi-field/NumPy `reduce`, pandas `rolling`/`ewm` kwargs, and closure default-arg cache key fixes ([#688](https://github.com/iskandr/parakeet/pull/688), [#692](https://github.com/iskandr/parakeet/pull/692), [#693](https://github.com/iskandr/parakeet/pull/693), [#699](https://github.com/iskandr/parakeet/pull/699), [#700](https://github.com/iskandr/parakeet/pull/700), [#701](https://github.com/iskandr/parakeet/pull/701)).
- Matched release benchmarks (`v1.55.14 → v1.55.15`, commit `444f8969`; strict 82-workload audit `0` failures, `0` parity gaps across default and `PARAKEET_BLAS=0`):
  - **32-core Ice Lake CPU (`n2-standard-64`, `us-east1-b`):** warm geomean across all 215 Parakeet arms improved **`-27.28%` (`1.375×` speedup)** and warm median improved **`-17.08%`** (`External: +0.26%`), while total suite compile dropped **`-5.40%` default (`87.54 → 82.82 s`, `-4.73 s`; first-call sum `83.17 → 77.88 s`, `-6.36%`)** and reached `80.20 s` under `PARAKEET_BLAS=0`. Headline warm wins (identical gains under `PARAKEET_BLAS=0`): `segmented_normalization.nested` `18.191 → 1.265 ms` (`-93.0%`, `14.38×`, `2` payback calls; `BLAS=0`: `1.318 ms`), `shape_reuse.rbf_256x3` (`parakeet-comp`) `0.885 → 0.098 ms` (`-88.9%`, `9.01×`, `75` payback; `BLAS=0`: `0.162 ms`), `diverse.sinkhorn_suite` `118.090 → 16.693 ms` (`-85.9%`, `7.07×`, `0` payback; `BLAS=0`: `16.982 ms`), `diverse.bilateral_suite` `par.parfor` `387.423 → 69.131 ms` (`-82.2%`, `5.60×`, `0` payback; comprehension `371.148 → 71.685 ms`, `-80.7%`, `0` payback), `index_networks.bottleneck` `0.212 → 0.041 ms` (`-80.6%`, `5.15×`, `168` payback), `dictionary_columns.packed` `0.435 → 0.097 ms` (`-77.7%`, `4.48×`, `45` payback), `labeled_arrays.datetime_blocks` `0.148 → 0.035 ms` (`-76.5%`, `4.25×`, `372` payback), `pandas.clean_rank_200k` `29.004 → 7.461 ms` (`-74.3%`, `3.89×`, compile `217 → 137 ms`, `0` payback), `pandas.index_alignment` `3.278 → 0.976 ms` (`-70.2%`, `3.36×`, `0` payback), `local_containers.postings` `3.707 → 1.161 ms` (`-68.7%`, `3.19×`, `117` payback), `atomistic_inputs.angular` `1.494 → 0.518 ms` (`-65.3%`, `2.88×`, `0` payback), `scientific.jacobi_2d_1024` `6.796 → 2.602 ms` (`-61.7%`, `2.61×`, `0` payback), `array.rbf` `89.815 → 50.145 ms` (`-44.2%`, `1.79×`, compile `-27.8%`, `0` payback), `ragged_inputs.grouped_products` `2.134 → 1.282 ms` (`-39.9%`, `1.66×`, `118` payback), `bio.tanimoto_256x8192` `1.050 → 0.637 ms` (`-39.4%`, `0` payback), `bio.kabsch_rmsd_2000x128` (`comprehension`) `0.428 → 0.331 ms` (`-22.6%`, compile `1,224 → 673 ms`, `-45.0%`, `0` payback), and `nanogpt` (`large` batched `394.64 → 296.70 ms`, `-24.8%`; `large` `nn_module` `390.54 → 299.45 ms`, `-23.3%`; `med` `nn_module` `96.88 → 56.16 ms`, `-42.0%`; `small` `nn_module` `19.98 → 8.58 ms`, `-57.1%`, beating `torch.compile` `8.93 ms` and `jax` `15.44 ms`; `nanogpt` stage compile `-6.4%`, `17.64 → 16.51 s`). Stage compile reductions led by `atomistic_inputs` (`-35.6%`), `torch_interop` (`-31.9%`), `index_networks` (`-25.1%`), `bio` (`-9.5%`), `shape_reuse` (`-8.7%`), and `nanogpt` (`-6.4%`). Note: single-threaded `bio.fastq_kmers_10k (rolling loop, 1T)` rose `39.2 → 58.6 ms` from vertical fusion doubling indirect gathers on a 10 MB k-mer table (while parallel GPU `fastq_kmers` sped up `5.99×`), and shard-1 external drift (`labeled_arrays` `+62%`, `trees` `+20%`) accounts for unrelated shard-1 variance.
  - **NVIDIA A100 (`a2-highgpu-1g`, Flex-start):** warm geomean across all 161 Parakeet arms improved **`-7.77%` (`1.084×` speedup)** with warm median `+0.08%` (`External: +0.07%`). Headline warm wins (matched under `PARAKEET_BLAS=0`): `pandas.clean_rank_200k` (`parakeet.pandas`) `39.280 → 2.725 ms` (`-93.1%`, `14.42×`, `0` payback; `BLAS=0`: `2.715 ms`; direct `pd.Series` `56.102 → 20.195 ms`, `-64.0%`, `0` payback), `diverse.sinkhorn_suite_gpu` online `424.241 → 50.698 ms` (`-88.0%`, `8.37×`, `0` payback; `BLAS=0`: `42.024 ms`) and precomputed `6.615 → 3.435 ms` (`-48.1%`, `32` payback), `bio.fastq_kmers_10k` (`rolling parfor`) `12.402 → 2.070 ms` (`-83.3%`, `5.99×`, `77` payback; `BLAS=0`: `2.055 ms`; FASTQ text `20.886 → 8.454 ms`, `-59.5%`, `0` payback), `pandas.join_topk_200k` `10.945 → 3.530 ms` (`-67.7%`, `3.10×`, `3` payback; `BLAS=0`: `3.507 ms`), `labeled_arrays.datetime_blocks` `0.194 → 0.105 ms` (`-45.9%`, `1.85×`, `207` payback), `segmented_normalization.nested` `1.005 → 0.608 ms` (`-39.5%`, `1.65×`, `0` payback), `pandas.groupby_500k` `0.721 → 0.460 ms` (`-36.2%`, `0` payback), `pandas.merge_asof_200k` `0.506 → 0.333 ms` (`-34.2%`, `0` payback), `pandas.index_alignment` `5.077 → 3.385 ms` (`-33.3%`, `18` payback), `local_containers.postings` `8.138 → 5.500 ms` (`-32.4%`, `464` payback), `diverse.lorenz_suite_gpu` `6.576 → 5.221 ms` (`-20.6%`, `3` payback), and `nanogpt` (`med` batched FP32 `12.607 → 11.552 ms`, `-8.4%`; `large` batched TF32 `16.054 ms` with all `111/111` `cuBLASLt` GEMMs preserved; `nanogpt` stage compile dropped `-1.2%` `59.88 → 59.18 s`, e.g., `small_batched_tf32` `-336 ms`). Total A100 suite compile changed `+2.16%` default (`150.99 → 154.25 s`, `+3.26 s`; first-call sum `+3.80%`, `106.84 → 110.91 s`; `BLAS=0`: `124.59 s`), driven by the GPU radix `argsort` dispatch fix (`fastq_kmers` `+0.80 s`, `77` payback; `postings` `+0.68 s`, `464` payback), online-LSE (`sinkhorn` `+0.38 s`, `0` payback), and the `#718` pandas EWM NaN-propagation soundness fix (`pandas` `+1.20 s`, `ewm_expanding_500k` `2.537 → 3.077 ms`).
  - **Estimated GCP benchmark cost:** `$3.78` on the final release commit `444f8969` (`$2.09` 3× `n2-standard-64` CPU + `$1.69` `a2-highgpu-1g` Flex-start A100); `$8.20` combined including the pre-fix attempt (`$4.42` on `ce69a442`) that surfaced and verified the `#745` `cuBLASLt` residual-fusion fix. All temporary VMs and disks verified deleted.

## 1.55.14

- Eliminated non-GEMM PCH/pool static helper bloat and upgraded C toolchain caching & parallel CPU worker compilation (`parakeet/backends/runtime_c.py`, `parakeet/backends/toolchain.py`, `parakeet/backends/c.py`): moved all 21 `PARAKEET_OUTLINE` runtime helpers (`parakeet_alloc`, `parakeet_alloc_dev_slot`, `parakeet_alloc_dev_heap`, `parakeet_alloc_dev_out`, `parakeet_drop`, `parakeet_release`, `parakeet_dev_release`, `parakeet_release_n`, `parakeet_dev_release_n`, `parakeet_parallel_for`, etc.) to `PARAKEET_SUPPORT_FN` prototypes in `PARAKEET_WORKER_UNIT` PCH and compiled them once at `-O3 -march=native` in `parakeet_pool.o` / `parakeet_gemm.o`, excluded the 400-line dense/register-blocked AVX micro-GEMM section from non-GEMM PCH headers and `parakeet_pool.o` (eliminating GCC `-O0` dead-static-function codegen across GPU and non-GEMM CPU modules), cached compiler capability probing across optimization-level/flag switches (`_probe_compiler`), unified loop-free CPU and GPU wrappers onto a shared `-O0` PCH, added cost- and cache-aware CPU split selection (`has_cached_worker`), and batched `>= 12` small (`< 6 KiB`) cache-missed CPU workers into multi-worker translation units (`parakeet_wb_*.o`) while keeping heavy workers individually cached in LPT order ([#684](https://github.com/iskandr/parakeet/pull/684)).
- Added lazy CUDA WMMA kernel source emission (`parakeet/backends/device.py`, `parakeet/backends/tiled_gpu.py`, `parakeet/backends/cuda.py`): added a `_LazySource` descriptor on `@dataclass(eq=False) class KernelPlan` (preserving `dataclasses.replace` compatibility), constructed primary CUDA WMMA metadata (`tiled_info`, `split_k`, `dense_gemm`, `variants`) directly from IR without generating CUDA C++ strings unless a fallback kernel is actually compiled, preserved laziness through `_apply_cuda_restrict`, and skipped `p.source` materialization in `CuPyDriver.compile_module(defer_cublas=True)` when `not p.has_source`.
- Eliminated redundant IR analyses and hot AST walks across middle-end passes and outlining (`parakeet/transforms/outline.py`, `parakeet/transforms/simplify.py`, `parakeet/transforms/schedule.py`, `parakeet/transforms/lowering.py`, `parakeet/transforms/pipeline.py`, `parakeet/transforms/scalar_finalization.py`, `parakeet/transforms/tiling.py`, `parakeet/transforms/shared_factors.py`, `parakeet/transforms/analysis.py`, `parakeet/syntax/clone.py`, `parakeet/ssa/ir.py`): replaced `K×` full `IndexFacts.from_function` rebuilds in `_optimize_subfunction_params` with a single incremental `O(N)` pass, added `O(1)` `last_non_incref` tracking and cross-round read/write cache persistence in outlining, reused the active `AnalysisContext` inside `schedule_ops`, `elide_dead_zero_allocs`, and `lowering.lower` without changing public pass signatures, added candidate fast-skips in `elide_dead_zero_allocs`, `attach_mask_tile_cls`, `sink_gpu_scalar_loads`, `sink_deferred_host_reads`, `tile_projected_reductions`, and `_fuse_summed_contractions`, and switched `BufferInfo.note_expr`, `subst_expr`, and `subst_ssa_expr` to exact-type dispatch.
- Compacted CUDA and host C codegen (`parakeet/backends/c.py`, `parakeet/backends/runtime_c.py`): omitted unused local `<buf>_d` pointers for device-only buffers (`_compute_need_data_ptr`), unified device/host fallback allocation helpers (`parakeet_alloc_dev_slot`, `parakeet_alloc_dev_heap`), collapsed `parakeet_dev_forget` + `parakeet_release` into `parakeet_dev_release`, and batched `>= 6` consecutive releases via `parakeet_release_n` / `parakeet_dev_release_n` (shrinking CUDA `nanogpt.large` host C from `564 KB` to `370 KB`).
- Matched release benchmarks (`v1.55.13 → v1.55.14`, commit `6f0035ca`; strict 82-workload audit `0` failures, `0` parity gaps across default and `PARAKEET_BLAS=0`):
  - **A100 (`a2-highgpu-1g`, Flex-start):** total suite compile dropped **`-10.02%` default (`167.81 → 150.99 s`, `-16.82 s`)** and **`-16.32%` `PARAKEET_BLAS=0` (`139.20 → 116.47 s`, `-22.72 s`)** (cumulative `-33.4%` default and `-28.7%` `BLAS=0` since `v1.55.11`), improving every major stage simultaneously under both modes: `nanogpt` (`-7.7%` default `64.85 → 59.88 s`, e.g., `med_nn_module_fp32` `5,423 → 4,288 ms` `-20.9%`, `large_nn_module_fp32` `6,054 → 5,198 ms` `-14.1%`, `large_batched_fp32` `5,906 → 5,104 ms` `-13.6%`; `BLAS=0` `-5.4%` `60.41 → 57.16 s`), `pandas` (`-26.8%` default `16.87 → 12.35 s` / `-34.9%` `BLAS=0` `13.94 → 9.08 s`; `multikey_groupby_500k` `-34.0%` to `-41.1%`, `index_alignment` `-30.6%` / `-34.1%`), `bio` (`-10.5%` default `22.57 → 20.21 s` / `-48.8%` `BLAS=0` `19.08 → 9.76 s`; `kabsch_rmsd` `BLAS=0` `-67.6%` to `-77.8%`), `array` (`-8.4%` / `-24.6%`), `scientific` (`-11.9%` / `-21.4%`), `diverse` (`-11.0%` / `-12.3%`), `trees` (`-8.3%` / `-17.2%`), `atomistic_inputs` (`-8.9%` / `-11.2%`), and `index_networks` (`-9.9%` / `-10.0%`). Overall A100 median warm delta across all 161 arms was `-0.07%` default (`External: -0.07%`) and `+0.10%` `BLAS=0` (`External: -0.21%`) with `0` payback calls.
  - **32-core Ice Lake CPU (`n2-standard-64`, `us-east1-b`):** total suite compile dropped **`-8.23%` default (`90.84 → 83.37 s`, `-7.47 s`)** and **`-7.55%` `PARAKEET_BLAS=0` (`84.72 → 78.32 s`, `-6.39 s`)** (cumulative `-43.3%` default and `-48.9%` `BLAS=0` since `v1.55.11`), improving `bio` (`-12.4%` default `18.84 → 16.50 s` / `-10.8%` `BLAS=0` `17.63 → 15.73 s`; `ramachandran` `-33.7%` compile, `-33.4%` warm), `nanogpt` (`-7.4%` default `19.05 → 17.64 s` / `-5.6%` `BLAS=0` `19.31 → 18.22 s`; `large_nn_module_fp32` `4,096 → 3,319 ms` `-19.0%`, warm `-2.4%` default / `-7.0%` `BLAS=0`), `pandas` (`-10.2%` / `-10.6%`), `array` (`-11.9%` / `-8.5%`; `cce` `-74.8%`), `shape_reuse` (`-20.5%` / `-16.4%`; `cce` `-74.9%`), `scientific` (`-11.7%` / `-13.9%`), `diverse` (`-7.9%` / `-7.9%`; `dtw` `-65.1%`), and `index_networks` (`-1.7%` / `-12.4%`; `projections` `-70.6%` `BLAS=0`). Overall CPU median warm delta across all 205 arms was `-4.72%` default (`External: -1.80%`) and `-3.04%` `BLAS=0` (`External: -3.70%`) with `0` payback calls; isolated shard-0 GEMM variance on `index_networks.projections` (`5.94 → 7.85 ms` default, `15.23 → 17.70 ms` `BLAS=0`) verified flat (`3.294 vs 3.301 ms`, `0.2%`) in matched same-machine repeats.

## 1.55.13

- Eliminated duplicate SVD code generation and tiny-axis CPU tiling/pairwise bloat (`parakeet/lib/linalg_lib.py`, `parakeet/transforms/tiling.py`, `parakeet/transforms/monoid_tile.py`, `parakeet/transforms/fusion.py`): rewrote `_svd_2d` (and batched 3-D `svd`) to normalize `m < n` into a single `_svd_tall_inplace` call with loop-invariant `wm`/`wn` extents (halving generated SVD kernels on CPU and CUDA without introducing dynamic workspace reductions), skipped dead CPU `IndexTile` and nested `score_tile` pairwise wrappers on statically small contractions (`m_hi < UNROLL_I`, `n_hi < UNROLL_J`, or nested `m_hi * n_hi <= 64` / `ref_hi <= 8`, committing the exact contributing dimension guards), and fixed a multi-store buffer-dropping scope bug in `_commit_row_stores` (`binfo.store_counts.get(uid, 0) == 1`).
- Expanded repeated-block outlining and sped up outlining analysis (`parakeet/transforms/outline.py`): added `_sink_exported_increfs` to sink provably unreleased exported-result `Incref` statements to the tail of `fn.body` so interleaved `par.tree_map` leaf updates (such as AdamW parameter updates) outline across layers without changing refcount semantics, added a second-stage high-frequency short-block outlining pass (`min_len=2, anchor=2, min_occ=6`) guarded strictly to non-fusion-severing leaf outputs, and memoized `_stmt_read_bufs` / `_stmt_written_bufs` per outlining round.
- Added runtime shape-hint variant prediction, parallel winning-variant precompilation, and LPT heavy-kernel isolation for CUDA (`parakeet/backends/cuda.py`, `parakeet/backends/cuda_rt.py`): added `_resolve_spec_shape_hints` and `_predict_winning_variant` (matching `parakeet_select_tiled_variant`), precompiled only the single predicted winning tile variant in parallel inside `CuPyDriver.compile_module` for non-`cuBLASLt` multi-variant plans while keeping `cuBLASLt` plans and unchosen variants deferred, isolated heavy (`>= 10 KiB`) kernels into dedicated single-kernel chunks scheduled largest-first (LPT) with unified CUBIN cache keys alongside batched light chunks, and made CUDA Graph capture retryable (`gplan->ready = 0`) if a dynamic shape later triggers lazy variant compilation (`-10`).
- Reduced compiler cyclic garbage by lifting the top six recursive nested compiler closures (`combiner_canonical_key`, `_combiner_struct_key`, `_dce_stmt_list`, `_hoist_for_range`, `defined_vars`, `owned_vars`) to module-level/iterative helpers (`parakeet/transforms/algebraic_properties.py`, `parakeet/transforms/fusion.py`, `parakeet/transforms/index_simplify.py`, `parakeet/transforms/licm.py`, `parakeet/backends/cfamily.py`), cutting unreachable cyclic compiler objects by ~44% ([#599](https://github.com/iskandr/parakeet/issues/599)).
- Matched release benchmarks (`v1.55.12 → v1.55.13`, commit `28b66651`; strict 82-workload audit `0` failures, `0` parity gaps across default and `PARAKEET_BLAS=0`):
  - **A100 (`a2-highgpu-1g`, Flex-start):** total suite compile dropped **`-8.88%` default (`184.16 → 167.81 s`, `-16.35 s`)** and **`-14.73%` `PARAKEET_BLAS=0` (`163.25 → 139.20 s`, `-24.05 s`)** (cumulative `-26.0%` default and `-19.5%` `BLAS=0` since `v1.55.11`), led under default by `array` (`-25.8%`, `19.63 → 14.56 s`; `causal` `parakeet-numpy` `4,200 → 2,226 ms`, `-47.0%`, warm `-0.4%`; `causal` `parakeet-par` `4,086 → 2,257 ms`, `-44.8%`; `rbf` `parakeet-numpy` `1,741 → 928 ms`, `-46.7%`), `bio` (`-16.8%`, `27.13 → 22.57 s`; `kabsch_rmsd_2000x128` `-26.9%` to `-37.1%`, e.g., Biotite `4,760 → 2,994 ms`), `atomistic_inputs` (`-10.8%`), `diverse` (`-8.4%`), `torch_interop` (`-8.0%`), and `nanogpt` (`-5.5%`, `68.59 → 64.85 s`; `med_batched_fp32` compile `7,105 → 5,719 ms`, `-19.5%`, warm `12.55 → 11.71 ms`, `-6.6%`). Under `PARAKEET_BLAS=0`, `nanogpt` compile dropped **`-32.6%` (`89.68 → 60.41 s`, `-29.27 s`; first call `93.25 → 64.30 s`)**, led by `med_batched_tf32` (`10,050 → 4,294 ms`, `-57.3%`), `small_batched_tf32` (`8,821 → 4,013 ms`, `-54.5%`), `large_batched_tf32` (`10,709 → 5,326 ms`, `-50.3%`), and `torch_interop.native_nanogpt` (`2,172 → 783 ms`, `-63.9%`; first call `12.86 → 8.13 s`, `-36.8%`). Overall A100 median warm delta across all 161 arms was `+0.26%` default (`External: +0.11%`) and `+0.36%` `BLAS=0` (`External: +0.45%`); all targeted workloads improved compile/first-call with `0` payback calls.
  - **32-core Ice Lake CPU (`n2-standard-64`, `us-east1-b`):** total suite compile dropped **`-5.79%` default (`96.43 → 90.84 s`, `-5.58 s`)** and **`-8.13%` `PARAKEET_BLAS=0` (`92.22 → 84.72 s`, `-7.50 s`)** (cumulative `-38.2%` default and `-44.7%` `BLAS=0` since `v1.55.11`), led by `bio` (`-13.6%` default / `-23.2%` `BLAS=0`; `kabsch_rmsd_2000x128` `par.map` compile `3,468 → 1,353 ms`, `-61.0%`, warm `0.52 → 0.45 ms`, `-12.3%`, `BLAS=0` compile `-61.3%` and warm `0.58 → 0.38 ms`, `-34.1%`; `comprehension` compile `-42.1%` and warm `0.65 → 0.43 ms`, `-33.1%`; Biotite compile `-43.0%` and warm `-9.3%`) and `nanogpt` (`-10.1%` default `21.18 → 19.05 s`, `-9.3%` `BLAS=0` `21.29 → 19.31 s`; `large_batched_fp32` compile `-10.8%` and warm `419.74 → 398.71 ms`, `-5.0%`). Overall CPU median warm delta across all 205 arms was `-0.06%` default (`External: -0.58%`) and `-0.46%` `BLAS=0` (`External: -0.27%`); shard-0 `nanogpt.small` saw cross-VM host drift (`+17.1%`–`+18.7%` alongside PyTorch eager `+23.0%` and `torch.compile` `+27.4%` on the same VM, with same-machine local A/B flat within `1%`).

## 1.55.12

- Accelerated CUDA kernel emission and NVRTC/NVCC compilation (`parakeet/backends/cuda.py`, `parakeet/backends/cuda_rt.py`, `parakeet/backends/tiled_gpu.py`): added transitive feature-gated CUDA prelude trimming (`_trim_cuda_prelude`, expanding `##` token-pasted helper macros and replacing `parakeet_ctz_u64` in `parakeet_cuda_floordiv` with native `__ffsll` so typical kernels parse `~3–5 KB` instead of `~30 KB`, with untrimmed NVRTC safety fallback), generalized alpha-canonicalization, `__restrict__`, and parallel NVRTC chunk batching for `PARAKEET_LAUNCH_BOUNDS` / `__launch_bounds__` kernels, generated non-primary WMMA variant sources lazily (`_cuda_wmma_variant_meta`), and deferred eager compilation of `cuBLASLt`-eligible dense GEMM plans and multi-variant WMMA plans to on-demand runtime hook `-10` (compiling only the single runtime-selected winning variant with CUBIN disk caching) ([#600](https://github.com/iskandr/parakeet/issues/600)).
- Accelerated CUDA host compilation while preserving `-O3` for host-executed loops (`parakeet/backends/c.py`, `parakeet/backends/device.py`, `parakeet/backends/cuda_rt.py`, `parakeet/backends/cuda.py`): omitted dead eager `parakeet_body_*` CPU fallback bodies for GPU-eligible loops from CUDA host C modules (halving large host C modules such as `nanogpt.large` from `1,378 KB` to `717 KB`) and added on-demand `-O3` fallback compilation via control hook `-9` only if CPU fallback actually runs, while preserving full host `-O3` optimization whenever a CUDA module contains real host CPU loops (`has_host_loops`) ([#601](https://github.com/iskandr/parakeet/issues/601)).
- Accelerated multi-core CPU compilation via parallel alpha-canonical worker caching and precompiled `-O3` runtime support (`parakeet/backends/c.py`, `parakeet/backends/toolchain.py`, `parakeet/backends/runtime_c.py`, `parakeet/transforms/tiling.py`): split multi-worker CPU modules into a cold orchestration unit (`-O0`/`-O1` when loop-free, `-O3` when host loops exist) plus alpha-canonical, content-addressed per-worker `.o` objects compiled in parallel at full `-O3 -march=native` and reused across shapes and depths, emitted split-K column-reduction merges as single-chunk `-O3` `ParLoop` workers so entry functions remain loop-free, unified PCH support for single-unit and GEMM modules, and moved `parakeet_argsort` (plus its four parallel radix workers), `parakeet_mat_all_finite`, `parakeet_micro_gemm_acc`, and `parakeet_gemm_acc` into the precompiled `-O3 -march=native` hidden-symbol support objects (`pool.o` / `gemm.o`) ([#601](https://github.com/iskandr/parakeet/issues/601)).
- Enabled reverse-mode (`par.grad`, `par.value_and_grad`) and forward-mode (`par.jvp`) differentiation through pure-integer `for ... range` loops with `break` and `continue` (`parakeet/frontend/ssa_emit.py`) by generalizing `_desugar_while_breaks` (covering nested `If`, `Break`, and `Continue`, also lifting mid-loop `while ... break` cleanly to pure Value-SSA) and desugaring zero-float-carry `ForRange` loops with jumps into pure Value-SSA `ssa.While` while continuing to raise `UnsupportedError` on `break`/`continue` over differentiated floating-point state ([#680](https://github.com/iskandr/parakeet/issues/680)).
- Matched release benchmarks (`v1.55.11 → v1.55.12`, commit `1cbf56aa`; strict 82-workload audit `0` failures, `0` parity gaps across default and `PARAKEET_BLAS=0`):
  - **32-core Ice Lake CPU (`n2-standard-64`, `us-east1-b`):** total suite compile dropped **`-34.45%` default (`147.10 → 96.43 s`, `-50.67 s`)** and **`-39.84%` `PARAKEET_BLAS=0` (`153.28 → 92.22 s`, `-61.06 s`)**, led by `nanogpt` (`-66.9%` default `63.96 → 21.18 s`, e.g., `nanogpt.large` `nn_module_fp32` compile `15,004 → 4,173 ms`, `-72.2%`, first call `15.51 → 4.71 s`, `-69.6%`, warm `422.26 → 405.45 ms`, `-4.0%`, beating PyTorch eager `428.67 ms` and JAX `514.28 ms`; `BLAS=0`: compile `15,623 → 4,130 ms`, `-73.6%`, first call `18.01 → 6.53 s`, `-63.8%`, warm `-2.3%`), `shape_reuse` (`-44.2%`), `pandas` (`-30.5%`, e.g., `clean_rank_200k` compile `625 → 200 ms`, `-68.0%`, first call `0.66 → 0.25 s`, `-62.6%`), `array` (`-25.2%`), and `bio` (`-10.8%`). Overall CPU median warm delta across all 205 arms was `+0.33%` default (`External: +0.60%`) and `+0.07%` `BLAS=0` (`External: -0.31%`); `diverse.logreg_suite` saw `+28.5%` to `+32.3%` on shard 2 alongside JAX `+26.9%` and NumPy `+17.3%` with identical generated worker code.
  - **A100 (`a2-highgpu-1g`, Flex-start):** total suite compile dropped **`-18.76%` default (`226.69 → 184.16 s`, `-42.52 s`)** and **`-0.05%` `PARAKEET_BLAS=0` (`163.32 → 163.25 s`)**, led by `torch_interop` (`-71.2%` default `13.95 → 4.02 s`; `native_nanogpt` compile `2,391 → 999 ms`, `-58.2%`, first call `10.62 → 6.88 s`, `-35.2%`), `nanogpt` (`-24.3%` default `90.64 → 68.59 s`; `small_batched_tf32` compile `9,918 → 4,787 ms`, `-51.7%`, first call `10.11 → 4.98 s`, `-50.7%`; `large_batched_tf32` warm `16.55 → 15.57 ms`, `-5.9%`), `index_networks` (`-34.5%`), `wavefront_stencils` (`-24.2%` compile, `-13.2%` warm), `pandas` (`-18.9%` default / `-14.7%` `BLAS=0`; `clean_rank_200k` `-41.0%`/`-55.1%` compile and `-2.1%`/`-3.2%` warm), and `bio` (`-16.7%` default / `-31.3%` `BLAS=0`). Under `#601` host-loop `-O3` preservation on CUDA, `local_containers.postings` improved **`-30.5%` warm (`11.97 → 8.32 ms`, `131` payback calls; `BLAS=0`: `-33.5%`, `124` payback calls)** and `trees.balanced` improved **`-6.1%` / `-5.4%` warm (`672.37 → 631.69 ms`, `13`–`27` payback calls)**. Overall A100 median warm delta across all 161 arms was `+0.13%` default (`External: +0.34%`) and `+0.02%` `BLAS=0` (`External: +0.11%`); under `PARAKEET_BLAS=0`, `nanogpt.large` TF32 compiled newly selected large WMMA tiles serially on demand (`4,737 → 10,709 ms`), offsetting the `-10.8 s` `BLAS=0` compile reductions across `bio`, `pandas`, `array`, and `diverse` (tracked for parallel winning-variant precompilation in the next release).

## 1.55.11

- Fixed CUDA native dispatch falling back to Python/CuPy (`reason=3`) and re-uploading resident device buffers whenever a compiled function receives overlapping read-only buffers such as `f(x, x)` or `similarity(w, w[0])` (`parakeet/backends/cuda_rt.py`, `parakeet/backends/device.py`, `parakeet/backends/cuda.py`): keyed `parakeet_tbl` and pinned lookup tables by `(host_addr, nbytes)`, allowed overlapping read-only buffer pairs (`!buf_written[i] && !buf_written[j]`) in `parakeet_cu_dispatch`, deduplicated identical unpinned read-only operands into a single host-to-device upload, and preserved safe fallback for written or partial-size unpinned overlaps ([#679](https://github.com/iskandr/parakeet/issues/679)).
- Added a pure-C GIL-free DLPack exporter and consolidated native CUDA call lifecycle (`parakeet/backends/cuda_rt.py`, `parakeet/backends/device.py`, `parakeet/backends/cuda.py`, `parakeet/torch.py`): introduced refcounted `parakeet_cblock` device ownership (`parakeet_cu_make_dlpack`, native `kDLBfloat = 4` `bfloat16` support, zero CuPy round-trips on `to_torch` / `__dlpack__`), consolidated `parakeet_cu_begin_call_fast` and `parakeet_cu_end_call_fast` (replacing 10–11 per-call ctypes crossings with 2), read active `torch_stream()` pointers without importing `parakeet.torch` or calling CuPy, and lowered auto-probe graph thresholds (`10 µs` / `2 µs`) for short dynamic-pointer call graphs ([#646](https://github.com/iskandr/parakeet/issues/646), [#660](https://github.com/iskandr/parakeet/issues/660)).
- Improved multi-SM GPU saturation and 2-D periodic neighbor-list construction (`parakeet/backends/monoid_reduce_gpu.py`, `parakeet/transforms/tiling.py`, `parakeet/atomistic.py`): scaled 2-D row-scatter stripes and dynamic `ColumnReducePlan` partitions from `32` to `64` on `sm_count >= 64` GPUs, and parallelized `periodic_neighbors` across 2-D `(N, n_blocks)` chunks with an empty-tile skip in the fill pass (`if cnt > 0`) and zero intermediate `tile_starts` array while preserving exact `(i, j, a, b, c)` CSR ordering ([#646](https://github.com/iskandr/parakeet/issues/646), [#660](https://github.com/iskandr/parakeet/issues/660)).
- Improved CPU reduction interchange and scatter privatization sizing (`parakeet/transforms/tiling.py`, `parakeet/transforms/lowering.py`): generalized `should_interchange` to interchange non-contraction reductions whose distinct unit-stride map-axis strided-reduction loads strictly outnumber unit-stride reduction loads (unlocking contiguous inner-axis sweeps in `labeled_arrays.tendency`), and raised `PRIVATIZE_MIN_OPS_PER_BIN` from `1` to `4` ([#660](https://github.com/iskandr/parakeet/issues/660)).
- Matched release benchmarks (`v1.55.10 → v1.55.11`, commit `23ba50ae`; strict 82-workload audit `0` failures, `0` parity gaps across default and `PARAKEET_BLAS=0`):
  - **A100 (`a2-highgpu-1g`, Flex-start):** `atomistic_inputs.resident` `0.355 → 0.103 ms` (`-71.0%`, `3.45×`, `0` payback calls; `BLAS=0`: `0.348 → 0.103 ms`, `-70.4%`, `18` payback; ties JAX `0.100 ms` and beats RDKit `0.141 ms`), `pandas.join_topk_200k` (`parakeet.pandas`) `33.821 → 10.661 ms` (`-68.5%`, `3.17×`, `0` payback; `1.72×` faster than cuDF `18.336 ms`; direct `pd.DataFrame` `50.911 → 20.321 ms`, `-60.1%`, `0` payback; `BLAS=0`: `-68.1%` / `-60.8%`), `atomistic_inputs.neighbors` `4.292 → 2.437 ms` (`-43.2%`, `1.76×`, `101` payback; `2.93×` faster than JAX `7.147 ms`; `BLAS=0`: `4.106 → 2.429 ms`, `-40.8%`, `89` payback), `index_networks.projected_moments` `0.207 → 0.163 ms` (`-21.5%` NVRTC, `-17.8%` PTX, `0` payback; `BLAS=0`: `-22.5%` / `-20.8%`), and `torch_interop.indexed_vjp` `1.844 → 1.606 ms` (`-12.9%`, `0` payback; `BLAS=0`: `-9.7%`). Overall A100 median delta across all 161 arms was `-0.00%` default (`External: -0.18%`) and `-0.03%` `BLAS=0`, with A100 suite compile **down `-1.46%` default (`230.04 → 226.69 s`) and `-5.60%` `BLAS=0` (`173.00 → 163.32 s`)**.
  - **32-core Ice Lake CPU (`n2-standard-64`, `us-east1-b`):** `labeled_arrays.tendency` resident `5.612 → 1.214 ms` (`-78.4%`, `4.62×`, `0` payback; `2.3×` faster than Numba `2.791 ms`, `7.4×` faster than `torch.compile` `8.985 ms`, `31.1×` faster than JAX `37.723 ms`, `59.0×` faster than xarray/NumPy `71.603 ms`; native xarray `6.008 → 1.537 ms`, `-74.4%`, `0` payback; `BLAS=0`: `-78.0%` / `-73.2%`), `atomistic_inputs.neighbors` `1.209 → 1.093 ms` (`-9.6%` default; `-1.1%` `BLAS=0`), and `torch_interop.indexed_vjp` `3.524 → 3.374 ms` (`-4.2%`, `0` payback; `BLAS=0`: `-3.5%`). CPU suite compile was flat (`+0.43%` default, `146.47 → 147.10 s`; `+0.71%` `BLAS=0`, `152.21 → 153.28 s`), with cross-VM host drift (`+3.57%` external median across shards, `+7.28%` on shard 1) accounting for unrelated small variations.

## 1.55.10

- Fixed silent miscompilation on mixed signed/unsigned integer comparisons (`parakeet/prims.py`, `parakeet/frontend/elab.py`): replaced direct integer comparison lowering with branchless sign-guarded comparisons across CPU, CUDA, Direct PTX, and Metal so `(uint64, int{8,16,32,64})` and weak-`int` vs strong-integer comparisons (e.g., `uint8 < -1`, `uint8 < 300`, `int8 < 200`, `uint64 == -1`) evaluate with exact mathematical semantics while preserving narrow byte-width SIMD comparisons for in-range constants ([#676](https://github.com/iskandr/parakeet/issues/676)).
- Added analytical reverse-mode (`par.grad`, `par.value_and_grad`) and forward-mode (`par.jvp`) differentiation through `np.linalg.qr` (`parakeet/lib/linalg_lib.py`) covering `m >= n` (`mode="reduced"` and `mode="complete"`, including the orthogonal-projection nullspace term), `m < n`, `float32`/`float64`, and parallel batched 3-D inputs. Also fixed three latent compiler bugs surfaced during verification: `IndexTile` register-jamming reduction-extent materialization (`parakeet/transforms/lowering.py`), dynamic output-dimension and auto-exported residual binding in `trace_custom_jvp_call` / `_ssa_jvp_rule` (`parakeet/ssa/frontend_ad.py`), and structured `ForRange` lowering in `_tuple_map` for tuple-returning `par.map` over `CustomAD` (`parakeet/lib/core.py`) ([#674](https://github.com/iskandr/parakeet/issues/674)).
- Fixed mutated list comprehensions (`xs = [i for i in range(n)]; xs.append(...)`) (`parakeet/frontend/elab.py`) by routing mutated comprehensions through growable `VecVal` backing buffers with automatic element-type widening on restart, including filtered comprehensions ([#675](https://github.com/iskandr/parakeet/issues/675)).
- Expanded idiomatic Python and NumPy coverage (`parakeet/frontend/elab.py`, `parakeet/lib/builtins_lib.py`, `parakeet/lib/numpy_lib.py`, `parakeet/lib/pure.py`): starred unpacking (`a, *mid, b = seq`, including nested targets across tuples, lists, arrays, ranges, and vecs), Python-stable `sorted(xs, key=fn, reverse=...)`, `min`/`max(*args, key=fn, default=...)`, 3-argument modular `pow(a, b, mod)` (overflow-safe 62-bit arithmetic with negative-exponent extended GCD and negative moduli), `np.roll`, `np.pad` (`constant`/`edge`/`reflect`/`symmetric`/`wrap`), `np.take` (`raise`/`wrap`/`clip`), `np.digitize` (increasing and decreasing bins), `np.quantile`, `np.percentile` (differentiable via `sort` AD), `np.convolve` (`full`/`same`/`valid`), NaN-aware reductions (`np.nansum`, `np.nanmean`, `np.nanmin`, `np.nanmax`, `np.nanvar`, `np.nanstd`), `np.split`/`np.array_split`/`np.hsplit`/`np.vsplit`, `np.interp` (differentiable), `np.isin`, `np.select`, `np.meshgrid`, and `np.logspace` ([#664](https://github.com/iskandr/parakeet/issues/664), [#672](https://github.com/iskandr/parakeet/issues/672)).
- Matched release benchmarks (`v1.55.9 → v1.55.10`, commit `40c28b4e`, frontend/AD/language release with zero backend runtime changes; strict 82-workload audit `0` failures, `0` parity gaps): A100 (`a2-highgpu-1g`, Flex-start) recorded median warm delta `-0.28%` default and `-0.28%` `PARAKEET_BLAS=0` across all 161 arms (individual arms within normal A100 SM boost-clock jitter, e.g., `array.nn parakeet-numpy` `+18.0%` default vs `-13.6%` `BLAS=0` on identical kernels), with A100 suite compile `-0.32%` default (`-0.74 s`) and `+4.94%` `BLAS=0` (`+8.14 s`, driven entirely by `+9.56 s` cold-cache variance across the 3 `bio.kabsch_rmsd_2000x128` arms; the other 158 arms were `-1.42 s`, `-0.89%`). Matched 32-core Ice Lake CPU (`n2-standard-64`, `us-east1-b`) recorded median warm delta `-2.94%` default (`88` arms `<-5%`) and `-2.72%` `BLAS=0` (`82` arms `<-5%`) across all 205 arms, with CPU suite compile `-0.87%` default (`-1.29 s`) and `-1.78%` `BLAS=0` (`-2.75 s`).

## 1.55.9

- Fixed conditional and view array alias mutation soundness in direct SSA lowering (`parakeet/frontend/ssa_emit.py`): added `O(N)` buffer mutation and last-observation analysis (`_analyze_buf_mutation_and_obs`), `O(1)` aliased-origin tracking (`_DirectBufState.origins`), view-target mutation bailouts, partial-initialization `if`-branch bailouts (`if_partial_buf_init`), loop-end origin checks preserving pure SSA on ping-pong buffer swaps, and bidirectional `legacy_buf_aliases` synchronization across legacy fallback statements ([#670](https://github.com/iskandr/parakeet/issues/670)).
- Fixed reverse-mode (`par.grad`, `par.value_and_grad`) and forward-mode (`par.jvp`) differentiation through `np.searchsorted` (`parakeet/ssa/autodiff.py`, `parakeet/ssa/frontend_ad.py`) by classifying `ssa.While` and `ssa.ForRange` loop differentiability via floating-point loop carries rather than rejecting internal read-only floating-point temporaries (covering scalar, vectorized, `side="left"/"right"`, and `sorter=` calls on CPU and CUDA) ([#661](https://github.com/iskandr/parakeet/issues/661)).
- Fixed walrus (`:=`) bindings inside filtered comprehensions (including runtime comprehensions) and short-circuit `and`/`or`/`not` expressions in `if` and `while` conditions (`parakeet/frontend/elab.py`), materializing guaranteed bindings across branches while preserving compile-time `CompileError` diagnostics on untaken paths ([#662](https://github.com/iskandr/parakeet/issues/662)).
- Added `.keys()`, `.values()`, `.items()`, `iter(...)`, `sorted(...)`, and `bool(...)` support on [`SortedIndex`](https://rubinsteyn.com/parakeet/api/#parakeet.SortedIndex) and runtime dict comprehensions (`parakeet/frontend/elab.py`, `parakeet/lib/index_lib.py`, `parakeet/lib/builtins_lib.py`, `parakeet/lib/core.py`) while retaining backward-compatible `.keys`/`.values` attribute access ([#663](https://github.com/iskandr/parakeet/issues/663)).
- Added compiled mutable runtime local dictionaries (`parakeet/frontend/local_dicts.py`, `parakeet/frontend/elab.py`, `parakeet/api.py`) for empty `{}` / `dict()` and homogeneous non-string-keyed literals (scalar, tuple, and byte keys) with dynamic 2× open-addressing resizing, automatic key/value type widening, `d[k]`, `d[k] = v`, augmented assignment, `get`, `in`, `pop`, `del`, `clear`, `len`, `bool`, `.keys()`, `.values()`, `.items()`, iteration, `sorted`, and Python `dict` return decoding, while keeping compile-time string-keyed dicts as zero-overhead records ([#671](https://github.com/iskandr/parakeet/issues/671)).
- Matched release benchmarks (`v1.55.8 → v1.55.9`, commit `d91337bc`, frontend/AD bug-fix release with zero backend codegen changes; strict 82-workload audit `0` failures, `0` parity gaps): A100 (`a2-highgpu-1g`, Flex-start) showed neutral warm performance across all 161 arms (`6` arms `<-5%`, `5` minor `+5–11%` jitter under default; `12` arms `<-5%`, `4` `+5–7%` jitter under `PARAKEET_BLAS=0`), with A100 suite compile `+0.96%` default (`+2.21 s`) and `-4.17%` `BLAS=0` (`-7.17 s`). Matched 32-core Ice Lake CPU (`n2-standard-64`, `us-east1-b`) recorded median warm delta `+1.09%` default and `+1.27%` `BLAS=0` across all 205 arms, with CPU suite compile `+0.13%` default (`+0.20 s`) and `+1.22%` `BLAS=0` (`+1.86 s`) after repeating an initial CPU attempt where multi-tenant GCE host contention on two shards slowed external comparators (`Numba` `+3,204%`, `torch.compile` `+2,754%`) and `BLAS=0` shard-2 arms (`+19.6%` despite identical generated C, flipping to `-2.40%` on the clean repeat).

## 1.55.8

- Added `O(N)` static buffer-distinctness analysis (`_compute_fresh_bufs` and `_analyze_parloop_distinct_bufs` in `parakeet/backends/c.py`) emitting `PARAKEET_RESTRICT` (`__restrict__` / `__restrict` in `parakeet/backends/runtime_c.py`) on CPU `ParLoop` buffer pointers proven non-overlapping under C99 §6.7.3.1, unlocking aggressive C compiler auto-vectorization and loop-invariant load hoisting on multi-buffer kernels such as 2-D ping-pong stencils, Sinkhorn iterations, and sparse/ragged pipelines without regressing compile time on large multi-layer graphs ([#653](https://github.com/iskandr/parakeet/issues/653)).
- Upgraded CPU `ParLoop` scheduling (`parakeet/backends/runtime_c.py`) to NUMA-affine static scheduling (`schedule(static, 1)` on OpenMP and permanent per-worker IDs with generation-counter static dispatch on the persistent pthread pool) whenever `nchunks <= nthreads`, preserving dynamic work-stealing when oversubscribed (`nchunks > nthreads`) ([#653](https://github.com/iskandr/parakeet/issues/653)).
- Added general CPU row-outer SIMD reduce-map interchange (`_try_cpu_row_outer_reduce_map` in `parakeet/transforms/lowering.py`) for 2-D parallel `IndexMap` wrapping 1-D `IndexReduce` over arbitrary user-defined combiners (L1-tiled stack accumulators across unit-stride inner loads, preserving per-lane reduction order), extended outer-loop vector strip-mining (`_analyze_outer_vector_strip` in `parakeet/backends/c.py`) to disjoint unit-stride inner stores, rewrote CSR `normalize_rows` (`parakeet/sparse.py`) into a single slice-based row-parallel pass, switched `BitPackedArray._read` (`parakeet/packed.py`, `parakeet/backends/cfamily.py`) to native unsigned shift/mask operations, and pinned GCP `n2-*` CPU release workers to `Intel Ice Lake` (`tools/gcp_release_bench.py`) to eliminate cross-generation silicon drift ([#653](https://github.com/iskandr/parakeet/issues/653), [#654](https://github.com/iskandr/parakeet/issues/654)).
- Matched 32-core CPU wins (`v1.55.7 → v1.55.8`, `n2-standard-64` pinned to Intel Ice Lake 2.60 GHz vs. v1.55.7 Cascade Lake 2.80 GHz, commit `00f70991`): `columnar_inputs.sparse` `4.082 → 0.554 ms` (`-86.4%`, `7.4×`, `49×` faster than JAX and `79×` faster than SciPy sparse; `BLAS=0`: `4.149 → 0.550 ms`, `-86.8%`; `0` / `0` payback calls), `scientific.jacobi_2d_1024` `par.parfor` `11.655 → 7.982 ms` (`-31.5%`; NumPy `-32.5%`, comprehension `-35.8%`; `BLAS=0`: `-34.0%` to `-36.4%`; `0` / `0` payback), `diverse.sinkhorn_suite` NumPy `142.172 → 120.758 ms` (`-15.1%`; online `parfor` `225.731 → 181.570 ms`, `-19.6%`; `BLAS=0`: `-16.5%` / `-17.7%`; `0` / `0` payback), `packed_sequences.gather2` `4.129 → 3.657 ms` (`-11.4%` default, `0` payback; `BLAS=0`: `6.958 → 2.315 ms`, `-66.7%`, `1` payback), `ragged_inputs.tokens` `0.340 → 0.150 ms` (`-55.9%`), `ragged_inputs.histories` `0.497 → 0.271 ms` (`-45.5%`), `bio.tanimoto_256x8192` tiled `2.426 → 0.687 ms` (`-71.7%`; `14` / `0` payback), and `pandas.record_portfolio_500k` `0.954 → 0.453 ms` (`-52.5%`; `3` / `0` payback), with **149 / 205** CPU arms faster by `>5%` and CPU suite compile time **down `-2.31%` default (`-3.49 s`) and `-2.66%` `BLAS=0` (`-4.19 s`)** (note: single-threaded/clock-sensitive arms such as `pandas.index_alignment` `3.741 → 4.428 ms` and `diverse.logreg_suite` `+4–10%` reflect the 2.80 GHz Cascade Lake → 2.60 GHz Ice Lake base clock change). Matched A100 wins: `columnar_inputs.sparse` `0.548 → 0.462 ms` (`-15.8%`, `2.31×` faster than JAX and `2.47×` faster than CuPy; `BLAS=0`: `0.558 → 0.466 ms`, `-16.6%`; `-94.4 ms` / `-42.2 ms` compile, `0` / `0` payback), with A100 default suite compile **down `-0.77%` (`-1.77 s`)** (`BLAS=0` suite compile reported `+6.11%` solely due to a `+9.69 s` baseline cache anomaly in `v1.55.7`'s `bio.kabsch_rmsd_2000x128` `BLAS=0` run; excluding those 3 arms, A100 `BLAS=0` compile changed by `+0.13%`).

## 1.55.7

- Added general GPU shared-memory-privatized `BlockScatterPlan` lowering (`parakeet/syntax/ir.py`, `parakeet/transforms/lowering.py`, `parakeet/backends/monoid_reduce_gpu.py`, `parakeet/backends/ptx.py`, `docs/ir-reference.md`) for single- and multi-target associative and commutative CUDA scatters—supporting both built-in atomic operations and arbitrary user-defined scalar `Fold` combiners whose algebraic monoid identity is proven by `analyze_combiner_ir` (`CoupledGroupLaw.identity`), with Direct PTX emission (`atom.shared.add.{f32,u64}`, portable `atom.shared.cas.b64` for `float64` on `sm_80`, and `atom.shared.cas` for custom user `Fold` combiners), non-identity-only global flushing, deadlock-free `ir.Check`, and a single-kernel runtime fallback to grid-stride global atomics when `dest_size` exceeds the SMEM budget or `total < 4 * dest_size` ([#651](https://github.com/iskandr/parakeet/issues/651), [#650](https://github.com/iskandr/parakeet/issues/650)).
- Added a single-tile (`nr <= bn`) direct-output fast path in `monoid_tile.py` (`_match_pairwise_fold`) that writes pairwise row-fold outputs directly from registers, allocates a 1-element sentinel instead of `O(N * ref_tiles)` `tile_summary` buffers, and skips the `merge` kernel launch without duplicating tiled kernel compilation ([#651](https://github.com/iskandr/parakeet/issues/651)).
- Rewrote `parakeet.pandas.EWM.mean()`, `EWM.var()`, and `EWM.std()` (for both dense arrays and `MaskedArray`) into branch-free affine recurrences with a closed-form unbiased variance denominator, and generalized `tile_scan.py` to lift constant non-negative-start affine `ForRange` loops directly into single-pass GPU `ChainedScanPlan` kernels (with live-return `fn.results` liveness checking and CUDA-only gating so Metal preserves its 3-stage parallel chunkwise scan) and multi-core CPU chunkwise scans ([#650](https://github.com/iskandr/parakeet/issues/650)).
- Matched A100 wins (`v1.55.6 → v1.55.7`, commit `5454350f`): `pandas.timeseries_500k` `14.713 → 0.843 ms` (`-94.3%`, `17.5×`, `11.6×` faster than cuDF; `14` / `4` payback calls), `pandas.ewm_expanding_500k` `46.016 → 3.032 ms` (`-93.4%`, `15.2×`, `6.0×` faster than cuDF; `0` / `0` payback calls), `array.split` `5.555–7.077 → 0.758–0.796 ms` (`-86.1%` to `-89.3%`, `7×` faster than `torch.compile`, `9×` faster than JAX; `1–11` / `1–2` payback calls), `scientific.kmeans_200k` NumPy `22.599 → 2.935 ms` (`-87.0%`, `7.7×`, `3` / `1` payback) and comprehension `17.700 → 2.917 ms` (`-83.5%`, `6.1×`, beating JAX and PyTorch eager), `pandas.groupby_500k` `4.894 → 0.659 ms` (`-86.5%`, `16.6×` faster than cuDF; dynamic keys `7.964 → 2.598 ms`, `-67.4%`), `pandas.cut_groupby_500k` `3.894 → 0.596 ms` (`-84.7%`, `19.6×` faster than cuDF), and `pandas.multikey_groupby_500k` `9.102 → 3.748 ms` (`-58.8%`, `2.0×` faster than cuDF); identical gains under `PARAKEET_BLAS=0`, with A100 suite compile `+1.19%` default / `+1.05%` `BLAS=0`. Matched 32-core CPU wins: `pandas.timeseries_500k` `15.485 → 4.098 ms` (`-73.5%`, `3.8×`, `24×` faster than Polars; `2` / `3` payback) and `pandas.ewm_expanding_500k` `37.972 → 12.752 ms` (`-66.4%`, `3.0×`, `5.7×` faster than Polars; `4` / `4` payback), with CPU suite compile `+3.01%` default / `+3.62%` `BLAS=0` (note: unrelated shard-0/1 CPU workloads saw `+30–50%` cross-VM platform variance shared identically by JAX and PyTorch on `n2-standard-64`).

## 1.55.6

- Added general coalesced multi-block CUDA `BlockReducePlan` lowering (`parakeet/transforms/lowering.py`, `parakeet/backends/monoid_reduce_gpu.py`, `parakeet/backends/ptx.py`) for 1-D and N-D scalar/multi-fold `IndexReduce` workloads, replacing the ~244-thread uncoalesced fallback with 256-thread coalesced grid-stride (or order-preserving contiguous slice for non-commutative associative monoids) warp-shuffle + SMEM reductions, Direct PTX emission for checked-free commutative/witnessed reductions, identity-seeded branchless accumulation when proven safe by `analyze_fold_monoid`, small-buffer host-read sinking for CUDA Graph capture, and deadlock-free `ir.Check` handling ([#659](https://github.com/iskandr/parakeet/issues/659)).
- Added general coalesced multi-block warp-ballot CUDA `BlockFilterPlan` stream compaction (`TILE = 2048`, `256` threads × `8` items/thread, exact order-preserving two-pass count/write with empty-match Pass 2 skip, Direct PTX emission for checked-free filters, and deadlock-free `ir.Check`) for `IndexFilter` (`np.nonzero`, boolean masking, `np.unique`, `Series.rank`, `query_eval`, `groupby`, `fastq_kmers`, `grouped_queries`, and `join_topk`) ([#659](https://github.com/iskandr/parakeet/issues/659), [#648](https://github.com/iskandr/parakeet/issues/648), [#650](https://github.com/iskandr/parakeet/issues/650)).
- Eliminated per-element bounds checks and negative-index wraps for unsigned (`uint8`/`uint16`/`bool`) gathers into read-only static-length lookup tables (`Alphabet`, `Vocab`, `_char_dict_lut`, and user read-only 1-D arrays via `Implicit` static shapes, `normalize_index`, and `index_simplify`), switched single-character membership LUTs to `np.bool_` directly, and generalized `floordiv` upper-bound gap elimination in `normalize.py`, unlocking `#pragma omp simd` reductions on CPU and check-free coalesced `BlockReduce` kernels on CUDA ([#659](https://github.com/iskandr/parakeet/issues/659)).
- Matched A100 wins (`v1.55.5 → v1.55.6`): `pandas.gc_content_10m` `2.169 → 0.186 ms` (`-91.4%`, `11.7×`, tying `torch.compile` and beating JAX), set comprehension `4.197 → 0.369 ms` (`-91.2%`), Alphabet LUT `4.432 → 0.409 ms` (`-90.8%`), `pandas.record_portfolio_500k` `1.156 → 0.213 ms` (`-81.6%`, beating JAX), `pandas.query_eval` `1.874 → 0.410 ms` (`-78.1%`, `10×` faster than cuDF), `pandas.groupby_500k` `-14.1%` to `-27.4%` (all arms faster than cuDF), `pandas.string_ops_200k` `-23.6%`, `pandas.multikey_groupby_500k` `-10.0%` (same gains under `PARAKEET_BLAS=0`; A100 suite compile `+5.08%` default / `+3.39%` `BLAS=0` with `0–180` payback calls on affected workloads). Matched 32-core CPU wins: `pandas.gc_content_10m` set comprehension `9.437 → 2.106 ms` (`-77.7%`, `4.5×`), Alphabet LUT `2.175 → 1.319 ms` (`-39.4%`), loop `0.741 → 0.578 ms` (`-21.9%`), all beating Numba, `torch.compile`, JAX, and NumPy (CPU suite compile `-1.05%` default / `+0.03%` `BLAS=0`).

## 1.55.5

- Upgraded the pure-compiled CUDA radix `argsort` kernels (`parakeet/backends/cuda.py`, `parakeet/backends/cuda_rt.py`) from 4-bit global-scatter (up to 16 uncoalesced passes) to an 8-bit shared-memory-coalesced block radix sort (`TILE = 2048`, `256` threads × `8` items/thread, 2×4-bit stable in-SMEM rank with bank-conflict-reduced 4-way histograms, active-byte `diff_mask` pass skipping, and coalesced global loads and stores), cutting pass counts in half and coalescing scatter traffic for `bio.fastq_kmers_10k`, `pandas.clean_rank_200k`, `local_containers.postings`, and all GPU `np.sort` / `np.argsort` / `np.unique` workloads ([#648](https://github.com/iskandr/parakeet/issues/648), [#650](https://github.com/iskandr/parakeet/issues/650)).
- Replaced sequential per-element loops in `parakeet.pandas.Series.ffill()`, `Series.bfill()`, `Series.interpolate()`, and duplicate-label verification (`_align_labels`) with data-parallel associative prefix-max index scans (`par.scan(np.maximum, ...)`) and vectorized adjacent comparisons so cleaning, filling, and ranking pipelines execute end-to-end in parallel across both CUDA GPUs and multi-core CPUs ([#650](https://github.com/iskandr/parakeet/issues/650)).

## 1.55.4

- Enabled safe, deadlock-free `ir.Check` lowering inside GPU `ColumnReducePlan` kernels (both fast-path and general monoid CUDA C++ emitters, routing check failures through a shared block failure flag before `__syncthreads()` and skipping stores on failure) so checked gathered column reductions such as `indexed_vjp` execute across partitioned multi-SM tiles instead of a single block ([#646](https://github.com/iskandr/parakeet/issues/646)).
- Added native `torch.Tensor` / `torch.nn.Parameter` MRU fast-path dispatch in `JitFunction._install_mru` (`parakeet/api.py`), split-VJP MRU caching and batched CUDA device-ID validation in `torch_op` (`parakeet/torch.py`), direct non-DLPack passing of internal split-VJP saved buffers, and cached CuPy driver lookup in `DeviceArray._dlpack_view`, eliminating ~400 µs of per-call Python dispatch overhead on `torch.Tensor` contractions, projections, and native PyTorch modules ([#646](https://github.com/iskandr/parakeet/issues/646)).
- Eliminated per-call `cublasLt` child-graph recapture overhead in the CUDA native runtime (`parakeet/backends/cuda_rt.py`) by tracking dynamic child-graph updates separately and bypassing graph replay (while keeping the pre-packed GPU scratch arena) whenever child-graph recaptures dominate the call graph, preserving period-2 ping-pong graph caching ([#646](https://github.com/iskandr/parakeet/issues/646)).

## 1.55.3

- Replaced binary `1` vs. `4 × nthreads` chunking in `parakeet_num_chunks` with smooth work-proportional thread scaling for uniform statically-bounded nested CPU loops (keeping `4 × nthreads` dynamic oversubscription for irregular, unknown-bound, skewed, or large nested loops), added transcendental and checked/scattered non-SIMD inner-loop op weighting to inner work estimation, and passed channel-weighted inner work counts on `IndexScatter` combine loops and reduction-interchange loops ([#652](https://github.com/iskandr/parakeet/issues/652)).
- Fixed nested SIMD induction-variable tracking in `HostEmitter` and added `uint8_t` bitwise reduction lowering for pure boolean `any`/`all` (`or`/`and`) reductions, unlocking full byte-width SIMD vectorization on boolean index networks ([#652](https://github.com/iskandr/parakeet/issues/652)).
- Added an inline tiny-GEMM register-blocked microkernel fast path (`flops <= 16384`) and bandwidth-aware matrix-vector panel sizing inside `parakeet_gemm` so small coordinate/cell transforms execute without BLAS mutex or thread-pool reconfiguration overhead ([#652](https://github.com/iskandr/parakeet/issues/652)).
- Materialized expensive pointwise delayed expressions before expanding broadcasts (with matching quotient-only `floordiv` amplification guards in `ssa_fuse_vertical`) and unflattened reshaped N-D `scatter_reduce` / `scatter_add` inputs back into N-D `IndexScatter` loops to eliminate per-element `floordiv` arithmetic and redundant gather-check loops ([#652](https://github.com/iskandr/parakeet/issues/652)).

## 1.55.2

- Added pure-compiled CUDA parallel 4-bit warp-ballot LSD radix `argsort` (with active-nibble `diff_mask` skipping, multi-level warp-shuffle prefix scans, and full GPU residency without host downloads or vendor library dependencies) alongside upgraded CPU parallel radix `argsort` using slab-pooled scratch buffers, parallel key extraction, zero-copy direct output landing, and active-byte pass skipping ([#649](https://github.com/iskandr/parakeet/issues/649), [#650](https://github.com/iskandr/parakeet/issues/650)).
- Replaced four redundant sort passes in `defaultdict(set)` posting-index construction (`parakeet/frontend/local_groups.py`) with a single bit-packed `uint64` composite sort (with automatic 2-pass fallback on >64-bit spans) and lazy insertion-order permutation construction ([#649](https://github.com/iskandr/parakeet/issues/649)).
- Vectorized `parakeet.pandas.Series.rank()` via data-parallel tie-group detection, `np.cumsum`, and `scatter_reduce` so ranking executes end-to-end on GPU and in parallel across CPU cores ([#650](https://github.com/iskandr/parakeet/issues/650)).

## 1.55.1

- Pre-staged GPU-resident `parakeet.pandas` and raw-array inputs via `par.to_device(..., backend="cuda")` across `benchmarks/pandas_suite.py` and `benchmarks/labeled_arrays.py` (alongside native pandas/xarray host-input arms), switched JAX `k-means assignment` in `benchmarks/gpu_showcase.py` to `jax.lax.Precision.HIGHEST`, and filtered single-tier diagnostic arms out of `cross_backend_audit` ([#645](https://github.com/iskandr/parakeet/issues/645)).

## 1.55.0

- Added symmetric CPU and GPU PyTorch (`eager` and `torch.compile`) and JAX (`jit`) comparators—sharing the same device-agnostic source across backends—along with Numba CPU, CuPy RawKernel GPU, CatBoost CPU/CUDA, and modern tabular (Polars, DuckDB, PyArrow, cuDF) baselines across all benchmark suites ([#634](https://github.com/iskandr/parakeet/pull/634), [#635](https://github.com/iskandr/parakeet/pull/635), [#636](https://github.com/iskandr/parakeet/pull/636), [#637](https://github.com/iskandr/parakeet/pull/637), [#638](https://github.com/iskandr/parakeet/pull/638), [#639](https://github.com/iskandr/parakeet/pull/639), [#641](https://github.com/iskandr/parakeet/pull/641)).
- Added automated comparator coverage auditing (`--audit-bundles` / `--audit-strict`), paired default vs. `PARAKEET_BLAS=0` benchmarking (`--blas-mode both`, with Parakeet-only execution on the compiled pass), warm/compile A/B payback reporting (`benchmarks/compare_ab.py`), and sharded Google Cloud Compute Engine release orchestration (`tools/gcp_release_bench.py`) ([#634](https://github.com/iskandr/parakeet/pull/634), [#640](https://github.com/iskandr/parakeet/pull/640), [#641](https://github.com/iskandr/parakeet/pull/641)).
- Calibrated oversized `suite`-scale workloads toward ~5 ms best A100 runtime while keeping identical shapes across CPU and GPU, standardized on 5 warmed calls with slow-arm capping, skipped pathological >50–100× slow stragglers at `suite` scale, and selected `nvrtc` as the default CUDA compiler for routine release runs ([#643](https://github.com/iskandr/parakeet/pull/643)).

## 1.54.2

- CUDA can distribute each independent slice reduction across a warp, including the fused logistic regression example. The compiler keeps the general schedule when the combination or its initial value makes reordering unsafe ([#633](https://github.com/iskandr/parakeet/pull/633)).

## 1.54.1

- CUDA attention reuses data across independent outputs. Long FP32 contractions can split work across more blocks when writing separate output buffers, including nanoGPT projection gradients. The new nanoGPT profiler compares GPU activity and first-step updates against JAX ([#632](https://github.com/iskandr/parakeet/pull/632)).

## 1.54.0

- Measure specialization and deferred CUDA preparation with [`par.measure_compilation`](https://rubinsteyn.com/parakeet/api/#parakeet.measure_compilation). The release report separates both costs and shows cache reuse. Cached PTX kernels now retain the correct launch settings ([#631](https://github.com/iskandr/parakeet/pull/631)).

## 1.53.43

- The CPU scheduler distributes short maps with expensive arithmetic across more workers while retaining the thread limit ([#623](https://github.com/iskandr/parakeet/pull/623)).

## 1.53.42

- The CPU backend can reuse compiled matrix multiplication support across specializations with GCC and Clang. Each module retains its own storage and thread controls ([#622](https://github.com/iskandr/parakeet/pull/622)).

## 1.53.41

- The compiler releases temporary comparison helpers sooner and recognizes unions nested in tuples passed to `isinstance` ([#621](https://github.com/iskandr/parakeet/pull/621)).

## 1.53.40

- Generated C, CUDA and Metal code now evaluates each integer minimum and maximum operand once. Nested bounds grow linearly in source size ([#620](https://github.com/iskandr/parakeet/pull/620)).

## 1.53.39

- The compiler can discover multiple delayed arrays indexed in one loop before restarting type inference. It retains the existing limits and rollback behavior ([#619](https://github.com/iskandr/parakeet/pull/619)).

## 1.53.38

- Packing batches of ASCII strings now uses a single encoding pass and preserves writable storage, empty rows and row-specific error messages ([#618](https://github.com/iskandr/parakeet/pull/618)).

## 1.53.37

- The CPU backend reuses reference data across more queries when pairwise scores are narrow. A float32 tile can fit sixteen query rows in the same 8 KiB budget used for eight float64 rows. Short query batches keep smaller strips to distribute work across the available CPU threads ([#617](https://github.com/iskandr/parakeet/pull/617)).

## 1.53.36

- Fixed a CPU scheduling regression for nested loops over variable-length rows. The scheduler uses the mean row length to estimate work from adjacent offsets while keeping all data reads and bounds checks inside the loop ([#615](https://github.com/iskandr/parakeet/issues/615)).
- Reduced CUDA compilation time for programs that mix independent kernels with kernels that can be compiled together ([#604](https://github.com/iskandr/parakeet/pull/604)). Cached the compiled CPU allocator while keeping each module's buffers and locks independent ([#609](https://github.com/iskandr/parakeet/pull/609)).
- Kept full-axis tensor reductions with retained dimensions on the GPU. Fixed CUDA loop workspace allocation and preserved ownership of buffers carried through loops ([#606](https://github.com/iskandr/parakeet/pull/606), [#611](https://github.com/iskandr/parakeet/pull/611), [#613](https://github.com/iskandr/parakeet/pull/613)).
- Improved CPU scheduling for nearest-neighbor searches, multidimensional reductions and nested loops. Straight-line matrix products can reuse a BLAS thread pool when its size matches the requested worker count ([#607](https://github.com/iskandr/parakeet/pull/607), [#608](https://github.com/iskandr/parakeet/pull/608), [#610](https://github.com/iskandr/parakeet/pull/610), [#614](https://github.com/iskandr/parakeet/pull/614)).
- Fixed nested returns and branch-local gather checks in [#596](https://github.com/iskandr/parakeet/pull/596). Against v1.53.35, warmed A100 index alignment improved from 19.56 to 2.86 ms. The extra 375.5 ms on the first call paid back after 23 additional calls. On 32 CPU cores, a direct pandas join improved from 8.96 to 2.86 ms warm and from 671 to 589 ms on the first call.
- Improved CPU code generation for chained matrix products, stencils, dictionary columns and reductions. Prevented nested BLAS thread pools from oversubscribing CPU workers ([#580](https://github.com/iskandr/parakeet/pull/580), [#582](https://github.com/iskandr/parakeet/pull/582), [#592](https://github.com/iskandr/parakeet/pull/592), [#594](https://github.com/iskandr/parakeet/pull/594)).
- Fixed overwritten loop results and nested ragged selections ([#583](https://github.com/iskandr/parakeet/pull/583), [#584](https://github.com/iskandr/parakeet/pull/584)). Improved gradient compilation for conditional branches and attention in [#579](https://github.com/iskandr/parakeet/pull/579).
- Added single-pass CUDA prefix scans and adaptive graph replay ([#520](https://github.com/iskandr/parakeet/pull/520), [#389](https://github.com/iskandr/parakeet/pull/389)). The runtime can switch to direct launches when a repeated workload spends more time updating a graph than it saves on dispatch.
- Added [per-run Google Cloud cost estimates](https://github.com/iskandr/parakeet/blob/master/benchmarks/README.md#usd-per-run) for release benchmarks.

## 1.53.35

- **1-D+ column-reduce planning, contiguous row-chunk 4× unrolling, and PTX approximate `rsqrt` (#476, part of #365):**
  - Generalized column-reduce planning in `parakeet/transforms/tiling.py` to 1-D+ shapes, enabled 4× unrolled contiguous row-chunk emission in `parakeet/backends/tiled_gpu.py`, and lowered `rsqrt` to PTX `rsqrt.approx.f32` in `parakeet/backends/ptx.py` under approximate math.
- **Refreshed `v1.53.35` release benchmarks & documentation:**
  - Collected fresh matched NVIDIA A100-80GB (22 stages) and 32-core CPU (21 stages) benchmark bundles at `v1.53.35` with `0` failures and regenerated all release figures/SVGs, `README.md`, `docs/release-benchmarks.md`, `docs/performance.md`, and `docs/supported.md`.
  - Highlights: A100 `nanoGPT` medium `par.nn.Module` TF32 **`5.299 ms`** (**faster than `JAX jit TF32`** `5.653 ms` and within 1.3% of `torch.compile SDPA TF32` `5.229 ms`), A100 `nanoGPT` large `NumPy functional` TF32 **`18.195 ms`** (down from `19.377 ms` in `v1.53.34`, tying `JAX jit TF32` `18.000 ms`), A100 `nanoGPT` small `par.nn.Module` FP32 **`2.162 ms`** (**1.43× faster than `torch.compile FP32`** `3.092 ms` and **1.32× faster than `JAX jit FP32`** `2.860 ms`), A100 `nanoGPT` small `par.nn.Module` TF32 **`2.203 ms`** (**1.48× faster than `torch.compile SDPA TF32`** `3.251 ms`), and A100 `nanoGPT` medium `nvcc` TF32 **`5.835 ms`** (faster than `JAX jit TF32` `6.240 ms`).

## 1.53.34

- **Precompute LSE/TF32 in Flash-monoid GPU kernels and enable `approx_math` NVRTC flags (#479, part of #365):**
  - Precomputed log-sum-exp (`lse`) and TF32 operands in `parakeet/backends/monoidal_gpu.py` and wired `--use_fast_math` / approximate-math NVRTC compilation flags in `parakeet/backends/cuda.py` for Flash-monoid attention kernels.
- **Refreshed `v1.53.34` release benchmarks & documentation:**
  - Collected fresh matched NVIDIA A100-80GB (22 stages) and 32-core CPU (21 stages) benchmark bundles at `v1.53.34` with `0` failures and regenerated all release figures/SVGs, `README.md`, `docs/release-benchmarks.md`, `docs/performance.md`, and `docs/supported.md`.
  - Highlights: A100 `nanoGPT` medium TF32 backends dropped ~20% across the board — direct PTX **`5.090 ms`** (down from `6.361 ms`), NVRTC **`5.117 ms`** (down from `6.256 ms`), and `nvcc` **`5.041 ms`** (down from `6.581 ms`); A100 `nanoGPT` medium `par.nn.Module` TF32 **`5.298 ms`** (down from `5.907 ms`, FP32 **`11.396 ms`** down from `12.728 ms`), A100 `nanoGPT` small `par.nn.Module` FP32 **`2.058 ms`** (**1.34× faster than `torch.compile FP32`** `2.763 ms` and faster than `JAX jit FP32` `2.161 ms`), A100 `nanoGPT` small `NumPy functional` TF32 **`2.065 ms`** (**1.39× faster than `torch.compile SDPA TF32`** `2.863 ms`), and A100 causal self-attention (`par.*`) **`14.786 ms`** (**1.63× faster than `JAX jit (causal SDPA)`** `24.055 ms`, CPU32 **`552.875 ms`** = **3.88× faster than `JAX jit`** `2,143.088 ms`).

## 1.53.33

- **O(1) CUDA Graph steady-state replay conflict guard, SMEM carveout, and cached `CUcontext` (#508, part of #365):**
  - Replaced linear replay conflict scanning in `parakeet/backends/cuda_rt.py` with an O(1) steady-state replay conflict guard, added automatic shared-memory carveout preference for high-SMEM kernels, and cached the active `CUcontext` on the runtime stream.
- **Refreshed `v1.53.33` release benchmarks & documentation:**
  - Collected fresh matched NVIDIA A100-80GB (22 stages) and 32-core CPU (21 stages) benchmark bundles at `v1.53.33` with `0` failures and regenerated all release figures/SVGs, `README.md`, `docs/release-benchmarks.md`, `docs/performance.md`, and `docs/supported.md`.
  - Highlights: A100 `nanoGPT` small `par.nn.Module` TF32 **`2.076 ms`** (faster than `JAX jit TF32` `2.104 ms`, `torch.compile TF32` `2.517 ms`, and `torch.compile SDPA TF32` `2.580 ms`), A100 `nanoGPT` medium `par.nn.Module` TF32 **`5.907 ms`**, A100 `nanoGPT` large `NumPy functional` TF32 **`19.012 ms`** (down from `20.516 ms` in `v1.53.32`), CPU32 `nanoGPT` small `par.nn.Module` **`29.929 ms`** (**2.53× faster than `torch.compile`** `75.787 ms` and faster than `JAX jit` `33.022 ms`), and CPU32 `1-NN` (`par.*`) **`365.425 ms`** (**4.45× faster than Numba** `1,626.477 ms`, **3.54× faster than Faiss** `1,294.147 ms`, and **1.88× faster than `JAX jit` blocked GEMM** `686.371 ms`).

## 1.53.32

- **Deferred GPU scalar postlude and early pending graph submit (#499, part of #365):**
  - Split GPU scalar output readbacks into a deferred postlude in `parakeet/api.py`, `parakeet/backends/c.py`, `parakeet/backends/cuda_rt.py`, and `parakeet/backends/runtime_c.py` so pending CUDA Graphs submit immediately before host scalar synchronization and array outputs decode without stalling the GPU stream.
- **Refreshed `v1.53.32` release benchmarks & documentation:**
  - Collected fresh matched NVIDIA A100-80GB (22 stages) and 32-core CPU (21 stages) benchmark bundles at `v1.53.32` with `0` failures and regenerated all release figures/SVGs, `README.md`, `docs/release-benchmarks.md`, `docs/performance.md`, and `docs/supported.md`.
  - Highlights: A100 `nanoGPT` small `NumPy functional` TF32 **`2.351 ms`** (**1.64× faster than `torch.compile SDPA TF32`** `3.858 ms` and faster than `JAX jit TF32` `2.495 ms`), A100 `nanoGPT` medium `NumPy functional` TF32 **`6.814 ms`** (faster than `JAX jit TF32` `7.061 ms`), A100 `nanoGPT` large `NumPy functional` TF32 **`20.516 ms`**, CPU32 `nanoGPT` small `NumPy functional` **`20.151 ms`** (**2.24× faster than `torch.compile`** `45.080 ms`), and CPU32 `nanoGPT` large `NumPy functional` **`663.392 ms`** (tying `JAX jit` `661.660 ms` and faster than PyTorch eager `723.322 ms`).

## 1.53.31

- **Eliminate host allocations for GPU-resident outputs via lazy `DeviceArray` (#480, part of #365):**
  - Added zero-host-alloc `PARAKEET_DEV_ONLY` output headers and lazy `DeviceArray` promotion in `parakeet/api.py`, `parakeet/backends/device.py`, `parakeet/backends/cuda.py`, `parakeet/backends/cuda_rt.py`, `parakeet/backends/c.py`, and `parakeet/backends/runtime_c.py` so GPU-resident outputs avoid host `malloc`/`free` overhead and stay on device across iterative steps.
- **Refreshed `v1.53.31` release benchmarks & documentation:**
  - Collected fresh matched NVIDIA A100-80GB (22 stages) and 32-core CPU (21 stages) benchmark bundles at `v1.53.31` with `0` failures and regenerated all release figures/SVGs, `README.md`, `docs/release-benchmarks.md`, `docs/performance.md`, and `docs/supported.md`.
  - Highlights: A100 `nanoGPT` small `NumPy functional` TF32 **`2.272 ms`** (**1.66× faster than `torch.compile SDPA TF32`** `3.766 ms`), A100 `nanoGPT` medium `NumPy functional` TF32 **`5.859 ms`** (**1.18× faster than `JAX jit TF32`** `6.900 ms` and faster than `torch.compile SDPA TF32` `6.273 ms`; `5.827 ms` NVRTC), A100 `nanoGPT` large `NumPy functional` TF32 **`19.173 ms`** (down from `23.617 ms` in `v1.53.30`), A100 `K-Means` Lloyd step **`1.250 ms`** (down from `1.569 ms`, 20% faster), and CPU32 `1-NN` (`par.*`) **`337.2 ms`** (**4.61× faster than Numba** `1,554.8 ms`).

## 1.53.30

- **SMEM-privatized column-tiled row-indexed 2D atomic scatter on CUDA (#501, part of #365):**
  - Added SMEM-privatized column-tiled lowering for row-indexed 2D `IndexScatter` in `parakeet/backends/monoid_reduce_gpu.py`, `parakeet/backends/cuda.py`, and `parakeet/backends/ptx.py`, reducing global atomic contention across high-collision embedding and histogram scatter-adds.
- **Refreshed `v1.53.30` release benchmarks & documentation:**
  - Collected fresh matched NVIDIA A100-80GB (22 stages) and 32-core CPU (21 stages) benchmark bundles at `v1.53.30` with `0` failures and regenerated all release figures/SVGs, `README.md`, `docs/release-benchmarks.md`, `docs/performance.md`, and `docs/supported.md`.
  - Highlights: A100 `nanoGPT` small `par.nn.Module` TF32 **`2.154 ms`** (**1.22× faster than `torch.compile SDPA TF32`** `2.629 ms`), A100 `nanoGPT` medium TF32 direct PTX **`6.167 ms`**, CPU32 `nanoGPT` small `NumPy functional` **`17.919 ms`** (**1.85× faster than `torch.compile`** `33.146 ms` and **1.09× faster than `JAX jit`** `19.617 ms`), CPU32 `nanoGPT` medium `par.nn.Module` **`171.259 ms`** (matching `JAX jit` `171.108 ms`), and CPU32 `nanoGPT` large `par.nn.Module` **`701.872 ms`**.

## 1.53.29

- **Elide dead zero-initialization on totally overwritten `Alloc` buffers (#495, part of #365):**
  - Added a general dead-zero-init elision pass in `parakeet/transforms/simplify.py` (wired into `parakeet/transforms/pipeline.py` and `parakeet/transforms/monoid_bwd.py`) that proves when a local `Alloc(..., zero=True)` buffer is completely overwritten before any read and converts it to `zero=False`, eliminating redundant `cuMemsetD8Async` / CPU `memset` passes on both GPU and CPU workloads.
- **Refreshed `v1.53.29` release benchmarks & documentation:**
  - Collected fresh matched NVIDIA A100-80GB (22 stages) and 32-core CPU (21 stages) benchmark bundles at `v1.53.29` with `0` failures and regenerated all release figures/SVGs, `README.md`, `docs/release-benchmarks.md`, `docs/performance.md`, and `docs/supported.md`.
  - Highlights: A100 `nanoGPT` small `par.nn.Module` TF32 **`2.261 ms`** (faster than `JAX jit TF32` `2.310 ms`, `torch.compile TF32` `2.447 ms`, and `torch.compile SDPA TF32` `2.533 ms`), A100 `nanoGPT` large `par.nn.Module` TF32 **`20.058 ms`** (down from `22.597 ms` in `v1.53.28`), CPU32 `nanoGPT` small `par.nn.Module` **`31.335 ms`** (**1.93× faster than `torch.compile`** `60.614 ms` and faster than `JAX jit` `32.475 ms`), and CPU32 `1-NN` (`par.*`) **`365.4 ms`** (**4.95× faster than Faiss** `1,809.8 ms`, **4.64× faster than Numba** `1,695.8 ms`, and **2.15× faster than `JAX jit` blocked GEMM** `783.9 ms`).

## 1.53.28

- **Sibling NumPy soundness fixes: `np.array` copy/`ndmin`/`order`, `astype(..., copy=False)`, Fortran `order="F"`, read-only `diag`/`diagonal`, `var`/`std` integer `dtype=`, and `sort`/`argsort` argument validation (#561):**
  - Split `np.array` (`copy=True` default, honoring `copy=False`/`None`, `ndmin=`, and `order=`) from `np.asarray` / `np.asanyarray` / `np.ascontiguousarray` in `parakeet/lib/numpy_lib.py` so `np.array(x)` never silently mutates `x`.
  - Honored `copy=False` in `ndarray.astype` for matching dtypes (both real and complex arrays).
  - Implemented exact Fortran `order="F"` for `np.reshape` / `ndarray.reshape`, `np.ravel` / `ndarray.ravel`, and `ndarray.flatten` via transpose identities, and added `order=` validation for `zeros`, `ones`, `empty`, `full`, and `copy`.
  - Marked 2D-to-1D `np.diag(M)` / `np.diagonal(M)` / `M.diagonal()` views `readonly = True`, blocking in-JIT mutation and exposing `flags.writeable = False` on returned views.
  - Fixed integer `dtype=` accumulation/truncation in `np.var` / `np.std` (rejecting array-returning `std(..., dtype=<int>)` under NumPy's `same_kind` `sqrt` rule) and added `kind=`/`stable=` validation in `np.sort` / `np.argsort`.
- **Refreshed `v1.53.28` release benchmarks & documentation:**
  - Collected fresh matched NVIDIA A100-80GB (22 stages) and 32-core CPU (21 stages) benchmark bundles at `v1.53.28` with `0` failures and regenerated all release figures/SVGs, `README.md`, `docs/release-benchmarks.md`, `docs/performance.md`, and `docs/supported.md`.
  - Highlights: A100 `nanoGPT` small `par.nn.Module` TF32 **`2.308 ms`** (**1.35× faster than `torch.compile SDPA TF32`** `3.124 ms`), A100 `nanoGPT` medium `par.nn.Module` TF32 **`6.184 ms`** (`6.166 ms` nvcc), A100 `nanoGPT` large `NumPy functional` TF32 **`20.155 ms`**, CPU32 `nanoGPT` small `par.nn.Module` **`30.675 ms`** (**1.90× faster than `torch.compile`** `58.289 ms`), and CPU32 `1-NN` (`par.*`) **`349.6 ms`** (**4.56× faster than Numba** `1,595.6 ms`, **2.33× faster than Faiss** `813.6 ms`, and **1.99× faster than `JAX jit` blocked GEMM** `694.7 ms`).

## 1.53.27

- **IEEE-754 soundness for empty/masked homomorphism hoisting & 5-pillar compiler audit (#560):**
  - Guarded floating-point homomorphism hoisting out of reductions in both `parakeet/ssa/passes.py` (`_try_hoist_homomorphism_from_reduce`) and `parakeet/transforms/algebraic_rewrites.py` (`_rewrite_reduce_homomorphism`) with an empty-domain `select(iprod(shape) > 0, post_expr, init)` outside the loop, and blocked unsafe hoisting out of masked reductions so empty or all-false masked reductions (`np.sum(empty * np.inf)`, `np.sum((x * np.inf)[x > 0])`, `np.max(empty + np.inf, initial=-np.inf)`) return the neutral identity instead of `NaN`.
  - Added `tests/test_audit_compiler_soundness.py` covering algebraic rewrites, loop lifting with overlapping/aliased dependencies, reverse & forward AD vs finite differences, CPU vs CUDA-simulator differential execution, and specialization cache invariants.
- **Refreshed `v1.53.27` release benchmarks & documentation:**
  - Collected fresh matched NVIDIA A100-80GB (22 stages) and 32-core CPU (21 stages) benchmark bundles at `v1.53.27` with `0` failures and regenerated all release figures/SVGs, `README.md`, `docs/release-benchmarks.md`, `docs/performance.md`, and `docs/supported.md`.
  - Highlights: A100 `nanoGPT` small `NumPy functional` TF32 **`2.066 ms`** (**1.54× faster than `torch.compile SDPA TF32`** `3.174 ms`), A100 `nanoGPT` medium `NumPy functional` TF32 **`6.132 ms`** (`6.128 ms` PTX), CPU32 `nanoGPT` small `NumPy functional` **`32.090 ms`** (**1.68× faster than `torch.compile`** `54.012 ms`), and CPU32 `1-NN` (`par.*`) **`377.1 ms`** (**4.48× faster than Numba** `1,690.3 ms`, **3.09× faster than Faiss** `1,167.0 ms`, and **1.93× faster than `JAX jit` blocked GEMM** `726.3 ms`).

## 1.53.26

- **Indexing and dimension soundness fixes (#559, fixes #539, #540, #541, #548, #549):**
  - Preserved `None` (`np.newaxis`) axes alongside full-array boolean masks (`#539`).
  - Handled zero-width `...` ellipsis separators between advanced indices (moving broadcast advanced dimensions to the front) and preserved writable 0-d views for `x[1, ...]` (`#540`).
  - Replaced int64 slice length subtraction with overflow-free `(dist - 1) // mag + 1` arithmetic (`#541`).
  - Validated `axis` bounds for 1-D `np.cumsum` and `np.cumprod` (`#548`), and permitted 0-length boolean masks along any axis size matching NumPy (`#549`).
- **Refreshed `v1.53.26` release benchmarks & documentation:**
  - Collected fresh matched NVIDIA A100-80GB (22 stages) and 32-core CPU (21 stages) benchmark bundles at `v1.53.26` with `0` failures and regenerated all release figures/SVGs, `README.md`, `docs/release-benchmarks.md`, `docs/performance.md`, and `docs/supported.md`.
  - Highlights: A100 `nanoGPT` small `par.nn.Module` TF32 **`2.300 ms`** (**1.66× faster than `torch.compile SDPA TF32`** `3.812 ms` and faster than `JAX jit TF32` `2.582 ms`), A100 `nanoGPT` medium `NumPy functional` TF32 **`6.567 ms`** (faster than `JAX jit TF32` `7.241 ms`), CPU32 `nanoGPT` small `par.nn.Module` **`35.401 ms`** (**1.53× faster than `torch.compile`** `54.035 ms`), and CPU32 `1-NN` (`par.*`) **`353.5 ms`** (**4.38× faster than Numba** `1,547.0 ms`, **1.85× faster than `JAX jit` blocked GEMM** `655.6 ms`, and **1.57× faster than Faiss** `556.7 ms`).

## 1.53.25

- **Numerical semantics, dtype promotion, and unsupported `out=` validation (#558, fixes #542, #543, #544, #545, #546, #547):**
  - Honored explicit ufunc `dtype=` calculation loops and NumPy `same_kind` casting rules in `parakeet/frontend/elab.py` so e.g. `np.multiply(int8_a, int8_b, dtype=np.int64)` promotes inputs before multiplying (`#542`).
  - Promoted dynamic negative Python integer exponents to `float64` and raised `ValueError` for negative exponents in strong signed integer arrays (`#543`).
  - Guarded `np.isclose` / `np.allclose` relative-tolerance comparisons with `isfinite(b)` so opposite infinities never compare close (`#544`).
  - Added exact 64-bit round-half-to-even integer `np.round` for `decimals < 0` with proper copy semantics (`#545`).
  - Honored integer `dtype=` in `np.mean` (`#546`) and rejected unsupported `out=` across all 17 NumPy reductions/scans/clip/round (also fixing 3 internal positional `amin`/`amax` calls in `wavefront_lib.py` and `spatial_lib.py`, `#547`).
- **Refreshed `v1.53.25` release benchmarks & documentation:**
  - Collected fresh matched NVIDIA A100-80GB (22 stages) and 32-core CPU (21 stages) benchmark bundles at `v1.53.25` with `0` failures and regenerated all release figures/SVGs, `README.md`, `docs/release-benchmarks.md`, `docs/performance.md`, and `docs/supported.md`.
  - Highlights: A100 `nanoGPT` small `par.nn.Module` TF32 **`2.080 ms`** (**1.95× faster than `torch.compile SDPA TF32`** `4.065 ms` and **1.24× faster than `JAX jit TF32`** `2.569 ms`), A100 `nanoGPT` medium `NumPy functional` TF32 **`7.231 ms`** (faster than `JAX jit TF32` `7.357 ms`), A100 `nanoGPT` large `NumPy functional` TF32 **`20.381 ms`**, CPU32 `nanoGPT` small `par.nn.Module` **`35.597 ms`** (**1.65× faster than `torch.compile`** `58.674 ms` and faster than `JAX jit` `37.888 ms`), and CPU32 `1-NN` (`par.*`) **`362.3 ms`** (**4.70× faster than Numba** `1,703.5 ms`, **2.43× faster than `JAX jit` blocked GEMM** `881.8 ms`, and **1.92× faster than Faiss** `694.9 ms`).

## 1.53.24

- **Fusion soundness: mutation ordering, delayed view aliasing, complex in-place atomicity, and deferred gather bounds checks (#555, fixes #529, #530, #531, #532):**
  - Preserved mutation ordering after delayed uses in `parakeet/frontend/elab.py` and `parakeet/frontend/arrays.py`, and fixed SSA vertical/nested-reduce/scan fusion passes in `parakeet/ssa/passes.py` to treat `ssa.BridgeToBuf` as a memory barrier so reads never sink past in-place writes (`#529`).
  - Tracked delayed view ancestry (`delayed_view_parent`) across `remap` and view-compatible `reshape` plus multi-return shared-memory alias checks so writes through computed views update their base array while read-only view chains stay fully fused (`#530`).
  - Added atomic `store_complex_array` and `setitem_complex` lowering so in-place complex updates (`z *= 1j`, etc.) evaluate both real and imaginary components before writing in a single fused loop when disjoint (`#531`).
  - Added deferred `_GatherCheck` bounds validation with zero extra loops for full-domain gathers, `nonzero1d`, and O(1) permutation checks for `argsort`, while flushing checks on partial/unused reads, early returns, and index mutations (`#532`).
- **Refreshed `v1.53.24` release benchmarks & documentation:**
  - Collected fresh matched NVIDIA A100-80GB (22 stages) and 32-core CPU (21 stages) benchmark bundles at `v1.53.24` with `0` failures and regenerated all release figures/SVGs, `README.md`, `docs/release-benchmarks.md`, `docs/performance.md`, and `docs/supported.md`.
  - Highlights: A100 `nanoGPT` small `par.nn.Module` TF32 **`1.964 ms`** (**1.64× faster than `torch.compile SDPA TF32`** `3.221 ms`), A100 `nanoGPT` medium `par.nn.Module` TF32 **`6.039 ms`**, A100 `nanoGPT` large `par.nn.Module` TF32 **`21.624 ms`**, CPU32 `nanoGPT` small `par.nn.Module` **`27.823 ms`** (**1.22× faster than `torch.compile`** `33.980 ms` and **1.13× faster than `JAX jit`** `31.409 ms`), and CPU32 `1-NN` (`par.*`) **`383.6 ms`** (**6.24× faster than Faiss** `2,392.7 ms`, **4.46× faster than Numba** `1,710.7 ms`, and **2.29× faster than `JAX jit` blocked GEMM** `877.4 ms`).

## 1.53.23

- **Array ownership, in-place casts/rank, lazy `assert` messages, `ravel` copy, and read-only `broadcast_to` (#557, fixes #533, #534, #535, #536, #537, #538):**
  - Materialized computed outputs in `parakeet/frontend/elab.py` and `parakeet/frontend/arrays.py` so returned arrays never share mutable buffers with input arrays when aliasing is unsafe (`#533`).
  - Enforced NumPy same-kind casting and rank-matching rules on in-place augmented assignments (`+=`, `*=`, etc.) (`#534`, `#535`).
  - Evaluated `assert cond, msg` message expressions lazily only when `cond` fails (`#536`).
  - Returned a C-contiguous copy from `np.ravel` / `ndarray.ravel` on non-contiguous strided views instead of an aliased strided view (`#537`).
  - Marked `np.broadcast_to` views `readonly = True`, rejecting in-JIT writes and exposing `flags.writeable = False` on returned NumPy views (`#538`).
- **Refreshed `v1.53.23` release benchmarks & documentation:**
  - Collected fresh matched NVIDIA A100-80GB (22 stages) and 32-core CPU (21 stages) benchmark bundles at `v1.53.23` with `0` failures and regenerated all release figures/SVGs, `README.md`, `docs/release-benchmarks.md`, `docs/performance.md`, and `docs/supported.md`.
  - Highlights: A100 `nanoGPT` small `par.nn.Module` TF32 **`2.174 ms`** (**1.24× faster than `torch.compile SDPA TF32`** `2.689 ms`), A100 `nanoGPT` medium TF32 **`5.940 ms`** (`5.674 ms` nvcc), A100 `nanoGPT` large `NumPy functional` TF32 **`20.217 ms`**, CPU32 `nanoGPT` small `par.nn.Module` **`29.925 ms`** (**2.27× faster than `torch.compile`** `67.923 ms` and faster than `JAX jit` `31.914 ms`), and CPU32 `1-NN` (`par.*`) **`337.4 ms`** (**4.61× faster than Numba** `1,554.5 ms`, **3.26× faster than Faiss** `1,098.3 ms`, and **2.03× faster than `JAX jit` blocked GEMM** `686.4 ms`).

## 1.53.22

- **General parallel filtered/masked reductions on CPU and GPU (#517):**
  - Generalized guarded `IndexReduce` (`where=...`) lowering in `parakeet/transforms/lowering.py`, `parakeet/transforms/schedule.py`, and `parakeet/backends/ptx.py` so arbitrary associative/commutative user-defined payloads (both seeded and unseeded, single- and multi-field) execute in parallel across CPU cores and GPU thread blocks via per-chunk/per-thread `valid` tracking rather than falling back to sequential execution.
- **Refreshed `v1.53.22` release benchmarks & documentation audit:**
  - Collected fresh matched NVIDIA A100-80GB (22 stages) and 32-core CPU (21 stages) benchmark bundles at `v1.53.22` with `0` failures and regenerated all release figures/SVGs, `README.md`, `docs/release-benchmarks.md`, `docs/performance.md`, `docs/operators.md`, and `docs/supported.md` (with full docs version/link audit and `mkdocs build --strict` clean).
  - Highlights: A100 `dictionary_columns` (1M rows, static dictionary) **`0.092 ms`** (**2.26× faster than `JAX jit`** `0.208 ms`), A100 `nanoGPT` small `par.nn.Module` TF32 **`1.954 ms`** (**1.69× faster than `torch.compile SDPA TF32`** `3.302 ms`), A100 `nanoGPT` large `NumPy functional` TF32 **`19.974 ms`**, CPU32 `nanoGPT` small `par.nn.Module` **`30.520 ms`** (**1.83× faster than `torch.compile`** `55.890 ms`), and CPU32 `1-NN` (`par.*`) **`350.0 ms`** (**4.65× faster than Numba** `1,627.3 ms` and **3.73× faster than Faiss** `1,305.5 ms`).

## 1.53.21

- **Exclude adaptive CUDA Graph probe steps from `nanoGPT` steady-state benchmark samples (#471, fixes #390):**
  - Updated `benchmarks/nanogpt_bench.py` warmup so adaptive CUDA Graph probe steps run before timed steady-state sampling begins, ensuring clean steady-state latency medians and IQRs.
- **Refreshed `v1.53.21` release benchmarks & documentation:**
  - Collected fresh matched NVIDIA A100-80GB (22 stages) and 32-core CPU (21 stages) benchmark bundles at `v1.53.21` with `0` failures and regenerated all release figures/SVGs, `README.md`, `docs/release-benchmarks.md`, `docs/performance.md`, and `docs/supported.md`.
  - Highlights: A100 `nanoGPT` small `par.nn.Module` TF32 **`2.87 ms`** (**1.78× faster than `torch.compile SDPA TF32`** `5.11 ms`), A100 `nanoGPT` medium `NumPy functional` TF32 **`7.46 ms`** (**1.44× faster than `torch.compile SDPA TF32`** `10.73 ms`, faster than `torch.compile TF32` `7.64 ms`), CPU32 `nanoGPT` small `par.nn.Module` **`32.66 ms`** (**1.75× faster than `torch.compile`** `57.14 ms`, faster than PyTorch eager `32.74 ms`), and CPU32 `1-NN` (`par.*`) **`360.3 ms`** (**4.46× faster than Numba** `1,608.0 ms`, **3.92× faster than Faiss** `1,413.4 ms`, and **2.25× faster than JAX jit blocked GEMM** `810.7 ms`).

## 1.53.20

- **PyTorch `squeeze`/`view`/`flatten`, `einops`, and `opt_einsum` compatibility fixes (#474, fixes #418, #421, #422, #423):**
  - Fixed PyTorch `squeeze`/`view`/`flatten` shape validation and inference edge cases (`parakeet/torch.py`, `parakeet/frontend/arrays.py`, `#418`).
  - Added full `einops` grouped ellipsis, `parse_shape`, `pack`, and `unpack` support (`parakeet/lib/einops_lib.py`, `#421`, `#422`).
  - Added `opt_einsum` `contract_path` and `contract_expression` compatibility (`#423`).
- **Refreshed `v1.53.20` release benchmarks & documentation:**
  - Collected fresh matched NVIDIA A100-80GB (22 stages) and 32-core CPU (21 stages) benchmark bundles at `v1.53.20` with `0` failures and regenerated all release figures/SVGs, `README.md`, `docs/release-benchmarks.md`, `docs/performance.md`, and `docs/supported.md`.
  - Highlights: A100 `nanoGPT` medium `par.nn.Module` TF32 **`6.70 ms`** (**1.34× faster than `JAX jit TF32`** `8.94 ms` and **1.23× faster than `torch.compile SDPA TF32`** `8.26 ms`), A100 `nanoGPT` small `par.nn.Module` TF32 **`2.94 ms`** (**1.70× faster than `torch.compile SDPA TF32`** `5.00 ms`), CPU32 `nanoGPT` small `par.nn.Module` **`30.81 ms`** (**1.92× faster than `torch.compile`** `59.00 ms`), and CPU32 `1-NN` (`par.*`) **`348.2 ms`** (**4.44× faster than Numba** `1,546.7 ms` and **2.64× faster than Faiss** `917.9 ms`).

## 1.53.19

- **pandas, xarray, and nested RaggedArray compatibility fixes (#473, fixes #404, #405, #406, #407):**
  - Fixed pandas `idxmin`/`idxmax` label return semantics and float reduction/`cumsum` `skipna` handling (`parakeet/pandas.py`, `#404`, `#405`).
  - Fixed xarray `NaN` coordinate alignment (`parakeet/xarray.py`, `#406`).
  - Fixed Awkward/Arrow nested ragged boolean selection (`parakeet/arrow.py`, `#407`).
- **Refreshed `v1.53.19` release benchmarks & documentation:**
  - Collected fresh matched NVIDIA A100-80GB (22 stages) and 32-core CPU (21 stages) benchmark bundles at `v1.53.19` with `0` failures and regenerated all release figures/SVGs, `README.md`, `docs/release-benchmarks.md`, `docs/performance.md`, and `docs/supported.md`.
  - Highlights: A100 `nanoGPT` small `par.nn.Module` TF32 **`1.71 ms`** (**1.54× faster than `torch.compile SDPA TF32`** `2.64 ms` and **1.23× faster than `JAX jit TF32`** `2.10 ms`), A100 `nanoGPT` large `batched` TF32 **`20.75 ms`**, CPU32 `nanoGPT` small `par.nn.Module` **`29.60 ms`** (**1.70× faster than `torch.compile`** `50.42 ms`, faster than `JAX jit` `29.82 ms`), and CPU32 `1-NN` (`par.*`) **`442.2 ms`** (**4.12× faster than Numba** `1,823.9 ms` and **3.24× faster than Faiss** `1,433.6 ms`).

## 1.53.18

- **SciPy and NumPy compatibility fixes (#472, fixes #409, #410, #411, #412, #413, #414, #415, #416):**
  - Fixed SciPy upper-triangular Cholesky (`lower=False`) conjugation/layout, QR/`lstsq` output shapes, float32 QR overflow scaling, identity `lfilter` `inf -> NaN` edge handling, empty `logsumexp`, and eager `gamma`/`logit` (`parakeet/scipy.py`).
  - Added NumPy `random` and `convolve` argument/edge guards (`parakeet/lib/numpy_lib.py`).
- **Refreshed `v1.53.18` release benchmarks & documentation:**
  - Collected fresh matched NVIDIA A100-80GB (22 stages) and 32-core CPU (21 stages) benchmark bundles at `v1.53.18` with `0` failures and regenerated all release figures/SVGs, `README.md`, `docs/release-benchmarks.md`, `docs/performance.md`, and `docs/supported.md`.
  - Highlights: A100 `nanoGPT` small `par.nn.Module` TF32 **`1.92 ms`** (**1.68× faster than `torch.compile SDPA TF32`** `3.22 ms` and **1.31× faster than `JAX jit TF32`** `2.52 ms`), A100 `nanoGPT` medium TF32 **`6.58 ms`** (faster than `JAX jit TF32` `7.12 ms`), A100 `nanoGPT` large `batched` TF32 **`19.96 ms`**, CPU32 `nanoGPT` small `par.nn.Module` **`32.73 ms`** (**1.74× faster than `torch.compile`** `56.80 ms`), and CPU32 `1-NN` (`par.*`) **`359.4 ms`** (**4.97× faster than Faiss** `1,785.0 ms` and **4.61× faster than Numba** `1,655.9 ms`).

## 1.53.17

- **Arrow/pandas/AnnData/SciPy silent data fixes, PyTorch `Conv1d` VJP, CPU `flash_monoid`, and `*list` unpacking (#445, fixes #401, #402, #403, #408, #417, #420):**
  - Reject duplicate column names during Arrow struct/table import instead of silently discarding earlier columns (`#401`).
  - Guard Arrow timestamp conversions against silent int64 nanosecond wrap-around (`#402`).
  - Preserve row count (`_num_rows`) alongside `nullable_columns` on zero-column Arrow, pandas, and AnnData tables across `filter`, `take`, `select`, `drop`, `rename`, concatenation, and import (`#403`).
  - Promote unsigned integer coordinates before subtraction in SciPy `cdist` so `uint8` Euclidean distances never wrap modulo 256 (`#408`).
  - Fix VJP cotangent shape handling and parameter indexing for 0-d outputs and compiled `Conv1d` pullbacks (`#417`), and preserve CPU `flash_monoid` `monoidal_tile` metadata (`#420`).
  - Generalized `Elaborator.unpack_star` in `parakeet/frontend/elab.py` to support star-unpacking compile-time `ListVal` across `@par.jit` calls and literals.
- **Refreshed `v1.53.17` release benchmarks & documentation:**
  - Collected fresh matched NVIDIA A100-80GB (22 stages) and 32-core CPU (21 stages) benchmark bundles at `v1.53.17` with `0` failures and regenerated all release figures/SVGs, `README.md`, `docs/release-benchmarks.md`, `docs/performance.md`, and `docs/supported.md`.
  - Highlights: A100 `nanoGPT` small `par.nn.Module` TF32 **`1.94 ms`** (**1.71× faster than `torch.compile SDPA TF32`** `3.32 ms`, faster than `JAX jit TF32` `1.97 ms`), A100 `nanoGPT` large `batched` TF32 **`21.74 ms`**, CPU32 `nanoGPT` small `par.nn.Module` **`43.13 ms`** (**2.32× faster than `torch.compile`** `99.92 ms`), and CPU32 `1-NN` (`par.*`) **`346.1 ms`** (**4.49× faster than Numba** `1,552.5 ms`).

## 1.53.16

- **Per-precision cuBLASLt preferences & 16-candidate heuristic autotuning (#497):**
  - Updated `parakeet/backends/cublas_lt.c` to select per-precision cuBLASLt algorithm preferences (`FP32`, `TF32`, `FP16`, `BF16`, `FP64`) and empirically autotune across up to 16 cuBLASLt heuristic candidates per contraction shape instead of blindly taking candidate 0.
- **Refreshed `v1.53.16` release benchmarks & documentation:**
  - Collected fresh matched NVIDIA A100-80GB (22 stages) and 32-core CPU (21 stages) benchmark bundles at `v1.53.16` with `0` failures and regenerated all release figures/SVGs, `README.md`, `docs/release-benchmarks.md`, `docs/performance.md`, and `docs/supported.md`.
  - Highlights: A100 `nanoGPT` medium TF32 `batched` hit **`6.42 ms`** (**faster than both `torch.compile SDPA TF32`** `6.91 ms` and **`JAX jit TF32`** `7.65 ms` on the same A100 container), A100 `nanoGPT` small `par.nn.Module` TF32 hit **`2.37 ms`** (**1.71× faster than `torch.compile SDPA TF32`** `4.06 ms`), A100 `nanoGPT` large `batched` TF32 narrowed to within **10.5% of `JAX jit TF32`** (`21.63 ms` vs `19.58 ms`), and CPU32 `1-NN` (`par.*`) hit **`357.6 ms`** (**7.49× faster than Faiss** `2,678.3 ms` and **4.57× faster than Numba** `1,633.4 ms`).

## 1.53.15

- **Branchless auto-vectorizable SIMD `float32` transcendentals (`exp`, `tanh`, `log`) (#505):**
  - Added branchless degree-7/11 Horner polynomial helpers (`parakeet_simd_expf`, `parakeet_simd_tanhf`, `parakeet_simd_logf`) in `parakeet/backends/runtime_c.py` and wired them into vectorized C/multicore loops in `parakeet/backends/c.py` so Clang/GCC auto-vectorize `float32` `exp`/`tanh`/`log` across AVX2/AVX-512/NEON instead of falling back to scalar libm calls.
  - Verified accuracy within `<= 4 ULP` across ARM64, x86-64, and Windows with full IEEE edge-case handling (`NaN`, `±inf`, underflow/overflow).
- **Refreshed `v1.53.15` release benchmarks & documentation:**
  - Collected fresh matched NVIDIA A100-80GB (22 stages) and 32-core CPU (21 stages) benchmark bundles at `v1.53.15` with `0` failures and regenerated all release figures/SVGs, `README.md`, `docs/release-benchmarks.md`, `docs/performance.md`, and `docs/supported.md`.
  - Highlights: CPU32 `Black-Scholes` (20M `float32` options) improved **16.6%** single-core (`1,203.9 ms` → **`1,003.7 ms`**) and **13.1%** 32-core (`49.6 ms` → **`43.1 ms`**); CPU32 `nanoGPT` on AVX2 32-core improved across all sizes vs `v1.53.13` (`small` **`28.05 ms`**, **1.97× faster than `torch.compile`** `55.18 ms`; `med` **`298.9 ms`**; `large` **`1,254.3 ms`**, `-15.2%`); A100 `nanoGPT` small TF32 hit **`1.82 ms`** (`batched`, **1.43× faster than `torch.compile SDPA TF32`** `2.60 ms` and **1.14× faster than `JAX jit TF32`** `2.08 ms`).

## 1.53.14

- **Reuse saved `Map` outputs in VJP & general nonlinear dense-GEMM epilogue splitting (#478):**
  - Updated reverse-mode AD (`parakeet/ssa/autodiff.py`) so `Map` pullbacks reuse already-materialized forward `Map` outputs (e.g. `tanh(z)` in GELU/activations and custom user-defined nonlinearities) instead of recomputing them in the backward pass.
  - Generalized `split_dense_epilogue` in `parakeet/transforms/tiling.py` to split arbitrary non-additive floating-point epilogues (not a hardcoded op list) off large dense contractions when vendor BLAS/cuBLASLt is enabled (`blas=True`), while keeping fused compiled tiles intact under `blas=False`.
- **Refreshed `v1.53.14` release benchmarks & documentation:**
  - Collected fresh matched NVIDIA A100-80GB (22 stages) and 32-core CPU (21 stages) benchmark bundles at `v1.53.14` with `0` failures and regenerated all release figures/SVGs, `README.md`, `docs/release-benchmarks.md`, `docs/performance.md`, and `docs/supported.md`.
  - Highlights: A100 `nanoGPT` large `par.nn.Module` TF32 dropped **15.3%** from `23.59 ms` to **`19.97 ms`** (first call **`7.83 s`** vs `torch.compile SDPA` `8.84 s` / `JAX` `7.86 s`), A100 `nanoGPT` medium `batched` TF32 dropped **14.3%** to **`5.34 ms`**, A100 `nanoGPT` small `par.nn.Module` TF32 hit **`1.89 ms`** (**1.60× faster than `torch.compile SDPA TF32`** `3.02 ms`), and CPU32 `nanoGPT` small `par.nn.Module` hit **`17.83 ms`** (**faster than all three baselines**: `torch.compile` `23.09 ms`, PyTorch eager `21.48 ms`, and `JAX jit` `19.44 ms`; CPU32 `large` `par.nn.Module` **`691.1 ms`**).

## 1.53.13

- **FlashAttention transpose-copy elision & materialized logits reuse in cross-entropy backward (#509):**
  - Added general `elide_flash_transpose_copies` pass in `parakeet/transforms/monoid_bwd.py`: forwards single-consumer transpose/copy outputs directly through `o_out_rs` (across CPU fallback, CPU BLAS/micro-GEMM, and GPU `monoidal_gpu.py`) and inlines single-producer `dO` permutation copies into `flash_monoid_bwd` (refreshing CPU tiled BLAS descriptors via `_extract_dense_batched_blas` so both CPU and GPU backends share the same elision).
  - Added `_find_materialized_dot_buf` in `fuse_cce_bwd` so when forward already materializes the logits matrix (`A @ B`), cross-entropy backward reuses that buffer instead of launching a redundant recomputation tile.
- **Refreshed `v1.53.13` release benchmarks & documentation:**
  - Collected fresh matched NVIDIA A100-80GB (22 stages) and 32-core CPU (21 stages) benchmark bundles at `v1.53.13` with `0` failures and regenerated all release figures/SVGs, `README.md`, `docs/release-benchmarks.md`, `docs/performance.md`, and `docs/supported.md`.
  - Highlights: A100 `nanoGPT` large TF32 `batched` dropped **6.3%** from `20.849 ms` to **`19.526 ms`** (first call **`5.81 s`** vs `torch.compile SDPA` `8.10 s` / `JAX` `7.94 s`), A100 `nanoGPT` medium TF32 `par.nn.Module` improved to **`5.830 ms`** (first call **`4.09 s`**), A100 `nanoGPT` small TF32 `batched` hit **`1.971 ms`** (**1.36× faster than `torch.compile SDPA TF32`** `2.688 ms`, faster than `JAX jit TF32` `2.068 ms`), and CPU32 `nanoGPT` large `par.nn.Module` narrowed further to `1.21×` PyTorch eager (`1,479.7 ms` vs `1,225.9 ms`; `small` **`35.07 ms`**, **1.64× faster than `torch.compile`** `57.38 ms`).

## 1.53.12

- **General direct-fold loop interchange & row-partitioned parallel CPU column reductions (#504):**
  - Extended `should_interchange` in `parakeet/transforms/tiling.py` to scan `Fold.value` expressions directly (not only statement-level loads) and allow broadcast reduction-axis loads for 1-D maps over `>= 2`-D reductions without interfering with 2-D/3-D GEMM recognition.
  - Added general row-partitioned parallel accumulation for arbitrary associative and commutative user-defined folds (seeded and unseeded, identity or non-identity `init`, inferred via `analyze_fold_monoid` rather than hardcoded op allowlists) so wide multi-column reductions use all CPU cores in row-major order.
- **Refreshed `v1.53.12` release benchmarks & documentation:**
  - Collected fresh matched NVIDIA A100-80GB (22 stages) and 32-core CPU (21 stages) benchmark bundles at `v1.53.12` with `0` failures and regenerated all release figures/SVGs, `README.md`, `docs/release-benchmarks.md`, `docs/performance.md`, and `docs/supported.md`.
  - Highlights: A100 `nanoGPT` small `par.nn.Module` TF32 **`1.952 ms`** (**1.35× faster than `torch.compile SDPA TF32`** `2.638 ms`, matching `JAX jit TF32` `1.948 ms` at `4.167 s` first call), A100 `nanoGPT` medium TF32 **`6.140 ms`** (`4.006 s` first call), A100 `nanoGPT` large TF32 **`20.849 ms`** (`NumPy functional`, `4.886–5.753 s` first call vs `torch.compile` `8.917 s` / `JAX` `7.384 s`), A100 `nanoGPT` large FP32 **`51.405 ms`** (faster than PyTorch eager `52.662 ms`), CPU32 `1-NN` (`par.*`) **`387.3 ms`** (4.38× faster than Faiss `1,694.6 ms`), and CPU32 `Sinkhorn` **`953.2 ms`**.

## 1.53.11

- **General CPU tiled `MonoidalTilePlan` forward/backward lowering with mask-tile pruning & compiled SIMD micro-GEMM (#506, #510):**
  - Enabled general CPU tiled lowering for `flash_monoid` forward (removing the `mask_buf` rejection so arbitrary boolean mask buffers — causal, sliding-window, block-sparse, padding — prune masked tiles) with adaptive `(BM=64, BN=64)` tiling for short masked sequences (`N <= 512`) and `(BM=128, BN=256)` for long sequences (`N > 512`).
  - Added general CPU tiled lowering for `flash_monoid_bwd` (`_lower_cpu_tiled_flash_bwd`, parallelized across `(B, H)` with zero atomics and IEEE `0*NaN` finiteness guards).
  - Added a compiled SIMD 4×4 / 4×N register-blocked `parakeet_micro_gemm_f32`/`f64` (`@micro_gemm_acc`) kernel in `parakeet/backends/runtime_c.py` so pure-compiled (`blas=False`) execution also runs tiled contractions without vendor BLAS.
  - Isolated the CUDA simulator 1-D residency regression test in a subprocess (`#510`).
- **Refreshed `v1.53.11` release benchmarks & documentation:**
  - Collected fresh matched NVIDIA A100-80GB (22 stages) and 32-core CPU (21 stages) benchmark bundles at `v1.53.11` with `0` failures and regenerated all release figures/SVGs, `README.md`, `docs/release-benchmarks.md`, `docs/performance.md`, and `docs/supported.md`.
  - Highlights: CPU32 `nanoGPT` large `par.nn.Module` improved relative to PyTorch eager from `1.63×` (`v1.53.10`) to `1.37×` (`1,515 ms` vs `1,109 ms`), CPU32 `causal` attention (`T=4096`) `323.6–324.9 ms`, A100 `nanoGPT` small `par.nn.Module` TF32 **`2.196 ms`** (**1.53× faster than `torch.compile SDPA TF32`** `3.370 ms`), A100 `nanoGPT` medium `par.nn.Module` TF32 **`6.253 ms`** (first call **`4.792 s`** vs `torch.compile` `8.636 s` / `JAX` `9.199 s`), and `0` failures across all 22 A100 and 21 CPU32 stages.

## 1.53.10

- **Hoist 1-D invariant reductions out of `IndexMap` & O(N) associative rolling-window scans (#482, #503, fixes #442, #470, #485, #486, #487):**
  - Eliminated quadratic recomputation in single-row softmax and similar 1-D invariant-reduction patterns by hoisting inner reductions out of `IndexMap` via `split_invariant_map` (`#442`), keeping hoisted 0-used-axis reductions device-resident on GPU inside 1-element parallel `IndexMap` buffers so host-device transfers stay at zero (`#503`).
  - Added general O(N) associative rolling-window prefix/suffix (van Herk / Gil-Werman) lowering for wide windows (`#470`) with exact pandas missing-window / NaN and variance semantics (`#485`, `#486`) and adaptive short-window dispatch (`#487`).
- **Refreshed `v1.53.10` release benchmarks & documentation:**
  - Collected fresh matched NVIDIA A100-80GB (22 stages) and 32-core CPU (21 stages) benchmark bundles at `v1.53.10` with `0` failures and regenerated all release figures/SVGs, `README.md`, `docs/release-benchmarks.md`, `docs/performance.md`, and `docs/supported.md`.
  - Highlights: A100 `nanoGPT` small `par.nn.Module` TF32 **`1.946 ms`** (**1.68× faster than `torch.compile SDPA TF32`** `3.264 ms`; CPU32 `27.528 ms` = **1.77× faster than `torch.compile`** `48.793 ms`), A100 `nanoGPT` medium TF32 **`6.220 ms`**, A100 `nanoGPT` large TF32 **`23.274 ms`** (first call **`5.554 s`** vs `torch.compile` `10.877 s` / `JAX` `10.366 s`), CPU32 `causal` attention **`295.2–300.8 ms`** (A100 `par.*` `14.807 ms`), CPU32 `split`-finding **`3.910–4.224 ms`**, CPU32 `Sinkhorn` **`903.9 ms`**, and CPU32 `Time-Series Rolling + EWM` (500k rows) **`1.889 ms`** (**9.5× faster than pandas** `17.930 ms`).

## 1.53.9

- **Generalized data-parallel graph analysis, reduction fusion, scheduling & injective scatter promotion beyond op allowlists (#481, fixes #483, #484):**
  - Removed hardcoded op-name (`"add"`, `"mul"`, `"min"`, `"max"`) allowlists from algebraic graph marginal-reduction matching, sibling reduction fusion, small-axis reduction fusion, scheduling, and scatter promotion/bufferization — inferring associativity, commutativity, and identities strictly from general IR analysis (`analyze_combiner_ir` / `analyze_fold_monoid`).
  - Separated destination injectivity proof from combiner identity elision in scatter promotion so arbitrary user-defined multi-field or order-sensitive folds promote to lock-free maps when destinations are provably disjoint, while preserving exact floating-point IEEE-754 semantics (`NaN` / signed zero) and captured outer loop indices (`#483`, `#484`).
- **Refreshed `v1.53.9` release benchmarks & documentation:**
  - Collected fresh matched NVIDIA A100-80GB (22 stages) and 32-core CPU (21 stages) benchmark bundles at `v1.53.9` with `0` failures and regenerated all release figures/SVGs, `README.md`, `docs/release-benchmarks.md`, `docs/performance.md`, and `docs/supported.md`.
  - Highlights: CPU32 `1-NN` (`par.*`) **`367.1 ms`** (**4.26× faster than Faiss** `1,564.0 ms`, **1.85× faster than JAX blocked GEMM** `679.9 ms`), A100 `causal` attention `par.*` **`14.969 ms`** (**1.50× faster than JAX causal SDPA** `22.404 ms`; CPU32 `434.1 ms` = **4.66× faster than JAX** `2,025.2 ms`), A100 `Sinkhorn` **`26.640 ms`** (CPU32 `968.9 ms` = **23.2× faster than SciPy** `22,461.4 ms`, faster than Numba `1,045.9 ms` and JAX `1,709.9 ms`), and `0` regressions across all 22 A100 and 21 CPU32 stages.

## 1.53.8

- **Holistic pandas & xarray label alignment, collision-free composite keys, concat & numerical semantics (#447–#461, #490):**
  - Replaced overflowing integer key packing in `pandas` `groupby` and `drop_duplicates` with collision-free composite key factorization so >256 distinct keys are preserved without silent collisions (`#447`, `#453`).
  - Centralized index/label alignment across `Series`/`DataFrame` assignment, boolean selection, `concat` (label appending and column reconciliation), `merge`/`join`, `reindex`, and `idxmax`/`idxmin` (`#448`–`#452`, `#454`–`#457`).
  - Fixed `xarray` `sel(method="nearest")` coordinate lookup (`#458`), widened `xarray` `mean` count accumulation to avoid float16 overflow (`#459`), and fixed `xarray` alignment and reduction edge cases (`#460`, `#461`).
- **Refreshed `v1.53.8` release benchmarks & documentation:**
  - Collected fresh matched NVIDIA A100-80GB (22 stages) and 32-core CPU (21 stages) benchmark bundles at `v1.53.8` with `0` failures and regenerated all release figures/SVGs, `README.md`, `docs/release-benchmarks.md`, `docs/performance.md`, and `docs/supported.md`.
  - Highlights: A100 `causal` attention `par.*` improved to **`14.725 ms`** (**1.52× faster than JAX causal SDPA** `22.424 ms`; CPU32 `447.6 ms` = **5.17× faster than JAX** `2,312.4 ms`), CPU32 `1-NN` (`par.*`) **`408.5 ms`** (**2.78× faster than Faiss** `1,135.7 ms`, **1.78× faster than JAX blocked GEMM** `726.4 ms`), A100 `Sinkhorn` **`26.935 ms`** (CPU32 `987.7 ms` = **26.1× faster than SciPy** `25,734 ms`), and `0` regressions across all 22 A100 and 21 CPU32 stages.

## 1.53.7

- **Arrow logical schema preservation, aliased stream reuse & stateful FASTQ framing (#462–#469, #489):**
  - Preserved Arrow column logical types (`list<uint8>`), declared field nullability across zero-null batches, offset widths, row counts on zero-column tables, and dictionary metadata across import, slicing, concatenation, and IPC export (`#462`, `#463`, `#464`, `#465`, `#466`).
  - Adapted one-shot Arrow `RecordBatchReader` inputs once per JIT call and reused the adapted value across aliased parameters (`#467`).
  - Made BGZF/FASTQ record framing stateful across arbitrary slab boundaries and normalized `CRLF`/`LF` line endings so base counts and quality sums are invariant to slab size and line-ending format (`#468`, `#469`).
- **Refreshed `v1.53.7` release benchmarks & documentation:**
  - Collected fresh matched NVIDIA A100-80GB (22 stages) and 32-core CPU (21 stages) benchmark bundles at `v1.53.7` with `0` failures and regenerated all release figures/SVGs, `README.md`, `docs/release-benchmarks.md`, `docs/performance.md`, and `docs/supported.md`.
  - Highlights: CPU32 `1-NN` (`par.*`) improved to **`350.3 ms`** (**3.54× faster than Faiss** `1,238.7 ms`, **2.09× faster than JAX blocked GEMM** `731.6 ms`), A100 `Sinkhorn` **`26.45 ms`** (CPU32 `987.4 ms`), A100 `causal` attention `par.*` **`15.07 ms`** (**1.57× faster than JAX causal SDPA** `23.65 ms`; CPU32 `382.1 ms` = **4.59× faster than JAX** `1,753.5 ms`), and `0` regressions across all 22 A100 and 21 CPU32 stages.

## 1.53.6

- **Holistic PyTorch numerical semantics & public derivative parity (#426–#433, #435–#441, #488):**
  - **Public derivative rules & autograd parity:** Preserved exact PyTorch boundary derivatives for `relu` (`0` at `0`), `clamp` (`0` outside bounds, `1` on bounds), `sigmoid`/`silu` overflow-safe backward (finite `0` gradient at `x = -100` instead of `NaN`), and tie-splitting (`0.5 / 0.5`) for binary `torch.maximum`/`torch.minimum`; preserved per-output `requires_grad` across `detach()` in the Torch autograd bridge (`#426`, `#427`, `#432`, `#433`, `#441`).
  - **Numerical widening & dtype preservation:** Widened accumulation and preserved output dtypes across `layer_norm`, `group_norm`, `rms_norm` (including exact `finfo(dtype).eps` default), `log_softmax`, `softmax` (scalar and empty tensors), and `scaled_dot_product_attention` (float16 overflow-free online softmax + zero-key handling); fixed `int8` truncating division (`-128 // 2`), empty-dim `amax`/`amin`, scalar branches in `torch.where`, and integer inputs to `exp`/`tanh` (`#428`–`#431`, `#435`–`#440`).
- **Refreshed `v1.53.6` release benchmarks & documentation:**
  - Collected fresh matched NVIDIA A100-80GB (22 stages) and 32-core CPU (21 stages) benchmark bundles at `v1.53.6` with `0` failures and regenerated all release figures/SVGs, `README.md`, `docs/release-benchmarks.md`, `docs/performance.md`, and `docs/supported.md`.
  - Highlights: CPU32 `1-NN` (`par.*`) improved to **`358.9 ms`** (2.25× faster than Faiss `806.1 ms`, 2.55× faster than JAX blocked GEMM `916.9 ms`), A100 `Sinkhorn` **`26.50 ms`** (CPU32 `859.8 ms`), A100 `nanoGPT` small TF32 **`2.37 ms`** (**1.70× faster than `torch.compile SDPA`** `4.02 ms`, faster than `JAX jit` `2.55 ms`), `nanoGPT` medium TF32 PTX **`6.32 ms`** (matching `torch.compile` `6.32–6.37 ms` and faster than `JAX jit` `7.36 ms` on the full suite), and `0` regressions across all 22 A100 and 21 CPU32 stages.

## 1.53.5

- **Float32 underflow soundness in algebraic associativity proofs & NumPy/Torch compatibility fixes (#396–#400, #419, #434):**
  - Hardened IEEE-754 interval range analysis in `parakeet/transforms/algebraic_properties.py` so float32/float16/bfloat16 subnormal underflow to zero (e.g. `exp(-110)` in `float32`) is never treated as strictly positive, eliminating false associativity proofs on guarded combiners (`#396`).
  - Fixed `np.median` NaN propagation, integer midpoint overflow, and multi-dimensional flattening (`#397`), `np.var` / `np.std` negative-denominator & 0-D `ddof` handling (`#398`), `np.argmax`/`np.argmin(..., axis=None, keepdims=True)` shape preservation (`#399`), `np.diff` negative-order validation (`#400`), and `torch.nn.functional` compatibility (`#419`).
- **Refreshed `v1.53.5` release benchmarks & documentation:**
  - Collected fresh matched NVIDIA A100-80GB (22 stages) and 32-core CPU (21 stages) benchmark bundles at `v1.53.5` with `0` failures and regenerated all release figures/SVGs, `README.md`, `docs/release-benchmarks.md`, `docs/performance.md`, and `docs/supported.md`.
  - Highlights: CPU32 `1-NN` improved to `389.8–425.6 ms` (3.0–5.0× faster than Faiss/Numba/PyKeOps), CPU32 tiled `1024×1024` matmul `6.41 ms` (ahead of NumPy BLAS `6.51 ms`), A100 `causal` attention `par` `14.91 ms` (1.60× faster than `JAX jit causal SDPA` `23.90 ms`), and A100 GPU showcase kernels (`Black-Scholes` `28.84 ms`, `Julia` `18.18 ms`, `n-body` `3.83 ms`, `heat` `26.52 ms`) all 0 regressions.

## 1.53.4

- **Promote strictly injective mixed-radix `IndexScatter`s to lock-free `IndexMap`s (#365, #387):**
  - Generalized `parakeet/transforms/normalize.py::promote_injective_scatters` using `IndexFacts` mixed-radix stride/extent injectivity proofs (`sum_k i_k * S_k` strictly injective over domain extents) so strictly injective scatter-adds (such as backward attention `Q`/`K`/`V` reshape-transpose gradient write-backs) lower directly to lock-free `IndexMap`s instead of atomic `IndexScatter` kernels.
  - Eliminates atomic contention and redundant scatter launches in `nanogpt` large (bringing `A100 launches/step` down to `289` batched / `262` `nn.Module`, down from `307` in `v1.53.2`).
- **Refreshed `v1.53.4` release benchmarks & documentation:**
  - Collected fresh matched NVIDIA A100-80GB (22 stages) and 32-core CPU (21 stages) benchmark bundles at `v1.53.4` with `0` failures and regenerated all release figures/SVGs, `README.md`, `docs/release-benchmarks.md`, `docs/performance.md`, and `docs/supported.md`.
  - Highlights on A100-80GB: `nanogpt` medium `par.nn.Module` TF32 reached **`6.58 ms`** (faster than both `torch.compile SDPA TF32` `6.62 ms` and `JAX jit TF32` `6.66 ms` at `5.61 s` vs `10.31 s` / `8.58 s` first call), `nanogpt` small TF32 batched reached **`2.27 ms`** (**1.71× faster than `torch.compile SDPA TF32`** `3.90 ms`), and `nn` / `rbf` / `causal` / `split` / `cce` / `sinkhorn` / `torch_interop` all 0 regressions.

## 1.53.3

- **Direct strided `dQ`/`dK`/`dV` output emission in `flash_monoid_bwd` (#365, #386):**
  - Promoted bijective mixed-radix affine scatter-backs in `parakeet/transforms/monoid_bwd.py::fuse_flash_bwd` directly into strided output layouts (`dq_out_*`, `dk_out_*`, `dv_out_*` in `MonoidalTilePlan.aux_exprs`) across CPU, scalar GPU (CUDA/Metal), and Tensor Core MMA (`parakeet/backends/monoidal_gpu.py::_emit_flash_bwd_out_layout`).
  - Added full aliasing guards for shared inputs/outputs (e.g. `attn(x, x, x)`) and residual gradient accumulation (`*_out_accum = 1` -> `+=`).
  - Eliminates all 18 temporary `fb_dv`/`fb_dk`/`fb_dq` allocations, 18 memsets, and 18 post-tile transpose-add kernels in `nanogpt` large (`216 MiB` VRAM + `~648 MiB/step` HBM traffic).
  - Added 10 unit tests in `tests/test_flash_bwd_strided_output.py`.
- **Refreshed `v1.53.3` release benchmarks & documentation:**
  - Collected fresh matched NVIDIA A100-SXM4-80GB (22 stages) and 32-core CPU (21 stages) benchmark bundles at `v1.53.3` with `0` failures and regenerated all release figures/SVGs, `README.md`, `docs/release-benchmarks.md`, `docs/performance.md`, and `docs/supported.md`.
  - Highlights on A100-80GB: `nanogpt` large TF32 batched dropped to **`20.45 ms`** (down from `21.61 ms` in `v1.53.1` and `22.60 ms` in `v1.53.0`; `nn.Module` dropped from `25.24 ms` to **`21.23 ms`**, **-15.9%**), `nanogpt` medium `nn.Module` TF32 dropped to **`5.89 ms`** (matching JAX JIT `5.89 ms` with `4.06 s` vs `6.88 s` compile), and `nanogpt` small TF32 batched dropped to **`1.69 ms`** (**1.23× faster than JAX JIT** `2.07 ms` and **1.51× faster than `torch.compile`** `2.55 ms`).

## 1.53.2

- **General alias-safe read-only identity-copy elision (#365, #385):**
  - Added `elide_identity_copies` in `parakeet/transforms/normalize.py` using `IndexFacts.same_expr` and `BufferInfo.may_alias` to elide redundant flat copy `IndexMap`s (`dst[i] = src[i]` where `dst` is local, read-only after creation, does not escape, and `src` is not mutated during `dst`'s lifetime) and relocate early `Release(src)` past the last consumer of `dst`.
  - Eliminates both flat backward layout-copy loops in the outlined transformer block of `nanogpt` large (`720 MiB/step` HBM traffic, 12 kernel launches, and `60 MiB` scratch VRAM) while preserving escaping `.copy()` isolation (`#360`).
  - Added 10 regression tests in `tests/test_identity_copy_elision.py` covering alias safety, escaping copies, shape mismatches, early-release relocation, and mini-nanoGPT parity under `PARAKEET_VERIFY=1 PARAKEET_VERIFY_ANALYSIS=1`.
- **Refreshed `v1.53.2` release benchmarks & documentation:**
  - Collected fresh matched NVIDIA A100-SXM4-80GB (22 stages) and 32-core CPU (21 stages) benchmark bundles at `v1.53.2` with `0` failures and regenerated all release figures/SVGs, `README.md`, `docs/release-benchmarks.md`, `docs/performance.md`, and `docs/supported.md`.
  - Highlights on A100-80GB: `nanogpt` medium TF32 batched dropped from `7.01 ms` to `6.02 ms` (**14.2% faster**), `causal` attention `par` `15.05 ms` (down from `15.69 ms`), and `nn` / `rbf` / `cce` / `sinkhorn` / `torch_interop` all 0 regressions.

## 1.53.1

- **Intermediate-NaN soundness & general IEEE-754 `FloatRange` interval domain (#380, #382):**
  - Fixed false associativity proofs on floating-point combiners that produce intermediate `NaN` from infinite inputs (e.g., `a - a`, `a * 0`, `a / a`, or overflowed `(a + a) - (a + a)`), ensuring all 4,096 scan prefixes and 131,072-element reductions agree with sequential evaluation on both `c` and `multicore`.
  - Replaced the fixed 5-level finiteness lattice with a general, dtype-exact IEEE-754 interval + NaN abstract domain (`FloatRange(lo, hi, may_nan)`) in `parakeet/transforms/algebraic_properties.py` covering `float16`, `bfloat16`, `float32`, and `float64`, widened sentinel discovery through arithmetic operations, and generalized non-positivity tracking via subset monotonicity.
  - Seeded `TinyNet`'s `par.nn.Linear` initialization RNG in `tests/test_phase3_pytree_mru.py` to eliminate random-init CI flakes.
- **Zero-allocation `BufferInfo.may_alias` compile-time speedup (#383):**
  - Optimized `BufferInfo.may_alias` (`parakeet/transforms/analysis.py`) and `buffers_may_alias` (`parakeet/transforms/fusion.py`) with C-level `isdisjoint` / `<=` fast paths and precomputed `_alias_roots` / `_local_or_disjoint` caches, reducing fresh-process nanoGPT large compile time by ~0.20 s with identical lowered IR.
- **Exact FP32 split-K reduction precision in cuBLASLt (#384):**
  - Restricted `CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK` in `parakeet/backends/cublas_lt.c` to `CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE` so half-precision (`float16`/`bfloat16`) cuBLASLt GEMMs never lose accuracy via `INPLACE` or `OUTPUT_TYPE` split-K partial reductions (0 / 131,072 mismatches on A100 `half_contractions`).
- **Refreshed `v1.53.1` release benchmarks & documentation:**
  - Collected fresh matched NVIDIA A100-SXM4-80GB (22 stages) and 32-core CPU (21 stages) benchmark bundles at `v1.53.1` with `0` failures and regenerated all release figures/SVGs, `README.md`, `docs/release-benchmarks.md`, `docs/performance.md`, and `docs/supported.md`.
  - Highlights on A100-80GB: `nanogpt` large TF32 batched `21.61 ms` (down from `22.60 ms` in `v1.53.0`; `5.95 s` compile, and `4.93 s` for `nn.Module` — faster cold compile than both `torch.compile` and `jax.jit`), `causal` attention `15.69 ms` (`par`), and `torch_interop` `half_contractions` 100% exact.

## 1.53.0

- **Direct 5-op Value-SSA emission & SSA-native middle-end (#301, #253, #266, #351, #358, #364, #378):**
  - Frontend elaboration emits the 5-op value-level SSA IR (`Map`, `Reduce`, `Recur`, `Expand`, `Scatter`) directly via `DirectSSAEmitter`, retiring `parakeet/ssa/lift.py`.
  - Added the SSA analysis module (`parakeet/ssa/analysis.py`), general expanding-map rematerialization, exact shape/count verification on `Alloc` + `IndexMap`/`IndexScan` fusion (preserving full `np.concatenate` buffer shapes on CPU and CUDA), restored SIMD reduction pragmas in SSA loop lifting, and fixed Sinkhorn online-LSE GPU tiling and `DirectSSAEmitter` `id()` reuse in `jacfwd`.
- **Unified tiled streaming monoids & generalized GPU pairwise scores (#301, #352):**
  - Consolidated pairwise fold tiling into unified rectangular streaming monoids supporting arbitrary user-defined associative combiners and general pairwise score expressions on CPU and CUDA.
- **Checkpointed hyperplane-band VJP for N-D recurrences (#116, #353):**
  - Implemented `O(sqrt(span))` checkpointed hyperplane-band reverse-mode autodiff for scalar-returning N-D `ssa.Recur` stencils/DP recurrences.
- **Generalized data-parallel algebraic analysis & `AlgebraicSignature` (#355, #366–#368, #371–#373, #377, #379):**
  - Added `par.algebraic_signature(...)` and `Specialization.algebraic_signature` for post-specialization algebraic type inspection with qualified exactness, caveats, monoid/semilattice classification, identity/absorbing elements, and counterexamples.
  - Hardened floating-point combiner analysis with extended-IEEE `±inf`/`NaN` sentinels, a 5-level finiteness lattice, NaN-sound float comparison and `isfinite`/`isinf`/`isnan` sentinel propagation (preserving nonnegative zero-vs-positive splits for Welford and guarded online-LSE/FlashAttention), non-float gating of `_normalize_minmax_select` in `tile_scan`, and linear `O((|defs| + |exprs|) * |tags|)` memoized sentinel discovery on reconvergent DAGs.
- **Complete `einsum`, `tensordot`, `einops`, `opt_einsum` adapters & correctness fixes (#280, #281, #350, #354, #356, #357, #359–#361, #369–#371, #374–#376, #379):**
  - Added full `np.einsum` ellipses/diagonals/casting policy enforcement, `np.tensordot`, `par.einops` + optional `einops`/`opt_einsum` hooks, and per-specialization nanoGPT attribution.
  - Fixed unary non-contracting `np.einsum` writable views (including computed arrays via `force_inplace`), independent scalar returns for rank-zero `np.einsum("->", x)`, `[0, 52)` integer-subscript bounds, `.copy()` buffer aliasing in `bufferize`, narrowing integer cast preservation in terminal scan elimination, lazy `count_ssa_uses` reuse, polymorphic MRU dispatch, and A100 Jacobi/Kabsch kernel regressions (`#344`–`#348`).
- **Refreshed `v1.53.0` release benchmarks & documentation:**
  - Collected matched NVIDIA A100-SXM4-80GB (22 stages) and 32-core CPU (21 stages) release bundles at `v1.53.0` with `0` failures and regenerated all release charts/SVGs, `docs/release-benchmarks.md`, `docs/performance.md`, `docs/supported.md`, `docs/autodiff.md`, `docs/wrappers.md`, and `docs/algebra.md`.
  - Highlights vs `v1.52.0` on A100-80GB: `jacobi_2d_1024` (NumPy) `10.46 -> 0.48 ms` (**21.7× faster**), `kabsch_rmsd_2000x128` (`par.map`) `12.04 -> 0.77 ms` (**15.6× faster**), `dictionary_columns` (pandas Categorical) `3.52 -> 0.78 ms` (**4.5× faster**), `merge_asof_200k` `3.22 -> 1.03 ms` (**3.1× faster**), `lorenz_suite_gpu` (NumPy) `26.25 -> 11.41 ms` (**2.3× faster**), `nanogpt` large TF32 `28.06 -> 20.81 ms` (`nn.Module`, **25.8% faster**) / `27.94 -> 22.60 ms` (batched, **19.1% faster**), and `sinkhorn` `27.01 -> 26.40 ms`. On 32-core CPU: `ewm_expanding_500k` `44.83 -> 6.77 ms` (**6.6× faster**), `merge_asof_200k` `6.65 -> 1.98 ms` (**3.4× faster**), `patro_longread_rna` `3.60 -> 1.08 ms` (**3.3× faster**), `contact_map_4096` `9.03 -> 2.98 ms` (**3.0× faster**), and `jacobi_2d_1024` `23.65 -> 11.54 ms` (**2.05× faster**).

## 1.52.0

- **nanoGPT & GPU compiled-path speedups (Phases 1–6: #312, #331, #332, #339, #341, #342):**
  - **Direct PTX & map/reduction kernels:** Added Direct PTX `v4.f32` (`ld.global.nc.v4.f32` / `st.global.v4.f32`) vectorization across flat and chunk grid-stride maps, hoisted loop-invariant 32-bit/power-of-2 fast divmod descriptors across maps and reduction unraveling, `ld.global.nc` + basic-block CSE on provably disjoint read-only buffers, `const __restrict__` on CUDA kernel pointers, and 34/34 coalesced grid-stride map lowering. Direct PTX now outperforms NVRTC on pure GPU time across `small` and `large` nanoGPT (`blas=True` and `blas=False`).
  - **Compiled GEMM & FlashAttention kernels:** Added TF32 `ldmatrix.sync.aligned.m8n8.x4.shared.b16` + in-place `cvt.rna.tf32.f32`, piecewise `cp.async` 16-byte transfers, multi-output Split-K reductions, generalized `float2` vectorized fused GEMM epilogues, register-shuffle `P @ V` FlashAttention forward (`52 KiB` SMEM, 3 blocks/SM), register-blocked FP32 FlashAttention backward (nearly 2× faster on A100), and `bm=32, bn=64` 4-warp register-direct TF32 FlashAttention backward.
  - **CUDA Graph & runtime dispatch:** Fixed period-2 graph pool slot aliasing, eliminated per-call Python argument marshaling overhead (`_fast_args`), routed dense GEMMs cleanly through cuBLASLt child graph nodes (with accurate `dev.launches` accounting), and kept lazy 0-d reshaped reductions device-resident across split-VJP forward/backward with zero host transfers.
  - **Measured Modal A100-80GB nanoGPT training:** `small` TF32 dropped from `75–80 ms` to **`1.847 ms`** (`blas=True`) / **`1.772 ms`** (min **`1.698 ms`**, pure compiled `blas=False`) — 1.68× faster than `torch.compile` and within 3.4% of `jax.jit`; `large` TF32 reaches **`19.05 ms`** (`24.34 ms` pure compiled `blas=False`) on A100-SXM4-80GB with 0 parity failures.
- **General user-defined data-parallel payloads & compiler soundness (#324, #327, #328, #329, #330, #333, #334, #340):**
  - Enforced the architectural invariant that every data-parallel operator (`Map`, `Reduce`, `Recur`, `Expand`, `Scatter`, `par.reduce`, `par.scan`, `par.scatter_reduce`, `par.map`) accepts arbitrary user-defined callables, expression trees, and multi-field state, deriving associativity, commutativity, idempotence, distributivity, and identities from general IR analysis (`analyze_combiner_ir`).
  - Added general scalar and multi-field scatter combiners, forward/reverse autodiff through custom scatter combiners (including captured array reads), out-of-core streaming scatter chunking, arbitrary tuple-seed reductions/scans, nested tuple `par.map` outputs, and removed the 64-field fold state cap.
  - Fixed soundness edge cases across pairwise tiling (non-associative subtraction folds), log-sum-exp scale AD, zero-factor product scatter gradients, GPU argmin tie-breaking, signed-weight parallel scan associativity, `-inf` sentinel fold AD, `float32`/`uint8` identity inference, filtered fold pullback assertions, strict FP32 `tanhf` precision (`tanh.approx.f32` gated on `tensor_cores=True`), `DeviceArray` subclass `_fast_args`, and 0-d reshaped split-VJP outputs.
- **Refreshed `v1.52.0` release benchmarks & documentation:** Regenerated matched NVIDIA A100-80GB (22 stages) and 32-core CPU (21 stages) benchmark bundles (`0` arm failures), all release charts/SVGs, `docs/release-benchmarks.md`, and `docs/performance.md`.

## 1.45.0

- **Unified `ExecutionEngine` runtime (`parakeet/runtime/engine.py`) (#297):** Introduces inspectable `ExecutionMode` (`DIRECT`, `CHUNKED_1STREAM`, `CHUNKED_2STREAM`), `PressureStep`, `VendorWorkspaceEstimate`, `ExecutionPlan`, `ExecutionEngine`, and `get_execution_engine()`, coordinating live-VRAM budgeting, compiled-kernel + chunk-shape `VendorLibRegistry` decisions (with authoritative 32 MiB `cuBLASLt` workspace accounting and zero workspace when compiled CUDA kernels attach no `dense_gemm`), roofline-gated 2-stream CUDA H2D / Compute / D2H overlap (`TwoStreamChunkPipeline`), smooth live-VRAM pressure degradation (`EVICT_IDLE_ARENAS → DROP_TO_1STREAM → SHRINK_CHUNK → RAISE_MEMORY_ERROR`) with chunk remeasurement on 2-stream → 1-stream handoffs, live-updated 2D tiled plans, and O(1) `last_plan` refresh on warm direct cache hits.
- **4-pillar documentation, Execution Engine graphical abstract & 5-library homepage (#297):** Organizes navigation into **Guide**, **Compiler**, **Execution Engine**, and **Library Adapters** (split into Data Adapters vs Operation Adapters), adds `docs/execution-engine.md` (including the lazy/on-disk runtime descriptor architecture boundary) and `docs/assets/diag-execution-engine.svg`, updates the homepage examples to showcase all five end-to-end supported libraries (**NumPy | SciPy | pandas | PyTorch | xarray**), and adds pure-NumPy 2 `screen_compounds` to `examples/bio_gallery.py` and `docs/bioinformatics.md`.
- **Legacy `pk_` / `PK_` / `PkCu` symbol cleanup (#296):** Renames all legacy internal C/CUDA/PTX/Metal/Python `pk_` / `PK_` / `PkCu` symbols across 47 files to `parakeet_` / `PARAKEET_` / `ParakeetCu`, with `parakeet.clear_cache()` recognizing both current `parakeet_*` and pre-upgrade `pk_*` cached modules.

## 1.44.1

- **CUDA memory-budget cache safety & GPU error-path heap safety (#295):**
  - Restores the `not report.unknown_allocs` guard before caching `spec._auto_peak_cache` in `parakeet/transforms/memory_budget.py` so dynamic-size allocations (e.g. `np.arange(x[0])`) never cache a small static footprint.
  - Scopes the 50 ms `query_cuda_mem_info_fast` cache in `parakeet/backends/cuda.py` / `parakeet/backends/cuda_rt.py` (`parakeet_cu_current_ctx`) to the active CUDA context, always falling back to live `cuMemGetInfo` on context switches or unknown context identity.
  - Propagates pending GPU sync/flush errors cleanly back to host `rt->err_code` (`parakeet/backends/device.py`, `parakeet/backends/runtime_c.py`) so failed pre-pass kernels immediately abort subsequent allocations and launches, and publishes content-addressed `.dylib`/`.so` cache files atomically via `os.link` (`parakeet/backends/toolchain.py`, `parakeet/backends/cuda.py`).

## 1.44.0

- **Automatic live-VRAM CUDA memory budgeting (`memory_budget="auto"`) & docs cleanup (#282):** Enables `config.memory_budget = "auto"` by default on CUDA, querying live `cuMemGetInfo` (`parakeet_cu_mem_info`) and targeting 80% of free VRAM while keeping hot arenas and CUDA Graphs untouched whenever a workload fits. Tightens `unknown_allocs` enforcement and `FootprintReport.additional_peak_bytes` (excluding already-resident `DeviceArray` inputs), and reorganizes documentation with core Parakeet first and partial library adapters clearly separated.
- **Universal out-of-core operator chunking across all 5 core operators (#289):** Extends automatic memory-bounded streaming across `Map`, `Reduce` (including weighted-mean `(sum, count)` `mean` / `par.grad(mean)`, cross-axis `K`-reductions, and 2D nested output tiling with live mid-row budget replanning), `Recur` (`IndexScan`), `Expand` (`IndexFilter`, bounded `par.flatmap`, and `np.repeat`), and `Scatter` (fresh identity merge, copy-chained, and in-place targets), with strict identity-layout `ArrayResult` and taint/degree soundness guards. Validated 13/13 PASS on physical 16 GB Tesla T4 (`15–74.5 GiB` workloads at `<= 9.85 GiB` live peak VRAM, `0.0 MiB` retained arena/freelist after each case).
- **Adaptive 2-stream CUDA H2D / Compute / D2H overlap runtime (#290):** Adds dynamic driver loading for CUDA streams, events, async D2H, and portable pinned host memory (`parakeet_cu_*`) in `parakeet/backends/cuda_rt.py`, plus `PinnedHostPool`, `OverlapStats`, `StagingDeviceBuffer`, and double-buffered `TwoStreamChunkPipeline` in `parakeet/backends/cuda_overlap.py` (`config.cuda_overlap = True`) with explicit event dependencies, exact chunk-ordered delivery, and live-VRAM fallback to 1-stream execution.
- **Per-backend late vendor-library matching & cost-model dispatch (#292, #270):** Adds `parakeet/backends/vendor_libs.py` (`VendorOpKind`, `VendorCandidate`, `VendorDecision`, `VendorLibMatcher`, `VendorLibRegistry` for CUDA `cublasLt`, CPU `openblas`/`accelerate`/`mkl`, and Metal `MPSMatrixMultiplication`) with a strict fusion-first invariant (always keeping fused prologues and non-native epilogues compiled) and `config.vendor_libs` (`PARAKEET_VENDOR_LIBS`, default `True`).
- **Fix all four Wave 5 (`v1.42.0`) performance regressions (#293, #288):**
  - **RNA-seq transcript quantification (A100):** Propagates dominating constant upper bounds through `schedule.py` so tiny inner EM equivalence-class reductions stay serial instead of launching CUDA kernels inside the inner loop.
  - **Graph message passing (32-core CPU):** Materializes non-cheap delayed bases before gather in `arrays.py`, avoiding redundant recomputation of `A @ W` per edge.
  - **K-Means Lloyd step (1T CPU):** Adds inline serial fast paths with runtime threshold guards for small nested CPU `IndexReduce` ops while preserving empty-sequence `ValueError` checks and wide `pk_entry` compile-time pragmas.
  - **float16 / bfloat16 dense & batched GEMM (32-core CPU):** Widens low-precision CPU contractions into float32 `cblas_sgemm` scratch buffers with exact output dtype casts.

## 1.43.0

- **Wave 6A — Five-op value-level SSA IR & alias-safe late `bufferize` (#265, #253):** Adds modular `parakeet/ssa/` (`SSAMap`, `SSAReduce`, `SSARecur`, `SSAExpand`, `SSAScatter` + functional `TensorGet`, `SliceView`, `SetItem`, `SetSlice`, `SSAIf`/`SSAPhi`), strict `verify_ssa`, `Reduce(Expand(0/1))` algebraic fusion, exact transitive view-ancestry & copy-on-write `bufferize_ssa_to_ir` (handling overlapping `SetSlice` and aliased multi-output `SSAScatter`), and opt-in `ssa_ir=True` (`PARAKEET_SSA_IR=1`) dual-pipeline equivalence bridge.
- **Wave 6B — Shared incremental `AnalysisContext` & mandatory fresh verifier (#264, #253):** Caches `def_use`, `index_facts`, `buffer_info`, per-component incremental `AlgebraicGraphState`, and alpha-canonical `algebraic_laws` across middle-end passes and outlined `CallSub` subfunctions, with mandatory incremental-vs-fresh verification under `options.verify=True` / `PARAKEET_VERIFY_ANALYSIS=1`.
- **Wave 6C — Structural SSA IR-level autodiff (JVP, VJP, HVP) & general rematerialization (#275, #133, #253):** Implements `ssa_jvp`, `ssa_vjp`, `ssa_hvp = ssa_jvp(ssa_vjp(...))`, and purely structural size-based `select_rematerializable_maps` across all 5 SSA primitives + `SliceView`/`SetItem`/`SetSlice`/`SSAIf` (including `SSAReduce.pre`/`init`, reversed-cone `SSARecur`, and zero-NaN singular guards), verified against both `<Jv, w> == <v, J^T w>` and independent float64 directional finite-difference oracles.
- **Out-of-core GPU memory bounds, allocator telemetry & physical T4 validation (#276, #272, #274):** Completes `_eval_int_expr` with fixed-width integer/cast wraparound, explicit `unknown_allocs` enforcement, branch-escaping `Alloc` & known-branch deletion accounting, cross-chunk `pk_cu_rt` idle arena/freelist eviction + allocator counters, sound batch-axis `+=` micro-batch accumulation for `par.grad`/`mlp_grad` (strictly declining unscaled `mean`-by-`N` and batch-coupled ops), and checks in `tools/modal_oom_stress.py` (8 successful workload executions including warm/cold 1-NN and 1 expected refusal on a physical `15,360 MiB` NVIDIA Tesla T4 over `14.9–57.2 GiB` predicted unchunked footprints under a `3 GiB` planner budget / `3.50 GiB` acceptance cap, peaking at `<= 2.76 GiB` sampled total device memory, with predicted-vs-observed chunk delta within `0.01 GiB` across the 6 rows reporting both measurements).
- **Eliminate top `>10×` style-variance compiler cliffs & CPU FlashAttention throughput (#277, #278, #271, #279):** Adds outer-parallel CPU BLAS-tiled `flash_monoid` (`pk_gemm_acc`, refcounted process-wide single-thread BLAS switching, Law 5 affine tile-interval pruning gated on per-head `pk_mat_all_finite` IEEE-754 checks, paired triangular load balancing, running-normalized `O` fixing #279 finite-`V` overflow, and transposed-`V` copy unwrapping), small-axis reduction pair fusion (`nbody` parity across `par`/`comp`/`numpy`), backward scalar DCE + GPU slice-accum split-reduction (`logreg` `parfor` `64 -> 4,096` GPU threads), online-LSE world simplification + loop unswitching (`sinkhorn` warp-parallel CUDA at `O(N+M)` memory), and O(N) bounded-range integer key factorization + float64-safe memoized scatter dedup + zero-copy `from_pandas` (`groupby_500k` / `multikey_groupby_500k`).
- **Wave 6D — Remove unused `ArrayProgram` / StableHLO sidecar, compiler visual abstract & docs overhaul (#273):** Removes `parakeet/array_program.py`, `par.dsl.program`, `TensorSpec`, `for_loop`, `cond`, `einsum`, `gather`, `backend="stablehlo"`, and `.stablehlo()` export (all core `par.*` data-parallel operators remain unchanged; see `docs/migrating.md`); adds `docs/assets/diag-compiler-overview.svg`, `docs/ir-reference.md` (112 clickable node anchors), audience-oriented navigation (`Home | Guide | Examples | Benchmarks | Compiler | Reference`), and array-first language/type-system documentation.

## 1.42.1

- **Runtime `IndexReduce(max)` GPU per-lane workspace pre-pass for ragged inputs (#267, #262):** Replaces static `len(values)` upper bounds on lane-varying per-lane GPU allocations with a single parallel `IndexReduce(max)` pre-pass over the outer map domain (with pure-shadow slicing, `BufferInfo.may_alias` / `RtCall.pure` soundness guards, exact full-expression reduction without wrapping multiplier factoring, and `N=0`/`max=0`/negative clamping), collapsing `edit_distance_1000x256` on `list[str]` and Arrow strings from 1,000 sequential 1-thread GPU launches to 3 parallel launches (matching prepacked).
- **Eliminate four large-shape OOM / peak-memory leaks (#268, #266, #269):**
  - Fissions LSE reductions out of mixed consumer maps (`lse - correct`, `lse + reg`), reducing `16384×65536` Cut Cross-Entropy forward `peak_temp_bytes` from `4,096.12 MiB` to `0.12 MiB` (**34,134×**).
  - Propagates promoted score dtypes in `monoid_tile` and adds `-min(G(S)) == max(-G(S))` homomorphism matching, cutting mixed-dtype ALiBi attention VJP from `12,292 MiB` to `326 MiB` (**37.7×**) and Pairwise LSE VJP from `1,024 MiB` to `2.19 MiB` (**468×**).
  - Fuses dead 2D+ row-pipeline epilogues (`e = exp(x - m)` → `e / sum(e)`) in-place on CPU (`fusion.py` Rule E), halving 2D softmax `8192×8192` temporary memory from `512 MiB` to `256 MiB` (exact 1× output size).
  - Applies `_is_weight_overflow_safe` to both mixed-consumer and standalone row-wise weighted LSE streaming (`#269`), preserving exact finite NumPy results under default `fast_math=False`.
- **Adversarial semantic edge-case suite & three IEEE-754 compiler fixes (#263):** Adds 86 adversarial tests (`tests/test_semantic_edge_cases.py`) and fixes non-finite Welford leaf initialization (`m2 = x - x`) in `loop_lift.py`, default-semantics gating & overflow-safe weighted mean merge in `fusion.py` 2-pass variance fusion, and float32 `m + log(l)` ULP absorption in attention/CCE backward and HVP (`algebraic_vjp.py`, `monoidal_gpu.py`).
- **Plot transparency:** Combined GPU/CPU and two-panel benchmark SVGs render OOM and failed arms explicitly alongside timed bars.

## 1.42.0

- **Wave 5A — Unified algebraic inference across middle-end transforms (#259, #261, #248, #260):** Wires `algebraic_properties` (`analyze_combiner_ir`, `infer_semiring_ir`, `infer_homomorphism_ir`, `CoupledGroupLaw`) into `loop_lift.py` (arbitrary proven associative scalar/coupled reductions + multi-field N-D wavefronts), `fusion.py` (general 2-pass-to-1-pass rescaled/semidirect fusion for online LSE, softmin, Welford variance, and `p >= 1` rescaled Lp-norm with exact IEEE `0/0`/`±inf`/`NaN` guards, broadened sibling fusion, and multi-axis associative row pipelines), `reassociate.py` (arbitrary associative distributive `SemiringLaw` chains + def-use MLA absorption across nonlinearities with alias-aware `_hoist_preserves_deps` RAW/WAR/WAW checks), and `memory_budget.py` (compiled `CoupledGroupLaw` chunk merges, non-0 axes, multi-output tuples, and batched 2D scans).
- **Wave 5B — CPU BLAS lowering moved out of frontend & semiring inference in `index_network.py` (#257, #249):** Keeps `a @ b` as pure `IndexMap(IndexReduce)` through all middle-end passes on CPU (unlocking CPU algebraic pushdown, contraction reassociation, and fusion) and lowers dense `(+, *)` contractions (2D, transposed, matvec, batched, fused epilogue) to `cblas_?gemm` in CPU `lowering.py` with verified accumulator lane/bound checks; replaces duplicated `_semiring_neutral` in `index_network.py` with `infer_semiring_ir` and generalizes `_carried_equation` to arbitrary associative+idempotent selective combiners.
- **Wave 5C — Generalized `Fold`+`Carry` parallel reductions & GPU atomic scatters (#254, #250):** Generalizes `tiling.py` (`should_split_gpu_reduce`, `_column_reduce_plan`, `extract_warp_row_pipeline_plan`), `schedule.py` SIMD hints, `scalar_finalization.py`, CUDA C++ (`monoid_reduce_gpu.py`), Metal (`simd_shuffle_down`), and Direct PTX (`ptx.py`) to arbitrary proven associative register-tuple `Fold`+`Carry` monoids (Welford, `online_lse`, `argmin`/`argmax`, bitwise, custom combiners) and multi-axis inner reductions (GroupNorm, 2D LayerNorm); wires `lowering.lower_scatter` to GPU `min`/`max`/`mul`/`bitand`/`bitor`/`bitxor` hardware/CAS atomics while preserving ordered fallback for `assign`.
- **Wave 5D — Generalized chunkwise parallel scan tiling (#255, #251):** Unifies `ir.IndexScan` and `ir.ForRange` chunkwise parallel scan tiling in `tile_scan.py` via `analyze_combiner_ir` and `_prove_matrix_combiner_law` (covering custom associative scans, floating-point tropical `(max/min, +)` affine recurrences, coupled k-state linear SSM/IIR/Kalman filters, vector-gated GLA, matrix-state recurrences, and `float16`/`bfloat16` + vector-gated Mamba-2 SSD).
- **Wave 5E — Native `fp16`/`bf16` Tensor Core `mma.sync.m16n8k16`, generic `cp.async` `8×8` SIMT tiling & CUDA `blas=False` gate (#256, #152):** Adds native Ampere+ (`sm_80+`) `ldmatrix.sync.aligned.m8n8.x4.shared.b16` + `mma.sync.aligned.m16n8k16.row.col.f32.{f16,bf16}` kernels with XOR-swizzled SMEM, 3-stage `cp.async.cg`, odd-tail masking, and arbitrary fused prologues/epilogues (`tanh`/`gelu`/`relu`) enabled automatically for `fp16`/`bf16` even with `tensor_cores=False`; upgrades the generic SIMT `SharedTilePlan` emitter (`A @ B`, `sqdist`, tropical `min_plus`, custom semirings) to multi-stage `cp.async` with `8×8` register micro-tiling; gates CUDA `cublasLt` (`dense_gemm`) on `options.blas` and includes `config.blas` in CUDA `Backend.cache_key()`.
- **Wave 5F — Generalized monoidal tiling & ephemeral-pairwise tile-rematerialized VJP (#258, #252):** Generalizes `pairwise_fold.py` to arbitrary batch+row ranks and seeded associative folds, extends `monoid_tile.py` to general pairwise score producers/post-transforms/masks and streaming monoids, and adds multi-tile race-free ephemeral-pairwise VJP (softcap/sigmoid/RBF/L1 attention, z-loss/label-smoothed CCE with exact identity-row gather verification) and invariance-driven GroupNorm/InstanceNorm/`rsqrt` norm VJP in `algebraic_vjp.py`.
- **Per-phase compile telemetry & benchmark parity:** Records `Specialization.compile_phases_ms` (`elaborate_ms`, `middle_end_ms`, `lower_ms`, `build_ms`, IR statement counts) across specializations and `benchmarks/nanogpt_bench.py`, and enables both `parakeet_nn_module_fp32` and `parakeet_nn_module_tf32` on CUDA.

## 1.41.1

- **Fix `warp_reduce` `pk_K` use-before-definition when loop-lifted `k_dim` is defined in `stage[0].before`:** Emits `stage[0].before` before evaluating `k_dim` and empty-reduction checks in both CUDA C++ (`tiled_gpu.py`) and Direct PTX (`ptx.py`), fixing `nbody_4096` (`par.parfor`) CUDA compilation caught during live A100 benchmarking.

## 1.41.0

- **General symbolic homomorphisms, custom pairwise distributivity & multi-tensor GVE pushdown (#247, #244):** Adds `HomomorphismLaw`, `infer_homomorphism_ir`, and `infer_general_distributivity_ir` to symbolically prove cross-monoid homomorphisms (`exp: (+)->(*)`, `neg: (min)<->(max)`, `not: (or)<->(and)`, `1/y: (*)->(*)`) and arbitrary pure pairwise distributivity with zero hardcoded operator lists; unifies cross-statement multi-tensor pushdown over arbitrary ranks/combiners (including mixed-rank custom `logaddexp`, tropical, bottleneck, and Boolean semirings) into `index_network` GVE; lowers custom `par.reduce(fn, arr, axis=k)` to `IndexMap(IndexReduce)` and hoists loop-invariant `Check`s so default `bounds_check=True` participates in GVE.
- **Preserve FlashAttention (`monoid_tile`) and fusion across repeated-block outlining (#246, #245):** Fixes candidate starvation and monoid-chain cuts in `outline.py`, adds `IndexTile` / `MonoidalTilePlan` outlining for backward Transformer layers, and adds interprocedural `OutlineSummary` for `IndexFacts`/`BufferInfo` — restoring all `L/L` FlashAttention forward and backward fusions on `nanoGPT` while keeping $O(1)$ compile-time scaling in depth `L`.
- **CUDA Graph DAG transitive reduction & control-scalar cache keys (#243, #239):** Adds `covered[PK_ANC_WORDS]` transitive reduction in `pk_cu_compute_graph_deps` (cutting 190-step wavefront graphs from `17,955` redundant edges to `189` minimal edges) and separates memory-dependent control flow from control-affecting scalar parameters (`ctrl_ia_slots`/`ctrl_fa_slots` hashed into `call_key`), restoring `graph_safe = True` on `nanoGPT` with full soundness.
- **Hyperplane / wavefront macro-tile blocking (#242, #116):** Adds dependency-checked 2D & N-D macro-tile blocking (`wavefront_blocking.py`) and blocked $O(\sqrt{T})$ checkpointed VJP (`wavefront_ad.py`) with up to 4.98× CPU speedups on large 2D/3D causal recurrences and 3.97× faster 2D wavefront VJP.
- **Exact FP32 `cublasLt` & 10× faster warm-call Python dispatch (#241):** Separates `float32_exact` (`CUBLAS_COMPUTE_32F` when `tensor_cores=False`) from TF32 (`CUBLAS_COMPUTE_32F_FAST_TF32` when `tensor_cores=True`) in `cublas_lt.c`, and eliminates warm-call dispatch overhead via weakref-cached record classification, native dtype/layout fast paths, immutable implicit/closure identity checks, and a sound 1-entry MRU guard cache.
- **Direct PTX 7.8 emission for `SharedTilePlan` GEMM/contractions (#240, #104):** Emits bank-conflict-free `.shared` tiled FMA kernels directly to PTX 7.8 for `float32`/`float64`/`float16`/`bfloat16` contractions with fused epilogues (`+ bias`, `relu`, `tanh`, `gelu`), raising `nanoGPT` FP32 Direct PTX coverage to 93.2% (41/44 kernels).

## 1.40.0

- **Zero-`mmap` PyTorch CUDA boundary, FlashAttention/CCE + `SplitVJP`, and complete core `torch.*` ops (#238, #146, #224):** Power-of-2 bucketed host shadow pool, zero-CuPy `_BorrowedCudaBuffer`, O(1) `__dlpack_device__`, cached `_ModulePlan`, `no_grad` autograd bypass, FlashAttention + CCE monoidal tiling on `TorchNanoGPT` forward and backward, residual-saving `SplitVJP` (zero forward recomputation in `backward`), plus creation, linear-algebra, scatter/gather, and dtype-cast `torch.*` ops.
- **32.6× faster deep-model `value_and_grad` elaboration (#230, #226):** O(1) undo-log `save_facts`/`restore_facts`/`trial`, deferred `check_fresh` batching, associative `reduce_values` fast path, lazy `Specialization.operators`, post-outline verification, and `-O0` wide dispatch-only `pk_entry`.
- **DAG-aware CUDA Graph arena packing & persistent replay telemetry (#237, #225):** Step-1 logical dependency tracking keeps independent branches on disjoint arena offsets while preserving full arena reuse on sequential chains; persists `dag_parallel_nodes` across replays; bumps `PK_MAX_SEGS=64`.
- **Direct PTX math & half precision (#231, #104):** Native `float16`/`bfloat16` load/store/cast/reduction and 1–3 ULP inline `exp`/`exp2`/`log`/`log2`/`tanh` in `ptx.py` (100% direct PTX coverage on non-tiled nanoGPT kernels).
- **`cublasLt` `+ bias` epilogue & generalized `par.ragged_matmul` (#232, #152):** Fuses 1D column bias into `cublasLt` for `fp16`/`bf16`/`fp32` linear layers and generalizes `par.ragged_matmul` / `grouped_matmul` across 2D shared and 3D per-group weights with VJP and CUDA support.
- **Checkpointed $O(\sqrt{T})$ N-D `IndexWavefront` VJP & 2D causal DP loop lifting (#236, #116):** Reverse-mode AD with hyperplane checkpointing, race-free pull-based adjoint rings, singular-partial zero-NaN guards, and automatic 2D DP `for`-loop lifting.
- **Expanded `@par.dsl.program` typed array DSL (#234, #34):** Adds `float16`/`bfloat16`, `astype`, `einsum`, `gather`, `scatter_add`, `cond`, `scan`, `logsumexp`, `softmax`, and elementwise math across native Parakeet and StableHLO.
- **Complete documentation overhaul & `Specialization.algebra` / `Specialization.footprint` (#233):** Modern 6-tab docs site, new `docs/pytorch.md`, `AlgebraicGraph`-centered compiler docs, grouped benchmark ToCs, and lazy per-specialization `spec.algebra` & `spec.footprint`.
- **Core correctness & memory-safety fixes (#228, #229, #222, #223):** Wavefront JVP inactive-field NaN fix, lossless pandas `Int64` >$2^{53}$ round-trip, `float16`/`bfloat16` `sort`/`argsort`/`unique`, empty-axis & 0-D `initial=` reductions, right-aligned `Tensor.expand()`, `DeviceArray._nbytes` sync fix, >512-node CUDA Graph bitmask, `graph_safe` & `If`-branch arena guard, strict VRAM streaming & algebraic rewrite guards, and outlining non-SSA/scope/error-leak fixes.

## 1.39.1

- **Stabilize outlining, VRAM streaming, and CUDA Graph DAGs:** Harden `outline_repeated_blocks` buffer-alias escape analysis, `vram_budget_bytes` chunk-slicing guards (protecting leading-extent and global-coordinate dependencies), and concurrent CUDA Graph DAG RAW/WAR/WAW hazard tracking.
- **Table expressions & PyTorch diagnostics:** Extend static `df.query()` / `df.eval()` expressions with membership tests (`in` / `not in` on numeric, string, categorical, and nullable columns) and math calls (`abs`, `sqrt`, `exp`, `log`, `minimum`, `maximum`, `where`), plus all-arm `torch_interop` benchmark diagnostics.

## 1.39.0

- **Concurrent CUDA Graph DAG scheduling:** Analyze buffer-level RAW, WAR, and WAW hazards within captured CUDA Graph segments so independent kernels run concurrently (`PARAKEET_CUDA_GRAPH_DAG=1` by default).
- **VRAM footprint estimation & algebraic out-of-core streaming:** Add `par.estimate_memory_footprint(fn, *args)` (`FootprintReport`) and `par.config.vram_budget_bytes` (`PARAKEET_VRAM_BUDGET_BYTES`) to automatically strip-mine large maps, associative reductions, and associative scans into budget-bounded chunks, raising diagnostic `MemoryError` on unstreamable overflows.
- **Homogeneous repeated-block outlining (`CallSub`):** Automatically outline repeated structurally identical layer blocks (such as `L`-layer Transformer forward and VJP blocks) into shared sub-functions so middle-end optimization, lowering, and C/CUDA compile times scale $O(1)$ in depth.
- **Generalized `par.jit(torch.nn.Module)` & zero-copy CUDA pointer borrowing:** Borrow PyTorch CUDA tensors directly via `data_ptr()` on PyTorch's active stream (`from_torch` / `to_torch` / `torch_stream`), and expand native module support to `RMSNorm`, `GroupNorm`, `Conv1d`, `Conv2d`, `ModuleDict`, `ParameterList`, `ParameterDict`, `einsum`, and static keyword arguments.

## 1.37.0

- **Core `AlgebraicGraph` & cross-statement algebraic rewrites:** Lift `Index*` IR into a unified `AlgebraicGraph` (`AlgExpr` nodes + `SharedInputs`, `EqualReduction`, `Normalized`, and `Separable` relations) powering contraction-marginal pushdown (`(A @ B).sum(0) -> A.sum(0) @ B`), contraction-scan pushdown (`cumsum(A @ B, 0) -> cumsum(A, 0) @ B`), terminal scan elimination (`cumsum(x)[-1] -> sum(x)`), single-pass dual-marginal fusion, and equal total-reduction deduplication.

## 1.36.0

- **Unified algebraic property inference & inspection API:** Add `par.inspect_algebraic_properties(fn, *args)` to infer associativity, commutativity, identity, distributivity, semirings, exactness, and counterexample witnesses on plain Python functions without JIT compilation; unlock parallel custom combiners in `par.reduce` / `par.fold` / `par.scan` and inferred log-space `(logaddexp, +)` GVE.

## 1.35.0

- **CPU BLAS-tiled monoidal log-sum-exp:** Match `@gemm` patterns inside `monoid_lse` to run chunked SGEMM/DGEMM on CPU without materializing logit matrices, and fix SIMD max/min reduction pragmas.

## 1.34.0

- **Contraction fusion & multi-group GEMM tiling:** Add contraction fusion guards, 2D `parfor` collapse, multi-group and virtual-K GEMM fusion, and preserve cuBLAS dense GEMM under TF32.

## 1.33.0

- **Generalized Variable Elimination (GVE) contraction planner:** Generalize `index_network.py` beyond scalar matrix chains to arbitrary nonlinear opaque factor payloads across >2 tensors of varying ranks, floating-point tropical `(min, +)` / `(max, +)` and GF(2) bitwise semirings, structured multi-field semimodule payloads with a roofline + payload-width cost model, carried-witness pre-elimination, on-chip lazy outer-product inlining, and greedy hypergraph contraction for >10 factors. Added tuple-`axis` support to `par.reduce`.
- **2× faster compilation & demand-driven pass planning:** Promote synthetic backward-tape origins directly to strict materialization, batch pure multi-use delayed-array discoveries (cutting medium nanoGPT restarts from 31 → 2), convert `IndexFacts.fork()` to O(1) copy-on-write preserving the normalized polynomial cache, and gate middle-end passes on a single-pass `IRFeatures` scan.
- **Eliminate `par.map` Cut Cross-Entropy cliff:** Extend `monoidal tiling` (`monoid_lse`) to match direct `exp(S - M)` / `log(sum_exp) - (S[i, tgt] - M)` forms without requiring a materialized 2D `Z` buffer, add a `BJ=64` unit-stride stack-tiled CPU loop for column-contiguous weights, and enable zero-surviving-temporary `map_distribution` on CPU.
- **Idiomatic nanoGPT benchmarks & explicit cross-backend failure visibility:** Remove non-idiomatic `parakeet_packed_tf32` and manual-QKV/SDPA `parakeet_tuned_tf32` cheat branches from `benchmarks/nanogpt_bench.py`. Stop hiding `BackendUnavailable` or Parakeet arm errors in benchmark runners and renderers, and add an explicit cross-backend failure and coverage-gap audit table.
- **Linear compiler docs:** Remove brittle hardcoded pass/law/operator counts across `docs/` and reorder the `Compiler` documentation section into a linear progression (`philosophy` → `internals` → `primitives` → `algebra` → `rewrites`).

## 1.32.0

Preserve native float16 and bfloat16 tensor storage across the compiler and PyTorch boundary. Accumulate contractions in float32 and round once on output. Use cuBLASLt for eligible affine dense and strided-batch Index contractions on CUDA.

## 1.31.2

Validate class indices where they are used and retain tensor reductions through the cross-entropy quotient and its pullback. Check data transfers as well as loss and every parameter gradient in the native PyTorch transformer benchmark.

## 1.31.1

Represent the default pandas row index by its extent. Numeric arithmetic on unequal ranges aligns and preserves missing rows, while columns from the same range take the dense path. Filtering preserves original labels. The optional host-side `parakeet.pandas.update_inplace` helper applies returned columns to a caller's DataFrame with a matching index.

## 1.31.0

Build typed, shape-checked array expressions and bounded loops directly from Python without parsing the builder source. Lower the same graph into Parakeet or export StableHLO and execute through optional JAX PJRT.

## 1.30.2

Emit direct PTX for column-tiled multi-axis reductions, including shared accumulator storage, synchronized combines, partitioned domains and atomic epilogues. Compare PTX, NVRTC and JAX on verified projected moments.

## 1.30.1

Align numeric Series arithmetic on non-null row labels, including duplicate keys and multi-level indexes. Compare native pandas inputs on both release devices. Static pivot schemas retain named row labels, and nullable categoricals can fill missing codes from their dictionary.

## 1.30.0

Multiply variable-height matrices in packed rows by shared or per-group weights. The paired benchmark compares a skewed batch with JAX ragged_dot on both release machines and checks all rows against independent float64 products.

## 1.29.7

Run the complete somatic-variant assembly and translation pipeline on A100 and 32-core CPU. General private workspace tiling now recognizes exact extents computed from multiple lane-independent integer parameters.

## 1.29.6

Linearize the scalar body of an IndexWavefront recurrence and carry its tangent on the same hyperplanes. Benchmark the complete value and directional derivative on CPU and CUDA.

## 1.29.5

Benchmark full histogram tree construction on CUDA and CPU. Verify the trained leaf weights against the observations in each leaf and check every CUDA training sample for a device launch.

## 1.29.4

- Compile static DataFrame query and eval expressions with explicit caller variables. Encode statically named indicator columns and export dynamic pivot axes to pandas. Exercise table workloads on CPU and CUDA with synchronized GPU validation.

## 1.29.3

- Compile native PyTorch module forward methods and differentiate them with respect to current parameters, including tied weights. The paired benchmark runs the same two-block nanoGPT module in Parakeet, PyTorch eager and torch.compile and compares every gradient.
- Record active lazy array outputs before seeding a VJP, including zero-dimensional results such as a mean loss.

## 1.29.2

- Measure native sequence, string-column and structure inputs alongside prepacked biological data on CUDA and CPU. Compare unitig mapping to a Numba implementation of the same scoring algorithm and verify all six outputs.
- Preserve lexical scope when a map producer fuses into a branch, loop or reduction with local index variables.

## 1.29.1

- Borrow sliced Awkward numeric and record buffers through two ragged levels. Accept native tokenizer encodings and explicit cumulative token boundaries.
- Read FASTA and FASTQ sequence batches, preserve Biotite alignments and ordered symbol domains, and represent half-open intervals and timestamped event histories. Rolling integer windows derive their bit width from the sequence alphabet.

## 1.29.0

CUDA can tile sibling reductions that share a scalar factor over a virtual concatenation of their output axes. Each interval reads its own operand and writes directly to its destination.

Independent Adam updates share a launch across parameter-tree leaves. The compiler fuses backward elementwise work with reductions and can use cuBLAS for eligible affine contractions. Bound calls specialize fixed shapes and integer operands. Strided subspaces with affine reshapes preserve their layout during reverse differentiation.

On A100, tuned small, medium and large nanoGPT steps took 1.089, 4.363 and 15.273 ms, versus 1.938, 5.825 and 17.938 ms for tuned JAX. The first-step gradient and update checks passed at every shape.

## 1.28.16

- Adapt ASE and Biotite coordinate and annotation arrays, RDKit molecules and fingerprints, and homogeneous PyG graphs at the JIT boundary. Compile supported pure-Python container methods against the array record.
- Construct directed periodic neighbor lists with integer image shifts and differentiate a pair energy over a fixed neighbor list. Benchmark neighbor construction, forces, equivariant vectors, message aggregation and fingerprint similarity on CPU and CUDA.

## 1.28.15

- Preserve native datetime coordinates through xarray selection, named reductions and gradients. Added descending and partial ISO ranges, nearest lookup, cumulative sums, argmin/argmax and joint multi-axis coarsening.

## 1.28.14

- Compile local integer, tuple and byte-slice sets and write-then-read posting indexes. Preserve independent live CUDA buffers across host library calls.

## 1.28.13

- Added native compressed sparse and AnnData inputs, normalized Arrow alignment batches and pysam snapshots. Compiled operations include sparse products, row normalization, coverage and pileup.

## 1.28.12

- Added native eager xarray inputs, named-axis arithmetic and reductions, positional and coordinate selection, rolling and coarsened statistics, and metadata-preserving gradients.

## 1.28.11

- Added a first-order PyTorch autograd bridge for pure Parakeet functions, including compiled multi-output pullbacks and public DLPack exchange on CUDA.

## 1.28.10

PyTorch inference functions can pass dense CPU and CUDA tensors directly to the JIT. The optional adapter preserves tensor results, named operation arguments and the active PyTorch CUDA stream.

## 1.28.9

Compiled code can index sub-byte buffers, compare alphabet-tagged symbols, and consume dense or ragged token IDs. Raw string batches share a ragged representation across row lengths. Multi-output maps discover rectangular output dimensions at runtime when necessary.

## 1.28.8

Integer dictionary columns retain their ordered domains and row validity at the JIT boundary. Arrow arrays and pandas categoricals support compiled label comparison, round trips and chunked input.

## 1.28.7

- Generalized wavefront hyperplanes and rolling storage to static causal stencils of arbitrary rank.

## 1.28.6

Private mutable workspace in independent GPU lanes can be tiled across batches, including traceback tables. PageRank, dynamic time warping and HMM Viterbi now have matched A100 and CPU benchmarks with independent graph, path and score checks.

## 1.28.5

Explicit wrappers publish supported and unsupported operation inventories. Pandas nullable imports use public extension-array APIs, and CI exercises the same wrapper contracts against two generations of upstream dependencies.

## 1.28.4

GPU map distribution can retain lane-dependent checks and tile private intermediates to a bounded workspace. This extends CUDA coverage to mapped cross-entropy and the N-body comprehension.

## 1.28.3

Ragged values now support temperature-scaled segmented log-sum-exp, optional weights, and log-softmax with differentiated reductions. Nested pooling composes CSR offsets directly in the kernel.

## 1.28.2

The compiler can move an independent pointwise recurrence into an outer lane map. Each lane retains its iterative state in registers, including when the initial state is a strided input view.

## 1.28.1

The nanoGPT suite checks the first training gradient and Adam parameter change against eager PyTorch for every parameter leaf, on the same inputs and device. Timings synchronize the full JAX result.

## 1.28.0

Distributive index networks now choose a global factor evaluation order from input shapes. Sum-product, Boolean and integer lattice reductions share the planner with chained CPU BLAS products.

## 1.27.1

The unified benchmark CLI isolates each invocation, reports failed child processes, missing or invalid output and numerical failures in the suite bundle, and returns a failing exit status. Successful stages remain available for diagnosis. The array suite adds blocked JAX distance and cross-entropy, causal SDPA and segmented histogram comparisons on both CPU and CUDA.

## 1.27.0 (November 30, 2026)

Added an early target semantic-hull verifier right after lowering (before
backend codegen), made explicit GPU backends fail fast by default on
out-of-hull loops, blocked silent global/captured dict and object mutations, and
added a comprehensive negative rejection test suite covering frontend and GPU
target boundaries.

### Target semantic-hull verification & frontend boundary (`parakeet/transforms/verify.py`, `parakeet/transforms/pipeline.py`, `parakeet/config.py`, `parakeet/api.py`, `parakeet/frontend/elab.py`)

- **Early target semantic-hull verifier (`verify_target_hull`, `check_target_hull`, `TargetHullViolation`):**
  Added a deterministic post-lowering verifier wired into `pipeline.run` (always
  active for GPU targets before backend codegen runs) that inspects every
  lowered `ParLoop` and its shared-tile, monoidal, or CUDA warp-reduction plan against the target
  hardware hull: `float64` and unsupported libm calls (`erfc`, `lgamma`,
  `tgamma`) on Metal, Metal's 28-buffer hardware limit, unsupported atomic
  stores, dynamic heap allocations, refcount operations, runtime buffer
  selection, nested multi-chunk `ParLoop`s, and impure host-only `RtCall`s.
  Violations report exact `SourceLocation` frames and remediation hints.
- Independent rectangular GPU maps can now distribute lane-private arrays across
  their consumers before fusion. CUDA can stream the RBF comprehension and
  nested-map causal attention without allocating a score matrix per lane.
- **Fail-fast default for explicit GPU backends (`config.py`, `api.py`):**
  Changed `config.device_fallback` default from `"warn"` to `"error"` so
  explicit `backend="cuda"` / `"metal"` / `"gpu"` calls fail fast at compile
  time on out-of-hull loops, while `backend="auto"` continues running on CPU and
  explicit `device_fallback="warn"` / `"silent"` opt into CPU fallback. Included
  GPU `device_fallback` in the specialization cache key so fallback builds never
  leak into strict `"error"` calls.
- **Reject silent global/captured dict and object mutations (`elab.py`):**
  Mutating a module-global or closure-captured `dict` or object attribute inside
  `@par.jit` now raises `UnsupportedError` instead of silently shadowing a local
  copy and leaving host state unchanged.
- **Negative rejection tests & docs (`tests/test_semantic_hull_rejection.py`, `docs/language.md`, `docs/backends.md`, `docs/configuration.md`, `docs/api.md`):**
  Added rejection and dispatch tests spanning unsupported Python syntax/I/O,
  reflection, recursion, global/closure mutation, heterogeneous containers,
  invalid boundary inputs, emitter-table drift guards, direct `check_target_hull`
  / `verify_target_hull` checks, pre-codegen enforcement, and CUDA simulator
  fallback cache isolation.

## 1.26.0 (November 30, 2026)

Unified and reorganized the benchmark suite behind a declarative registry and
CLI, added GPU execution to scientific and bioinformatics benchmarks on NVIDIA
A100, standardized all benchmark figures onto horizontal median bars with
replicate dots, separated PTX compile time from warmed runtime in a two-panel
chart, added source links to every benchmark section, and replaced user-facing
`PK_*` / `pk-*` names with `PARAKEET_*` / `parakeet-*`.

### Benchmark suite & tooling (`benchmarks/registry.py`, `benchmarks/harness.py`, `benchmarks/__main__.py`, `benchmarks/README.md`, `tools/modal_suite_bench.py`, `tools/colab_full_bench.py`, `tools/modal_cuda_test.py`)

- **Central benchmark registry & CLI (`benchmarks/registry.py`, `benchmarks/harness.py`, `benchmarks/__main__.py`):**
  Added a declarative registry of all 14 benchmark sections (device support,
  explicit CPU-only reasons, AST-verified GitHub source links for both Parakeet
  kernels and comparators), a shared timing/provenance harness, and
  `python -m benchmarks --list` / `--benchmarks ... --device cpu|cuda`.
- **Unified Modal & `runplz` Colab launchers + real GPU CUDA pytest (`tools/modal_suite_bench.py`, `tools/colab_full_bench.py`, `tools/modal_cuda_test.py`):**
  Both Modal and `runplz` Colab runners now delegate to `python -m benchmarks`
  with selectable benchmark subsets (`--benchmarks` / `PARAKEET_BENCHMARKS`,
  including `cuda_compilers`, `bio`, and `scientific`). Added
  `tools/modal_cuda_test.py` for running the real NVIDIA GPU CUDA pytest suite
  (`PARAKEET_CUDA_SIMULATE=0`) on Modal hardware.
- **GPU scientific & bioinformatics benchmarks (`benchmarks/scientific_suite.py`, `benchmarks/bio_head_to_head.py`, `docs/assets/suite-a100-scibio.json`):**
  Added `--device cuda` (`run_gpu`) covering all 6 scientific workloads and
  GPU-capable bioinformatics/structural biology workloads (`tanimoto`,
  `bam_pileup`, `ramachandran`, `contact_map`) at CPU-matched shapes on NVIDIA
  A100 (e.g., Mandelbrot `0.180 ms` vs. JAX `3.93 ms`; Black-Scholes `0.218 ms`
  vs. JAX `0.278 ms`; Ramachandran `0.459 ms`).
- **Standardized horizontal bar + replicate-dot charts & two-panel PTX chart (`tools/gen_benchmark_figures.py`, `docs/release-benchmarks.md`):**
  Upgraded all combined GPU/CPU charts (keeping GPU top and CPU bottom in the
  same plot separated by the dashed divider) to Section 13's rounded horizontal
  median-bar + overlaid replicate-dots style, converted Figure 12 into a
  two-panel side-by-side **Cold Compile Time (s) vs. Warmed Step Runtime (ms)**
  chart for NVRTC / `nvcc -O3` / direct PTX, added direct source links under
  every section (1-14), removed the redundant intro ToC and filler phrasing,
  and renamed `"Parakeet (manual GEMV)"` to `"Parakeet (closed-form grad)"`.
- **Naming cleanup & tests (`benchmarks/release_comparison.py`, `tools/colab_*.py`, `tests/test_benchmark_symmetry.py`):**
  Replaced all user-facing `PK_*` environment variables, `/tmp/pk-*` paths, and
  `pk-*` benchmark method IDs with `PARAKEET_*` / `/tmp/parakeet-*` /
  `parakeet-*`, with regression tests verifying source links, CLI listing, and
  naming hygiene.

## 1.25.0 (November 30, 2026)

CUDA Phase 2 kernel acceleration: opt-in >48 KiB dynamic shared memory, 3-stage
`BK=32` `cp.async.cg` + XOR-swizzled TF32 Tensor Core GEMMs, vectorized `float2`
register-direct epilogues, `BN=64` FlashAttention-2 with `float4` coalesced
loads and zero-transpose `K`, and `BK=32` XOR-swizzled online Cut Cross-Entropy
verified on live NVIDIA A100 hardware.

### CUDA codegen & runtime (`parakeet/backends/tiled_gpu.py`, `parakeet/backends/monoidal_gpu.py`, `parakeet/backends/cuda.py`, `parakeet/backends/cuda_rt.py`)

- **Opt-in >48 KiB dynamic shared memory (`cuda_rt.py`, `cuda.py`):**
  Queried `MaxSharedMemoryPerBlockOptin` on CUDA devices (163 KiB on A100),
  added `cuFuncSetAttribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES)`
  configuration in both the native CUDA dispatch runtime and `CuPyDriver.launch`
  (covering `cupy.cuda.function.Function` handles on first call), threaded
  per-variant `dynamic_smem_bytes` through `PkCuKDesc` and CUDA Graph kernel
  nodes, and isolated mock-driver unit tests (`ready = 2`) from real
  `libcuda.so.1` initialization (`ready = 1`).
- **3-stage `BK=32` XOR-swizzled TF32 GEMM + `float2` epilogues (`tiled_gpu.py`):**
  Upgraded TF32 Tensor Core tile variants to 5 `BK=32` 3-stage software-pipelined
  configs (`128x128x32` at 96 KiB down to `32x64x32` at 36 KiB, with automatic
  2-stage `BK=16` fallback on 48 KiB GPUs), `cp.async.cg.shared.global` with
  `wait_group 1`, 0-way bank-conflict XOR swizzling (`col ^ (((row & 3) << 3) | (row & 4))`)
  with zero shared-memory padding, and vectorized `float2` (`STG.64`) stores for
  unit-stride contiguous epilogues.
- **FlashAttention-2 `BN=64` + `BK=32` XOR-swizzled online CCE (`monoidal_gpu.py`):**
  Upgraded CUDA FlashAttention forward to `BN=64` dynamic SMEM (68 KiB),
  128-bit `float4` coalesced global loads across forward/backward Attention and
  CCE, zero-transpose `K` loading, separate `V` staging (2 barriers/tile instead
  of 4), hoisted `Q`/`P` MMA loads, and fast `ex2.approx.ftz.f32` online softmax.
  Upgraded CUDA online Cut Cross-Entropy forward to `BK=32` XOR-swizzled dynamic
  SMEM (48 KiB) + `ex2.approx.ftz.f32`.
- **Verified on live NVIDIA A100:** All 22/22 real CUDA pytest cases pass;
  Causal Attention (`8x16x4096x64`) improved `31.18 -> 28.74 ms`, Linear CCE
  (`16384x512x65536`, zero logit buffer) improved `41.75 -> 37.62 ms`, and
  nanoGPT Medium TF32 improved `13.16 -> 10.26 ms` (`nn.Module` `12.65 -> 12.02 ms`).
- **Tests (`tests/test_cuda_phase2.py`, `tests/test_cuda_phase1.py`):** Added
  native runtime dynamic-SMEM forwarding tests, NN/NT/TN/TT + fused-epilogue
  3-stage GEMM tests, FlashAttention (`D=32, 64, 96` + explicit 64-bit mask) and
  CCE forward/backward parity tests with `device_threshold=1` launch assertions.

## 1.24.0 (November 30, 2026)

Enforced symmetric CPU and GPU benchmark coverage across the unified suite,
added matched 32-core CPU and NVIDIA A100 nanoGPT benchmarks, simplified the
benchmark overview, and added a compiler pipeline graphical abstract (Closes #156).

### Benchmarks & documentation (`benchmarks/diverse_suite.py`, `tools/modal_suite_bench.py`, `tools/gen_benchmark_figures.py`, `tools/gen_graphical_abstract.py`, `docs/release-benchmarks.md`, `docs/internals.md`)

- **Symmetric Parakeet variant registry (`benchmarks/diverse_suite.py`):**
  Defined a shared `PARAKEET_VARIANTS` registry for all cross-tier workloads
  (`bilateral`, `sinkhorn`, `lorenz`, `logreg`) so CPU and GPU runners execute
  the exact same Parakeet coding styles with identical labels and inputs.
- **Matched 32-core CPU + NVIDIA A100 nanoGPT benchmarks (`tools/modal_suite_bench.py`, `docs/release-benchmarks.md`):**
  Wired `benchmarks.nanogpt_bench --device cpu` into the unified 32-core CPU
  Modal suite, recorded matched `small`/`medium`/`large` nanoGPT results on
  both A100 and 32-core CPU (`docs/assets/suite-a100.json`,
  `docs/assets/suite-cpu32.json`), and upgraded Figures 10 and 11 into combined
  GPU + CPU log-scale charts.
- **Cleaner benchmark overview & label hygiene (`docs/release-benchmarks.md`, `tools/gen_benchmark_figures.py`):**
  Removed the cluttered top-level overview summary table in favor of a direct
  table of contents, mapped `pk-helpers` cleanly in chart labels, and added
  `check_parakeet_variant_symmetry` plus `tests/test_benchmark_symmetry.py`.
- **Compiler pipeline graphical abstract (`tools/gen_graphical_abstract.py`, `docs/assets/parakeet-compiler-pipeline.svg`, `docs/internals.md`):**
  Added a reproducible SVG graphical abstract tracing exact broadcasted 1-NN
  from Python source through the two-tier type/layout/shape cache key, semantic
  operator IR, algebraic fusion + online monoid tiling + `OpSchedule`, to the
  generated zero-allocation CUDA kernel.

## 1.23.0 (November 30, 2026)

Decoupled operator dependence semantics from target-aware execution scheduling
with a unified `parakeet/transforms/schedule.py` pass, explicit `AxisBinding` /
`OpSchedule` annotations, and `verify_schedule` IR verification (Closes #155).

### Middle-end compiler (`parakeet/transforms/schedule.py`, `syntax/ir.py`, `transforms/lowering.py`, `transforms/verify.py`, `transforms/pipeline.py`, `frontend/arrays.py`, `lib/core.py`)

- **Unified target-aware schedule pass (`schedule.schedule_ops`):** Runs in
  `pipeline.run` right before `lowering.lower`, attaching a conflict-free
  `OpSchedule(axes, dispatch, reason)` to every schedulable operator
  (`IndexMap`, `IndexReduce`, `IndexFilter`, `IndexExpand`, `IndexScan`,
  `IndexTile`, `IndexScatter`) across both CPU (`THREAD_POOL`, `CACHE_TILE`,
  `SIMD`, `SERIAL`) and GPU (`GPU_GRID`, `GPU_SHARED`, `GPU_WARP`, `GPU_LANE`,
  `GPU_REG`) hardware hierarchies.
- **Pure semantic operator IR:** Removed premature constant tiny-shape
  thresholding from `arrays.py:can_parallel` and populated semantic `Fold.op`
  on `IndexScan` via `_associative_op` in `parakeet/lib/core.py`. Tiny-shape
  vs. heavy-body decisions, nested-parallelism resolution (including loops
  lifted by `loop_lift.py`), and specialized GPU tile/warp plans are now
  governed uniformly in `schedule.py`.
- **Schedule-driven lowering and verification:** Updated `lowering.py` to read
  `s.schedule.is_parallel` and `AxisBinding.SIMD` directly, and added
  `verify_schedule` in `parakeet/transforms/verify.py` checking schedule
  completeness, rank/axis agreement, ordered non-parallelism, and zero nested
  parallel dispatches.
- **Tests (`tests/test_schedule_ir.py`):** Added unit, negative-verifier,
  GPU `SharedTilePlan`/`WarpRowReducePlan`, tiny-vs-heavy, and end-to-end
  verified compilation tests.

## 1.22.0 (November 30, 2026)

Generalized array layout specialization key replacing binary `contig: bool`
with a compact 4-state `LayoutKey` lattice (`Packed(order)`, `UnitAxis(axis)`,
`Strided`) across the frontend signature, elaborator, IR, and C/GPU ABI
(Closes #154).

### Frontend, IR, and ABI (`parakeet/frontend/signature.py`, `elab.py`, `syntax/ir.py`, `backends/c.py`, `api.py`)

- **4-state `LayoutKey` lattice (`classify_layout`, `describe_layout`):**
  - `("P", order)` (**Packed**): dense layouts with zero gaps and zero runtime
    stride arguments. C-contiguous is `("P", (0, ..., r-1))`, Fortran / `A.T`
    is `("P", (r-1, ..., 0))`, and dense permuted tensors up to rank 4 (such as
    NHWC and `(B, H, T, D)` attention views) get exact symbolic strides and
    `inj = True` without copying.
  - `("U", axis)` (**UnitAxis**): general outer runtime strides with statically
    hardcoded `stride[axis] = 1`, covering pitched slices (`A[:, :k]`,
    `A.T[:k, :]`), reversed outer axes (`A[::-1, :]`), and broadcast views with
    contiguous inner rows.
  - `("S",)` (**Strided**): fully discontiguous layouts with all strides passed
    at runtime.
- **Minimal runtime stride ABI (`ArrayParam.stride_axes`):** `Packed` inputs
  pass 0 runtime strides, `UnitAxis` inputs pass `rank - 1` runtime strides,
  and `Strided` inputs pass `rank` runtime strides. Static `Const(1)` strides
  automatically unlock zero-copy BLAS (`A.T @ B`, `A @ B.T`), CPU SIMD
  vectorization, and coalesced GPU loads with zero downstream special cases.
- **Tests (`tests/test_layout_lattice.py`):** Added unit, autodiff, in-place
  mutation, cache-stability, and CUDA simulator tests covering all lattice
  states.

## 1.21.0 (November 30, 2026)

CUDA Phase 1 runtime and occupancy acceleration: dynamic multi-tile WMMA
dispatch, lock-free Split-K up to 64, device-only stack-header temporaries
backed by a learned GPU scratch arena, segment-based CUDA Graph recording and
replay, and parallel dynamic-axis `unbroadcast` eliminating mid-step CPU syncs.
On an NVIDIA A100, `med_B32_T128_C256_L4` nanoGPT TF32 drops from 24.14 ms to
8.67 ms (2.8x faster, surpassing `jax_jit_fp32` at 9.06 ms and
`torch_eager_fp32` at 11.45 ms), and `small_B16_T64_C128_L2` drops from 5.03 ms
to 3.31 ms.

### CUDA runtime and codegen (`parakeet/backends/cuda_rt.py`, `cuda.py`, `tiled_gpu.py`, `c.py`, `runtime_c.py`, `device.py`)

- **Multi-tile WMMA family and wave-efficiency selector:** Emits up to 5
  specialized TF32 WMMA tile variants per GEMM (`128x128x16`, `128x64x16`,
  `64x128x16`, `64x64x32`, `32x64x32`) compiled in the same NVRTC batch and
  selected dynamically at runtime in `pk_cu_dispatch` based on live
  `(batch, M, N, K)` and SM count.
- **Lock-free Split-K up to 64:** Eliminates global `atomicAdd` contention and
  output `memset` overhead on K-heavy matmuls (such as backward weight
  gradients) by writing each split into a persistent device workspace slice
  (`pk_csize = -sk`) followed by a coalesced `pk_splitk_reduce_f32` kernel.
- **Device-only temporaries and learned GPU scratch arena:** Non-escaping CUDA
  temporaries use stack-allocated `PK_DEV_ONLY | PK_STACK_HDR` headers
  (`pk_alloc_dev_slot`, zero host `posix_memalign`/`free`), with cold-fallback
  host materialization (`pk_ensure_host`, kernel `-5`). On step 1 the native
  runtime records live intervals and packs them into a single 256-byte-aligned
  GPU scratch arena via greedy first-fit interval coloring, serving subsequent
  steps at O(1) with fixed device pointers (`arena_hits = 194` on medium
  nanoGPT).
- **Segment-based CUDA Graph recording and replay:** Explicitly constructs and
  replays `CUgraphExec` segments across mid-call host sync boundaries (`-3`/`-4`
  and `pk_cu_take_output`) with exact scalar/pointer dirty checking via
  `cuGraphExecKernelNodeSetParams` / `cuGraphExecMemsetNodeSetParams`, deferred
  error-slot compatibility, and eager prefix replay on any structural abort
  (configurable via `PARAKEET_CUDA_GRAPHS=0`).

### Autodiff (`parakeet/transforms/autodiff.py`, `parakeet/frontend/arrays.py`)

- **Zero-CPU-sync dynamic `unbroadcast`:** Strengthened `Array.is_not_one`
  across symbolic `min`/`max`/`add`/`sub`/`select` expressions and rewrote
  `_reduce_dynamic_axis` in `autodiff.py` to always reduce leading broadcast
  axes in parallel and lower dynamic trailing axes via parallel `reduce_values`
  instead of serial host `ForRange` loops, removing 3 x 4 MiB mid-step D2H/H2D
  syncs from `nn.Module` training steps.

### Tests (`tests/test_cuda_phase1.py`)

- Added unit and simulator tests verifying learned GPU scratch arena interval
  coloring, 2-segment CUDA Graph capture/replay/SetParams across `-3` syncs,
  multi-tile WMMA variant selection, lock-free Split-K workspace reduction
  parity, and `PK_DEV_ONLY` + `graph_safe` execution on a 2-layer MLP training
  step.

## 1.20.0 (November 30, 2026)

Unified bottom-up IR loop-lifting pass (`parakeet/transforms/loop_lift.py`) that
automatically lifts plain Python `for` loops into data-parallel `IndexMap`,
`IndexReduce`, and `IndexScatter` operators before fusion, tiling, and GPU
codegen (Closes #144).

### Middle-end compiler (`parakeet/transforms/loop_lift.py`, `pipeline.py`, `fusion.py`, `elab.py`)

- **Unified linear-time loop-lifting pass (`loop_lift.lift_loops`):** Added a
  bottom-up `O(|body|)` dependence classification pass at the front of
  `pipeline.PASSES` handling three structured idioms:
  1. **Indexed associative scatter (`ForRange -> IndexScatter`):** Lifts
     `h[idx[i]] op= val[i]` (`add`, `mul`, `min`, `max`), interleaved
     multi-target sibling histograms (`gh[b] += g[i]; hh[b] += h[i]`), and
     conditionally guarded scatters (`if mask[i]: h[idx[i]] += val[i]`) directly
     into fused `IndexScatter` with check deduplication, while leaving injective
     updates (`out[i] += val[i]`) for lock-free DOALL lifting.
  2. **Scalar, multi-accumulator, and argmin/argmax reductions
     (`ForRange -> IndexReduce`):** Lifts associative scalar reductions
     (`add`, `mul`, `min`, `max`, including `if cand > acc:` branches),
     multi-accumulator loops, and winner-tuple argmin/argmax loops with
     transitive carried-state dependence checks so coupled recurrences (such as
     Lorenz RK4) stay sequential. Collapses seeded `range(1, M)` argmin/argmax
     loops when the `j = 0` seed is structurally equivalent to the loop body at
     `j = 0`, unlocking downstream pairwise fold tiling (`IndexTile`) for
     `nearest_loop` identical to `nearest_numpy`.
  3. **Independent iteration spaces (`ForRange -> IndexMap(parallel=True)`):**
     Proves per-iteration slice disjointness via `IndexFacts` affine
     decomposition (`base + i * stride + inner_off` with `0 <= inner_off < stride`)
     and `BufferInfo.may_alias`, unlocking multi-core CPU parallelism and strict
     CUDA GPU execution (`device_fallback="error"`) for plain Python `for` loops
     such as `nearest_loop`, `smooth_loop`, and `rbf_regression_loop`.
- **Frontend & fusion cleanup:** Restricted `Elaborator._try_lift_scatter_loop`
  in `parakeet/frontend/elab.py` to active AD contexts (`grad`/`jvp` tape
  recording), routing all standard scatter loops through `loop_lift.py`. Fixed
  `nested_buf_read` in `parakeet/transforms/fusion.py` to include `IndexFilter`,
  `IndexExpand`, `IndexScan`, and `IndexScatter` so affine `Map -> Map` fusion
  never hoists nested filter indices out of scope.
- **Tests (`tests/test_loop_lift.py`):** Added unit and soundness tests covering
  scatter, reduction, argmin/argmax collapse, DOALL 1-D/2-D/non-zero-start
  loops, gallery loop lifting and tiling, strict CUDA simulator execution, and
  negative dependence tests (RAW/WAR recurrences, non-injective overwrites,
  `break`, and overlapping parameter views).

## 1.19.0 (November 30, 2026)

Compiled multi-core OpenVax Isovar RNA-seq variant assembly and mutant peptide
translation pipeline, 32-core CPU benchmark against Numba and `openvax/isovar`,
and documentation clarity & accuracy fixes.

### Bioinformatics (`examples/isovar_assembly.py`, `benchmarks/isovar_bench.py`)

- **3-stage compiled OpenVax Isovar pipeline (`examples/isovar_assembly.py`):**
  Implemented `partition_allele_reads` (MAPQ/Phred filtering and SNV/indel
  `(prefix, allele, suffix)` partitioning), `assemble_variant_sequences`
  (anchored exact-overlap consensus assembly with L1 per-locus coverage scratch
  and monotonic outward `trim_by_coverage`), and `translate_variant_sequences`
  (reading-frame-aligned 64-entry NCBI codon LUT translation stopping at the
  first in-frame stop codon), with full parity tests in
  `tests/test_isovar_assembly.py`.
- **32-core CPU head-to-head benchmark (`benchmarks/isovar_bench.py`):** On
  2,000 somatic loci × 50 reads (100,000 reads, 75 bp), Parakeet finishes in
  **4.09 ms** (cold `1.32 s`), running `2.4×` faster than parallel Numba
  (`9.87 ms`, cold `10.80 s`), `387×` faster than the pure-Python reference
  (`1,583 ms`), and `2,464×` faster than `openvax/isovar`'s Python
  `VariantSequenceCreator` (`10,077 ms`). Added `bench-bio-isovar-cpu32.svg`
  and `docs/assets/modal-cpu32-isovar.json`.

### Documentation fixes (`docs/index.md`, `docs/quickstart.md`, `docs/backends.md`, `docs/bioinformatics.md`)

- Renamed homepage example heading to `"Example: nearest neighbor"`, linked all
  referenced `par.*` functions directly to `docs/api.md`, and made every
  section name in the Documentation map clickable.
- Replaced `"Four styles, one compiler"` in `docs/quickstart.md` with a plain
  overview including OOP classes, `pandas`, and `scipy`; clarified that
  `par.nn` is a standalone pure-NumPy convenience module (no PyTorch
  dependency) with optional `rng`; and fixed the backend selection example to
  match exact precedence (`_backend=` > `@par.jit(backend=...)` >
  `par.options(...)` / `par.config.backend`).

## 1.18.0 (November 30, 2026)

Unified runnable GPU + CPU benchmark suite (`--scale suite`) calibrated so the
fastest GPU comparator runs `> 10 ms`, per-problem benchmark documentation, and
combined GPU vs. CPU dashed-separator charts.

### Benchmarks & tooling

- **Unified `--scale suite` benchmark tier:** Added matched GPU+CPU problem
  sizes across `benchmarks/release_comparison.py`, `benchmarks/diverse_suite.py`,
  and `benchmarks/nanogpt_bench.py` (`large_B32_T256_C384_L6`) so every GPU
  workload's fastest comparator runs `> 10 ms` on NVIDIA A100 while running the
  exact same problem size on 32-core CPU.
- **One-command Colab & Modal suite runners:** Updated `tools/colab_full_bench.py`
  and added `tools/modal_suite_bench.py` to execute the full unified suite and
  write provenance-tracked `suite-a100.json` and `suite-cpu32.json` bundles.
- **Combined GPU vs. CPU SVG charts (`tools/gen_benchmark_figures.py`):** Added
  `_make_combined_gpu_cpu_dot_svg` with GPU runs on top, a dashed horizontal
  divider, and CPU runs below on a shared collision-free log latency axis,
  regenerating 11 unified suite charts in `docs/assets/`.
- **Per-problem benchmark documentation (`docs/release-benchmarks.md`):**
  Reorganized benchmarks into one dedicated section per problem with honest,
  fastest-first tables and raw JSON downloads.
- **NumPy 2.0 float64 promotion fix (`benchmarks/nanogpt_bench.py`):** Fixed
  attention scaling (`* np.float32(head_dim ** -0.5)` instead of
  `/ np.sqrt(head_dim)`) to preserve `float32` scores under NumPy 2.x.

## 1.17.1 (November 29, 2026)

Fixed six `parakeet.pandas` semantic and numerical parity bugs reported in
issues #135-#140 with full regression tests against live `pandas` + `pyarrow`.

### Bug fixes (`parakeet/pandas.py`)

- **Nullable integers in `DataFrame.apply(axis=1)` (#135):** Added
  `MaskedScalar` (a null-propagating `@par.record` scalar with full arithmetic,
  comparison, bitwise, and zero-guarded division operators) so nullable
  non-float columns never expose their invalid backing payload to row callbacks
  and propagate validity into a `MaskedArray` result.
- **Numerically stable `GroupBy.var()` / `GroupBy.std()` (#136):** Replaced the
  one-pass `sum(x^2) - sum(x)^2 / n` formula with a centered two-pass reduction
  `sum((x - mean[g])^2) / (n - ddof)`, eliminating catastrophic cancellation on
  large shifted values (e.g. `[1e9, 1e9 + 1, 1e9 + 2]`).
- **`GroupBy.agg(len)` vs. `"count"` (#137):** Mapped built-in `len` to total
  group row count (`"size"`, naming the output column `"len"` to match pandas)
  instead of valid-only `"count"`, while keeping explicit `"count"` counting
  non-missing values.
- **`Series.replace(np.nan, value)` (#138):** Matched `np.nan` and `None`
  against both IEEE NaN floats and Arrow validity bitmaps, marking replaced
  entries valid (unless replaced by NaN) and skipping invalid backing payloads
  for non-NaN keys.
- **`Series.dt.nanosecond` & `Series.dt.microsecond` (#139):** Fixed
  `dt.nanosecond` to return the sub-microsecond nanosecond component
  (`rem_ns % 1_000`) instead of the full fractional second, and added
  `dt.microsecond`.
- **Constant-input `pd.cut()` (#140):** Expanded both ends symmetrically by
  `0.1%` (or `0.001` at zero) for zero-width inputs (`lo == hi`) before calling
  `linspace`, placing constant inputs in the exact same middle bin as pandas.

## 1.17.0 (November 29, 2026)

Simplified and deduplicated the automatic differentiation subsystem (removing
dead code, centralizing forward-mode JVP mirroring inside `Elaborator.emit`,
unifying checkpointed loop/scan/fold AD helpers, and factoring shared
FlashAttention backward IR builders) with zero performance regression.

### Autodiff architecture cleanup & deduplication

- **Centralized JVP tangent mirroring (`parakeet/frontend/elab.py`, `parakeet/frontend/arrays.py`, `parakeet/transforms/autodiff.py`, `parakeet/transforms/ad_loops.py`, `parakeet/lib/core.py`):**
  Moved automatic tangent `Store` and `Assign` mirroring directly into
  `Elaborator.emit()`, evaluating tangent expressions before in-place overwrites
  while preserving canonical primal-then-tangent IR store ordering. Removed
  redundant manual JVP mirroring from `arrays.fill()`, `ScalarAdj.add()`,
  `store_element()`, `stack_arrays()`, `_store_leaf_slot()`,
  `_copy_state_leaves()`, and `backward_rev_for()`.
- **Shared AD building blocks (`parakeet/transforms/ad_builders.py`):**
  Centralized pytree flattening/unflattening (`flatten_tree`, `unflatten_tree`,
  `zero_like_tree`), dry-run tape probing (`dry_probe_tape`), and reusable
  FlashAttention / attention backward IR builders (`emit_row_dot`,
  `emit_dot_loop`, `emit_axpy_loop`, `emit_flash_dq_pair`, `emit_flash_dkv_pair`,
  `emit_stage_dot`, `emit_stage_axpy`, `emit_stage_axpy_pair`).
- **Unified loop, fold, and scan AD (`parakeet/transforms/ad_loops.py`, `parakeet/transforms/autodiff.py`):**
  Consolidated final loop state snapshotting onto `_snapshot_targets()` (using
  `el.copy_scalar()` for ping-pong safety) and shared scalar-combiner setup,
  dry probing, and step backpropagation across `checkpointed_fold` and
  `differentiate_scan`. Deleted dead `_fold` / `_fold_step` in `autodiff.py`
  and dead `_bwd_logsumexp` in `algebraic_vjp.py`.
- **Deduplicated attention backward builders & module boundaries (`parakeet/transforms/algebraic_vjp.py`, `parakeet/lib/ragged_lib.py`, `parakeet/lib/spatial_lib.py`, `parakeet/lib/adverbs.py`):**
  Moved forward `emit_ipa_attention` out of `algebraic_vjp.py` into
  `parakeet/lib/spatial_lib.py` and refactored `_bwd_flash_attn`,
  `_bwd_ipa_attn`, `_bwd_cce`, `_emit_flash_attn_hvp_tangent`,
  `_varlen_flash_attention_vjp`, and `_block_sparse_attention_vjp` onto the
  shared `ad_builders.py` IR helpers.
- **Documentation (`docs/autodiff.md`):**
  Added a concise table showing how each differentiable forward construct
  lowers into the core `Index*` IR operators and linked to Issue #133 for the
  longer-term IR-level AD roadmap.

## 1.16.0 (November 29, 2026)

Expanded wild pandas compatibility from 49/80 to 78/80 real-world tutorial
snippets using six general, zero-special-case compiler and Arrow mechanisms
(array protocol, compile-time `__getattr__` and functional `__setitem__`,
lazy `pandas.*` module registration, lexicographic `RaggedArray[uint8]`
factorization, naive Arrow timestamps with `.dt` calendar math, and pure-Python
DataFrame/GroupBy methods), fixed a latent filter-fusion scope bug, and added
a dedicated Porting Code to Parakeet guide.

### General compiler & Arrow protocols (zero library special-casing)

- **NumPy `__array__` protocol in `@par.jit` (`parakeet/frontend/elab.py`, `parakeet/lib/core.py`):**
  Any `@par.record` class implementing `def __array__(self, dtype=None)` now
  coerces cleanly inside every NumPy ufunc (`np.log`, `np.exp`, `np.sqrt`,
  ...), `np.where`, and array literals, unlocking `np.log(df.price)` and
  `np.where(df.price > 100, ...)` directly on `Series` and custom user wrappers.
- **Compile-time `__getattr__`, functional `__setitem__`, and `callable()` (`parakeet/frontend/elab.py`, `parakeet/lib/builtins_lib.py`):**
  Added general `__getattr__` delegation on records (with crisp compile-time
  `TypeInferenceError` when `AttributeError` is raised), local functional
  rebinding for `dict["k"] = v` and `_pk_setitem(key, value)` records (mirroring
  `obj.x = v`), and built-in `callable(obj)`.
- **Lazy optional `pandas.*` registration (`parakeet/lib/core.py`, `parakeet/frontend/elab.py`, `parakeet/pandas.py`):**
  Mirrored `_scipy_hooked` so top-level `pd.merge`, `pd.concat`,
  `pd.merge_asof`, `pd.cut`, `pd.qcut`, `pd.pivot_table`, `pd.isna`/`pd.isnull`,
  `pd.notna`/`pd.notnull`, `pd.Series`, and `pd.DataFrame` compile directly
  when `pandas` is imported (also fixing lazy `scipy.*` / `pandas.*` lookup
  inside `Elaborator.lift`).
- **Naive Arrow temporal formats (`parakeet/arrow.py`):**
  Added support for timezone-naive Arrow timestamps and dates (`tsn:` zero-copy
  `int64` nanoseconds, `tsu:`, `tsm:`, `tss:`, `tdD`, `tdm`) while continuing
  to reject timezone-aware timestamps loudly.
- **Filter-fusion scope ownership bug fix (`parakeet/transforms/fusion.py`):**
  Preserved existing `Scope` identity inside in-place rewriters
  (`_FoldIdenticalSelect` and `CollapseFilterChain`) so deduplicating or
  fusing filters inside `ForRange` loops never invents phantom owned variables
  on `ForRange.scope` or `ReleaseScope`.

### Expanded `parakeet.pandas` coverage & Porting guide

- **String-key factorization & `.dt` calendar accessor (`parakeet/pandas.py`):**
  Added order-preserving 8-byte prefix `uint64` sort + exact lexicographic
  tie-breaking on `RaggedArray[uint8]`, unlocking string keys across
  `groupby` (single and multi-key), `merge`, `unique`, `value_counts`,
  `sort_values`, and `drop_duplicates`. Added `DatetimeAccessor` (`.dt.year`,
  `.month`, `.day`, `.dayofweek`, `.weekday`, `.dayofyear`, `.quarter`,
  `.hour`, `.minute`, `.second`, `.nanosecond`, `.is_leap_year`).
- **Wild pandas DataFrame/Series/GroupBy methods (`parakeet/pandas.py`):**
  Added `df.col` and `gb.col` attribute access, `df["col"] = expr`, callable
  `df.assign(k=lambda d: ...)`, `df.pipe`, `df.apply(axis=0|1)`, `df.describe`,
  `df.corr`, `Series.corr`, `Series.replace`, `Series.interpolate`,
  `Series.isnull`/`notnull`, `reset_index`, integer `cut(x, bins=k)` & `qcut`,
  dense `PivotTable` via `pivot_table`, `GroupBy` multi-column defaults
  (`sum()`, `count()`, `mean()`, ...), `size()`, `first()`, `last()`,
  `nunique()`, `apply()`, `as_index=False`, and callable `[len, min, max]` in
  `agg()`.
- **Documentation & runnable examples (`docs/porting.md`, `docs/wrappers.md`, `examples/pandas_workflows.py`):**
  Added a new **Porting Code to Parakeet** guide covering pandas, NumPy/SciPy,
  Numba, PyTorch/JAX, plain Python OOP, and troubleshooting, expanded
  `docs/wrappers.md` with multi-step pandas examples and protocol explanations,
  and added runnable `examples/pandas_workflows.py`.

## 1.15.0 (November 29, 2026)

Ordinary undecorated Python classes, fieldless classes, `types.SimpleNamespace`,
and `super()` class inheritance now compile natively inside `@par.jit` and
`par.grad` with zero `@par.record` boilerplate; added compile-time vs. warmed
runtime Pareto scatter plots across CPU and NVIDIA A100 compilers; and
reorganized documentation navigation so Guide covers only how to use Parakeet
while compiler internals live under a dedicated Compiler section.

### Plain Python OOP & structs without `@par.record`

- **Automatic plain Python class records (`parakeet/syntax/records.py`, `parakeet/frontend/elab.py`, `parakeet/frontend/signature.py`):**
  Any user-defined pure-Python class (no `@par.record`, no `@dataclass`, no
  `__slots__`, no type annotations, and even zero instance fields) is now
  lowered automatically as a compile-time value record with zero `PyObject`
  overhead. Supports `__init__`, class constants, `@property`, `@staticmethod`,
  `@classmethod`, `__call__`, operator dunders, bound methods in `par.map`,
  functional field rebinding, order-independent `if`/`else` attribute
  initialization (canonical sorted field keys), and `par.grad` / `par.jvp`.
  Framework objects and classes defining `__array__` / Arrow protocols keep
  their dedicated staging paths; cyclic object graphs fail cleanly with
  `TypeError`.
- **`types.SimpleNamespace` & `super()` inheritance (`parakeet/syntax/values.py`, `parakeet/frontend/elab.py`):**
  Added native support for `SimpleNamespace(k=v, ...)` (passed in, constructed
  inside `@par.jit`, rebound, and returned) and class inheritance via zero-arg
  `super()` and explicit `super(Cls, self)` (including `super().__init__(...)`
  and `super().method(...)` across multi-level hierarchies and `par.grad`).

### Compile-time vs. runtime scatter plots & docs IA cleanup

- **Pareto scatter plots (`tools/gen_benchmark_figures.py`, `docs/release-benchmarks.md`):**
  Added 3 log-log scatter plots of cold compile time (s) vs. warmed runtime
  (ms) linking compiler systems on each benchmark:
  `bench-pareto-diverse-epyc24.svg` (24-core EPYC: Parakeet vs. Numba vs. JAX),
  `bench-pareto-cpu32-scibio.svg` (32-core CPU: Parakeet vs. Numba vs. PyKeOps),
  and `bench-pareto-a100-gpu.svg` (NVIDIA A100: Parakeet CUDA vs.
  `torch.compile` vs. JAX `jit`).
- **Cleaner docs organization (`mkdocs.yml`, `docs/index.md`, `docs/language.md`):**
  Separated `Guide` (strictly how to use Parakeet) from `Compiler` (operators,
  algebra, rewrites, pipeline, design), enabled top breadcrumbs
  (`navigation.path`) and Prev/Next footers (`navigation.footer`), and added
  cross-link maps and `On this page` navigation across guide and compiler pages.

## 1.14.0 (November 29, 2026)

Added a 7-algorithm diverse benchmark and example suite inspired by the Numba,
scikit-learn, SciPy, scikit-image, PyTorch, and JAX documentation (benchmarked
head-to-head on 24-core Colab AMD EPYC and NVIDIA A100), and fixed a subtle
automatic differentiation bug in `np.logaddexp` and `np.logaddexp2` at equal
inputs (`a == b`).

### Autodiff bug fix

- **Smooth `logaddexp` / `logaddexp2` derivatives at `a == b` (`parakeet/prims.py`):**
  Replaced separate `max`/`min` calls and the linear `a + ln(2)` tie branch
  with a single `ge`-selected `(hi, lo)` split (and an `same_inf`-only guard
  for equal infinities), giving exact 1st-order `(0.5, 0.5)`, 2nd-order
  `(+0.25, -0.25)`, and higher-order derivatives at finite `a == b` while
  eliminating `0.0 * NaN` poisoning in reverse-mode AD at `a == b == ±inf`.

### Diverse algorithm suite (24-core Colab AMD EPYC & NVIDIA A100)

- **Seven new idiomatic Pythonic workloads (`examples/diverse_algorithms.py`, `benchmarks/diverse_suite.py`, `tests/test_diverse_algorithms.py`):**
  1. **Sparse Graph PageRank (CSR SpMV, `100k` nodes, `2M` edges, 25 iters):**
     Numba leads (`9.61 ms`); Parakeet comprehension runs in `12.04 ms` (cold
     `0.21 s` vs. Numba `1.50 s`), ahead of PyTorch sparse CSR (`20.23 ms`),
     SciPy CSR (`65.72 ms`), and JAX `segment_sum` (`123.2 ms`).
  2. **2D Bilateral Image Filter (`512 × 512` CPU / `1,024 × 1,024` A100, `7×7`):**
     JAX leads on EPYC (`1.14 ms`) and A100 (`0.333 ms`); Parakeet's flat 2D
     comprehension runs in `5.88 ms` on EPYC (ahead of PyTorch unfold
     `32.74 ms` and `scikit-image` `110.4 ms`) and `0.567 ms` on A100 (within
     ~8% of `torch.compile` `0.525 ms`, compiling `12.4×` faster, and `4.6×`
     faster than PyTorch eager `2.61 ms`).
  3. **Log-Stabilized Sinkhorn Optimal Transport (`2,048²` CPU / `4,096²` A100):**
     JAX leads on EPYC (`71.96 ms`) and A100 (`5.32 ms`); Parakeet runs in
     `79.97 ms` on EPYC (within 4% of PyTorch `76.92 ms` and `22.2×` faster
     than SciPy `1,774 ms`) and `47.55 ms` on A100 (behind JAX and PyTorch on
     dense row-reduction bandwidth, compiling `44×` faster than JAX).
  4. **L2-Regularized Logistic Regression (`100k × 64` CPU / `200k × 64` A100, 50 GD steps):**
     Numba 1-pass leads on EPYC (`22.24 ms`) and JAX leads on A100 (`8.94 ms`);
     Parakeet fused 1-pass runs in `27.81 ms` on EPYC (cold `0.25 s` vs. Numba
     `1.18 s`), while `par.value_and_grad` runs in `319.9 ms` on EPYC (faster
     than PyTorch autograd `483.4 ms`) and `52.40 ms` on A100 (zero cuBLAS).
  5. **Batched Dynamic Time Warping (`1,000 × 128`):**
     Parakeet leads on EPYC (**2.63 ms**), `2.3×` faster than Numba (`6.00 ms`),
     `35×` faster than JAX `vmap + lax.scan` (`92.70 ms`), `54×` faster than
     PyTorch (`141.4 ms`), and `368×` faster than NumPy (`968.2 ms`).
  6. **Batched HMM Viterbi Decoding (`2,000 × 128 × 16`):**
     Parakeet leads on EPYC (**5.06 ms**), `2.4×` faster than Numba (`11.98 ms`),
     `5.0×` faster than JAX `lax.scan` (`25.03 ms`), `8.6×` faster than PyTorch
     (`43.30 ms`), and `69×` faster than NumPy (`348.3 ms`).
  7. **Batched RK4 Lorenz Chaotic ODE Ensemble (`100k × 500` CPU / `250k × 500` A100):**
     Numba leads on EPYC (`45.11 ms` vs. Parakeet `52.89 ms`, `4.5×` faster
     than JAX `236.6 ms` and `8.7×` faster than PyTorch `460.9 ms`), and
     Parakeet leads on NVIDIA A100 (**1.806 ms**, `3.0×` faster than JAX CUDA
     `5.410 ms` and `194×` faster than PyTorch eager `350.2 ms`).
- **Benchmark figures & docs (`docs/release-benchmarks.md`, `docs/gallery.md`, `tools/gen_benchmark_figures.py`):**
  Added raw JSONs (`colab-epyc24-diverse.json`, `colab-a100-diverse.json`) and
  11 single-panel SVGs (`bench-diverse-*-epyc24.svg`, `bench-diverse-*-a100.svg`).

## 1.13.0 (November 29, 2026)

Expanded Python comprehension support (ragged read filtering/trimming, nested
flatmaps, filtered triangular pairs, runtime set and dict comprehensions),
expanded bioinformatics benchmarks against `salmon`, `minimap2`, `Biotite`,
`SciPy`, and `Numba` on 24-core Colab AMD EPYC, and streamlined operator,
tiling, and pipeline documentation.

### Comprehensions & `SortedIndex`

- **Ragged-output list comprehensions (`parakeet/frontend/elab.py`):**
  Single-clause comprehensions over `RaggedArray` sources returning
  variable-length 1D slices (such as `[r for r, q in zip(reads, quals) if np.mean(q) >= 25.0]`
  and `[r[1:-1] for r in reads]`) now lower to two-pass parallel `IndexExpand`
  and return a `RaggedArray`.
- **Two-clause dependent & filtered comprehensions (`parakeet/frontend/elab.py`):**
  Nested dependent flatmaps (`[encode_kmer(r, j) for r in reads for j in range(len(r) - k + 1)]`)
  and filtered triangular pair searches (`[(i, j) for i in range(n) for j in range(i + 1, n) if sqdist(i, j) < r2]`)
  now lower to parallel two-pass prefix-sum expansion with zero `O(N*M)`
  materialization.
- **Runtime set & dict comprehensions (`parakeet/frontend/elab.py`, `parakeet/index.py`, `parakeet/lib/index_lib.py`):**
  Set comprehensions over runtime iterables lower to sorted deduplicated 1D
  arrays via `np.unique`, and runtime dict comprehensions lower to
  `SortedIndex` (now also supporting `d[k]` subscripting in addition to
  `d.get(k, default)`, `k in d`, and `len(d)`).

### Expanded bioinformatics suite & Colab 24-core EPYC benchmarks

- **Four new bioinformatics workloads (`examples/bio_extended.py`, `benchmarks/bio_head_to_head.py`):**
  Added multi-style implementations for protein backbone Ramachandran dihedrals
  (`_comp`, `_par`, `_numpy`, `_loop`), C-alpha contact maps (3D cell list,
  filtered comprehension, `par.filter_pairs`, `_loop`), FASTQ Q25 filtering +
  canonical 2-bit 21-mer counting (`rolling parfor`, read comprehension,
  `_loop`), and RNA-seq k-mer pseudoalignment + equivalence-class EM isoform
  quantification, benchmarked live on 24-core Colab AMD EPYC 7B13 against
  `salmon quant` v1.10.0, `minimap2` (`mappy`), `Biotite`, `Biopython`,
  `parasail`, `edlib`, `rapidfuzz`, `RDKit`, `Numba`, `PyTorch`, `SciPy`, and
  `NumPy`.

### Documentation

- Added focal 1-2 line `@par.jit` examples to `docs/index.md`.
- Documented operator generality (`k` inputs, ragged inputs, tiling status),
  when Parakeet can and cannot tile, why monoidal laws differ from classical
  fusion, and the exact 12-pass pipeline order in `docs/primitives.md` and
  `docs/algebra.md`.
- Replaced HTML side-by-side boxes (`pk-xform`) and detailed thesis-chapter
  dissections with clean Markdown tables across `docs/rewrites.md`,
  `docs/primitives.md`, `docs/algebra.md`, and `docs/philosophy.md`.

## 1.12.0 (November 29, 2026)

Expanded `parakeet.pandas` tabular operations, general object-style Python class
compilation via `@par.record`, and an 11-workload pandas & `@par.record`
benchmark suite measured on Colab 24-core AMD EPYC and Apple M1 Pro.

### Object-style Python classes (`@par.record`)

- **`@par.record` decorator & in-JIT `__init__` construction (`parakeet/api.py`, `parakeet/frontend/elab.py`):**
  Decorate ordinary (non-dataclass) Python classes with `@par.record` to
  construct instances inside `@par.jit` via their normal `__init__`, access
  `@property` and methods, functionally rebind attributes (`self.x = ...`),
  return typed instances to Python, and differentiate through them with
  `par.grad` with zero `PyObject` overhead.
- **`str.encode()` in compiled code (`parakeet/frontend/elab.py`):**
  Compile-time `str.encode("utf-8")` lifts directly to a `uint8` byte array
  inside `@par.jit`.

### Expanded `parakeet.pandas` coverage

- **String accessor (`Series.str`):** `str.len()`, `str.startswith()`,
  `str.endswith()`, `str.contains()`, `str.lower()`, and `str.upper()` over
  dense or nullable `RaggedArray[uint8]` columns (zero-copy with PyArrow
  strings).
- **Windows & time series:** `Series.expanding(min_periods=1).{sum,mean,min,max}()`;
  `Series.ewm(alpha=..., span=..., halflife=..., com=...).{mean,var,std}()`.
- **Series transforms, null handling & ranking:** `between()`, `where()`,
  `mask()`, `map()`, `apply()`, `ffill()`, `bfill()`,
  `rank(method="average"|"min"|"max"|"first", ascending=True)`, and `**`, `//`,
  `%` operators.
- **GroupBy, joins, binning & DataFrame ergonomics:**
  `SeriesGroupBy` (`df.groupby(...)["col"].agg([...])`), multi-key
  `df.groupby(["k1", "k2"])`, `merge_asof(left, right, on=..., direction="backward"|"forward"|"nearest")`,
  `cut(x, bins, right=True)`, `ppd.DataFrame({...})` dict constructor (in both
  Python and `@par.jit`), `df.loc[...]`, `df.shape`, `df.copy()`, and
  `df.drop_duplicates()`.

### Benchmarks

- Expanded [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/master/benchmarks/pandas_suite.py)
  from 4 to 11 workloads (adding multi-key GroupBy, `SeriesGroupBy`,
  `merge_asof`, EWM mean/std + expanding, `.str` pipeline vs. PyArrow and
  object strings, `ffill`/`clip`/`between`/`rank`, `cut` + GroupBy, and
  `@par.record` `Portfolio`), benchmarked live on Colab 24-core AMD EPYC 7B13
  and Apple M1 Pro with updated SVG charts in `docs/release-benchmarks.md`.

## 1.11.0 (November 28, 2026)

Zero-dependency Apache Arrow C Data Interface and full zero-sidecar `pandas`
interop, explicit library wrapper modules (`parakeet.numpy`, `parakeet.scipy`,
`parakeet.arrow`, `parakeet.pandas`) with lightweight cross-version parameter
support, `par.nn` / `par.optim` / `par.Alphabet`, direct PTX emission and TF32
Tensor Cores on CUDA, cleaned-up natural `nanoGPT` training benchmark using
`par.optim.adam_step`, reorganized and de-slopped docs with balanced benchmark
reporting, and fresh 24-core Colab EPYC & Apple M1 Pro suites.

### Arrow, pandas, and explicit library wrappers

- **Zero-dependency Arrow C Data Interface (`parakeet/arrow.py`):**
  Import and export `Table`, `MaskedArray`, and `RaggedArray` via
  `__arrow_c_array__` / `__arrow_c_stream__` using only Python `ctypes` (zero
  required `pyarrow` dependency). Supports numeric columns, bitpacked validity
  bitmaps, and variable-length UTF-8/binary buffers.
- **Full zero-sidecar pandas support (`parakeet/pandas.py`):**
  Pass real `pandas.DataFrame` and `pandas.Series` objects (on both pandas 2.x
  and pandas 3+) directly into `@par.jit` functions, or build pipelines with
  `parakeet.pandas`. Compiles filtering, `groupby` (both dynamic unique keys
  and dense integer codes), `merge` (`left`/`inner`), `sort_values`,
  `nlargest`/`nsmallest`, `rolling`, `ewm`, `pct_change`, `shift`, `diff`,
  `isin`, `fillna`, `dropna`, `assign`, and `concat` onto core array
  primitives with no special compiler backend for pandas.
- **Explicit wrapper modules & lightweight cross-version kwargs (`parakeet/numpy.py`, `parakeet/scipy.py`, `parakeet/lib/core.py`):**
  Separated library wrappers into clear modules with zero runtime import
  overhead when optional libraries are not imported. Added `aliases` and
  `compat_defaults` to `core.register` / `core.method` so wrapped functions
  accept renamed or newly introduced NumPy/SciPy keyword arguments across
  library versions without heavyweight version registries.

### Compiler & Python subset generalizations

- **Core primitives & Python semantics:**
  Generalized `par.scatter_reduce` (`add`, `min`, `max`, `prod`), `Record`
  dunder dispatch (`__getitem__`, `__len__`, `__contains__`, `__iter__`,
  arithmetic/comparison ops), differentiable `RaggedArray` boolean/integer
  indexing via `IndexExpand`, `np.unique(..., return_inverse=True)`,
  compile-time `dict` / `set` / f-strings, `str` methods, `sorted`, `iter`,
  and `in`.
- **Deep learning & sequence ergonomics (`parakeet/nn.py`, `parakeet/optim.py`, `parakeet/vocab.py`):**
  Added `par.nn.Module`, `par.optim` (`sgd_step`, `adam_init`, `adam_step`,
  `Adam` with standard PyTorch/JAX bias correction), compiled `par.tree_map`,
  and `par.Alphabet` / `par.Vocab` lookup tables.
- **CUDA TF32 Tensor Cores & Direct PTX (`parakeet/backends/ptx.py`):**
  Added inline PTX `mma.sync` TF32 matrix-multiply and monoidal kernels,
  coalesced `cp.async` linear cross-entropy, SM-aware tiling, persistent CUBIN
  disk caching, and a direct PTX 7.8 emitter selectable alongside `nvrtc` and
  `nvcc`.

### Documentation & benchmarks

- **Approachable docs & reference guides:**
  Added [`docs/wrappers.md`](https://rubinsteyn.com/parakeet/wrappers/)
  (supported/unsupported tables and lightweight API versioning guide),
  expanded [`docs/language.md`](https://rubinsteyn.com/parakeet/language/)
  (type system, rank/shape inference, Python subset semantics), refreshed
  [`docs/primitives.md`](https://rubinsteyn.com/parakeet/primitives/),
  [`docs/algebra.md`](https://rubinsteyn.com/parakeet/algebra/), and
  [`docs/rewrites.md`](https://rubinsteyn.com/parakeet/rewrites/) with SVG
  diagrams, and removed em dashes throughout the docs.
- **Benchmarks (`benchmarks/pandas_suite.py`, `benchmarks/scientific_suite.py`, `docs/release-benchmarks.md`):**
  Added NVIDIA A100, 32-core CPU, and Apple M1 Pro suites covering GPU
  pairwise/monoidal kernels, end-to-end nanoGPT, CUDA compilers, cold compile
  times, bioinformatics, tabular/pandas pipelines, and idiomatic Python style
  comparisons (`_numpy`, `_comp`, `_par`, `_scipy`, `_loop`), backed by
  committed raw JSON samples and single-panel SVG charts.

## 1.10.0 (November 26, 2026)

Pythonic custom derivative syntax (`@par.jit(jvp=..., vjp=...)`,
`@par.jvp_for`, `@par.vjp_for`), parameter-name differentiation (`wrt="w"`),
differentiable compiled `np.linalg.*` decompositions and solvers (including
differentiable Kabsch 3D protein RMSD), and expanded docstrings across
`parakeet/transforms/`.

### Automatic differentiation ergonomics

- **Inline & external custom rules (`parakeet/api.py`, `parakeet/lib/adverbs.py`):**
  `@par.jit(jvp=..., vjp=...)` and `@par.jvp_for(fn)` / `@par.vjp_for(fn)` let
  you attach custom derivatives without boilerplate wrapper decorators or tuple
  unpacking: `jvp` receives flat `(*primals, *tangents)` arguments, and `vjp`
  supports closure-style `vjp(*primals) -> (output, pullback)` (as well as
  explicit `(fwd, bwd)` pairs). Legacy `@par.custom_jvp` and `@par.custom_vjp`
  remain supported.
- **Parameter-name differentiation & keyword arguments (`parakeet/transforms/autodiff.py`):**
  `par.grad(loss, "w")`, `par.grad(loss, wrt=("w", "b"))`, and
  `par.value_and_grad(loss, wrt=...)` accept parameter names, positional
  indices, or tuples mixing both, and support calling the differentiated
  function with keyword arguments from Python or inside `@par.jit`.

### Differentiable compiled linear algebra & compiler documentation

- **Analytical VJP/JVP rules for compiled `np.linalg.*` (`parakeet/lib/linalg_lib.py`):**
  Added analytical reverse-mode and forward-mode derivatives for `det`, `inv`,
  `solve` (1D and 2D RHS), and `cholesky`, plus analytical reverse-mode rules
  for `eigh`, `eigvalsh`, `svd` (square, tall, wide, `compute_uv=True/False`),
  and `pinv`. Unlocks end-to-end differentiation through Gaussian process
  log-marginal likelihoods and branchless 3D Kabsch protein superposition
  (`examples/bio_algorithms.py::kabsch_rmsd`).
- **Compiler transform docstrings:** Added concise docstrings and invariant
  comments across `derivatives.py`, `verify.py`, `ad_loops.py`,
  `algebraic_vjp.py`, `pairwise_fold.py`, and `tile_scan.py`.

## 1.9.0 (November 26, 2026)

Pythonic string sequences, constant char-dict lookup tables, multi-output and
ragged `par.map`, compiled block-parallel BGZF DEFLATE inflate, overlapped
streaming FASTQ I/O, batched 3D `np.linalg.*`, and differentiable protein
backbone dihedrals.

### Compiler & language ergonomics

- **Direct string sequences:** Passing `list[str]` or `list[bytes]` to `@par.jit`
  packs equal-length ASCII strings into a 2D `uint8` array `(N, L)` and
  variable-length strings into a `RaggedArray[uint8]`.
- **Single-character ASCII comparisons & constant char-dict LUTs:** Expressions
  like `ch == "G"`, `seq == "C"`, `"A" <= ch <= "Z"`, and `ch in "CG"` compile
  directly against `uint8` bytes. Constant single-char dictionaries
  (`BASE_CODE = {"A": Base.A, ...}`) lower `BASE_CODE[seq]` and
  `BASE_CODE.get(ch, 4)` into a static 256-entry L1-resident lookup table.
- **Multi-output & ragged `par.map`:** Mapped functions can return tuples of
  scalars and/or fixed-shape arrays (unboxed into one fused parallel loop) and
  map directly over `RaggedArray` inputs.

### Bioinformatics, streaming I/O, and batched linear algebra

- **Block-parallel BGZF inflate & overlapped FASTQ streaming
  (`examples/bgzf_and_streaming_io.py`):** Full compiled RFC-1951 DEFLATE
  decoder (stored, fixed Huffman, and dynamic Huffman with a 9-bit fast LUT +
  LZ77) running in parallel across BGZF blocks (1,579 MB/s multicore inflate on
  Apple M1 Pro, 7.0x faster than Python `gzip`), paired with a double-buffered
  overlapped `zlib` + GIL-free Parakeet FASTQ QC pipeline (341 MB/s overlapped
  vs. 168 MB/s sequential, 906 MB/s with Parakeet BGZF + QC).
- **Batched 3D `np.linalg.*` & new solvers (`parakeet/lib/linalg_lib.py`):**
  Added `np.linalg.eigvalsh`, `np.linalg.pinv`, `np.linalg.lstsq`, and batched
  3D `(B, M, N)` support via `par.map` for `cholesky`, `det`, `solve`, `inv`,
  `qr`, `eigh`, `eigvalsh`, `svd`, and `pinv`.
- **Differentiable protein backbone dihedrals (`examples/bio_algorithms.py`):**
  Added vectorized Ramachandran `backbone_dihedrals(N, CA, C)` returning
  `(phi, psi, omega)` torsion angles, verified with `par.grad`.
- **Simplified Pythonic examples:** Rewrote C-style loops, magic ASCII numbers,
  and explicit `par.parfor` calls across `examples/bio_gallery.py`,
  `examples/bio_algorithms.py`, `examples/patro_longread_rna.py`,
  `examples/cudatree_gbdt.py`, and `examples/complex_fft_and_fasta.py`.

## 1.8.0 (November 26, 2026)

Compiled `np.linalg` matrix decompositions and solvers, seven classic
bioinformatics algorithms, a Rob Patro-style SSHash + Spearfish + Oarfish
long-read RNA aligner and quantifier, and published head-to-head bioinformatics
benchmarks (closing `#46`).

### Compiled `np.linalg` decompositions and solvers

- **`parakeet/lib/linalg_lib.py`:** Pure compiled implementations (zero
  external LAPACK dependency, callable inside `par.parfor`, supporting both
  `float32` and `float64`) for `np.linalg.cholesky`, `np.linalg.det`,
  `np.linalg.solve` (1D and 2D RHS), `np.linalg.inv`, `np.linalg.qr`
  (Householder `reduced` and `complete`), `np.linalg.eigh` (cyclic Jacobi,
  `UPLO="L"/"U"`), and `np.linalg.svd` (one-sided Hestenes Jacobi,
  square/tall/wide, `full_matrices`, `compute_uv`).

### Bioinformatics algorithms, long-read RNA alignment, and head-to-head benchmarks

- **Classic bioinformatics suite (`examples/bio_algorithms.py`):** 3-state
  affine-gap Gotoh alignment + traceback to RLE CIGAR, multi-word `uint64`
  Myers bit-vector edit distance, O(N) circular monotone-deque minimizer
  sketching, FM-index / BWT backward search over `RaggedArray[uint8]`,
  `par.flatmap` CIGAR expansion, profile HMM Viterbi + Forward-Backward
  posterior decoding, and Kabsch 3D protein superposition & RMSD using compiled
  `np.linalg.svd` and `np.linalg.det`.
- **Long-read RNA alignment & quantification (`examples/patro_longread_rna.py`):**
  SSHash-style streaming k-mer lookup over collapsed unitigs with
  `FrozenHashTable` sparse minimizer buckets, Spearfish shared-anchor
  projection and delta-mapping, and compiled Oarfish coverage-aware EM. On 80
  real human Ensembl isoforms (`TP53`, `PKM`, `MAPT`, `ACTB`), achieves 9.7x
  unitig collapse, 92.2% hash-lookup skip rate, 548.6 Mbp/s multicore mapping
  on Apple M1 Pro, and EM Pearson `r = 0.965`.
- **Head-to-head bioinformatics benchmarks (`benchmarks/bio_head_to_head.py`):**
  Replicate median + IQR comparison against `edlib`, `Biopython`, `Biotite`,
  `RDKit`, and `NumPy`, published in `docs/release-benchmarks.md` and
  `docs/bioinformatics.md` alongside the overlapped CPU I/O and decompression
  architecture notes.

## 1.7.0 (November 25, 2026)

Adaptive 3-tier ragged parallelism, fused segmented 2D histograms with
histogram subtraction, parallel ragged sample partitioning, and an end-to-end
CudaTree-style adaptive BFS -> DFS GBDT tree builder and benchmark (closing
`#82` and `#83`).

### Irregular tree & ragged parallelism primitives

- **`par.partition_by_size(offsets, block_thresh=1024, warp_thresh=64)` and
  `par.segmented_parfor(body, offsets, ...)`:** Classifies CSR segments into
  heavy, medium, and light work-size tiers so skewed power-law distributions
  (such as 1 giant node alongside thousands of tiny leaves) dispatch cleanly
  across CPU, multicore, Apple Metal, and CUDA without warp/SIMD-group
  starvation.
- **`par.segmented_histogram2d(node_ids, bins, grads, hess, n_nodes, n_bins)`:**
  Single-pass fused 2D `(grad, hess, count)` scatter-add over `(node_id, bin_id)`
  via `IndexScatter`, pairing directly with histogram subtraction
  (`large_child = parent - small_child`) to cut histogram work by up to 2x.
- **`par.ragged_partition(sample_ids, offsets, goes_left)`:** Parallel stable
  partitioning of active CSR sample-index frontiers into left/right child
  segments on CPU, multicore, Apple Metal, and CUDA.
- **CudaTree adaptive BFS -> DFS GBDT example & benchmark:** Added
  `examples/cudatree_gbdt.py` (level-wise BFS with histogram subtraction
  handing off small subtrees to a single fused thread-per-subtree DFS kernel
  using `par.fixed_list` scratch) and `benchmarks/tree_models.py` (median + IQR
  benchmark on balanced and skewed datasets).

## 1.6.0 (November 25, 2026)

Unboxed `complex64`/`complex128` arithmetic and Wirtinger AD, plus compiled
byte/ASCII parsing helpers (`split_bytes`, `parse_int64`, `parse_float32`,
`parse_float64`) for FASTA/CSV ingestion (Python Semantics Wave 3, closing
`#81`).

### Unboxed `complex64` and `complex128`

- **Zero-copy `(re, im)` lowering:** `np.complex64`, `np.complex128`, and
  Python `complex` values lower cleanly onto pairs of real `float32`/`float64`
  views and scalar expressions, working out of the box across CPU, multicore,
  Apple Metal (`complex64`), and CUDA without IR or backend changes.
- **Complex math and linear algebra:** Supports `+`, `-`, `*`, `/`, `**`,
  `==`, `!=`, `abs`, `conj`/`conjugate`, `.real`, `.imag`, `np.angle`,
  `np.exp`, `np.log`, `np.sqrt`, `np.sin`, `np.cos`, `np.matmul`/`@`, `np.dot`,
  `np.vdot`, `np.sum`, `np.mean`, `np.cumsum`, `np.where`, `np.concatenate`,
  `np.stack`, indexing/slicing, and in-place updates with NEP 50 promotion.
- **Wirtinger automatic differentiation:** `par.grad`, `par.value_and_grad`,
  and `par.jvp` differentiate real-valued losses over `complex64`/`complex128`
  arrays automatically.

### Byte and ASCII parsing helpers

- **`par.split_bytes(buf, sep, skip_empty=False)`:** Data-parallel delimiter
  splitting of `uint8` / `bytes` buffers into `RaggedArray[uint8]` with zero
  `PyObject` allocation.
- **`par.parse_int64`, `par.parse_float32`, `par.parse_float64`:** Compiled
  ASCII integer and floating-point parsers (with optional signs, decimals, and
  exponents) operating on single `uint8` slices or in parallel over
  `RaggedArray[uint8]`.
- **New runnable example:** Added `examples/complex_fft_and_fasta.py`
  (Cooley-Tukey radix-2 FFT, spectral filter Wirtinger gradient, and compiled
  FASTA/CSV byte ingestion).

## 1.5.0 (November 25, 2026)

Local Python lists, GPU-safe fixed-capacity scratch buffers, dynamic-shape
array/ragged loop rebinding, and zero-allocation `itertools` combinators
(Python Semantics Wave 2, closing `#80`).

### Lists, growable CPU vectors, & GPU scratch stacks

- **Compile-time static `list`:** Straight-line and unrolled `outs = []` with
  `.append()`, `.extend()`, `.pop()`, `.clear()`, indexing/slicing, and
  consumption by `np.stack`, `np.concatenate`, `np.array`, and
  `RaggedArray.from_sequences` lowers away before IR emission and composes
  seamlessly with `par.grad`.
- **Runtime growable CPU `list[T]`:** Lists mutated inside runtime `for`/`while`
  loops or dynamic `if` branches automatically promote to a refcounted
  homogeneous growable buffer (`buf`, `len`, `cap`) with geometric doubling and
  zero-copy conversion to `ArrayVal` (`par.config.verify=True` clean).
- **`par.fixed_list(capacity, dtype)`:** Fixed-capacity stack-allocated scratch
  buffer (`ir.Alloc(..., stack=True)`) emitted natively as thread-local stack
  arrays on CPU, multicore, CUDA, and Apple Metal with zero `malloc` and runtime
  bounds/capacity checks.
- **Dynamic-shape loop rebinding:** Verified runtime shape rebinding for both
  `ArrayVal` (e.g., `arr = arr[arr > thresh]`) and `RaggedArray` across `while`
  and `for` loops under `par.config.verify=True`.
- **Static `itertools` & generators:** Zero-allocation compilation for
  `itertools.pairwise`, `itertools.islice`, `itertools.chain`,
  `itertools.product`, and `itertools.batched` in `for` loops and generator
  expressions (`sum(...)`, `np.array(...)`).

## 1.4.0 (November 25, 2026)

Broader idiomatic Python semantics lowered cleanly at elaboration time with
zero `PyObject` overhead: non-frozen `@dataclass` records with pure methods,
`@property`, `__call__`, and functional field rebinding; full structural
`match`/`case` destructuring; compile-time `isinstance`/`hasattr`/`getattr`
dead-branch pruning; and `*args`/`**kwargs`, `functools.partial`, and
`operator.*` call ergonomics (Python Semantics Wave 1, closing `#79`).

### Non-frozen `@dataclass`, methods & `@property`

- **Non-frozen `@dataclass` records:** Both frozen and regular `@dataclass`
  objects compile to unboxed compile-time records across `@par.jit`, `par.grad`,
  and `par.jvp` (with discrete metadata fields treated as zero-tangent static
  leaves).
- **Functional local field rebinding:** `obj.x = new_x`, nested `obj.a.b = v`,
  and augmented updates `obj.x += v` rebuild the compile-time record chain
  functionally (value semantics, zero heap mutation); including across loops
  and branches.
- **Pure methods, `@property`, `@staticmethod`, `@classmethod`, & `__call__`:**
  Methods and properties on `@dataclass` and `NamedTuple` records inline like
  ordinary helper functions; bound methods on records can also be passed
  directly from Python into `@par.jit` and `par.map`.

### Structural `match`/`case`, `isinstance`/`hasattr`, & call ergonomics

- **Extended structural `match`/`case`:** Added `MatchMapping` (`case {"k": v, **rest}:`),
  starred array patterns (`case [first, *mid, last]:`), and class patterns for
  non-frozen dataclasses, `RaggedArray`, `np.ndarray`, `dict`, and `tuple`.
- **Compile-time `isinstance`, `hasattr`, & `getattr`:** Resolved statically
  against the specialization key (including Python 3.10+ union types `A | B`,
  user dataclasses, `NamedTuple`, and `RaggedArray`) with guaranteed dead-branch
  pruning.
- **Call ergonomics:** Full `**kwargs` collection and `**d` unpacking,
  `functools.partial` (both inside `@par.jit` and passed from Python), and
  `operator.*` callables (`operator.add`, `operator.mul`, `operator.itemgetter`,
  `operator.attrgetter`, etc.) including associative `par.reduce`/`par.scan`
  combiners.
- **New runnable gallery example:** Added `examples/protein_and_layers.py`
  (`ProteinBackbone` + `MLPBlock` with polymorphic dense/`RaggedArray` dispatch
  and reverse-mode AD).

## 1.3.0 (November 25, 2026)

Composable forward-mode, general reverse-mode, and higher-order automatic
differentiation (`jvp`, `vjp`, `linearize`, `linear_transpose`, `hvp`,
`jacfwd`, `jacrev`, `hessian`, `@custom_jvp`), zero-`O(T^2)` rematerialized
attention JVP/HVP, idiomatic `np.add.at` and `for`-loop scatter lifting, and a
documentation and examples overhaul (AD Upgrade Wave 2, closing `#76`, `#77`,
and `#78`).

### Forward-mode AD, general VJPs & linear transposes

- **`par.jvp` & `@par.custom_jvp`:** Symbolic forward-mode differentiation over
  scalars, arrays, matmul/einsum, reductions (tie-averaged `min`/`max`,
  zero-safe `prod`), scans, folds, `map`, gather/scatter, `if`/`else`,
  runtime `for`/`while` loops (in `O(1)` extra memory), `NamedTuple` / frozen
  `@dataclass` records, and `RaggedArray`s.
- **General non-scalar `par.vjp`, `par.linearize`, & `par.linear_transpose`:**
  Full reverse-mode pullbacks for array, tuple, record, and `RaggedArray`
  outputs, plus exact linear operator transposes satisfying
  `⟨JVP(x; v), u⟩ == ⟨v, VJP(x; u)⟩`.
- **Higher-order AD (`par.hvp`, `par.jacfwd`, `par.jacrev`, `par.hessian`):**
  Forward-over-reverse Hessian-vector products across MLPs, LayerNorm,
  checkpointed `for` loops, and FlashAttention. Also lifted reverse-over-reverse
  `grad(grad(...))` cliffs for `np.stack`, `np.cumsum`, gather indexing,
  scatter-add, and scalar 1-to-1 `par.map`.

### Composable algebraic AD & indexing adjoints

- **Zero-`O(T^2)` attention JVP & HVP:** Fused dual `(S, dS) -> (O, dO)`
  monoidal tiling and parallel rematerialized HVP tangent emission drop all
  quadratic `O(T^2)` allocations during both `par.jvp` and `par.hvp` (reported
  by `par.show_rewrite`).
- **Composable `ALGEBRAIC_AD_RULES` registry:** Unified FlashAttention,
  Cut Cross-Entropy, softmax, and LayerNorm / RMSNorm rematerialization rules
  and enabled algebraic tape optimization inside checkpointed runtime `for`
  loops.
- **`topk`, `sort`, `FrozenHashTable`, & `SortedIndex` AD:** Added reverse-mode
  and forward-mode differentiation for `par.topk` / `par.topk_fold`, `np.sort`,
  `FrozenHashTable.get`, and `SortedIndex.get`.
- **Multi-store vertical fusion fix:** Hardened `match_single_output_map` and
  `match_single_output_scan` to reject multi-store prefixes, fixing a compiler
  bug exposed by fused primal+tangent `IndexMap`s.

### Idiomatic scatter lowering & documentation overhaul

- **`np.add.at` and `for`-loop scatter lifting:** `np.add.at(out, idx, vals)`
  and canonical `for i in range(n): out[idx[i]] += vals[i]` loops (including
  multi-histogram bodies sharing an index binding `b = bin_ids[i]`) now lift
  directly to `IndexScatter`, fuse sibling histograms into one privatized
  traversal, and differentiate cleanly under both `grad` and `jvp`.
- **Consistent NumPy idioms & pedagogical gallery:** Standardized docs and
  examples on `np.*` helpers (`np.minimum`, `np.add`, `np.add.at`, etc.)
  alongside `@par.jit` / `par.*` operators, replaced bare `Law 1..6` shorthand
  outside `docs/algebra.md` with plain-English optimization descriptions, and
  reordered the [Kernel gallery](https://rubinsteyn.com/parakeet/gallery/)
  progressively from pairwise NumPy fusion to attention and end-to-end training.

## 1.2.0 (November 25, 2026)

Major automatic differentiation upgrade: IR-level checkpointed reverse loops
for runtime-bound `for`/`while` loops, `par.fold`, and general `par.scan`,
plus `par.stop_gradient`, `@par.custom_vjp`, and `@par.checkpoint` (AD Upgrade
Wave 1, closing `#75` and advancing `#77`).

### Reverse-mode AD through runtime & long loops

- **IR-level `O(sqrt(T))` checkpointed reverse `for` loops:** Loops over
  runtime-length ranges or arrays (`for t in range(T):`, `for t in range(weights.shape[0]):`)
  and long static loops (`> 32` iterations) compile once to a two-level
  checkpointed reverse loop in IR without unrolling or recompiling per length,
  removing the `MAX_UNROLL = 4096` cliff.
- **IR-level `O(log T)` checkpointed reverse `while` loops:** Runtime-converging
  `while` loops (fixed-point solvers, adaptive ODE/relaxation steps) now
  differentiate through a fixed-slot (`64` slots) stride-doubling online
  checkpoint schedule with bounded memory.
- **Checkpointed `O(sqrt(N))` `par.fold` & differentiable general `par.scan`:**
  Arbitrary non-monoidal `par.reduce`/`par.fold` and 1-D `par.scan` now
  differentiate via checkpointed reverse segments without storing full `O(N)`
  histories.
- **Rewrite inspection:** `par.show_rewrite(par.grad(...), ...)` now reports
  `AD: Checkpointed Reverse Loop` when checkpointed reverse loops are emitted.

### Explicit AD control primitives

- **`par.stop_gradient(x)`:** Zero-copy gradient barrier across scalars, arrays,
  tuples, `RaggedArray`, and records (for straight-through estimators, target
  networks, and stop-gradient RL losses).
- **`@par.custom_vjp` (`.defvjp(fwd, bwd)`):** User-defined reverse-mode rules
  supporting multi-output pytree values, auxiliary residuals, and higher-order
  differentiation.
- **`@par.checkpoint` (rematerialization):** Explicit activation checkpointing
  that re-runs the forward block during backpropagation while composing
  cleanly with Law 2 FlashAttention / LayerNorm rematerialization.
- **Record static metadata leaves:** Non-float fields inside `NamedTuple` and
  frozen `@dataclass` records now pass through AD as zero-tangent static leaves.

## 1.1.0 (November 25, 2026)

Major expansion of Parakeet's GPU schedules, algebraic data structures,
scientific/bioinformatics primitives, and documentation; unified under one
top-level `import parakeet as par` (`@par.jit`, `par.*`) interface.

### Unified namespace, docs & benchmarks

- **Single unified `parakeet` namespace:** Exported `fold`, `topk`,
  `topk_fold`, `tanimoto_topk`, `ipa_attention`, `show_rewrite`,
  `RewriteReport`, `scatter`, `iscan`, `iscatter`, and `ifilter_reduce`
  directly on top-level `parakeet` (with `parakeet.dsl` retained as a
  backward-compatible alias). Standardized examples and docs on
  `import parakeet as par` (`@par.jit`, `par.*`).
- **Reproducible benchmark figures & overhaul:** Added
  `tools/gen_benchmark_figures.py` generating per-replicate scatter + IQR +
  median SVGs (`bench-pairwise-l4.svg`, `bench-scaling-1nn.svg`,
  `bench-workloads-l4.svg`) directly from `docs/assets/colab-l4-0dcb7d5.json`,
  reorganized the [Benchmarks](https://rubinsteyn.com/parakeet/release-benchmarks/)
  page by workload category, connected `README.md` directly to runnable
  implementations, and updated the NYU history links (Rubinsteyn 2014 thesis,
  Hielscher et al. 2013 `arXiv:1304.1835`, HotPar '12).
- **Bioinformatics & structural biology guide:** Added the
  [Bioinformatics & structural biology](https://rubinsteyn.com/parakeet/bioinformatics/)
  gallery (`examples/bio_gallery.py`) and reproducible benchmark suite
  (`benchmarks/bio_workloads.py`).

### GPU schedules & matrix units

- **Tiled GPU pairwise folds:** Broadcasting NumPy and nested-map/structured
  `par.fold` exact 1-NN and inverse-distance smoothing now stream shared-memory
  score tiles (`16 KiB`/block) on CUDA and Metal with exact first-index tie and
  NaN semantics; **4.8× faster** (`2.60 ms → 0.54 ms`) and **21× less global
  scratch** (`64 MiB → 3 MiB`) at `1,024 × 16,384 × 32` on NVIDIA L4.
- **Hardware matrix units in monoidal kernels:** Enabled Metal
  `simdgroup_matrix` and CUDA TF32 WMMA inside Law 1 rescaled-monoid kernels
  (FlashAttention, RBF, linear cross-entropy, nanoGPT training).
- **Device-resident GPU scans & reductions:** Kept GPU prefix scans, small GPU
  reductions, and extrema values device-resident without host round-trips.

### New algebraic primitives & data structures

- **First-class `RaggedArray` (CSR) & segmented operators:** `RaggedArray`,
  `segment_ids`, `segmented_map`, `segmented_reduce`, `segmented_scan`,
  `segmented_softmax`, and differentiable `varlen_flash_attention` with ragged
  reverse-mode AD (`par.grad` preserves offsets structurally).
- **1-to-K ragged compaction (`IndexExpand`):** Added `par.flatmap` and
  `par.filter_pairs` (two-pass count → prefix-sum → emit) with dead-output
  elimination and AD gather support.
- **Parallel sorting, search & lookup tables:** Parallel radix `sort` /
  `argsort` / `unique`, fusible `searchsorted`, `SortedIndex`, and static
  open-addressed `FrozenHashTable`.
- **3D spatial pruning & block-sparse attention (Law 5 generalized):**
  `morton_order`, 3D AABB `spatial_cutoff_sum`, and CSR `BlockMask`
  `block_sparse_attention` with forward + backward AD.
- **2D / banded semiring DP (`IndexWavefront`):** Added `par.wavefront`,
  `par.batched_wavefront`, and Law 2 checkpointed differentiable
  `par.soft_align` (Smith-Waterman / Needleman-Wunsch / soft-DTW).
- **Vector-valued Carry folds & pair-biased / IPA attention:** Multi-slot
  `Carry` folds powering exact `par.topk`, `par.topk_fold`, `par.tanimoto_topk`,
  and Law 1+2 `par.ipa_attention`.
- **Zero-copy bytes, bitops & Python ergonomics:** Zero-copy `uint8` bytes /
  `mmap` inputs, `popcount`/`clz`/`ctz`/`rotl`/`rotr`/`bswap`, `bf16_to_f32` /
  `f32_to_bf16`, `IntEnum`, scalar `match`/`case`, frozen `@dataclass`
  `dataclasses.replace`, and structured NumPy views.

## 1.0.0 (November 24, 2026)

A ground-up rewrite for modern Python.  The `@jit` decorator, the adverbs
(`map`, `reduce`, `scan`, `allpairs`, `imap`, ...) and the overall idea are
unchanged; everything underneath is new.

### Algebraic operators

- The same CPU tile schedule serves exact nearest-neighbor queries written as
  broadcasting NumPy or nested parallel maps. It merges a distance and index
  per query and preserves the first index on ties.
- Two weighted histograms over shared bin IDs can fuse into a single traversal.
  Structured folds accept tuples and named records with a user-defined merge.
- Algebraic rewrites cover online normalized sums, their gradients, reassociation
  of contractions, and chunked affine scans. The rewrite inspector shows which
  passes fired for a given function and input.
- The [gallery](https://rubinsteyn.com/parakeet/gallery/) includes runnable
  examples. The [release benchmarks](https://rubinsteyn.com/parakeet/release-benchmarks/)
  compare five workloads with general-purpose and specialist implementations on
  a four-vCPU worker and an NVIDIA A10.

### Highlights

- **`grad` and `value_and_grad`:** reverse-mode differentiation as an adverb.
  Element-wise operators, reductions, matrix products, views, `map` and
  `allpairs` with your own functions all have derivative rules; loops of known
  length are unrolled; anything without a rule raises instead of returning a
  wrong gradient. `examples/nanogpt.py` and `examples/convnet.py` train with it.
- **More of `grad`:** `cumsum`, `sort`, `einsum`, stacks of matrices, folds
  with any function, and `if` statements on run-time conditions (both branches
  run, results are selected). The derivative of a `map` runs in parallel.
- **A middle end:** elaboration now produces operator statements (`IndexMap`,
  `IndexReduce`, `IndexScan`, `IndexFilter`, printed by `spec.operators`) and a pipeline of passes rewrites
  them before they become loops. Tiling is one such pass, a pattern match on
  the IR instead of a trial elaboration; **vertical fusion** (`Map→Map`
  including matmul epilogues, `Scan→Map` into `emit`, `Map→Filter`,
  `Map→Reduce`), **filter fusion** (`Filter→Filter` and `Filter→Reduce`:
  `np.sum(x[x > 0])` is one loop and allocates nothing), **sibling fusion**
  (`x.min(), x.max()` and `np.sin(x), np.cos(x)` each share one loop),
  **reduction interchange** (`np.sum(X, axis=0)` becomes L1-tiled contiguous
  SIMD loops), and dead-operator elimination all run at this level;
  `find_broken_transform` bisects the pass list; `config.skip_transforms`
  switches passes off.
- **General operators:** `reduce`, `scan` and `filter` take several arrays
  with `map=` (and `emit=`); `np.einsum`; `@` on stacks; reductions over
  several axes in one pass; tiling for maps of any rank.
- **Parallel primitives:** prefix scans (`cumsum`), filters (`x[mask]`,
  `nonzero`) and `argmin`/`argmax` run in parallel, on CPUs and GPUs.
- **GPU:** arrays stay on the device between the loops of one call; a loop is
  sent to the device by the work in it, not its element count.
- **BLAS:** float matrix products call the BLAS NumPy uses.
- **Tiling:** two-dimensional maps of reductions (`@`, `allpairs` distances, ...)
  run a cache-sized tile at a time with their reductions jammed 2×4. A
  1024×1024 matrix product is 2× faster on one core and 3× on all of them.
- `np.sort` and `np.argsort` take `axis` and sort every lane in parallel
  (N-d input used to be flattened without saying so).
- The dimensions of an array argument can be compile-time constants when the
  code needs them to be (`range(w.shape[0])` in a loop that must be unrolled).
- `parakeet.macro` and `parakeet.find_broken_transform` are back, and the code
  is laid out in `frontend/`, `syntax/`, `transforms/` and `lib/` again.
- Faster compiles for large functions: identical loop bodies are compiled once.
- **Checked on real NVIDIA hardware.** The whole suite passes with every
  parallel loop forced onto a Tesla T4 (`tools/colab_job.py`, run on demand
  with `runplz colab`; not part of CI).
- **Reads like Parakeet again:** two-space indentation, `parakeet.prims` and
  `parakeet.ndtypes`, and the 0.x helpers `typed_repr`, `specialize`,
  `run_python_fn`, `openmp_available`, `rank`/`size`/`shape`, plus the old
  `config.opt_fusion` / `config.print_*` option names.
- Fixed: two arguments of one GPU kernel that view the same memory now share a
  device buffer (previously one of them could read a truncated copy).

- **Python 3.11+ and NumPy 2**, no dependencies besides NumPy and a C compiler
  (the `dsltools`, `appdirs`, `llvmpy` and PyCUDA dependencies are gone).
- **New frontend.** Functions are elaborated directly into a typed loop IR:
  calls are inlined, closures/tuples/slices are resolved at compile time, and
  array expressions are fused into their consumers.
- **Backends:** sequential C; multi-core through a built-in thread pool, OpenMP
  or Grand Central Dispatch; **Apple GPUs through Metal**; **NVIDIA GPUs through
  CUDA** (CuPy/NVRTC, no `nvcc` needed).  GPU backends fall back to the CPU per
  loop, with a warning that says why.
- **NumPy-exact typing** (NEP 50): result dtypes match NumPy, including the
  treatment of Python scalars.
- **Safety:** bounds checks, shape checks, division and domain checks raise the
  same exceptions NumPy/Python would; compile errors carry the source location
  and the chain of inlined calls; reference-counted temporaries are freed
  eagerly (no more leaks in loops).
- **Much larger language subset:** early `return`, `break`/`continue`, `while`,
  keyword/default/`*args` arguments, walrus, `assert`/`raise`, boolean-mask and
  integer-array indexing (reads and writes), in-place operators with NumPy
  aliasing semantics, 0-d and empty arrays, all integer/float dtypes.
- **Much larger library:** ~200 NumPy functions and methods, `np.random`
  (a counter-based generator that is reproducible in parallel and on GPUs),
  sorting, `math`, and most numeric builtins.
- Globals and closure variables are read at call time (no stale constants);
  arguments that must be compile-time constants (such as `axis`) are
  specialised on demand.
- Compiled modules are cached on disk and shared between processes.
- `parakeet.config`, `parakeet.options(...)`, `PARAKEET_*` environment
  variables, `f.specialize(...).ir/.source/.kernels`, `available_backends()`.

### Removed

- Python 2 support, the LLVM backend, the `interp` backend (use
  `backend="python"`), `typed_macro`/`staged_macro`, and most of the old
  `config.opt_*` flags.

---

# Releases before the rewrite

## 0.24 / March 24th, 2014
- cache compiled code by hash of generated C source
- tuple slicing
- fixed (or disabled) unreliable optimizations
- casting between array types using map over elements

### 0.23 / November 21st, 2013 ###

- Generalized StrideSpecialization to ValueSpecialization 
- Significantly decreased overhead of calling into Parakeet (though still ~500x slower than a normal Python call)

### 0.22 / November 20th, 2013 ###

- Changed NumPy calls to use newer API, cuts down on number of compile warnings
- If compilation fails, retry using distutils, may help some people on Windows

### 0.21 / November 19th, 2013 ###

- Got rid of testing dependency on SciPy
- Deleted unused and unfinished optimizations
- Small misc. bugs 

### 0.20 / November 19th, 2013 ###

The last release added experimental CUDA support but the performance was terrible. This release includes lots of tweaks and optimizations necessary for getting beneficial speedups on the GPU. However, the default backend remains OpenMP since some program constructs will not work on the GPU and the nvcc compile times are unacceptably slow.

- Expanded and generalized fusion optimization
- Filled in missing methods from shape inference
- Using ShapeElimination on every function (repurposes the shape inference results as a symbolic execution optimization)
- Fixed lots of small bugs in other optimizations exposed by ShapeElimination
- Shaved off small amount of compile time by moving away from Node pseudo-ASTs to regular Python constructors
- Hackishly added int24 just as a sentinel for default values in reductions that need to cast up to int32 from bool, int8, int16.
- Eliminate redundant & constant array operator arguments with SpecializeFnArgs

### 0.19 / November 4th, 2013 ###

- Added experimental CUDA backend (use by passing _backend='cuda' to functions wrapped by @jit)

### 0.18 / October 30th, 2013 ###

- Added OpenMP backend (runs most map-like computations across multiple threads)
- Stack-allocate representations for all structured types in C
- Disabled Flattening -- tricky transform needs careful audit
- Debugged and enabled CopyElimination
- Fixed negative step in slices 
- Added RLock around AST translation to play nice with Python threads (thanks Russell Power)
- Fixed link argument order for building on cygwin in Windows (thanks Yves-Rémi Van Eycke)

### 0.17 / October 9th, 2013 ###

- Added support for binding multiple variables in a for loop (i.e. "for (x,(y,z)) in enumerate(zip(ys,zs)):")
- More array constructors support 'dtype' argument 
- macros can now generate wrapper functions with keyword arguments 
- lib_helpers._get_type can pull element types out of a wider range of values 
- Added more unit tests from Python benchmarks 
- Added option to manually specify compiler in c_backend.config.compiler_path
- Slightly better support for negative indexing but negative step sizes are still mostly broken 
 
### 0.16.2 / October 1st, 2013 ###

- Moved version info into submodule so setup.py can run without full dependencies (thanks rjpower). 
- Fixed support for references to global arrays.
- Make C backend respect runtime changes to config flags. 
- Got rid of unncessary linking against libpython. 

### 0.16.1 / September 30th, 2013 ###

- Fixed bugs in C backend and a several optimizatons.
- Only print stderr if C backend fails to compile.  

### 0.16 / September 27th, 2013 ###

- Added flattening transformation which gets rid of all structures except scalars and pointers.
- Created new C backend which compiles with either gcc or clang.
- Disabled some of the more powerful optimizations (i.e. scalar replacement) which might introduce bugs. 
- Revamped the optimization pipeline to avoid running duplicate transformations and allow for better logging. 
- "Indexify" all adverbs by turning them into ParFor/IndexReduce/IndexScan. 

