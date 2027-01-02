# Parakeet Benchmark Suite

All Parakeet benchmarks share a central registry (`benchmarks/registry.py`),
timing/provenance harness (`benchmarks/harness.py`), and unified CLI
(`python -m benchmarks`).

## Listing available benchmarks

```bash
python -m benchmarks --list
```

## Alignment processing on CPU

Run `python -m benchmarks --device cpu --benchmarks cigar_walk --scale suite`
to project 100k alignments onto 32 loci, decode the overlapping bases, and
extract three BAM tags. The two timings separate projection from tag extraction.
The default input uses 2k reads and eight loci. The runner compares both
Parakeet backends with Numba and Python and verifies every output field.

## Workloads and compiler comparisons

- The Poisson benchmark computes a Gauss-Seidel correction on a 3D grid and checks its sensitivity against an independent float64 calculation.
- The sequence benchmark reads 32-base windows from a two-bit reference. Document-frequency queries count distinct documents containing a term, including queries without matches.
- Matrix and graph workloads propagate rewards through four Markov transitions, find two-hop routes, and project grouped-query attention inputs. The activation and key projections use different widths.
- The dictionary benchmark finds orders that shipped or await pickup. Null status matches neither condition.

The full report keeps tiling and shape-reuse measurements in the appendix. The highlights page links to the corresponding workloads in the full report.

## Sampling and variability

The shared timer validates the first result before collecting warm samples.
It keeps samples in acquisition order and sorts a copy to compute the median
and interquartile range. Quartiles use inclusive linear interpolation, the
same convention as NumPy's default percentile method. A single sample has
zero spread. Set `--min-window-s` to collect additional samples for short
calls. The sampler caps long calls to bound the time spent on slow baselines.
When a CUDA workload records launches, each count matches one timed sample.
The mean excludes compilation, verification and warmup calls. A call that
issues no kernel fails verification. Archived measurements retain the
statistics recorded at the time.

## Running locally

```bash
# Matched CPU suite (array, diverse, nanogpt)
python -m benchmarks --benchmarks array,diverse,nanogpt --device cpu --scale suite --out-dir /tmp/parakeet-suite

# GPU bioinformatics and scientific computing workloads
python -m benchmarks --benchmarks bio,scientific --device cuda --out-dir /tmp/parakeet-gpu-scibio
```

## Release benchmarks on Google Cloud

For every release, use Compute Engine for both the 32-physical-core CPU and
NVIDIA A100 runs. Match the release commit, benchmark selection, shapes and
package versions. Record the commit, zone, machine type, provisioning model,
hardware, driver, and CPU topology. For example, an `n2-standard-64` with
`--threads-per-core=1` exposes 32 physical cores and is
[billed for 64 vCPUs](https://docs.cloud.google.com/compute/docs/instances/set-threads-per-core).
An `a2-highgpu-1g` provides one A100. Verify with `lscpu` and `nvidia-smi`.

Run the release suites on each VM in fresh processes with default settings
and again with `PARAKEET_BLAS=0`. Use separate output and cache directories.
Keep the full release workload selection, including any supplemental stages
from the prior release. Use `python -m benchmarks --list` to check the
registered suites. Validate the results and compare per-workload compilation,
first-call latency and warm execution against matched baseline measurements.
Save the verified default bundles as `docs/assets/suite-cpu32.json` and
`docs/assets/suite-a100.json`, retain the BLAS-disabled comparisons, and run
`python -m tools.render_release_benchmarks`.

### Reproducing the A100 comparisons

Record the exact framework builds alongside the measured GPU and driver.
The A100 RBF comparison with TF32 enabled passed its original numerical
check with PyTorch `2.15.0+cu132`. The `2.13.0+cu129` build missed five
of the 256 checked outputs on the same workload. Keep a failing arm in the
diagnostics and verify it again on the matched framework build before
publishing results.

PyKeOps links its CUDA extension at run time. On the Compute Engine CUDA
development image, make the toolkit visible to the linker before Python
first imports PyKeOps.

```bash
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/lib64/stubs${LIBRARY_PATH:+:$LIBRARY_PATH}"
python -m benchmarks.release_comparison keops results/keops.json --scale suite --repeats 11 --tensor-cores --tasks nn rbf
```

Check the individual numerical results even when the process exits
successfully. The suite driver records per-arm errors in `failures`.
The documentation build also checks for stale results. Run
`python -m tools.render_release_benchmarks --check` to verify the release
files without rewriting them.

### USD per run

Record each benchmark process duration, VM uptime including setup and idle
time, and disk lifetime through deletion. Use automatic deletion limits and
verify cleanup after collecting the results. Report the cost of each run and
the total, including retries. Prefer attributable Cloud Billing charges when
available. Otherwise label the results as estimates, date the rates, and
link the applicable [CPU](https://cloud.google.com/products/compute/pricing/general-purpose),
[GPU](https://cloud.google.com/products/compute/pricing/accelerator-optimized),
[Flex-start](https://cloud.google.com/products/dws/pricing) and
[disk](https://cloud.google.com/compute/disks-image-pricing) prices.
Include the GPU only once when its price is bundled with the VM.

For estimates, run the following once per VM start with its own measured
durations and region-specific rates. The calculator applies the
[one-minute VM minimum](https://cloud.google.com/products/compute/pricing)
once and shares setup, idle, disk and other costs equally among sequential
runs. Include failed attempts with distinct names and pass any known
extra charges using `--other-usd`. Retain the JSON with the benchmark logs.

```bash
python -m tools.gcp_benchmark_cost \
  --vm-seconds "$VM_SECONDS" --vm-usd-hour "$VM_RATE" \
  --disk-seconds "$DISK_SECONDS" --disk-gib "$DISK_GIB" --disk-usd-gib-hour "$DISK_RATE" \
  default="$DEFAULT_SECONDS" compiled="$COMPILED_SECONDS"
```

## Running on Modal (NVIDIA A100 GPU and/or 32-core CPU)

```bash
# Run both A100 GPU and 32-core CPU in parallel at matched shapes
modal run tools/modal_suite_bench.py --benchmarks array,diverse,nanogpt --out-dir /tmp/parakeet-suite

# Run GPU + CPU bioinformatics & scientific suites
modal run tools/modal_suite_bench.py --benchmarks bio,scientific --out-dir /tmp/parakeet-scibio

# Run the real NVIDIA GPU CUDA pytest suite on Modal
modal run tools/modal_cuda_test.py
```

## Running on Google Colab via `runplz`

All `tools/colab_*.py` runners are compatible with `runplz >= 5.0.0` (configuring `retries=Retries(2, delay=10)` for automatic recovery from transient Colab runtime disconnects while falling back cleanly on `runplz 4.x`). For new `runplz 5.0+` scripts, use `retries=Retries(...)` and `min_gpus=` instead of removed 4.x `retry_*` / `num_gpus=` kwargs.

```bash
# NVIDIA A100 GPU benchmarks (select any subset with PARAKEET_BENCHMARKS)
PARAKEET_BENCH_MODE=gpu PARAKEET_COLAB_GPU=A100 PARAKEET_BENCHMARKS=array,diverse,nanogpt \
  runplz --outputs-dir /tmp/parakeet-a100 colab tools/colab_full_bench.py

# 24-core EPYC CPU benchmarks (TPU host, CPU backends)
PARAKEET_BENCH_MODE=cpu PARAKEET_COLAB_TPU=v5e1 PARAKEET_BENCHMARKS=array,diverse,nanogpt,bio,scientific,pandas,trees \
  runplz --outputs-dir /tmp/parakeet-cpu colab tools/colab_full_bench.py

# Detached Colab execution on runplz >= 5.0.0 (prints receipt telemetry: walltime, peak RSS, VRAM)
PARAKEET_BENCH_MODE=cpu PARAKEET_BENCHMARKS=bio,diverse \
  runplz --detach --outputs-dir /tmp/parakeet-cpu-spot colab tools/colab_full_bench.py
runplz status --outputs-dir /tmp/parakeet-cpu-spot
runplz tail --outputs-dir /tmp/parakeet-cpu-spot -f
runplz collect --outputs-dir /tmp/parakeet-cpu-spot
```

## Regenerating benchmark figures

The [highlights](../docs/release-benchmarks.md) feature one example per task.
Choose examples for the computation or tradeoff they illustrate. Keep all
sizes, variants and comparisons in the [full results](../docs/benchmark-results.md).

After refreshing `docs/assets/suite-a100.json` and `docs/assets/suite-cpu32.json`,
regenerate the charts, full results and performance tables.

```bash
python -m tools.render_release_benchmarks
```

For a release that targets nanoGPT training performance, pass
`--training-baseline /path/to/prior-suite-a100.json` to the unified
CUDA runner with the nanoGPT suite enabled. It times all configured variants,
checks the candidate's first gradient and parameter update against tuned JAX,
compares physical kernel launches with the prior suite, and requires a faster
median end-to-end step at each published shape. A failed gate keeps the raw
samples and returns a nonzero process status.
