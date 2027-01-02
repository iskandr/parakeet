# Release benchmarks

<a id="overview"></a>

Parakeet v2.8.0 was measured on an NVIDIA A100 and a 32-core CPU.
Bars show median warm times. Each dot is one call. Lower is faster.

[Full results](benchmark-results.md){ .md-button }
[First-call costs](benchmark-results.md#cold-compile-times-first-call-vs-warmed-runtime){ .md-button }
[Hardware and data](benchmark-results.md#hardware-methodology-and-raw-data){ .md-button }

## Search and training

<a id="gpu-workloads-nvidia-a100"></a>

=== "Nearest neighbor"

    Find the closest match for each query. Storing all pairwise feature
    differences would take 77 GB.
    [Timings and memory use](benchmark-results.md#exact-1-nn-search)

    ![Exact nearest-neighbor search](assets/bench-suite-1nn-gpu-cpu.svg)

=== "Attention"

    Each token attends to itself and earlier tokens. Online softmax lets
    Parakeet process scores in blocks.
    [Attention timings](benchmark-results.md#causal-self-attention)

    ![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

=== "nanoGPT"

    Train a four-layer transformer on 32 sequences of 128 tokens.
    Each step includes backpropagation and an Adam update.
    [All three model sizes](benchmark-results.md#end-to-end-nanogpt-training-nvidia-a100)

    ![One training step for the medium nanoGPT model](assets/bench-suite-nanogpt-med-a100.svg)

## Numerical computing

=== "Lorenz trajectories"

    Advance 1M independent trajectories through 500 Runge–Kutta steps.
    Compare the vectorized expression with a loop per trajectory.
    [Integration timings](benchmark-results.md#lorenz-63-rk4-chaotic-ode-ensemble)

    ![Lorenz integration](assets/bench-suite-lorenz-gpu-cpu.svg)

=== "PageRank"

    Rank 100k nodes using 2M links. Each node collects contributions
    from its incoming neighbors.
    [Graph and sequence timings](benchmark-results.md#sparse-graph-and-sequence-dynamic-programming)

    ![Sparse PageRank](assets/release/pagerank-pagerank_100k.svg)

=== "Poisson sweep"

    Run one Gauss-Seidel sweep on a 3D grid. Measure how a residual
    perturbation changes the far corner.
    [With and without derivatives](benchmark-results.md#19-n-dimensional-causal-wavefronts)

    ![3D Poisson sweep with a directional derivative](assets/release/wavefront_stencils-jvp_3d.svg)

## Data processing

=== "Group by department"

    Filter 5M payroll records and compute four statistics per department.
    On the A100, direct pandas calls include conversion and transfer.
    [All DataFrame timings](benchmark-results.md#tabular-pandas-and-idiomatic-python-styles)

    ![Salary statistics for 64 departments](assets/release/pandas-groupby_500k.svg)

=== "JSON logs"

    Extract the ID, latency and success flag from 500k log lines.
    [All JSON workloads](benchmark-results.md#28-data-parallel-json-and-ndjson-parsing)

    ![Parsing newline-delimited JSON into typed columns](assets/release/json_parsing-ndjson_columns.svg)

=== "Event histories"

    Sum matching events from the last 50 ticks of each history.
    Histories vary in length and can be empty.
    [Variable-length inputs](benchmark-results.md#27-irregular-histories-token-counts-and-grouped-products)

    ![Windowed sums over event histories](assets/release/ragged_inputs-histories.svg)

## Biology and climate

=== "Sequence alignment"

    Align 800 DNA sequence pairs. Compare scoring alone with
    reconstructing the best alignment.
    [Bioinformatics timings](benchmark-results.md#bioinformatics-and-structural-biology-32-core-cpu)

    ![Gotoh alignment with affine gap penalties](assets/bench-bio-gotoh-cpu32.svg)

=== "Atomic neighbors"

    Find nearby atoms in an argon crystal, including neighbors across
    periodic boundaries.
    [Molecular workloads](benchmark-results.md#26-periodic-atomistic-and-molecular-workloads)

    ![Neighbor search in a periodic lattice](assets/release/atomistic_inputs-neighbors.svg)

=== "Climate arrays"

    Align temperature fields by dimension name, compute changes between
    time steps and average over latitude.
    [Labeled and resident arrays](benchmark-results.md#23-labeled-climate-arrays)

    ![Weighted temperature changes](assets/release/labeled_arrays-tendency.svg)

## Compiler measurements

The [appendix](benchmark-results.md#compiler-measurements) compares
[planning choices](benchmark-results.md#17-distributive-index-network-planning),
[dictionary layouts](benchmark-results.md#20-dictionary-label-comparisons),
[tiling](benchmark-results.md#scaling-exact-1-nn-with-reference-count) and
[shape reuse](benchmark-results.md#cold-compile-times-first-call-vs-warmed-runtime).

[All measurements](benchmark-results.md) · [GPU generations](benchmark-results.md#multi-gpu-architecture-scaling-a100-h100-h200-b200) · [Earlier releases](benchmarks-archive.md)
