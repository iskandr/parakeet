# Kernel gallery

Every featured kernel below is shown across Parakeet's recurring coding styles
so you can compare how each idiom compiles through the same algebraic pipeline:

| Suffix | Style |
|---|---|
| `*_numpy` | NumPy broadcasting and array expressions |
| `*_comp` | Python comprehensions |
| `*_loop` | Explicit Python `for` loops |
| `*_par` | Explicit Parakeet operators ([`par.map`](api.md#parakeet.map), [`par.allpairs`](api.md#parakeet.allpairs), [`par.fold`](api.md#parakeet.fold), [`par.imap`](api.md#parakeet.imap), [`par.ireduce`](api.md#parakeet.ireduce), [`par.scatter_add`](api.md#parakeet.scatter_add), [`par.scan`](api.md#parakeet.scan)) |
| `*_helpers` | Wrapped `par.nn` helpers |

All snippets are included verbatim from
[`examples/algebraic_gallery.py`](https://github.com/iskandr/parakeet/blob/master/examples/algebraic_gallery.py)
and verified for exact numerical agreement by `python -m examples.algebraic_gallery`.
See also [Train nanoGPT](gallery/nanogpt.md), [PyTorch & autograd](pytorch.md),
and [Bioinformatics & structural biology](bioinformatics.md).

---

## 1. Pairwise fusion & automatic tiling

### Exact nearest neighbor

Find the closest reference vector among `R` references for each of `Q` queries
in `Rᴰ`. Naive NumPy allocates a `Q × R` distance matrix; Parakeet streams
L1/SRAM tiles and keeps NumPy's exact first-index rule on ties and NaNs.

=== "NumPy (`_numpy`)"

    ```python
    --8<-- "examples/algebraic_gallery.py:nearest_numpy"
    ```

=== "Comprehension (`_comp`)"

    ```python
    --8<-- "examples/algebraic_gallery.py:squared_distance"
    --8<-- "examples/algebraic_gallery.py:nearest_comp"
    ```

=== "Loop (`_loop`)"

    ```python
    --8<-- "examples/algebraic_gallery.py:squared_distance"
    --8<-- "examples/algebraic_gallery.py:nearest_loop"
    ```

=== "Operators (`_par`)"

    ```python
    --8<-- "examples/algebraic_gallery.py:squared_distance"
    --8<-- "examples/algebraic_gallery.py:nearest_par"
    ```

`nearest_numpy`, `nearest_comp`, and `nearest_par` all lower to the same tiled
pairwise schedule on CPU, Metal, and CUDA
([compare scaling & memory](release-benchmarks.md#scaling-exact-1-nn-with-reference-count)).

### Inverse-distance smoothing

Smooth reference targets with `w[i, j] = 1 / (1 + ‖q[i] − r[j]‖²)` in one tiled
pass without allocating the `Q × R` weight matrix:

=== "NumPy (`_numpy`)"

    ```python
    --8<-- "examples/algebraic_gallery.py:smooth_numpy"
    ```

=== "Comprehension (`_comp`)"

    ```python
    --8<-- "examples/algebraic_gallery.py:squared_distance"
    --8<-- "examples/algebraic_gallery.py:smooth_comp"
    ```

=== "Loop (`_loop`)"

    ```python
    --8<-- "examples/algebraic_gallery.py:squared_distance"
    --8<-- "examples/algebraic_gallery.py:smooth_loop"
    ```

=== "Operators (`_par`)"

    ```python
    --8<-- "examples/algebraic_gallery.py:squared_distance"
    --8<-- "examples/algebraic_gallery.py:smooth_par"
    ```

### Gaussian kernel regression

Nadaraya–Watson smoothing weights references by `exp(-gamma * ‖q[i] − x[j]‖²)`.
[Rescaled-monoid tiling](algebra.md#rescaled-monoid-tiling) streams tiles
without allocating an `N × M` weight matrix:

=== "NumPy (`_numpy`)"

    ```python
    --8<-- "examples/algebraic_gallery.py:rbf_regression_numpy"
    ```

=== "Helpers (`_helpers`)"

    ```python
    --8<-- "examples/algebraic_gallery.py:rbf_regression_helpers"
    ```

=== "Comprehension (`_comp`)"

    ```python
    --8<-- "examples/algebraic_gallery.py:rbf_regression_comp"
    ```

=== "Loop (`_loop`)"

    ```python
    --8<-- "examples/algebraic_gallery.py:rbf_regression_loop"
    ```

=== "Operators (`_par`)"

    ```python
    --8<-- "examples/algebraic_gallery.py:rbf_regression_par"
    ```

---

## 2. Histograms & scatter-add fusion

Gradient-boosted trees accumulate gradients and Hessians into feature bins and
pick the split with maximum gain. All four styles share the same gain helper
and lower to `O(N)` fused multi-channel [`IndexScatter`](primitives.md#scatter):

```python
--8<-- "examples/algebraic_gallery.py:best_split_helper"
```

=== "NumPy (`_numpy`)"

    ```python
    --8<-- "examples/algebraic_gallery.py:gbdt_split_numpy"
    ```

=== "Comprehension (`_comp`)"

    Inverts `[np.sum(grads[bin_ids == b]) for b in range(nbins)]` from
    `O(nbins · N)` to one `O(N)` fused histogram pass:

    ```python
    --8<-- "examples/algebraic_gallery.py:gbdt_split_comp"
    ```

=== "Loop (`_loop`)"

    Lifts independent indexed `+=` updates into one fused parallel histogram:

    ```python
    --8<-- "examples/algebraic_gallery.py:gbdt_split_loop"
    ```

=== "Operators (`_par`)"

    ```python
    --8<-- "examples/algebraic_gallery.py:gbdt_split_par"
    ```

---

## 3. Custom semirings (tropical min-plus product)

Tropical matrix multiplication replaces `(*, +)` with `(+, min)`:
`C[i, j] = min_r (A[i, r] + B[r, j])`. Writing the index space with
[`par.imap`](api.md#parakeet.imap) + `par.ireduce(..., combine=np.minimum)` avoids an `m × n × k`
broadcast tensor and triggers cache/register tiling and GVE contraction
planning:

=== "NumPy (`_numpy`)"

    ```python
    --8<-- "examples/algebraic_gallery.py:tropical_min_plus_numpy"
    ```

=== "Comprehension (`_comp`)"

    ```python
    --8<-- "examples/algebraic_gallery.py:tropical_min_plus_comp"
    ```

=== "Loop (`_loop`)"

    ```python
    --8<-- "examples/algebraic_gallery.py:tropical_min_plus_loop"
    ```

=== "Operators (`_par`)"

    ```python
    --8<-- "examples/algebraic_gallery.py:tropical_min_plus_par"
    ```

---

## 4. Sequential recurrences to parallel scans

### Exponential IIR filter

A plain `for t in range(T):` affine recurrence `s = a[t] * s + b[t]` works for
arbitrary `a` (including zero or negative coefficients) without underflow and
rewrites via [chunkwise state-space duality](algebra.md#chunkwise-state-space-duality)
into a division-free parallel prefix scan:

=== "Loop (`_loop`: arbitrary `a`, chunkwise `TileScan`)"

    ```python
    --8<-- "examples/algebraic_gallery.py:iir_filter_loop"
    ```

=== "NumPy (`_numpy`: positive `a > 0`)"

    ```python
    --8<-- "examples/algebraic_gallery.py:iir_filter_numpy"
    ```

=== "Comprehension (`_comp`: positive `a > 0`)"

    ```python
    --8<-- "examples/algebraic_gallery.py:iir_filter_comp"
    ```

=== "Operators (`_par`: positive `a > 0`)"

    ```python
    --8<-- "examples/algebraic_gallery.py:iir_filter_par"
    ```

### Mamba-2 state-space recurrence

The same [chunkwise duality](algebra.md#chunkwise-state-space-duality) pass
turns a 6-line bilinear matrix-state loop into division-free chunkwise GEMMs
that lower directly to CPU register tiles, Metal `simdgroup_matrix`, and CUDA
`cublasLt` / TF32 WMMA:

```python
--8<-- "examples/algebraic_gallery.py:mamba2_ssd"
```

---

## 5. Attention & large-vocabulary losses

### Causal attention

The `_numpy` and `_helpers` forms automatically compose
[rescaled-monoid tiling](algebra.md#rescaled-monoid-tiling) (no `T × T`
matrices), [affine tile-interval mask pruning](algebra.md#affine-tile-interval-mask-pruning)
(upper triangle never loaded), and
[algebraic rematerialization](algebra.md#algebraic-rematerialization) under
[`par.grad`](api.md#parakeet.grad), [`par.jvp`](api.md#parakeet.jvp), and [`par.hvp`](api.md#parakeet.hvp):

=== "NumPy (`_numpy`)"

    ```python
    --8<-- "examples/algebraic_gallery.py:causal_attention_numpy"
    ```

=== "Helpers (`_helpers`)"

    ```python
    --8<-- "examples/algebraic_gallery.py:causal_attention_helpers"
    ```

=== "Comprehension (`_comp`)"

    ```python
    --8<-- "examples/algebraic_gallery.py:causal_attention_comp"
    ```

=== "Loop (`_loop`)"

    ```python
    --8<-- "examples/algebraic_gallery.py:causal_attention_loop"
    ```

=== "Operators (`_par`)"

    ```python
    --8<-- "examples/algebraic_gallery.py:causal_attention_par"
    ```

### Linear cross-entropy (Cut Cross-Entropy)

Tiles `h @ w` and `logsumexp` over vocabulary `V` without allocating an
`M × V` logit matrix (forward and backward), including CPU BLAS-tiled
`monoid_lse` and [`par.map`](api.md#parakeet.map) row forms:

=== "NumPy (`_numpy`)"

    ```python
    --8<-- "examples/algebraic_gallery.py:cross_entropy_numpy"
    ```

=== "Helpers (`_helpers`)"

    ```python
    --8<-- "examples/algebraic_gallery.py:cross_entropy_helpers"
    ```

=== "Comprehension (`_comp`)"

    ```python
    --8<-- "examples/algebraic_gallery.py:cross_entropy_comp"
    ```

=== "Loop (`_loop`)"

    ```python
    --8<-- "examples/algebraic_gallery.py:cross_entropy_loop"
    ```

=== "Operators (`_par`)"

    ```python
    --8<-- "examples/algebraic_gallery.py:cross_entropy_par"
    ```

### Multi-head latent attention (MLA) & grouped-query attention (GQA)

[Bilinear contraction reassociation](algebra.md#bilinear-contraction-reassociation)
absorbs `w_uk` into `q` during short-query decode so tiled attention runs
directly over compressed `c_kv`, while GQA folds head groups `G` into the query
tile so all `G` query heads share one SRAM load of `k` and `v`:

=== "DeepSeek MLA"

    ```python
    --8<-- "examples/algebraic_gallery.py:deepseek_mla"
    ```

=== "Grouped-Query Attention (GQA)"

    ```python
    --8<-- "examples/algebraic_gallery.py:gqa_attention"
    ```

---

## 6. Objects, methods & full example programs

`@dataclass` types and `par.nn.Module` subclasses inline methods, `@property`,
`__call__`, and structural `match`/`case` with zero `PyObject` overhead:

```python
--8<-- "examples/protein_and_layers.py:protein_and_layers"
```

| Example | What it demonstrates | Source / Walkthrough |
|---|---|---|
| **nanoGPT (`par.nn`, functional & PyTorch)** | Char-level transformer with [`CallSub`](ir-reference.md#parakeet.syntax.ir.CallSub) repeated-block outlining, FlashAttention, and fused Adam | [Walkthrough](gallery/nanogpt.md) · [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/master/examples/nanogpt.py) · [`examples/nanogpt_functional.py`](https://github.com/iskandr/parakeet/blob/master/examples/nanogpt_functional.py) |
| **Bioinformatics & structural biology** | FASTQ k-mers, 6-channel BAM pileup, 2048-bit Tanimoto, Kabsch RMSD, Gotoh, Myers, SSHash RNA, Isovar | [Bioinformatics](bioinformatics.md) · [`examples/bio_gallery.py`](https://github.com/iskandr/parakeet/blob/master/examples/bio_gallery.py) |
| **Complex radix-2 FFT** | Unboxed `complex64` Cooley–Tukey FFT and Wirtinger spectral-filter AD | [`examples/fft.py`](https://github.com/iskandr/parakeet/blob/master/examples/fft.py) |
| **FASTA & CSV byte parsing** | Zero-`PyObject` byte parsing with [`par.split_bytes`](api.md#parakeet.split_bytes), `par.Alphabet.mask`, and [`par.parse_float32`](api.md#parakeet.parse_float32) | [`examples/fasta_io.py`](https://github.com/iskandr/parakeet/blob/master/examples/fasta_io.py) |
| **Adaptive CudaTree GBDT** | Level-wise BFS histograms + histogram subtraction + thread-per-subtree DFS via [`par.fixed_list`](api.md#parakeet.fixed_list) | [`examples/cudatree_gbdt.py`](https://github.com/iskandr/parakeet/blob/master/examples/cudatree_gbdt.py) |
| **Diverse algorithms** | Sparse CSR PageRank, 2D bilateral filter, Sinkhorn OT, logistic regression, DTW, HMM Viterbi, RK4 Lorenz | [Benchmarks](release-benchmarks.md#diverse-algorithms-24-core-epyc-and-nvidia-a100) · [`examples/diverse_algorithms.py`](https://github.com/iskandr/parakeet/blob/master/examples/diverse_algorithms.py) |
