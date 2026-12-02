# Porting code to Parakeet

Most numerical Python, NumPy, PyTorch, pandas, and Numba code compiles with
minimal changes. Four principles cover almost every difference:

1. **Static schemas & ranks, dynamic lengths:** array lengths vary freely
   without recompiling; array `ndim`, dtypes, column names, and record fields
   must be statically known.
2. **Functional value semantics on objects and tables:** `obj.x = v`,
   `d["k"] = v`, and `df["col"] = expr` rebind locally inside `@par.jit` without
   mutating caller-owned Python objects. Always return the updated object/frame.
3. **Pure abstractions vanish at compile time:** plain Python classes,
   `@dataclass`, `par.nn.Module`, `DataFrame`s, and closures inline with zero
   `PyObject` overhead.
4. **Compile the outer unit:** decorate the enclosing step/function so fusion,
   algebraic rewrites, and GPU residency span helper boundaries.

---

## Porting NumPy & SciPy

Standard NumPy broadcasting, slicing, ufuncs, `np.einsum`, `np.linalg`,
`np.unique(..., return_inverse=True)`, `np.searchsorted`, and
`scipy.{special,linalg,spatial.distance,signal}` compile directly.

| Before (NumPy / SciPy idiom) | After (Parakeet) | Why |
|---|---|---|
| `np.exp(x, out=y, where=m)` | `y = np.where(m, np.exp(x), y)` | Ufunc `out=`/`where=` kwargs are unsupported; `np.where` fuses cleanly |
| `np.squeeze(x)` | `np.squeeze(x, axis=1)` | Output rank (`ndim`) must be statically known |
| `list[np.ndarray]` of variable lengths | `par.RaggedArray.from_sequences(rows)` (or pass `list[str]` directly) | Packs variable-length rows into CSR `RaggedArray` for parallel `IndexExpand` |
| `rng = np.random.default_rng(); rng.normal(...)` | `np.random.randn(...)` inside `@par.jit` (or pass pre-generated noise) | Compiled kernels use Parakeet's parallel counter-based RNG (`par.seed(...)`) |
| Manual tiled distance loops | Natural `np.argmin(np.sum((q[:, None] - r[None, :]) ** 2, axis=2), axis=1)` or `scipy.spatial.distance.cdist` | Pairwise fold & monoidal tiling eliminate the `Q × R` buffer automatically |

---

## Porting PyTorch

You no longer need to rewrite a `torch.nn.Module` into NumPy to compile it with
Parakeet. Pass the module directly to `par.jit(model)` or wrap custom kernels
with `@par.torch_op`:

| PyTorch pattern | Parakeet pattern |
|---|---|
| `torch.compile(model)` | `compiled = par.jit(model)` — compiles forward & autograd VJP with zero-copy CUDA tensors on PyTorch's active stream |
| Custom fused op inside a PyTorch model | `@par.torch_op` on a pure Parakeet/NumPy function (first-order autograd + autocast) |
| Pure NumPy/Parakeet training loop (no PyTorch dependency) | `par.nn.Module` + `par.value_and_grad` + `par.optim.Adam` + `par.to_device(..., backend="cuda")` |
| `torch.nn.Dropout(p=0.1)` during training | Set `model.eval()` or `p=0.0` (stochastic dropout inside compiled forward raises `UnsupportedError`) |
| In-place parameter mutation inside `forward` | Return tensors functionally; let the PyTorch optimizer update parameters after `loss.backward()` |

See the dedicated [PyTorch & autograd guide](pytorch.md) for the full list of
supported modules, functional ops, and zero-copy CUDA stream semantics.

---

## Porting pandas

Real `pandas.DataFrame` and `pandas.Series` inputs cross `@par.jit`
automatically (zero-copy via Arrow PyCapsules on pandas 3+, and via Arrow /
ExtensionArray / NumPy adapters on pandas 2.x).

| Before (pandas idiom) | After (Parakeet) | Notes |
|---|---|---|
| `df.query("qty >= @n and tag in ('a', 'b')")` | Works directly! | Static `query` / `eval` expressions support `@local`, `in`/`not in`, and `abs`, `sqrt`, `exp`, `log`, `minimum`, `maximum`, `where` |
| `df.sort_values("x", inplace=True)` | `df = df.sort_values("x"); return df` | Copy-on-Write semantics; apply returned columns host-side with `parakeet.pandas.update_inplace(orig, res)` |
| `df["c"] = df.a * df.b` | Works directly (return `df`) | Functional local rebind |
| `s1 + s2` on indexed `Series` | Works directly! | Preserves row labels (`RowLabels`) and outer-aligns non-null numeric/string/multi-level indexes; matching default ranges take the fast dense path |
| `df.groupby("k")["v"].agg(["sum", "mean", "count"])` | Works directly! | Fuses into a single multi-channel `IndexScatter` |
| `df["x"].fillna("unknown")` on float column | Keep numeric sentinel (`fillna(0.0)`) or nullable `MaskedArray` | Column dtypes are static |
| Timezone-aware timestamps (`ts.dt.month`) | Convert to UTC naive timestamps before `@par.jit` | Naive `datetime64` / Arrow timestamps compile directly to integer calendar math |

---

## Porting Numba

Numba code often drops into explicit `for i in prange(n):` loops and manual
scratch buffers because Numba's array fusion is narrower.

=== "Before (Numba)"

    ```python
    @njit(parallel=True)
    def hist_sum(keys, vals, n_bins):
      out = np.zeros(n_bins)
      for i in range(len(keys)):
        out[keys[i]] += vals[i]
      return out
    ```

=== "After (Parakeet)"

    ```python
    @par.jit
    def hist_sum(keys, vals, n_bins):
      return par.scatter_reduce(n_bins, keys, vals, op="add")
    ```

* Replace `for i in prange(n):` with NumPy expressions, comprehensions,
  `par.map(f, x)`, or explicit `par.parfor(f, n)`.
* Plain `for t in range(T): s = a * s + b * x[t]` recurrences parallelize
  automatically via chunkwise scans — no manual prefix-sum rewrite needed.
* Use `par.scatter_reduce` or `np.add.at` for race-free thread-privatized CPU
  histograms and atomic CUDA scatters.
* No `nopython=True` flag or manual type signatures are needed: `@par.jit` never
  silently falls back to Python objects.

---

**See also:** [PyTorch & autograd](pytorch.md) · [pandas, Arrow, SciPy & xarray](wrappers.md) · [Errors & debugging](debugging.md)
