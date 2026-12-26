# Supported functions

Generated from Parakeet's library registry by `tools/gen_supported.py`. Anything not listed here
raises an `UnsupportedError` naming the function (and suggesting similarly named supported ones).

For where Parakeet wraps NumPy, SciPy, Apache Arrow, and pandas (plus explicit **not supported**
tables and alternatives), see [Library adapters](wrappers.md).

## NumPy element-wise functions (ufuncs, `parakeet.numpy`)

All follow NumPy 2 broadcasting and type promotion rules (accessible via either `import numpy as np`
or `import parakeet.numpy as pnp`).

|  |  |  |  |
|---|---|---|---|
| `np.absolute` | `np.add` | `np.arccos` | `np.arccosh` |
| `np.arcsin` | `np.arcsinh` | `np.arctan` | `np.arctan2` |
| `np.arctanh` | `np.bitwise_and` | `np.bitwise_count` | `np.bitwise_or` |
| `np.bitwise_xor` | `np.cbrt` | `np.ceil` | `np.copysign` |
| `np.cos` | `np.cosh` | `np.deg2rad` | `np.degrees` |
| `np.divide` | `np.equal` | `np.exp` | `np.exp2` |
| `np.expm1` | `np.fabs` | `np.float_power` | `np.floor` |
| `np.floor_divide` | `np.fmax` | `np.fmin` | `np.fmod` |
| `np.greater` | `np.greater_equal` | `np.heaviside` | `np.hypot` |
| `np.invert` | `np.isfinite` | `np.isinf` | `np.isnan` |
| `np.left_shift` | `np.less` | `np.less_equal` | `np.log` |
| `np.log10` | `np.log1p` | `np.log2` | `np.logaddexp` |
| `np.logaddexp2` | `np.logical_and` | `np.logical_not` | `np.logical_or` |
| `np.logical_xor` | `np.maximum` | `np.minimum` | `np.multiply` |
| `np.negative` | `np.not_equal` | `np.positive` | `np.power` |
| `np.rad2deg` | `np.radians` | `np.reciprocal` | `np.remainder` |
| `np.right_shift` | `np.rint` | `np.sign` | `np.signbit` |
| `np.sin` | `np.sinh` | `np.sqrt` | `np.square` |
| `np.subtract` | `np.tan` | `np.tanh` | `np.trunc` |

## NumPy functions (`parakeet.numpy`)

|  |  |  |  |
|---|---|---|---|
| `np.abs` | `np.acos` | `np.acosh` | `np.all` |
| `np.allclose` | `np.amax` | `np.amin` | `np.angle` |
| `np.any` | `np.arange` | `np.argmax` | `np.argmin` |
| `np.argsort` | `np.argwhere` | `np.around` | `np.array` |
| `np.array_equal` | `np.array_split` | `np.asanyarray` | `np.asarray` |
| `np.ascontiguousarray` | `np.asin` | `np.asinh` | `np.atan` |
| `np.atan2` | `np.atanh` | `np.atleast_1d` | `np.atleast_2d` |
| `np.bincount` | `np.bitwise_invert` | `np.bitwise_left_shift` | `np.bitwise_not` |
| `np.bitwise_right_shift` | `np.broadcast_to` | `np.cdouble` | `np.clip` |
| `np.column_stack` | `np.complex128` | `np.complex64` | `np.concat` |
| `np.concatenate` | `np.conj` | `np.conjugate` | `np.convolve` |
| `np.copy` | `np.corrcoef` | `np.count_nonzero` | `np.cov` |
| `np.cross` | `np.csingle` | `np.cumprod` | `np.cumsum` |
| `np.cumulative_prod` | `np.cumulative_sum` | `np.diag` | `np.diagonal` |
| `np.diff` | `np.digitize` | `np.dot` | `np.dtype` |
| `np.einsum` | `np.empty` | `np.empty_like` | `np.expand_dims` |
| `np.eye` | `np.flatnonzero` | `np.flip` | `np.fliplr` |
| `np.flipud` | `np.full` | `np.full_like` | `np.gradient` |
| `np.histogram` | `np.hsplit` | `np.hstack` | `np.identity` |
| `np.imag` | `np.inner` | `np.interp` | `np.isclose` |
| `np.isin` | `np.isscalar` | `np.linspace` | `np.logspace` |
| `np.matmul` | `np.matrix_transpose` | `np.max` | `np.mean` |
| `np.median` | `np.meshgrid` | `np.min` | `np.mod` |
| `np.moveaxis` | `np.nanmax` | `np.nanmean` | `np.nanmedian` |
| `np.nanmin` | `np.nanprod` | `np.nanstd` | `np.nansum` |
| `np.nanvar` | `np.ndim` | `np.nonzero` | `np.ones` |
| `np.ones_like` | `np.outer` | `np.pad` | `np.percentile` |
| `np.permute_dims` | `np.pow` | `np.prod` | `np.promote_types` |
| `np.quantile` | `np.ravel` | `np.real` | `np.repeat` |
| `np.reshape` | `np.result_type` | `np.roll` | `np.round` |
| `np.searchsorted` | `np.select` | `np.shape` | `np.size` |
| `np.sort` | `np.split` | `np.squeeze` | `np.stack` |
| `np.std` | `np.sum` | `np.swapaxes` | `np.take` |
| `np.tensordot` | `np.tile` | `np.trace` | `np.transpose` |
| `np.trapezoid` | `np.tril` | `np.triu` | `np.true_divide` |
| `np.unique` | `np.var` | `np.vdot` | `np.vsplit` |
| `np.vstack` | `np.where` | `np.zeros` | `np.zeros_like` |

## `np.linalg` and `np.random` (`parakeet.numpy.linalg`, `parakeet.numpy.random`)

|  |  |  |  |
|---|---|---|---|
| `np.linalg.cholesky` | `np.linalg.det` | `np.linalg.eigh` | `np.linalg.eigvalsh` |
| `np.linalg.inv` | `np.linalg.lstsq` | `np.linalg.norm` | `np.linalg.pinv` |
| `np.linalg.qr` | `np.linalg.slogdet` | `np.linalg.solve` | `np.linalg.svd` |
| `np.random.normal` | `np.random.permutation` | `np.random.rand` | `np.random.randint` |
| `np.random.randn` | `np.random.random` | `np.random.random_sample` | `np.random.ranf` |
| `np.random.sample` | `np.random.seed` | `np.random.shuffle` | `np.random.standard_normal` |
| `np.random.uniform` |  |  |  |

## SciPy wrapper (`parakeet.scipy`)

Works with zero SciPy installation (and registers matching real `scipy.*` callables when installed).

|  |  |  |  |
|---|---|---|---|
| `par.scipy.linalg.cholesky` | `par.scipy.linalg.det` | `par.scipy.linalg.eigh` | `par.scipy.linalg.eigvalsh` |
| `par.scipy.linalg.inv` | `par.scipy.linalg.lstsq` | `par.scipy.linalg.norm` | `par.scipy.linalg.pinv` |
| `par.scipy.linalg.qr` | `par.scipy.linalg.solve` | `par.scipy.linalg.svd` | `par.scipy.signal.lfilter` |
| `par.scipy.spatial.distance.cdist` | `par.scipy.spatial.distance.pdist` | `par.scipy.special.digamma` | `par.scipy.special.erf` |
| `par.scipy.special.erfc` | `par.scipy.special.expit` | `par.scipy.special.gamma` | `par.scipy.special.gammaln` |
| `par.scipy.special.logit` | `par.scipy.special.logsumexp` | `par.scipy.special.ndtr` | `par.scipy.special.softmax` |
| `par.scipy.special.xlogy` |  |  |  |

## Apache Arrow & pandas wrappers (`parakeet.arrow`, `parakeet.pandas`)

Zero-dependency Arrow C Data Interface (`__arrow_c_array__` / `__arrow_c_stream__`) and thin columnar
records built directly on Parakeet's core `Index*` primitives.

|  |  |  |  |
|---|---|---|---|
| `par.arrow.from_arrow` | `par.arrow.to_arrow` | `par.arrow.to_arrow_stream` | `par.arrow.MaskedArray` |
| `par.arrow.Table` | `par.pandas.Series` | `par.pandas.DataFrame` | `par.pandas.GroupBy` |
| `par.pandas.from_pandas` | `par.pandas.to_pandas` |  |  |

## Array attributes and methods

|  |  |  |  |
|---|---|---|---|
| `.T` | `.dtype` | `.flat` | `.imag` |
| `.itemsize` | `.nbytes` | `.ndim` | `.real` |
| `.shape` | `.size` | `._replace()` | `.all()` |
| `.any()` | `.append()` | `.argmax()` | `.argmin()` |
| `.argsort()` | `.astype()` | `.bit_count()` | `.clear()` |
| `.clip()` | `.conj()` | `.conjugate()` | `.copy()` |
| `.cumprod()` | `.cumsum()` | `.diagonal()` | `.dot()` |
| `.extend()` | `.fill()` | `.flatten()` | `.get()` |
| `.item()` | `.items()` | `.max()` | `.mean()` |
| `.min()` | `.nonzero()` | `.pop()` | `.prod()` |
| `.range()` | `.ravel()` | `.reshape()` | `.round()` |
| `.squeeze()` | `.std()` | `.sum()` | `.swapaxes()` |
| `.take()` | `.tolist()` | `.trace()` | `.transpose()` |
| `.var()` |  |  |  |

## Python builtins

|  |  |  |  |
|---|---|---|---|
| `abs` | `all` | `any` | `callable` |
| `complex` | `divmod` | `enumerate` | `filter` |
| `getattr` | `hasattr` | `isinstance` | `iter` |
| `len` | `list` | `map` | `max` |
| `min` | `ord` | `pow` | `range` |
| `reversed` | `round` | `slice` | `sorted` |
| `sum` | `tuple` | `zip` | `bool` |
| `float` | `int` |  |  |

## `math`

|  |  |  |  |
|---|---|---|---|
| `math.acos` | `math.acosh` | `math.asin` | `math.asinh` |
| `math.atan` | `math.atan2` | `math.atanh` | `math.cbrt` |
| `math.ceil` | `math.copysign` | `math.cos` | `math.cosh` |
| `math.degrees` | `math.erf` | `math.erfc` | `math.exp` |
| `math.exp2` | `math.expm1` | `math.fabs` | `math.floor` |
| `math.fmod` | `math.gamma` | `math.hypot` | `math.isfinite` |
| `math.isinf` | `math.isnan` | `math.lgamma` | `math.log` |
| `math.log10` | `math.log1p` | `math.log2` | `math.pow` |
| `math.radians` | `math.sin` | `math.sinh` | `math.sqrt` |
| `math.tan` | `math.tanh` | `math.trunc` | `math.e` |
| `math.inf` | `math.nan` | `math.pi` | `math.tau` |

## Parakeet operators

|  |  |  |  |
|---|---|---|---|
| [`parakeet.allpairs`](api.md#parakeet.allpairs) | [`parakeet.batched_wavefront`](api.md#parakeet.batched_wavefront) | [`parakeet.each`](api.md#parakeet.each) | [`parakeet.filter`](api.md#parakeet.filter) |
| [`parakeet.filter_pairs`](api.md#parakeet.filter_pairs) | [`parakeet.filter_reduce`](api.md#parakeet.filter_reduce) | [`parakeet.fixed_list`](api.md#parakeet.fixed_list) | [`parakeet.flatmap`](api.md#parakeet.flatmap) |
| [`parakeet.fold`](api.md#parakeet.fold) | [`parakeet.imap`](api.md#parakeet.imap) | [`parakeet.ireduce`](api.md#parakeet.ireduce) | [`parakeet.map`](api.md#parakeet.map) |
| [`parakeet.outer_map`](api.md#parakeet.outer_map) | [`parakeet.parfor`](api.md#parakeet.parfor) | [`parakeet.pmap1`](api.md#parakeet.pmap1) | [`parakeet.pmap2`](api.md#parakeet.pmap2) |
| [`parakeet.pmap2_trim`](api.md#parakeet.pmap2_trim) | [`parakeet.reduce`](api.md#parakeet.reduce) | [`parakeet.scan`](api.md#parakeet.scan) | [`parakeet.scatter_add`](api.md#parakeet.scatter_add) |
| [`parakeet.scatter_reduce`](api.md#parakeet.scatter_reduce) | [`parakeet.soft_align`](api.md#parakeet.soft_align) | [`parakeet.topk`](api.md#parakeet.topk) | [`parakeet.wavefront`](api.md#parakeet.wavefront) |

## Explicitly not supported

The items below fail loudly at compile time or import time (see [Library adapters](wrappers.md) for details and alternatives):

* **NumPy kwargs:** `out`, `where`, `order`, `subok`, `casting`, `initial (non-scalar)`, `like`
* **NumPy submodules:** `numpy.fft`, `numpy.ma`, `numpy.polynomial`, `numpy.char / numpy.strings`, `numpy.datetime64 / timedelta64`
* **SciPy submodules:** `scipy.optimize`, `scipy.integrate`, `scipy.interpolate`, `scipy.sparse`, `scipy.stats`, `scipy.fft`, `scipy.ndimage`, `scipy.cluster`
* **Arrow formats:** `d:p,s[,w]`, `ts*:<tz>/tt*/ti*`, `vu/vz`, `+w:n`, `+m`, `+ud:/+us:`, `+r`, `nullable`
* **pandas features:** Null or mixed-type index levels, inplace=True mutations, Arbitrary Python object columns, Timezone-aware datetime / Period / Timedelta, String regex & locale collation, Dynamic runtime df.query() / df.eval(), Data-dependent output column schemas, rolling / expanding custom Python UDFs
