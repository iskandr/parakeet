# Configuration

Settings live on `parakeet.config`. Override them process-wide via attribute
assignment, temporarily via `with parakeet.options(...):`, per function via
`@par.jit(...)`, or before import via `PARAKEET_*` environment variables.
Misspelled attribute names raise `AttributeError` listing every valid setting.

## `parakeet.config` fields

| Setting | Default | Environment variable | Meaning |
|---|---|---|---|
| `backend` | `"auto"` | `PARAKEET_BACKEND` | Execution backend (`"auto"`, `"c"`, `"multicore"`, `"threads"`, `"openmp"`, `"gcd"`, `"metal"`, `"mps"`, `"cuda"`, `"gpu"`, `"python"`) |
| `bounds_check` | `True` | `PARAKEET_BOUNDS_CHECK` | Raise `IndexError` on out-of-bounds array indexing |
| `fusion` | `True` | `PARAKEET_FUSION` | Fuse array expressions into single loops |
| `tiling` | `True` | `PARAKEET_TILING` | Tile matmul-shaped loops for cache/SRAM locality ([Performance](performance.md#tiling)) |
| `tile_bytes` | half of L2 | `PARAKEET_TILE_BYTES` | Target operand bytes per CPU tile (`≥ 1024`) |
| `memory_budget` | `"auto"` | `PARAKEET_MEMORY_BUDGET` | Out-of-core streaming memory budget: `"auto"` (default on CUDA — pairs cached footprint estimation with a live `cuMemGetInfo` free-VRAM check, keeps warm arenas and CUDA Graphs hot when fitting, and dynamically shrinks chunks under external pressure), `"off"` / `0` to disable, or an explicit byte count / size string (e.g. `"4GiB"`) ([VRAM streaming](backends.md#vram-budget-streaming)) |
| `vram_budget_bytes` | `0` (defer to `memory_budget`) | `PARAKEET_VRAM_BUDGET_BYTES` | Legacy explicit byte ceiling; when positive, overrides `memory_budget` on any backend and enforces strict admission checks |
| `skip_transforms` | `()` | `PARAKEET_SKIP_TRANSFORMS` | Middle-end passes to omit (comma-separated in env; inspect live names via `parakeet.transforms.pipeline.names()`, plus `"block outlining"`) |
| `blas` | `True` | `PARAKEET_BLAS` | Call NumPy's BLAS for eligible CPU float matrix products (on Windows, `PARAKEET_BLAS=force` opts in) |
| `num_threads` | all cores | `PARAKEET_NUM_THREADS` | Worker threads for multi-core CPU backends |
| `parallel_grain` | `8192` | `PARAKEET_PARALLEL_GRAIN` | Minimum cheap iterations per chunk before spawning threads |
| `device_threshold` | `32768` | `PARAKEET_DEVICE_THRESHOLD` | Minimum work (`elements × inner_iters`) to dispatch a loop to GPU (also requires `≥ 1024` elements) |
| `device_reduce_chunks` | `8192` | – | Number of partial results for GPU reductions |
| `device_fallback` | `"error"` | `PARAKEET_DEVICE_FALLBACK` | Action on GPU semantic-hull violation: `"error"` (fail fast at compile time), `"warn"` (CPU fallback + `FallbackWarning`), or `"silent"` |
| `tensor_cores` | `False` | `PARAKEET_TENSOR_CORES` | Enable TF32 Tensor Cores (inline PTX `mma.sync`) on CUDA `sm_80+` (Metal FP32 `simdgroup_matrix` is IEEE FP32 and enabled automatically) |
| `cuda_compiler` | `"nvrtc"` | `PARAKEET_CUDA_COMPILER` (or `PARAKEET_CUDA_PTX=1`) | CUDA kernel compiler: `"nvrtc"` (default, zero-header NVRTC + CUBIN cache), `"ptx"` (Direct PTX 7.8–9.0 + NVRTC fallback), or `"nvcc"` (`nvcc --cubin -O3`) |
| `shape_specialization` | `True` | `PARAKEET_SHAPE_SPECIALIZATION` | Specialize tiled/GPU schedules on finite power-of-2 shape buckets and divisibility |
| `cc` | auto | `PARAKEET_CC`, `CC` | C compiler executable |
| `cflags` | `()` | – | Extra C compiler flags |
| `portable` | `False` | `PARAKEET_PORTABLE` | Omit `-march=native` / `-mcpu=native` so compiled binaries stay portable across heterogeneous CPUs sharing a cache |
| `opt_level` | `3` | – | C compiler optimization level (`-O3`) |
| `fast_math` | `False` | – | Enable `-ffast-math` (may alter floating-point rounding) |
| `cache_dir` | per-user cache | `PARAKEET_CACHE_DIR` | Directory for cached compiled binaries and CUBINs |
| `disk_cache` | `True` | `PARAKEET_DISK_CACHE` | Persist frontend `@par.jit` specializations across processes under `user/specs/` (set `0` to disable) |
| `cache_max_bytes` | `536870912` (512 MiB) | `PARAKEET_CACHE_MAX_BYTES` | Soft size ceiling for `user/` cache before bounded LRU eviction down to 80% (`0` / `"off"` disables eviction; `core/` is never evicted) |
| `print_operators` | `False` | `PARAKEET_PRINT_OPERATORS` | Print operator IR before middle-end passes (0.x alias: `print_indexified_function`) |
| `print_ir` | `False` | `PARAKEET_PRINT_IR` | Print lowered loop IR as functions compile |
| `print_code` | `False` | `PARAKEET_PRINT_CODE` | Print generated C source as functions compile |
| `verify` | `True` | `PARAKEET_VERIFY` | Run `parakeet.verify` before passes, after every pass, and after lowering (0.x alias: `opt_verify`) |

## Runtime & CUDA environment variables

| Environment variable | Default | Meaning |
|---|---|---|
| `PARAKEET_CUDA_GRAPHS` | `"1"` | Enable CUDA Graph capture & replay on resident CUDA calls |
| `PARAKEET_CUDA_GRAPH_DAG` | `"1"` | Schedule concurrent CUDA Graph DAGs via buffer-level RAW/WAR/WAW hazard analysis (`0` forces strictly linear edges) |
| `PARAKEET_CUDA_MODERN_MMA` | `"auto"` | Matrix-unit lowering policy (`"auto"` promotes pipelined WS-TMA + Split-K Blackwell `tcgen05` + TMEM on `sm_100a` and Hopper `wgmma` on `sm_90a` for eligible dense GEMMs, falling back to `mma.sync` / WMMA elsewhere; `"1"` forces on; `"0"` forces off) |
| `PARAKEET_CUDA_MEGAKERNEL` | `"auto"` | Persistent GPU megakernel fusion policy (`"auto"` folds eligible small kernel chains via `TargetProfile` occupancy and epoch barriers; `"1"` forces on; `"0"` disables) |
| `PARAKEET_CUDA_SIMULATE` | `"0"` | Route `backend="cuda"` through the host C++ CPU simulator for CI without an NVIDIA GPU |
| `PARAKEET_TEST_BACKENDS` | auto | Comma-separated backend filter used by `parakeet.testing` |

Default cache locations: `~/Library/Caches/parakeet` (macOS),
`$XDG_CACHE_HOME/parakeet` or `~/.cache/parakeet` (Linux),
`%LOCALAPPDATA%\parakeet\Cache` (Windows). If the default cache mount is
read-only or mounted `noexec`, Parakeet automatically tries alternate writable
executable directories (`$XDG_RUNTIME_DIR/parakeet`, `$TMPDIR`, and `/dev/shm`
on Linux) before raising `BackendUnavailable`. Cache digests include the
compiler, flags, host platform, architecture, `libc`, and resolved native CPU
ISA so heterogeneous nodes sharing an NFS cache do not collide. The cache is
organized into two
namespaces: `core/` (runtime libraries, precompiled headers, `-O3` support
objects, core GPU binaries, and Tier-1 `@core_op` binaries under
`core/core_ops/`) and `user/` (compiled user `@par.jit` modules, canonical CPU
worker objects, simulator libraries, and user CUDA CUBINs). Clear user
artifacts anytime with `par.clear_cache()` (which preserves `core/`), clear
everything with `par.clear_cache(include_core=True)`, or pre-populate `core/`
during CI/container builds with `par.prewarm_core(targets=("cpu",))`.
