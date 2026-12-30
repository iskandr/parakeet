"""Native C CUDA Driver API fast-dispatch runtime (CUDA Graphs + GPU Scratch Arena + Multi-Tile Split-K).

Loaded dynamically via ``dlopen("libcuda.so.1")`` so no CUDA SDK headers or
``nvcc`` are required.  During steady-state GPU execution, ``parakeet_entry`` calls
:c:func:`parakeet_cu_dispatch` directly as ``rt->device``:

1. **Multi-tile WMMA dispatch + lock-free Split-K:** Selects the highest
   SM-wave-efficiency tile variant (``128x128``, ``128x64``, ``64x128``,
   ``64x64x32``, ``32x64x32``) at runtime from live ``(batch, M, N, K)`` and
   ``sm_count``, lowering Split-K up to ``64`` into a persistent scratch
   workspace + ``parakeet_splitk_reduce_f32`` (zero ``cuMemsetD8Async``, zero L2
   atomics).
2. **``PARAKEET_DEV_ONLY`` + learned first-fit GPU scratch arena:** Eliminates host
   ``posix_memalign``/``free`` for non-escaping temporaries; Step 1 records
   slot lifetimes and packs them with 256-byte alignment into one persistent
   GPU arena, so Step 2+ resolves every intermediate buffer in ``O(1)``.
3. **Explicit segment-based CUDA Graph construction & replay:** Builds linear
   graphs with ``cuGraphAddKernelNode`` / ``cuGraphAddMemsetNode`` (avoiding
   legacy null-stream capture errors), breaking segments automatically at
   mid-call host syncs (``-3``/``-4``) and updating only rotating boundary
   parameters via ``cuGraphExecKernelNodeSetParams`` on Step 3+.

Any cold-start (uncompiled kernel), overlapping/aliased buffer set, or
exception condition transparently falls back to the Python ``CudaDevice``
callback.
"""

from __future__ import annotations

import ctypes
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import toolchain
from .device import NativeDeviceBuffer
from .gpu_schedule import GilbertLutCache

MAX_SCALARS = 128
MAX_BUFS = 128
MAX_TILED_DIMS = 8
MAX_ERR_SLOTS = 256
MAX_VARIANTS = 6
MAX_MULTI_GEMM = 4
MAX_TMA_OPS = 4

CU_STREAM_NON_BLOCKING = 0x1
CU_EVENT_DISABLE_TIMING = 0x2
CU_MEMHOSTALLOC_PORTABLE = 0x1

CUDA_RT_SOURCE = r"""
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <dlfcn.h>
#include <pthread.h>

#define PARAKEET_EXPORT __attribute__((visibility("default")))
#define PARAKEET_MAX_SCALARS 128
#define PARAKEET_MAX_BUFS 128
#define PARAKEET_MAX_DIMS 8
#define PARAKEET_MAX_ERR_SLOTS 256
#define PARAKEET_MAX_VARIANTS 6
#define PARAKEET_MAX_MULTI_GEMM 4
#define PARAKEET_MAX_TMA_OPS 4
#define PARAKEET_TMA_CACHE_CAP 1024
#define PARAKEET_NUM_BUCKETS 64
#define PARAKEET_BUCKET_CAP 256
#define PARAKEET_TBL_CAP 4096
#define PARAKEET_TBL_MASK (PARAKEET_TBL_CAP - 1)
#define PARAKEET_MAX_SLOTS 2048
#define PARAKEET_MAX_PLANS 64
#define PARAKEET_MAX_SEGS 64
#define PARAKEET_SAT_SM_MULT 8
#define PARAKEET_MAX_SCALAR_BYTES (PARAKEET_MAX_SCALARS * 8)
#define PARAKEET_DEV_ONLY_FLAG 16
#define PARAKEET_SYNTH_BASE UINT64_C(0xD000000000000000)
#define PARAKEET_CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION 4

typedef int CUresult;
typedef uint64_t CUdeviceptr;
typedef void* CUfunction;
typedef void* CUstream;
typedef void* CUevent;
typedef void* CUcontext;
typedef void* CUmodule;
typedef void* CUgraph;
typedef void* CUgraphExec;
typedef void* CUgraphNode;

typedef struct {
  CUfunction func;
  unsigned int gridDimX;
  unsigned int gridDimY;
  unsigned int gridDimZ;
  unsigned int blockDimX;
  unsigned int blockDimY;
  unsigned int blockDimZ;
  unsigned int sharedMemBytes;
  void** kernelParams;
  void** extra;
  void* kern;
  CUcontext ctx;
} PARAKEET_CUDA_KERNEL_NODE_PARAMS;

typedef struct {
  CUdeviceptr dst;
  size_t pitch;
  unsigned int value;
  unsigned int elementSize;
  size_t width;
  size_t height;
} PARAKEET_CUDA_MEMSET_NODE_PARAMS;

typedef CUresult (*fn_cuLaunchKernel)(
    CUfunction f,
    unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
    unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
    unsigned int sharedMemBytes, CUstream hStream,
    void** kernelParams, void** extra);

typedef union {
  uint8_t pad[64];
  uint64_t align8;
  struct {
    unsigned int x;
    unsigned int y;
    unsigned int z;
  } clusterDim;
} PARAKEET_CU_LAUNCH_ATTR_VAL;

typedef struct {
  int id;
  uint8_t pad[4];
  PARAKEET_CU_LAUNCH_ATTR_VAL value;
} PARAKEET_CU_LAUNCH_ATTR;

typedef struct {
  unsigned int gridDimX;
  unsigned int gridDimY;
  unsigned int gridDimZ;
  unsigned int blockDimX;
  unsigned int blockDimY;
  unsigned int blockDimZ;
  unsigned int sharedMemBytes;
  CUstream hStream;
  PARAKEET_CU_LAUNCH_ATTR* attrs;
  unsigned int numAttrs;
} PARAKEET_CU_LAUNCH_CONFIG;

typedef CUresult (*fn_cuLaunchKernelEx)(
    const PARAKEET_CU_LAUNCH_CONFIG* config,
    CUfunction f,
    void** kernelParams,
    void** extra);

typedef CUresult (*fn_cuTensorMapEncodeTiled)(
    void* tensorMap,
    int tensorDataType,
    uint32_t tensorRank,
    void* globalAddress,
    const uint64_t* globalDim,
    const uint64_t* globalStrides,
    const uint32_t* boxDim,
    const uint32_t* elementStrides,
    int interleave,
    int swizzle,
    int l2Promotion,
    int oobFill);
typedef CUresult (*fn_cuMemAlloc)(CUdeviceptr* dptr, size_t bytesize);
typedef CUresult (*fn_cuMemFree)(CUdeviceptr dptr);
typedef CUresult (*fn_cuMemGetInfo)(size_t* free_bytes, size_t* total_bytes);
typedef CUresult (*fn_cuMemsetD8Async)(CUdeviceptr dstDevice, unsigned char uc, size_t N, CUstream hStream);
typedef CUresult (*fn_cuMemcpyHtoDAsync)(CUdeviceptr dstDevice, const void* srcHost, size_t ByteCount, CUstream hStream);
typedef CUresult (*fn_cuMemcpyDtoH)(void* dstHost, CUdeviceptr srcDevice, size_t ByteCount);
typedef CUresult (*fn_cuStreamSynchronize)(CUstream hStream);
typedef CUresult (*fn_cuCtxSynchronize)(void);
typedef CUresult (*fn_cuStreamIsCapturing)(CUstream hStream, int* captureStatus);
typedef CUresult (*fn_cuCtxGetCurrent)(CUcontext* pctx);
typedef CUresult (*fn_cuCtxGetDevice)(int32_t* dev);
typedef CUresult (*fn_cuModuleLoadDataEx)(
    CUmodule* module, const void* image,
    unsigned int numOptions, int* options, void** optionValues);
typedef CUresult (*fn_cuModuleGetFunction)(CUfunction* hfunc, CUmodule hmod, const char* name);
typedef CUresult (*fn_cuModuleUnload)(CUmodule hmod);
typedef CUresult (*fn_cuFuncSetAttribute)(CUfunction hfunc, int attrib, int value);
typedef CUresult (*fn_cuFuncGetAttribute)(int* pi, int attrib, CUfunction hfunc);

/* CUDA Graph Driver API function pointers */
typedef CUresult (*fn_cuGraphCreate)(CUgraph* phGraph, unsigned int flags);
typedef CUresult (*fn_cuGraphDestroy)(CUgraph hGraph);
typedef CUresult (*fn_cuGraphAddKernelNode)(
    CUgraphNode* phGraphNode, CUgraph hGraph,
    const CUgraphNode* dependencies, size_t numDependencies,
    const PARAKEET_CUDA_KERNEL_NODE_PARAMS* nodeParams);
typedef CUresult (*fn_cuGraphAddMemsetNode)(
    CUgraphNode* phGraphNode, CUgraph hGraph,
    const CUgraphNode* dependencies, size_t numDependencies,
    const PARAKEET_CUDA_MEMSET_NODE_PARAMS* memsetParams, CUcontext ctx);
typedef CUresult (*fn_cuGraphInstantiateWithFlags)(CUgraphExec* phGraphExec, CUgraph hGraph, uint64_t flags);
typedef CUresult (*fn_cuGraphInstantiateLegacy)(
    CUgraphExec* phGraphExec, CUgraph hGraph, CUgraphNode* phErrorNode, char* logBuffer, size_t bufferSize);
typedef CUresult (*fn_cuGraphExecDestroy)(CUgraphExec hGraphExec);
typedef CUresult (*fn_cuGraphLaunch)(CUgraphExec hGraphExec, CUstream hStream);
typedef CUresult (*fn_cuGraphExecKernelNodeSetParams)(
    CUgraphExec hGraphExec, CUgraphNode hNode, const PARAKEET_CUDA_KERNEL_NODE_PARAMS* nodeParams);
typedef CUresult (*fn_cuGraphExecMemsetNodeSetParams)(
    CUgraphExec hGraphExec, CUgraphNode hNode, const PARAKEET_CUDA_MEMSET_NODE_PARAMS* memsetParams, CUcontext ctx);
typedef CUresult (*fn_cuStreamBeginCapture)(CUstream hStream, int mode);
typedef CUresult (*fn_cuStreamEndCapture)(CUstream hStream, CUgraph* phGraph);
typedef CUresult (*fn_cuGraphAddChildGraphNode)(
    CUgraphNode* phGraphNode, CUgraph hGraph,
    const CUgraphNode* dependencies, size_t numDependencies, CUgraph childGraph);
typedef CUresult (*fn_cuGraphExecChildGraphNodeSetParams)(
    CUgraphExec hGraphExec, CUgraphNode hNode, CUgraph childGraph);

/* Two-stream overlap Driver API function pointers */
typedef CUresult (*parakeet_fn_cuStreamCreate)(CUstream* phStream, unsigned int flags);
typedef CUresult (*parakeet_fn_cuStreamDestroy)(CUstream hStream);
typedef CUresult (*parakeet_fn_cuEventCreate)(CUevent* phEvent, unsigned int flags);
typedef CUresult (*parakeet_fn_cuEventDestroy)(CUevent hEvent);
typedef CUresult (*parakeet_fn_cuEventRecord)(CUevent hEvent, CUstream hStream);
typedef CUresult (*parakeet_fn_cuEventSynchronize)(CUevent hEvent);
typedef CUresult (*parakeet_fn_cuStreamWaitEvent)(CUstream hStream, CUevent hEvent, unsigned int flags);
typedef CUresult (*parakeet_fn_cuMemcpyDtoHAsync)(
    void* dstHost, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream);
typedef CUresult (*parakeet_fn_cuMemHostAlloc)(void** pp, size_t bytesize, unsigned int flags);
typedef CUresult (*parakeet_fn_cuMemFreeHost)(void* p);

typedef int32_t (*parakeet_py_fallback_fn)(int32_t kernel, void* ctx, int64_t total, int64_t nchunks);

typedef struct parakeet_buf {
  void* data;
  int64_t nbytes;
  volatile int64_t refcount;
  int64_t flags;
} parakeet_buf;

typedef struct parakeet_argsort_dev_req {
  parakeet_buf* data_b;
  parakeet_buf* out_b;
  int64_t data_off;
  int64_t data_stride;
  int64_t out_off;
} parakeet_argsort_dev_req;

typedef struct {
  CUfunction init_fn;
  CUfunction iota_fn;
  CUfunction hist8_fn;
  CUfunction scan_blk_fn;
  CUfunction scan_add_fn;
  CUfunction scatter8_fn;
  int32_t ready; /* 0=uninitialized, 1=ready, -1=unavailable */
} parakeet_argsort_fns;

static parakeet_argsort_fns g_argsort;

typedef struct {
  int32_t bufs[3];
  uint8_t dynamic[3*(PARAKEET_MAX_DIMS+1)];
  int64_t layout[3*(PARAKEET_MAX_DIMS+1)];
  int32_t factors[3*(PARAKEET_MAX_DIMS+1)][3];
  int32_t dim_is_var; /* 0=const, 1=var, 2=remainder */
  int64_t dim_val;
} parakeet_multi_gemm_sub;

typedef struct {
  int32_t buf_idx;
  int32_t dtype_enum;
  int32_t elem_bytes;
  int32_t swizzle_enum;
  int32_t box0;
  int32_t box1;
  int32_t dim0_is_var;
  int64_t dim0_val;
  int32_t dim1_is_var;
  int64_t dim1_val;
  int32_t stride_is_var;
  int64_t stride_val;
  int32_t offset_is_var;
  int64_t offset_val;
  int32_t elem_stride0;
  int32_t elem_stride1;
} parakeet_tma_op_desc;

typedef struct {
  uint64_t dptr;
  uint64_t dim0;
  uint64_t dim1;
  uint64_t stride_bytes;
  int32_t dtype_enum;
  int32_t swizzle_enum;
  uint32_t box0;
  uint32_t box1;
  uint32_t elem_stride0;
  uint32_t elem_stride1;
  uint64_t last_used;
  int32_t valid;
  int32_t was_used;
} parakeet_tma_cache_entry;

typedef struct {
  void* cu_fn;
  void* cpu_fallback_fn;
  int32_t cpu_only;
  int32_t is_map;
  int32_t is_tiled;
  int32_t has_errors;
  int32_t block_threads;
  int32_t bm;
  int32_t bn;
  int32_t bk;
  int32_t n_dims;
  int32_t dim_is_var[PARAKEET_MAX_DIMS];
  int64_t dim_val[PARAKEET_MAX_DIMS];
  int32_t split_k_enabled;
  int32_t split_k_dim_is_var;
  int64_t split_k_dim_val;
  int32_t split_k_out_buf;
  uint64_t split_k_out_mask;
  int32_t n_scalars;
  int32_t scalar_offsets[PARAKEET_MAX_SCALARS];
  uint8_t scalar_sizes[PARAKEET_MAX_SCALARS];
  int32_t n_bufs;
  int32_t buf_offsets[PARAKEET_MAX_BUFS];
  uint8_t buf_written[PARAKEET_MAX_BUFS];
  /* Multi-tile WMMA variant table for runtime wave-efficiency selection */
  int32_t dynamic_smem_bytes;
  int32_t dense_gemm, gemm_bufs[3];
  uint8_t gemm_dynamic[3*(PARAKEET_MAX_DIMS+1)];
  int64_t gemm_layout[3*(PARAKEET_MAX_DIMS+1)];
  int32_t gemm_factors[3*(PARAKEET_MAX_DIMS+1)][3];
  int32_t gemm_has_bias, gemm_bias_buf;
  uint8_t gemm_bias_dynamic[2];
  int64_t gemm_bias_layout[2];
  int32_t gemm_bias_factors[2][3];
  int32_t gemm_has_res, gemm_res_buf;
  uint8_t gemm_res_dynamic;
  int64_t gemm_res_off;
  int32_t gemm_res_factors[3];
  int32_t multi_gemm_mode; /* 0=off, 1=split_n, 2=split_k */
  int32_t n_multi_gemm;
  parakeet_multi_gemm_sub multi_gemm[PARAKEET_MAX_MULTI_GEMM];
  int32_t n_variants;
  void* var_fn[PARAKEET_MAX_VARIANTS];
  int32_t var_bm[PARAKEET_MAX_VARIANTS];
  int32_t var_bn[PARAKEET_MAX_VARIANTS];
  int32_t var_bk[PARAKEET_MAX_VARIANTS];
  int32_t var_threads[PARAKEET_MAX_VARIANTS];
  int32_t var_smem[PARAKEET_MAX_VARIANTS];
  int32_t var_regs_per_thread[PARAKEET_MAX_VARIANTS];
  int32_t var_static_smem[PARAKEET_MAX_VARIANTS];
  int32_t static_smem_bytes;
  int32_t regs_per_thread;
  int32_t elem_bytes;
  int32_t persistent_mode; /* 0=direct, 1=static_persistent, 2=dynamic_atomic_persistent */
  int32_t has_work_counter; /* 1 when kernel signature ends with unsigned int* parakeet_work_ctr_arg */
  int32_t cluster_x;
  int32_t cluster_y;
  int32_t cluster_z;
  void* non_cluster_fn;
  int32_t non_cluster_threads;
  int32_t non_cluster_smem;
  int32_t non_cluster_bm;
  int32_t non_cluster_bn;
  int32_t n_tma_ops;
  parakeet_tma_op_desc tma_ops[PARAKEET_MAX_TMA_OPS];
} parakeet_cu_kdesc;

typedef struct {
  uint64_t host_addr;
  uint64_t dptr;
  uint64_t logical_id;
  int64_t nbytes;
  int64_t cap;
  int32_t pinned;
  int32_t dirty;
  int32_t invalidated;
  int32_t pin_idx;
  int32_t from_arena;
  int32_t occupied;
} parakeet_tbl_entry;

typedef struct {
  CUdeviceptr ptrs[PARAKEET_BUCKET_CAP];
  uint64_t tags[PARAKEET_BUCKET_CAP];
  int32_t head;
  int32_t count;
} parakeet_bucket;

#define PARAKEET_ORIGIN_CAP 4096
#define PARAKEET_ORIGIN_MASK (PARAKEET_ORIGIN_CAP - 1)

typedef struct {
  uint64_t key;
  int32_t state;      /* 0=recording, 1=ready */
  int32_t n_slots;
  int64_t total_bytes;
  int64_t slot_off[PARAKEET_MAX_SLOTS];
  int64_t slot_nbytes[PARAKEET_MAX_SLOTS];
  int32_t first_use[PARAKEET_MAX_SLOTS];
  int32_t last_use[PARAKEET_MAX_SLOTS];
  uint8_t slot_seen[PARAKEET_MAX_SLOTS];
  uint8_t slot_forgotten[PARAKEET_MAX_SLOTS];
  /* Adaptive CUDA Graph A/B probe (per call_key):
     0=idle, 1=measure_graph, 2=measure_stream, 3=decided_graph, 4=decided_stream */
  int32_t graph_probe_state;
  int32_t graph_replays;
  int32_t graph_probe_samples;
  int64_t graph_probe_graph_ns;
  int64_t graph_probe_stream_ns;
} parakeet_arena_plan;

#define PARAKEET_ANC_WORDS 8
#define PARAKEET_DAG_MAX_OPS (PARAKEET_ANC_WORDS * 64)

typedef struct {
  uint64_t key;    /* device ptr for pinned buffers, unique logical_id for non-pinned */
  int64_t size;    /* nbytes for pinned buffers, 0 for non-pinned */
  uint8_t pinned;
  uint8_t written;
} parakeet_s1_ref;

typedef struct {
  int32_t enabled;
  int32_t overflow;
  int32_t n_ops;
  int32_t last_barrier;
  uint64_t op_anc[PARAKEET_DAG_MAX_OPS][PARAKEET_ANC_WORDS];
  uint64_t slot_uses[PARAKEET_MAX_SLOTS][PARAKEET_ANC_WORDS];
  int32_t op_ref_off[PARAKEET_DAG_MAX_OPS];
  int32_t op_ref_cnt[PARAKEET_DAG_MAX_OPS];
  uint8_t op_has_errors[PARAKEET_DAG_MAX_OPS];
  CUdeviceptr op_flag_ptr[PARAKEET_DAG_MAX_OPS];
  parakeet_s1_ref* refs;
  int32_t n_refs;
  int32_t cap_refs;
} parakeet_step1_dag;

typedef struct {
  int m, n, k, ta, tb, lda, ldb, ldc, storage, batch;
  int64_t sa, sb, sc;
  const void* a;
  const void* b;
  void* c;
  const void* bias;
  const void* res;
} parakeet_lt_call;

typedef struct {
  void* lt;
  int32_t n_calls;
  parakeet_lt_call calls[PARAKEET_MAX_MULTI_GEMM];
} parakeet_lt_node_rec;

typedef struct {
  CUgraphNode node;
  int32_t kind;            /* 0 = kernel, 1 = memset, 2 = cuBLASLt child graph */
  int32_t kernel_idx;      /* >= 0 descriptor index, -1 = splitk_reduce */
  void* cu_fn;
  unsigned int grid_x;
  unsigned int block_x;
  unsigned int shared_mem_bytes;
  int32_t n_bufs;
  int32_t scalar_nbytes;
  uint64_t last_dptrs[PARAKEET_MAX_BUFS];
  int64_t last_sizes[PARAKEET_MAX_BUFS];
  uint8_t buf_written[PARAKEET_MAX_BUFS];
  uint8_t is_saturated;
  uint8_t has_errors;
  uint8_t has_successor;
  uint64_t anc[PARAKEET_ANC_WORDS]; /* exact transitive ancestor bitmask for nodes 0..511 */
  uint8_t last_scalars[PARAKEET_MAX_SCALAR_BYTES];
  int64_t last_total;
  int64_t last_csize;
  CUdeviceptr last_flag_ptr;
  CUdeviceptr last_info_ptr;
  CUdeviceptr last_aux_rw_dptr;
  CUdeviceptr last_memset_dst;
  size_t last_memset_bytes;
  int32_t n_tma;
  CUdeviceptr last_tma_dptrs[PARAKEET_MAX_TMA_OPS];
  parakeet_lt_node_rec* lt_rec;
} parakeet_gnode;

typedef struct {
  CUgraph graph;
  CUgraphExec exec;
  parakeet_gnode* nodes;
  int32_t n_nodes;
  int32_t cap_nodes;
  int32_t has_dag_parallel;
  int32_t dag_parallel_nodes;
  int32_t replay_ptrs_changed;
} parakeet_gseg;

typedef struct {
  uint64_t key;
  uint64_t pin_hash;
  uint64_t seen_miss_hashes[4];
  int32_t seen_miss_pos;
  int32_t ready;           /* 0=unused, 1=recording, 2=replaying, -1=disabled */
  int32_t n_segs;
  parakeet_gseg segs[PARAKEET_MAX_SEGS];
} parakeet_gplan;

/* Process-global driver table (immutable after parakeet_cu_init under g_init_mu) */
typedef struct {
  fn_cuLaunchKernel launch;
  fn_cuMemAlloc mem_alloc;
  fn_cuMemFree mem_free;
  fn_cuMemGetInfo mem_get_info;
  fn_cuMemsetD8Async memset_async;
  fn_cuMemcpyHtoDAsync htod_async;
  fn_cuMemcpyDtoH dtoh;
  fn_cuStreamSynchronize stream_sync;
  fn_cuCtxSynchronize ctx_sync;
  fn_cuStreamIsCapturing stream_is_capturing;
  fn_cuCtxGetCurrent ctx_get_current;
  fn_cuCtxGetDevice ctx_get_device;
  CUresult (*ctx_push)(CUcontext);
  CUresult (*ctx_pop)(CUcontext*);
  fn_cuModuleLoadDataEx mod_load_ex;
  fn_cuModuleGetFunction mod_get_fn;
  fn_cuModuleUnload mod_unload;
  fn_cuFuncSetAttribute func_set_attr;
  fn_cuFuncGetAttribute func_get_attr;
  /* Graph API */
  fn_cuGraphCreate graph_create;
  fn_cuGraphDestroy graph_destroy;
  fn_cuGraphAddKernelNode graph_add_kernel;
  fn_cuGraphAddMemsetNode graph_add_memset;
  fn_cuGraphInstantiateWithFlags graph_inst_flags;
  fn_cuGraphInstantiateLegacy graph_inst_legacy;
  fn_cuGraphExecDestroy graph_exec_destroy;
  fn_cuGraphLaunch graph_launch;
  fn_cuGraphExecKernelNodeSetParams graph_set_kernel_params;
  fn_cuGraphExecMemsetNodeSetParams graph_set_memset_params;
  fn_cuStreamBeginCapture stream_begin_capture;
  fn_cuStreamEndCapture stream_end_capture;
  fn_cuGraphAddChildGraphNode graph_add_child;
  fn_cuGraphExecChildGraphNodeSetParams graph_set_child_params;
  int32_t has_graphs;
  int32_t has_child_graphs;
  /* Two-stream overlap API (optional) */
  parakeet_fn_cuStreamCreate stream_create;
  parakeet_fn_cuStreamDestroy stream_destroy;
  parakeet_fn_cuEventCreate event_create;
  parakeet_fn_cuEventDestroy event_destroy;
  parakeet_fn_cuEventRecord event_record;
  parakeet_fn_cuEventSynchronize event_sync;
  parakeet_fn_cuStreamWaitEvent stream_wait_event;
  parakeet_fn_cuMemcpyDtoHAsync dtoh_async;
  parakeet_fn_cuMemHostAlloc host_alloc;
  parakeet_fn_cuMemFreeHost host_free;
  int32_t has_overlap;
  /* Hopper+ (SM90+) cluster launch & TMA tensor map API (optional) */
  fn_cuLaunchKernelEx launch_ex;
  fn_cuTensorMapEncodeTiled tensor_map_encode_tiled;
  int32_t has_cluster_launch;
  int32_t has_tma;
  parakeet_py_fallback_fn default_fallback;
  int32_t ready;
} parakeet_cu_drv;

/* Per-host-thread active call state + stream/context-bound freelist & arena */
typedef struct {
  CUcontext ctx;
  CUstream stream;
  CUstream capture_stream;
  uint64_t generation;
  parakeet_bucket buckets[PARAKEET_NUM_BUCKETS];
  CUdeviceptr origin_dptr[PARAKEET_ORIGIN_CAP];
  uint64_t origin_tag[PARAKEET_ORIGIN_CAP];
  void* blas_handle;
  void* lt_handle;
  CUdeviceptr lt_workspace;
  int lt_tried;
  int blas_tried;
  /* Persistent scratch arena & lock-free Split-K workspace */
  CUdeviceptr arena_dptr;
  int64_t arena_cap;
  CUdeviceptr sk_ws_dptr;
  int64_t sk_ws_cap;
  CUdeviceptr tma_slab_dptr;
  CUdeviceptr tma_slab_aligned;
  uint64_t tma_lru_clock;
  parakeet_tma_cache_entry tma_cache[PARAKEET_TMA_CACHE_CAP];
  int64_t evicted_bytes_total;
  int64_t eviction_count;
  parakeet_arena_plan* arena_plans[PARAKEET_MAX_PLANS];
  int32_t n_arena_plans;
  parakeet_gplan* gplans[PARAKEET_MAX_PLANS];
  int32_t n_gplans;
  parakeet_step1_dag* s1_dag;
} parakeet_pool;

typedef struct {
  parakeet_pool* pool;

  /* Active call state */
  int32_t active;
  int32_t py_cache_nonempty;
  int32_t sm_count;
  int64_t l2_bytes;
  int32_t smem_per_sm;
  int32_t regs_per_sm;
  int32_t max_threads_per_sm;
  CUstream stream;
  CUstream compute_stream;
  parakeet_py_fallback_fn py_fallback;
  const parakeet_cu_kdesc* descs;
  int32_t n_kernels;

  /* Phase 1 extensions (set via parakeet_cu_begin_call_ex) */
  uint64_t call_key;
  int32_t graph_enabled;
  int32_t exact_alloc;
  void* splitk_reduce_fn;
  parakeet_arena_plan* arena_plan;
  parakeet_step1_dag* s1_dag;
  uint64_t next_logical_id;
  int32_t op_idx;
  parakeet_gplan* gplan;
  int32_t gmode; /* 0=off, 1=recording, 2=replaying */
  int32_t gplan_resolved;
  uint64_t pin_dptr_hash;
  int32_t cur_seg_idx;
  int32_t cur_node_idx;
  CUgraphNode prev_node;
  int32_t graph_submitted_end;
  int32_t probe_active; /* 0=none, 1=timing_graph, 2=timing_stream */
  int64_t probe_t0_ns;

  CUdeviceptr flag_dptr;
  CUdeviceptr info_dptr;
  CUdeviceptr err_flags_dptr;
  CUdeviceptr err_infos_dptr;
  int32_t err_cap;
  int32_t pending_err_count;
  int32_t pending_err_kernels[PARAKEET_MAX_ERR_SLOTS];

  /* Diagnostics accumulated in C, synced to Python at end_call */
  int64_t launches;
  int64_t uploads;
  int64_t downloads;
  int64_t upload_bytes;
  int64_t download_bytes;
  int64_t fallback_reason;
  int64_t fallback_kernel;
  int64_t fallback_rc;
  int64_t arena_hits;
  int64_t graph_launches;
  int64_t graph_param_updates;
  int64_t graph_lt_updates;
  int64_t graph_dag_parallel_nodes;
  int64_t splitk_lockfree_launches;
  int64_t vendor_calls, lt_calls;
  int32_t g_abort_site;
  int32_t g_abort_rc;
  CUcontext cur_ctx;

  /* Per-thread, per-(context, stream) dynamic atomic work counters (never shared across streams) */
#define PARAKEET_MAX_WORK_CTRS 8
  struct {
    CUcontext ctx;
    CUstream stream;
    CUdeviceptr dptr;
  } work_ctrs[PARAKEET_MAX_WORK_CTRS];
  int32_t n_work_ctrs;
  int32_t work_ctr_key_registered;

  /* Open-addressed hash table of host_addr -> GPU buffer */
  parakeet_tbl_entry tbl[PARAKEET_TBL_CAP];
  int32_t used_slots[PARAKEET_TBL_CAP];
  int32_t n_used;
} parakeet_cu_rt;

static pthread_mutex_t g_init_mu = PTHREAD_MUTEX_INITIALIZER;
static parakeet_cu_drv g_drv;
static __thread parakeet_cu_rt t_rt;
static pthread_key_t pool_key;
static pthread_once_t pool_once = PTHREAD_ONCE_INIT;
static int pool_key_ok;
static uint64_t pool_generation;
static pthread_key_t rt_cleanup_key;
static pthread_once_t rt_cleanup_once = PTHREAD_ONCE_INIT;
static int rt_cleanup_key_ok;

static inline CUstream parakeet_active_stream(const parakeet_cu_rt* rt) {
  if (!rt) return NULL;
  return rt->compute_stream ? rt->compute_stream : rt->stream;
}

static inline int parakeet_stream_is_capturing(CUstream s) {
  if (g_drv.stream_is_capturing) {
    int status = 0;
    if (g_drv.stream_is_capturing(s, &status) == 0 && status != 0) return 1;
  }
  return 0;
}

static inline int parakeet_rt_is_capturing(const parakeet_cu_rt* rt) {
  if (rt && rt->gmode == 1) return 1;
  return parakeet_stream_is_capturing(parakeet_active_stream(rt));
}

static int32_t parakeet_free_dptr_in_ctx(CUdeviceptr dptr, CUcontext owner_ctx) {
  if (!g_drv.mem_free) return -1;
  if (!dptr) return 0;
  CUcontext cur_ctx = NULL;
  int pushed = 0;
  if (owner_ctx && g_drv.ctx_get_current && g_drv.ctx_push && g_drv.ctx_pop) {
    if (g_drv.ctx_get_current(&cur_ctx) != 0 || cur_ctx != owner_ctx) {
      CUresult prc = g_drv.ctx_push(owner_ctx);
      if (prc != 0) return (int32_t)prc;
      pushed = 1;
      if (g_drv.ctx_sync) g_drv.ctx_sync();
    }
  }
  CUresult rc = g_drv.mem_free(dptr);
  if (pushed) {
    CUcontext popped;
    g_drv.ctx_pop(&popped);
  }
  return (int32_t)rc;
}

static int parakeet_sync_and_free_work_ctr(
    CUdeviceptr dptr, CUcontext owner_ctx, CUstream stream,
    parakeet_pool* pool, int* synced_pool);

static void parakeet_rt_thread_cleanup(void* ptr) {
  parakeet_cu_rt* rt = (parakeet_cu_rt*)ptr;
  if (!rt || !g_drv.ready || !g_drv.mem_free) return;
  for (int i = 0; i < rt->n_work_ctrs; ++i) {
    CUdeviceptr dptr = rt->work_ctrs[i].dptr;
    CUcontext ctx = rt->work_ctrs[i].ctx;
    CUstream stream = rt->work_ctrs[i].stream;
    rt->work_ctrs[i].dptr = 0;
    rt->work_ctrs[i].ctx = NULL;
    rt->work_ctrs[i].stream = NULL;
    if (!dptr) continue;
    parakeet_sync_and_free_work_ctr(dptr, ctx, stream, NULL, NULL);
  }
  rt->n_work_ctrs = 0;
  rt->work_ctr_key_registered = 0;
}

static void parakeet_rt_cleanup_key_init(void) {
  rt_cleanup_key_ok = pthread_key_create(&rt_cleanup_key, parakeet_rt_thread_cleanup) == 0;
}

static void parakeet_rt_register_cleanup(parakeet_cu_rt* rt) {
  if (!rt || rt->work_ctr_key_registered) return;
  pthread_once(&rt_cleanup_once, parakeet_rt_cleanup_key_init);
  if (rt_cleanup_key_ok && pthread_setspecific(rt_cleanup_key, rt) == 0) {
    rt->work_ctr_key_registered = 1;
  }
}

static inline uint32_t parakeet_hash_u64(uint64_t x) {
  x ^= x >> 33;
  x *= UINT64_C(0xff51afd7ed558ccd);
  x ^= x >> 33;
  return (uint32_t)(x & PARAKEET_TBL_MASK);
}

static inline int parakeet_bucket_idx(int64_t nbytes, int64_t* out_cap) {
  if (nbytes <= 256) { *out_cap = 256; return 0; }
  uint64_t u = (uint64_t)(nbytes - 1);
  int lg = 63 - __builtin_clzll(u);
  int64_t hi = (int64_t)(UINT64_C(1) << (lg + 1));
  int64_t mid = (int64_t)((UINT64_C(3) << (lg - 1)));
  int base = (lg - 7) * 2;
  int idx;
  if (nbytes <= mid) { *out_cap = mid; idx = base - 1; }
  else { *out_cap = hi; idx = base; }
  if (idx < 0) { *out_cap = 256; return 0; }
  if (idx >= PARAKEET_NUM_BUCKETS) return -1;
  return idx;
}

static void parakeet_gplan_clear_cuda(parakeet_gplan* gp) {
  if (!gp) return;
  for (int s = 0; s < PARAKEET_MAX_SEGS; ++s) {
    if (!gp->segs[s].exec && !gp->segs[s].graph && !gp->segs[s].nodes) {
      gp->segs[s].n_nodes = 0;
      gp->segs[s].cap_nodes = 0;
      gp->segs[s].has_dag_parallel = 0;
      gp->segs[s].dag_parallel_nodes = 0;
      continue;
    }
    if (gp->segs[s].exec && g_drv.graph_exec_destroy) {
      g_drv.graph_exec_destroy(gp->segs[s].exec);
      gp->segs[s].exec = NULL;
    }
    if (gp->segs[s].graph && g_drv.graph_destroy) {
      g_drv.graph_destroy(gp->segs[s].graph);
      gp->segs[s].graph = NULL;
    }
    if (gp->segs[s].nodes) {
      for (int32_t i = 0; i < gp->segs[s].n_nodes; ++i) {
        free(gp->segs[s].nodes[i].lt_rec);
      }
      free(gp->segs[s].nodes);
      gp->segs[s].nodes = NULL;
    }
    gp->segs[s].n_nodes = 0;
    gp->segs[s].cap_nodes = 0;
    gp->segs[s].has_dag_parallel = 0;
    gp->segs[s].dag_parallel_nodes = 0;
  }
  gp->n_segs = 0;
}

static inline int64_t parakeet_now_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (int64_t)ts.tv_sec * INT64_C(1000000000) + (int64_t)ts.tv_nsec;
}

static int parakeet_cu_graph_auto_enabled(void) {
  const char* g = getenv("PARAKEET_CUDA_GRAPHS");
  if (g && (g[0] == 'f' || g[0] == 'F') && (g[1] == 'o' || g[1] == 'O')) return 0;
  const char* env = getenv("PARAKEET_CUDA_GRAPHS_AUTO");
  if (!env || !env[0]) return 1;
  return !(env[0] == '0' || env[0] == 'n' || env[0] == 'N' || env[0] == 'f' || env[0] == 'F');
}

static inline void parakeet_arena_plan_reset_probe(parakeet_arena_plan* p) {
  if (!p) return;
  p->graph_probe_state = 0;
  p->graph_replays = 0;
  p->graph_probe_samples = 0;
  p->graph_probe_graph_ns = 0;
  p->graph_probe_stream_ns = 0;
}

static void parakeet_pool_invalidate_graphs(parakeet_pool* pool) {
  if (!pool) return;
  for (int i = 0; i < pool->n_gplans; ++i) {
    parakeet_gplan_clear_cuda(pool->gplans[i]);
    if (pool->gplans[i]->ready != -1) pool->gplans[i]->ready = 0;
  }
  for (int i = 0; i < pool->n_arena_plans; ++i) {
    parakeet_arena_plan_reset_probe(pool->arena_plans[i]);
  }
}

/* Optional cuBLAS. Each host thread, context and stream owns its own handle. */
static struct {
  int (*create)(void**);
  int (*destroy)(void*);
  int (*set_stream)(void*, CUstream);
  int (*set_math)(void*, int);
  int (*sgemm)(void*, int, int, int, int, int, const float*, const float*, int,
               const float*, int, const float*, float*, int);
  int (*strided)(void*, int, int, int, int, int, const float*, const float*, int, int64_t,
                 const float*, int, int64_t, const float*, float*, int, int64_t, int);
} parakeet_blas;
static pthread_once_t parakeet_blas_once = PTHREAD_ONCE_INIT;

static void parakeet_blas_load(void) {
  const char* names[] = {"libcublas.so", "libcublas.so.13", "libcublas.so.12", "libcublas.so.11"};
  void* lib = NULL;
  for (size_t i = 0; i < sizeof(names)/sizeof(names[0]) && !lib; ++i)
    lib = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
  if (!lib) return;
  parakeet_blas.create = dlsym(lib, "cublasCreate_v2");
  parakeet_blas.destroy = dlsym(lib, "cublasDestroy_v2");
  parakeet_blas.set_stream = dlsym(lib, "cublasSetStream_v2");
  parakeet_blas.set_math = dlsym(lib, "cublasSetMathMode");
  parakeet_blas.sgemm = dlsym(lib, "cublasSgemm_v2");
  parakeet_blas.strided = dlsym(lib, "cublasSgemmStridedBatched");
}

static void* parakeet_pool_blas(parakeet_pool* pool) {
  if (!pool || pool->blas_tried) return pool ? pool->blas_handle : NULL;
  pool->blas_tried = 1;
  pthread_once(&parakeet_blas_once, parakeet_blas_load);
  if (!parakeet_blas.create || !parakeet_blas.destroy || !parakeet_blas.set_stream || !parakeet_blas.set_math || !parakeet_blas.sgemm)
    return NULL;
  void* handle = NULL;
  if (parakeet_blas.create(&handle) != 0) return NULL;
  /* CUBLAS_TF32_TENSOR_OP_MATH, permitted only on TF32-eligible IndexTiles. */
  if (parakeet_blas.set_stream(handle, pool->stream) || parakeet_blas.set_math(handle, 3)) {
    parakeet_blas.destroy(handle);
    return NULL;
  }
  return pool->blas_handle = handle;
}

/* The optional toolkit shim is compiled against the installed NVIDIA headers. */
static void* (*parakeet_lt_create_cb)(size_t);
static void (*parakeet_lt_destroy_cb)(void*);
static int (*parakeet_lt_gemm_cb)(void*,void*,void*,size_t,int,int,int,int,int,const void*,int,const void*,int,void*,int,int,int,int64_t,int64_t,int64_t,const void*,const void*);
#define PARAKEET_LT_WORKSPACE (32u * 1024u * 1024u)

PARAKEET_EXPORT void parakeet_cu_set_lt(void* create, void* destroy, void* gemm) {
  static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
  pthread_mutex_lock(&lock);
  if (!__atomic_load_n(&parakeet_lt_create_cb, __ATOMIC_ACQUIRE)) {
    parakeet_lt_destroy_cb = destroy;
    parakeet_lt_gemm_cb = gemm;
    __atomic_store_n(&parakeet_lt_create_cb, (void* (*)(size_t))create, __ATOMIC_RELEASE);
  }
  pthread_mutex_unlock(&lock);
}

PARAKEET_EXPORT void parakeet_cu_set_lt_custom(void* create, void* destroy, void* gemm) {
  static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
  pthread_mutex_lock(&lock);
  if (pool_key_ok) {
    parakeet_pool* pool = pthread_getspecific(pool_key);
    if (pool) {
      if (pool->lt_handle && parakeet_lt_destroy_cb) parakeet_lt_destroy_cb(pool->lt_handle);
      pool->lt_handle = NULL;
      pool->lt_tried = 0;
    }
  }
  parakeet_lt_destroy_cb = destroy;
  parakeet_lt_gemm_cb = gemm;
  __atomic_store_n(&parakeet_lt_create_cb, (void* (*)(size_t))create, __ATOMIC_RELEASE);
  pthread_mutex_unlock(&lock);
}

static CUstream parakeet_pool_capture_stream(parakeet_pool* pool) {
  if (!pool || !g_drv.stream_create) return NULL;
  if (!pool->capture_stream) {
    /* CU_STREAM_NON_BLOCKING = 1: never syncs with legacy stream 0 and legal for cuStreamBeginCapture. */
    if (g_drv.stream_create(&pool->capture_stream, 1u) != 0) {
      pool->capture_stream = NULL;
    }
  }
  return pool->capture_stream;
}

static void* parakeet_pool_lt(parakeet_pool* pool) {
  void* (*create)(size_t) = __atomic_load_n(&parakeet_lt_create_cb, __ATOMIC_ACQUIRE);
  if (!pool || !create) return NULL;
  if (pool->lt_tried) return pool->lt_handle;
  pool->lt_tried = 1;
  if (g_drv.mem_alloc(&pool->lt_workspace, PARAKEET_LT_WORKSPACE)) return NULL;
  pool->lt_handle = create(PARAKEET_LT_WORKSPACE);
  if (!pool->lt_handle) {
    g_drv.mem_free(pool->lt_workspace);
    pool->lt_workspace = 0;
  }
  return pool->lt_handle;
}

static void parakeet_pool_destroy(void* ptr) {
  parakeet_pool* pool = ptr;
  int ctx_ok = (!pool->ctx || (g_drv.ctx_push && g_drv.ctx_push(pool->ctx) == 0));
  if (ctx_ok) {
    if (pool->capture_stream && g_drv.stream_destroy) {
      g_drv.stream_destroy(pool->capture_stream);
      pool->capture_stream = NULL;
    }
    if (pool->lt_handle && parakeet_lt_destroy_cb) parakeet_lt_destroy_cb(pool->lt_handle);
    if (pool->lt_workspace) g_drv.mem_free(pool->lt_workspace);
    if (pool->blas_handle) parakeet_blas.destroy(pool->blas_handle);
    for (int i = 0; i < pool->n_gplans; ++i) {
      parakeet_gplan_clear_cuda(pool->gplans[i]);
    }
    if (pool->arena_dptr) g_drv.mem_free(pool->arena_dptr);
    if (pool->sk_ws_dptr) g_drv.mem_free(pool->sk_ws_dptr);
    if (pool->tma_slab_dptr) g_drv.mem_free(pool->tma_slab_dptr);
    for (int b = 0; b < PARAKEET_NUM_BUCKETS; ++b) {
      for (int i = 0; i < pool->buckets[b].count; ++i) {
        int idx = (pool->buckets[b].head + i) & (PARAKEET_BUCKET_CAP - 1);
        g_drv.mem_free(pool->buckets[b].ptrs[idx]);
      }
    }
    if (pool->ctx && g_drv.ctx_pop) {
      CUcontext popped;
      g_drv.ctx_pop(&popped);
    }
  }
  for (int i = 0; i < pool->n_gplans; ++i) {
    for (int s = 0; s < pool->gplans[i]->n_segs; ++s) {
      if (pool->gplans[i]->segs[s].nodes) {
        for (int32_t j = 0; j < pool->gplans[i]->segs[s].n_nodes; ++j) {
          free(pool->gplans[i]->segs[s].nodes[j].lt_rec);
        }
        free(pool->gplans[i]->segs[s].nodes);
      }
    }
    free(pool->gplans[i]);
  }
  for (int i = 0; i < pool->n_arena_plans; ++i) free(pool->arena_plans[i]);
  if (pool->s1_dag) {
    free(pool->s1_dag->refs);
    free(pool->s1_dag);
  }
  free(pool);
}

static void parakeet_pool_key_init(void) {
  pool_key_ok = pthread_key_create(&pool_key, parakeet_pool_destroy) == 0;
}

static inline void parakeet_pool_sync_streams(parakeet_pool* pool) {
  if (!g_drv.stream_sync) return;
  CUstream pstream = pool ? pool->stream : NULL;
  CUstream active = t_rt.compute_stream;
  if (active) {
    g_drv.stream_sync(active);
    if (pstream != active) g_drv.stream_sync(pstream);
  } else {
    g_drv.stream_sync(pstream);
  }
}

static parakeet_pool* parakeet_pool_bind(CUcontext ctx, CUstream stream) {
  pthread_once(&pool_once, parakeet_pool_key_init);
  if (!pool_key_ok) return NULL;
  parakeet_pool* old = pthread_getspecific(pool_key);
  if (old && old->ctx == ctx && old->stream == stream) return old;
  parakeet_pool* next = calloc(1, sizeof(parakeet_pool));
  if (pthread_setspecific(pool_key, next) != 0) {
    free(next);
    return NULL;
  }
  if (old) {
    parakeet_pool_sync_streams(old);
    parakeet_pool_destroy(old);
  }
  if (next) {
    next->ctx = ctx;
    next->stream = stream;
    next->generation = __atomic_add_fetch(&pool_generation, 1, __ATOMIC_RELAXED);
  }
  return next;
}

static inline int64_t parakeet_bucket_cap(int b) {
  if (b <= 0) return 256;
  int lg = ((b + 1) >> 1) + 7;
  return (b & 1) ? (int64_t)(UINT64_C(3) << (lg - 1)) : (int64_t)(UINT64_C(1) << (lg + 1));
}

static int64_t parakeet_pool_drain_buckets(parakeet_pool* pool) {
  if (!pool) return 0;
  int any = 0;
  for (int b = 0; b < PARAKEET_NUM_BUCKETS; ++b) {
    if (pool->buckets[b].count > 0) {
      any = 1;
      break;
    }
  }
  if (!any) return 0;
  parakeet_pool_sync_streams(pool);
  int64_t freed = 0;
  for (int b = 0; b < PARAKEET_NUM_BUCKETS; ++b) {
    int64_t bcap = parakeet_bucket_cap(b);
    for (int i = 0; i < pool->buckets[b].count; ++i) {
      int idx = (pool->buckets[b].head + i) & (PARAKEET_BUCKET_CAP - 1);
      CUdeviceptr pfree = pool->buckets[b].ptrs[idx];
      if (pool->tma_slab_dptr) {
        uint64_t lo = (uint64_t)pfree;
        uint64_t hi = lo + (uint64_t)(bcap > 0 ? bcap : 1);
        for (int ti = 0; ti < PARAKEET_TMA_CACHE_CAP; ++ti) {
          if (pool->tma_cache[ti].valid && pool->tma_cache[ti].dptr >= lo && pool->tma_cache[ti].dptr < hi) {
            pool->tma_cache[ti].valid = 0;
          }
        }
      }
      g_drv.mem_free(pfree);
      freed += bcap;
    }
    pool->buckets[b].head = 0;
    pool->buckets[b].count = 0;
  }
  return freed;
}

static int parakeet_rt_has_live_arena(const parakeet_cu_rt* rt) {
  if (!rt || !rt->active) return 0;
  if (rt->gmode != 0) return 1;
  for (int k = 0; k < rt->n_used; ++k) {
    const parakeet_tbl_entry* e = &rt->tbl[rt->used_slots[k]];
    if (e->occupied == 1 && e->from_arena) return 1;
  }
  return 0;
}

static int64_t parakeet_pool_release_arena_and_ws(parakeet_pool* pool, int include_sk_ws) {
  if (!pool) return 0;
  int64_t freed = 0;
  if (pool->arena_dptr || (include_sk_ws && (pool->sk_ws_dptr || pool->tma_slab_dptr))) {
    parakeet_pool_sync_streams(pool);
    parakeet_pool_invalidate_graphs(pool);
  }
  if (pool->arena_dptr) {
    g_drv.mem_free(pool->arena_dptr);
    freed += pool->arena_cap;
    pool->arena_dptr = 0;
    pool->arena_cap = 0;
    memset(pool->tma_cache, 0, sizeof(pool->tma_cache));
    for (int i = 0; i < pool->n_arena_plans; ++i) {
      pool->arena_plans[i]->state = 0;
    }
  }
  if (include_sk_ws && pool->sk_ws_dptr) {
    g_drv.mem_free(pool->sk_ws_dptr);
    freed += pool->sk_ws_cap;
    pool->sk_ws_dptr = 0;
    pool->sk_ws_cap = 0;
  }
  if (include_sk_ws && pool->tma_slab_dptr) {
    g_drv.mem_free(pool->tma_slab_dptr);
    freed += (int64_t)(PARAKEET_TMA_CACHE_CAP * 128 + 128);
    pool->tma_slab_dptr = 0;
    pool->tma_slab_aligned = 0;
    memset(pool->tma_cache, 0, sizeof(pool->tma_cache));
  }
  return freed;
}

/* Push owner_ctx BEFORE querying capture status, syncing stream, and freeing work counter.
   Returns 1 if freed (or already 0), 0 if deferred because stream is capturing, -1 on error. */
static int parakeet_sync_and_free_work_ctr(
    CUdeviceptr dptr, CUcontext owner_ctx, CUstream stream,
    parakeet_pool* pool, int* synced_pool) {
  if (!dptr) return 1;
  if (!g_drv.mem_free) return -1;
  CUcontext cur_ctx = NULL;
  int pushed = 0;
  if (owner_ctx && g_drv.ctx_get_current && g_drv.ctx_push && g_drv.ctx_pop) {
    if (g_drv.ctx_get_current(&cur_ctx) != 0 || cur_ctx != owner_ctx) {
      if (g_drv.ctx_push(owner_ctx) != 0) return -1;
      pushed = 1;
    }
  }
  int res = 1;
  if (parakeet_stream_is_capturing(stream)) {
    res = 0;
  } else {
    if (g_drv.stream_sync) g_drv.stream_sync(stream);
    if (pool) {
      if (synced_pool && !(*synced_pool)) {
        parakeet_pool_sync_streams(pool);
        *synced_pool = 1;
      }
      parakeet_pool_invalidate_graphs(pool);
    }
    if (g_drv.mem_free(dptr) != 0) res = -1;
  }
  if (pushed) {
    CUcontext popped;
    g_drv.ctx_pop(&popped);
  }
  return res;
}

static int64_t parakeet_rt_release_work_counters(parakeet_cu_rt* rt, parakeet_pool* pool) {
  if (!rt || rt->n_work_ctrs <= 0 || !g_drv.mem_free) return 0;
  if (parakeet_rt_is_capturing(rt)) return 0;
  int64_t freed = 0;
  int synced_pool = 0;
  int out = 0;
  for (int i = 0; i < rt->n_work_ctrs; ++i) {
    CUdeviceptr dptr = rt->work_ctrs[i].dptr;
    CUcontext ctx = rt->work_ctrs[i].ctx;
    CUstream stream = rt->work_ctrs[i].stream;
    if (!dptr) continue;
    int rc = parakeet_sync_and_free_work_ctr(dptr, ctx, stream, pool, &synced_pool);
    if (rc == 0) {
      /* Preserve counters whose owning stream is actively capturing. */
      if (out != i) rt->work_ctrs[out] = rt->work_ctrs[i];
      out++;
    } else if (rc > 0) {
      freed += 256;
    }
  }
  for (int i = out; i < rt->n_work_ctrs; ++i) {
    rt->work_ctrs[i].dptr = 0;
    rt->work_ctrs[i].ctx = NULL;
    rt->work_ctrs[i].stream = NULL;
  }
  rt->n_work_ctrs = out;
  return freed;
}

static void parakeet_rt_release_stream_work_counter(parakeet_cu_rt* rt, CUstream stream, parakeet_pool* pool) {
  if (!rt || rt->n_work_ctrs <= 0) return;
  int out = 0;
  for (int i = 0; i < rt->n_work_ctrs; ++i) {
    if (rt->work_ctrs[i].stream == stream) {
      CUdeviceptr dptr = rt->work_ctrs[i].dptr;
      CUcontext ctx = rt->work_ctrs[i].ctx;
      if (dptr && g_drv.mem_free) {
        int rc = parakeet_sync_and_free_work_ctr(dptr, ctx, stream, pool, NULL);
        if (rc == 0) {
          if (out != i) rt->work_ctrs[out] = rt->work_ctrs[i];
          out++;
        }
      }
      continue;
    }
    if (out != i) rt->work_ctrs[out] = rt->work_ctrs[i];
    out++;
  }
  rt->n_work_ctrs = out;
}

static inline void parakeet_pool_record_origin(parakeet_pool* pool, CUdeviceptr dptr, uint64_t tag) {
  if (!pool || !dptr || !tag) return;
  uint32_t h = (uint32_t)(((uint64_t)dptr >> 8) ^ ((uint64_t)dptr >> 20)) & PARAKEET_ORIGIN_MASK;
  for (int probe = 0; probe < 8; ++probe) {
    uint32_t idx = (h + (uint32_t)probe) & PARAKEET_ORIGIN_MASK;
    if (pool->origin_dptr[idx] == dptr || pool->origin_dptr[idx] == 0) {
      pool->origin_dptr[idx] = dptr;
      pool->origin_tag[idx] = tag;
      return;
    }
  }
  pool->origin_dptr[h] = dptr;
  pool->origin_tag[h] = tag;
}

static inline uint64_t parakeet_pool_lookup_origin(const parakeet_pool* pool, CUdeviceptr dptr) {
  if (!pool || !dptr) return 0;
  uint32_t h = (uint32_t)(((uint64_t)dptr >> 8) ^ ((uint64_t)dptr >> 20)) & PARAKEET_ORIGIN_MASK;
  for (int probe = 0; probe < 8; ++probe) {
    uint32_t idx = (h + (uint32_t)probe) & PARAKEET_ORIGIN_MASK;
    if (pool->origin_dptr[idx] == dptr) return pool->origin_tag[idx];
    if (pool->origin_dptr[idx] == 0) return 0;
  }
  return 0;
}

static CUdeviceptr parakeet_pool_alloc(parakeet_cu_rt* rt, int64_t nbytes, int64_t* out_cap, uint64_t want_tag) {
  if (rt->exact_alloc) {
    int64_t req = nbytes > 0 ? nbytes : 16;
    CUdeviceptr dptr = 0;
    if (g_drv.mem_alloc(&dptr, (size_t)req) != 0) {
      if (rt->pool) {
        int64_t reclaimed = parakeet_pool_drain_buckets(rt->pool);
        if (!parakeet_rt_has_live_arena(rt)) {
          reclaimed += parakeet_pool_release_arena_and_ws(rt->pool, 1);
        }
        if (reclaimed > 0) {
          rt->pool->evicted_bytes_total += reclaimed;
          rt->pool->eviction_count++;
          if (g_drv.mem_alloc(&dptr, (size_t)req) == 0) {
            *out_cap = -req;
            return dptr;
          }
        }
      }
      return 0;
    }
    *out_cap = -req;
    return dptr;
  }
  int64_t cap = nbytes;
  int b = parakeet_bucket_idx(nbytes, &cap);
  if (rt->pool && b >= 0 && rt->pool->buckets[b].count > 0) {
    *out_cap = cap;
    parakeet_bucket* bk = &rt->pool->buckets[b];
    if (want_tag) {
      int untagged_i = -1;
      for (int i = 0; i < bk->count; ++i) {
        int idx = (bk->head + i) & (PARAKEET_BUCKET_CAP - 1);
        if (bk->tags[idx] == want_tag) {
          CUdeviceptr dptr = bk->ptrs[idx];
          if (i == 0) {
            bk->head = (bk->head + 1) & (PARAKEET_BUCKET_CAP - 1);
          } else {
            int last = (bk->head + bk->count - 1) & (PARAKEET_BUCKET_CAP - 1);
            bk->ptrs[idx] = bk->ptrs[last];
            bk->tags[idx] = bk->tags[last];
          }
          bk->count--;
          return dptr;
        }
        if (untagged_i < 0 && bk->tags[idx] == 0) {
          untagged_i = i;
        }
      }
      if (untagged_i >= 0) {
        int idx = (bk->head + untagged_i) & (PARAKEET_BUCKET_CAP - 1);
        CUdeviceptr dptr = bk->ptrs[idx];
        if (untagged_i == 0) {
          bk->head = (bk->head + 1) & (PARAKEET_BUCKET_CAP - 1);
        } else {
          int last = (bk->head + bk->count - 1) & (PARAKEET_BUCKET_CAP - 1);
          bk->ptrs[idx] = bk->ptrs[last];
          bk->tags[idx] = bk->tags[last];
        }
        bk->count--;
        parakeet_pool_record_origin(rt->pool, dptr, want_tag);
        return dptr;
      }
      /* Avoid stealing another live allocation site's period-2 slot while bucket has room. */
      if (bk->count < (PARAKEET_BUCKET_CAP / 2)) {
        CUdeviceptr fresh_dptr = 0;
        if (g_drv.mem_alloc(&fresh_dptr, (size_t)cap) == 0) {
          parakeet_pool_record_origin(rt->pool, fresh_dptr, want_tag);
          return fresh_dptr;
        }
      }
    }
    CUdeviceptr dptr = bk->ptrs[bk->head];
    bk->head = (bk->head + 1) & (PARAKEET_BUCKET_CAP - 1);
    bk->count--;
    if (want_tag) parakeet_pool_record_origin(rt->pool, dptr, want_tag);
    return dptr;
  }
  if (b < 0) cap = nbytes;
  CUdeviceptr dptr = 0;
  if (g_drv.mem_alloc(&dptr, (size_t)cap) != 0) {
    if (rt->pool) {
      int64_t reclaimed = parakeet_pool_drain_buckets(rt->pool);
      if (!parakeet_rt_has_live_arena(rt)) {
        reclaimed += parakeet_pool_release_arena_and_ws(rt->pool, 1);
      }
      if (reclaimed > 0) {
        rt->pool->evicted_bytes_total += reclaimed;
        rt->pool->eviction_count++;
        if (g_drv.mem_alloc(&dptr, (size_t)cap) == 0) {
          *out_cap = cap;
          if (want_tag) parakeet_pool_record_origin(rt->pool, dptr, want_tag);
          return dptr;
        }
      }
    }
    return 0;
  }
  *out_cap = cap;
  if (want_tag && rt->pool) parakeet_pool_record_origin(rt->pool, dptr, want_tag);
  return dptr;
}

static void parakeet_pool_invalidate_tma_range(parakeet_pool* pool, CUdeviceptr base, int64_t nbytes) {
  if (!pool || !base || !pool->tma_slab_dptr) return;
  uint64_t lo = (uint64_t)base;
  uint64_t hi = (nbytes > 0) ? (lo + (uint64_t)nbytes) : (lo + 1u);
  for (int i = 0; i < PARAKEET_TMA_CACHE_CAP; ++i) {
    if (pool->tma_cache[i].valid && pool->tma_cache[i].dptr >= lo && pool->tma_cache[i].dptr < hi) {
      pool->tma_cache[i].valid = 0;
    }
  }
}

static void parakeet_pool_free(parakeet_pool* pool, CUdeviceptr dptr, int64_t cap) {
  if (!dptr) return;
  if (cap < 0) {
    if (pool) parakeet_pool_invalidate_tma_range(pool, dptr, -cap);
    if (pool && g_drv.stream_sync) {
      CUstream s = (t_rt.active && t_rt.compute_stream) ? t_rt.compute_stream : pool->stream;
      g_drv.stream_sync(s);
    }
    g_drv.mem_free(dptr);
    return;
  }
  int64_t want = cap;
  int b = parakeet_bucket_idx(cap, &want);
  if (pool && b >= 0 && want == cap && pool->buckets[b].count < PARAKEET_BUCKET_CAP) {
    parakeet_bucket* bk = &pool->buckets[b];
    int tail = (bk->head + bk->count) & (PARAKEET_BUCKET_CAP - 1);
    bk->ptrs[tail] = dptr;
    bk->tags[tail] = parakeet_pool_lookup_origin(pool, dptr);
    bk->count++;
    return;
  }
  if (pool) parakeet_pool_invalidate_tma_range(pool, dptr, cap > 0 ? cap : 1);
  g_drv.mem_free(dptr);
}

static parakeet_arena_plan* parakeet_pool_get_arena_plan(parakeet_pool* pool, uint64_t key) {
  if (!pool || !key) return NULL;
  for (int i = 0; i < pool->n_arena_plans; ++i) {
    if (pool->arena_plans[i]->key == key) return pool->arena_plans[i];
  }
  parakeet_arena_plan* p = calloc(1, sizeof(parakeet_arena_plan));
  if (!p) return NULL;
  p->key = key;
  for (int s = 0; s < PARAKEET_MAX_SLOTS; ++s) p->slot_off[s] = -1;
  if (pool->n_arena_plans < PARAKEET_MAX_PLANS) {
    pool->arena_plans[pool->n_arena_plans++] = p;
  } else {
    free(pool->arena_plans[0]);
    memmove(&pool->arena_plans[0], &pool->arena_plans[1], (PARAKEET_MAX_PLANS - 1) * sizeof(parakeet_arena_plan*));
    pool->arena_plans[PARAKEET_MAX_PLANS - 1] = p;
  }
  return p;
}

static parakeet_gplan* parakeet_pool_get_gplan(parakeet_pool* pool, uint64_t key, uint64_t pin_hash) {
  if (!pool || !key) return NULL;
  parakeet_gplan* primary = NULL;
  int same_key = 0;
  for (int i = 0; i < pool->n_gplans; ++i) {
    parakeet_gplan* gp = pool->gplans[i];
    if (gp->key == key) {
      if (gp->pin_hash == pin_hash) return gp;
      if (!primary) primary = gp;
      same_key++;
    }
  }
  if (primary != NULL) {
    int repeated = 0;
    for (int i = 0; i < 4; ++i) {
      if (primary->seen_miss_hashes[i] == pin_hash) {
        repeated = 1;
        break;
      }
    }
    if (!repeated || same_key >= 4 || primary->ready != 2) {
      if (!repeated) {
        primary->seen_miss_hashes[primary->seen_miss_pos & 3] = pin_hash;
        primary->seen_miss_pos = (primary->seen_miss_pos + 1) & 3;
      }
      return primary;
    }
  }
  parakeet_gplan* gp = calloc(1, sizeof(parakeet_gplan));
  if (!gp) return NULL;
  gp->key = key;
  gp->pin_hash = pin_hash;
  if (pool->n_gplans < PARAKEET_MAX_PLANS) {
    pool->gplans[pool->n_gplans++] = gp;
  } else {
    parakeet_gplan_clear_cuda(pool->gplans[0]);
    free(pool->gplans[0]);
    memmove(&pool->gplans[0], &pool->gplans[1], (PARAKEET_MAX_PLANS - 1) * sizeof(parakeet_gplan*));
    pool->gplans[PARAKEET_MAX_PLANS - 1] = gp;
  }
  return gp;
}

static inline void parakeet_cu_resolve_gplan(parakeet_cu_rt* rt) {
  if (rt->gplan_resolved) return;
  rt->gplan_resolved = 1;
  if (rt->pool && rt->call_key && rt->graph_enabled && g_drv.has_graphs &&
      rt->arena_plan && rt->arena_plan->state == 1) {
    int32_t ps = rt->arena_plan->graph_probe_state;
    if ((ps == 2 || ps == 4) && parakeet_cu_graph_auto_enabled()) return;
    rt->gplan = parakeet_pool_get_gplan(rt->pool, rt->call_key, rt->pin_dptr_hash);
    if (rt->gplan) {
      if (rt->gplan->ready == 0) {
        rt->gplan->ready = 1;
        rt->gmode = 1;
      } else if (rt->gplan->ready == 2) {
        rt->gmode = 2;
      }
    }
  }
}

static int parakeet_pool_ensure_arena(parakeet_pool* pool, int64_t need_bytes) {
  if (!pool || need_bytes <= 0) return 1;
  if (need_bytes <= pool->arena_cap && pool->arena_dptr) return 1;
  int64_t alloc_bytes = (need_bytes + 65535LL) & ~65535LL;
  CUdeviceptr nd = 0;
  if (g_drv.mem_alloc(&nd, (size_t)alloc_bytes) != 0) {
    parakeet_pool_drain_buckets(pool);
    if (pool->arena_dptr) {
      parakeet_pool_sync_streams(pool);
      parakeet_pool_invalidate_tma_range(pool, pool->arena_dptr, pool->arena_cap);
      g_drv.mem_free(pool->arena_dptr);
      pool->arena_dptr = 0;
      pool->arena_cap = 0;
      parakeet_pool_invalidate_graphs(pool);
    }
    if (g_drv.mem_alloc(&nd, (size_t)alloc_bytes) != 0) {
      for (int i = 0; i < pool->n_arena_plans; ++i) pool->arena_plans[i]->state = 0;
      return 0;
    }
  }
  if (pool->arena_dptr) {
    parakeet_pool_sync_streams(pool);
    parakeet_pool_invalidate_tma_range(pool, pool->arena_dptr, pool->arena_cap);
    g_drv.mem_free(pool->arena_dptr);
    parakeet_pool_invalidate_graphs(pool);
  }
  pool->arena_dptr = nd;
  pool->arena_cap = alloc_bytes;
  return 1;
}

static int parakeet_pool_ensure_sk_ws(parakeet_pool* pool, int64_t need_bytes) {
  if (!pool || need_bytes <= 0) return 0;
  if (need_bytes <= pool->sk_ws_cap && pool->sk_ws_dptr) return 1;
  int64_t alloc_bytes = (need_bytes + 65535LL) & ~65535LL;
  CUdeviceptr nd = 0;
  if (g_drv.mem_alloc(&nd, (size_t)alloc_bytes) != 0) {
    parakeet_pool_drain_buckets(pool);
    if (pool->sk_ws_dptr) {
      parakeet_pool_sync_streams(pool);
      g_drv.mem_free(pool->sk_ws_dptr);
      pool->sk_ws_dptr = 0;
      pool->sk_ws_cap = 0;
      parakeet_pool_invalidate_graphs(pool);
    }
    if (g_drv.mem_alloc(&nd, (size_t)alloc_bytes) != 0) return 0;
  }
  if (pool->sk_ws_dptr) {
    parakeet_pool_sync_streams(pool);
    g_drv.mem_free(pool->sk_ws_dptr);
    parakeet_pool_invalidate_graphs(pool);
  }
  pool->sk_ws_dptr = nd;
  pool->sk_ws_cap = alloc_bytes;
  return 1;
}

static CUdeviceptr parakeet_pool_lookup_tma_dptr(
    parakeet_pool* pool,
    uint64_t dptr, uint64_t dim0, uint64_t dim1, uint64_t stride_bytes,
    int32_t dtype_enum, int32_t swizzle_enum,
    uint32_t box0, uint32_t box1, uint32_t elem_stride0, uint32_t elem_stride1) {
  if (!pool || !pool->tma_slab_dptr) return 0;
  for (int i = 0; i < PARAKEET_TMA_CACHE_CAP; ++i) {
    parakeet_tma_cache_entry* e = &pool->tma_cache[i];
    if (e->valid &&
        e->dptr == dptr && e->dim0 == dim0 && e->dim1 == dim1 &&
        e->stride_bytes == stride_bytes && e->dtype_enum == dtype_enum &&
        e->swizzle_enum == swizzle_enum && e->box0 == box0 && e->box1 == box1 &&
        e->elem_stride0 == elem_stride0 && e->elem_stride1 == elem_stride1) {
      e->last_used = ++pool->tma_lru_clock;
      return pool->tma_slab_aligned + (CUdeviceptr)((uint64_t)i * 128u);
    }
  }
  return 0;
}

static CUdeviceptr parakeet_pool_get_tma_dptr(
    parakeet_pool* pool, CUstream stream,
    uint64_t dptr, uint64_t dim0, uint64_t dim1, uint64_t stride_bytes,
    int32_t dtype_enum, int32_t elem_bytes, int32_t swizzle_enum,
    uint32_t box0, uint32_t box1, uint32_t elem_stride0, uint32_t elem_stride1,
    int allow_evict, int* out_need_evict) {
  if (out_need_evict) *out_need_evict = 0;
  if (!pool || !g_drv.tensor_map_encode_tiled || !g_drv.mem_alloc || !g_drv.htod_async) return 0;
  if (!dptr || (dptr & 15u) != 0u) return 0;
  if (dim0 < 1u || dim1 < 1u || dim0 > (UINT64_C(1) << 32) || dim1 > (UINT64_C(1) << 32)) return 0;
  if (stride_bytes < 16u || (stride_bytes & 15u) != 0u || stride_bytes >= (UINT64_C(1) << 40)) return 0;
  if (box0 < 1u || box0 > 256u || box1 < 1u || box1 > 256u) return 0;
  if (elem_bytes <= 0) return 0;
  uint64_t box_bytes = (uint64_t)box0 * (uint64_t)elem_bytes;
  if (box_bytes < 16u || (box_bytes & 15u) != 0u) return 0;
  if (swizzle_enum == 1 && box_bytes > 32u) return 0;
  if (swizzle_enum == 2 && box_bytes > 64u) return 0;
  if ((swizzle_enum == 3 || swizzle_enum == 4) && box_bytes > 128u) return 0;
  if (elem_stride0 < 1u || elem_stride0 > 8u || elem_stride1 < 1u || elem_stride1 > 8u) return 0;

  if (!pool->tma_slab_dptr) {
    CUdeviceptr slab = 0;
    if (g_drv.mem_alloc(&slab, (size_t)(PARAKEET_TMA_CACHE_CAP * 128 + 128)) != 0 || !slab) return 0;
    pool->tma_slab_dptr = slab;
    pool->tma_slab_aligned = (CUdeviceptr)(((uint64_t)slab + 127u) & ~UINT64_C(127));
    memset(pool->tma_cache, 0, sizeof(pool->tma_cache));
    pool->tma_lru_clock = 0;
  }

  int fresh_slot = -1;
  int reused_slot = -1;
  int lru_slot = 0;
  uint64_t lru_time = UINT64_MAX;
  for (int i = 0; i < PARAKEET_TMA_CACHE_CAP; ++i) {
    parakeet_tma_cache_entry* e = &pool->tma_cache[i];
    if (e->valid) {
      if (e->dptr == dptr && e->dim0 == dim0 && e->dim1 == dim1 &&
          e->stride_bytes == stride_bytes && e->dtype_enum == dtype_enum &&
          e->swizzle_enum == swizzle_enum && e->box0 == box0 && e->box1 == box1 &&
          e->elem_stride0 == elem_stride0 && e->elem_stride1 == elem_stride1) {
        e->last_used = ++pool->tma_lru_clock;
        return pool->tma_slab_aligned + (CUdeviceptr)((uint64_t)i * 128u);
      }
      if (e->last_used < lru_time) {
        lru_time = e->last_used;
        lru_slot = i;
      }
    } else if (!e->was_used && fresh_slot < 0) {
      fresh_slot = i;
    } else if (reused_slot < 0) {
      reused_slot = i;
    }
  }

  int slot = fresh_slot;
  if (slot < 0) {
    if (!allow_evict) {
      if (out_need_evict) *out_need_evict = 1;
      return 0;
    }
    /* Sync all pool streams and invalidate graphs before overwriting any previously-written or evicted TMA slot. */
    parakeet_pool_sync_streams(pool);
    parakeet_pool_invalidate_graphs(pool);
    slot = (reused_slot >= 0) ? reused_slot : lru_slot;
  }

  uint8_t raw_tmap[256];
  memset(raw_tmap, 0, sizeof(raw_tmap));
  void* aligned_tmap = (void*)(((uintptr_t)raw_tmap + 127u) & ~(uintptr_t)127u);
  uint64_t gdim[2] = { dim0, dim1 };
  uint64_t gstr[1] = { stride_bytes };
  uint32_t bdim[2] = { box0, box1 };
  uint32_t estr[2] = { elem_stride0, elem_stride1 };
  CUresult erc = g_drv.tensor_map_encode_tiled(
      aligned_tmap,
      (int)dtype_enum,
      2u,
      (void*)(uintptr_t)dptr,
      gdim,
      gstr,
      bdim,
      estr,
      0, /* CU_TENSOR_MAP_INTERLEAVE_NONE */
      (int)swizzle_enum,
      2, /* CU_TENSOR_MAP_L2_PROMOTION_L2_128B */
      0  /* CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE */);
  if (erc != 0) return 0;

  CUdeviceptr slot_dptr = pool->tma_slab_aligned + (CUdeviceptr)((uint64_t)slot * 128u);
  if (g_drv.htod_async(slot_dptr, aligned_tmap, 128u, stream) != 0) return 0;

  parakeet_tma_cache_entry* dst = &pool->tma_cache[slot];
  dst->dptr = dptr;
  dst->dim0 = dim0;
  dst->dim1 = dim1;
  dst->stride_bytes = stride_bytes;
  dst->dtype_enum = dtype_enum;
  dst->swizzle_enum = swizzle_enum;
  dst->box0 = box0;
  dst->box1 = box1;
  dst->elem_stride0 = elem_stride0;
  dst->elem_stride1 = elem_stride1;
  dst->last_used = ++pool->tma_lru_clock;
  dst->valid = 1;
  dst->was_used = 1;
  return slot_dptr;
}

static int parakeet_cu_dag_enabled(void) {
  const char* env = getenv("PARAKEET_CUDA_GRAPH_DAG");
  if (!env || !env[0]) return 1;
  return !(env[0] == '0' || env[0] == 'n' || env[0] == 'N' || env[0] == 'f' || env[0] == 'F');
}

static int parakeet_ranges_overlap(uint64_t a, int64_t sa, uint64_t b, int64_t sb) {
  if (sa <= 0 || sb <= 0) return a == b;
  uint64_t ua = a, ub = b;
  uint64_t ea = ua + (uint64_t)sa;
  uint64_t eb = ub + (uint64_t)sb;
  return (ua < eb && ub < ea) ? 1 : 0;
}

static parakeet_step1_dag* parakeet_pool_get_s1_dag(parakeet_pool* pool) {
  if (!pool) return NULL;
  if (!pool->s1_dag) {
    pool->s1_dag = (parakeet_step1_dag*)calloc(1, sizeof(parakeet_step1_dag));
  }
  return pool->s1_dag;
}

static void parakeet_s1_dag_reset(parakeet_step1_dag* d) {
  if (!d) return;
  d->enabled = 0;
  d->overflow = 0;
  d->n_ops = 0;
  d->last_barrier = 0;
  d->n_refs = 0;
}

static void parakeet_s1_dag_advance_empty(parakeet_step1_dag* d, int32_t target_op) {
  while (d->n_ops < target_op && d->n_ops < PARAKEET_DAG_MAX_OPS) {
    int32_t k = d->n_ops++;
    memset(d->op_anc[k], 0, sizeof(d->op_anc[k]));
    d->op_ref_off[k] = d->n_refs;
    d->op_ref_cnt[k] = 0;
    d->op_has_errors[k] = 0;
    d->op_flag_ptr[k] = 0;
  }
}

static void parakeet_s1_dag_barrier(parakeet_cu_rt* rt) {
  parakeet_step1_dag* d = rt->s1_dag;
  if (!d || !d->enabled || d->overflow) return;
  if (rt->op_idx > PARAKEET_DAG_MAX_OPS) {
    d->overflow = 1;
    return;
  }
  if (rt->op_idx > d->n_ops) parakeet_s1_dag_advance_empty(d, rt->op_idx);
  d->last_barrier = d->n_ops;
}

static void parakeet_s1_dag_record_op(
    parakeet_cu_rt* rt, int32_t op, int is_barrier, int has_errors, CUdeviceptr flag_ptr,
    const parakeet_s1_ref* refs, int32_t n_refs) {
  parakeet_step1_dag* d = rt->s1_dag;
  if (!d || !d->enabled || d->overflow) return;
  if (op < 0 || op >= PARAKEET_DAG_MAX_OPS) {
    d->overflow = 1;
    return;
  }
  parakeet_s1_dag_advance_empty(d, op);
  if (d->n_ops != op) {
    d->overflow = 1;
    return;
  }
  if (n_refs > 0) {
    if (d->n_refs + n_refs > d->cap_refs) {
      int32_t ncap = d->cap_refs ? d->cap_refs * 2 : 256;
      while (ncap < d->n_refs + n_refs) ncap *= 2;
      parakeet_s1_ref* nr = (parakeet_s1_ref*)realloc(d->refs, (size_t)ncap * sizeof(parakeet_s1_ref));
      if (!nr) {
        d->overflow = 1;
        return;
      }
      d->refs = nr;
      d->cap_refs = ncap;
    }
    memcpy(d->refs + d->n_refs, refs, (size_t)n_refs * sizeof(parakeet_s1_ref));
  }
  int32_t cur_off = d->n_refs;
  d->n_refs += n_refs;
  d->op_ref_off[op] = cur_off;
  d->op_ref_cnt[op] = n_refs;
  d->op_has_errors[op] = (uint8_t)(has_errors ? 1 : 0);
  d->op_flag_ptr[op] = flag_ptr;
  memset(d->op_anc[op], 0, sizeof(d->op_anc[op]));
  d->n_ops = op + 1;

  if (is_barrier) {
    for (int32_t b = 0; b < op; ++b) {
      d->op_anc[op][b >> 6] |= (UINT64_C(1) << (b & 63));
    }
    return;
  }

  int32_t lb = d->last_barrier;
  if (lb > op) lb = op;
  for (int32_t b = 0; b < lb; ++b) {
    d->op_anc[op][b >> 6] |= (UINT64_C(1) << (b & 63));
  }

  const parakeet_s1_ref* cur_refs = d->refs + cur_off;
  for (int32_t j = op - 1; j >= lb; --j) {
    if (d->op_anc[op][j >> 6] & (UINT64_C(1) << (j & 63))) {
      continue; /* j and all its ancestors are already recorded in op_anc[op] */
    }
    int conflict = 0;
    if (has_errors && d->op_has_errors[j] && flag_ptr != 0 && flag_ptr == d->op_flag_ptr[j]) {
      conflict = 1;
    }
    if (!conflict) {
      const parakeet_s1_ref* prev_refs = d->refs + d->op_ref_off[j];
      int32_t prev_cnt = d->op_ref_cnt[j];
      for (int32_t a = 0; a < n_refs && !conflict; ++a) {
        const parakeet_s1_ref* ra = &cur_refs[a];
        for (int32_t b = 0; b < prev_cnt; ++b) {
          const parakeet_s1_ref* rb = &prev_refs[b];
          if (!ra->written && !rb->written) continue; /* RAR: concurrent reads are safe */
          if (ra->pinned != rb->pinned) continue;
          if (ra->pinned) {
            if (parakeet_ranges_overlap(ra->key, ra->size, rb->key, rb->size)) {
              conflict = 1;
              break;
            }
          } else if (ra->key == rb->key) {
            conflict = 1;
            break;
          }
        }
      }
    }
    if (conflict) {
      d->op_anc[op][j >> 6] |= (UINT64_C(1) << (j & 63));
      for (int w = 0; w < PARAKEET_ANC_WORDS; ++w) {
        d->op_anc[op][w] |= d->op_anc[j][w];
      }
    }
  }
}

/* Greedy first-fit interval coloring (256-byte aligned) over recorded slot lifetimes.
   When DAG concurrency is enabled (s1_dag active and <= 512 ops), two slots may share
   an arena offset ONLY if host liveness is disjoint AND every op that touched the
   earlier slot is a transitive DAG ancestor of the later slot's first-use op. */
static void parakeet_arena_pack_plan(parakeet_pool* pool, parakeet_arena_plan* p, int32_t max_op, const parakeet_step1_dag* s1_dag) {
  int32_t active[PARAKEET_MAX_SLOTS];
  int32_t n_act = 0;
  for (int32_t s = 0; s < p->n_slots; ++s) {
    if (!p->slot_seen[s] || p->slot_nbytes[s] <= 0) {
      p->slot_off[s] = -1;
      continue;
    }
    if (!p->slot_forgotten[s]) p->last_use[s] = max_op + 1;
    p->slot_off[s] = -1;
    active[n_act++] = s;
  }
  if (n_act == 0) {
    p->total_bytes = 0;
    p->state = 1;
    return;
  }
  /* Insertion sort active slots by (first_use asc, slot_nbytes desc) */
  for (int32_t i = 1; i < n_act; ++i) {
    int32_t key = active[i];
    int32_t j = i - 1;
    while (j >= 0) {
      int32_t aj = active[j];
      if (p->first_use[aj] > p->first_use[key] ||
          (p->first_use[aj] == p->first_use[key] && p->slot_nbytes[aj] < p->slot_nbytes[key])) {
        active[j + 1] = aj;
        j--;
      } else {
        break;
      }
    }
    active[j + 1] = key;
  }

  int use_dag_pack = (s1_dag && s1_dag->enabled && !s1_dag->overflow && max_op <= PARAKEET_DAG_MAX_OPS) ? 1 : 0;
  int64_t total = 0;
  int64_t occ_lo[PARAKEET_MAX_SLOTS];
  int64_t occ_hi[PARAKEET_MAX_SLOTS];
  for (int32_t idx = 0; idx < n_act; ++idx) {
    int32_t s = active[idx];
    int64_t sz = (p->slot_nbytes[s] + 255LL) & ~255LL;
    int32_t n_occ = 0;
    int32_t f_op = p->first_use[s] - 1;
    for (int32_t prev = 0; prev < idx; ++prev) {
      int32_t ps = active[prev];
      if (p->slot_off[ps] < 0) continue;
      int conflict = (p->first_use[ps] <= p->last_use[s] && p->first_use[s] <= p->last_use[ps]) ? 1 : 0;
      if (!conflict && use_dag_pack) {
        if (f_op < 0 || f_op >= s1_dag->n_ops || f_op >= PARAKEET_DAG_MAX_OPS) {
          conflict = 1;
        } else {
          for (int w = 0; w < PARAKEET_ANC_WORDS; ++w) {
            if ((s1_dag->slot_uses[ps][w] & ~s1_dag->op_anc[f_op][w]) != 0) {
              conflict = 1;
              break;
            }
          }
        }
      }
      if (conflict) {
        int64_t lo = p->slot_off[ps];
        int64_t hi = lo + ((p->slot_nbytes[ps] + 255LL) & ~255LL);
        /* Keep occ sorted by lo */
        int32_t k = n_occ++;
        while (k > 0 && occ_lo[k - 1] > lo) {
          occ_lo[k] = occ_lo[k - 1];
          occ_hi[k] = occ_hi[k - 1];
          k--;
        }
        occ_lo[k] = lo;
        occ_hi[k] = hi;
      }
    }
    int64_t cand = 0;
    for (int32_t k = 0; k < n_occ; ++k) {
      if (cand + sz <= occ_lo[k]) break;
      if (occ_hi[k] > cand) cand = occ_hi[k];
    }
    p->slot_off[s] = cand;
    if (cand + sz > total) total = cand + sz;
  }
  p->total_bytes = total;
  if (parakeet_pool_ensure_arena(pool, total)) {
    p->state = 1;
  }
}

static inline void parakeet_sync_and_dtoh(parakeet_cu_rt* rt, void* dst, CUdeviceptr src, size_t nbytes) {
  if (g_drv.stream_sync) g_drv.stream_sync(parakeet_active_stream(rt));
  g_drv.dtoh(dst, src, nbytes);
}

static parakeet_tbl_entry* parakeet_tbl_find(parakeet_cu_rt* rt, uint64_t addr, int64_t nbytes) {
  uint32_t h = parakeet_hash_u64(addr);
  for (int probe = 0; probe < PARAKEET_TBL_CAP; ++probe) {
    parakeet_tbl_entry* e = &rt->tbl[(h + (uint32_t)probe) & PARAKEET_TBL_MASK];
    if (e->occupied == 0) return NULL;
    if (e->occupied == 1 && e->host_addr == addr && e->nbytes == nbytes) return e;
  }
  return NULL;
}

static parakeet_tbl_entry* parakeet_tbl_find_unpinned(parakeet_cu_rt* rt, uint64_t addr) {
  uint32_t h = parakeet_hash_u64(addr);
  for (int probe = 0; probe < PARAKEET_TBL_CAP; ++probe) {
    parakeet_tbl_entry* e = &rt->tbl[(h + (uint32_t)probe) & PARAKEET_TBL_MASK];
    if (e->occupied == 0) return NULL;
    if (e->occupied == 1 && !e->pinned && e->host_addr == addr) return e;
  }
  return NULL;
}

static parakeet_tbl_entry* parakeet_tbl_insert(parakeet_cu_rt* rt, uint64_t addr, int64_t nbytes) {
  if (rt->n_used >= PARAKEET_TBL_CAP / 2) return NULL;
  uint32_t h = parakeet_hash_u64(addr);
  int first_tomb = -1;
  for (int probe = 0; probe < PARAKEET_TBL_CAP; ++probe) {
    uint32_t idx = (h + (uint32_t)probe) & PARAKEET_TBL_MASK;
    parakeet_tbl_entry* e = &rt->tbl[idx];
    if (e->occupied == 0) {
      uint32_t slot = (first_tomb >= 0) ? (uint32_t)first_tomb : idx;
      e = &rt->tbl[slot];
      if (e->occupied == 0) rt->used_slots[rt->n_used++] = (int32_t)slot;
      e->occupied = 1;
      e->host_addr = addr;
      e->nbytes = nbytes;
      e->from_arena = 0;
      return e;
    }
    if (e->occupied == 2 && first_tomb < 0) first_tomb = (int)idx;
    if (e->occupied == 1 && e->host_addr == addr && e->nbytes == nbytes) return e;
  }
  return NULL;
}

static int parakeet_tbl_has_overlap(parakeet_cu_rt* rt, uint64_t addr, int64_t nbytes) {
  uint64_t end = addr + (uint64_t)nbytes;
  for (int k = 0; k < rt->n_used; ++k) {
    parakeet_tbl_entry* e = &rt->tbl[rt->used_slots[k]];
    if (e->occupied == 1 && !e->invalidated && e->host_addr < PARAKEET_SYNTH_BASE) {
      if (e->host_addr < end && addr < e->host_addr + (uint64_t)e->nbytes) return 1;
    }
  }
  return 0;
}

static int parakeet_tbl_dptr_overlaps_live(parakeet_cu_rt* rt, CUdeviceptr dptr, int64_t nbytes) {
  if (nbytes <= 0 || !dptr) return 0;
  uint64_t addr = (uint64_t)dptr;
  uint64_t end = addr + (uint64_t)nbytes;
  for (int k = 0; k < rt->n_used; ++k) {
    parakeet_tbl_entry* e = &rt->tbl[rt->used_slots[k]];
    if (e->occupied == 1 && !e->invalidated && e->dptr && e->nbytes > 0) {
      uint64_t ea = (uint64_t)e->dptr;
      if (ea < end && addr < ea + (uint64_t)e->nbytes) return 1;
    }
  }
  return 0;
}

/* ---- CUDA Graph segment helpers ----------------------------------------- */

static void parakeet_cu_replay_nodes_eager(parakeet_cu_rt* rt, parakeet_gseg* seg, int32_t n_prefix) {
  if (!seg || n_prefix <= 0) return;
  if (n_prefix > seg->n_nodes) n_prefix = seg->n_nodes;
  CUstream s = parakeet_active_stream(rt);
  for (int32_t i = 0; i < n_prefix; ++i) {
    parakeet_gnode* gn = &seg->nodes[i];
    if (gn->kind == 1) {
      g_drv.memset_async(gn->last_memset_dst, 0, gn->last_memset_bytes, s);
      continue;
    }
    if (gn->kind == 2 && gn->lt_rec) {
      parakeet_lt_node_rec* lr = gn->lt_rec;
      for (int c = 0; c < lr->n_calls; ++c) {
        const parakeet_lt_call* lc = &lr->calls[c];
        parakeet_lt_gemm_cb(lr->lt, s, (void*)(uintptr_t)rt->pool->lt_workspace, PARAKEET_LT_WORKSPACE,
                            lc->m, lc->n, lc->k, lc->ta, lc->tb,
                            lc->a, lc->lda, lc->b, lc->ldb, lc->c, lc->ldc,
                            lc->storage, lc->batch, lc->sa, lc->sb, lc->sc, lc->bias, lc->res);
      }
      continue;
    }
    if (gn->kernel_idx < 0) {
      CUdeviceptr r0 = gn->last_dptrs[0];
      CUdeviceptr r1 = gn->last_dptrs[1];
      int64_t r_numel = gn->last_total;
      int64_t r_sk = gn->last_csize;
      void* rargs[4] = { &r0, &r1, &r_numel, &r_sk };
      g_drv.launch(gn->cu_fn, gn->grid_x, 1u, 1u, gn->block_x, 1u, 1u, 0u, s, rargs, NULL);
      continue;
    }
    if (!rt->descs || gn->kernel_idx >= rt->n_kernels) continue;
    const parakeet_cu_kdesc* kd = &rt->descs[gn->kernel_idx];
    void* kargs[5 + PARAKEET_MAX_SCALARS + PARAKEET_MAX_BUFS + PARAKEET_MAX_TMA_OPS];
    int64_t k_total = gn->last_total;
    int64_t k_csize = gn->last_csize;
    CUdeviceptr flag_ptr = gn->last_flag_ptr ? gn->last_flag_ptr : rt->flag_dptr;
    CUdeviceptr info_ptr = gn->last_info_ptr ? gn->last_info_ptr : rt->info_dptr;
    CUdeviceptr work_ctr_ptr = gn->last_aux_rw_dptr;
    CUdeviceptr dptrs[PARAKEET_MAX_BUFS];
    CUdeviceptr tma_dptrs[PARAKEET_MAX_TMA_OPS];
    int pos = 0;
    kargs[pos++] = &k_total;
    kargs[pos++] = &k_csize;
    int32_t soff = 0;
    for (int j = 0; j < kd->n_scalars; ++j) {
      int32_t ssz = kd->scalar_sizes[j] ? (int32_t)kd->scalar_sizes[j] : 8;
      kargs[pos++] = (void*)(gn->last_scalars + soff);
      soff += ssz;
    }
    kargs[pos++] = &flag_ptr;
    kargs[pos++] = &info_ptr;
    for (int b = 0; b < gn->n_bufs; ++b) {
      dptrs[b] = gn->last_dptrs[b];
      kargs[pos++] = &dptrs[b];
    }
    if (kd->has_work_counter || kd->persistent_mode == 2) {
      kargs[pos++] = &work_ctr_ptr;
    }
    for (int t = 0; t < gn->n_tma && t < PARAKEET_MAX_TMA_OPS; ++t) {
      tma_dptrs[t] = gn->last_tma_dptrs[t];
      kargs[pos++] = &tma_dptrs[t];
    }
    g_drv.launch(gn->cu_fn, gn->grid_x, 1u, 1u, gn->block_x, 1u, 1u, gn->shared_mem_bytes, s, kargs, NULL);
  }
}

static void parakeet_cu_abort_graph_at(parakeet_cu_rt* rt, int32_t site, int32_t rc) {
  if (rt->g_abort_site == 0) {
    rt->g_abort_site = site;
    rt->g_abort_rc = rc;
  }
  if (rt->gplan && rt->cur_seg_idx < PARAKEET_MAX_SEGS) {
    parakeet_gseg* seg = &rt->gplan->segs[rt->cur_seg_idx];
    if (rt->gmode == 1 && seg->dag_parallel_nodes > 0) {
      rt->graph_dag_parallel_nodes -= seg->dag_parallel_nodes;
      if (rt->graph_dag_parallel_nodes < 0) rt->graph_dag_parallel_nodes = 0;
    }
    int32_t n_pending = (rt->gmode == 1) ? seg->n_nodes : ((rt->gmode == 2) ? rt->cur_node_idx : 0);
    if (n_pending > 0) {
      parakeet_cu_replay_nodes_eager(rt, seg, n_pending);
    }
  }
  if (rt->gplan) {
    parakeet_gplan_clear_cuda(rt->gplan);
    rt->gplan->ready = -1;
  }
  rt->gmode = 0;
  rt->prev_node = NULL;
  rt->cur_node_idx = 0;
}
#define parakeet_cu_abort_graph(rt) parakeet_cu_abort_graph_at((rt), __LINE__, 0)

/* Return a per-thread, per-(ctx, stream) 256-byte device work counter.
   Never performs a lazy cuMemAlloc during active graph capture: aborts active
   Parakeet graph capture (marking gplan->ready=0 to retry on the next call)
   before allocating, and returns 0 during external stream capture so the
   kernel cleanly falls back to static persistent strided iteration. */
static CUdeviceptr parakeet_rt_ensure_work_counter(parakeet_cu_rt* rt) {
  if (!rt || !g_drv.mem_alloc) return 0;
  CUcontext cur_ctx = rt->cur_ctx;
  CUstream cur_stream = parakeet_active_stream(rt);
  for (int i = 0; i < rt->n_work_ctrs; ++i) {
    if (rt->work_ctrs[i].ctx == cur_ctx && rt->work_ctrs[i].stream == cur_stream && rt->work_ctrs[i].dptr) {
      return rt->work_ctrs[i].dptr;
    }
  }
  if (parakeet_stream_is_capturing(cur_stream)) {
    if (rt->gmode != 0) parakeet_cu_abort_graph(rt);
    return 0;
  }
  if (rt->gmode != 0) {
    parakeet_gplan* gp = rt->gplan;
    parakeet_cu_abort_graph(rt);
    if (gp) gp->ready = 0;
  }
  if (rt->n_work_ctrs >= PARAKEET_MAX_WORK_CTRS) {
    int evicted = 0;
    for (int ev = 0; ev < rt->n_work_ctrs; ++ev) {
      CUdeviceptr old_dptr = rt->work_ctrs[ev].dptr;
      CUcontext old_ctx = rt->work_ctrs[ev].ctx;
      CUstream old_stream = rt->work_ctrs[ev].stream;
      int rc = parakeet_sync_and_free_work_ctr(old_dptr, old_ctx, old_stream, rt->pool, NULL);
      if (rc == 0) continue; /* owning stream is currently capturing; skip to next slot */
      for (int i = ev + 1; i < rt->n_work_ctrs; ++i) rt->work_ctrs[i - 1] = rt->work_ctrs[i];
      rt->n_work_ctrs--;
      evicted = 1;
      break;
    }
    if (!evicted) return 0; /* all cached counter streams are actively capturing; use static fallback */
  }
  CUdeviceptr nd = 0;
  if (g_drv.mem_alloc(&nd, 256) != 0) {
    if (rt->pool) parakeet_pool_drain_buckets(rt->pool);
    if (g_drv.mem_alloc(&nd, 256) != 0) return 0;
  }
  parakeet_rt_register_cleanup(rt);
  rt->work_ctrs[rt->n_work_ctrs].ctx = cur_ctx;
  rt->work_ctrs[rt->n_work_ctrs].stream = cur_stream;
  rt->work_ctrs[rt->n_work_ctrs].dptr = nd;
  rt->n_work_ctrs++;
  return nd;
}

static parakeet_gnode* parakeet_gseg_push_node(parakeet_gseg* seg) {
  if (seg->n_nodes >= seg->cap_nodes) {
    int32_t ncap = seg->cap_nodes ? seg->cap_nodes * 2 : 64;
    parakeet_gnode* nn = (parakeet_gnode*)realloc(seg->nodes, (size_t)ncap * sizeof(parakeet_gnode));
    if (!nn) return NULL;
    seg->nodes = nn;
    seg->cap_nodes = ncap;
  }
  parakeet_gnode* gn = &seg->nodes[seg->n_nodes++];
  memset(gn, 0, sizeof(parakeet_gnode));
  return gn;
}

static int parakeet_cu_submit_pending_graph(parakeet_cu_rt* rt) {
  if (rt->gmode == 0 || !rt->gplan) return 0;
  if (rt->cur_seg_idx >= PARAKEET_MAX_SEGS) {
    parakeet_cu_abort_graph(rt);
    return -1;
  }
  parakeet_gseg* seg = &rt->gplan->segs[rt->cur_seg_idx];
  if (rt->gmode == 1) {
    if (seg->n_nodes == 0) return 0;
    CUresult rc = 0;
    if (g_drv.graph_inst_flags) {
      rc = g_drv.graph_inst_flags(&seg->exec, seg->graph, 0);
    } else if (g_drv.graph_inst_legacy) {
      rc = g_drv.graph_inst_legacy(&seg->exec, seg->graph, NULL, NULL, 0);
    } else {
      rc = -1;
    }
    if (rc != 0 || !seg->exec) {
      parakeet_cu_abort_graph(rt);
      return -1;
    }
    rc = g_drv.graph_launch(seg->exec, parakeet_active_stream(rt));
    if (rc != 0) {
      parakeet_cu_abort_graph(rt);
      return -1;
    }
    rt->graph_launches++;
    rt->cur_seg_idx++;
    rt->gplan->n_segs = rt->cur_seg_idx;
    rt->cur_node_idx = 0;
    rt->prev_node = NULL;
    return 0;
  }
  if (rt->gmode == 2) {
    if (rt->cur_node_idx == 0) return 0;
    if (rt->cur_seg_idx >= rt->gplan->n_segs || rt->cur_node_idx != seg->n_nodes || !seg->exec) {
      parakeet_cu_abort_graph(rt);
      return -1;
    }
    CUresult rc = g_drv.graph_launch(seg->exec, parakeet_active_stream(rt));
    if (rc != 0) {
      parakeet_cu_abort_graph(rt);
      return -1;
    }
    rt->graph_launches++;
    rt->graph_dag_parallel_nodes += seg->dag_parallel_nodes;
    rt->cur_seg_idx++;
    rt->cur_node_idx = 0;
    rt->prev_node = NULL;
    return 0;
  }
  return 0;
}

#define PARAKEET_STACK_DAG_DEPS 64

static int parakeet_cu_dep_push(
    CUgraphNode** deps_p, int32_t** idx_p, size_t* cap_p, size_t* n_p,
    CUgraphNode* stack_deps, int32_t* stack_idx, CUgraphNode node, int32_t j) {
  if (*n_p >= *cap_p) {
    size_t ncap = (*cap_p) * 2;
    CUgraphNode* nd = (*deps_p == stack_deps)
                          ? (CUgraphNode*)malloc(ncap * sizeof(CUgraphNode))
                          : (CUgraphNode*)realloc(*deps_p, ncap * sizeof(CUgraphNode));
    if (!nd) return 0;
    if (*deps_p == stack_deps) memcpy(nd, stack_deps, (*n_p) * sizeof(CUgraphNode));
    *deps_p = nd;
    int32_t* ni = (*idx_p == stack_idx)
                      ? (int32_t*)malloc(ncap * sizeof(int32_t))
                      : (int32_t*)realloc(*idx_p, ncap * sizeof(int32_t));
    if (!ni) return 0;
    if (*idx_p == stack_idx) memcpy(ni, stack_idx, (*n_p) * sizeof(int32_t));
    *idx_p = ni;
    *cap_p = ncap;
  }
  (*deps_p)[*n_p] = node;
  (*idx_p)[*n_p] = j;
  (*n_p)++;
  return 1;
}

static void parakeet_cu_record_ancestors(parakeet_gseg* seg, parakeet_gnode* gn, int32_t cur_idx, const int32_t* dep_idx, size_t n_deps) {
  if (cur_idx >= PARAKEET_ANC_WORDS * 64) {
    /* Nodes >= PARAKEET_ANC_WORDS * 64 always use the conservative full-frontier barrier
       (use_dag == 0), so they are strictly serialized after every prior node. */
    for (int w = 0; w < PARAKEET_ANC_WORDS; ++w) {
      gn->anc[w] = ~UINT64_C(0);
    }
    return;
  }
  memset(gn->anc, 0, sizeof(gn->anc));
  for (size_t k = 0; k < n_deps; ++k) {
    int32_t d = dep_idx[k];
    if (d >= 0 && d < PARAKEET_ANC_WORDS * 64) {
      gn->anc[d >> 6] |= (UINT64_C(1) << (d & 63));
      for (int w = 0; w < PARAKEET_ANC_WORDS; ++w) {
        gn->anc[w] |= seg->nodes[d].anc[w];
      }
    }
  }
  /* Mark segment as having concurrent DAG branches if any prior node is not an ancestor. */
  for (int32_t j = 0; j < cur_idx; ++j) {
    if (!(gn->anc[j >> 6] & (UINT64_C(1) << (j & 63)))) {
      seg->has_dag_parallel = 1;
      break;
    }
  }
}

/* During replay of a parallel DAG segment, verify no unordered earlier node now aliases a buffer here. */
static int parakeet_cu_replay_has_new_conflict(
    const parakeet_gseg* seg, int32_t cur_idx,
    const CUdeviceptr* dptrs, const int64_t* sizes, const uint8_t* written, int32_t n_bufs,
    int has_errors, CUdeviceptr flag_ptr, CUdeviceptr aux_rw_dptr) {
  if (!seg->has_dag_parallel || cur_idx <= 0 || cur_idx >= PARAKEET_ANC_WORDS * 64) return 0;
  const parakeet_gnode* cur = &seg->nodes[cur_idx];
  for (int32_t j = 0; j < cur_idx; ++j) {
    if (cur->anc[j >> 6] & (UINT64_C(1) << (j & 63))) {
      continue; /* j is guaranteed to precede cur_idx in the captured graph */
    }
    const parakeet_gnode* prev = &seg->nodes[j];
    if (has_errors && prev->has_errors && flag_ptr != 0 && flag_ptr == prev->last_flag_ptr) {
      return 1;
    }
    if (aux_rw_dptr != 0 && prev->last_aux_rw_dptr != 0 &&
        parakeet_ranges_overlap((uint64_t)aux_rw_dptr, 4, (uint64_t)prev->last_aux_rw_dptr, 4)) {
      return 1;
    }
    if (aux_rw_dptr != 0) {
      for (int b = 0; b < prev->n_bufs; ++b) {
        if (parakeet_ranges_overlap((uint64_t)aux_rw_dptr, 4, prev->last_dptrs[b], prev->last_sizes[b])) {
          return 1;
        }
      }
    }
    for (int a = 0; a < n_bufs; ++a) {
      uint64_t pa = (uint64_t)dptrs[a];
      int64_t sa = sizes[a];
      int wa = written[a];
      if (prev->last_aux_rw_dptr != 0 &&
          parakeet_ranges_overlap(pa, sa, (uint64_t)prev->last_aux_rw_dptr, 4)) {
        return 1;
      }
      for (int b = 0; b < prev->n_bufs; ++b) {
        if (!wa && !prev->buf_written[b]) continue;
        if (parakeet_ranges_overlap(pa, sa, prev->last_dptrs[b], prev->last_sizes[b])) {
          return 1;
        }
      }
    }
  }
  return 0;
}

/* Compute exact race-free RAW/WAR/WAW dependencies in ``seg`` for a new graph node.
   Grows ``*deps_p`` / ``*idx_p`` dynamically on wide joins (>64) so no edge is ever dropped.
   Returns -1 on allocation failure. */
static int64_t parakeet_cu_compute_graph_deps(
    parakeet_cu_rt* rt, parakeet_gseg* seg,
    const CUdeviceptr* dptrs, const int64_t* sizes, const uint8_t* written, int32_t n_bufs,
    int has_errors, CUdeviceptr flag_ptr, CUdeviceptr aux_rw_dptr, int is_saturated,
    CUgraphNode* stack_deps, int32_t* stack_idx,
    CUgraphNode** deps_p, int32_t** idx_p) {
  *deps_p = stack_deps;
  *idx_p = stack_idx;
  if (seg->n_nodes <= 0) return 0;

  size_t cap = PARAKEET_STACK_DAG_DEPS;
  size_t n_deps = 0;
  int use_dag = parakeet_cu_dag_enabled() && n_bufs > 0 && n_bufs <= PARAKEET_MAX_BUFS &&
                seg->n_nodes < (PARAKEET_ANC_WORDS * 64) && !is_saturated;

  if (use_dag) {
    uint64_t covered[PARAKEET_ANC_WORDS];
    memset(covered, 0, sizeof(covered));
    for (int32_t j = seg->n_nodes - 1; j >= 0; --j) {
      if (covered[j >> 6] & (UINT64_C(1) << (j & 63))) continue;
      parakeet_gnode* prev = &seg->nodes[j];
      int conflict = 0;
      if (has_errors && prev->has_errors && flag_ptr != 0 && flag_ptr == prev->last_flag_ptr) {
        conflict = 1;
      }
      if (!conflict && aux_rw_dptr != 0 && prev->last_aux_rw_dptr != 0 &&
          parakeet_ranges_overlap((uint64_t)aux_rw_dptr, 4, (uint64_t)prev->last_aux_rw_dptr, 4)) {
        conflict = 1;
      }
      if (!conflict && aux_rw_dptr != 0) {
        for (int b = 0; b < prev->n_bufs; ++b) {
          if (parakeet_ranges_overlap((uint64_t)aux_rw_dptr, 4, prev->last_dptrs[b], prev->last_sizes[b])) {
            conflict = 1;
            break;
          }
        }
      }
      if (!conflict) {
        for (int a = 0; a < n_bufs && !conflict; ++a) {
          uint64_t pa = (uint64_t)dptrs[a];
          int64_t sa = sizes[a];
          int wa = written[a];
          if (prev->last_aux_rw_dptr != 0 &&
              parakeet_ranges_overlap(pa, sa, (uint64_t)prev->last_aux_rw_dptr, 4)) {
            conflict = 1;
            break;
          }
          for (int b = 0; b < prev->n_bufs; ++b) {
            if (!wa && !prev->buf_written[b]) continue; /* RAR: concurrent reads are safe */
            if (parakeet_ranges_overlap(pa, sa, prev->last_dptrs[b], prev->last_sizes[b])) {
              conflict = 1;
              break;
            }
          }
        }
      }
      if (conflict) {
        if (!parakeet_cu_dep_push(deps_p, idx_p, &cap, &n_deps, stack_deps, stack_idx, prev->node, j)) {
          return -1;
        }
        covered[j >> 6] |= (UINT64_C(1) << (j & 63));
        for (int w = 0; w < PARAKEET_ANC_WORDS; ++w) {
          covered[w] |= prev->anc[w];
        }
      }
    }
    for (size_t k = 0; k < n_deps; ++k) seg->nodes[(*idx_p)[k]].has_successor = 1;
    int depends_on_prev = 0;
    CUgraphNode last_node = seg->nodes[seg->n_nodes - 1].node;
    for (size_t k = 0; k < n_deps; ++k) {
      if ((*deps_p)[k] == last_node) {
        depends_on_prev = 1;
        break;
      }
    }
    if (!depends_on_prev) {
      rt->graph_dag_parallel_nodes++;
      seg->dag_parallel_nodes++;
    }
    return (int64_t)n_deps;
  }

  /* Conservative barrier: depend on EVERY current DAG sink (dynamically grown, never truncated). */
  for (int32_t j = 0; j < seg->n_nodes; ++j) {
    if (!seg->nodes[j].has_successor) {
      if (!parakeet_cu_dep_push(deps_p, idx_p, &cap, &n_deps, stack_deps, stack_idx, seg->nodes[j].node, j)) {
        return -1;
      }
    }
  }
  if (n_deps == 0 && rt->prev_node) {
    if (!parakeet_cu_dep_push(deps_p, idx_p, &cap, &n_deps, stack_deps, stack_idx, rt->prev_node, seg->n_nodes - 1)) {
      return -1;
    }
  }
  for (size_t k = 0; k < n_deps; ++k) seg->nodes[(*idx_p)[k]].has_successor = 1;
  return (int64_t)n_deps;
}

static CUresult parakeet_cu_emit_memset(parakeet_cu_rt* rt, CUdeviceptr dst, size_t nbytes) {
  if (!g_drv.memset_async) return (CUresult)-1;
  parakeet_cu_resolve_gplan(rt);
  CUstream active_stream = parakeet_active_stream(rt);
  if (rt->gmode == 0 || !rt->gplan) {
    return g_drv.memset_async(dst, 0, nbytes, active_stream);
  }
  if (rt->cur_seg_idx >= PARAKEET_MAX_SEGS) {
    parakeet_cu_abort_graph(rt);
    return g_drv.memset_async(dst, 0, nbytes, active_stream);
  }
  parakeet_gseg* seg = &rt->gplan->segs[rt->cur_seg_idx];
  PARAKEET_CUDA_MEMSET_NODE_PARAMS mp;
  memset(&mp, 0, sizeof(mp));
  mp.dst = dst;
  mp.pitch = 0;
  mp.value = 0;
  mp.elementSize = 1;
  mp.width = nbytes;
  mp.height = 1;
  CUcontext ctx = rt->pool ? rt->pool->ctx : NULL;

  if (rt->gmode == 1) {
    if (!seg->graph) {
      seg->has_dag_parallel = 0;
      seg->dag_parallel_nodes = 0;
      if (g_drv.graph_create(&seg->graph, 0) != 0) {
        parakeet_cu_abort_graph(rt);
        return g_drv.memset_async(dst, 0, nbytes, active_stream);
      }
    }
    CUdeviceptr mdptr[1] = { dst };
    int64_t msize[1] = { (int64_t)nbytes };
    uint8_t mwr[1] = { 1 };
    CUgraphNode stack_deps[PARAKEET_STACK_DAG_DEPS];
    int32_t stack_idx[PARAKEET_STACK_DAG_DEPS];
    CUgraphNode* deps = stack_deps;
    int32_t* dep_idx = stack_idx;
    int64_t n_deps = parakeet_cu_compute_graph_deps(
        rt, seg, mdptr, msize, mwr, 1, 0, 0, 0, 0, stack_deps, stack_idx, &deps, &dep_idx);
    if (n_deps < 0) {
      if (deps != stack_deps) free(deps);
      if (dep_idx != stack_idx) free(dep_idx);
      parakeet_cu_abort_graph(rt);
      return g_drv.memset_async(dst, 0, nbytes, active_stream);
    }
    CUgraphNode node = NULL;
    CUresult rc = g_drv.graph_add_memset(&node, seg->graph, n_deps ? deps : NULL, (size_t)n_deps, &mp, ctx);
    if (rc != 0) {
      if (deps != stack_deps) free(deps);
      if (dep_idx != stack_idx) free(dep_idx);
      parakeet_cu_abort_graph(rt);
      return g_drv.memset_async(dst, 0, nbytes, active_stream);
    }
    int32_t cur_idx = seg->n_nodes;
    parakeet_gnode* gn = parakeet_gseg_push_node(seg);
    if (!gn) {
      if (deps != stack_deps) free(deps);
      if (dep_idx != stack_idx) free(dep_idx);
      parakeet_cu_abort_graph(rt);
      return g_drv.memset_async(dst, 0, nbytes, active_stream);
    }
    gn->node = node;
    gn->kind = 1;
    gn->n_bufs = 1;
    gn->last_dptrs[0] = (uint64_t)dst;
    gn->last_sizes[0] = (int64_t)nbytes;
    gn->buf_written[0] = 1;
    gn->is_saturated = 0;
    gn->has_errors = 0;
    gn->has_successor = 0;
    gn->last_memset_dst = dst;
    gn->last_memset_bytes = nbytes;
    parakeet_cu_record_ancestors(seg, gn, cur_idx, dep_idx, (size_t)n_deps);
    if (deps != stack_deps) free(deps);
    if (dep_idx != stack_idx) free(dep_idx);
    rt->prev_node = node;
    rt->cur_node_idx++;
    return 0;
  }
  /* Replay mode */
  if (rt->cur_seg_idx >= rt->gplan->n_segs || rt->cur_node_idx >= seg->n_nodes) {
    parakeet_cu_abort_graph(rt);
    return g_drv.memset_async(dst, 0, nbytes, active_stream);
  }
  if (rt->cur_node_idx == 0) seg->replay_ptrs_changed = 0;
  parakeet_gnode* gn = &seg->nodes[rt->cur_node_idx];
  if (gn->kind != 1) {
    parakeet_cu_abort_graph(rt);
    return g_drv.memset_async(dst, 0, nbytes, active_stream);
  }
  int dirty = (gn->last_memset_dst != dst || gn->last_memset_bytes != nbytes);
  if (dirty) seg->replay_ptrs_changed = 1;
  if (seg->replay_ptrs_changed) {
    CUdeviceptr mdptr_r[1] = { dst };
    int64_t msize_r[1] = { (int64_t)nbytes };
    uint8_t mwr_r[1] = { 1 };
    if (parakeet_cu_replay_has_new_conflict(seg, rt->cur_node_idx, mdptr_r, msize_r, mwr_r, 1, 0, 0, 0)) {
      parakeet_cu_abort_graph(rt);
      return g_drv.memset_async(dst, 0, nbytes, active_stream);
    }
  }
  if (dirty) {
    CUresult rc = g_drv.graph_set_memset_params(seg->exec, gn->node, &mp, ctx);
    if (rc != 0) {
      parakeet_cu_abort_graph_at(rt, __LINE__, (int32_t)rc);
      return g_drv.memset_async(dst, 0, nbytes, active_stream);
    }
    gn->last_memset_dst = dst;
    gn->last_memset_bytes = nbytes;
    gn->last_dptrs[0] = (uint64_t)dst;
    gn->last_sizes[0] = (int64_t)nbytes;
    rt->graph_param_updates++;
  }
  rt->cur_node_idx++;
  return 0;
}

static CUresult parakeet_cu_launch_cluster_ex(
    CUfunction cu_fn,
    unsigned int grid_x, unsigned int grid_y, unsigned int grid_z,
    unsigned int block_x, unsigned int smem_bytes,
    CUstream stream, void** kargs,
    int32_t cluster_x, int32_t cluster_y, int32_t cluster_z) {
  unsigned int cx = cluster_x > 0 ? (unsigned int)cluster_x : 1u;
  unsigned int cy = cluster_y > 0 ? (unsigned int)cluster_y : 1u;
  unsigned int cz = cluster_z > 0 ? (unsigned int)cluster_z : 1u;
  if (cx > 1u || cy > 1u || cz > 1u) {
    /* Never silently drop cluster dimensions and launch a cluster-dependent kernel via cuLaunchKernel. */
    if (!g_drv.launch_ex || (grid_x % cx) != 0u || (grid_y % cy) != 0u || (grid_z % cz) != 0u) {
      return 1; /* CUDA_ERROR_INVALID_VALUE */
    }
    PARAKEET_CU_LAUNCH_ATTR attr;
    memset(&attr, 0, sizeof(attr));
    attr.id = PARAKEET_CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
    attr.value.clusterDim.x = cx;
    attr.value.clusterDim.y = cy;
    attr.value.clusterDim.z = cz;
    PARAKEET_CU_LAUNCH_CONFIG cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.gridDimX = grid_x;
    cfg.gridDimY = grid_y;
    cfg.gridDimZ = grid_z;
    cfg.blockDimX = block_x;
    cfg.blockDimY = 1u;
    cfg.blockDimZ = 1u;
    cfg.sharedMemBytes = smem_bytes;
    cfg.hStream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1u;
    return g_drv.launch_ex(&cfg, cu_fn, kargs, NULL);
  }
  return g_drv.launch(cu_fn, grid_x, grid_y, grid_z, block_x, 1u, 1u, smem_bytes, stream, kargs, NULL);
}

static CUresult parakeet_cu_emit_kernel(
    parakeet_cu_rt* rt, int32_t kernel_idx, void* cu_fn,
    unsigned int grid_x, unsigned int grid_y, unsigned int grid_z,
    unsigned int block_x, unsigned int smem_bytes,
    int32_t cluster_x, int32_t cluster_y, int32_t cluster_z,
    void** kargs, int64_t k_total, int64_t k_csize,
    CUdeviceptr flag_ptr, CUdeviceptr info_ptr, int has_errors,
    CUdeviceptr aux_rw_dptr,
    const uint8_t* scalar_buf, int32_t scalar_nbytes,
    const CUdeviceptr* dptrs, const int64_t* sizes, const uint8_t* written, int32_t n_bufs,
    const CUdeviceptr* tma_dptrs, int32_t n_tma) {
  parakeet_cu_resolve_gplan(rt);
  CUstream active_stream = parakeet_active_stream(rt);
  if ((cluster_x > 1 || cluster_y > 1 || cluster_z > 1) && g_drv.launch_ex) {
    if (rt->gmode != 0) parakeet_cu_abort_graph(rt);
    return parakeet_cu_launch_cluster_ex(
        cu_fn, grid_x, grid_y, grid_z, block_x, smem_bytes, active_stream, kargs,
        cluster_x, cluster_y, cluster_z);
  }
  if (rt->gmode == 0 || !rt->gplan) {
    return g_drv.launch(cu_fn, grid_x, 1u, 1u, block_x, 1u, 1u, smem_bytes, active_stream, kargs, NULL);
  }
  if (rt->cur_seg_idx >= PARAKEET_MAX_SEGS || scalar_nbytes < 0 || scalar_nbytes > PARAKEET_MAX_SCALAR_BYTES) {
    parakeet_cu_abort_graph(rt);
    return g_drv.launch(cu_fn, grid_x, 1u, 1u, block_x, 1u, 1u, smem_bytes, active_stream, kargs, NULL);
  }
  parakeet_gseg* seg = &rt->gplan->segs[rt->cur_seg_idx];
  PARAKEET_CUDA_KERNEL_NODE_PARAMS kp;
  memset(&kp, 0, sizeof(kp));
  kp.func = cu_fn;
  kp.gridDimX = grid_x;
  kp.gridDimY = 1u;
  kp.gridDimZ = 1u;
  kp.blockDimX = block_x;
  kp.blockDimY = 1u;
  kp.blockDimZ = 1u;
  kp.sharedMemBytes = smem_bytes;
  kp.kernelParams = kargs;
  kp.extra = NULL;

  if (rt->gmode == 1) {
    if (!seg->graph) {
      seg->has_dag_parallel = 0;
      seg->dag_parallel_nodes = 0;
      if (g_drv.graph_create(&seg->graph, 0) != 0) {
        parakeet_cu_abort_graph(rt);
        return g_drv.launch(cu_fn, grid_x, 1u, 1u, block_x, 1u, 1u, smem_bytes, active_stream, kargs, NULL);
      }
    }
    int is_sat = (rt->sm_count > 0 && grid_x >= (unsigned int)(rt->sm_count * PARAKEET_SAT_SM_MULT)) ? 1 : 0;
    CUgraphNode stack_deps[PARAKEET_STACK_DAG_DEPS];
    int32_t stack_idx[PARAKEET_STACK_DAG_DEPS];
    CUgraphNode* deps = stack_deps;
    int32_t* dep_idx = stack_idx;
    int64_t n_deps = parakeet_cu_compute_graph_deps(
        rt, seg, dptrs, sizes, written, n_bufs, has_errors, flag_ptr, aux_rw_dptr, is_sat,
        stack_deps, stack_idx, &deps, &dep_idx);
    if (n_deps < 0) {
      if (deps != stack_deps) free(deps);
      if (dep_idx != stack_idx) free(dep_idx);
      parakeet_cu_abort_graph(rt);
      return g_drv.launch(cu_fn, grid_x, 1u, 1u, block_x, 1u, 1u, smem_bytes, active_stream, kargs, NULL);
    }
    CUgraphNode node = NULL;
    CUresult rc = g_drv.graph_add_kernel(&node, seg->graph, n_deps ? deps : NULL, (size_t)n_deps, &kp);
    if (rc != 0) {
      if (deps != stack_deps) free(deps);
      if (dep_idx != stack_idx) free(dep_idx);
      parakeet_cu_abort_graph(rt);
      return g_drv.launch(cu_fn, grid_x, 1u, 1u, block_x, 1u, 1u, smem_bytes, active_stream, kargs, NULL);
    }
    int32_t cur_idx = seg->n_nodes;
    parakeet_gnode* gn = parakeet_gseg_push_node(seg);
    if (!gn) {
      if (deps != stack_deps) free(deps);
      if (dep_idx != stack_idx) free(dep_idx);
      parakeet_cu_abort_graph(rt);
      return g_drv.launch(cu_fn, grid_x, 1u, 1u, block_x, 1u, 1u, smem_bytes, active_stream, kargs, NULL);
    }
    gn->node = node;
    gn->kind = 0;
    gn->kernel_idx = kernel_idx;
    gn->cu_fn = cu_fn;
    gn->grid_x = grid_x;
    gn->block_x = block_x;
    gn->shared_mem_bytes = smem_bytes;
    gn->n_bufs = n_bufs;
    gn->is_saturated = (uint8_t)is_sat;
    gn->has_errors = (uint8_t)(has_errors ? 1 : 0);
    gn->has_successor = 0;
    gn->last_total = k_total;
    gn->last_csize = k_csize;
    gn->last_flag_ptr = flag_ptr;
    gn->last_info_ptr = info_ptr;
    gn->last_aux_rw_dptr = aux_rw_dptr;
    if (n_bufs > 0) {
      memcpy(gn->last_dptrs, dptrs, (size_t)n_bufs * sizeof(uint64_t));
      memcpy(gn->last_sizes, sizes, (size_t)n_bufs * sizeof(int64_t));
      memcpy(gn->buf_written, written, (size_t)n_bufs * sizeof(uint8_t));
    }
    gn->scalar_nbytes = scalar_nbytes;
    if (scalar_nbytes > 0) memcpy(gn->last_scalars, scalar_buf, (size_t)scalar_nbytes);
    gn->n_tma = n_tma;
    if (n_tma > 0 && tma_dptrs) {
      memcpy(gn->last_tma_dptrs, tma_dptrs, (size_t)n_tma * sizeof(CUdeviceptr));
    }
    parakeet_cu_record_ancestors(seg, gn, cur_idx, dep_idx, (size_t)n_deps);
    if (deps != stack_deps) free(deps);
    if (dep_idx != stack_idx) free(dep_idx);
    rt->prev_node = node;
    rt->cur_node_idx++;
    return 0;
  }

  /* Replay mode */
  if (rt->cur_seg_idx >= rt->gplan->n_segs || rt->cur_node_idx >= seg->n_nodes) {
    parakeet_cu_abort_graph(rt);
    return g_drv.launch(cu_fn, grid_x, 1u, 1u, block_x, 1u, 1u, smem_bytes, active_stream, kargs, NULL);
  }
  if (rt->cur_node_idx == 0) seg->replay_ptrs_changed = 0;
  parakeet_gnode* gn = &seg->nodes[rt->cur_node_idx];
  if (gn->kind != 0 || gn->kernel_idx != kernel_idx || gn->cu_fn != cu_fn || gn->n_bufs != n_bufs) {
    parakeet_cu_abort_graph(rt);
    return g_drv.launch(cu_fn, grid_x, 1u, 1u, block_x, 1u, 1u, smem_bytes, active_stream, kargs, NULL);
  }
  int ptrs_changed = (gn->last_flag_ptr != flag_ptr || gn->last_aux_rw_dptr != aux_rw_dptr ||
                      (n_bufs > 0 && (memcmp(gn->last_dptrs, dptrs, (size_t)n_bufs * sizeof(uint64_t)) != 0 ||
                                      memcmp(gn->last_sizes, sizes, (size_t)n_bufs * sizeof(int64_t)) != 0)));
  if (ptrs_changed) seg->replay_ptrs_changed = 1;
  if (seg->replay_ptrs_changed &&
      parakeet_cu_replay_has_new_conflict(seg, rt->cur_node_idx, dptrs, sizes, written, n_bufs, has_errors, flag_ptr, aux_rw_dptr)) {
    parakeet_cu_abort_graph(rt);
    return g_drv.launch(cu_fn, grid_x, 1u, 1u, block_x, 1u, 1u, smem_bytes, active_stream, kargs, NULL);
  }
  int dirty = (ptrs_changed || gn->grid_x != grid_x || gn->block_x != block_x ||
               gn->shared_mem_bytes != smem_bytes ||
               gn->last_total != k_total || gn->last_csize != k_csize ||
               gn->last_info_ptr != info_ptr ||
               gn->scalar_nbytes != scalar_nbytes ||
               gn->n_tma != n_tma);
  if (!dirty && scalar_nbytes > 0 && memcmp(gn->last_scalars, scalar_buf, (size_t)scalar_nbytes) != 0) {
    dirty = 1;
  }
  if (!dirty && n_tma > 0 && tma_dptrs &&
      memcmp(gn->last_tma_dptrs, tma_dptrs, (size_t)n_tma * sizeof(CUdeviceptr)) != 0) {
    dirty = 1;
  }
  if (dirty) {
    CUresult rc = g_drv.graph_set_kernel_params(seg->exec, gn->node, &kp);
    if (rc != 0) {
      parakeet_cu_abort_graph_at(rt, __LINE__, (int32_t)rc);
      return g_drv.launch(cu_fn, grid_x, 1u, 1u, block_x, 1u, 1u, smem_bytes, active_stream, kargs, NULL);
    }
    gn->grid_x = grid_x;
    gn->block_x = block_x;
    gn->shared_mem_bytes = smem_bytes;
    gn->last_total = k_total;
    gn->last_csize = k_csize;
    gn->last_flag_ptr = flag_ptr;
    gn->last_info_ptr = info_ptr;
    gn->last_aux_rw_dptr = aux_rw_dptr;
    if (n_bufs > 0) {
      memcpy(gn->last_dptrs, dptrs, (size_t)n_bufs * sizeof(uint64_t));
      memcpy(gn->last_sizes, sizes, (size_t)n_bufs * sizeof(int64_t));
    }
    gn->scalar_nbytes = scalar_nbytes;
    if (scalar_nbytes > 0) memcpy(gn->last_scalars, scalar_buf, (size_t)scalar_nbytes);
    gn->n_tma = n_tma;
    if (n_tma > 0 && tma_dptrs) {
      memcpy(gn->last_tma_dptrs, tma_dptrs, (size_t)n_tma * sizeof(CUdeviceptr));
    }
    rt->graph_param_updates++;
  }
  rt->cur_node_idx++;
  return 0;
}

/* Capture one or more cuBLASLt calls into a CUDA child graph node inside the
   monolithic step graph so cuBLASLt never shatters the graph into segments.
   Appends lt_workspace (written=1) to the dependency buffer list so concurrent
   cuBLASLt calls never race on shared workspace while non-cuBLASLt kernels on
   disjoint buffers still execute concurrently in the DAG. */
static int parakeet_cu_emit_lt_calls(
    parakeet_cu_rt* rt, void* lt, int32_t n_calls, const parakeet_lt_call* calls,
    const CUdeviceptr* bufs, const int64_t* sizes, const uint8_t* written, int32_t n_bufs) {
  if (!lt || n_calls < 1 || n_calls > PARAKEET_MAX_MULTI_GEMM) return 0;
  parakeet_cu_resolve_gplan(rt);
  CUstream active_stream = parakeet_active_stream(rt);

  if (rt->gmode == 0 || !rt->gplan || !g_drv.has_child_graphs) {
    if (rt->gmode != 0) parakeet_cu_submit_pending_graph(rt);
    for (int32_t c = 0; c < n_calls; ++c) {
      const parakeet_lt_call* lc = &calls[c];
      if (!parakeet_lt_gemm_cb(lt, active_stream, (void*)(uintptr_t)rt->pool->lt_workspace, PARAKEET_LT_WORKSPACE,
                               lc->m, lc->n, lc->k, lc->ta, lc->tb,
                               lc->a, lc->lda, lc->b, lc->ldb, lc->c, lc->ldc,
                               lc->storage, lc->batch, lc->sa, lc->sb, lc->sc, lc->bias, lc->res))
        return 0;
      rt->lt_calls++;
      rt->vendor_calls++;
    }
    return 1;
  }

  if (rt->cur_seg_idx >= PARAKEET_MAX_SEGS) {
    parakeet_cu_abort_graph(rt);
    goto eager_run;
  }

  CUdeviceptr dep_dptrs[PARAKEET_MAX_BUFS];
  int64_t dep_sizes[PARAKEET_MAX_BUFS];
  uint8_t dep_written[PARAKEET_MAX_BUFS];
  int32_t n_dep_bufs = 0;
  int force_barrier = 0;
  if (n_bufs > 0 && n_bufs < PARAKEET_MAX_BUFS) {
    memcpy(dep_dptrs, bufs, (size_t)n_bufs * sizeof(CUdeviceptr));
    memcpy(dep_sizes, sizes, (size_t)n_bufs * sizeof(int64_t));
    memcpy(dep_written, written, (size_t)n_bufs * sizeof(uint8_t));
    n_dep_bufs = n_bufs;
    if (rt->pool && rt->pool->lt_workspace) {
      dep_dptrs[n_dep_bufs] = rt->pool->lt_workspace;
      dep_sizes[n_dep_bufs] = (int64_t)PARAKEET_LT_WORKSPACE;
      dep_written[n_dep_bufs] = 1;
      n_dep_bufs++;
    }
  } else {
    force_barrier = 1;
  }

  parakeet_gseg* seg = &rt->gplan->segs[rt->cur_seg_idx];
  if (rt->gmode == 1) {
    if (!seg->graph) {
      seg->has_dag_parallel = 0;
      seg->dag_parallel_nodes = 0;
      if (g_drv.graph_create(&seg->graph, 0) != 0) {
        parakeet_cu_abort_graph(rt);
        goto eager_run;
      }
    }
    CUstream cap_s = parakeet_pool_capture_stream(rt->pool);
    if (!cap_s) {
      parakeet_cu_abort_graph(rt);
      goto eager_run;
    }
    /* CU_STREAM_CAPTURE_MODE_THREAD_LOCAL = 1 */
    if (g_drv.stream_begin_capture(cap_s, 1) != 0) {
      parakeet_cu_abort_graph(rt);
      goto eager_run;
    }
    int cap_ok = 1;
    for (int32_t c = 0; c < n_calls; ++c) {
      const parakeet_lt_call* lc = &calls[c];
      if (!parakeet_lt_gemm_cb(lt, cap_s, (void*)(uintptr_t)rt->pool->lt_workspace, PARAKEET_LT_WORKSPACE,
                               lc->m, lc->n, lc->k, lc->ta, lc->tb,
                               lc->a, lc->lda, lc->b, lc->ldb, lc->c, lc->ldc,
                               lc->storage, lc->batch, lc->sa, lc->sb, lc->sc, lc->bias, lc->res)) {
        cap_ok = 0;
        break;
      }
    }
    CUgraph child_g = NULL;
    CUresult end_rc = g_drv.stream_end_capture(cap_s, &child_g);
    if (!cap_ok || end_rc != 0 || !child_g) {
      if (child_g) g_drv.graph_destroy(child_g);
      parakeet_cu_abort_graph_at(rt, __LINE__, (int32_t)end_rc);
      goto eager_run;
    }

    CUgraphNode stack_deps[PARAKEET_STACK_DAG_DEPS];
    int32_t stack_idx[PARAKEET_STACK_DAG_DEPS];
    CUgraphNode* deps = stack_deps;
    int32_t* dep_idx = stack_idx;
    int64_t n_deps = parakeet_cu_compute_graph_deps(
        rt, seg, dep_dptrs, dep_sizes, dep_written, n_dep_bufs, 0, 0, 0, force_barrier,
        stack_deps, stack_idx, &deps, &dep_idx);
    if (n_deps < 0) {
      if (deps != stack_deps) free(deps);
      if (dep_idx != stack_idx) free(dep_idx);
      g_drv.graph_destroy(child_g);
      parakeet_cu_abort_graph(rt);
      goto eager_run;
    }
    CUgraphNode node = NULL;
    CUresult add_rc = g_drv.graph_add_child(&node, seg->graph, n_deps ? deps : NULL, (size_t)n_deps, child_g);
    g_drv.graph_destroy(child_g);
    if (add_rc != 0) {
      if (deps != stack_deps) free(deps);
      if (dep_idx != stack_idx) free(dep_idx);
      parakeet_cu_abort_graph_at(rt, __LINE__, (int32_t)add_rc);
      goto eager_run;
    }
    int32_t cur_idx = seg->n_nodes;
    parakeet_gnode* gn = parakeet_gseg_push_node(seg);
    parakeet_lt_node_rec* lr = gn ? (parakeet_lt_node_rec*)calloc(1, sizeof(parakeet_lt_node_rec)) : NULL;
    if (!gn || !lr) {
      free(lr);
      if (deps != stack_deps) free(deps);
      if (dep_idx != stack_idx) free(dep_idx);
      parakeet_cu_abort_graph(rt);
      goto eager_run;
    }
    lr->lt = lt;
    lr->n_calls = n_calls;
    memcpy(lr->calls, calls, (size_t)n_calls * sizeof(parakeet_lt_call));
    gn->node = node;
    gn->kind = 2;
    gn->n_bufs = n_dep_bufs;
    gn->is_saturated = (uint8_t)force_barrier;
    gn->has_errors = 0;
    gn->has_successor = 0;
    gn->lt_rec = lr;
    if (n_dep_bufs > 0) {
      memcpy(gn->last_dptrs, dep_dptrs, (size_t)n_dep_bufs * sizeof(uint64_t));
      memcpy(gn->last_sizes, dep_sizes, (size_t)n_dep_bufs * sizeof(int64_t));
      memcpy(gn->buf_written, dep_written, (size_t)n_dep_bufs * sizeof(uint8_t));
    }
    parakeet_cu_record_ancestors(seg, gn, cur_idx, dep_idx, (size_t)n_deps);
    if (deps != stack_deps) free(deps);
    if (dep_idx != stack_idx) free(dep_idx);
    rt->prev_node = node;
    rt->cur_node_idx++;
    rt->lt_calls += n_calls;
    rt->vendor_calls += n_calls;
    return 1;
  }

  /* Replay mode (gmode == 2) */
  if (rt->cur_seg_idx >= rt->gplan->n_segs || rt->cur_node_idx >= seg->n_nodes) {
    parakeet_cu_abort_graph(rt);
    goto eager_run;
  }
  if (rt->cur_node_idx == 0) seg->replay_ptrs_changed = 0;
  parakeet_gnode* gn = &seg->nodes[rt->cur_node_idx];
  if (gn->kind != 2 || !gn->lt_rec || gn->lt_rec->n_calls != n_calls || gn->n_bufs != n_dep_bufs) {
    parakeet_cu_abort_graph(rt);
    goto eager_run;
  }
  int ptrs_changed = (n_dep_bufs > 0 &&
                      (memcmp(gn->last_dptrs, dep_dptrs, (size_t)n_dep_bufs * sizeof(uint64_t)) != 0 ||
                       memcmp(gn->last_sizes, dep_sizes, (size_t)n_dep_bufs * sizeof(int64_t)) != 0));
  if (ptrs_changed) seg->replay_ptrs_changed = 1;
  if (seg->replay_ptrs_changed &&
      parakeet_cu_replay_has_new_conflict(seg, rt->cur_node_idx, dep_dptrs, dep_sizes, dep_written, n_dep_bufs, 0, 0, 0)) {
    parakeet_cu_abort_graph(rt);
    goto eager_run;
  }
  int dirty = (ptrs_changed || gn->lt_rec->lt != lt ||
               memcmp(gn->lt_rec->calls, calls, (size_t)n_calls * sizeof(parakeet_lt_call)) != 0);
  if (dirty) {
    CUstream cap_s = parakeet_pool_capture_stream(rt->pool);
    if (!cap_s || g_drv.stream_begin_capture(cap_s, 1) != 0) {
      parakeet_cu_abort_graph(rt);
      goto eager_run;
    }
    int cap_ok = 1;
    for (int32_t c = 0; c < n_calls; ++c) {
      const parakeet_lt_call* lc = &calls[c];
      if (!parakeet_lt_gemm_cb(lt, cap_s, (void*)(uintptr_t)rt->pool->lt_workspace, PARAKEET_LT_WORKSPACE,
                               lc->m, lc->n, lc->k, lc->ta, lc->tb,
                               lc->a, lc->lda, lc->b, lc->ldb, lc->c, lc->ldc,
                               lc->storage, lc->batch, lc->sa, lc->sb, lc->sc, lc->bias, lc->res)) {
        cap_ok = 0;
        break;
      }
    }
    CUgraph child_g = NULL;
    CUresult end_rc = g_drv.stream_end_capture(cap_s, &child_g);
    if (!cap_ok || end_rc != 0 || !child_g) {
      if (child_g) g_drv.graph_destroy(child_g);
      parakeet_cu_abort_graph_at(rt, __LINE__, (int32_t)end_rc);
      goto eager_run;
    }
    CUresult set_rc = g_drv.graph_set_child_params(seg->exec, gn->node, child_g);
    g_drv.graph_destroy(child_g);
    if (set_rc != 0) {
      parakeet_cu_abort_graph_at(rt, __LINE__, (int32_t)set_rc);
      goto eager_run;
    }
    gn->lt_rec->lt = lt;
    memcpy(gn->lt_rec->calls, calls, (size_t)n_calls * sizeof(parakeet_lt_call));
    if (n_dep_bufs > 0) {
      memcpy(gn->last_dptrs, dep_dptrs, (size_t)n_dep_bufs * sizeof(uint64_t));
      memcpy(gn->last_sizes, dep_sizes, (size_t)n_dep_bufs * sizeof(int64_t));
    }
    rt->graph_param_updates++;
    rt->graph_lt_updates++;
  }
  rt->cur_node_idx++;
  rt->lt_calls += n_calls;
  rt->vendor_calls += n_calls;
  return 1;

eager_run:
  for (int32_t c = 0; c < n_calls; ++c) {
    const parakeet_lt_call* lc = &calls[c];
    if (!parakeet_lt_gemm_cb(lt, active_stream, (void*)(uintptr_t)rt->pool->lt_workspace, PARAKEET_LT_WORKSPACE,
                             lc->m, lc->n, lc->k, lc->ta, lc->tb,
                             lc->a, lc->lda, lc->b, lc->ldb, lc->c, lc->ldc,
                             lc->storage, lc->batch, lc->sa, lc->sb, lc->sc, lc->bias, lc->res))
      return 0;
    rt->lt_calls++;
    rt->vendor_calls++;
  }
  return 1;
}

static int parakeet_cu_flush_to_host_internal(parakeet_cu_rt* rt, int include_pinned) {
  parakeet_cu_submit_pending_graph(rt);
  for (int k = 0; k < rt->n_used; ++k) {
    parakeet_tbl_entry* e = &rt->tbl[rt->used_slots[k]];
    if (e->occupied != 1) continue;
    if (e->pinned) {
      if (include_pinned && e->dirty && !e->invalidated && e->dptr && e->nbytes > 0 &&
          e->host_addr < UINT64_C(0x5000000000000000)) {
        parakeet_sync_and_dtoh(rt, (void*)(uintptr_t)e->host_addr, e->dptr, (size_t)e->nbytes);
        rt->downloads++;
        rt->download_bytes += e->nbytes;
        e->dirty = 0;
      }
      continue;
    }
    if (e->host_addr >= PARAKEET_SYNTH_BASE) {
      /* A host barrier cannot invalidate live GPU-only scratch. When switching
         dispatchers, transfer its contents before releasing the native slot. */
      if (include_pinned) continue;
      if (e->dptr && e->nbytes > 0 &&
          rt->py_fallback(-6, (void*)(uintptr_t)e->host_addr, (int64_t)e->dptr, e->nbytes) != 0)
        return 0;
    }
    if (e->dirty && e->dptr && e->nbytes > 0 && e->host_addr < PARAKEET_SYNTH_BASE) {
      parakeet_sync_and_dtoh(rt, (void*)(uintptr_t)e->host_addr, e->dptr, (size_t)e->nbytes);
      rt->downloads++;
      rt->download_bytes += e->nbytes;
      e->dirty = 0;
    }
    if (!e->from_arena) {
      parakeet_pool_free(rt->pool, e->dptr, e->cap);
    }
    e->dptr = 0;
    e->from_arena = 0;
    e->occupied = 2;
  }
  return 1;
}

PARAKEET_EXPORT int32_t parakeet_cu_init(void) {
  pthread_mutex_lock(&g_init_mu);
  if (g_drv.ready == 1) {
    pthread_mutex_unlock(&g_init_mu);
    return 0;
  }
  void* lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
  if (!lib) lib = dlopen("libcuda.so.1", RTLD_LAZY);
  if (!lib) {
    pthread_mutex_unlock(&g_init_mu);
    return 1;
  }
  g_drv.launch = (fn_cuLaunchKernel)dlsym(lib, "cuLaunchKernel");
  g_drv.mem_alloc = (fn_cuMemAlloc)dlsym(lib, "cuMemAlloc_v2");
  if (!g_drv.mem_alloc) g_drv.mem_alloc = (fn_cuMemAlloc)dlsym(lib, "cuMemAlloc");
  g_drv.mem_free = (fn_cuMemFree)dlsym(lib, "cuMemFree_v2");
  if (!g_drv.mem_free) g_drv.mem_free = (fn_cuMemFree)dlsym(lib, "cuMemFree");
  g_drv.mem_get_info = (fn_cuMemGetInfo)dlsym(lib, "cuMemGetInfo_v2");
  if (!g_drv.mem_get_info) g_drv.mem_get_info = (fn_cuMemGetInfo)dlsym(lib, "cuMemGetInfo");
  g_drv.memset_async = (fn_cuMemsetD8Async)dlsym(lib, "cuMemsetD8Async");
  g_drv.htod_async = (fn_cuMemcpyHtoDAsync)dlsym(lib, "cuMemcpyHtoDAsync_v2");
  if (!g_drv.htod_async) g_drv.htod_async = (fn_cuMemcpyHtoDAsync)dlsym(lib, "cuMemcpyHtoDAsync");
  g_drv.dtoh = (fn_cuMemcpyDtoH)dlsym(lib, "cuMemcpyDtoH_v2");
  if (!g_drv.dtoh) g_drv.dtoh = (fn_cuMemcpyDtoH)dlsym(lib, "cuMemcpyDtoH");
  g_drv.stream_sync = (fn_cuStreamSynchronize)dlsym(lib, "cuStreamSynchronize");
  g_drv.ctx_sync = (fn_cuCtxSynchronize)dlsym(lib, "cuCtxSynchronize");
  g_drv.stream_is_capturing = (fn_cuStreamIsCapturing)dlsym(lib, "cuStreamIsCapturing");
  g_drv.ctx_get_current = (fn_cuCtxGetCurrent)dlsym(lib, "cuCtxGetCurrent");
  g_drv.ctx_get_device = (fn_cuCtxGetDevice)dlsym(lib, "cuCtxGetDevice");
  g_drv.ctx_push = dlsym(lib, "cuCtxPushCurrent_v2");
  g_drv.ctx_pop = dlsym(lib, "cuCtxPopCurrent_v2");
  g_drv.mod_load_ex = (fn_cuModuleLoadDataEx)dlsym(lib, "cuModuleLoadDataEx");
  g_drv.mod_get_fn = (fn_cuModuleGetFunction)dlsym(lib, "cuModuleGetFunction");
  g_drv.mod_unload = (fn_cuModuleUnload)dlsym(lib, "cuModuleUnload");
  g_drv.func_set_attr = (fn_cuFuncSetAttribute)dlsym(lib, "cuFuncSetAttribute");
  g_drv.func_get_attr = (fn_cuFuncGetAttribute)dlsym(lib, "cuFuncGetAttribute");

  g_drv.graph_create = (fn_cuGraphCreate)dlsym(lib, "cuGraphCreate");
  g_drv.graph_destroy = (fn_cuGraphDestroy)dlsym(lib, "cuGraphDestroy");
  g_drv.graph_add_kernel = (fn_cuGraphAddKernelNode)dlsym(lib, "cuGraphAddKernelNode_v2");
  if (!g_drv.graph_add_kernel) g_drv.graph_add_kernel = (fn_cuGraphAddKernelNode)dlsym(lib, "cuGraphAddKernelNode");
  g_drv.graph_add_memset = (fn_cuGraphAddMemsetNode)dlsym(lib, "cuGraphAddMemsetNode");
  g_drv.graph_inst_flags = (fn_cuGraphInstantiateWithFlags)dlsym(lib, "cuGraphInstantiateWithFlags");
  g_drv.graph_inst_legacy = (fn_cuGraphInstantiateLegacy)dlsym(lib, "cuGraphInstantiate_v2");
  if (!g_drv.graph_inst_legacy) g_drv.graph_inst_legacy = (fn_cuGraphInstantiateLegacy)dlsym(lib, "cuGraphInstantiate");
  g_drv.graph_exec_destroy = (fn_cuGraphExecDestroy)dlsym(lib, "cuGraphExecDestroy");
  g_drv.graph_launch = (fn_cuGraphLaunch)dlsym(lib, "cuGraphLaunch");
  g_drv.graph_set_kernel_params = (fn_cuGraphExecKernelNodeSetParams)dlsym(lib, "cuGraphExecKernelNodeSetParams_v2");
  if (!g_drv.graph_set_kernel_params) {
    g_drv.graph_set_kernel_params = (fn_cuGraphExecKernelNodeSetParams)dlsym(lib, "cuGraphExecKernelNodeSetParams");
  }
  g_drv.graph_set_memset_params = (fn_cuGraphExecMemsetNodeSetParams)dlsym(lib, "cuGraphExecMemsetNodeSetParams");
  g_drv.stream_begin_capture = (fn_cuStreamBeginCapture)dlsym(lib, "cuStreamBeginCapture_v2");
  if (!g_drv.stream_begin_capture) {
    g_drv.stream_begin_capture = (fn_cuStreamBeginCapture)dlsym(lib, "cuStreamBeginCapture");
  }
  g_drv.stream_end_capture = (fn_cuStreamEndCapture)dlsym(lib, "cuStreamEndCapture");
  g_drv.graph_add_child = (fn_cuGraphAddChildGraphNode)dlsym(lib, "cuGraphAddChildGraphNode");
  g_drv.graph_set_child_params = (fn_cuGraphExecChildGraphNodeSetParams)dlsym(lib, "cuGraphExecChildGraphNodeSetParams");
  g_drv.has_graphs = (g_drv.graph_create && g_drv.graph_destroy && g_drv.graph_add_kernel &&
                      g_drv.graph_add_memset && (g_drv.graph_inst_flags || g_drv.graph_inst_legacy) &&
                      g_drv.graph_exec_destroy && g_drv.graph_launch &&
                      g_drv.graph_set_kernel_params && g_drv.graph_set_memset_params) ? 1 : 0;

  /* Optional two-stream overlap symbols (graceful if missing) */
  g_drv.stream_create = (parakeet_fn_cuStreamCreate)dlsym(lib, "cuStreamCreate");
  g_drv.stream_destroy = (parakeet_fn_cuStreamDestroy)dlsym(lib, "cuStreamDestroy_v2");
  if (!g_drv.stream_destroy) g_drv.stream_destroy = (parakeet_fn_cuStreamDestroy)dlsym(lib, "cuStreamDestroy");
  g_drv.has_child_graphs = (g_drv.has_graphs && g_drv.stream_create && g_drv.stream_destroy &&
                            g_drv.stream_begin_capture && g_drv.stream_end_capture &&
                            g_drv.graph_add_child && g_drv.graph_set_child_params) ? 1 : 0;
  g_drv.event_create = (parakeet_fn_cuEventCreate)dlsym(lib, "cuEventCreate");
  g_drv.event_destroy = (parakeet_fn_cuEventDestroy)dlsym(lib, "cuEventDestroy_v2");
  if (!g_drv.event_destroy) g_drv.event_destroy = (parakeet_fn_cuEventDestroy)dlsym(lib, "cuEventDestroy");
  g_drv.event_record = (parakeet_fn_cuEventRecord)dlsym(lib, "cuEventRecord");
  g_drv.event_sync = (parakeet_fn_cuEventSynchronize)dlsym(lib, "cuEventSynchronize");
  g_drv.stream_wait_event = (parakeet_fn_cuStreamWaitEvent)dlsym(lib, "cuStreamWaitEvent");
  g_drv.dtoh_async = (parakeet_fn_cuMemcpyDtoHAsync)dlsym(lib, "cuMemcpyDtoHAsync_v2");
  if (!g_drv.dtoh_async) g_drv.dtoh_async = (parakeet_fn_cuMemcpyDtoHAsync)dlsym(lib, "cuMemcpyDtoHAsync");
  g_drv.host_alloc = (parakeet_fn_cuMemHostAlloc)dlsym(lib, "cuMemHostAlloc");
  g_drv.host_free = (parakeet_fn_cuMemFreeHost)dlsym(lib, "cuMemFreeHost");

  /* Optional Hopper+ (SM90+) cluster launch & TMA tensor map symbols (graceful if missing) */
  g_drv.launch_ex = (fn_cuLaunchKernelEx)dlsym(lib, "cuLaunchKernelEx");
  g_drv.tensor_map_encode_tiled = (fn_cuTensorMapEncodeTiled)dlsym(lib, "cuTensorMapEncodeTiled");
  g_drv.has_cluster_launch = g_drv.launch_ex ? 1 : 0;
  g_drv.has_tma = g_drv.tensor_map_encode_tiled ? 1 : 0;

  if (!g_drv.launch || !g_drv.mem_alloc || !g_drv.mem_free || !g_drv.memset_async || !g_drv.htod_async || !g_drv.dtoh) {
    g_drv.has_overlap = 0;
    g_drv.has_cluster_launch = 0;
    g_drv.has_tma = 0;
    pthread_mutex_unlock(&g_init_mu);
    return 2;
  }
  g_drv.has_overlap = (g_drv.stream_create && g_drv.stream_destroy && g_drv.stream_sync &&
                       g_drv.event_create && g_drv.event_destroy && g_drv.event_record &&
                       g_drv.stream_wait_event && g_drv.htod_async && g_drv.dtoh_async &&
                       g_drv.host_alloc && g_drv.host_free) ? 1 : 0;
  g_drv.ready = 1;
  pthread_mutex_unlock(&g_init_mu);
  return 0;
}

PARAKEET_EXPORT int32_t parakeet_cu_init_custom(
    void* launch, void* mem_alloc, void* mem_free,
    void* memset_async, void* htod_async, void* dtoh, void* stream_sync) {
  pthread_mutex_lock(&g_init_mu);
  if (g_drv.ready == 1 && t_rt.n_work_ctrs > 0) {
    parakeet_pool* pool = pool_key_ok ? pthread_getspecific(pool_key) : NULL;
    parakeet_rt_release_work_counters(&t_rt, pool);
  } else {
    t_rt.n_work_ctrs = 0;
  }
  g_drv.launch = (fn_cuLaunchKernel)launch;
  g_drv.mem_alloc = (fn_cuMemAlloc)mem_alloc;
  g_drv.mem_free = (fn_cuMemFree)mem_free;
  g_drv.mem_get_info = NULL;
  g_drv.memset_async = (fn_cuMemsetD8Async)memset_async;
  g_drv.htod_async = (fn_cuMemcpyHtoDAsync)htod_async;
  g_drv.dtoh = (fn_cuMemcpyDtoH)dtoh;
  g_drv.stream_sync = (fn_cuStreamSynchronize)stream_sync;
  g_drv.ctx_sync = NULL;
  g_drv.stream_is_capturing = NULL;
  g_drv.ctx_get_current = NULL;
  g_drv.ctx_get_device = NULL;
  g_drv.mod_load_ex = NULL;
  g_drv.mod_get_fn = NULL;
  g_drv.mod_unload = NULL;
  g_drv.func_set_attr = NULL;
  g_drv.func_get_attr = NULL;
  g_drv.graph_create = NULL;
  g_drv.graph_destroy = NULL;
  g_drv.graph_add_kernel = NULL;
  g_drv.graph_add_memset = NULL;
  g_drv.graph_inst_flags = NULL;
  g_drv.graph_inst_legacy = NULL;
  g_drv.graph_exec_destroy = NULL;
  g_drv.graph_launch = NULL;
  g_drv.graph_set_kernel_params = NULL;
  g_drv.graph_set_memset_params = NULL;
  g_drv.stream_begin_capture = NULL;
  g_drv.stream_end_capture = NULL;
  g_drv.graph_add_child = NULL;
  g_drv.graph_set_child_params = NULL;
  g_drv.has_graphs = 0;
  g_drv.has_child_graphs = 0;
  g_drv.stream_create = NULL;
  g_drv.stream_destroy = NULL;
  g_drv.event_create = NULL;
  g_drv.event_destroy = NULL;
  g_drv.event_record = NULL;
  g_drv.event_sync = NULL;
  g_drv.stream_wait_event = NULL;
  g_drv.dtoh_async = NULL;
  g_drv.host_alloc = NULL;
  g_drv.host_free = NULL;
  g_drv.has_overlap = 0;
  g_drv.launch_ex = NULL;
  g_drv.tensor_map_encode_tiled = NULL;
  g_drv.has_cluster_launch = 0;
  g_drv.has_tma = 0;
  g_drv.ready = 2; /* custom/mock driver; subsequent parakeet_cu_init() restores libcuda.so */
  pthread_mutex_unlock(&g_init_mu);
  return 0;
}

PARAKEET_EXPORT int32_t parakeet_cu_init_graph_custom(
    void* g_create, void* g_destroy, void* g_add_kernel, void* g_add_memset,
    void* g_inst_flags, void* g_exec_destroy, void* g_launch,
    void* g_set_kernel_params, void* g_set_memset_params) {
  pthread_mutex_lock(&g_init_mu);
  g_drv.graph_create = (fn_cuGraphCreate)g_create;
  g_drv.graph_destroy = (fn_cuGraphDestroy)g_destroy;
  g_drv.graph_add_kernel = (fn_cuGraphAddKernelNode)g_add_kernel;
  g_drv.graph_add_memset = (fn_cuGraphAddMemsetNode)g_add_memset;
  g_drv.graph_inst_flags = (fn_cuGraphInstantiateWithFlags)g_inst_flags;
  g_drv.graph_inst_legacy = NULL;
  g_drv.graph_exec_destroy = (fn_cuGraphExecDestroy)g_exec_destroy;
  g_drv.graph_launch = (fn_cuGraphLaunch)g_launch;
  g_drv.graph_set_kernel_params = (fn_cuGraphExecKernelNodeSetParams)g_set_kernel_params;
  g_drv.graph_set_memset_params = (fn_cuGraphExecMemsetNodeSetParams)g_set_memset_params;
  g_drv.has_graphs = (g_create && g_destroy && g_add_kernel && g_add_memset &&
                      g_inst_flags && g_exec_destroy && g_launch &&
                      g_set_kernel_params && g_set_memset_params) ? 1 : 0;
  g_drv.has_child_graphs = (g_drv.has_graphs && g_drv.stream_create && g_drv.stream_destroy &&
                            g_drv.stream_begin_capture && g_drv.stream_end_capture &&
                            g_drv.graph_add_child && g_drv.graph_set_child_params) ? 1 : 0;
  pthread_mutex_unlock(&g_init_mu);
  return 0;
}

PARAKEET_EXPORT int32_t parakeet_cu_init_child_graph_custom(
    void* s_create, void* s_destroy, void* s_begin_cap, void* s_end_cap,
    void* g_add_child, void* g_set_child) {
  pthread_mutex_lock(&g_init_mu);
  if (pool_key_ok) {
    parakeet_pool* pool = pthread_getspecific(pool_key);
    if (pool) {
      if (pool->capture_stream) {
        if (g_drv.stream_destroy) g_drv.stream_destroy(pool->capture_stream);
        pool->capture_stream = NULL;
      }
      if (!s_create) {
        parakeet_pool_invalidate_graphs(pool);
        parakeet_pool_drain_buckets(pool);
        if (pool->lt_workspace && g_drv.mem_free) {
          g_drv.mem_free(pool->lt_workspace);
          pool->lt_workspace = 0;
        }
        parakeet_pool_release_arena_and_ws(pool, 1);
      }
    }
  }
  g_drv.stream_create = (parakeet_fn_cuStreamCreate)s_create;
  g_drv.stream_destroy = (parakeet_fn_cuStreamDestroy)s_destroy;
  g_drv.stream_begin_capture = (fn_cuStreamBeginCapture)s_begin_cap;
  g_drv.stream_end_capture = (fn_cuStreamEndCapture)s_end_cap;
  g_drv.graph_add_child = (fn_cuGraphAddChildGraphNode)g_add_child;
  g_drv.graph_set_child_params = (fn_cuGraphExecChildGraphNodeSetParams)g_set_child;
  g_drv.has_child_graphs = (g_drv.has_graphs && s_create && s_destroy && s_begin_cap &&
                            s_end_cap && g_add_child && g_set_child) ? 1 : 0;
  pthread_mutex_unlock(&g_init_mu);
  return 0;
}

PARAKEET_EXPORT void parakeet_cu_set_fallback(void* py_fallback) {
  pthread_mutex_lock(&g_init_mu);
  g_drv.default_fallback = (parakeet_py_fallback_fn)py_fallback;
  t_rt.py_fallback = (parakeet_py_fallback_fn)py_fallback;
  pthread_mutex_unlock(&g_init_mu);
}

PARAKEET_EXPORT void parakeet_cu_pool_free_block(uint64_t dptr, int64_t cap, CUcontext owner_ctx, uint64_t generation) {
  if (!g_drv.ready || !dptr) return;
  parakeet_pool* pool = pool_key_ok ? pthread_getspecific(pool_key) : NULL;
  CUcontext cur_ctx = NULL;
  if (g_drv.ctx_get_current) g_drv.ctx_get_current(&cur_ctx);
  if (pool && pool->generation == generation && cur_ctx == owner_ctx) {
    parakeet_pool_free(pool, (CUdeviceptr)dptr, cap);
    return;
  }
  if (owner_ctx && g_drv.ctx_push && g_drv.ctx_push(owner_ctx) != 0) return;
  g_drv.mem_free((CUdeviceptr)dptr);
  if (owner_ctx && g_drv.ctx_pop) {
    CUcontext popped;
    g_drv.ctx_pop(&popped);
  }
}

/* Refcounted C GPU block owner + pure-C GIL-free DLPack export (zero CuPy round-trips) */
typedef struct {
  int32_t refcnt;
  int32_t device_id;
  uint64_t dptr;
  int64_t cap;
  CUcontext owner_ctx;
  uint64_t generation;
} parakeet_cblock;

typedef struct {
  int32_t device_type;
  int32_t device_id;
} parakeet_dl_device;

typedef struct {
  uint8_t code;
  uint8_t bits;
  uint16_t lanes;
} parakeet_dl_dtype;

typedef struct {
  void* data;
  parakeet_dl_device device;
  int32_t ndim;
  parakeet_dl_dtype dtype;
  int64_t* shape;
  int64_t* strides;
  uint64_t byte_offset;
} parakeet_dl_tensor;

typedef struct parakeet_dl_managed_tensor {
  parakeet_dl_tensor dl_tensor;
  void* manager_ctx;
  void (*deleter)(struct parakeet_dl_managed_tensor* self);
} parakeet_dl_managed_tensor;

typedef const char* (*fn_pycapsule_get_name)(void* capsule);
typedef void* (*fn_pycapsule_get_ptr)(void* capsule, const char* name);
static fn_pycapsule_get_name g_pycap_get_name = NULL;
static fn_pycapsule_get_ptr g_pycap_get_ptr = NULL;
static const char g_dlpack_name[] = "dltensor";

PARAKEET_EXPORT void parakeet_cu_set_pycapsule_api(void* get_name_fn, void* get_ptr_fn) {
  g_pycap_get_name = (fn_pycapsule_get_name)get_name_fn;
  g_pycap_get_ptr = (fn_pycapsule_get_ptr)get_ptr_fn;
}

PARAKEET_EXPORT int32_t parakeet_cu_current_device(void) {
  int32_t dev = 0;
  if (g_drv.ctx_get_device && g_drv.ctx_get_device(&dev) == 0) return dev;
  return 0;
}

PARAKEET_EXPORT void* parakeet_cu_cblock_new(
    uint64_t dptr, int64_t cap, CUcontext owner_ctx, uint64_t generation, int32_t device_id) {
  parakeet_cblock* b = (parakeet_cblock*)malloc(sizeof(parakeet_cblock));
  if (!b) return NULL;
  b->refcnt = 1;
  b->device_id = device_id;
  b->dptr = dptr;
  b->cap = cap;
  b->owner_ctx = owner_ctx;
  b->generation = generation;
  return (void*)b;
}

PARAKEET_EXPORT void parakeet_cu_cblock_decref(void* handle) {
  parakeet_cblock* b = (parakeet_cblock*)handle;
  if (!b) return;
  if (__atomic_sub_fetch(&b->refcnt, 1, __ATOMIC_ACQ_REL) == 0) {
    if (b->dptr) {
      parakeet_cu_pool_free_block(b->dptr, b->cap, b->owner_ctx, b->generation);
      b->dptr = 0;
    }
    free(b);
  }
}

static void parakeet_cu_dlpack_deleter(parakeet_dl_managed_tensor* self) {
  if (!self) return;
  parakeet_cblock* b = (parakeet_cblock*)self->manager_ctx;
  self->manager_ctx = NULL;
  if (b) parakeet_cu_cblock_decref((void*)b);
  free(self);
}

static void parakeet_cu_dlpack_capsule_dtor(void* capsule) {
  if (!capsule || !g_pycap_get_name || !g_pycap_get_ptr) return;
  const char* name = g_pycap_get_name(capsule);
  if (!name || strcmp(name, g_dlpack_name) != 0) return;
  parakeet_dl_managed_tensor* dlm = (parakeet_dl_managed_tensor*)g_pycap_get_ptr(capsule, g_dlpack_name);
  if (dlm && dlm->deleter) dlm->deleter(dlm);
}

PARAKEET_EXPORT void* parakeet_cu_make_dlpack(
    void* handle, int32_t ndim, const int64_t* shape, const int64_t* strides,
    uint8_t dtype_code, uint8_t dtype_bits, uint16_t dtype_lanes, int32_t device_type) {
  parakeet_cblock* b = (parakeet_cblock*)handle;
  if (!b || ndim < 0) return NULL;
  size_t n_extra = (size_t)ndim * (strides ? 2u : 1u);
  size_t alloc_sz = sizeof(parakeet_dl_managed_tensor) + n_extra * sizeof(int64_t);
  parakeet_dl_managed_tensor* dlm = (parakeet_dl_managed_tensor*)malloc(alloc_sz);
  if (!dlm) return NULL;
  __atomic_fetch_add(&b->refcnt, 1, __ATOMIC_RELAXED);
  int64_t* dims = (int64_t*)(dlm + 1);
  dlm->dl_tensor.data = (void*)(uintptr_t)b->dptr;
  dlm->dl_tensor.device.device_type = device_type;
  dlm->dl_tensor.device.device_id = b->device_id;
  dlm->dl_tensor.ndim = ndim;
  dlm->dl_tensor.dtype.code = dtype_code;
  dlm->dl_tensor.dtype.bits = dtype_bits;
  dlm->dl_tensor.dtype.lanes = dtype_lanes;
  dlm->dl_tensor.byte_offset = 0;
  if (ndim > 0 && shape) {
    memcpy(dims, shape, (size_t)ndim * sizeof(int64_t));
    dlm->dl_tensor.shape = dims;
    if (strides) {
      memcpy(dims + ndim, strides, (size_t)ndim * sizeof(int64_t));
      dlm->dl_tensor.strides = dims + ndim;
    } else {
      dlm->dl_tensor.strides = NULL;
    }
  } else {
    dlm->dl_tensor.shape = NULL;
    dlm->dl_tensor.strides = NULL;
  }
  dlm->manager_ctx = (void*)b;
  dlm->deleter = parakeet_cu_dlpack_deleter;
  return (void*)dlm;
}

PARAKEET_EXPORT void parakeet_cu_dlpack_free(void* dlm_ptr) {
  parakeet_dl_managed_tensor* dlm = (parakeet_dl_managed_tensor*)dlm_ptr;
  if (dlm && dlm->deleter) dlm->deleter(dlm);
}

PARAKEET_EXPORT void* parakeet_cu_dlpack_dtor_addr(void) {
  return (void*)parakeet_cu_dlpack_capsule_dtor;
}

PARAKEET_EXPORT const char* parakeet_cu_dlpack_name_addr(void) {
  return g_dlpack_name;
}

PARAKEET_EXPORT void parakeet_cu_begin_call(
    void* stream, int32_t sm_count, void* py_fallback,
    const void* descs, int32_t n_kernels,
    uint64_t flag_dptr, uint64_t info_dptr,
    uint64_t err_flags_dptr, uint64_t err_infos_dptr, int32_t err_cap) {
  parakeet_cu_rt* rt = &t_rt;
  CUcontext cur_ctx = NULL;
  if (g_drv.ctx_get_current) g_drv.ctx_get_current(&cur_ctx);
  rt->pool = parakeet_pool_bind(cur_ctx, (CUstream)stream);
  for (int k = 0; k < rt->n_used; ++k) rt->tbl[rt->used_slots[k]].occupied = 0;
  rt->n_used = 0;
  rt->active = 1;
  rt->py_cache_nonempty = 0;
  rt->sm_count = sm_count;
  rt->l2_bytes = 0;
  rt->smem_per_sm = 0;
  rt->regs_per_sm = 0;
  rt->max_threads_per_sm = 0;
  rt->stream = (CUstream)stream;
  rt->py_fallback = (parakeet_py_fallback_fn)py_fallback;
  rt->descs = (const parakeet_cu_kdesc*)descs;
  rt->n_kernels = n_kernels;
  rt->call_key = 0;
  rt->graph_enabled = 0;
  rt->exact_alloc = 0;
  rt->splitk_reduce_fn = NULL;
  rt->arena_plan = NULL;
  rt->s1_dag = NULL;
  rt->next_logical_id = 1;
  rt->op_idx = 0;
  rt->gplan = NULL;
  rt->gmode = 0;
  rt->gplan_resolved = 0;
  rt->pin_dptr_hash = UINT64_C(0x9e3779b97f4a7c15);
  rt->cur_seg_idx = 0;
  rt->cur_node_idx = 0;
  rt->prev_node = NULL;
  rt->graph_submitted_end = 0;
  rt->probe_active = 0;
  rt->probe_t0_ns = 0;
  rt->flag_dptr = flag_dptr;
  rt->info_dptr = info_dptr;
  rt->err_flags_dptr = err_flags_dptr;
  rt->err_infos_dptr = err_infos_dptr;
  rt->err_cap = err_cap < PARAKEET_MAX_ERR_SLOTS ? err_cap : PARAKEET_MAX_ERR_SLOTS;
  rt->pending_err_count = 0;
  rt->launches = 0;
  rt->uploads = 0;
  rt->downloads = 0;
  rt->upload_bytes = 0;
  rt->download_bytes = 0;
  rt->fallback_reason = 0;
  rt->fallback_kernel = -1;
  rt->fallback_rc = 0;
  rt->arena_hits = 0;
  rt->graph_launches = 0;
  rt->graph_dag_parallel_nodes = 0;
  rt->graph_param_updates = 0;
  rt->graph_lt_updates = 0;
  rt->splitk_lockfree_launches = 0;
  rt->vendor_calls = rt->lt_calls = 0;
  rt->g_abort_site = 0;
  rt->g_abort_rc = 0;
  rt->cur_ctx = NULL;
  if (g_drv.ctx_get_current) g_drv.ctx_get_current(&rt->cur_ctx);
}

PARAKEET_EXPORT void parakeet_cu_begin_call_ex(uint64_t call_key, int32_t graph_enabled, void* splitk_reduce_fn) {
  parakeet_cu_rt* rt = &t_rt;
  rt->call_key = call_key;
  rt->graph_enabled = graph_enabled ? 1 : 0;
  rt->splitk_reduce_fn = splitk_reduce_fn;
  rt->gplan = NULL;
  rt->gmode = 0;
  rt->gplan_resolved = 0;
  rt->pin_dptr_hash = UINT64_C(0x9e3779b97f4a7c15);
  if (rt->pool && call_key && rt->graph_enabled) {
    rt->arena_plan = parakeet_pool_get_arena_plan(rt->pool, call_key);
    if (rt->arena_plan && rt->arena_plan->state == 0) {
      rt->arena_plan->n_slots = 0;
      memset(rt->arena_plan->slot_seen, 0, sizeof(rt->arena_plan->slot_seen));
      memset(rt->arena_plan->slot_forgotten, 0, sizeof(rt->arena_plan->slot_forgotten));
      memset(rt->arena_plan->slot_nbytes, 0, sizeof(rt->arena_plan->slot_nbytes));
      parakeet_arena_plan_reset_probe(rt->arena_plan);
      if (parakeet_cu_dag_enabled()) {
        rt->s1_dag = parakeet_pool_get_s1_dag(rt->pool);
        if (rt->s1_dag) {
          parakeet_s1_dag_reset(rt->s1_dag);
          rt->s1_dag->enabled = 1;
        }
      }
    } else if (rt->arena_plan && rt->arena_plan->state == 1 && parakeet_cu_graph_auto_enabled()) {
      int32_t ps = rt->arena_plan->graph_probe_state;
      if (ps == 1 || ps == 2) {
        if (g_drv.stream_sync) g_drv.stream_sync(parakeet_active_stream(rt));
        rt->probe_t0_ns = parakeet_now_ns();
        rt->probe_active = ps;
      }
    }
  }
}

PARAKEET_EXPORT void parakeet_cu_set_exact_alloc(int32_t enabled) {
  t_rt.exact_alloc = enabled ? 1 : 0;
}

PARAKEET_EXPORT void parakeet_cu_set_hw_profile(
    int64_t l2_bytes, int32_t smem_per_sm, int32_t regs_per_sm, int32_t max_threads_per_sm) {
  t_rt.l2_bytes = l2_bytes;
  t_rt.smem_per_sm = smem_per_sm;
  t_rt.regs_per_sm = regs_per_sm;
  t_rt.max_threads_per_sm = max_threads_per_sm;
}

PARAKEET_EXPORT void parakeet_cu_add_pinned(
    uint64_t host_addr, uint64_t dptr, int64_t nbytes, int32_t pin_idx, int32_t initial_dirty) {
  parakeet_tbl_entry* e = parakeet_tbl_insert(&t_rt, host_addr, nbytes);
  if (!e) return;
  e->dptr = dptr;
  e->logical_id = 0;
  e->nbytes = nbytes;
  e->cap = nbytes;
  e->pinned = 1;
  e->dirty = initial_dirty ? 1 : 0;
  e->invalidated = 0;
  e->pin_idx = pin_idx;
  e->from_arena = 0;
  uint64_t h = t_rt.pin_dptr_hash;
  h ^= ((uint64_t)dptr) + UINT64_C(0x9e3779b97f4a7c15) + (h << 6) + (h >> 2);
  t_rt.pin_dptr_hash = h;
}

PARAKEET_EXPORT void parakeet_cu_add_pinned_batch(const uint64_t* fields, const uint8_t* dirty, int32_t count) {
  for (int32_t i=0; i<count; ++i, fields+=3)
    parakeet_cu_add_pinned(fields[0], fields[1], (int64_t)fields[2], i, dirty[i]);
}

PARAKEET_EXPORT void parakeet_cu_begin_call_fast(
    void* stream, int32_t sm_count, void* py_fallback,
    const void* descs, int32_t n_kernels,
    uint64_t flag_dptr, uint64_t info_dptr,
    uint64_t err_flags_dptr, uint64_t err_infos_dptr, int32_t err_cap,
    uint64_t call_key, int32_t graph_enabled, void* splitk_reduce_fn,
    int32_t exact_alloc, const uint64_t* pin_fields, const uint8_t* pin_dirty, int32_t n_pinned) {
  parakeet_cu_begin_call(
      stream, sm_count, py_fallback, descs, n_kernels,
      flag_dptr, info_dptr, err_flags_dptr, err_infos_dptr, err_cap);
  parakeet_cu_begin_call_ex(call_key, graph_enabled, splitk_reduce_fn);
  if (exact_alloc) t_rt.exact_alloc = 1;
  if (n_pinned > 0 && pin_fields && pin_dirty) {
    parakeet_cu_add_pinned_batch(pin_fields, pin_dirty, n_pinned);
  }
}

PARAKEET_EXPORT int32_t parakeet_cu_drain_pending_errs(int32_t* out_err_kernels, int32_t max_n) {
  parakeet_cu_rt* rt = &t_rt;
  int32_t n = rt->pending_err_count;
  if (n > max_n) n = max_n;
  for (int i = 0; i < n; ++i) out_err_kernels[i] = rt->pending_err_kernels[i];
  rt->pending_err_count = 0;
  return n;
}

PARAKEET_EXPORT int32_t parakeet_cu_take_output(
    uint64_t host_addr, int64_t nbytes, uint64_t* out_dptr, int64_t* out_cap,
    int32_t* out_dirty, CUcontext* owner_ctx, uint64_t* generation) {
  parakeet_cu_rt* rt = &t_rt;
  if (!rt->graph_submitted_end) {
    parakeet_cu_submit_pending_graph(rt);
    rt->graph_submitted_end = 1;
  }
  parakeet_tbl_entry* e = parakeet_tbl_find_unpinned(rt, host_addr);
  if (!e || e->pinned || e->from_arena || e->cap < 0 || e->nbytes < nbytes) return 0;
  *out_dptr = e->dptr;
  *out_cap = e->cap;
  *out_dirty = e->dirty;
  *generation = rt->pool ? rt->pool->generation : 0;
  *owner_ctx = rt->cur_ctx;
  if (!*owner_ctx && g_drv.ctx_get_current) g_drv.ctx_get_current(owner_ctx);
  e->dptr = 0;
  e->occupied = 2;
  return 1;
}

PARAKEET_EXPORT void parakeet_cu_get_phase1_stats(int64_t* out4) {
  parakeet_cu_rt* rt = &t_rt;
  out4[0] = rt->arena_hits;
  out4[1] = rt->graph_launches;
  out4[2] = rt->graph_param_updates;
  out4[3] = rt->splitk_lockfree_launches;
}

PARAKEET_EXPORT void parakeet_cu_get_graph_diag(int32_t* out4) {
  parakeet_cu_rt* rt = &t_rt;
  out4[0] = g_drv.has_graphs;
  out4[1] = rt->gplan ? rt->gplan->ready : -99;
  out4[2] = rt->g_abort_site;
  out4[3] = rt->g_abort_rc;
}

PARAKEET_EXPORT void parakeet_cu_end_call(
    int32_t* out_pin_dirty, int32_t* out_pin_inval, int32_t n_pinned,
    int64_t* out_stats, int32_t* out_err_count, int32_t* out_err_kernels) {
  parakeet_cu_rt* rt = &t_rt;
  if (!rt->graph_submitted_end) {
    parakeet_cu_submit_pending_graph(rt);
    rt->graph_submitted_end = 1;
  }
  /* Finalize graph recording if clean */
  if (rt->gmode == 1 && rt->gplan) {
    if (!rt->py_cache_nonempty && rt->gplan->n_segs > 0) {
      rt->gplan->ready = 2;
    } else {
      parakeet_cu_abort_graph(rt);
    }
  }
  int exact_synced = 0;
  for (int k = 0; k < rt->n_used; ++k) {
    parakeet_tbl_entry* e = &rt->tbl[rt->used_slots[k]];
    if (e->occupied != 1) {
      e->occupied = 0;
      continue;
    }
    if (e->pinned) {
      if (e->pin_idx >= 0 && e->pin_idx < n_pinned) {
        out_pin_dirty[e->pin_idx] = e->dirty;
        out_pin_inval[e->pin_idx] = e->invalidated;
      }
      e->occupied = 0;
      continue;
    }
    if (e->dirty && e->dptr && e->nbytes > 0 && e->host_addr < PARAKEET_SYNTH_BASE) {
      parakeet_sync_and_dtoh(rt, (void*)(uintptr_t)e->host_addr, e->dptr, (size_t)e->nbytes);
      rt->downloads++;
      rt->download_bytes += e->nbytes;
      exact_synced = 1;
    }
    if (!e->from_arena) {
      if (e->cap < 0) {
        if (!exact_synced && g_drv.stream_sync) {
          g_drv.stream_sync(parakeet_active_stream(rt));
          exact_synced = 1;
        }
        if (e->dptr) g_drv.mem_free(e->dptr);
      } else {
        parakeet_pool_free(rt->pool, e->dptr, e->cap);
      }
    }
    e->dptr = 0;
    e->from_arena = 0;
    e->occupied = 0;
  }
  /* Empirical ABBA (G, S, S, G) A/B probe: when steady-state graph replays
     still pay dynamic parameter/child-graph update overhead, balance both
     monotonic clock ramp-up and period-2 ping-pong parity across 2 graph + 2
     direct-stream steps (retaining the pre-packed GPU scratch arena) and lock
     in stream dispatch whenever it is meaningfully faster. */
  if (rt->arena_plan && rt->arena_plan->state == 1 && !rt->py_cache_nonempty &&
      parakeet_cu_graph_auto_enabled()) {
    parakeet_arena_plan* ap = rt->arena_plan;
    if (rt->probe_active == 0 && ap->graph_probe_state == 0) {
      if (rt->gmode == 2 && rt->graph_launches > 0) {
        ap->graph_replays++;
        if (rt->graph_lt_updates > 0) {
          /* Preserve period-2 ping-pong promotion (P_A <-> P_B has seen_miss_pos == 1
             for Steps 3-4 before promoting on Step 5), while immediately handling
             constant-input owned-output churn (seen_miss_pos == 0) and non-periodic
             fresh inputs (seen_miss_pos >= 2). */
          int non_pingpong = (!rt->gplan || rt->gplan->seen_miss_pos == 0 ||
                              rt->gplan->seen_miss_pos >= 2 || ap->graph_replays >= 3);
          if (non_pingpong) {
            int64_t total_nodes = 0;
            if (rt->gplan) {
              for (int32_t s = 0; s < rt->gplan->n_segs; ++s) total_nodes += rt->gplan->segs[s].n_nodes;
            }
            /* Each cuBLASLt child-graph recapture (~300-400 us) costs ~40-60x a direct
               stream launch; switch immediately to direct stream dispatch (keeping the
               pre-packed scratch arena) when recaptures dominate the graph, otherwise
               probe immediately without waiting for 3 slow replays. */
            if (total_nodes <= 4 || rt->graph_lt_updates * 32 >= total_nodes) {
              ap->graph_probe_state = 4; /* decided_stream */
            } else {
              ap->graph_probe_state = 1;
              ap->graph_probe_samples = 0;
              ap->graph_probe_graph_ns = 0;
              ap->graph_probe_stream_ns = 0;
            }
          }
        } else if (ap->graph_replays >= 3 && rt->graph_param_updates > 0) {
          ap->graph_probe_state = 1;
          ap->graph_probe_samples = 0;
          ap->graph_probe_graph_ns = 0;
          ap->graph_probe_stream_ns = 0;
        }
      }
    } else if (rt->probe_active == 1 && ap->graph_probe_state == 1) {
      if (rt->gmode == 2 && rt->graph_launches > 0) {
        if (!exact_synced && g_drv.stream_sync) {
          g_drv.stream_sync(parakeet_active_stream(rt));
          exact_synced = 1;
        }
        int64_t dt = parakeet_now_ns() - rt->probe_t0_ns;
        int64_t total_nodes = 0;
        if (rt->gplan) {
          for (int32_t s = 0; s < rt->gplan->n_segs; ++s) total_nodes += rt->gplan->segs[s].n_nodes;
        }
        int small_dyn = (rt->graph_lt_updates == 0 && total_nodes > 0 && total_nodes <= 2 && rt->graph_param_updates > 0);
        int64_t min_probe_ns = rt->graph_lt_updates > 0 ? INT64_C(50000) : (small_dyn ? INT64_C(10000) : INT64_C(500000));
        int64_t min_save_ns = rt->graph_lt_updates > 0 ? INT64_C(50000) : (small_dyn ? INT64_C(2000) : INT64_C(200000));
        if (ap->graph_probe_samples == 0 && dt < min_probe_ns) {
          /* Sub-threshold workload (or mock test): keep CUDA Graphs without further probing. */
          ap->graph_probe_state = 3;
        } else {
          ap->graph_probe_graph_ns += dt;
          ap->graph_probe_samples++;
          if (ap->graph_probe_samples == 1) {
            ap->graph_probe_state = 2; /* G1 done -> S1 */
          } else {
            int64_t g_ns = ap->graph_probe_graph_ns;
            int64_t s_ns = ap->graph_probe_stream_ns;
            if (s_ns > 0 && g_ns > 0 &&
                s_ns * 100 < g_ns * 95 &&
                (g_ns - s_ns) >= min_save_ns) {
              ap->graph_probe_state = 4; /* decided_stream */
            } else {
              ap->graph_probe_state = 3; /* decided_graph */
            }
          }
        }
      } else if (rt->gmode == 0) {
        ap->graph_probe_state = 0;
      }
    } else if (rt->probe_active == 2 && ap->graph_probe_state == 2) {
      if (!exact_synced && g_drv.stream_sync) {
        g_drv.stream_sync(parakeet_active_stream(rt));
        exact_synced = 1;
      }
      int64_t dt = parakeet_now_ns() - rt->probe_t0_ns;
      ap->graph_probe_stream_ns += dt;
      ap->graph_probe_samples++;
      if (ap->graph_probe_samples >= 3) {
        ap->graph_probe_state = 1; /* S1, S2 done -> G2 */
      }
    }
  }
  /* Pack learned GPU scratch arena after releasing Step 1 transient buffers */
  if (rt->arena_plan && rt->arena_plan->state == 0 && !rt->py_cache_nonempty && rt->op_idx > 0 && rt->pool) {
    parakeet_arena_pack_plan(rt->pool, rt->arena_plan, rt->op_idx, rt->s1_dag);
  }
  if (rt->s1_dag) rt->s1_dag->enabled = 0;
  rt->n_used = 0;
  rt->active = 0;
  rt->gmode = 0;
  rt->probe_active = 0;
  rt->py_fallback = NULL;
  out_stats[0] = rt->launches;
  out_stats[1] = rt->uploads;
  out_stats[2] = rt->downloads;
  out_stats[3] = rt->py_cache_nonempty;
  out_stats[4] = rt->fallback_reason;
  out_stats[5] = rt->fallback_kernel;
  out_stats[6] = rt->fallback_rc;
  *out_err_count = rt->pending_err_count;
  for (int i = 0; i < rt->pending_err_count; ++i) out_err_kernels[i] = rt->pending_err_kernels[i];
  rt->pending_err_count = 0;
}

PARAKEET_EXPORT void parakeet_cu_end_call_fast(
    int32_t* out_pin_dirty, int32_t* out_pin_inval, int32_t n_pinned,
    int64_t* out_stats16, int32_t* out_err_count, int32_t* out_err_kernels) {
  parakeet_cu_end_call(out_pin_dirty, out_pin_inval, n_pinned, out_stats16, out_err_count, out_err_kernels);
  parakeet_cu_rt* rt = &t_rt;
  out_stats16[7] = rt->arena_hits;
  out_stats16[8] = rt->graph_launches;
  out_stats16[9] = rt->graph_param_updates;
  out_stats16[10] = rt->splitk_lockfree_launches;
  out_stats16[11] = rt->vendor_calls;
  out_stats16[12] = rt->lt_calls;
  out_stats16[13] = rt->graph_dag_parallel_nodes;
  out_stats16[14] = rt->upload_bytes;
  out_stats16[15] = rt->download_bytes;
}

static int parakeet_cu_check_errs_inline(parakeet_cu_rt* rt) {
  if (rt->pending_err_count <= 0) return 0;
  parakeet_cu_submit_pending_graph(rt);
  parakeet_s1_dag_barrier(rt);
  int32_t flags[PARAKEET_MAX_ERR_SLOTS];
  parakeet_sync_and_dtoh(rt, flags, rt->err_flags_dptr, (size_t)rt->pending_err_count * sizeof(int32_t));
  for (int i = 0; i < rt->pending_err_count; ++i) {
    if (flags[i] != 0) return 1;
  }
  rt->pending_err_count = 0;
  return 0;
}

static int32_t parakeet_cu_fallback_with_flush(
    parakeet_cu_rt* rt, int32_t kernel, void* ctx, int64_t total, int64_t nchunks, int reason, int rc) {
  if (rt->fallback_reason == 0) {
    rt->fallback_reason = reason;
    rt->fallback_kernel = kernel;
    rt->fallback_rc = rc;
  }
  if (rt->gmode != 0) parakeet_cu_abort_graph(rt);
  if (rt->pending_err_count > 0 && parakeet_cu_check_errs_inline(rt)) {
    return rt->py_fallback(-1, ctx, 0, 0);
  }
  if (!rt->py_cache_nonempty) {
    if (!parakeet_cu_flush_to_host_internal(rt, 0)) return 0;
    rt->py_cache_nonempty = 1;
  }
  return rt->py_fallback(kernel, ctx, total, nchunks);
}

static int32_t parakeet_compute_ctas_per_sm(
    int32_t threads, int32_t total_smem, int32_t regs_per_thread,
    int32_t smem_per_sm, int32_t regs_per_sm, int32_t max_threads_per_sm) {
  int32_t eff_smem = smem_per_sm > 0 ? smem_per_sm : 163840;
  int32_t eff_regs = regs_per_sm > 0 ? regs_per_sm : 65536;
  int32_t eff_thr = max_threads_per_sm > 0 ? max_threads_per_sm : 2048;
  int32_t ctas = 16;
  if (threads > 0) {
    int32_t by_thr = eff_thr / threads;
    if (by_thr < 1) by_thr = 1;
    if (by_thr < ctas) ctas = by_thr;
  } else {
    ctas = 1;
  }
  if (total_smem > 0) {
    int32_t by_smem = eff_smem / total_smem;
    if (by_smem < 1) by_smem = 1;
    if (by_smem < ctas) ctas = by_smem;
  }
  if (regs_per_thread > 0 && threads > 0) {
    int64_t aligned_regs = (int64_t)((regs_per_thread + 7) & ~7);
    int64_t regs_per_cta = aligned_regs * (int64_t)threads;
    int32_t by_regs = (regs_per_cta > 0) ? (int32_t)((int64_t)eff_regs / regs_per_cta) : 1;
    if (by_regs < 1) by_regs = 1;
    if (by_regs < ctas) ctas = by_regs;
  }
  return ctas < 1 ? 1 : ctas;
}

static int parakeet_dynamic_atomic_fits_u32(int64_t num_tiles, int64_t launch_grid) {
  /* Every logical tile claim plus each CTA's final terminating claim increments
     the 32-bit unsigned atomicAdd work counter; require strict headroom < 2**32. */
  if (num_tiles <= 0 || launch_grid < 0) return 0;
  uint64_t nt = (uint64_t)num_tiles;
  if (nt >= 0x100000000ULL) return 0;
  return ((uint64_t)launch_grid < (0x100000000ULL - nt)) ? 1 : 0;
}

/* Occupancy- and L2-aware multi-tile WMMA + Persistent + Split-K selector */
static void parakeet_select_tiled_variant(
    const parakeet_cu_kdesc* kd, int32_t sm_count, int64_t l2_bytes,
    int32_t smem_per_sm, int32_t regs_per_sm, int32_t max_threads_per_sm,
    int64_t batch, int64_t M, int64_t N, int64_t K,
    int64_t out_nbytes, int64_t out_flags, int has_lockfree_reduce,
    void** out_fn, int32_t* out_block, int32_t* out_smem, int64_t* out_grid, int64_t* out_sk,
    int* out_lockfree, int* out_var_idx, int32_t* out_ctas_per_sm, int* out_use_work_ctr) {
  int nv = kd->n_variants > 0 ? kd->n_variants : 1;
  double best_score = -1.0;
  void* best_fn = kd->cu_fn;
  int32_t best_blk = kd->block_threads;
  int32_t best_smem = kd->dynamic_smem_bytes;
  int64_t best_grid = 1;
  int64_t best_sk = 1;
  int best_lf = 0;
  int best_v = -1;
  int32_t best_ctas = 1;
  int best_use_work_ctr = 0;
  int32_t eff_elem = kd->elem_bytes > 0 ? kd->elem_bytes : 4;
  int64_t exact_bytes = batch * M * N * 4;
  int sk_buf_ok = (kd->split_k_enabled && (kd->split_k_out_buf >= 0 || kd->split_k_out_buf == -2) &&
                   ((out_flags & 6) || out_nbytes == exact_bytes));
  int lf_buf_ok = (kd->split_k_enabled && kd->split_k_out_buf >= 0 &&
                   has_lockfree_reduce && out_nbytes == exact_bytes);

  for (int v = 0; v < nv; ++v) {
    void* vfn = (kd->n_variants > 0) ? kd->var_fn[v] : kd->cu_fn;
    int32_t bm = (kd->n_variants > 0) ? kd->var_bm[v] : kd->bm;
    int32_t bn = (kd->n_variants > 0) ? kd->var_bn[v] : kd->bn;
    int32_t bk = (kd->n_variants > 0) ? kd->var_bk[v] : (kd->bk > 0 ? kd->bk : 16);
    int32_t thr = (kd->n_variants > 0) ? kd->var_threads[v] : kd->block_threads;
    int32_t vsmem = (kd->n_variants > 0) ? kd->var_smem[v] : kd->dynamic_smem_bytes;
    int32_t vstatic = (kd->n_variants > 0) ? kd->var_static_smem[v] : kd->static_smem_bytes;
    int32_t vregs = (kd->n_variants > 0) ? kd->var_regs_per_thread[v] : kd->regs_per_thread;
    int64_t b_m = (M + bm - 1) / bm;
    int64_t b_n = (N + bn - 1) / bn;
    int64_t base = batch * b_m * b_n;
    if (base <= 0) continue;

    int32_t ctas_per_sm = parakeet_compute_ctas_per_sm(
        thr, vsmem + vstatic, vregs, smem_per_sm, regs_per_sm, max_threads_per_sm);

    int64_t sk = 1;
    int lf = 0;
    int64_t target_blocks = (int64_t)sm_count * (ctas_per_sm < 2 ? (int64_t)ctas_per_sm : 2);
    if (sk_buf_ok && sm_count > 0 && K >= 256 && base < target_blocks) {
      int64_t want_sk = (target_blocks + base - 1) / base;
      int64_t min_k_per_split = (int64_t)bk * 4;
      if (min_k_per_split < 64) min_k_per_split = 64;
      int64_t max_k = K / min_k_per_split;
      if (want_sk > max_k) want_sk = max_k;
      if (want_sk > 64) want_sk = 64;
      if (want_sk > 1) {
        int64_t ws_bytes = want_sk * exact_bytes;
        if (lf_buf_ok && ws_bytes > 0 && ws_bytes <= (32LL << 20)) {
          sk = want_sk;
          lf = 1;
        } else if (K >= 512 && base * 2 <= sm_count) {
          if (want_sk > 16) want_sk = 16;
          sk = want_sk;
          lf = 0;
        }
      }
    }

    int64_t eff = base * sk;
    int64_t conc = (sm_count > 0) ? ((int64_t)sm_count * (int64_t)ctas_per_sm) : eff;
    double sm_eff = 1.0;
    double occ_factor = 1.0;
    if (sm_count > 0) {
      if (eff <= (int64_t)sm_count) {
        sm_eff = (double)eff / (double)sm_count;
      } else if (eff <= conc) {
        int64_t per_sm_max = (eff + (int64_t)sm_count - 1) / (int64_t)sm_count;
        sm_eff = (double)eff / (double)(per_sm_max * (int64_t)sm_count);
      } else {
        int64_t waves = (eff + conc - 1) / conc;
        sm_eff = (double)eff / (double)(waves * conc);
      }
      double active_per_sm = (double)eff / (double)sm_count;
      if (active_per_sm > (double)ctas_per_sm) active_per_sm = (double)ctas_per_sm;
      if (active_per_sm < 1.0) active_per_sm = 1.0;
      occ_factor = 1.0 + 0.12 * (1.0 - 1.0 / active_per_sm);
    }

    double l2_fit = 1.0;
    if (l2_bytes > 0 && sm_count > 0) {
      int64_t active_ctas = (eff < conc) ? eff : conc;
      int64_t k_tile = (K > 0 && K < (int64_t)bk) ? K : (int64_t)(bk > 0 ? bk : 16);
      double wave_ws = (double)active_ctas * (double)((int64_t)bm * k_tile + (int64_t)bn * k_tile) * (double)eff_elem;
      double ratio = wave_ws / (double)l2_bytes;
      if (ratio <= 0.75) {
        l2_fit = 1.05;
      } else if (ratio <= 1.0) {
        l2_fit = 1.05 - 0.20 * (ratio - 0.75);
      } else {
        l2_fit = 1.0 / (1.0 + 0.15 * (ratio - 1.0));
        if (l2_fit < 0.75) l2_fit = 0.75;
      }
    }

    double pad_eff = (double)(M * N) / (double)((b_m * bm) * (b_n * bn));
    double reuse = (double)(bm * bn) / (double)(bm + bn);
    double sk_pen = (sk == 1) ? 1.0 : (lf ? 0.94 : 0.86);
    double bk_bonus = (bk >= 32) ? 1.05 : 1.0;
    double score = sm_eff * occ_factor * l2_fit * pad_eff * (0.65 + 0.35 * (reuse / 64.0)) * sk_pen * bk_bonus;
    if (smem_per_sm > 0 && (vsmem + vstatic) > smem_per_sm) score *= 0.01;

    int64_t launch_grid = (kd->persistent_mode > 0 && sk == 1 && sm_count > 0 && base > conc) ? conc : eff;
    int use_work_ctr = (kd->persistent_mode == 2 && sk == 1 && parakeet_dynamic_atomic_fits_u32(base, launch_grid)) ? 1 : 0;
    if (score > best_score) {
      best_score = score;
      best_fn = vfn;
      best_blk = thr;
      best_smem = vsmem;
      best_grid = launch_grid;
      best_sk = sk;
      best_lf = lf;
      best_v = (kd->n_variants > 0) ? v : -1;
      best_ctas = ctas_per_sm;
      best_use_work_ctr = use_work_ctr;
    }
  }
  *out_fn = best_fn;
  *out_block = best_blk;
  *out_smem = best_smem;
  *out_grid = best_grid;
  *out_sk = best_sk;
  *out_lockfree = best_lf;
  if (out_var_idx) *out_var_idx = best_v;
  if (out_ctas_per_sm) *out_ctas_per_sm = best_ctas;
  if (out_use_work_ctr) *out_use_work_ctr = best_use_work_ctr;
}

PARAKEET_EXPORT void parakeet_cu_select_tiled_variant_eval(
    const parakeet_cu_kdesc* kd, int32_t sm_count, int64_t l2_bytes,
    int32_t smem_per_sm, int32_t regs_per_sm, int32_t max_threads_per_sm,
    int64_t batch, int64_t M, int64_t N, int64_t K,
    int64_t out_nbytes, int64_t out_flags, int32_t has_lockfree_reduce,
    void** out_fn, int32_t* out_block, int32_t* out_smem, int64_t* out_grid, int64_t* out_sk,
    int32_t* out_lockfree, int32_t* out_var_idx, int32_t* out_ctas_per_sm, int32_t* out_use_work_ctr) {
  int lf = 0;
  int vi = -1;
  int uwc = 0;
  parakeet_select_tiled_variant(
      kd, sm_count, l2_bytes, smem_per_sm, regs_per_sm, max_threads_per_sm,
      batch, M, N, K, out_nbytes, out_flags, has_lockfree_reduce ? 1 : 0,
      out_fn, out_block, out_smem, out_grid, out_sk, &lf, &vi, out_ctas_per_sm, &uwc);
  if (out_lockfree) *out_lockfree = lf;
  if (out_var_idx) *out_var_idx = vi;
  if (out_use_work_ctr) *out_use_work_ctr = uwc;
}

PARAKEET_EXPORT int64_t parakeet_cu_lt_calls(void) { return t_rt.lt_calls; }

PARAKEET_EXPORT int64_t parakeet_cu_vendor_calls(void) { return t_rt.vendor_calls; }

PARAKEET_EXPORT int64_t parakeet_cu_upload_bytes(void) { return t_rt.upload_bytes; }

PARAKEET_EXPORT int64_t parakeet_cu_download_bytes(void) { return t_rt.download_bytes; }

PARAKEET_EXPORT int64_t parakeet_cu_dag_parallel_nodes(void) { return t_rt.graph_dag_parallel_nodes; }

PARAKEET_EXPORT int64_t parakeet_cu_arena_plan_bytes(void) {
  return t_rt.arena_plan ? t_rt.arena_plan->total_bytes : 0;
}

PARAKEET_EXPORT int64_t parakeet_cu_release_cached(int32_t allow_active) {
  if (!g_drv.ready) return 0;
  if (t_rt.active && !allow_active) return 0;
  if (parakeet_rt_is_capturing(&t_rt)) return 0;
  parakeet_pool* pool = pool_key_ok ? pthread_getspecific(pool_key) : NULL;
  if (!pool) {
    return parakeet_rt_release_work_counters(&t_rt, NULL);
  }
  int ctx_ok = (!pool->ctx || (g_drv.ctx_push && g_drv.ctx_push(pool->ctx) == 0));
  if (!ctx_ok) return 0;
  int64_t freed = parakeet_pool_drain_buckets(pool);
  if (!parakeet_rt_has_live_arena(&t_rt)) {
    freed += parakeet_pool_release_arena_and_ws(pool, 1);
    freed += parakeet_rt_release_work_counters(&t_rt, pool);
  }
  if (freed > 0) {
    pool->evicted_bytes_total += freed;
    pool->eviction_count++;
  }
  if (pool->ctx && g_drv.ctx_pop) {
    CUcontext popped;
    g_drv.ctx_pop(&popped);
  }
  return freed;
}

PARAKEET_EXPORT void parakeet_cu_pool_stats(int64_t* out6) {
  for (int i = 0; i < 6; ++i) out6[i] = 0;
  if (!g_drv.ready || !pool_key_ok) return;
  parakeet_pool* pool = pthread_getspecific(pool_key);
  if (!pool) return;
  out6[0] = pool->arena_dptr ? pool->arena_cap : 0;
  int64_t fl = 0;
  for (int b = 0; b < PARAKEET_NUM_BUCKETS; ++b) {
    if (pool->buckets[b].count > 0) fl += (int64_t)pool->buckets[b].count * parakeet_bucket_cap(b);
  }
  out6[1] = fl;
  out6[2] = pool->sk_ws_dptr ? pool->sk_ws_cap : 0;
  out6[3] = pool->lt_workspace ? (int64_t)PARAKEET_LT_WORKSPACE : 0;
  out6[4] = pool->evicted_bytes_total;
  out6[5] = pool->eviction_count;
}

/* Evaluate the proven affine address maps for A[M,K], B[K,N], C[M,N].
   Row-major C is column-major C^T = B^T A^T in the BLAS ABI.
   Note: cuBLASLt and cuBLAS share per-pool workspace/handle state and are
   dispatched eagerly after flushing the current CUDA Graph segment rather than
   via cuStreamBeginCapture/cuGraphAddChildGraphNode (avoiding concurrent
   workspace races across parallel branches). Custom CUDA kernels, including
   tiled_gpu GEMMs (e.g. blas=False), run directly inside the concurrent DAG. */
static int parakeet_eval_gemm_operands(
    const int32_t* gemm_bufs, const uint8_t* gemm_dynamic, const int64_t* gemm_layout,
    const int32_t (*gemm_factors)[3], int rank, int itemsize, char* raw,
    CUdeviceptr* buffers, int64_t* sizes, const int64_t* dims,
    int64_t batch, int64_t m, int64_t n, int64_t k,
    void* ptr[3], int ld[3], int trans[3], int64_t batch_stride[3]) {
  const int64_t rows[] = {m, k, m}, cols[] = {k, n, n};
  batch_stride[0] = batch_stride[1] = batch_stride[2] = 0;
  for (int i = 0; i < 3; ++i) {
    int64_t layout[PARAKEET_MAX_DIMS+1];
    for (int j = 0; j <= rank; ++j) {
      int slot = (PARAKEET_MAX_DIMS+1)*i + j;
      int64_t v = gemm_layout[slot];
      for (int f = 0; f < gemm_dynamic[slot]; ++f) {
        int64_t factor = *(int64_t*)(raw + gemm_factors[slot][f]);
        if (factor < 0 || (factor && v > INT64_MAX/factor)) return 0;
        v *= factor;
      }
      layout[j] = v;
    }
    int64_t off = layout[0], rs = layout[rank-1], cs = layout[rank];
    int64_t inner = 1;
    for (int d = rank-3; d >= 0; --d) {
      if (dims[d] == 1) continue;
      if (layout[d+1] < 0) return 0;
      if (inner == 1) batch_stride[i] = layout[d+1];
      else if (layout[d+1]/inner != batch_stride[i] || layout[d+1]%inner) return 0;
      inner *= dims[d];
    }
    int b = gemm_bufs[i];
    if (off < 0 || rs < 1 || cs < 1 || rs > INT32_MAX || cs > INT32_MAX || off >= sizes[b]/itemsize ||
        (rows[i]-1)*rs + (cols[i]-1)*cs >= sizes[b]/itemsize-off) return 0;
    int64_t matrix_end = (rows[i]-1)*rs + (cols[i]-1)*cs;
    if (batch > 1 && batch_stride[i] > (sizes[b]/itemsize - 1 - off - matrix_end)/(batch-1)) return 0;
    if (i == 2 && batch > 1 && batch_stride[i] <= matrix_end) return 0;
    if (cs == 1 && rs >= cols[i]) { ld[i] = (int)rs; trans[i] = 0; }
    else if (i < 2 && rs == 1 && cs >= rows[i]) { ld[i] = (int)cs; trans[i] = 1; }
    else return 0;
    ptr[i] = (void*)(uintptr_t)(buffers[b] + (uint64_t)off * itemsize);
    if ((uintptr_t)ptr[i] & 15) return 0;
  }
  return 1;
}

static int parakeet_multi_gemm(parakeet_cu_rt* rt, const parakeet_cu_kdesc* kd, char* raw,
                         CUdeviceptr* buffers, int64_t* sizes, const int64_t* dims, int64_t batch, int64_t m, int64_t n, int64_t k) {
  int nsub = kd->n_multi_gemm;
  if (nsub < 2 || nsub > PARAKEET_MAX_MULTI_GEMM) return 0;
  void* lt = parakeet_pool_lt(rt->pool);
  if (!lt) return 0;
  const int itemsize = (kd->dense_gemm == 1 || kd->dense_gemm == 4) ? 4 : 2;
  int rank = kd->n_dims;
  void* ptrs[PARAKEET_MAX_MULTI_GEMM][3];
  int lds[PARAKEET_MAX_MULTI_GEMM][3];
  int trs[PARAKEET_MAX_MULTI_GEMM][3];
  int64_t bss[PARAKEET_MAX_MULTI_GEMM][3];
  int64_t sub_m[PARAKEET_MAX_MULTI_GEMM], sub_n[PARAKEET_MAX_MULTI_GEMM], sub_k[PARAKEET_MAX_MULTI_GEMM], sub_b[PARAKEET_MAX_MULTI_GEMM];
  int64_t total_split = (kd->multi_gemm_mode == 1) ? n : k;
  int64_t acc_split = 0;
  for (int s = 0; s < nsub; ++s) {
    const parakeet_multi_gemm_sub* sub = &kd->multi_gemm[s];
    int64_t sd;
    if (sub->dim_is_var == 2) sd = total_split - acc_split;
    else if (sub->dim_is_var == 1) sd = *(int64_t*)(raw + sub->dim_val);
    else sd = sub->dim_val;
    if (sd < 1 || sd > INT32_MAX) return 0;
    acc_split += sd;
    int64_t sm = m, sn = (kd->multi_gemm_mode == 1) ? sd : n, sk = (kd->multi_gemm_mode == 2) ? sd : k, sb = batch;
    if (!parakeet_eval_gemm_operands(sub->bufs, sub->dynamic, sub->layout, sub->factors,
                                     rank, itemsize, raw, buffers, sizes, dims, sb, sm, sn, sk,
                                     ptrs[s], lds[s], trs[s], bss[s]))
      return 0;
    if (sb > 1 && !trs[s][0] && !bss[s][1] && bss[s][0] == sm*lds[s][0] &&
        bss[s][2] == sm*lds[s][2] && sm <= INT32_MAX/sb) {
      sm *= sb;
      sb = 1;
    }
    sub_m[s] = sm; sub_n[s] = sn; sub_k[s] = sk; sub_b[s] = sb;
  }
  if (acc_split != total_split) return 0;
  parakeet_lt_call calls[PARAKEET_MAX_MULTI_GEMM];
  for (int s = 0; s < nsub; ++s) {
    calls[s].m = (int)sub_n[s];
    calls[s].n = (int)sub_m[s];
    calls[s].k = (int)sub_k[s];
    calls[s].ta = trs[s][1];
    calls[s].tb = trs[s][0];
    calls[s].a = ptrs[s][1];
    calls[s].lda = lds[s][1];
    calls[s].b = ptrs[s][0];
    calls[s].ldb = lds[s][0];
    calls[s].c = ptrs[s][2];
    calls[s].ldc = lds[s][2];
    calls[s].storage = kd->dense_gemm;
    calls[s].batch = (int)sub_b[s];
    calls[s].sa = bss[s][1];
    calls[s].sb = bss[s][0];
    calls[s].sc = bss[s][2];
    calls[s].bias = NULL;
    calls[s].res = (kd->multi_gemm_mode == 2 && s > 0) ? ptrs[s][2] : NULL;
  }
  return parakeet_cu_emit_lt_calls(rt, lt, nsub, calls, buffers, sizes, kd->buf_written, kd->n_bufs);
}

static int parakeet_dense_gemm(parakeet_cu_rt* rt, const parakeet_cu_kdesc* kd, char* raw,
                         CUdeviceptr* buffers, int64_t* sizes, const int64_t* dims, int64_t batch, int64_t m, int64_t n, int64_t k) {
  if (!kd->dense_gemm || kd->has_errors || m < 1 || n < 1 || k < 1 ||
      m > INT32_MAX || n > INT32_MAX || k > INT32_MAX || batch < 1 || batch > INT32_MAX) return 0;
  if (kd->multi_gemm_mode != 0) {
    return parakeet_multi_gemm(rt, kd, raw, buffers, sizes, dims, batch, m, n, k);
  }
  void* ptr[3];
  /* dense_gemm storage codes: 1=float32(TF32), 2=float16, 3=bfloat16, 4=float32_exact. */
  const int itemsize = (kd->dense_gemm == 1 || kd->dense_gemm == 4) ? 4 : 2;
  int ld[3], trans[3];
  int64_t batch_stride[3] = {0,0,0};
  if (!parakeet_eval_gemm_operands(kd->gemm_bufs, kd->gemm_dynamic, kd->gemm_layout, kd->gemm_factors,
                                   kd->n_dims, itemsize, raw, buffers, sizes, dims, batch, m, n, k,
                                   ptr, ld, trans, batch_stride))
    return 0;
  const void* bias_ptr = NULL;
  if (kd->gemm_has_bias) {
    int64_t bl[2];
    for (int j = 0; j < 2; ++j) {
      int64_t v = kd->gemm_bias_layout[j];
      for (int f = 0; f < kd->gemm_bias_dynamic[j]; ++f) {
        int64_t factor = *(int64_t*)(raw + kd->gemm_bias_factors[j][f]);
        if (factor < 0 || (factor && v > INT64_MAX/factor)) return 0;
        v *= factor;
      }
      bl[j] = v;
    }
    int64_t boff = bl[0], bstride = bl[1];
    int bb = kd->gemm_bias_buf;
    if (bb < 0 || bb >= kd->n_bufs || bb == kd->gemm_bufs[2] || bstride != 1 ||
        boff < 0 || boff >= sizes[bb]/itemsize || n > sizes[bb]/itemsize - boff) return 0;
    bias_ptr = (const void*)(uintptr_t)(buffers[bb] + (uint64_t)boff * itemsize);
    if ((uintptr_t)bias_ptr & 15) return 0;
  }
  const void* res_ptr = NULL;
  if (kd->gemm_has_res) {
    int64_t roff = kd->gemm_res_off;
    for (int f = 0; f < kd->gemm_res_dynamic; ++f) {
      int64_t factor = *(int64_t*)(raw + kd->gemm_res_factors[f]);
      if (factor < 0 || (factor && roff > INT64_MAX/factor)) return 0;
      roff *= factor;
    }
    int rb = kd->gemm_res_buf;
    int64_t out_matrix_end = (m - 1) * (int64_t)ld[2] + (n - 1);
    if (rb < 0 || rb >= kd->n_bufs || roff < 0 || roff >= sizes[rb]/itemsize ||
        out_matrix_end >= sizes[rb]/itemsize - roff) return 0;
    if (batch > 1 && batch_stride[2] > (sizes[rb]/itemsize - 1 - roff - out_matrix_end)/(batch - 1)) return 0;
    res_ptr = (const void*)(uintptr_t)(buffers[rb] + (uint64_t)roff * itemsize);
    if ((uintptr_t)res_ptr & 15) return 0;
  }
  if (batch > 1 && !trans[0] && !batch_stride[1] && batch_stride[0] == m*ld[0] &&
      batch_stride[2] == m*ld[2] && m <= INT32_MAX/batch) {
    /* The same right factor applies to every adjacent row across batch axes. */
    m *= batch;
    batch = 1;
  }
  /* Route all GEMMs (including batched TF32, f16/bf16/f32_exact, bias, and residual)
     through cuBLASLt so they capture cleanly as CUDA child graph nodes inside the
     monolithic step graph. Fall back to legacy cuBLAS only if cuBLASLt is unavailable. */
  void* lt = parakeet_pool_lt(rt->pool);
  if (lt) {
    parakeet_lt_call lc;
    lc.m = (int)n;
    lc.n = (int)m;
    lc.k = (int)k;
    lc.ta = trans[1];
    lc.tb = trans[0];
    lc.a = ptr[1];
    lc.lda = ld[1];
    lc.b = ptr[0];
    lc.ldb = ld[0];
    lc.c = ptr[2];
    lc.ldc = ld[2];
    lc.storage = kd->dense_gemm;
    lc.batch = (int)batch;
    lc.sa = batch_stride[1];
    lc.sb = batch_stride[0];
    lc.sc = batch_stride[2];
    lc.bias = bias_ptr;
    lc.res = res_ptr;
    if (parakeet_cu_emit_lt_calls(rt, lt, 1, &lc, buffers, sizes, kd->buf_written, kd->n_bufs)) {
      return 1;
    }
  }
  CUstream active_stream = parakeet_active_stream(rt);
  if (bias_ptr != NULL || res_ptr != NULL || kd->dense_gemm != 1 || (batch > 1 && (!batch_stride[0] || !batch_stride[1]))) return 0;
  void* h = parakeet_pool_blas(rt->pool);
  if (!h || (batch > 1 && !parakeet_blas.strided)) return 0;
  parakeet_cu_submit_pending_graph(rt);
  if (rt->compute_stream && parakeet_blas.set_stream) {
    parakeet_blas.set_stream(h, active_stream);
  }
  float alpha = 1, beta = 0;
  int rc = batch == 1
    ? parakeet_blas.sgemm(h, trans[1], trans[0], (int)n, (int)m, (int)k, &alpha,
                    ptr[1], ld[1], ptr[0], ld[0], &beta, ptr[2], ld[2])
    : parakeet_blas.strided(h, trans[1], trans[0], (int)n, (int)m, (int)k, &alpha,
                      ptr[1], ld[1], batch_stride[1], ptr[0], ld[0], batch_stride[0],
                      &beta, ptr[2], ld[2], batch_stride[2], (int)batch);
  if (rt->compute_stream && parakeet_blas.set_stream) {
    parakeet_blas.set_stream(h, rt->pool->stream);
  }
  if (rc) return 0;
  rt->vendor_calls++;
  return 1;
}

static void parakeet_pool_free_async_safe(parakeet_cu_rt* rt, CUdeviceptr dptr, int64_t cap) {
  if (!dptr) return;
  if (cap < 0) {
    parakeet_pool_free(rt->pool, dptr, cap);
    return;
  }
  int64_t want = cap;
  int b = parakeet_bucket_idx(cap, &want);
  if (rt->pool && b >= 0 && want == cap && rt->pool->buckets[b].count < PARAKEET_BUCKET_CAP) {
    parakeet_pool_free(rt->pool, dptr, cap);
    return;
  }
  if (g_drv.stream_sync) g_drv.stream_sync(parakeet_active_stream(rt));
  g_drv.mem_free(dptr);
}

static int parakeet_cu_scan_u32(
    CUstream stream, CUdeviceptr d_data, uint32_t len,
    CUdeviceptr d_sums1, uint32_t g1, CUdeviceptr d_sums2, uint32_t g2) {
  CUdeviceptr null_ptr = 0;
  if (g1 <= 1u) {
    void* a1[3] = { &d_data, &len, &null_ptr };
    return g_drv.launch(g_argsort.scan_blk_fn, 1u, 1u, 1u, 256u, 1u, 1u, 0u, stream, a1, NULL) == 0;
  }
  void* a1[3] = { &d_data, &len, &d_sums1 };
  if (g_drv.launch(g_argsort.scan_blk_fn, g1, 1u, 1u, 256u, 1u, 1u, 0u, stream, a1, NULL) != 0) return 0;
  if (g2 <= 1u) {
    void* a2[3] = { &d_sums1, &g1, &null_ptr };
    if (g_drv.launch(g_argsort.scan_blk_fn, 1u, 1u, 1u, 256u, 1u, 1u, 0u, stream, a2, NULL) != 0) return 0;
  } else {
    void* a2[3] = { &d_sums1, &g1, &d_sums2 };
    if (g_drv.launch(g_argsort.scan_blk_fn, g2, 1u, 1u, 256u, 1u, 1u, 0u, stream, a2, NULL) != 0) return 0;
    void* a3[3] = { &d_sums2, &g2, &null_ptr };
    if (g_drv.launch(g_argsort.scan_blk_fn, 1u, 1u, 1u, 256u, 1u, 1u, 0u, stream, a3, NULL) != 0) return 0;
    void* a4[3] = { &d_sums1, &g1, &d_sums2 };
    if (g_drv.launch(g_argsort.scan_add_fn, g2, 1u, 1u, 256u, 1u, 1u, 0u, stream, a4, NULL) != 0) return 0;
  }
  void* a5[3] = { &d_data, &len, &d_sums1 };
  return g_drv.launch(g_argsort.scan_add_fn, g1, 1u, 1u, 256u, 1u, 1u, 0u, stream, a5, NULL) == 0;
}

static int32_t parakeet_cu_run_argsort(
    parakeet_cu_rt* rt, const parakeet_argsort_dev_req* req, int64_t n, int64_t dtype) {
  if (!req || !req->data_b || !req->out_b || n < 1 || n > INT64_C(2000000000)) return 1;
  parakeet_buf* data_b = req->data_b;
  parakeet_buf* out_b = req->out_b;
  if (!data_b->data || data_b->nbytes <= 0 || !out_b->data || req->out_off < 0) return 1;
  if (out_b->nbytes < (req->out_off + n) * 8) return 1;
  int item = (dtype <= 2) ? 1 : ((dtype <= 4 || dtype == 11 || dtype == 12) ? 2 : ((dtype <= 6 || dtype == 9) ? 4 : 8));
  int64_t max_elems = data_b->nbytes / item;
  int64_t end_idx = req->data_off + (n - 1) * req->data_stride;
  if (req->data_off < 0 || req->data_off >= max_elems || end_idx < 0 || end_idx >= max_elems) return 1;

  uint64_t in_addr = (uint64_t)(uintptr_t)data_b->data;
  uint64_t out_addr = (uint64_t)(uintptr_t)out_b->data;
  int64_t in_fl = data_b->flags;
  int64_t out_fl = out_b->flags;
  if (data_b == out_b || in_addr == out_addr) return 1;
  if (!(in_fl & PARAKEET_DEV_ONLY_FLAG) && !(out_fl & PARAKEET_DEV_ONLY_FLAG)) {
    if (in_addr < out_addr + (uint64_t)out_b->nbytes && out_addr < in_addr + (uint64_t)data_b->nbytes) return 1;
  }

  parakeet_tbl_entry* e_in = parakeet_tbl_find(rt, in_addr, data_b->nbytes);
  parakeet_tbl_entry* e_out = parakeet_tbl_find(rt, out_addr, out_b->nbytes);
  int in_dev = (e_in != NULL) || ((in_fl & PARAKEET_DEV_ONLY_FLAG) != 0) || (in_addr >= UINT64_C(0x5000000000000000));
  int out_dev = (e_out != NULL) || ((out_fl & PARAKEET_DEV_ONLY_FLAG) != 0);
  if (!in_dev && !out_dev && n < 2048) return 1;

  if (e_in) {
    if (e_in->nbytes != data_b->nbytes || e_in->invalidated) return 1;
  } else {
    if (in_addr >= UINT64_C(0x5000000000000000) && !(in_fl & PARAKEET_DEV_ONLY_FLAG)) return 1;
    if (!(in_fl & (6 | PARAKEET_DEV_ONLY_FLAG)) && parakeet_tbl_has_overlap(rt, in_addr, data_b->nbytes)) return 1;
  }
  if (e_out) {
    if (e_out->nbytes != out_b->nbytes || e_out->invalidated) return 1;
  } else {
    if (out_addr >= UINT64_C(0x5000000000000000) && !(out_fl & PARAKEET_DEV_ONLY_FLAG)) return 1;
    if (!(out_fl & (6 | PARAKEET_DEV_ONLY_FLAG)) && parakeet_tbl_has_overlap(rt, out_addr, out_b->nbytes)) return 1;
  }

  parakeet_cu_submit_pending_graph(rt);
  if (rt->gmode != 0) parakeet_cu_abort_graph(rt);
  parakeet_s1_dag_barrier(rt);
  CUstream stream = parakeet_active_stream(rt);

  /* Resolve out_b on GPU */
  CUdeviceptr out_dptr = 0;
  if (e_out) {
    out_dptr = e_out->dptr;
  } else {
    int64_t ocap = 0;
    out_dptr = parakeet_pool_alloc(rt, out_b->nbytes, &ocap, 0);
    if (!out_dptr) return 1;
    if ((out_fl & 4) && (req->out_off > 0 || out_b->nbytes > n * 8)) {
      g_drv.memset_async(out_dptr, 0, (size_t)out_b->nbytes, stream);
    } else if (!(out_fl & (6 | PARAKEET_DEV_ONLY_FLAG)) && (req->out_off > 0 || out_b->nbytes > n * 8)) {
      g_drv.htod_async(out_dptr, (const void*)(uintptr_t)out_addr, (size_t)out_b->nbytes, stream);
      rt->uploads++;
      rt->upload_bytes += out_b->nbytes;
    }
    e_out = parakeet_tbl_insert(rt, out_addr, out_b->nbytes);
    if (!e_out) {
      parakeet_pool_free_async_safe(rt, out_dptr, ocap);
      return 1;
    }
    e_out->dptr = out_dptr;
    e_out->logical_id = rt->next_logical_id++;
    e_out->nbytes = out_b->nbytes;
    e_out->cap = ocap;
    e_out->pinned = 0;
    e_out->dirty = 1;
    e_out->invalidated = 0;
    e_out->pin_idx = -1;
    e_out->from_arena = 0;
  }
  CUdeviceptr out_dptr_eff = out_dptr + (CUdeviceptr)(req->out_off * 8);

  if (n == 1) {
    if (g_drv.memset_async(out_dptr_eff, 0, 8, stream) != 0) return 1;
    if (out_fl & 14) out_b->flags = out_fl & ~14;
    e_out->dirty = 1;
    rt->launches++;
    return 0;
  }

  /* Resolve data_b on GPU */
  CUdeviceptr in_dptr = 0;
  if (e_in) {
    in_dptr = e_in->dptr;
  } else {
    int64_t icap = 0;
    in_dptr = parakeet_pool_alloc(rt, data_b->nbytes, &icap, 0);
    if (!in_dptr) return 1;
    if (in_fl & 4) {
      g_drv.memset_async(in_dptr, 0, (size_t)data_b->nbytes, stream);
    } else if (!(in_fl & (2 | PARAKEET_DEV_ONLY_FLAG))) {
      g_drv.htod_async(in_dptr, (const void*)(uintptr_t)in_addr, (size_t)data_b->nbytes, stream);
      rt->uploads++;
      rt->upload_bytes += data_b->nbytes;
    }
    e_in = parakeet_tbl_insert(rt, in_addr, data_b->nbytes);
    if (!e_in) {
      parakeet_pool_free_async_safe(rt, in_dptr, icap);
      return 1;
    }
    e_in->dptr = in_dptr;
    e_in->logical_id = rt->next_logical_id++;
    e_in->nbytes = data_b->nbytes;
    e_in->cap = icap;
    e_in->pinned = 0;
    e_in->dirty = (in_fl & 4) ? 1 : 0;
    e_in->invalidated = 0;
    e_in->pin_idx = -1;
    e_in->from_arena = 0;
  }
  if (in_fl & 14) data_b->flags = in_fl & ~14;
  if (out_fl & 14) out_b->flags = out_fl & ~14;

  uint32_t un = (uint32_t)n;
  uint32_t nblocks = (un + 2047u) / 2048u;
  uint32_t hist_len = 256u * nblocks;
  uint32_t g1 = (hist_len + 1023u) / 1024u;
  uint32_t g2 = (g1 > 1u) ? ((g1 + 1023u) / 1024u) : 0u;
  if (g2 > 1024u) return 1;

  CUdeviceptr d_ka = 0, d_kb = 0, d_ia = 0, d_ib = 0, d_diff = 0, d_hist = 0, d_s1 = 0, d_s2 = 0;
  int64_t c_ka = 0, c_kb = 0, c_ia = 0, c_ib = 0, c_diff = 0, c_hist = 0, c_s1 = 0, c_s2 = 0;
  int ok = 0;

  d_ka = parakeet_pool_alloc(rt, n * 8, &c_ka, 0);
  d_diff = parakeet_pool_alloc(rt, 8, &c_diff, 0);
  if (!d_ka || !d_diff) goto cleanup;

  if (g_drv.memset_async(d_diff, 0, 8, stream) != 0) goto cleanup;
  {
    int64_t doff = req->data_off;
    int64_t dstr = req->data_stride;
    int32_t dt32 = (int32_t)dtype;
    void* iargs[7] = { &in_dptr, &doff, &dstr, &dt32, &un, &d_ka, &d_diff };
    if (g_drv.launch(g_argsort.init_fn, nblocks, 1u, 1u, 256u, 1u, 1u, 0u, stream, iargs, NULL) != 0) goto cleanup;
  }
  uint64_t diff_mask = 0;
  parakeet_sync_and_dtoh(rt, &diff_mask, d_diff, 8);

  int active[8];
  int n_active = 0;
  for (int b = 0; b < item; ++b) {
    if ((diff_mask >> (b * 8)) & UINT64_C(0xFF)) active[n_active++] = b;
  }
  if (n_active == 0) {
    void* zargs[2] = { &out_dptr_eff, &un };
    if (g_drv.launch(g_argsort.iota_fn, nblocks, 1u, 1u, 256u, 1u, 1u, 0u, stream, zargs, NULL) != 0) goto cleanup;
    ok = 1;
    goto cleanup;
  }

  d_hist = parakeet_pool_alloc(rt, (int64_t)hist_len * 4, &c_hist, 0);
  if (!d_hist) goto cleanup;
  if (g1 > 1u) {
    d_s1 = parakeet_pool_alloc(rt, (int64_t)g1 * 4, &c_s1, 0);
    if (!d_s1) goto cleanup;
  }
  if (g2 > 1u) {
    d_s2 = parakeet_pool_alloc(rt, (int64_t)g2 * 4, &c_s2, 0);
    if (!d_s2) goto cleanup;
  }
  if (n_active >= 2) {
    d_kb = parakeet_pool_alloc(rt, n * 8, &c_kb, 0);
    d_ia = parakeet_pool_alloc(rt, n * 4, &c_ia, 0);
    if (!d_kb || !d_ia) goto cleanup;
  }
  if (n_active >= 3) {
    d_ib = parakeet_pool_alloc(rt, n * 4, &c_ib, 0);
    if (!d_ib) goto cleanup;
  }

  {
    CUdeviceptr ksrc = d_ka, kdst = d_kb;
    CUdeviceptr isrc = d_ib, idst = d_ia;
    for (int ap = 0; ap < n_active; ++ap) {
      uint32_t shift = (uint32_t)(active[ap] * 8);
      int32_t is_first = (ap == 0) ? 1 : 0;
      int32_t is_last = (ap == n_active - 1) ? 1 : 0;
      void* hargs[5] = { &ksrc, &un, &shift, &nblocks, &d_hist };
      if (g_drv.launch(g_argsort.hist8_fn, nblocks, 1u, 1u, 256u, 1u, 1u, 0u, stream, hargs, NULL) != 0) goto cleanup;
      if (!parakeet_cu_scan_u32(stream, d_hist, hist_len, d_s1, g1, d_s2, g2)) goto cleanup;
      void* sargs[11] = {
        &ksrc, &kdst, &isrc, &idst, &out_dptr_eff, &d_hist,
        &un, &shift, &nblocks, &is_first, &is_last
      };
      if (g_drv.launch(g_argsort.scatter8_fn, nblocks, 1u, 1u, 256u, 1u, 1u, 0u, stream, sargs, NULL) != 0) goto cleanup;
      CUdeviceptr tk = ksrc; ksrc = kdst; kdst = tk;
      CUdeviceptr ti = isrc; isrc = idst; idst = ti;
    }
  }
  ok = 1;

cleanup:
  parakeet_pool_free_async_safe(rt, d_s2, c_s2);
  parakeet_pool_free_async_safe(rt, d_s1, c_s1);
  parakeet_pool_free_async_safe(rt, d_hist, c_hist);
  parakeet_pool_free_async_safe(rt, d_ib, c_ib);
  parakeet_pool_free_async_safe(rt, d_ia, c_ia);
  parakeet_pool_free_async_safe(rt, d_kb, c_kb);
  parakeet_pool_free_async_safe(rt, d_diff, c_diff);
  parakeet_pool_free_async_safe(rt, d_ka, c_ka);
  if (ok) {
    e_out->dirty = 1;
    rt->launches++;
    return 0;
  }
  return 1;
}

PARAKEET_EXPORT void parakeet_cu_set_argsort_fns(
    void* init_fn, void* iota_fn, void* hist8_fn,
    void* scan_blk_fn, void* scan_add_fn, void* scatter8_fn) {
  pthread_mutex_lock(&g_init_mu);
  if (init_fn && iota_fn && hist8_fn && scan_blk_fn && scan_add_fn && scatter8_fn) {
    g_argsort.init_fn = init_fn;
    g_argsort.iota_fn = iota_fn;
    g_argsort.hist8_fn = hist8_fn;
    g_argsort.scan_blk_fn = scan_blk_fn;
    g_argsort.scan_add_fn = scan_add_fn;
    g_argsort.scatter8_fn = scatter8_fn;
    g_argsort.ready = 1;
  } else {
    g_argsort.ready = -1;
  }
  pthread_mutex_unlock(&g_init_mu);
}

PARAKEET_EXPORT int32_t parakeet_cu_dispatch(int32_t kernel, void* ctx, int64_t total, int64_t nchunks) {
  parakeet_cu_rt* rt = &t_rt;
  if (!rt->active || !g_drv.ready) {
    parakeet_py_fallback_fn fb = g_drv.default_fallback ? g_drv.default_fallback : rt->py_fallback;
    return fb ? fb(kernel, ctx, total, nchunks) : 1;
  }

  /* Control messages: -1 flush, -2 forget, -3 sync read, -4 sync write, -5 rekey dev-only to host, -7 submit pending graph, -8 GPU radix argsort, -9 lazy CPU fallback */
  if (kernel < 0) {
    if (kernel == -9) {
      int32_t sk = (int32_t)total;
      if (sk >= 0 && sk < rt->n_kernels && rt->descs && rt->descs[sk].cpu_fallback_fn) {
        return ((int32_t (*)(void*, int64_t))rt->descs[sk].cpu_fallback_fn)(ctx, nchunks);
      }
      return rt->py_fallback ? rt->py_fallback(kernel, ctx, total, nchunks) : 1;
    }
    if (kernel == -8) {
      if (g_argsort.ready == 0 && rt->py_fallback) {
        rt->py_fallback(-8, NULL, 0, 0);
      }
      if (g_argsort.ready != 1) return 1;
      if (rt->py_cache_nonempty) {
        return rt->py_fallback ? rt->py_fallback(-8, ctx, total, nchunks) : 1;
      }
      return parakeet_cu_run_argsort(rt, (const parakeet_argsort_dev_req*)ctx, total, nchunks);
    }
    if (kernel == -7) {
      if (!rt->graph_submitted_end) {
        parakeet_cu_submit_pending_graph(rt);
        rt->graph_submitted_end = 1;
      }
      return 0;
    }
    if (kernel == -2) {
      uint64_t addr = (uint64_t)(uintptr_t)ctx;
      if (addr >= PARAKEET_SYNTH_BASE && rt->arena_plan && rt->arena_plan->state == 0) {
        int32_t slot = (int32_t)((addr >> 24) & UINT64_C(0xFFFFFFFF));
        if (slot >= 0 && slot < PARAKEET_MAX_SLOTS && rt->arena_plan->slot_seen[slot]) {
          rt->arena_plan->last_use[slot] = rt->op_idx;
          rt->arena_plan->slot_forgotten[slot] = 1;
        }
      }
      parakeet_tbl_entry* e = parakeet_tbl_find_unpinned(rt, addr);
      if (e && !e->pinned) {
        if (!e->from_arena) parakeet_pool_free(rt->pool, e->dptr, e->cap);
        e->dptr = 0;
        e->from_arena = 0;
        e->occupied = 2;
      }
      if (rt->py_cache_nonempty) return rt->py_fallback(kernel, ctx, total, nchunks);
      return 0;
    }
    if (kernel == -5) {
      /* Materialize PARAKEET_DEV_ONLY buffer into newly allocated host memory */
      uint64_t old_synth = (uint64_t)(uintptr_t)ctx;
      uint64_t new_host = (uint64_t)total;
      int64_t nbytes = nchunks;
      parakeet_cu_submit_pending_graph(rt);
      parakeet_s1_dag_barrier(rt);
      parakeet_tbl_entry* e = parakeet_tbl_find_unpinned(rt, old_synth);
      if (e && !e->pinned) {
        if (e->dirty && e->dptr && e->nbytes > 0) {
          size_t cp = (size_t)(nbytes < e->nbytes ? nbytes : e->nbytes);
          parakeet_sync_and_dtoh(rt, (void*)(uintptr_t)new_host, e->dptr, cp);
          rt->downloads++;
          rt->download_bytes += (int64_t)cp;
          e->dirty = 0;
        }
        if (!e->from_arena) {
          CUdeviceptr dptr = e->dptr;
          uint64_t old_lid = e->logical_id;
          int64_t cap = e->cap;
          int64_t enb = e->nbytes;
          e->dptr = 0;
          e->occupied = 2;
          parakeet_tbl_entry* ne = parakeet_tbl_insert(rt, new_host, enb);
          if (ne) {
            ne->dptr = dptr;
            ne->logical_id = old_lid;
            ne->nbytes = enb;
            ne->cap = cap;
            ne->pinned = 0;
            ne->dirty = 0;
            ne->invalidated = 0;
            ne->pin_idx = -1;
            ne->from_arena = 0;
          } else {
            parakeet_pool_free(rt->pool, dptr, cap);
          }
        } else {
          e->dptr = 0;
          e->from_arena = 0;
          e->occupied = 2;
        }
      }
      if (rt->py_cache_nonempty) return rt->py_fallback(kernel, ctx, total, nchunks);
      return 0;
    }
    if (kernel == -11) {
      /* Scalar element read [byte_off, byte_off + nbytes) without full-buffer D2H or host materialization. */
      typedef struct { void* buf_data; int64_t byte_off; void* dst; int64_t nbytes; } parakeet_read_elem_req_;
      const parakeet_read_elem_req_* req = (const parakeet_read_elem_req_*)ctx;
      if (!req || !req->buf_data || !req->dst || req->byte_off < 0 || req->nbytes <= 0) return 1;
      parakeet_cu_submit_pending_graph(rt);
      parakeet_s1_dag_barrier(rt);
      if (rt->pending_err_count > 0 && parakeet_cu_check_errs_inline(rt)) {
        return rt->py_fallback(-1, ctx, 0, 0);
      }
      uint64_t base_addr = (uint64_t)(uintptr_t)req->buf_data;
      uint64_t req_addr = base_addr + (uint64_t)req->byte_off;
      uint64_t req_end = req_addr + (uint64_t)req->nbytes;
      for (int k = 0; k < rt->n_used; ++k) {
        parakeet_tbl_entry* e = &rt->tbl[rt->used_slots[k]];
        if (e->occupied != 1 || e->invalidated || !e->dptr || e->nbytes <= 0) continue;
        if (e->host_addr <= req_addr && req_end <= e->host_addr + (uint64_t)e->nbytes) {
          if (e->dirty || e->host_addr >= PARAKEET_SYNTH_BASE) {
            uint64_t dev_off = req_addr - e->host_addr;
            parakeet_sync_and_dtoh(rt, req->dst, e->dptr + (CUdeviceptr)dev_off, (size_t)req->nbytes);
            rt->downloads++;
            rt->download_bytes += req->nbytes;
            return 0;
          }
          memcpy(req->dst, (const void*)(uintptr_t)req_addr, (size_t)req->nbytes);
          return 0;
        }
      }
      if (rt->py_cache_nonempty) {
        return rt->py_fallback(kernel, ctx, total, nchunks);
      }
      if (base_addr < PARAKEET_SYNTH_BASE) {
        memcpy(req->dst, (const void*)(uintptr_t)req_addr, (size_t)req->nbytes);
        return 0;
      }
      return 1;
    }
    if (kernel == -3 || kernel == -4) {
      /* Segment boundary: submit pending CUDA graph before reading/invalidating on host */
      parakeet_cu_submit_pending_graph(rt);
      parakeet_s1_dag_barrier(rt);
      if (rt->pending_err_count > 0 && parakeet_cu_check_errs_inline(rt)) {
        return rt->py_fallback(-1, ctx, 0, 0);
      }
      uint64_t addr = (uint64_t)(uintptr_t)ctx;
      int64_t nbytes = total;
      if (nbytes > 0) {
        uint64_t end = addr + (uint64_t)nbytes;
        int is_write = (kernel == -4);
        int hit_pinned_write = 0;
        for (int k = 0; k < rt->n_used; ++k) {
          parakeet_tbl_entry* e = &rt->tbl[rt->used_slots[k]];
          if (e->occupied != 1 || e->invalidated || e->host_addr >= PARAKEET_SYNTH_BASE) continue;
          if (e->host_addr < end && addr < e->host_addr + (uint64_t)e->nbytes) {
            if (e->dirty && e->dptr && e->nbytes > 0) {
              parakeet_sync_and_dtoh(rt, (void*)(uintptr_t)e->host_addr, e->dptr, (size_t)e->nbytes);
              rt->downloads++;
              rt->download_bytes += e->nbytes;
              e->dirty = 0;
            }
            if (is_write) {
              if (e->pinned) {
                e->invalidated = 1;
                hit_pinned_write = 1;
              } else {
                if (!e->from_arena) parakeet_pool_free(rt->pool, e->dptr, e->cap);
                e->dptr = 0;
                e->from_arena = 0;
                e->occupied = 2;
              }
            }
          }
        }
        if (hit_pinned_write || rt->py_cache_nonempty) {
          return rt->py_fallback(kernel, ctx, total, nchunks);
        }
      }
      return 0;
    }
    /* kernel == -1: full flush */
    parakeet_s1_dag_barrier(rt);
    parakeet_cu_flush_to_host_internal(rt, 1);
    return rt->py_fallback(kernel, ctx, total, nchunks);
  }

  /* Normal kernel launch fast path */
  if (kernel < rt->n_kernels && rt->descs && rt->descs[kernel].cpu_only) {
    return 1;
  }
  if (kernel >= rt->n_kernels || !rt->descs ||
      (!rt->descs[kernel].cu_fn && !rt->descs[kernel].dense_gemm && rt->descs[kernel].n_variants <= 0) ||
      rt->py_cache_nonempty) {
    return parakeet_cu_fallback_with_flush(rt, kernel, ctx, total, nchunks, rt->py_cache_nonempty ? 1 : 2, 0);
  }

  const parakeet_cu_kdesc* kd = &rt->descs[kernel];

  parakeet_cu_resolve_gplan(rt);
  rt->op_idx++;
  char* raw = (char*)ctx;
  int n_bufs = kd->n_bufs;
  parakeet_buf* pks[PARAKEET_MAX_BUFS];
  uint64_t addrs[PARAKEET_MAX_BUFS];
  int64_t sizes[PARAKEET_MAX_BUFS];
  int64_t orig_flags[PARAKEET_MAX_BUFS];

  int disjoint = 1;
  for (int i = 0; i < n_bufs; ++i) {
    parakeet_buf* pk = *(parakeet_buf**)(raw + kd->buf_offsets[i]);
    if (!pk || pk->nbytes <= 0 || !pk->data) { disjoint = 0; break; }
    pks[i] = pk;
    addrs[i] = (uint64_t)(uintptr_t)pk->data;
    sizes[i] = pk->nbytes;
    orig_flags[i] = pk->flags;
    if (!(orig_flags[i] & PARAKEET_DEV_ONLY_FLAG)) {
      uint64_t e0 = addrs[i] + (uint64_t)sizes[i];
      for (int j = 0; j < i; ++j) {
        if (orig_flags[j] & PARAKEET_DEV_ONLY_FLAG) continue;
        if (addrs[i] < addrs[j] + (uint64_t)sizes[j] && addrs[j] < e0) {
          if (kd->buf_written[i] || kd->buf_written[j]) {
            disjoint = 0;
            break;
          }
        }
      }
      if (!disjoint) break;
    } else {
      for (int j = 0; j < i; ++j) {
        if (addrs[i] == addrs[j] && (kd->buf_written[i] || kd->buf_written[j])) { disjoint = 0; break; }
      }
      if (!disjoint) break;
    }
  }
  if (!disjoint) {
    return parakeet_cu_fallback_with_flush(rt, kernel, ctx, total, nchunks, 3, 0);
  }

  /* Verify all buffers can be resolved in C before mutating anything */
  CUdeviceptr dptrs[PARAKEET_MAX_BUFS];
  parakeet_tbl_entry* found[PARAKEET_MAX_BUFS];
  for (int i = 0; i < n_bufs; ++i) {
    parakeet_tbl_entry* e = parakeet_tbl_find(rt, addrs[i], sizes[i]);
    if (e) {
      if (e->nbytes != sizes[i] || e->invalidated) {
        return parakeet_cu_fallback_with_flush(rt, kernel, ctx, total, nchunks, 4, 0);
      }
      found[i] = e;
    } else {
      if (!(orig_flags[i] & (6 | PARAKEET_DEV_ONLY_FLAG)) && parakeet_tbl_has_overlap(rt, addrs[i], sizes[i])) {
        return parakeet_cu_fallback_with_flush(rt, kernel, ctx, total, nchunks, 5, 0);
      }
      if (!(orig_flags[i] & PARAKEET_DEV_ONLY_FLAG)) {
        uint64_t e0 = addrs[i] + (uint64_t)sizes[i];
        for (int j = 0; j < i; ++j) {
          if (found[j] == NULL && !(orig_flags[j] & PARAKEET_DEV_ONLY_FLAG)) {
            if (addrs[i] < addrs[j] + (uint64_t)sizes[j] && addrs[j] < e0 &&
                (addrs[i] != addrs[j] || sizes[i] != sizes[j])) {
              return parakeet_cu_fallback_with_flush(rt, kernel, ctx, total, nchunks, 3, 0);
            }
          }
        }
      }
      found[i] = NULL;
    }
  }

  /* Acquire GPU pointers for every buffer */
  parakeet_s1_ref s1_refs[PARAKEET_MAX_BUFS + 2];
  for (int i = 0; i < n_bufs; ++i) {
    int64_t fl = orig_flags[i];
    int w = kd->buf_written[i];
    int is_dev_only = (fl & PARAKEET_DEV_ONLY_FLAG) != 0;
    int32_t raw_slot = is_dev_only ? (int32_t)((addrs[i] >> 24) & UINT64_C(0xFFFFFF)) : -1;
    int32_t dev_slot = (raw_slot >= 0 && raw_slot < PARAKEET_MAX_SLOTS) ? raw_slot : -1;
    if (is_dev_only && rt->arena_plan && rt->arena_plan->state == 0 && dev_slot >= 0 && dev_slot < PARAKEET_MAX_SLOTS) {
      if (!rt->arena_plan->slot_seen[dev_slot]) {
        rt->arena_plan->slot_seen[dev_slot] = 1;
        rt->arena_plan->first_use[dev_slot] = rt->op_idx;
        rt->arena_plan->last_use[dev_slot] = rt->op_idx;
        rt->arena_plan->slot_nbytes[dev_slot] = sizes[i];
        if (dev_slot + 1 > rt->arena_plan->n_slots) rt->arena_plan->n_slots = dev_slot + 1;
        if (rt->s1_dag && rt->s1_dag->enabled) {
          memset(rt->s1_dag->slot_uses[dev_slot], 0, sizeof(rt->s1_dag->slot_uses[dev_slot]));
        }
      } else {
        rt->arena_plan->last_use[dev_slot] = rt->op_idx;
        if (sizes[i] > rt->arena_plan->slot_nbytes[dev_slot]) rt->arena_plan->slot_nbytes[dev_slot] = sizes[i];
      }
      if (rt->s1_dag && rt->s1_dag->enabled && !rt->s1_dag->overflow) {
        int32_t op0 = rt->op_idx - 1;
        if (op0 >= 0 && op0 < PARAKEET_DAG_MAX_OPS) {
          rt->s1_dag->slot_uses[dev_slot][op0 >> 6] |= (UINT64_C(1) << (op0 & 63));
        } else {
          rt->s1_dag->overflow = 1;
        }
      }
    }

    if (fl & 14) pks[i]->flags = fl & ~14;
    parakeet_tbl_entry* e = found[i];
    if (!e) {
      /* Deduplicate identical read-only unpinned inputs (e.g. f(x, x)) uploaded by an earlier operand */
      e = parakeet_tbl_find(rt, addrs[i], sizes[i]);
    }
    if (e) {
      if (w) e->dirty = 1;
      dptrs[i] = e->dptr;
      if (e->pinned) {
        s1_refs[i].key = (uint64_t)e->dptr;
        s1_refs[i].size = e->nbytes;
        s1_refs[i].pinned = 1;
      } else {
        s1_refs[i].key = e->logical_id;
        s1_refs[i].size = 0;
        s1_refs[i].pinned = 0;
      }
      s1_refs[i].written = (uint8_t)(w ? 1 : 0);
    } else {
      CUdeviceptr dptr = 0;
      int64_t cap = 0;
      int from_arena = 0;
      if (is_dev_only && rt->arena_plan && rt->arena_plan->state == 1 && rt->pool && rt->pool->arena_dptr &&
          dev_slot >= 0 && dev_slot < rt->arena_plan->n_slots &&
          rt->arena_plan->slot_off[dev_slot] >= 0 && sizes[i] <= rt->arena_plan->slot_nbytes[dev_slot]) {
        CUdeviceptr cand = rt->pool->arena_dptr + (CUdeviceptr)rt->arena_plan->slot_off[dev_slot];
        if (!parakeet_tbl_dptr_overlaps_live(rt, cand, sizes[i])) {
          dptr = cand;
          cap = sizes[i];
          from_arena = 1;
          rt->arena_hits++;
        } else {
          /* Live overlap with another active buffer: invalidate stale arena plan and fall back to pool */
          rt->arena_plan->state = 0;
          if (rt->gmode != 0) parakeet_cu_abort_graph(rt);
        }
      }
      if (!from_arena) {
        if (is_dev_only && rt->arena_plan && rt->arena_plan->state == 1 &&
            dev_slot >= 0 && dev_slot < PARAKEET_MAX_SLOTS && sizes[i] > rt->arena_plan->slot_nbytes[dev_slot]) {
          /* Shape grew beyond packed arena: re-record next step */
          rt->arena_plan->state = 0;
          if (rt->gmode != 0) parakeet_cu_abort_graph(rt);
        }
        uint64_t want_tag = 0;
        if (rt->call_key) {
          uint64_t site_id = (dev_slot >= 0)
            ? (uint64_t)(dev_slot + 1)
            : ((UINT64_C(1) << 32) | ((uint64_t)rt->op_idx << 8) | (uint64_t)i);
          want_tag = (rt->call_key ^ (site_id * UINT64_C(0x9e3779b97f4a7c15))) | UINT64_C(1);
        }
        dptr = parakeet_pool_alloc(rt, sizes[i], &cap, want_tag);
        if (!dptr) {
          return parakeet_cu_fallback_with_flush(rt, kernel, ctx, total, nchunks, 6, 0);
        }
      }
      if (fl & 4) {
        parakeet_cu_emit_memset(rt, dptr, (size_t)sizes[i]);
      } else if (!(fl & 2) && !is_dev_only) {
        if (rt->gmode != 0) parakeet_cu_abort_graph(rt);
        g_drv.htod_async(dptr, (const void*)(uintptr_t)addrs[i], (size_t)sizes[i], parakeet_active_stream(rt));
        rt->uploads++;
        rt->upload_bytes += sizes[i];
      }
      parakeet_tbl_entry* ne = parakeet_tbl_insert(rt, addrs[i], sizes[i]);
      if (!ne) {
        if (!from_arena) parakeet_pool_free(rt->pool, dptr, cap);
        return parakeet_cu_fallback_with_flush(rt, kernel, ctx, total, nchunks, 7, 0);
      }
      ne->dptr = dptr;
      ne->logical_id = rt->next_logical_id++;
      ne->nbytes = sizes[i];
      ne->cap = cap;
      ne->pinned = 0;
      ne->dirty = (w || (fl & 4)) ? 1 : 0;
      ne->invalidated = 0;
      ne->pin_idx = -1;
      ne->from_arena = from_arena;
      dptrs[i] = dptr;
      s1_refs[i].key = ne->logical_id;
      s1_refs[i].size = 0;
      s1_refs[i].pinned = 0;
      s1_refs[i].written = (uint8_t)((w || (fl & 4)) ? 1 : 0);
    }
  }

  /* Compute grid, block, k_total, k_csize (including Multi-Tile WMMA & Lock-Free Split-K) */
  int64_t k_total = total;
  int64_t k_csize = 1;
  int64_t grid = 1;
  int32_t block = kd->block_threads;
  int32_t smem_bytes = kd->dynamic_smem_bytes;
  void* launch_fn = kd->cu_fn;
  int use_lockfree_sk = 0;
  int64_t lf_sk = 1;
  int64_t lf_numel = 0;
  CUdeviceptr lf_orig_out = 0;
  int lf_ob = -1;
  int64_t tiled_nb_m = 0;
  int64_t tiled_nb_n = 0;
  int64_t tiled_batch = 1;
  int64_t tiled_sk = 1;
  int64_t tiled_M = 0;
  int64_t tiled_N = 0;
  int selected_best_v = -1;
  CUdeviceptr work_ctr_dptr = 0;

  if (kd->is_tiled) {
    int64_t dims[PARAKEET_MAX_DIMS];
    for (int d = 0; d < kd->n_dims; ++d) {
      dims[d] = kd->dim_is_var[d] ? *(int64_t*)(raw + kd->dim_val[d]) : kd->dim_val[d];
      if (dims[d] <= 0) return 0;
    }
    int64_t batch = 1;
    for (int d = 0; d < kd->n_dims - 2; ++d) batch *= dims[d];
    int64_t M = dims[kd->n_dims - 2];
    int64_t N = dims[kd->n_dims - 1];
    int64_t K = (kd->split_k_enabled || kd->dense_gemm)
                    ? (kd->split_k_dim_is_var ? *(int64_t*)(raw + kd->split_k_dim_val) : kd->split_k_dim_val)
                    : 0;
    if (parakeet_dense_gemm(rt, kd, raw, dptrs, sizes, dims, batch, M, N, K)) {
      rt->launches++;
      if (rt->s1_dag && rt->s1_dag->enabled && !rt->s1_dag->overflow) {
        if (g_drv.has_child_graphs && rt->pool && rt->pool->lt_workspace && n_bufs < PARAKEET_MAX_BUFS) {
          s1_refs[n_bufs].key = (uint64_t)rt->pool->lt_workspace;
          s1_refs[n_bufs].size = (int64_t)PARAKEET_LT_WORKSPACE;
          s1_refs[n_bufs].pinned = 1;
          s1_refs[n_bufs].written = 1;
          parakeet_s1_dag_record_op(rt, rt->op_idx - 1, 0, 0, 0, s1_refs, n_bufs + 1);
        } else {
          parakeet_s1_dag_record_op(rt, rt->op_idx - 1, 1, 0, 0, s1_refs, n_bufs);
          parakeet_s1_dag_barrier(rt);
        }
      }
      return 0;
    }
    int ob = kd->split_k_out_buf;
    int64_t ob_nbytes = 0;
    int64_t ob_flags = 0;
    if (ob >= 0 && ob < n_bufs) {
      ob_nbytes = sizes[ob];
      ob_flags = orig_flags[ob];
    } else if (ob == -2 && kd->split_k_out_mask) {
      int all_fresh = 1;
      for (int b = 0; b < n_bufs && b < 64; ++b) {
        if (kd->split_k_out_mask & (1ULL << b)) {
          ob_nbytes += sizes[b];
          if (!(orig_flags[b] & 6)) all_fresh = 0;
        }
      }
      ob_flags = all_fresh ? 2 : 0;
    }

    int64_t sk = 1;
    int lf = 0;
    int best_v = -1;
    int32_t sel_ctas = 1;
    int use_work_ctr = 0;
    parakeet_select_tiled_variant(
        kd, rt->sm_count, rt->l2_bytes, rt->smem_per_sm, rt->regs_per_sm, rt->max_threads_per_sm,
        batch, M, N, K, ob_nbytes, ob_flags,
        (rt->splitk_reduce_fn != NULL && rt->pool != NULL) ? 1 : 0,
        &launch_fn, &block, &smem_bytes, &grid, &sk, &lf, &best_v, &sel_ctas, &use_work_ctr);
    (void)sel_ctas;
    if (grid <= 0) return 0;
    {
      int32_t eff_bm = (kd->n_variants > 0 && best_v >= 0 && best_v < kd->n_variants) ? kd->var_bm[best_v] : kd->bm;
      int32_t eff_bn = (kd->n_variants > 0 && best_v >= 0 && best_v < kd->n_variants) ? kd->var_bn[best_v] : kd->bn;
      tiled_nb_m = eff_bm > 0 ? ((M + eff_bm - 1) / eff_bm) : 0;
      tiled_nb_n = eff_bn > 0 ? ((N + eff_bn - 1) / eff_bn) : 0;
      tiled_batch = batch;
      tiled_sk = sk;
      tiled_M = M;
      tiled_N = N;
      selected_best_v = best_v;
    }
    if (!launch_fn) {
      if (rt->gmode == 1) {
        parakeet_cu_abort_graph(rt);
        if (rt->gplan) rt->gplan->ready = 0; /* retry graph capture once lazy variant is compiled */
      }
      if (rt->py_fallback && rt->py_fallback(-10, (void*)(uintptr_t)kernel, (int64_t)best_v, 0) == 0) {
        const parakeet_cu_kdesc* kd_ref = &rt->descs[kernel];
        launch_fn = (kd_ref->n_variants > 0 && best_v >= 0 && best_v < kd_ref->n_variants)
                        ? kd_ref->var_fn[best_v]
                        : kd_ref->cu_fn;
      }
      if (!launch_fn) {
        return parakeet_cu_fallback_with_flush(rt, kernel, ctx, total, nchunks, 2, 0);
      }
    }

    if (sk > 1 && ob >= 0 && ob < n_bufs) {
      int64_t ws_need = sk * batch * M * N * 4;
      if (lf && rt->gmode != 0 && (!rt->pool->sk_ws_dptr || ws_need > rt->pool->sk_ws_cap)) {
        parakeet_gplan* gp = rt->gplan;
        parakeet_cu_abort_graph(rt);
        if (gp) gp->ready = 0; /* retry graph capture once sk_ws is grown */
      }
      if (lf && parakeet_pool_ensure_sk_ws(rt->pool, ws_need)) {
        use_lockfree_sk = 1;
        lf_sk = sk;
        lf_numel = batch * M * N;
        lf_ob = ob;
        lf_orig_out = dptrs[ob];
        dptrs[ob] = rt->pool->sk_ws_dptr;
        k_csize = -sk;
      } else {
        int64_t atom_sk = sk > 16 ? 16 : sk;
        int64_t base_blocks = grid / sk;
        grid = base_blocks * atom_sk;
        tiled_sk = atom_sk;
        if (!(orig_flags[ob] & 4)) {
          parakeet_cu_emit_memset(rt, dptrs[ob], (size_t)sizes[ob]);
        }
        k_csize = atom_sk;
      }
    } else if (sk > 1 && ob == -2 && kd->split_k_out_mask) {
      int64_t atom_sk = sk > 16 ? 16 : sk;
      int64_t base_blocks = grid / sk;
      grid = base_blocks * atom_sk;
      tiled_sk = atom_sk;
      for (int b = 0; b < n_bufs && b < 64; ++b) {
        if ((kd->split_k_out_mask & (1ULL << b)) && !(orig_flags[b] & 4)) {
          parakeet_cu_emit_memset(rt, dptrs[b], (size_t)sizes[b]);
        }
      }
      k_csize = atom_sk;
    } else if (use_work_ctr) {
      parakeet_cu_resolve_gplan(rt);
      work_ctr_dptr = parakeet_rt_ensure_work_counter(rt);
      if (work_ctr_dptr != 0) {
        CUresult mrc = parakeet_cu_emit_memset(rt, work_ctr_dptr, 4);
        if (mrc != 0) {
          if (rt->gmode != 0) parakeet_cu_abort_graph(rt);
          if (!g_drv.memset_async || g_drv.memset_async(work_ctr_dptr, 0, 4, parakeet_active_stream(rt)) != 0) {
            work_ctr_dptr = 0;
          }
        }
      }
    }
  } else {
    int64_t n;
    if (kd->is_map == 2) {
      int64_t t4 = total >= 131072 ? ((total + 3) / 4) : total;
      n = t4 < (1LL << 24) ? t4 : (1LL << 24);
    } else if (kd->is_map) {
      n = total < (1LL << 24) ? total : (1LL << 24);
    } else {
      n = nchunks;
    }
    if (n <= 0) return 0;
    k_csize = (total + n - 1) / n;
    n = (total + k_csize - 1) / k_csize;
    grid = (n + block - 1) / block;
  }

  /* Assign deferred error slot if this kernel has Check statements */
  CUdeviceptr flag_ptr = rt->flag_dptr;
  CUdeviceptr info_ptr = rt->info_dptr;
  if (kd->has_errors) {
    if (rt->pending_err_count >= rt->err_cap) {
      if (parakeet_cu_check_errs_inline(rt)) {
        return rt->py_fallback(-1, ctx, 0, 0);
      }
    }
    int slot = rt->pending_err_count++;
    rt->pending_err_kernels[slot] = kernel;
    flag_ptr = rt->err_flags_dptr + (CUdeviceptr)((uint64_t)slot * sizeof(int32_t));
    info_ptr = rt->err_infos_dptr + (CUdeviceptr)((uint64_t)slot * 4 * sizeof(int64_t));
  }

  /* Pack kernelParams directly on stack & snapshot scalar bytes for exact graph param comparison */
  void* kargs[5 + PARAKEET_MAX_SCALARS + PARAKEET_MAX_BUFS + PARAKEET_MAX_TMA_OPS];
  uint8_t scalar_snap[PARAKEET_MAX_SCALAR_BYTES];
  int32_t scalar_nbytes = 0;
  int pos = 0;
  kargs[pos++] = &k_total;
  kargs[pos++] = &k_csize;
  for (int j = 0; j < kd->n_scalars; ++j) {
    void* sp = (void*)(raw + kd->scalar_offsets[j]);
    kargs[pos++] = sp;
    int32_t ssz = kd->scalar_sizes[j] ? (int32_t)kd->scalar_sizes[j] : 8;
    if (scalar_nbytes >= 0 && scalar_nbytes + ssz <= PARAKEET_MAX_SCALAR_BYTES) {
      memcpy(scalar_snap + scalar_nbytes, sp, (size_t)ssz);
      scalar_nbytes += ssz;
    } else {
      scalar_nbytes = -1;
    }
  }
  kargs[pos++] = &flag_ptr;
  kargs[pos++] = &info_ptr;
  for (int i = 0; i < n_bufs; ++i) {
    kargs[pos++] = &dptrs[i];
  }
  if (kd->has_work_counter || kd->persistent_mode == 2) {
    kargs[pos++] = &work_ctr_dptr;
  }

  uint8_t buf_wr[PARAKEET_MAX_BUFS];
  for (int i = 0; i < n_bufs; ++i) buf_wr[i] = (uint8_t)(kd->buf_written[i] ? 1 : 0);

  if (rt->s1_dag && rt->s1_dag->enabled && !rt->s1_dag->overflow) {
    int32_t s1_n_refs = n_bufs;
    if (use_lockfree_sk && rt->pool && rt->pool->sk_ws_dptr) {
      s1_refs[s1_n_refs].key = (uint64_t)rt->pool->sk_ws_dptr;
      s1_refs[s1_n_refs].size = lf_sk * lf_numel * 4;
      s1_refs[s1_n_refs].pinned = 1;
      s1_refs[s1_n_refs].written = 1;
      s1_n_refs++;
    }
    if (work_ctr_dptr != 0) {
      s1_refs[s1_n_refs].key = (uint64_t)work_ctr_dptr;
      s1_refs[s1_n_refs].size = 4;
      s1_refs[s1_n_refs].pinned = 1;
      s1_refs[s1_n_refs].written = 1;
      s1_n_refs++;
    }
    unsigned int sat_lim = (rt->sm_count > 0) ? (unsigned int)(rt->sm_count * PARAKEET_SAT_SM_MULT) : 0u;
    unsigned int rgrid_chk = use_lockfree_sk ? (unsigned int)((lf_numel + 255) / 256) : 0u;
    int s1_sat = (sat_lim > 0u && ((unsigned int)grid >= sat_lim || (use_lockfree_sk && rgrid_chk >= sat_lim))) ? 1 : 0;
    parakeet_s1_dag_record_op(rt, rt->op_idx - 1, s1_sat, kd->has_errors, flag_ptr, s1_refs, s1_n_refs);
  }

  unsigned int grid_x_u = (unsigned int)grid;
  unsigned int grid_y_u = 1u;
  unsigned int grid_z_u = 1u;
  int is_primary_variant = (!kd->is_tiled || kd->n_variants <= 0 || selected_best_v == 0) ? 1 : 0;
  int32_t cl_x = is_primary_variant ? kd->cluster_x : 0;
  int32_t cl_y = is_primary_variant ? kd->cluster_y : 0;
  int32_t cl_z = is_primary_variant ? kd->cluster_z : 0;
  int need_cluster = (cl_x > 1 || cl_y > 1 || cl_z > 1) ? 1 : 0;
  int can_cluster = 0;
  if (need_cluster && g_drv.launch_ex) {
    unsigned int cx = cl_x > 0 ? (unsigned int)cl_x : 1u;
    unsigned int cy = cl_y > 0 ? (unsigned int)cl_y : 1u;
    unsigned int cz = cl_z > 0 ? (unsigned int)cl_z : 1u;
    if (kd->is_tiled) {
      /* Always map tiled cluster launches to 3D grid (nb_m, nb_n, batch) so clusterDim.x
         pairs adjacent M tiles (for B multicast / 2-SM MMA) and clusterDim.y pairs adjacent N tiles. */
      if (tiled_sk == 1 && tiled_nb_m > 0 && tiled_nb_n > 0 && tiled_batch > 0 &&
          (tiled_nb_m % cx) == 0 && (tiled_nb_n % cy) == 0 && (tiled_batch % cz) == 0) {
        grid_x_u = (unsigned int)tiled_nb_m;
        grid_y_u = (unsigned int)tiled_nb_n;
        grid_z_u = (unsigned int)tiled_batch;
        can_cluster = 1;
      }
    } else if (cy == 1u && cz == 1u && (grid_x_u % cx) == 0u) {
      /* Never reshape non-tiled 1D blockIdx.x kernels into 2D/3D grids. */
      can_cluster = 1;
    }
  }

  int32_t n_tma = is_primary_variant ? kd->n_tma_ops : 0;
  if (n_tma < 0) n_tma = 0;
  if (n_tma > PARAKEET_MAX_TMA_OPS) n_tma = PARAKEET_MAX_TMA_OPS;
  if (can_cluster && rt->gmode != 0) {
    /* Cluster launches use cuLaunchKernelEx outside graph capture. */
    parakeet_cu_abort_graph(rt);
  }
  CUdeviceptr tma_dptrs[PARAKEET_MAX_TMA_OPS];
  int tma_ok = 1;
  if (n_tma > 0) {
    int tma_sk_ok = (tiled_sk == 1) || (!need_cluster && kd->split_k_enabled);
    if (!tma_sk_ok || (need_cluster && !can_cluster) || !g_drv.tensor_map_encode_tiled || !rt->pool) {
      tma_ok = 0;
    } else {
      /* Pre-check basic 16B alignment and bounds across all operands before encoding any descriptor. */
      for (int t = 0; t < n_tma; ++t) {
        const parakeet_tma_op_desc* op = &kd->tma_ops[t];
        if (op->buf_idx < 0 || op->buf_idx >= n_bufs || op->elem_bytes <= 0) {
          tma_ok = 0;
          break;
        }
        int64_t dim0 = op->dim0_is_var ? *(const int64_t*)(raw + op->dim0_val) : op->dim0_val;
        int64_t dim1 = op->dim1_is_var ? *(const int64_t*)(raw + op->dim1_val) : op->dim1_val;
        int64_t stride_e = op->stride_is_var ? *(const int64_t*)(raw + op->stride_val) : op->stride_val;
        int64_t off_e = op->offset_is_var ? *(const int64_t*)(raw + op->offset_val) : op->offset_val;
        if (dim0 <= 0 || dim1 <= 0 || stride_e <= 0 || off_e < 0) {
          tma_ok = 0;
          break;
        }
        uint64_t base_ptr = (uint64_t)dptrs[op->buf_idx] + (uint64_t)off_e * (uint64_t)op->elem_bytes;
        uint64_t stride_b = (uint64_t)stride_e * (uint64_t)op->elem_bytes;
        if (!base_ptr || (base_ptr & 15u) != 0u || stride_b < 16u || (stride_b & 15u) != 0u) {
          tma_ok = 0;
          break;
        }
      }
    }
    if (tma_ok) {
      for (int t = 0; t < n_tma; ++t) {
        const parakeet_tma_op_desc* op = &kd->tma_ops[t];
        int64_t dim0 = op->dim0_is_var ? *(const int64_t*)(raw + op->dim0_val) : op->dim0_val;
        int64_t dim1 = op->dim1_is_var ? *(const int64_t*)(raw + op->dim1_val) : op->dim1_val;
        int64_t stride_e = op->stride_is_var ? *(const int64_t*)(raw + op->stride_val) : op->stride_val;
        int64_t off_e = op->offset_is_var ? *(const int64_t*)(raw + op->offset_val) : op->offset_val;
        uint64_t base_ptr = (uint64_t)dptrs[op->buf_idx] + (uint64_t)off_e * (uint64_t)op->elem_bytes;
        uint64_t stride_b = (uint64_t)stride_e * (uint64_t)op->elem_bytes;
        uint32_t es0 = op->elem_stride0 > 0 ? (uint32_t)op->elem_stride0 : 1u;
        uint32_t es1 = op->elem_stride1 > 0 ? (uint32_t)op->elem_stride1 : 1u;
        /* Pure cache lookup first; on a miss, fresh-slot HtoD uploads into the unused slab slot
           execute on active_stream BEFORE cuGraphLaunch (explicit graph API, not stream capture),
           so 1-CTA TMA kernels capture and replay directly inside CUDA graphs! Only slot eviction
           (evicted != 0) invalidates & retries graph capture. */
        CUdeviceptr td = parakeet_pool_lookup_tma_dptr(
            rt->pool, base_ptr, (uint64_t)dim0, (uint64_t)dim1, stride_b,
            op->dtype_enum, op->swizzle_enum,
            (uint32_t)op->box0, (uint32_t)op->box1, es0, es1);
        if (!td) {
          int need_evict = 0;
          td = parakeet_pool_get_tma_dptr(
              rt->pool, parakeet_active_stream(rt), base_ptr, (uint64_t)dim0, (uint64_t)dim1, stride_b,
              op->dtype_enum, op->elem_bytes, op->swizzle_enum,
              (uint32_t)op->box0, (uint32_t)op->box1, es0, es1, rt->gmode == 0 ? 1 : 0, &need_evict);
          if (!td && need_evict) {
            if (rt->gmode != 0) {
              parakeet_gplan* gp = rt->gplan;
              parakeet_cu_abort_graph(rt);
              if (gp) gp->ready = 0;
            }
            td = parakeet_pool_get_tma_dptr(
                rt->pool, parakeet_active_stream(rt), base_ptr, (uint64_t)dim0, (uint64_t)dim1, stride_b,
                op->dtype_enum, op->elem_bytes, op->swizzle_enum,
                (uint32_t)op->box0, (uint32_t)op->box1, es0, es1, 1, NULL);
          }
        }
        if (!td) {
          tma_ok = 0;
          break;
        }
        tma_dptrs[t] = td;
      }
    }
  }

  if ((need_cluster && !can_cluster) || (n_tma > 0 && !tma_ok)) {
    /* Select the dedicated non-cluster / non-TMA fallback kernel; NEVER launch a
       cluster-dependent or TMA kernel without its cluster or tensor map descriptors.
       Because the fallback kernel is a plain 1-CTA non-TMA kernel, it captures and
       replays cleanly inside CUDA graphs once compiled (only abort+retry on lazy compile). */
    void* fb_fn = kd->non_cluster_fn;
    if (!fb_fn) {
      if (rt->gmode != 0) {
        parakeet_gplan* gp = rt->gplan;
        parakeet_cu_abort_graph(rt);
        if (gp) gp->ready = 0;
      }
      if (rt->py_fallback && rt->py_fallback(-10, (void*)(uintptr_t)kernel, -2, 0) == 0) {
        fb_fn = rt->descs[kernel].non_cluster_fn;
      }
    }
    if (!fb_fn) {
      return parakeet_cu_fallback_with_flush(rt, kernel, ctx, total, nchunks, 10, 0);
    }
    launch_fn = fb_fn;
    if (kd->non_cluster_threads > 0) block = kd->non_cluster_threads;
    smem_bytes = kd->non_cluster_smem >= 0 ? kd->non_cluster_smem : 0;
    cl_x = cl_y = cl_z = 0;
    if (kd->is_tiled && kd->non_cluster_bm > 0 && kd->non_cluster_bn > 0 && tiled_M > 0 && tiled_N > 0) {
      int64_t fb_nb_m = (tiled_M + kd->non_cluster_bm - 1) / kd->non_cluster_bm;
      int64_t fb_nb_n = (tiled_N + kd->non_cluster_bn - 1) / kd->non_cluster_bn;
      grid_x_u = (unsigned int)(tiled_batch * fb_nb_m * fb_nb_n * tiled_sk);
    } else {
      grid_x_u = (unsigned int)grid;
    }
    grid_y_u = 1u;
    grid_z_u = 1u;
  } else {
    if (!need_cluster) {
      cl_x = cl_y = cl_z = 0;
    }
    if (n_tma > 0) {
      for (int t = 0; t < n_tma; ++t) {
        kargs[pos++] = &tma_dptrs[t];
      }
    }
  }

  CUresult rc = parakeet_cu_emit_kernel(
      rt, kernel, launch_fn, grid_x_u, grid_y_u, grid_z_u,
      (unsigned int)block, (unsigned int)(smem_bytes > 0 ? smem_bytes : 0),
      cl_x, cl_y, cl_z, kargs,
      k_total, k_csize, flag_ptr, info_ptr, kd->has_errors, work_ctr_dptr,
      scalar_snap, scalar_nbytes, dptrs, sizes, buf_wr, n_bufs,
      (n_tma > 0 && tma_ok) ? tma_dptrs : NULL, (n_tma > 0 && tma_ok) ? n_tma : 0);
  if (rc != 0) {
    return parakeet_cu_fallback_with_flush(rt, kernel, ctx, total, nchunks, 8, (int)rc);
  }
  rt->launches++;

  if (use_lockfree_sk) {
    /* Reduce [sk, numel] workspace -> orig_out[numel] with zero atomics */
    CUdeviceptr red_dptrs[2] = { lf_orig_out, rt->pool->sk_ws_dptr };
    int64_t red_sizes[2] = { lf_numel * 4, lf_sk * lf_numel * 4 };
    uint8_t red_wr[2] = { 1, 0 };
    void* rargs[4] = { &red_dptrs[0], &red_dptrs[1], &lf_numel, &lf_sk };
    unsigned int rgrid = (unsigned int)((lf_numel + 255) / 256);
    CUresult rrc = parakeet_cu_emit_kernel(
        rt, -1, rt->splitk_reduce_fn, rgrid, 1u, 1u, 256u, 0u, 0, 0, 0, rargs, lf_numel, lf_sk, 0, 0, 0, 0, NULL, 0,
        red_dptrs, red_sizes, red_wr, 2, NULL, 0);
    if (rrc != 0) {
      return parakeet_cu_fallback_with_flush(rt, kernel, ctx, total, nchunks, 9, (int)rrc);
    }
    rt->launches++;
    rt->splitk_lockfree_launches++;
    (void)lf_ob;
  }
  return 0;
}

PARAKEET_EXPORT int32_t parakeet_cu_load_module(const void* image, void** out_mod, char* err_buf, int32_t err_cap) {
  if (!g_drv.ready || !g_drv.mod_load_ex) return -1;
  if (err_buf && err_cap > 0) err_buf[0] = '\0';
  int opts[2] = { 5, 6 };
  void* vals[2] = { (void*)err_buf, (void*)(uintptr_t)(err_cap > 0 ? err_cap : 0) };
  CUmodule mod = NULL;
  CUresult rc = g_drv.mod_load_ex(&mod, image, (err_buf && err_cap > 0) ? 2u : 0u, opts, vals);
  if (out_mod) *out_mod = mod;
  return (int32_t)rc;
}

PARAKEET_EXPORT int32_t parakeet_cu_get_function(void* mod, const char* name, void** out_fn) {
  if (!g_drv.ready || !g_drv.mod_get_fn || !mod) return -1;
  CUfunction fn = NULL;
  CUresult rc = g_drv.mod_get_fn(&fn, (CUmodule)mod, name);
  if (rc == 0 && fn && g_drv.func_get_attr && g_drv.func_set_attr) {
    /* CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES = 1; CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = 9 */
    int static_smem = 0;
    if (g_drv.func_get_attr(&static_smem, 1, fn) == 0 && static_smem >= 16384) {
      g_drv.func_set_attr(fn, 9, 100);
    }
  }
  if (out_fn) *out_fn = fn;
  return (int32_t)rc;
}

PARAKEET_EXPORT int32_t parakeet_cu_unload_module(void* mod) {
  if (!g_drv.ready || !g_drv.mod_unload || !mod) return -1;
  return (int32_t)g_drv.mod_unload((CUmodule)mod);
}

PARAKEET_EXPORT int32_t parakeet_cu_set_func_max_smem(void* cu_fn, int32_t smem_bytes) {
  if (!g_drv.ready || !g_drv.func_set_attr || !cu_fn || smem_bytes <= 0) return 0;
  /* CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8 */
  return (int32_t)g_drv.func_set_attr((CUfunction)cu_fn, 8, (int)smem_bytes);
}

PARAKEET_EXPORT int32_t parakeet_cu_mem_info(uint64_t* free_out, uint64_t* total_out) {
  if (!g_drv.ready || !g_drv.mem_get_info) return 0;
  size_t free_b = 0, total_b = 0;
  CUresult rc = g_drv.mem_get_info(&free_b, &total_b);
  if (rc != 0 || total_b == 0) return 0;
  if (free_out) *free_out = (uint64_t)free_b;
  if (total_out) *total_out = (uint64_t)total_b;
  return 1;
}

PARAKEET_EXPORT uint64_t parakeet_cu_current_ctx(void) {
  if (!g_drv.ready || !g_drv.ctx_get_current) return 0;
  CUcontext ctx = NULL;
  if (g_drv.ctx_get_current(&ctx) != 0) return 0;
  return (uint64_t)(uintptr_t)ctx;
}

/* ---- Two-stream H2D / Compute / D2H overlap primitives ------------------ */

PARAKEET_EXPORT void parakeet_cu_set_compute_stream(void* stream) {
  t_rt.compute_stream = (CUstream)stream;
}

PARAKEET_EXPORT void* parakeet_cu_get_compute_stream(void) {
  return (void*)t_rt.compute_stream;
}

PARAKEET_EXPORT int32_t parakeet_cu_overlap_available(void) {
  return g_drv.has_overlap ? 1 : 0;
}

/* ---- Hopper+ (SM90+) cluster launch & TMA tensor map primitives -------- */

PARAKEET_EXPORT int32_t parakeet_cu_has_cluster_launch(void) {
  return g_drv.has_cluster_launch ? 1 : 0;
}

PARAKEET_EXPORT int32_t parakeet_cu_has_tma(void) {
  return g_drv.has_tma ? 1 : 0;
}

PARAKEET_EXPORT int32_t parakeet_cu_init_hopper_custom(
    void* launch_ex, void* tensor_map_encode_tiled) {
  pthread_mutex_lock(&g_init_mu);
  g_drv.launch_ex = (fn_cuLaunchKernelEx)launch_ex;
  g_drv.tensor_map_encode_tiled = (fn_cuTensorMapEncodeTiled)tensor_map_encode_tiled;
  g_drv.has_cluster_launch = g_drv.launch_ex ? 1 : 0;
  g_drv.has_tma = g_drv.tensor_map_encode_tiled ? 1 : 0;
  if (g_drv.ready == 0 && (g_drv.has_cluster_launch || g_drv.has_tma)) {
    g_drv.ready = 2;
  }
  pthread_mutex_unlock(&g_init_mu);
  return 0;
}

PARAKEET_EXPORT int32_t parakeet_cu_launch_cluster_ex_py(
    void* cu_fn,
    uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
    uint32_t block_x, uint32_t smem_bytes,
    void* stream, void** kargs,
    int32_t cluster_x, int32_t cluster_y, int32_t cluster_z) {
  if (!cu_fn) return -1;
  return (int32_t)parakeet_cu_launch_cluster_ex(
      (CUfunction)cu_fn,
      grid_x, grid_y, grid_z,
      block_x, smem_bytes,
      (CUstream)stream, kargs,
      cluster_x, cluster_y, cluster_z);
}

PARAKEET_EXPORT int32_t parakeet_cu_tensor_map_encode_tiled(
    void* tensor_map_out,
    int32_t data_type,
    uint32_t rank,
    uint64_t global_addr,
    const uint64_t* global_dim,
    const uint64_t* global_strides,
    const uint32_t* box_dim,
    const uint32_t* elem_strides,
    int32_t interleave,
    int32_t swizzle,
    int32_t l2_promotion,
    int32_t oob_fill) {
  if (!g_drv.tensor_map_encode_tiled || !tensor_map_out || !global_dim || !box_dim || !elem_strides) {
    return -1;
  }
  if (rank < 1u || rank > 5u) {
    return -1;
  }
  if (rank > 1u && !global_strides) {
    return -1;
  }
  return (int32_t)g_drv.tensor_map_encode_tiled(
      tensor_map_out,
      (int)data_type,
      rank,
      (void*)(uintptr_t)global_addr,
      global_dim,
      rank > 1u ? global_strides : NULL,
      box_dim,
      elem_strides,
      (int)interleave,
      (int)swizzle,
      (int)l2_promotion,
      (int)oob_fill);
}

PARAKEET_EXPORT int32_t parakeet_cu_init_overlap_custom(
    void* stream_create, void* stream_destroy, void* stream_sync,
    void* event_create, void* event_destroy, void* event_record, void* stream_wait_event,
    void* htod_async, void* dtoh_async, void* host_alloc, void* host_free) {
  pthread_mutex_lock(&g_init_mu);
  g_drv.stream_create = (parakeet_fn_cuStreamCreate)stream_create;
  g_drv.stream_destroy = (parakeet_fn_cuStreamDestroy)stream_destroy;
  g_drv.stream_sync = (fn_cuStreamSynchronize)stream_sync;
  g_drv.event_create = (parakeet_fn_cuEventCreate)event_create;
  g_drv.event_destroy = (parakeet_fn_cuEventDestroy)event_destroy;
  g_drv.event_record = (parakeet_fn_cuEventRecord)event_record;
  g_drv.event_sync = NULL;
  g_drv.stream_wait_event = (parakeet_fn_cuStreamWaitEvent)stream_wait_event;
  g_drv.htod_async = (fn_cuMemcpyHtoDAsync)htod_async;
  g_drv.dtoh_async = (parakeet_fn_cuMemcpyDtoHAsync)dtoh_async;
  g_drv.host_alloc = (parakeet_fn_cuMemHostAlloc)host_alloc;
  g_drv.host_free = (parakeet_fn_cuMemFreeHost)host_free;
  g_drv.has_overlap = (g_drv.stream_create && g_drv.stream_destroy && g_drv.stream_sync &&
                       g_drv.event_create && g_drv.event_destroy && g_drv.event_record &&
                       g_drv.stream_wait_event && g_drv.htod_async && g_drv.dtoh_async &&
                       g_drv.host_alloc && g_drv.host_free) ? 1 : 0;
  if (g_drv.ready == 0 && g_drv.has_overlap) {
    g_drv.ready = 2;
  }
  pthread_mutex_unlock(&g_init_mu);
  return 0;
}

PARAKEET_EXPORT int32_t parakeet_cu_stream_create(void** out_stream, uint32_t flags) {
  if (!g_drv.stream_create || !out_stream) return -1;
  CUstream s = NULL;
  CUresult rc = g_drv.stream_create(&s, (unsigned int)flags);
  *out_stream = s;
  return (int32_t)rc;
}

PARAKEET_EXPORT int32_t parakeet_cu_stream_destroy(void* stream) {
  if (!g_drv.stream_destroy || !stream) return -1;
  CUstream s = (CUstream)stream;
  if (t_rt.compute_stream == s) {
    t_rt.compute_stream = NULL;
  }
  parakeet_pool* pool = pool_key_ok ? pthread_getspecific(pool_key) : NULL;
  parakeet_rt_release_stream_work_counter(&t_rt, s, pool);
  if (pool && pool->stream == s) {
    if (g_drv.stream_sync) g_drv.stream_sync(s);
    parakeet_pool_destroy(pool);
    pthread_setspecific(pool_key, NULL);
    if (t_rt.pool == pool) t_rt.pool = NULL;
  }
  return (int32_t)g_drv.stream_destroy(s);
}

PARAKEET_EXPORT int32_t parakeet_cu_stream_sync(void* stream) {
  if (!g_drv.stream_sync) return -1;
  return (int32_t)g_drv.stream_sync((CUstream)stream);
}

PARAKEET_EXPORT int32_t parakeet_cu_event_create(void** out_event, uint32_t flags) {
  if (!g_drv.event_create || !out_event) return -1;
  CUevent ev = NULL;
  CUresult rc = g_drv.event_create(&ev, (unsigned int)flags);
  *out_event = ev;
  return (int32_t)rc;
}

PARAKEET_EXPORT int32_t parakeet_cu_event_destroy(void* event) {
  if (!g_drv.event_destroy || !event) return -1;
  return (int32_t)g_drv.event_destroy((CUevent)event);
}

PARAKEET_EXPORT int32_t parakeet_cu_event_record(void* event, void* stream) {
  if (!g_drv.event_record || !event) return -1;
  return (int32_t)g_drv.event_record((CUevent)event, (CUstream)stream);
}

PARAKEET_EXPORT int32_t parakeet_cu_event_sync(void* event) {
  if (!g_drv.event_sync || !event) return -1;
  return (int32_t)g_drv.event_sync((CUevent)event);
}

PARAKEET_EXPORT int32_t parakeet_cu_stream_wait_event(void* stream, void* event) {
  if (!g_drv.stream_wait_event || !event) return -1;
  return (int32_t)g_drv.stream_wait_event((CUstream)stream, (CUevent)event, 0u);
}

PARAKEET_EXPORT int32_t parakeet_cu_htod_async(uint64_t dst_dptr, const void* src_host, size_t nbytes, void* stream) {
  if (!g_drv.htod_async) return -1;
  if (nbytes == 0) return 0;
  return (int32_t)g_drv.htod_async((CUdeviceptr)dst_dptr, src_host, nbytes, (CUstream)stream);
}

PARAKEET_EXPORT int32_t parakeet_cu_dtoh_async(void* dst_host, uint64_t src_dptr, size_t nbytes, void* stream) {
  if (!g_drv.dtoh_async) return -1;
  if (nbytes == 0) return 0;
  return (int32_t)g_drv.dtoh_async(dst_host, (CUdeviceptr)src_dptr, nbytes, (CUstream)stream);
}

PARAKEET_EXPORT int32_t parakeet_cu_mem_alloc(uint64_t* out_dptr, size_t nbytes) {
  if (!g_drv.mem_alloc || !out_dptr) return -1;
  CUdeviceptr dptr = 0;
  size_t req = nbytes > 0 ? nbytes : 16;
  CUresult rc = g_drv.mem_alloc(&dptr, req);
  *out_dptr = (uint64_t)dptr;
  return (int32_t)rc;
}

PARAKEET_EXPORT int32_t parakeet_cu_mem_free(uint64_t dptr) {
  if (!g_drv.mem_free) return -1;
  if (!dptr) return 0;
  return (int32_t)g_drv.mem_free((CUdeviceptr)dptr);
}

PARAKEET_EXPORT int32_t parakeet_cu_is_active(void) {
  return t_rt.active ? 1 : 0;
}

PARAKEET_EXPORT int32_t parakeet_cu_is_capturing(void) {
  return parakeet_rt_is_capturing(&t_rt);
}

PARAKEET_EXPORT void parakeet_cu_invalidate_graphs(void) {
  if (!pool_key_ok) return;
  parakeet_pool* pool = pthread_getspecific(pool_key);
  if (pool) parakeet_pool_invalidate_graphs(pool);
}

PARAKEET_EXPORT int32_t parakeet_cu_sync_streams(void) {
  if (parakeet_cu_is_capturing()) return -2;
  if (g_drv.stream_sync) {
    parakeet_pool* pool = pool_key_ok ? pthread_getspecific(pool_key) : NULL;
    CUstream pstream = pool ? pool->stream : NULL;
    CUstream active = t_rt.compute_stream;
    CUresult rc = 0;
    if (active) {
      rc = g_drv.stream_sync(active);
      if (rc != 0) return (int32_t)rc;
      if (pstream != active) {
        rc = g_drv.stream_sync(pstream);
        if (rc != 0) return (int32_t)rc;
      }
    } else {
      rc = g_drv.stream_sync(pstream);
      if (rc != 0) return (int32_t)rc;
    }
  }
  if (g_drv.ctx_sync) {
    CUresult rc = g_drv.ctx_sync();
    if (rc != 0) return (int32_t)rc;
  }
  return 0;
}

PARAKEET_EXPORT int32_t parakeet_cu_free_in_ctx(uint64_t dptr, void* owner_ctx) {
  return parakeet_free_dptr_in_ctx((CUdeviceptr)dptr, (CUcontext)owner_ctx);
}

PARAKEET_EXPORT int32_t parakeet_cu_kdesc_sizeof(void) {
  return (int32_t)sizeof(parakeet_cu_kdesc);
}

PARAKEET_EXPORT int32_t parakeet_cu_host_alloc(void** out_ptr, size_t nbytes, uint32_t flags) {
  if (!g_drv.host_alloc || !out_ptr) return -1;
  void* ptr = NULL;
  size_t req = nbytes > 0 ? nbytes : 16;
  CUresult rc = g_drv.host_alloc(&ptr, req, (unsigned int)flags);
  *out_ptr = ptr;
  return (int32_t)rc;
}

PARAKEET_EXPORT int32_t parakeet_cu_host_free(void* ptr) {
  if (!g_drv.host_free) return -1;
  if (!ptr) return 0;
  return (int32_t)g_drv.host_free(ptr);
}
"""


class ParakeetMultiGemmSub(ctypes.Structure):
  _fields_ = [
    ("bufs", ctypes.c_int32 * 3),
    ("dynamic", ctypes.c_uint8 * (3 * (MAX_TILED_DIMS + 1))),
    ("layout", ctypes.c_int64 * (3 * (MAX_TILED_DIMS + 1))),
    ("factors", (ctypes.c_int32 * 3) * (3 * (MAX_TILED_DIMS + 1))),
    ("dim_is_var", ctypes.c_int32),
    ("dim_val", ctypes.c_int64),
  ]


class ParakeetTmaOpDesc(ctypes.Structure):
  _fields_ = [
    ("buf_idx", ctypes.c_int32),
    ("dtype_enum", ctypes.c_int32),
    ("elem_bytes", ctypes.c_int32),
    ("swizzle_enum", ctypes.c_int32),
    ("box0", ctypes.c_int32),
    ("box1", ctypes.c_int32),
    ("dim0_is_var", ctypes.c_int32),
    ("dim0_val", ctypes.c_int64),
    ("dim1_is_var", ctypes.c_int32),
    ("dim1_val", ctypes.c_int64),
    ("stride_is_var", ctypes.c_int32),
    ("stride_val", ctypes.c_int64),
    ("offset_is_var", ctypes.c_int32),
    ("offset_val", ctypes.c_int64),
    ("elem_stride0", ctypes.c_int32),
    ("elem_stride1", ctypes.c_int32),
  ]


class ParakeetCuKDesc(ctypes.Structure):
  _fields_ = [
    ("cu_fn", ctypes.c_void_p),
    ("cpu_fallback_fn", ctypes.c_void_p),
    ("cpu_only", ctypes.c_int32),
    ("is_map", ctypes.c_int32),
    ("is_tiled", ctypes.c_int32),
    ("has_errors", ctypes.c_int32),
    ("block_threads", ctypes.c_int32),
    ("bm", ctypes.c_int32),
    ("bn", ctypes.c_int32),
    ("bk", ctypes.c_int32),
    ("n_dims", ctypes.c_int32),
    ("dim_is_var", ctypes.c_int32 * MAX_TILED_DIMS),
    ("dim_val", ctypes.c_int64 * MAX_TILED_DIMS),
    ("split_k_enabled", ctypes.c_int32),
    ("split_k_dim_is_var", ctypes.c_int32),
    ("split_k_dim_val", ctypes.c_int64),
    ("split_k_out_buf", ctypes.c_int32),
    ("split_k_out_mask", ctypes.c_uint64),
    ("n_scalars", ctypes.c_int32),
    ("scalar_offsets", ctypes.c_int32 * MAX_SCALARS),
    ("scalar_sizes", ctypes.c_uint8 * MAX_SCALARS),
    ("n_bufs", ctypes.c_int32),
    ("buf_offsets", ctypes.c_int32 * MAX_BUFS),
    ("buf_written", ctypes.c_uint8 * MAX_BUFS),
    ("dynamic_smem_bytes", ctypes.c_int32),
    ("dense_gemm", ctypes.c_int32),
    ("gemm_bufs", ctypes.c_int32 * 3),
    ("gemm_dynamic", ctypes.c_uint8 * (3 * (MAX_TILED_DIMS + 1))),
    ("gemm_layout", ctypes.c_int64 * (3 * (MAX_TILED_DIMS + 1))),
    ("gemm_factors", (ctypes.c_int32 * 3) * (3 * (MAX_TILED_DIMS + 1))),
    ("gemm_has_bias", ctypes.c_int32),
    ("gemm_bias_buf", ctypes.c_int32),
    ("gemm_bias_dynamic", ctypes.c_uint8 * 2),
    ("gemm_bias_layout", ctypes.c_int64 * 2),
    ("gemm_bias_factors", (ctypes.c_int32 * 3) * 2),
    ("gemm_has_res", ctypes.c_int32),
    ("gemm_res_buf", ctypes.c_int32),
    ("gemm_res_dynamic", ctypes.c_uint8),
    ("gemm_res_off", ctypes.c_int64),
    ("gemm_res_factors", ctypes.c_int32 * 3),
    ("multi_gemm_mode", ctypes.c_int32),
    ("n_multi_gemm", ctypes.c_int32),
    ("multi_gemm", ParakeetMultiGemmSub * MAX_MULTI_GEMM),
    ("n_variants", ctypes.c_int32),
    ("var_fn", ctypes.c_void_p * MAX_VARIANTS),
    ("var_bm", ctypes.c_int32 * MAX_VARIANTS),
    ("var_bn", ctypes.c_int32 * MAX_VARIANTS),
    ("var_bk", ctypes.c_int32 * MAX_VARIANTS),
    ("var_threads", ctypes.c_int32 * MAX_VARIANTS),
    ("var_smem", ctypes.c_int32 * MAX_VARIANTS),
    ("var_regs_per_thread", ctypes.c_int32 * MAX_VARIANTS),
    ("var_static_smem", ctypes.c_int32 * MAX_VARIANTS),
    ("static_smem_bytes", ctypes.c_int32),
    ("regs_per_thread", ctypes.c_int32),
    ("elem_bytes", ctypes.c_int32),
    ("persistent_mode", ctypes.c_int32),
    ("has_work_counter", ctypes.c_int32),
    ("cluster_x", ctypes.c_int32),
    ("cluster_y", ctypes.c_int32),
    ("cluster_z", ctypes.c_int32),
    ("non_cluster_fn", ctypes.c_void_p),
    ("non_cluster_threads", ctypes.c_int32),
    ("non_cluster_smem", ctypes.c_int32),
    ("non_cluster_bm", ctypes.c_int32),
    ("non_cluster_bn", ctypes.c_int32),
    ("n_tma_ops", ctypes.c_int32),
    ("tma_ops", ParakeetTmaOpDesc * MAX_TMA_OPS),
  ]


_DLPACK_TYPE_MAP: dict[str, tuple[int, int, int]] = {
  "int8": (0, 8, 1),
  "int16": (0, 16, 1),
  "int32": (0, 32, 1),
  "int64": (0, 64, 1),
  "uint8": (1, 8, 1),
  "uint16": (1, 16, 1),
  "uint32": (1, 32, 1),
  "uint64": (1, 64, 1),
  "float16": (2, 16, 1),
  "float32": (2, 32, 1),
  "float64": (2, 64, 1),
  "bfloat16": (4, 16, 1),
  "complex64": (5, 64, 1),
  "complex128": (5, 128, 1),
  "bool": (6, 8, 1),
}

_PYCAPSULE_NEW = None
_PYCAPSULE_GET_NAME_ADDR = 0
_PYCAPSULE_GET_PTR_ADDR = 0


def _ensure_pycapsule_api():
  global _PYCAPSULE_NEW, _PYCAPSULE_GET_NAME_ADDR, _PYCAPSULE_GET_PTR_ADDR
  if _PYCAPSULE_NEW is not None:
    return _PYCAPSULE_NEW
  pyapi = ctypes.pythonapi
  fn_new = pyapi.PyCapsule_New
  fn_new.restype = ctypes.py_object
  fn_new.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
  _PYCAPSULE_GET_NAME_ADDR = ctypes.cast(pyapi.PyCapsule_GetName, ctypes.c_void_p).value or 0
  _PYCAPSULE_GET_PTR_ADDR = ctypes.cast(pyapi.PyCapsule_GetPointer, ctypes.c_void_p).value or 0
  _PYCAPSULE_NEW = fn_new
  return fn_new


class _CBlockOwner(NativeDeviceBuffer):
  """Refcounted C GPU block owner supporting zero-CuPy pure-C GIL-free DLPack export
  and direct pool recycling."""

  __slots__ = ("_cap", "_device_id", "_dptr", "_handle", "_rt")

  def __init__(self, rt: NativeCudaRuntime, dptr: int, cap: int, ctx, generation: int, device_id: int = 0) -> None:
    self._rt = rt
    self._dptr = dptr
    self._cap = cap
    self._device_id = device_id
    self._handle = rt.lib.parakeet_cu_cblock_new(dptr, cap, ctx, generation, device_id)

  @property
  def ptr(self):
    return self._dptr

  def to_dlpack(
    self,
    shape: tuple[int, ...],
    strides: tuple[int, ...],
    dtype,
    c_contig: bool,
    *,
    device_type: int = 2,
  ):
    """Build a standard ``dltensor`` PyCapsule in pure C without CuPy or GIL-bound deleters."""
    if not self._handle:
      return None
    dt_name = "bfloat16" if (dtype.kind == "V" and dtype.name == "bfloat16") else dtype.name
    code_info = _DLPACK_TYPE_MAP.get(dt_name)
    if code_info is None:
      return None
    code, bits, lanes = code_info
    ndim = len(shape)
    if ndim > 0:
      sh_arr = (ctypes.c_int64 * ndim)(*shape)
      if c_contig:
        st_arr = None
      else:
        itemsize = dtype.itemsize
        if itemsize <= 0 or any(s % itemsize != 0 for s in strides):
          return None
        st_arr = (ctypes.c_int64 * ndim)(*(s // itemsize for s in strides))
    else:
      sh_arr = None
      st_arr = None
    dlm = self._rt.lib.parakeet_cu_make_dlpack(self._handle, ndim, sh_arr, st_arr, code, bits, lanes, device_type)
    if not dlm:
      return None
    try:
      return self._rt._pycapsule_new(dlm, self._rt._dlpack_name_addr, self._rt._dlpack_dtor_addr)
    except Exception:
      self._rt.lib.parakeet_cu_dlpack_free(dlm)
      raise

  def materialize(self, device, nbytes):
    cp = device.driver.cp
    mem = cp.cuda.UnownedMemory(self._dptr, self._cap, self)
    return cp.ndarray((nbytes,), dtype=cp.uint8, memptr=cp.cuda.MemoryPointer(mem, 0))

  def __del__(self) -> None:
    h = self._handle
    if h:
      self._handle = 0
      self._dptr = 0
      try:
        self._rt.lib.parakeet_cu_cblock_decref(h)
      except Exception:  # noqa: BLE001 - interpreter shutdown
        pass


@lru_cache(maxsize=1)
def _load_cublas_lt():
  from ..errors import BackendUnavailable

  if not sys.platform.startswith("linux"):
    raise BackendUnavailable("cuBLASLt native dispatch requires Linux")

  toolkit = Path(os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or "/usr/local/cuda")
  include, library = toolkit / "include", toolkit / "lib64"
  header, lib_so = include / "cublasLt.h", library / "libcublasLt.so"
  if not header.is_file() or not lib_so.is_file():
    raise BackendUnavailable(f"cuBLASLt headers or shared library missing from {toolkit}")
  try:
    h_st, l_st = header.stat(), lib_so.stat()
    cache_key = f"cublasLt={h_st.st_mtime_ns}:{h_st.st_size}:{l_st.st_mtime_ns}:{l_st.st_size}:{lib_so.resolve().name}"
  except OSError:
    cache_key = ""
  flags = (f"-L{library}", f"-Wl,-rpath,{library}", "-lcublasLt", "-lcudart")
  return toolchain.load_c_bridge(
    Path(__file__).with_name("cublas_lt.c"),
    tag="cublas_lt",
    include_dirs=(include,),
    required_headers=("cublasLt.h",),
    extra_flags=flags,
    cache_key=cache_key,
  )


class NativeCudaRuntime:
  """Compiled C CUDA fast-dispatch library bound via ``ctypes``."""

  def __init__(self, *, init_driver: bool = True) -> None:
    extra_flags = ("-ldl", "-lpthread") if sys.platform.startswith("linux") else ("-lpthread",)
    path = toolchain.compile_shared(CUDA_RT_SOURCE, extra_flags=extra_flags, tag="cuda_rt", namespace="core")
    lib = toolchain.load(path)
    lib.parakeet_cu_init.restype = ctypes.c_int32
    lib.parakeet_cu_init.argtypes = []
    lib.parakeet_cu_init_custom.restype = ctypes.c_int32
    lib.parakeet_cu_init_custom.argtypes = [ctypes.c_void_p] * 7
    lib.parakeet_cu_init_graph_custom.restype = ctypes.c_int32
    lib.parakeet_cu_init_graph_custom.argtypes = [ctypes.c_void_p] * 9
    lib.parakeet_cu_init_child_graph_custom.restype = ctypes.c_int32
    lib.parakeet_cu_init_child_graph_custom.argtypes = [ctypes.c_void_p] * 6
    lib.parakeet_cu_set_lt_custom.restype = None
    lib.parakeet_cu_set_lt_custom.argtypes = [ctypes.c_void_p] * 3
    if init_driver and lib.parakeet_cu_init() != 0:
      raise RuntimeError("libcuda.so.1 driver symbols unavailable")
    from ..errors import BackendUnavailable, CCompilerError

    self.lt_error = None
    try:
      self.lt = _load_cublas_lt()
    except (OSError, CCompilerError, BackendUnavailable) as exc:
      self.lt, self.lt_error = None, str(exc)
    if self.lt is not None:
      lib.parakeet_cu_set_lt.argtypes = [ctypes.c_void_p] * 3
      lib.parakeet_cu_set_lt.restype = None
      lib.parakeet_cu_set_lt(self.lt.parakeet_lt_create, self.lt.parakeet_lt_destroy, self.lt.parakeet_lt_gemm)
    lib.parakeet_cu_lt_calls.argtypes = []
    lib.parakeet_cu_lt_calls.restype = ctypes.c_int64
    lib.parakeet_cu_set_fallback.restype = None
    lib.parakeet_cu_set_fallback.argtypes = [ctypes.c_void_p]
    lib.parakeet_cu_set_argsort_fns.restype = None
    lib.parakeet_cu_set_argsort_fns.argtypes = [ctypes.c_void_p] * 6
    lib.parakeet_cu_pool_free_block.restype = None
    lib.parakeet_cu_pool_free_block.argtypes = [ctypes.c_uint64, ctypes.c_int64, ctypes.c_void_p, ctypes.c_uint64]
    lib.parakeet_cu_set_pycapsule_api.restype = None
    lib.parakeet_cu_set_pycapsule_api.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.parakeet_cu_current_device.restype = ctypes.c_int32
    lib.parakeet_cu_current_device.argtypes = []
    lib.parakeet_cu_cblock_new.restype = ctypes.c_void_p
    lib.parakeet_cu_cblock_new.argtypes = [
      ctypes.c_uint64,
      ctypes.c_int64,
      ctypes.c_void_p,
      ctypes.c_uint64,
      ctypes.c_int32,
    ]
    lib.parakeet_cu_cblock_decref.restype = None
    lib.parakeet_cu_cblock_decref.argtypes = [ctypes.c_void_p]
    lib.parakeet_cu_make_dlpack.restype = ctypes.c_void_p
    lib.parakeet_cu_make_dlpack.argtypes = [
      ctypes.c_void_p,
      ctypes.c_int32,
      ctypes.POINTER(ctypes.c_int64),
      ctypes.POINTER(ctypes.c_int64),
      ctypes.c_uint8,
      ctypes.c_uint8,
      ctypes.c_uint16,
      ctypes.c_int32,
    ]
    lib.parakeet_cu_dlpack_free.restype = None
    lib.parakeet_cu_dlpack_free.argtypes = [ctypes.c_void_p]
    lib.parakeet_cu_dlpack_dtor_addr.restype = ctypes.c_void_p
    lib.parakeet_cu_dlpack_dtor_addr.argtypes = []
    lib.parakeet_cu_dlpack_name_addr.restype = ctypes.c_void_p
    lib.parakeet_cu_dlpack_name_addr.argtypes = []
    self._pycapsule_new = _ensure_pycapsule_api()
    lib.parakeet_cu_set_pycapsule_api(_PYCAPSULE_GET_NAME_ADDR, _PYCAPSULE_GET_PTR_ADDR)
    self._dlpack_dtor_addr = lib.parakeet_cu_dlpack_dtor_addr()
    self._dlpack_name_addr = lib.parakeet_cu_dlpack_name_addr()
    lib.parakeet_cu_begin_call.restype = None
    lib.parakeet_cu_begin_call.argtypes = [
      ctypes.c_void_p,
      ctypes.c_int32,
      ctypes.c_void_p,
      ctypes.c_void_p,
      ctypes.c_int32,
      ctypes.c_uint64,
      ctypes.c_uint64,
      ctypes.c_uint64,
      ctypes.c_uint64,
      ctypes.c_int32,
    ]
    lib.parakeet_cu_begin_call_ex.restype = None
    lib.parakeet_cu_begin_call_ex.argtypes = [ctypes.c_uint64, ctypes.c_int32, ctypes.c_void_p]
    lib.parakeet_cu_begin_call_fast.restype = None
    lib.parakeet_cu_begin_call_fast.argtypes = [
      ctypes.c_void_p,
      ctypes.c_int32,
      ctypes.c_void_p,
      ctypes.c_void_p,
      ctypes.c_int32,
      ctypes.c_uint64,
      ctypes.c_uint64,
      ctypes.c_uint64,
      ctypes.c_uint64,
      ctypes.c_int32,
      ctypes.c_uint64,
      ctypes.c_int32,
      ctypes.c_void_p,
      ctypes.c_int32,
      ctypes.POINTER(ctypes.c_uint64),
      ctypes.c_char_p,
      ctypes.c_int32,
    ]
    lib.parakeet_cu_set_exact_alloc.restype = None
    lib.parakeet_cu_set_exact_alloc.argtypes = [ctypes.c_int32]
    lib.parakeet_cu_set_hw_profile.restype = None
    lib.parakeet_cu_set_hw_profile.argtypes = [ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
    lib.parakeet_cu_select_tiled_variant_eval.restype = None
    lib.parakeet_cu_select_tiled_variant_eval.argtypes = [
      ctypes.c_void_p,
      ctypes.c_int32,
      ctypes.c_int64,
      ctypes.c_int32,
      ctypes.c_int32,
      ctypes.c_int32,
      ctypes.c_int64,
      ctypes.c_int64,
      ctypes.c_int64,
      ctypes.c_int64,
      ctypes.c_int64,
      ctypes.c_int64,
      ctypes.c_int32,
      ctypes.POINTER(ctypes.c_void_p),
      ctypes.POINTER(ctypes.c_int32),
      ctypes.POINTER(ctypes.c_int32),
      ctypes.POINTER(ctypes.c_int64),
      ctypes.POINTER(ctypes.c_int64),
      ctypes.POINTER(ctypes.c_int32),
      ctypes.POINTER(ctypes.c_int32),
      ctypes.POINTER(ctypes.c_int32),
      ctypes.POINTER(ctypes.c_int32),
    ]
    lib.parakeet_cu_add_pinned.restype = None
    lib.parakeet_cu_add_pinned.argtypes = [
      ctypes.c_uint64,
      ctypes.c_uint64,
      ctypes.c_int64,
      ctypes.c_int32,
      ctypes.c_int32,
    ]
    lib.parakeet_cu_add_pinned_batch.restype = None
    lib.parakeet_cu_add_pinned_batch.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_char_p, ctypes.c_int32]
    lib.parakeet_cu_drain_pending_errs.restype = ctypes.c_int32
    lib.parakeet_cu_drain_pending_errs.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_int32]
    lib.parakeet_cu_take_output.restype = ctypes.c_int32
    lib.parakeet_cu_take_output.argtypes = [
      ctypes.c_uint64,
      ctypes.c_int64,
      ctypes.POINTER(ctypes.c_uint64),
      ctypes.POINTER(ctypes.c_int64),
      ctypes.POINTER(ctypes.c_int32),
      ctypes.POINTER(ctypes.c_void_p),
      ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.parakeet_cu_get_phase1_stats.restype = None
    lib.parakeet_cu_get_phase1_stats.argtypes = [ctypes.POINTER(ctypes.c_int64)]
    lib.parakeet_cu_get_graph_diag.restype = None
    lib.parakeet_cu_get_graph_diag.argtypes = [ctypes.POINTER(ctypes.c_int32)]
    lib.parakeet_cu_vendor_calls.restype = ctypes.c_int64
    lib.parakeet_cu_vendor_calls.argtypes = []
    lib.parakeet_cu_upload_bytes.restype = ctypes.c_int64
    lib.parakeet_cu_upload_bytes.argtypes = []
    lib.parakeet_cu_download_bytes.restype = ctypes.c_int64
    lib.parakeet_cu_download_bytes.argtypes = []
    lib.parakeet_cu_dag_parallel_nodes.restype = ctypes.c_int64
    lib.parakeet_cu_dag_parallel_nodes.argtypes = []
    lib.parakeet_cu_arena_plan_bytes.restype = ctypes.c_int64
    lib.parakeet_cu_arena_plan_bytes.argtypes = []
    lib.parakeet_cu_release_cached.restype = ctypes.c_int64
    lib.parakeet_cu_release_cached.argtypes = [ctypes.c_int32]
    lib.parakeet_cu_pool_stats.restype = None
    lib.parakeet_cu_pool_stats.argtypes = [ctypes.POINTER(ctypes.c_int64)]
    lib.parakeet_cu_end_call.restype = None
    lib.parakeet_cu_end_call.argtypes = [
      ctypes.POINTER(ctypes.c_int32),
      ctypes.POINTER(ctypes.c_int32),
      ctypes.c_int32,
      ctypes.POINTER(ctypes.c_int64),
      ctypes.POINTER(ctypes.c_int32),
      ctypes.POINTER(ctypes.c_int32),
    ]
    lib.parakeet_cu_end_call_fast.restype = None
    lib.parakeet_cu_end_call_fast.argtypes = [
      ctypes.POINTER(ctypes.c_int32),
      ctypes.POINTER(ctypes.c_int32),
      ctypes.c_int32,
      ctypes.POINTER(ctypes.c_int64),
      ctypes.POINTER(ctypes.c_int32),
      ctypes.POINTER(ctypes.c_int32),
    ]
    lib.parakeet_cu_load_module.restype = ctypes.c_int32
    lib.parakeet_cu_load_module.argtypes = [
      ctypes.c_void_p,
      ctypes.POINTER(ctypes.c_void_p),
      ctypes.c_char_p,
      ctypes.c_int32,
    ]
    lib.parakeet_cu_get_function.restype = ctypes.c_int32
    lib.parakeet_cu_get_function.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
    lib.parakeet_cu_unload_module.restype = ctypes.c_int32
    lib.parakeet_cu_unload_module.argtypes = [ctypes.c_void_p]
    lib.parakeet_cu_set_func_max_smem.restype = ctypes.c_int32
    lib.parakeet_cu_set_func_max_smem.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.parakeet_cu_mem_info.restype = ctypes.c_int32
    lib.parakeet_cu_mem_info.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
    lib.parakeet_cu_current_ctx.restype = ctypes.c_uint64
    lib.parakeet_cu_current_ctx.argtypes = []
    lib.parakeet_cu_set_compute_stream.restype = None
    lib.parakeet_cu_set_compute_stream.argtypes = [ctypes.c_void_p]
    lib.parakeet_cu_get_compute_stream.restype = ctypes.c_void_p
    lib.parakeet_cu_get_compute_stream.argtypes = []
    lib.parakeet_cu_overlap_available.restype = ctypes.c_int32
    lib.parakeet_cu_overlap_available.argtypes = []
    lib.parakeet_cu_has_cluster_launch.restype = ctypes.c_int32
    lib.parakeet_cu_has_cluster_launch.argtypes = []
    lib.parakeet_cu_has_tma.restype = ctypes.c_int32
    lib.parakeet_cu_has_tma.argtypes = []
    lib.parakeet_cu_init_hopper_custom.restype = ctypes.c_int32
    lib.parakeet_cu_init_hopper_custom.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.parakeet_cu_launch_cluster_ex_py.restype = ctypes.c_int32
    lib.parakeet_cu_launch_cluster_ex_py.argtypes = [
      ctypes.c_void_p,
      ctypes.c_uint32,
      ctypes.c_uint32,
      ctypes.c_uint32,
      ctypes.c_uint32,
      ctypes.c_uint32,
      ctypes.c_void_p,
      ctypes.c_void_p,
      ctypes.c_int32,
      ctypes.c_int32,
      ctypes.c_int32,
    ]
    lib.parakeet_cu_tensor_map_encode_tiled.restype = ctypes.c_int32
    lib.parakeet_cu_tensor_map_encode_tiled.argtypes = [
      ctypes.c_void_p,
      ctypes.c_int32,
      ctypes.c_uint32,
      ctypes.c_uint64,
      ctypes.POINTER(ctypes.c_uint64),
      ctypes.POINTER(ctypes.c_uint64),
      ctypes.POINTER(ctypes.c_uint32),
      ctypes.POINTER(ctypes.c_uint32),
      ctypes.c_int32,
      ctypes.c_int32,
      ctypes.c_int32,
      ctypes.c_int32,
    ]
    lib.parakeet_cu_init_overlap_custom.restype = ctypes.c_int32
    lib.parakeet_cu_init_overlap_custom.argtypes = [ctypes.c_void_p] * 11
    lib.parakeet_cu_stream_create.restype = ctypes.c_int32
    lib.parakeet_cu_stream_create.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32]
    lib.parakeet_cu_stream_destroy.restype = ctypes.c_int32
    lib.parakeet_cu_stream_destroy.argtypes = [ctypes.c_void_p]
    lib.parakeet_cu_stream_sync.restype = ctypes.c_int32
    lib.parakeet_cu_stream_sync.argtypes = [ctypes.c_void_p]
    lib.parakeet_cu_event_create.restype = ctypes.c_int32
    lib.parakeet_cu_event_create.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32]
    lib.parakeet_cu_event_destroy.restype = ctypes.c_int32
    lib.parakeet_cu_event_destroy.argtypes = [ctypes.c_void_p]
    lib.parakeet_cu_event_record.restype = ctypes.c_int32
    lib.parakeet_cu_event_record.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.parakeet_cu_event_sync.restype = ctypes.c_int32
    lib.parakeet_cu_event_sync.argtypes = [ctypes.c_void_p]
    lib.parakeet_cu_stream_wait_event.restype = ctypes.c_int32
    lib.parakeet_cu_stream_wait_event.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.parakeet_cu_htod_async.restype = ctypes.c_int32
    lib.parakeet_cu_htod_async.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    lib.parakeet_cu_dtoh_async.restype = ctypes.c_int32
    lib.parakeet_cu_dtoh_async.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p]
    lib.parakeet_cu_mem_alloc.restype = ctypes.c_int32
    lib.parakeet_cu_mem_alloc.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
    lib.parakeet_cu_mem_free.restype = ctypes.c_int32
    lib.parakeet_cu_mem_free.argtypes = [ctypes.c_uint64]
    lib.parakeet_cu_is_active.restype = ctypes.c_int32
    lib.parakeet_cu_is_active.argtypes = []
    lib.parakeet_cu_is_capturing.restype = ctypes.c_int32
    lib.parakeet_cu_is_capturing.argtypes = []
    lib.parakeet_cu_invalidate_graphs.restype = None
    lib.parakeet_cu_invalidate_graphs.argtypes = []
    lib.parakeet_cu_sync_streams.restype = ctypes.c_int32
    lib.parakeet_cu_sync_streams.argtypes = []
    lib.parakeet_cu_free_in_ctx.restype = ctypes.c_int32
    lib.parakeet_cu_free_in_ctx.argtypes = [ctypes.c_uint64, ctypes.c_void_p]
    lib.parakeet_cu_kdesc_sizeof.restype = ctypes.c_int32
    lib.parakeet_cu_kdesc_sizeof.argtypes = []
    lib.parakeet_cu_host_alloc.restype = ctypes.c_int32
    lib.parakeet_cu_host_alloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint32]
    lib.parakeet_cu_host_free.restype = ctypes.c_int32
    lib.parakeet_cu_host_free.argtypes = [ctypes.c_void_p]
    self.lib = lib
    self._tensor_map_cache = None
    self.dispatch_address = ctypes.cast(lib.parakeet_cu_dispatch, ctypes.c_void_p).value or 0
    self._gilbert_lut_ctxs: dict[int, int] = {}
    self._gilbert_luts = GilbertLutCache(
      upload_device_fn=self._upload_gilbert_lut_on_device,
      free_fn=self._free_gilbert_lut,
      device_id_fn=self.current_device,
      sync_fn=self._sync_before_gilbert_free,
      invalidate_graphs_fn=self.invalidate_graphs,
      is_capturing_fn=self.is_capturing,
      is_active_fn=self.is_active,
    )

  def current_device(self) -> int:
    """Return the active CUDA device ordinal (0 when no driver context is bound)."""
    return int(self.lib.parakeet_cu_current_device())

  def is_active(self) -> bool:
    """Return True if a native CUDA dispatch call is currently active on this thread."""
    return bool(self.lib.parakeet_cu_is_active())

  def is_capturing(self) -> bool:
    """Return True if CUDA graph recording/stream capture is currently active."""
    return bool(self.lib.parakeet_cu_is_capturing())

  def invalidate_graphs(self) -> None:
    """Invalidate all cached CUDA graphs on the current thread's pool."""
    self.lib.parakeet_cu_invalidate_graphs()

  def _sync_before_gilbert_free(self) -> None:
    rc = int(self.lib.parakeet_cu_sync_streams())
    if rc != 0:
      raise RuntimeError(f"CUDA synchronization failed before Gilbert LUT free (rc={rc})")

  def _upload_gilbert_lut(self, host_lut: np.ndarray) -> int:
    if self.is_capturing():
      raise RuntimeError(
        "Cannot allocate and upload a new Gilbert LUT during active CUDA graph capture; "
        "warm the LUT cache before entering capture"
      )
    arr = np.ascontiguousarray(host_lut, dtype=np.int32)
    dptr = self.mem_alloc(int(arr.nbytes))
    try:
      stream = self.get_compute_stream()
      self.htod_async(dptr, int(arr.ctypes.data), int(arr.nbytes), stream)
      # Synchronize upload stream before publishing dptr to the shared cache so other
      # streams hitting the cache never read in-flight HtoD DMA memory.
      rc = int(self.lib.parakeet_cu_sync_streams())
      if rc != 0:
        raise RuntimeError(f"CUDA stream sync failed after Gilbert LUT upload (rc={rc})")
    except Exception:
      self.mem_free(dptr)
      raise
    owner_ctx = int(self.lib.parakeet_cu_current_ctx())
    if owner_ctx:
      self._gilbert_lut_ctxs[dptr] = owner_ctx
    return dptr

  def _upload_gilbert_lut_on_device(self, host_lut: np.ndarray, device_id: int) -> int:
    cur_dev = self.current_device()
    if int(device_id) != cur_dev:
      raise ValueError(
        f"Gilbert LUT upload requested for device {device_id}, but active native CUDA context is on device {cur_dev}"
      )
    return self._upload_gilbert_lut(host_lut)

  def _free_gilbert_lut(self, dptr: object) -> None:
    if isinstance(dptr, int) and dptr:
      owner_ctx = self._gilbert_lut_ctxs.get(dptr, 0)
      rc = int(self.lib.parakeet_cu_free_in_ctx(int(dptr), ctypes.c_void_p(owner_ctx)))
      if rc != 0:
        raise RuntimeError(f"cuMemFree failed for Gilbert LUT (rc={rc})")
      self._gilbert_lut_ctxs.pop(dptr, None)

  def get_gilbert_lut(
    self,
    grid_m: int,
    grid_n: int,
    *,
    cluster_m: int = 1,
    cluster_n: int = 1,
    device_id: int | None = None,
  ) -> int:
    """Return a cached device pointer to the packed ``int32`` Gilbert cluster LUT."""
    return int(
      self._gilbert_luts.get_device(grid_m, grid_n, cluster_m=cluster_m, cluster_n=cluster_n, device_id=device_id)
    )

  def gilbert_lut_stats(self) -> dict[str, int]:
    """Return cache hit/miss/upload/byte counters for cached Gilbert LUT tables."""
    return self._gilbert_luts.stats()

  def clear_gilbert_luts(self, *, allow_active: bool = False, device_id: int | None = None) -> int:
    """Safely free cached Gilbert LUT device tables; return freed byte count."""
    return self._gilbert_luts.clear(allow_active=allow_active, device_id=device_id)

  def make_owner(self, dptr: int, cap: int, ctx, generation: int, device_id: int | None = None) -> _CBlockOwner:
    dev = self.lib.parakeet_cu_current_device() if device_id is None else device_id
    return _CBlockOwner(self, dptr, cap, ctx, generation, dev)

  def overlap_available(self) -> bool:
    """Return True if native 2-stream overlap driver symbols are loaded."""
    return bool(self.lib.parakeet_cu_overlap_available())

  @property
  def has_cluster_launch(self) -> bool:
    """Return True if ``cuLaunchKernelEx`` (SM90+ cluster launch) is loaded."""
    return bool(self.lib.parakeet_cu_has_cluster_launch())

  @property
  def has_tma(self) -> bool:
    """Return True if ``cuTensorMapEncodeTiled`` (SM90+ TMA) is loaded."""
    return bool(self.lib.parakeet_cu_has_tma())

  @property
  def tensor_map_cache(self):
    """Host-side bounded LRU cache for 128-byte aligned TMA ``CUtensorMap`` descriptors."""
    if self._tensor_map_cache is None:
      from .gpu_tma import TensorMapCache

      self._tensor_map_cache = TensorMapCache(encoder=self.tensor_map_encode_tiled)
    return self._tensor_map_cache

  def tensor_map_encode_tiled(
    self,
    out_addr: int,
    data_type: int,
    rank: int,
    global_addr: int,
    global_dim: tuple[int, ...],
    global_strides: tuple[int, ...],
    box_dim: tuple[int, ...],
    element_strides: tuple[int, ...],
    interleave: int,
    swizzle: int,
    l2_promotion: int,
    oob_fill: int,
  ) -> int:
    """Invoke ``cuTensorMapEncodeTiled`` via the native CUDA Driver API binding."""
    r = int(rank)
    gdim_arr = (ctypes.c_uint64 * r)(*(int(x) for x in global_dim))
    if r > 1:
      gstr_arr = (ctypes.c_uint64 * (r - 1))(*(int(x) for x in global_strides))
    else:
      gstr_arr = None
    bdim_arr = (ctypes.c_uint32 * r)(*(int(x) for x in box_dim))
    estr_arr = (ctypes.c_uint32 * r)(*(int(x) for x in element_strides))
    return int(
      self.lib.parakeet_cu_tensor_map_encode_tiled(
        ctypes.c_void_p(int(out_addr)),
        int(data_type),
        r,
        int(global_addr),
        gdim_arr,
        gstr_arr,
        bdim_arr,
        estr_arr,
        int(interleave),
        int(swizzle),
        int(l2_promotion),
        int(oob_fill),
      )
    )

  def restore_driver(self) -> int:
    """Re-initialize the native CUDA driver table from ``libcuda.so`` after mock overrides.

    Calls ``parakeet_cu_init`` and raises :class:`RuntimeError` if missing so driver-reset
    regressions never fail silently. Returns ``0`` on success or non-zero when no physical
    CUDA driver library is available on the host.
    """
    init_fn = getattr(self.lib, "parakeet_cu_init", None)
    if init_fn is None:
      raise RuntimeError("NativeCudaRuntime library does not export parakeet_cu_init")
    self.set_compute_stream(0)
    return int(init_fn())

  def set_compute_stream(self, stream: int) -> None:
    """Set the thread-local active CUDA compute stream (0 = default stream)."""
    self.lib.parakeet_cu_set_compute_stream(ctypes.c_void_p(int(stream)))

  def get_compute_stream(self) -> int:
    """Return the thread-local active CUDA compute stream handle (0 = default)."""
    return int(self.lib.parakeet_cu_get_compute_stream() or 0)

  def stream_create(self, flags: int = CU_STREAM_NON_BLOCKING) -> int:
    out = ctypes.c_void_p(0)
    rc = int(self.lib.parakeet_cu_stream_create(ctypes.byref(out), int(flags)))
    if rc != 0 or not out.value:
      raise RuntimeError(f"cuStreamCreate failed (rc={rc})")
    return int(out.value)

  def stream_destroy(self, stream: int) -> None:
    if not stream:
      return
    rc = int(self.lib.parakeet_cu_stream_destroy(ctypes.c_void_p(int(stream))))
    if rc != 0:
      raise RuntimeError(f"cuStreamDestroy failed (rc={rc})")

  def stream_sync(self, stream: int) -> None:
    rc = int(self.lib.parakeet_cu_stream_sync(ctypes.c_void_p(int(stream))))
    if rc != 0:
      raise RuntimeError(f"cuStreamSynchronize failed (rc={rc})")

  def event_create(self, flags: int = CU_EVENT_DISABLE_TIMING) -> int:
    out = ctypes.c_void_p(0)
    rc = int(self.lib.parakeet_cu_event_create(ctypes.byref(out), int(flags)))
    if rc != 0 or not out.value:
      raise RuntimeError(f"cuEventCreate failed (rc={rc})")
    return int(out.value)

  def event_destroy(self, event: int) -> None:
    if not event:
      return
    rc = int(self.lib.parakeet_cu_event_destroy(ctypes.c_void_p(int(event))))
    if rc != 0:
      raise RuntimeError(f"cuEventDestroy failed (rc={rc})")

  def event_record(self, event: int, stream: int) -> None:
    rc = int(self.lib.parakeet_cu_event_record(ctypes.c_void_p(int(event)), ctypes.c_void_p(int(stream))))
    if rc != 0:
      raise RuntimeError(f"cuEventRecord failed (rc={rc})")

  def event_sync(self, event: int) -> bool:
    """Synchronize on ``event`` if ``cuEventSynchronize`` is loaded; return False if unavailable."""
    rc = int(self.lib.parakeet_cu_event_sync(ctypes.c_void_p(int(event))))
    if rc == 0:
      return True
    if rc == -1:
      return False
    raise RuntimeError(f"cuEventSynchronize failed (rc={rc})")

  def stream_wait_event(self, stream: int, event: int) -> None:
    rc = int(self.lib.parakeet_cu_stream_wait_event(ctypes.c_void_p(int(stream)), ctypes.c_void_p(int(event))))
    if rc != 0:
      raise RuntimeError(f"cuStreamWaitEvent failed (rc={rc})")

  def htod_async(self, dst_dptr: int, src_host: int, nbytes: int, stream: int) -> None:
    if nbytes <= 0:
      return
    rc = int(
      self.lib.parakeet_cu_htod_async(
        int(dst_dptr), ctypes.c_void_p(int(src_host)), int(nbytes), ctypes.c_void_p(int(stream))
      )
    )
    if rc != 0:
      raise RuntimeError(f"cuMemcpyHtoDAsync failed (rc={rc})")

  def dtoh_async(self, dst_host: int, src_dptr: int, nbytes: int, stream: int) -> None:
    if nbytes <= 0:
      return
    rc = int(
      self.lib.parakeet_cu_dtoh_async(
        ctypes.c_void_p(int(dst_host)), int(src_dptr), int(nbytes), ctypes.c_void_p(int(stream))
      )
    )
    if rc != 0:
      raise RuntimeError(f"cuMemcpyDtoHAsync failed (rc={rc})")

  def mem_alloc(self, nbytes: int) -> int:
    out = ctypes.c_uint64(0)
    rc = int(self.lib.parakeet_cu_mem_alloc(ctypes.byref(out), max(int(nbytes), 1)))
    if rc == 2:
      raise MemoryError(f"cuMemAlloc out of memory requesting {nbytes} bytes")
    if rc != 0 or not out.value:
      raise RuntimeError(f"cuMemAlloc failed (rc={rc})")
    return int(out.value)

  def mem_free(self, dptr: int) -> None:
    if not dptr:
      return
    rc = int(self.lib.parakeet_cu_mem_free(int(dptr)))
    if rc != 0:
      raise RuntimeError(f"cuMemFree failed (rc={rc})")

  def host_alloc(self, nbytes: int, flags: int = CU_MEMHOSTALLOC_PORTABLE) -> int:
    out = ctypes.c_void_p(0)
    rc = int(self.lib.parakeet_cu_host_alloc(ctypes.byref(out), max(int(nbytes), 1), int(flags)))
    if rc == 2:
      raise MemoryError(f"cuMemHostAlloc out of memory requesting {nbytes} bytes")
    if rc != 0 or not out.value:
      raise RuntimeError(f"cuMemHostAlloc failed (rc={rc})")
    return int(out.value)

  def host_free(self, ptr: int) -> None:
    if not ptr:
      return
    rc = int(self.lib.parakeet_cu_host_free(ctypes.c_void_p(int(ptr))))
    if rc != 0:
      raise RuntimeError(f"cuMemFreeHost failed (rc={rc})")

  def release_cached_arenas(self, *, allow_active: bool = False) -> int:
    """Release idle cached GPU arenas, Split-K workspaces, Gilbert LUTs, freelist blocks, and TMA descriptors."""
    if self._tensor_map_cache is not None:
      self._tensor_map_cache.clear()
    freed = int(self.lib.parakeet_cu_release_cached(1 if allow_active else 0))
    if len(self._gilbert_luts) or self._gilbert_luts.pending_deferred_count:
      freed += self._gilbert_luts.clear(allow_active=allow_active)
    return freed

  def mem_info(self) -> tuple[int, int] | None:
    """Query live ``(free_bytes, total_bytes)`` via ``cuMemGetInfo``, or None."""
    free_b = ctypes.c_uint64(0)
    total_b = ctypes.c_uint64(0)
    if self.lib.parakeet_cu_mem_info(ctypes.byref(free_b), ctypes.byref(total_b)) != 1:
      return None
    return int(free_b.value), int(total_b.value)

  def current_context_key(self) -> tuple[str, int] | None:
    """Return an opaque key identifying the calling thread's active ``CUcontext``."""
    fn = getattr(self.lib, "parakeet_cu_current_ctx", None)
    if fn is None:
      return None
    ctx = int(fn())
    return ("native", ctx) if ctx else None

  def pool_stats(self) -> dict[str, int]:
    """Return lightweight byte counters for the current host thread's native CUDA pool."""
    out = (ctypes.c_int64 * 6)()
    self.lib.parakeet_cu_pool_stats(out)
    return {
      "parakeet_arena_bytes": int(out[0]),
      "parakeet_freelist_bytes": int(out[1]),
      "parakeet_splitk_ws_bytes": int(out[2]),
      "parakeet_cublaslt_ws_bytes": int(out[3]),
      "parakeet_evicted_bytes_total": int(out[4]),
      "parakeet_eviction_count": int(out[5]),
    }

  def load_ptx_module(self, ptx_bytes: bytes, func_names: list[str]) -> tuple[int, dict[str, int]]:
    """Load a null-terminated PTX/CUBIN image via ``cuModuleLoadDataEx`` and resolve ``CUfunction`` handles."""
    buf = ctypes.create_string_buffer(ptx_bytes)
    mod = ctypes.c_void_p(0)
    err_buf = ctypes.create_string_buffer(4096)
    rc = self.lib.parakeet_cu_load_module(ctypes.cast(buf, ctypes.c_void_p), ctypes.byref(mod), err_buf, len(err_buf))
    if rc != 0 or not mod.value:
      msg = err_buf.value.decode("utf-8", errors="replace").strip()
      raise RuntimeError(f"cuModuleLoadDataEx failed (rc={rc}): {msg or 'no JIT log'}")
    funcs: dict[str, int] = {}
    try:
      for name in func_names:
        fn = ctypes.c_void_p(0)
        frc = self.lib.parakeet_cu_get_function(mod, name.encode("utf-8"), ctypes.byref(fn))
        if frc != 0 or not fn.value:
          raise RuntimeError(f"cuModuleGetFunction({name!r}) failed (rc={frc})")
        funcs[name] = int(fn.value)
    except Exception:
      self.lib.parakeet_cu_unload_module(mod)
      raise
    return int(mod.value), funcs

  def unload_module(self, mod_handle: int) -> None:
    if mod_handle:
      self.lib.parakeet_cu_unload_module(ctypes.c_void_p(mod_handle))


def try_load_native_cuda_rt() -> NativeCudaRuntime | None:
  """Load the native C CUDA dispatch runtime on Linux with NVIDIA driver, or None."""
  if not sys.platform.startswith("linux"):
    return None
  try:
    return NativeCudaRuntime()
  except Exception:  # noqa: BLE001
    return None
