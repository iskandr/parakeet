/* Optional CUDA toolkit extension. Descriptors and algorithms are local to
   the native runtime's context/stream pool. All matrices are column-major
   views of the caller's row-major C^T = B^T A^T problem. */
#include <cublasLt.h>
#include <cuda_runtime_api.h>
#include <float.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define PARAKEET_EXPORT __attribute__((visibility("default")))
#define PARAKEET_LT_SLOTS 256
#define PARAKEET_LT_CANDIDATES 16

typedef struct {
  int m, n, k, trans_a, trans_b, lda, ldb, ldc, storage, batch, has_bias, has_res;
  int64_t sa, sb, sc;
} parakeet_lt_shape;

typedef struct {
  parakeet_lt_shape shape;
  cublasLtMatmulDesc_t operation;
  cublasLtMatrixLayout_t a, b, c;
  cublasLtMatmulAlgo_t algorithm;
  int valid;
} parakeet_lt_plan;

typedef struct {
  cublasLtHandle_t handle;
  cublasLtMatmulPreference_t pref_f32;
  cublasLtMatmulPreference_t pref_lowp;
  parakeet_lt_plan plans[PARAKEET_LT_SLOTS];
  unsigned used, next;
} parakeet_lt_pool;

static void clear_plan(parakeet_lt_plan *p) {
  if (p->operation) cublasLtMatmulDescDestroy(p->operation);
  if (p->a) cublasLtMatrixLayoutDestroy(p->a);
  if (p->b) cublasLtMatrixLayoutDestroy(p->b);
  if (p->c) cublasLtMatrixLayoutDestroy(p->c);
  memset(p, 0, sizeof(*p));
}

PARAKEET_EXPORT void parakeet_lt_destroy(void *state) {
  parakeet_lt_pool *pool = state;
  if (!pool) return;
  for (unsigned i = 0; i < pool->used; ++i) clear_plan(&pool->plans[i]);
  if (pool->pref_f32) cublasLtMatmulPreferenceDestroy(pool->pref_f32);
  if (pool->pref_lowp) cublasLtMatmulPreferenceDestroy(pool->pref_lowp);
  if (pool->handle) cublasLtDestroy(pool->handle);
  free(pool);
}

static int init_preference(cublasLtMatmulPreference_t *pref, uint64_t limit, uint32_t alignment, int restrict_lowp_reduction) {
  if (cublasLtMatmulPreferenceCreate(pref) ||
      cublasLtMatmulPreferenceSetAttribute(*pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &limit, sizeof(limit)) ||
      cublasLtMatmulPreferenceSetAttribute(*pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &alignment, sizeof(alignment)) ||
      cublasLtMatmulPreferenceSetAttribute(*pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &alignment, sizeof(alignment)) ||
      cublasLtMatmulPreferenceSetAttribute(*pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &alignment, sizeof(alignment)) ||
      cublasLtMatmulPreferenceSetAttribute(*pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &alignment, sizeof(alignment)))
    return 1;
  if (restrict_lowp_reduction) {
    /* Restrict split-K reductions on float16/bfloat16 to compute type (FP32) so
       half-precision GEMMs never lose accuracy through 16-bit INPLACE or OUTPUT_TYPE
       partial reductions. FP32/TF32 outputs are already 32-bit, so pref_f32 leaves
       all reduction schemes enabled for optimal heuristic tile selection. */
    uint32_t reduction_mask = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
    if (cublasLtMatmulPreferenceSetAttribute(*pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &reduction_mask, sizeof(reduction_mask)))
      return 1;
  }
  return 0;
}

PARAKEET_EXPORT void *parakeet_lt_create(size_t workspace_bytes) {
  parakeet_lt_pool *pool = calloc(1, sizeof(*pool));
  if (!pool) return NULL;
  uint64_t limit = workspace_bytes;
  uint32_t alignment = 16;  /* validated at each dispatch, including subviews */
  if (cublasLtCreate(&pool->handle) ||
      init_preference(&pool->pref_f32, limit, alignment, 0) ||
      init_preference(&pool->pref_lowp, limit, alignment, 1)) {
    parakeet_lt_destroy(pool);
    return NULL;
  }
  return pool;
}

/* Select once on the caller's stream using its real operand layouts.
   A private output keeps the trials independent of the caller's result. */
static void choose_algorithm(parakeet_lt_pool *pool, parakeet_lt_plan *p, int count,
                             const cublasLtMatmulHeuristicResult_t *candidates,
                             cudaStream_t stream, void *workspace, size_t bytes,
                             const void *a, const void *b) {
  enum cudaStreamCaptureStatus capture;
  if (count < 2 || cudaStreamIsCapturing(stream, &capture) != cudaSuccess ||
      capture != cudaStreamCaptureStatusNone) return;
  /* storage: 1=float32(TF32), 2=float16, 3=bfloat16, 4=float32_exact */
  size_t itemsize = (p->shape.storage == 1 || p->shape.storage == 4) ? sizeof(float) : sizeof(uint16_t);
  uint64_t elements = (uint64_t)(p->shape.n - 1) * p->shape.ldc + p->shape.m;
  uint64_t capacity = (128u << 20) / itemsize;
  if (elements > capacity) return;
  if (p->shape.batch > 1) {
    if ((uint64_t)p->shape.sc > (capacity-elements)/(p->shape.batch-1)) return;
    elements += (uint64_t)p->shape.sc * (p->shape.batch-1);
  }
  void *trial = NULL;
  cudaEvent_t start = NULL, stop = NULL;
  const float alpha = 1.f, beta = p->shape.has_res ? 1.f : 0.f;
  if (cudaEventCreate(&start) != cudaSuccess || cudaEventCreate(&stop) != cudaSuccess ||
      cudaMallocAsync((void **)&trial, elements * itemsize, stream) != cudaSuccess) goto done;
  if (p->shape.has_res && cudaMemsetAsync(trial, 0, elements * itemsize, stream) != cudaSuccess) goto done;
  float fastest = FLT_MAX;
  for (int i = 0; i < count; ++i) {
    if (candidates[i].state != CUBLAS_STATUS_SUCCESS || candidates[i].workspaceSize > bytes) continue;
    int ok = 1;
    for (int j = 0; j < 4; ++j) {
      if (j == 1 && cudaEventRecord(start, stream) != cudaSuccess) { ok = 0; break; }
      if (cublasLtMatmul(pool->handle, p->operation, &alpha, a, p->a, b, p->b, &beta,
                        trial, p->c, trial, p->c, &candidates[i].algo, workspace, bytes, stream)) {
        ok = 0;
        break;
      }
    }
    if (!ok || cudaEventRecord(stop, stream) != cudaSuccess || cudaEventSynchronize(stop) != cudaSuccess) continue;
    float elapsed;
    if (cudaEventElapsedTime(&elapsed, start, stop) == cudaSuccess && elapsed < fastest) {
      fastest = elapsed;
      p->algorithm = candidates[i].algo;
    }
  }
done:
  if (trial) cudaFreeAsync(trial, stream);
  if (stop) cudaEventDestroy(stop);
  if (start) cudaEventDestroy(start);
}

static int set_batch(cublasLtMatrixLayout_t layout, int count, int64_t stride) {
  if (count == 1) return 0;
  return cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &count, sizeof(count)) ||
         cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride));
}

static parakeet_lt_plan *lookup(parakeet_lt_pool *pool, parakeet_lt_shape shape, cudaStream_t stream,
                          void *workspace, size_t bytes, const void *a, const void *b,
                          const void *bias) {
  for (unsigned i = 0; i < pool->used; ++i)
    if (!memcmp(&pool->plans[i].shape, &shape, sizeof(shape))) return &pool->plans[i];
  unsigned slot = pool->used < PARAKEET_LT_SLOTS ? pool->used++ : pool->next++ % PARAKEET_LT_SLOTS;
  parakeet_lt_plan *p = &pool->plans[slot];
  clear_plan(p);
  p->shape = shape;
  cublasOperation_t ta = shape.trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
  cublasOperation_t tb = shape.trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
  cublasLtMatmulHeuristicResult_t candidates[PARAKEET_LT_CANDIDATES];
  int count = 0;
  /* storage: 1=float32(TF32), 2=float16, 3=bfloat16, 4=float32_exact */
  cudaDataType_t type = (shape.storage == 1 || shape.storage == 4) ? CUDA_R_32F : shape.storage == 2 ? CUDA_R_16F : CUDA_R_16BF;
  cublasComputeType_t compute = shape.storage == 1 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
  if (cublasLtMatmulDescCreate(&p->operation, compute, CUDA_R_32F) ||
      cublasLtMatmulDescSetAttribute(p->operation, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) ||
      cublasLtMatmulDescSetAttribute(p->operation, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)))
    return p;
  if (shape.has_bias) {
    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    if (cublasLtMatmulDescSetAttribute(p->operation, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)) ||
        cublasLtMatmulDescSetAttribute(p->operation, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &type, sizeof(type)) ||
        cublasLtMatmulDescSetAttribute(p->operation, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)))
      return p;
  }
  cublasLtMatmulPreference_t pref = (shape.storage == 1 || shape.storage == 4) ? pool->pref_f32 : pool->pref_lowp;
  if (cublasLtMatrixLayoutCreate(&p->a, type, shape.trans_a ? shape.k : shape.m, shape.trans_a ? shape.m : shape.k, shape.lda) ||
      cublasLtMatrixLayoutCreate(&p->b, type, shape.trans_b ? shape.n : shape.k, shape.trans_b ? shape.k : shape.n, shape.ldb) ||
      cublasLtMatrixLayoutCreate(&p->c, type, shape.m, shape.n, shape.ldc) ||
      set_batch(p->a, shape.batch, shape.sa) || set_batch(p->b, shape.batch, shape.sb) ||
      set_batch(p->c, shape.batch, shape.sc) ||
      cublasLtMatmulAlgoGetHeuristic(pool->handle, p->operation, p->a, p->b, p->c, p->c,
                                    pref, PARAKEET_LT_CANDIDATES, candidates, &count) ||
      count == 0 || candidates[0].state != CUBLAS_STATUS_SUCCESS) return p;
  p->algorithm = candidates[0].algo;
  choose_algorithm(pool, p, count, candidates, stream, workspace, bytes, a, b);
  p->valid = 1;
  return p;
}

PARAKEET_EXPORT int parakeet_lt_gemm(void *state, void *stream, void *workspace, size_t bytes,
                         int m, int n, int k, int ta, int tb, const void *a, int lda,
                         const void *b, int ldb, void *c, int ldc, int storage, int batch,
                         int64_t sa, int64_t sb, int64_t sc, const void *bias, const void *res) {
  parakeet_lt_pool *pool = state;
  parakeet_lt_shape shape;
  memset(&shape, 0, sizeof(shape));
  shape.m = m;
  shape.n = n;
  shape.k = k;
  shape.trans_a = ta;
  shape.trans_b = tb;
  shape.lda = lda;
  shape.ldb = ldb;
  shape.ldc = ldc;
  shape.storage = storage;
  shape.batch = batch;
  shape.has_bias = bias != NULL;
  shape.has_res = res != NULL;
  shape.sa = sa;
  shape.sb = sb;
  shape.sc = sc;
  parakeet_lt_plan *p = lookup(pool, shape, (cudaStream_t)stream, workspace, bytes, a, b, bias);
  if (!p->valid) return 0;
  if (bias != NULL &&
      cublasLtMatmulDescSetAttribute(p->operation, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)))
    return 0;
  const float alpha = 1.f, beta = res != NULL ? 1.f : 0.f;
  const void *c_in = res != NULL ? res : c;
  cublasStatus_t rc = cublasLtMatmul(pool->handle, p->operation, &alpha, a, p->a, b, p->b, &beta,
                                    c_in, p->c, c, p->c, &p->algorithm, workspace, bytes, (cudaStream_t)stream);
  return rc == CUBLAS_STATUS_SUCCESS;
}
