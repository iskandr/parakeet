/* Optional CUDA toolkit extension. Descriptors and algorithms are local to
   the native runtime's context/stream pool. All matrices are column-major
   views of the caller's row-major C^T = B^T A^T problem. */
#include <cublasLt.h>
#include <cuda_runtime_api.h>
#include <float.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define PK_EXPORT __attribute__((visibility("default")))
#define PK_LT_SLOTS 48
#define PK_LT_CANDIDATES 8

typedef struct {
  int m, n, k, trans_a, trans_b, lda, ldb, ldc;
} pk_lt_shape;

typedef struct {
  pk_lt_shape shape;
  cublasLtMatmulDesc_t operation;
  cublasLtMatrixLayout_t a, b, c;
  cublasLtMatmulAlgo_t algorithm;
  int valid;
} pk_lt_plan;

typedef struct {
  cublasLtHandle_t handle;
  cublasLtMatmulPreference_t preference;
  pk_lt_plan plans[PK_LT_SLOTS];
  unsigned used, next;
} pk_lt_pool;

static void clear_plan(pk_lt_plan *p) {
  if (p->operation) cublasLtMatmulDescDestroy(p->operation);
  if (p->a) cublasLtMatrixLayoutDestroy(p->a);
  if (p->b) cublasLtMatrixLayoutDestroy(p->b);
  if (p->c) cublasLtMatrixLayoutDestroy(p->c);
  memset(p, 0, sizeof(*p));
}

PK_EXPORT void pk_lt_destroy(void *state) {
  pk_lt_pool *pool = state;
  if (!pool) return;
  for (unsigned i = 0; i < pool->used; ++i) clear_plan(&pool->plans[i]);
  if (pool->preference) cublasLtMatmulPreferenceDestroy(pool->preference);
  if (pool->handle) cublasLtDestroy(pool->handle);
  free(pool);
}

PK_EXPORT void *pk_lt_create(size_t workspace_bytes) {
  pk_lt_pool *pool = calloc(1, sizeof(*pool));
  if (!pool) return NULL;
  uint64_t limit = workspace_bytes;
  uint32_t alignment = 16;  /* validated at each dispatch, including subviews */
  if (cublasLtCreate(&pool->handle) || cublasLtMatmulPreferenceCreate(&pool->preference) ||
      cublasLtMatmulPreferenceSetAttribute(pool->preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &limit, sizeof(limit)) ||
      cublasLtMatmulPreferenceSetAttribute(pool->preference, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &alignment, sizeof(alignment)) ||
      cublasLtMatmulPreferenceSetAttribute(pool->preference, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &alignment, sizeof(alignment)) ||
      cublasLtMatmulPreferenceSetAttribute(pool->preference, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &alignment, sizeof(alignment)) ||
      cublasLtMatmulPreferenceSetAttribute(pool->preference, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &alignment, sizeof(alignment))) {
    pk_lt_destroy(pool);
    return NULL;
  }
  return pool;
}

/* Select once on the caller's stream using its real operand layouts.
   A private output keeps the trials independent of the caller's result. */
static void choose_algorithm(pk_lt_pool *pool, pk_lt_plan *p, int count,
                             const cublasLtMatmulHeuristicResult_t *candidates,
                             cudaStream_t stream, void *workspace, size_t bytes,
                             const float *a, const float *b) {
  cudaStreamCaptureStatus capture;
  if (count < 2 || cudaStreamIsCapturing(stream, &capture) != cudaSuccess ||
      capture != cudaStreamCaptureStatusNone) return;
  uint64_t elements = (uint64_t)p->shape.ldc * p->shape.n;
  if (elements > (128u << 20) / sizeof(float)) return;
  float *trial = NULL;
  cudaEvent_t start = NULL, stop = NULL;
  const float alpha = 1.f, beta = 0.f;
  if (cudaEventCreate(&start) != cudaSuccess || cudaEventCreate(&stop) != cudaSuccess ||
      cudaMallocAsync((void **)&trial, elements * sizeof(float), stream) != cudaSuccess) goto done;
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

static pk_lt_plan *lookup(pk_lt_pool *pool, pk_lt_shape shape, cudaStream_t stream,
                          void *workspace, size_t bytes, const float *a, const float *b) {
  for (unsigned i = 0; i < pool->used; ++i)
    if (!memcmp(&pool->plans[i].shape, &shape, sizeof(shape))) return &pool->plans[i];
  unsigned slot = pool->used < PK_LT_SLOTS ? pool->used++ : pool->next++ % PK_LT_SLOTS;
  pk_lt_plan *p = &pool->plans[slot];
  clear_plan(p);
  p->shape = shape;
  cublasOperation_t ta = shape.trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
  cublasOperation_t tb = shape.trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
  cublasLtMatmulHeuristicResult_t candidates[PK_LT_CANDIDATES];
  int count = 0;
  if (cublasLtMatmulDescCreate(&p->operation, CUBLAS_COMPUTE_32F_FAST_TF32, CUDA_R_32F) ||
      cublasLtMatmulDescSetAttribute(p->operation, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) ||
      cublasLtMatmulDescSetAttribute(p->operation, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) ||
      cublasLtMatrixLayoutCreate(&p->a, CUDA_R_32F, shape.trans_a ? shape.k : shape.m, shape.trans_a ? shape.m : shape.k, shape.lda) ||
      cublasLtMatrixLayoutCreate(&p->b, CUDA_R_32F, shape.trans_b ? shape.n : shape.k, shape.trans_b ? shape.k : shape.n, shape.ldb) ||
      cublasLtMatrixLayoutCreate(&p->c, CUDA_R_32F, shape.m, shape.n, shape.ldc) ||
      cublasLtMatmulAlgoGetHeuristic(pool->handle, p->operation, p->a, p->b, p->c, p->c,
                                    pool->preference, PK_LT_CANDIDATES, candidates, &count) ||
      count == 0 || candidates[0].state != CUBLAS_STATUS_SUCCESS) return p;
  p->algorithm = candidates[0].algo;
  choose_algorithm(pool, p, count, candidates, stream, workspace, bytes, a, b);
  p->valid = 1;
  return p;
}

PK_EXPORT int pk_lt_gemm(void *state, void *stream, void *workspace, size_t bytes,
                         int m, int n, int k, int ta, int tb, const float *a, int lda,
                         const float *b, int ldb, float *c, int ldc) {
  pk_lt_pool *pool = state;
  pk_lt_shape shape = {m,n,k,ta,tb,lda,ldb,ldc};
  pk_lt_plan *p = lookup(pool, shape, (cudaStream_t)stream, workspace, bytes, a, b);
  if (!p->valid) return 0;
  const float alpha = 1.f, beta = 0.f;
  cublasStatus_t rc = cublasLtMatmul(pool->handle, p->operation, &alpha, a, p->a, b, p->b, &beta,
                                    c, p->c, c, p->c, &p->algorithm, workspace, bytes, (cudaStream_t)stream);
  return rc == CUBLAS_STATUS_SUCCESS;
}
