/* Optional CUDA toolkit extension. Descriptors and algorithms are local to
   the native runtime's context/stream pool. All matrices are column-major
   views of the caller's row-major C^T = B^T A^T problem. */
#include <cublasLt.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define PK_EXPORT __attribute__((visibility("default")))
#define PK_LT_SLOTS 48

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

static pk_lt_plan *lookup(pk_lt_pool *pool, pk_lt_shape shape) {
  for (unsigned i = 0; i < pool->used; ++i)
    if (!memcmp(&pool->plans[i].shape, &shape, sizeof(shape))) return &pool->plans[i];
  unsigned slot = pool->used < PK_LT_SLOTS ? pool->used++ : pool->next++ % PK_LT_SLOTS;
  pk_lt_plan *p = &pool->plans[slot];
  clear_plan(p);
  p->shape = shape;
  cublasOperation_t ta = shape.trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
  cublasOperation_t tb = shape.trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
  cublasLtMatmulHeuristicResult_t best;
  int count = 0;
  if (cublasLtMatmulDescCreate(&p->operation, CUBLAS_COMPUTE_32F_FAST_TF32, CUDA_R_32F) ||
      cublasLtMatmulDescSetAttribute(p->operation, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) ||
      cublasLtMatmulDescSetAttribute(p->operation, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) ||
      cublasLtMatrixLayoutCreate(&p->a, CUDA_R_32F, shape.trans_a ? shape.k : shape.m, shape.trans_a ? shape.m : shape.k, shape.lda) ||
      cublasLtMatrixLayoutCreate(&p->b, CUDA_R_32F, shape.trans_b ? shape.n : shape.k, shape.trans_b ? shape.k : shape.n, shape.ldb) ||
      cublasLtMatrixLayoutCreate(&p->c, CUDA_R_32F, shape.m, shape.n, shape.ldc) ||
      cublasLtMatmulAlgoGetHeuristic(pool->handle, p->operation, p->a, p->b, p->c, p->c,
                                    pool->preference, 1, &best, &count) ||
      count == 0 || best.state != CUBLAS_STATUS_SUCCESS) return p;
  p->algorithm = best.algo;
  p->valid = 1;
  return p;
}

PK_EXPORT int pk_lt_gemm(void *state, void *stream, void *workspace, size_t bytes,
                         int m, int n, int k, int ta, int tb, const float *a, int lda,
                         const float *b, int ldb, float *c, int ldc) {
  pk_lt_pool *pool = state;
  pk_lt_shape shape = {m,n,k,ta,tb,lda,ldb,ldc};
  pk_lt_plan *p = lookup(pool, shape);
  if (!p->valid) return 0;
  const float alpha = 1.f, beta = 0.f;
  cublasStatus_t rc = cublasLtMatmul(pool->handle, p->operation, &alpha, a, p->a, b, p->b, &beta,
                                    c, p->c, c, p->c, &p->algorithm, workspace, bytes, (cudaStream_t)stream);
  return rc == CUBLAS_STATUS_SUCCESS;
}
