#ifndef TOPK_H
#define TOPK_H

#include <stdint.h>

#if defined(_WIN32) && defined(TOPK_BUILD_DLL)
#define TOPK_API __declspec(dllexport)
#else
#define TOPK_API
#endif

#define TOPK_OK 0
#define TOPK_ERR_ARGS -1
#define TOPK_ERR_IO -2
#define TOPK_ERR_META -3
#define TOPK_ERR_MEM -4
#define TOPK_ERR_TAMANO -5

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ModeloC ModeloC;

TOPK_API int topk_max_hilos(void);

TOPK_API int topk_modelo_N(const ModeloC *m);
TOPK_API int topk_modelo_d(const ModeloC *m);

TOPK_API int topk_dot_exacto(
    const float *V,
    const float *u,
    int N,
    int d,
    const int32_t *excl,
    int n_excl,
    int k,
    int num_hilos,
    int32_t *out_idx,
    float *out_scores
);

TOPK_API int topk_lote_dot_exacto(
    const float *V,
    const float *U,
    int B,
    int N,
    int d,
    const int64_t *excl_indptr,
    const int32_t *excl_indices,
    int k,
    int num_hilos,
    int32_t *out_idx,
    float *out_scores,
    int32_t *out_counts
);

TOPK_API int topk_cargar_modelo(const char *carpeta, ModeloC **out_m);
TOPK_API void topk_liberar_modelo(ModeloC *m);

TOPK_API int topk_calcular_u(
    const ModeloC *m,
    const int32_t *A_idx,
    const float *A_w,
    int nA,
    const int32_t *B_idx,
    const float *B_w,
    int nB,
    float *out_u
);

TOPK_API int topk_recomendar_modelo(
    const ModeloC *m,
    const int32_t *A_idx,
    const float *A_w,
    int nA,
    const int32_t *B_idx,
    const float *B_w,
    int nB,
    const int32_t *excl,
    int n_excl,
    int k,
    int num_hilos,
    int32_t *out_idx,
    float *out_scores,
    float *out_u
);

TOPK_API int topk_desde_carpeta(
    const char *carpeta,
    int k,
    int num_hilos,
    int32_t *out_idx,
    float *out_scores,
    float *out_u
);

#ifdef __cplusplus
}
#endif

#endif
