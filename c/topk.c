#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200112L
#endif

#include "topk_interno.h"

#include <math.h>
#include <omp.h>
#include <stdlib.h>
#include <string.h>

#define TOPK_UMBRAL_HEAP 2048

typedef struct {
    float s;
    int32_t i;
} ParTopK;

static inline int es_mejor(ParTopK a, ParTopK b) {
    if (a.s > b.s) {
        return 1;
    }
    if (a.s < b.s) {
        return 0;
    }
    return a.i < b.i;
}

static inline int es_peor(ParTopK a, ParTopK b) {
    return es_mejor(b, a);
}

static int cmp_desc(const void *pa, const void *pb) {
    const ParTopK *a = (const ParTopK *)pa;
    const ParTopK *b = (const ParTopK *)pb;
    if (a->s > b->s) {
        return -1;
    }
    if (a->s < b->s) {
        return 1;
    }
    if (a->i < b->i) {
        return -1;
    }
    if (a->i > b->i) {
        return 1;
    }
    return 0;
}

static inline void heap_subir(ParTopK *heap, int pos) {
    while (pos > 0) {
        int padre = (pos - 1) / 2;
        if (es_peor(heap[pos], heap[padre])) {
            ParTopK tmp = heap[pos];
            heap[pos] = heap[padre];
            heap[padre] = tmp;
            pos = padre;
        } else {
            break;
        }
    }
}

static inline void heap_hundir(ParTopK *heap, int n, int pos) {
    for (;;) {
        int izq = 2 * pos + 1;
        int der = izq + 1;
        int peor = pos;
        if (izq < n && es_peor(heap[izq], heap[peor])) {
            peor = izq;
        }
        if (der < n && es_peor(heap[der], heap[peor])) {
            peor = der;
        }
        if (peor == pos) {
            break;
        }
        ParTopK tmp = heap[pos];
        heap[pos] = heap[peor];
        heap[peor] = tmp;
        pos = peor;
    }
}

/* 8 acumuladores independientes rompen la cadena de dependencia de suma flotante con -O2. */
static inline float producto_escalar_fila(const float * restrict fila, const float * restrict u, int d) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    int c = 0;
    for (; c + 8 <= d; c += 8) {
        a0 += fila[c] * u[c];
        a1 += fila[c + 1] * u[c + 1];
        a2 += fila[c + 2] * u[c + 2];
        a3 += fila[c + 3] * u[c + 3];
        a4 += fila[c + 4] * u[c + 4];
        a5 += fila[c + 5] * u[c + 5];
        a6 += fila[c + 6] * u[c + 6];
        a7 += fila[c + 7] * u[c + 7];
    }
    float acc = ((a0 + a4) + (a1 + a5)) + ((a2 + a6) + (a3 + a7));
    for (; c < d; c++) {
        acc += fila[c] * u[c];
    }
    return acc;
}

static int topk_secuencial_heap(
    const float * restrict V,
    const float * restrict u,
    int N,
    int d,
    const uint8_t * restrict mask,
    int k,
    ParTopK * restrict heap,
    int32_t * restrict out_idx,
    float * restrict out_scores
) {
    int cnt = 0;
    for (int i = 0; i < N; i++) {
        if (mask && mask[i]) {
            continue;
        }
        float acc = producto_escalar_fila(V + (size_t)i * (size_t)d, u, d);
        if (!isfinite(acc)) {
            continue;
        }
        ParTopK cand = {acc, (int32_t)i};
        if (cnt < k) {
            heap[cnt] = cand;
            heap_subir(heap, cnt);
            cnt++;
        } else if (es_mejor(cand, heap[0])) {
            heap[0] = cand;
            heap_hundir(heap, cnt, 0);
        }
    }
    if (cnt > 1) {
        qsort(heap, (size_t)cnt, sizeof(ParTopK), cmp_desc);
    }
    for (int j = 0; j < cnt; j++) {
        out_idx[j] = heap[j].i;
        out_scores[j] = heap[j].s;
    }
    return cnt;
}

static int topk_secuencial_completo(
    const float * restrict V,
    const float * restrict u,
    int N,
    int d,
    const uint8_t * restrict mask,
    int k,
    float * restrict scores,
    ParTopK * restrict pares,
    int32_t * restrict out_idx,
    float * restrict out_scores
) {
    for (int i = 0; i < N; i++) {
        if (mask && mask[i]) {
            scores[i] = -INFINITY;
            continue;
        }
        scores[i] = producto_escalar_fila(V + (size_t)i * (size_t)d, u, d);
    }
    int cnt = 0;
    for (int i = 0; i < N; i++) {
        float val = scores[i];
        if (isfinite(val)) {
            pares[cnt].s = val;
            pares[cnt].i = (int32_t)i;
            cnt++;
        }
    }
    if (cnt > 1) {
        qsort(pares, (size_t)cnt, sizeof(ParTopK), cmp_desc);
    }
    int res = (cnt < k) ? cnt : k;
    for (int j = 0; j < res; j++) {
        out_idx[j] = pares[j].i;
        out_scores[j] = pares[j].s;
    }
    return res;
}

TOPK_API int topk_max_hilos(void) {
    return omp_get_max_threads();
}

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
) {
    if (!V || !u) {
        return TOPK_ERR_ARGS;
    }
    if (N <= 0 || d <= 0 || k <= 0) {
        return 0;
    }
    if (!out_idx || !out_scores) {
        return TOPK_ERR_ARGS;
    }
    if (n_excl > 0 && !excl) {
        return TOPK_ERR_ARGS;
    }

    uint8_t *mask = NULL;
    if (excl && n_excl > 0) {
        mask = (uint8_t *)calloc((size_t)N, 1);
        if (!mask) {
            return TOPK_ERR_MEM;
        }
        for (int j = 0; j < n_excl; j++) {
            int32_t idx = excl[j];
            if (idx >= 0 && idx < N) {
                mask[idx] = 1;
            }
        }
    }

    int hilos = (num_hilos > 0) ? num_hilos : omp_get_max_threads();
    if (hilos < 1) {
        hilos = 1;
    }

    int res = 0;

    if (k <= TOPK_UMBRAL_HEAP && k < N / 4) {
        if (hilos == 1 || omp_in_parallel()) {
            ParTopK *heap = (ParTopK *)malloc((size_t)k * sizeof(ParTopK));
            if (!heap) {
                free(mask);
                return TOPK_ERR_MEM;
            }
            res = topk_secuencial_heap(V, u, N, d, mask, k, heap, out_idx, out_scores);
            free(heap);
        } else {
            ParTopK *heaps = (ParTopK *)malloc((size_t)hilos * (size_t)k * sizeof(ParTopK));
            int *counts = (int *)calloc((size_t)hilos, sizeof(int));
            if (!heaps || !counts) {
                free(heaps);
                free(counts);
                free(mask);
                return TOPK_ERR_MEM;
            }

#pragma omp parallel num_threads(hilos)
            {
                int tid = omp_get_thread_num();
                ParTopK *mi_heap = heaps + (size_t)tid * (size_t)k;
                int cnt = 0;

#pragma omp for schedule(static) nowait
                for (int i = 0; i < N; i++) {
                    if (mask && mask[i]) {
                        continue;
                    }
                    float acc = producto_escalar_fila(V + (size_t)i * (size_t)d, u, d);
                    if (!isfinite(acc)) {
                        continue;
                    }
                    ParTopK cand = {acc, (int32_t)i};
                    if (cnt < k) {
                        mi_heap[cnt] = cand;
                        heap_subir(mi_heap, cnt);
                        cnt++;
                    } else if (es_mejor(cand, mi_heap[0])) {
                        mi_heap[0] = cand;
                        heap_hundir(mi_heap, cnt, 0);
                    }
                }
                counts[tid] = cnt;
            }

            int total = 0;
            for (int t = 0; t < hilos; t++) {
                int c = counts[t];
                if (c > 0) {
                    size_t src = (size_t)t * (size_t)k;
                    if ((size_t)total != src) {
                        memmove(heaps + total, heaps + src, (size_t)c * sizeof(ParTopK));
                    }
                    total += c;
                }
            }
            if (total > 1) {
                qsort(heaps, (size_t)total, sizeof(ParTopK), cmp_desc);
            }
            res = (total < k) ? total : k;
            for (int j = 0; j < res; j++) {
                out_idx[j] = heaps[j].i;
                out_scores[j] = heaps[j].s;
            }
            free(heaps);
            free(counts);
        }
    } else {
        float *scores = (float *)topk_aligned_alloc_64((size_t)N * sizeof(float));
        ParTopK *pares = (ParTopK *)malloc((size_t)N * sizeof(ParTopK));
        if (!scores || !pares) {
            topk_liberar_64(scores);
            free(pares);
            free(mask);
            return TOPK_ERR_MEM;
        }

        if (hilos == 1 || omp_in_parallel()) {
            res = topk_secuencial_completo(V, u, N, d, mask, k, scores, pares, out_idx, out_scores);
        } else {
#pragma omp parallel for schedule(static) num_threads(hilos)
            for (int i = 0; i < N; i++) {
                if (mask && mask[i]) {
                    scores[i] = -INFINITY;
                    continue;
                }
                scores[i] = producto_escalar_fila(V + (size_t)i * (size_t)d, u, d);
            }

            int cnt = 0;
            for (int i = 0; i < N; i++) {
                float val = scores[i];
                if (isfinite(val)) {
                    pares[cnt].s = val;
                    pares[cnt].i = (int32_t)i;
                    cnt++;
                }
            }
            if (cnt > 1) {
                qsort(pares, (size_t)cnt, sizeof(ParTopK), cmp_desc);
            }
            res = (cnt < k) ? cnt : k;
            for (int j = 0; j < res; j++) {
                out_idx[j] = pares[j].i;
                out_scores[j] = pares[j].s;
            }
        }
        topk_liberar_64(scores);
        free(pares);
    }

    free(mask);
    return res;
}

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
) {
    if (!V || !U) {
        return TOPK_ERR_ARGS;
    }
    if (B <= 0) {
        return TOPK_OK;
    }
    if (N <= 0 || d <= 0 || k <= 0) {
        if (out_counts) {
            for (int b = 0; b < B; b++) {
                out_counts[b] = 0;
            }
        }
        return TOPK_OK;
    }
    if (!out_idx || !out_scores || !out_counts) {
        return TOPK_ERR_ARGS;
    }
    if (excl_indptr) {
        if (excl_indptr[0] < 0) {
            return TOPK_ERR_ARGS;
        }
        for (int b = 0; b < B; b++) {
            if (excl_indptr[b + 1] < excl_indptr[b]) {
                return TOPK_ERR_ARGS;
            }
        }
        if (excl_indptr[B] > 0 && !excl_indices) {
            return TOPK_ERR_ARGS;
        }
    }

    int hilos = (num_hilos > 0) ? num_hilos : omp_get_max_threads();
    if (hilos < 1) {
        hilos = 1;
    }

    int usar_heap = (k <= TOPK_UMBRAL_HEAP && k < N / 4);
    int error_mem = 0;

#pragma omp parallel num_threads(hilos)
    {
        uint8_t *mask = NULL;
        ParTopK *heap = NULL;
        float *scores = NULL;
        ParTopK *pares = NULL;
        int ok = 1;

        if (excl_indptr) {
            mask = (uint8_t *)calloc((size_t)N, 1);
            if (!mask) {
                ok = 0;
            }
        }
        if (ok) {
            if (usar_heap) {
                heap = (ParTopK *)malloc((size_t)k * sizeof(ParTopK));
                if (!heap) {
                    ok = 0;
                }
            } else {
                scores = (float *)topk_aligned_alloc_64((size_t)N * sizeof(float));
                pares = (ParTopK *)malloc((size_t)N * sizeof(ParTopK));
                if (!scores || !pares) {
                    ok = 0;
                }
            }
        }

        if (!ok) {
#pragma omp atomic write
            error_mem = 1;
        }

#pragma omp for schedule(dynamic)
        for (int b = 0; b < B; b++) {
            if (!ok) {
                continue;
            }
            const float *u = U + (size_t)b * (size_t)d;
            int32_t *dst_idx = out_idx + (size_t)b * (size_t)k;
            float *dst_sc = out_scores + (size_t)b * (size_t)k;

            int64_t ini = 0;
            int64_t fin = 0;
            if (excl_indptr) {
                ini = excl_indptr[b];
                fin = excl_indptr[b + 1];
                for (int64_t p = ini; p < fin; p++) {
                    int32_t idx = excl_indices[p];
                    if (idx >= 0 && idx < N) {
                        mask[idx] = 1;
                    }
                }
            }

            int cnt;
            if (usar_heap) {
                cnt = topk_secuencial_heap(V, u, N, d, mask, k, heap, dst_idx, dst_sc);
            } else {
                cnt = topk_secuencial_completo(V, u, N, d, mask, k, scores, pares, dst_idx, dst_sc);
            }

            if (excl_indptr) {
                for (int64_t p = ini; p < fin; p++) {
                    int32_t idx = excl_indices[p];
                    if (idx >= 0 && idx < N) {
                        mask[idx] = 0;
                    }
                }
            }

            out_counts[b] = (int32_t)cnt;
            for (int j = cnt; j < k; j++) {
                dst_idx[j] = -1;
                dst_sc[j] = -INFINITY;
            }
        }

        free(mask);
        free(heap);
        topk_liberar_64(scores);
        free(pares);
    }

    return error_mem ? TOPK_ERR_MEM : TOPK_OK;
}
