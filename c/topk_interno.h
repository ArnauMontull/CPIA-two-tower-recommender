#ifndef TOPK_INTERNO_H
#define TOPK_INTERNO_H

#include "topk.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#ifdef _WIN32
#include <malloc.h>
#endif

struct ModeloC {
    int N;
    int d;
    int d0;
    int h1;
    int relu_final;
    float umbral_vacia;
    float lambda_mmr;
    int n_A;
    int n_B;
    int n_excl;
    float *V;
    float *W1;
    float *b1;
    float *W2;
    float *b2;
    int32_t *movie_ids;
};

static inline void *topk_aligned_alloc_64(size_t bytes) {
    size_t tam = bytes > 0 ? bytes : 64;
#ifdef _WIN32
    return _aligned_malloc(tam, 64);
#else
    void *ptr = NULL;
    if (posix_memalign(&ptr, 64, tam) != 0) {
        return NULL;
    }
    return ptr;
#endif
}

static inline void topk_liberar_64(void *ptr) {
    if (!ptr) {
        return;
    }
#ifdef _WIN32
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

char *topk_recortar(char *s);
int topk_construir_ruta(char *dst, size_t cap, const char *carpeta, const char *archivo);
float *topk_leer_f32(const char *ruta, size_t n, int alineado, int *err);
int32_t *topk_leer_i32(const char *ruta, size_t n, int *err);

#endif
