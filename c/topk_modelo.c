#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200112L
#endif

#include "topk_interno.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

static FILE *abrir_archivo(const char *ruta, const char *modo) {
    if (!ruta || !modo) {
        return NULL;
    }
#ifdef _WIN32
    int n_ruta = MultiByteToWideChar(CP_UTF8, 0, ruta, -1, NULL, 0);
    int n_modo = MultiByteToWideChar(CP_UTF8, 0, modo, -1, NULL, 0);
    if (n_ruta <= 0 || n_modo <= 0) {
        return fopen(ruta, modo);
    }
    wchar_t *wruta = (wchar_t *)malloc((size_t)n_ruta * sizeof(wchar_t));
    wchar_t *wmodo = (wchar_t *)malloc((size_t)n_modo * sizeof(wchar_t));
    if (!wruta || !wmodo) {
        free(wruta);
        free(wmodo);
        return NULL;
    }
    MultiByteToWideChar(CP_UTF8, 0, ruta, -1, wruta, n_ruta);
    MultiByteToWideChar(CP_UTF8, 0, modo, -1, wmodo, n_modo);
    FILE *f = _wfopen(wruta, wmodo);
    free(wruta);
    free(wmodo);
    return f;
#else
    return fopen(ruta, modo);
#endif
}

char *topk_recortar(char *s) {
    while (*s && isspace((unsigned char)*s)) {
        s++;
    }
    size_t len = strlen(s);
    while (len > 0 && isspace((unsigned char)s[len - 1])) {
        s[--len] = '\0';
    }
    return s;
}

int topk_construir_ruta(char *dst, size_t cap, const char *carpeta, const char *archivo) {
    size_t l = strlen(carpeta);
    int tiene_sep = (l > 0 && (carpeta[l - 1] == '/' || carpeta[l - 1] == '\\'));
    int n = snprintf(dst, cap, "%s%s%s", carpeta, tiene_sep ? "" : "/", archivo);
    return (n > 0 && (size_t)n < cap);
}

float *topk_leer_f32(const char *ruta, size_t n, int alineado, int *err) {
    FILE *f = abrir_archivo(ruta, "rb");
    if (!f) {
        *err = TOPK_ERR_IO;
        return NULL;
    }
    float *p = alineado ? (float *)topk_aligned_alloc_64(n * sizeof(float))
                        : (float *)malloc(n > 0 ? n * sizeof(float) : 4);
    if (!p) {
        fclose(f);
        *err = TOPK_ERR_MEM;
        return NULL;
    }
    size_t leidos = (n > 0) ? fread(p, sizeof(float), n, f) : 0;
    int extra = fgetc(f);
    fclose(f);
    if (leidos != n || extra != EOF) {
        if (alineado) {
            topk_liberar_64(p);
        } else {
            free(p);
        }
        *err = TOPK_ERR_TAMANO;
        return NULL;
    }
    *err = TOPK_OK;
    return p;
}

int32_t *topk_leer_i32(const char *ruta, size_t n, int *err) {
    FILE *f = abrir_archivo(ruta, "rb");
    if (!f) {
        *err = TOPK_ERR_IO;
        return NULL;
    }
    int32_t *p = (int32_t *)malloc(n > 0 ? n * sizeof(int32_t) : 4);
    if (!p) {
        fclose(f);
        *err = TOPK_ERR_MEM;
        return NULL;
    }
    size_t leidos = (n > 0) ? fread(p, sizeof(int32_t), n, f) : 0;
    int extra = fgetc(f);
    fclose(f);
    if (leidos != n || extra != EOF) {
        free(p);
        *err = TOPK_ERR_TAMANO;
        return NULL;
    }
    *err = TOPK_OK;
    return p;
}

static int parsear_entero(const char *val, int *out) {
    if (!val || !val[0]) {
        return 0;
    }
    char *fin = NULL;
    errno = 0;
    long v = strtol(val, &fin, 10);
    if (errno == ERANGE || (fin && *fin != '\0')) {
        return 0;
    }
    if (v < INT_MIN || v > INT_MAX) {
        return 0;
    }
    *out = (int)v;
    return 1;
}

static int parsear_float(const char *val, float *out) {
    char *fin = NULL;
    float v = strtof(val, &fin);
    if (!val[0] || (fin && *fin != '\0') || !isfinite(v)) {
        return 0;
    }
    *out = v;
    return 1;
}

static int leer_meta(const char *carpeta, ModeloC *m) {
    char ruta[4096];
    if (!topk_construir_ruta(ruta, sizeof(ruta), carpeta, "meta.txt")) {
        return TOPK_ERR_ARGS;
    }
    FILE *f = abrir_archivo(ruta, "rb");
    if (!f) {
        return TOPK_ERR_IO;
    }

    int version = -1;
    int tiene_N = 0, tiene_d = 0, tiene_d0 = 0, tiene_h1 = 0, tiene_orden = 0;
    char orden[256] = {0};

    m->umbral_vacia = 1e-4f;
    m->relu_final = 0;
    m->lambda_mmr = 0.7f;
    m->n_A = -1;
    m->n_B = -1;
    m->n_excl = -1;

    char linea[1024];
    while (fgets(linea, sizeof(linea), f)) {
        char *hash = strchr(linea, '#');
        if (hash) {
            *hash = '\0';
        }
        char *limpia = topk_recortar(linea);
        if (!limpia[0]) {
            continue;
        }
        char *eq = strchr(limpia, '=');
        if (!eq) {
            continue;
        }
        *eq = '\0';
        char *clave = topk_recortar(limpia);
        char *valor = topk_recortar(eq + 1);

        if (strcmp(clave, "version") == 0) {
            if (!parsear_entero(valor, &version)) {
                fclose(f);
                return TOPK_ERR_META;
            }
        } else if (strcmp(clave, "N") == 0) {
            if (!parsear_entero(valor, &m->N)) {
                fclose(f);
                return TOPK_ERR_META;
            }
            tiene_N = 1;
        } else if (strcmp(clave, "d") == 0) {
            if (!parsear_entero(valor, &m->d)) {
                fclose(f);
                return TOPK_ERR_META;
            }
            tiene_d = 1;
        } else if (strcmp(clave, "d0") == 0) {
            if (!parsear_entero(valor, &m->d0)) {
                fclose(f);
                return TOPK_ERR_META;
            }
            tiene_d0 = 1;
        } else if (strcmp(clave, "h1") == 0) {
            if (!parsear_entero(valor, &m->h1)) {
                fclose(f);
                return TOPK_ERR_META;
            }
            tiene_h1 = 1;
        } else if (strcmp(clave, "orden_entrada") == 0) {
            snprintf(orden, sizeof(orden), "%s", valor);
            tiene_orden = 1;
        } else if (strcmp(clave, "n_para_log") == 0) {
            if (strcmp(valor, "A+B") != 0) {
                fclose(f);
                return TOPK_ERR_META;
            }
        } else if (strcmp(clave, "umbral_vacia") == 0) {
            if (!parsear_float(valor, &m->umbral_vacia) || m->umbral_vacia < 0.0f) {
                fclose(f);
                return TOPK_ERR_META;
            }
        } else if (strcmp(clave, "relu_final") == 0) {
            if (!parsear_entero(valor, &m->relu_final) || (m->relu_final != 0 && m->relu_final != 1)) {
                fclose(f);
                return TOPK_ERR_META;
            }
        } else if (strcmp(clave, "lambda_mmr") == 0) {
            if (!parsear_float(valor, &m->lambda_mmr)) {
                fclose(f);
                return TOPK_ERR_META;
            }
        } else if (strcmp(clave, "n_A") == 0) {
            if (!parsear_entero(valor, &m->n_A)) {
                fclose(f);
                return TOPK_ERR_META;
            }
        } else if (strcmp(clave, "n_B") == 0) {
            if (!parsear_entero(valor, &m->n_B)) {
                fclose(f);
                return TOPK_ERR_META;
            }
        } else if (strcmp(clave, "n_excl") == 0) {
            if (!parsear_entero(valor, &m->n_excl)) {
                fclose(f);
                return TOPK_ERR_META;
            }
        }
    }
    fclose(f);

    if (version != 1 || !tiene_N || !tiene_d || !tiene_d0 || !tiene_h1 || !tiene_orden) {
        return TOPK_ERR_META;
    }
    if (m->N <= 0 || m->d <= 0 || m->h1 <= 0 || m->d0 != 2 * m->d + 3) {
        return TOPK_ERR_META;
    }
    if (strcmp(orden, "media_A,media_B,vacia_A,vacia_B,log1p_n") != 0) {
        return TOPK_ERR_META;
    }
    return TOPK_OK;
}

TOPK_API int topk_modelo_N(const ModeloC *m) {
    return m ? m->N : TOPK_ERR_ARGS;
}

TOPK_API int topk_modelo_d(const ModeloC *m) {
    return m ? m->d : TOPK_ERR_ARGS;
}

TOPK_API int topk_cargar_modelo(const char *carpeta, ModeloC **out_m) {
    if (!carpeta || !out_m) {
        return TOPK_ERR_ARGS;
    }
    *out_m = NULL;

    ModeloC *m = (ModeloC *)calloc(1, sizeof(ModeloC));
    if (!m) {
        return TOPK_ERR_MEM;
    }

    int err = leer_meta(carpeta, m);
    if (err != TOPK_OK) {
        free(m);
        return err;
    }

    char ruta[4096];

    if (!topk_construir_ruta(ruta, sizeof(ruta), carpeta, "V.f32")) {
        topk_liberar_modelo(m);
        return TOPK_ERR_ARGS;
    }
    m->V = topk_leer_f32(ruta, (size_t)m->N * (size_t)m->d, 1, &err);
    if (!m->V) {
        topk_liberar_modelo(m);
        return err;
    }

    if (!topk_construir_ruta(ruta, sizeof(ruta), carpeta, "W1.f32")) {
        topk_liberar_modelo(m);
        return TOPK_ERR_ARGS;
    }
    m->W1 = topk_leer_f32(ruta, (size_t)m->h1 * (size_t)m->d0, 1, &err);
    if (!m->W1) {
        topk_liberar_modelo(m);
        return err;
    }

    if (!topk_construir_ruta(ruta, sizeof(ruta), carpeta, "b1.f32")) {
        topk_liberar_modelo(m);
        return TOPK_ERR_ARGS;
    }
    m->b1 = topk_leer_f32(ruta, (size_t)m->h1, 0, &err);
    if (!m->b1) {
        topk_liberar_modelo(m);
        return err;
    }

    if (!topk_construir_ruta(ruta, sizeof(ruta), carpeta, "W2.f32")) {
        topk_liberar_modelo(m);
        return TOPK_ERR_ARGS;
    }
    m->W2 = topk_leer_f32(ruta, (size_t)m->d * (size_t)m->h1, 1, &err);
    if (!m->W2) {
        topk_liberar_modelo(m);
        return err;
    }

    if (!topk_construir_ruta(ruta, sizeof(ruta), carpeta, "b2.f32")) {
        topk_liberar_modelo(m);
        return TOPK_ERR_ARGS;
    }
    m->b2 = topk_leer_f32(ruta, (size_t)m->d, 0, &err);
    if (!m->b2) {
        topk_liberar_modelo(m);
        return err;
    }

    if (!topk_construir_ruta(ruta, sizeof(ruta), carpeta, "movie_ids.i32")) {
        topk_liberar_modelo(m);
        return TOPK_ERR_ARGS;
    }
    m->movie_ids = topk_leer_i32(ruta, (size_t)m->N, &err);
    if (!m->movie_ids) {
        topk_liberar_modelo(m);
        return err;
    }

    *out_m = m;
    return TOPK_OK;
}

TOPK_API void topk_liberar_modelo(ModeloC *m) {
    if (!m) {
        return;
    }
    topk_liberar_64(m->V);
    topk_liberar_64(m->W1);
    free(m->b1);
    topk_liberar_64(m->W2);
    free(m->b2);
    free(m->movie_ids);
    free(m);
}

static int media_bolsa(
    const ModeloC *m,
    const int32_t *idx,
    const float *w,
    int n,
    double *acum,
    float *out,
    float *out_bandera
) {
    int d = m->d;
    int n_val = 0;
    double sum_w = 0.0;
    for (int c = 0; c < d; c++) {
        acum[c] = 0.0;
    }

    if (idx && w && n > 0) {
        for (int j = 0; j < n; j++) {
            int32_t item = idx[j];
            if (item < 0 || item >= m->N) {
                continue;
            }
            double wj = (double)w[j];
            const float * restrict fila = m->V + (size_t)item * (size_t)d;
            for (int c = 0; c < d; c++) {
                acum[c] += wj * (double)fila[c];
            }
            sum_w += wj;
            n_val++;
        }
    }

    if (n_val <= 0 || sum_w <= (double)m->umbral_vacia) {
        for (int c = 0; c < d; c++) {
            out[c] = 0.0f;
        }
        *out_bandera = 1.0f;
    } else {
        for (int c = 0; c < d; c++) {
            out[c] = (float)(acum[c] / sum_w);
        }
        *out_bandera = 0.0f;
    }
    return n_val;
}

TOPK_API int topk_calcular_u(
    const ModeloC *m,
    const int32_t *A_idx,
    const float *A_w,
    int nA,
    const int32_t *B_idx,
    const float *B_w,
    int nB,
    float *out_u
) {
    if (!m || !out_u) {
        return TOPK_ERR_ARGS;
    }
    if ((nA > 0 && (!A_idx || !A_w)) || (nB > 0 && (!B_idx || !B_w))) {
        return TOPK_ERR_ARGS;
    }

    int d = m->d;
    int d0 = m->d0;
    int h1 = m->h1;

    double *acum = (double *)malloc((size_t)d * sizeof(double));
    float *x = (float *)malloc((size_t)d0 * sizeof(float));
    float *h = (float *)malloc((size_t)h1 * sizeof(float));
    if (!acum || !x || !h) {
        free(acum);
        free(x);
        free(h);
        return TOPK_ERR_MEM;
    }

    float fA = 1.0f;
    float fB = 1.0f;
    int nA_val = media_bolsa(m, A_idx, A_w, nA, acum, x, &fA);
    int nB_val = media_bolsa(m, B_idx, B_w, nB, acum, x + d, &fB);
    x[2 * d] = fA;
    x[2 * d + 1] = fB;
    x[2 * d + 2] = log1pf((float)(nA_val + nB_val));

    for (int o = 0; o < h1; o++) {
        const float * restrict fila = m->W1 + (size_t)o * (size_t)d0;
        float s = 0.0f;
        for (int c = 0; c < d0; c++) {
            s += fila[c] * x[c];
        }
        s += m->b1[o];
        h[o] = (s > 0.0f) ? s : 0.0f;
    }

    double norm2 = 0.0;
    for (int o = 0; o < d; o++) {
        const float * restrict fila = m->W2 + (size_t)o * (size_t)h1;
        float s = 0.0f;
        for (int c = 0; c < h1; c++) {
            s += fila[c] * h[c];
        }
        s += m->b2[o];
        if (m->relu_final && s < 0.0f) {
            s = 0.0f;
        }
        out_u[o] = s;
        norm2 += (double)s * (double)s;
    }

    double norma = sqrt(norm2);
    double denom = (norma > 1e-12) ? norma : 1e-12;
    for (int o = 0; o < d; o++) {
        out_u[o] = (float)((double)out_u[o] / denom);
    }

    free(acum);
    free(x);
    free(h);
    return TOPK_OK;
}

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
) {
    if (!m) {
        return TOPK_ERR_ARGS;
    }

    float *u_local = NULL;
    float *u_ptr = out_u;
    if (!u_ptr) {
        u_local = (float *)malloc((size_t)m->d * sizeof(float));
        if (!u_local) {
            return TOPK_ERR_MEM;
        }
        u_ptr = u_local;
    }

    int rc = topk_calcular_u(m, A_idx, A_w, nA, B_idx, B_w, nB, u_ptr);
    if (rc != TOPK_OK) {
        free(u_local);
        return rc;
    }

    int cnt = topk_dot_exacto(m->V, u_ptr, m->N, m->d, excl, n_excl, k, num_hilos, out_idx, out_scores);
    free(u_local);
    return cnt;
}

TOPK_API int topk_desde_carpeta(
    const char *carpeta,
    int k,
    int num_hilos,
    int32_t *out_idx,
    float *out_scores,
    float *out_u
) {
    if (!carpeta) {
        return TOPK_ERR_ARGS;
    }

    ModeloC *m = NULL;
    int err = topk_cargar_modelo(carpeta, &m);
    if (err != TOPK_OK) {
        return err;
    }

    if (m->n_A < 0 || m->n_B < 0 || m->n_excl < 0) {
        topk_liberar_modelo(m);
        return TOPK_ERR_META;
    }

    char ruta[4096];
    int32_t *A_idx = NULL, *B_idx = NULL, *excl = NULL;
    float *A_w = NULL, *B_w = NULL;

    if (!topk_construir_ruta(ruta, sizeof(ruta), carpeta, "usuario_A_idx.i32")) {
        err = TOPK_ERR_ARGS;
        goto limpiar;
    }
    A_idx = topk_leer_i32(ruta, (size_t)m->n_A, &err);
    if (!A_idx) {
        goto limpiar;
    }

    if (!topk_construir_ruta(ruta, sizeof(ruta), carpeta, "usuario_A_w.f32")) {
        err = TOPK_ERR_ARGS;
        goto limpiar;
    }
    A_w = topk_leer_f32(ruta, (size_t)m->n_A, 0, &err);
    if (!A_w) {
        goto limpiar;
    }

    if (!topk_construir_ruta(ruta, sizeof(ruta), carpeta, "usuario_B_idx.i32")) {
        err = TOPK_ERR_ARGS;
        goto limpiar;
    }
    B_idx = topk_leer_i32(ruta, (size_t)m->n_B, &err);
    if (!B_idx) {
        goto limpiar;
    }

    if (!topk_construir_ruta(ruta, sizeof(ruta), carpeta, "usuario_B_w.f32")) {
        err = TOPK_ERR_ARGS;
        goto limpiar;
    }
    B_w = topk_leer_f32(ruta, (size_t)m->n_B, 0, &err);
    if (!B_w) {
        goto limpiar;
    }

    if (!topk_construir_ruta(ruta, sizeof(ruta), carpeta, "usuario_excl.i32")) {
        err = TOPK_ERR_ARGS;
        goto limpiar;
    }
    excl = topk_leer_i32(ruta, (size_t)m->n_excl, &err);
    if (!excl) {
        goto limpiar;
    }

    err = topk_recomendar_modelo(
        m,
        A_idx, A_w, m->n_A,
        B_idx, B_w, m->n_B,
        excl, m->n_excl,
        k, num_hilos,
        out_idx, out_scores, out_u
    );

limpiar:
    free(A_idx);
    free(A_w);
    free(B_idx);
    free(B_w);
    free(excl);
    topk_liberar_modelo(m);
    return err;
}
