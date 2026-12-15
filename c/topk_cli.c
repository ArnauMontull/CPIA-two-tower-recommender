#include "topk_interno.h"

#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int leer_tamanos_usuario(const char *carpeta, int *nA, int *nB, int *nExcl) {
    char ruta[4096];
    if (!topk_construir_ruta(ruta, sizeof(ruta), carpeta, "meta.txt")) {
        return -1;
    }
    FILE *f = fopen(ruta, "rb");
    if (!f) {
        return -1;
    }
    *nA = -1;
    *nB = -1;
    *nExcl = -1;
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
        if (strcmp(clave, "n_A") == 0) {
            *nA = (int)strtol(valor, NULL, 10);
        } else if (strcmp(clave, "n_B") == 0) {
            *nB = (int)strtol(valor, NULL, 10);
        } else if (strcmp(clave, "n_excl") == 0) {
            *nExcl = (int)strtol(valor, NULL, 10);
        }
    }
    fclose(f);
    return (*nA >= 0 && *nB >= 0 && *nExcl >= 0) ? 0 : -1;
}

static void imprimir_uso(const char *prog) {
    fprintf(stderr, "Uso: %s <carpeta_export> [--k 200] [--hilos 0] [--validar]\n", prog);
}

int main(int argc, char **argv) {
    const char *carpeta = NULL;
    int k = 200;
    int hilos = 0;
    int validar = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--validar") == 0) {
            validar = 1;
        } else if (strcmp(argv[i], "--k") == 0 && i + 1 < argc) {
            k = (int)strtol(argv[++i], NULL, 10);
        } else if (strncmp(argv[i], "--k=", 4) == 0) {
            k = (int)strtol(argv[i] + 4, NULL, 10);
        } else if (strcmp(argv[i], "--hilos") == 0 && i + 1 < argc) {
            hilos = (int)strtol(argv[++i], NULL, 10);
        } else if (strncmp(argv[i], "--hilos=", 8) == 0) {
            hilos = (int)strtol(argv[i] + 8, NULL, 10);
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            imprimir_uso(argv[0]);
            return 0;
        } else if (argv[i][0] == '-') {
            fprintf(stderr, "Argumento desconocido: %s\n", argv[i]);
            imprimir_uso(argv[0]);
            return 1;
        } else if (!carpeta) {
            carpeta = argv[i];
        } else {
            fprintf(stderr, "Argumento posicional inesperado: %s\n", argv[i]);
            imprimir_uso(argv[0]);
            return 1;
        }
    }

    if (!carpeta || k <= 0) {
        imprimir_uso(argv[0]);
        return 1;
    }

    double t0 = omp_get_wtime();
    ModeloC *m = NULL;
    int rc = topk_cargar_modelo(carpeta, &m);
    double t1 = omp_get_wtime();
    if (rc != TOPK_OK) {
        fprintf(stderr, "Error cargando modelo desde '%s' (codigo %d)\n", carpeta, rc);
        return 1;
    }

    int N = topk_modelo_N(m);
    int d = topk_modelo_d(m);

    int nA = 0, nB = 0, nExcl = 0;
    if (leer_tamanos_usuario(carpeta, &nA, &nB, &nExcl) != 0) {
        fprintf(stderr, "Error leyendo n_A, n_B, n_excl de meta.txt\n");
        topk_liberar_modelo(m);
        return 1;
    }

    char ruta[4096];
    int32_t *A_idx = NULL, *B_idx = NULL, *excl = NULL;
    float *A_w = NULL, *B_w = NULL;
    int err = TOPK_OK;

    if (!topk_construir_ruta(ruta, sizeof(ruta), carpeta, "usuario_A_idx.i32") ||
        !(A_idx = topk_leer_i32(ruta, (size_t)nA, &err)) ||
        !topk_construir_ruta(ruta, sizeof(ruta), carpeta, "usuario_A_w.f32") ||
        !(A_w = topk_leer_f32(ruta, (size_t)nA, 0, &err)) ||
        !topk_construir_ruta(ruta, sizeof(ruta), carpeta, "usuario_B_idx.i32") ||
        !(B_idx = topk_leer_i32(ruta, (size_t)nB, &err)) ||
        !topk_construir_ruta(ruta, sizeof(ruta), carpeta, "usuario_B_w.f32") ||
        !(B_w = topk_leer_f32(ruta, (size_t)nB, 0, &err)) ||
        !topk_construir_ruta(ruta, sizeof(ruta), carpeta, "usuario_excl.i32") ||
        !(excl = topk_leer_i32(ruta, (size_t)nExcl, &err))) {
        fprintf(stderr, "Error leyendo archivos de usuario en '%s' (codigo %d)\n", carpeta, err);
        free(A_idx);
        free(A_w);
        free(B_idx);
        free(B_w);
        free(excl);
        topk_liberar_modelo(m);
        return 1;
    }

    int cap = (k < N) ? k : N;
    int32_t *out_idx = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
    float *out_scores = (float *)malloc((size_t)cap * sizeof(float));
    float *out_u = (float *)malloc((size_t)d * sizeof(float));
    if (!out_idx || !out_scores || !out_u) {
        fprintf(stderr, "Error de memoria\n");
        free(out_idx);
        free(out_scores);
        free(out_u);
        free(A_idx);
        free(A_w);
        free(B_idx);
        free(B_w);
        free(excl);
        topk_liberar_modelo(m);
        return 1;
    }

    double t2 = omp_get_wtime();
    int cnt = topk_recomendar_modelo(m, A_idx, A_w, nA, B_idx, B_w, nB, excl, nExcl, k, hilos, out_idx, out_scores, out_u);
    double t3 = omp_get_wtime();

    if (cnt < 0) {
        fprintf(stderr, "Error en topk_recomendar_modelo (codigo %d)\n", cnt);
        free(out_idx);
        free(out_scores);
        free(out_u);
        free(A_idx);
        free(A_w);
        free(B_idx);
        free(B_w);
        free(excl);
        topk_liberar_modelo(m);
        return 1;
    }

    int hilos_usados = (hilos > 0) ? hilos : topk_max_hilos();
    printf("Modelo: N=%d, d=%d | nA=%d, nB=%d, nExcl=%d | hilos=%d\n", N, d, nA, nB, nExcl, hilos_usados);
    printf("Carga: %.3f ms | Inferencia (u + top-%d): %.3f ms | Devueltos: %d\n",
           (t1 - t0) * 1000.0, k, (t3 - t2) * 1000.0, cnt);
    int mostrar = (cnt < 5) ? cnt : 5;
    for (int j = 0; j < mostrar; j++) {
        printf("  #%d idx=%d score=%.6f\n", j + 1, out_idx[j], out_scores[j]);
    }

    int exit_code = 0;
    if (validar) {
        size_t len_ref_top = (size_t)((N < 200) ? N : 200);
        float *ref_u = NULL;
        float *ref_scores = NULL;
        int32_t *ref_top = NULL;

        if (!topk_construir_ruta(ruta, sizeof(ruta), carpeta, "ref_u.f32") ||
            !(ref_u = topk_leer_f32(ruta, (size_t)d, 0, &err)) ||
            !topk_construir_ruta(ruta, sizeof(ruta), carpeta, "ref_scores.f32") ||
            !(ref_scores = topk_leer_f32(ruta, (size_t)N, 0, &err)) ||
            !topk_construir_ruta(ruta, sizeof(ruta), carpeta, "ref_top.i32") ||
            !(ref_top = topk_leer_i32(ruta, len_ref_top, &err))) {
            fprintf(stderr, "Error leyendo archivos de referencia ref_* en '%s' (codigo %d)\n", carpeta, err);
            free(ref_u);
            free(ref_scores);
            free(ref_top);
            exit_code = 1;
        } else {
            double max_dif_u = 0.0;
            for (int c = 0; c < d; c++) {
                double dif = fabs((double)out_u[c] - (double)ref_u[c]);
                if (dif > max_dif_u) {
                    max_dif_u = dif;
                }
            }

            int32_t *all_idx = (int32_t *)malloc((size_t)N * sizeof(int32_t));
            float *all_scores = (float *)malloc((size_t)N * sizeof(float));
            int cnt_all = -1;
            if (all_idx && all_scores) {
                cnt_all = topk_recomendar_modelo(m, A_idx, A_w, nA, B_idx, B_w, nB, excl, nExcl, N, hilos, all_idx, all_scores, out_u);
            }

            int finitos_ref = 0;
            for (int i = 0; i < N; i++) {
                if (isfinite(ref_scores[i])) {
                    finitos_ref++;
                }
            }

            double max_dif_s = 0.0;
            int excluidos_filtrados_ok = 1;
            if (cnt_all < 0 || cnt_all != finitos_ref) {
                excluidos_filtrados_ok = 0;
            } else {
                for (int j = 0; j < cnt_all; j++) {
                    int32_t idx = all_idx[j];
                    if (idx < 0 || idx >= N || !isfinite(ref_scores[idx])) {
                        excluidos_filtrados_ok = 0;
                        break;
                    }
                    double dif = fabs((double)all_scores[j] - (double)ref_scores[idx]);
                    if (dif > max_dif_s) {
                        max_dif_s = dif;
                    }
                }
            }

            int empates_tolerados = 0;
            int top_ok = 1;
            int n_comp = (cnt < (int)len_ref_top) ? cnt : (int)len_ref_top;
            int cnt_esperado = (k < finitos_ref) ? k : finitos_ref;
            if (cnt != cnt_esperado) {
                top_ok = 0;
            } else {
                for (int j = 0; j < n_comp; j++) {
                    if (!isfinite(ref_scores[out_idx[j]])) {
                        top_ok = 0;
                        break;
                    }
                    if (out_idx[j] != ref_top[j]) {
                        if (!isfinite(ref_scores[ref_top[j]]) ||
                            fabsf(ref_scores[out_idx[j]] - ref_scores[ref_top[j]]) >= 1e-4f) {
                            top_ok = 0;
                            break;
                        }
                        empates_tolerados++;
                    }
                }
            }

            printf("Validacion: max|du|=%.3e, max|ds|=%.3e, top_ok=%d (empates_tolerados=%d)\n",
                   max_dif_u, max_dif_s, top_ok, empates_tolerados);

            if (max_dif_u >= 1e-4 || max_dif_s >= 1e-4 || !excluidos_filtrados_ok || !top_ok) {
                fprintf(stderr, "VALIDACION FALLIDA\n");
                exit_code = 1;
            } else {
                printf("VALIDACION OK\n");
            }

            free(all_idx);
            free(all_scores);
            free(ref_u);
            free(ref_scores);
            free(ref_top);
        }
    }

    free(out_idx);
    free(out_scores);
    free(out_u);
    free(A_idx);
    free(A_w);
    free(B_idx);
    free(B_w);
    free(excl);
    topk_liberar_modelo(m);
    return exit_code;
}
