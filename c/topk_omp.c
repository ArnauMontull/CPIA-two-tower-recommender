/* Top-k por usuario (scores = u . V^T), en serie y con OpenMP. Experimento B de docs/plan_openmp_14dic.md.
 *
 * Archivo aparte de c/topk.c a proposito: aqui el kernel es didactico y no excluye las peliculas ya vistas,
 * para medir solo el calculo.
 *
 * Uso: topk_omp [--datos DIR] [--aleatorio U I D SEMILLA] [--modo serie|static|dynamic] [--hilos N]
 *               [--k K] [--bloque B] [--salida FICHERO.i32]
 *   DIR: usuarios.f32, items.f32 y meta.json con n_usuarios, n_items y dim. Con --aleatorio genera datos sinteticos.
 *   --bloque B: procesa B usuarios juntos y lee cada fila de V una vez por bloque (1 = un usuario cada vez).
 *   Salida: ids int32 [n_usuarios, k] y una linea JSON con modo, hilos reales, bloque y segundos (solo el calculo).
 * Compilar: gcc -O3 -fopenmp -Wall topk_omp.c -o topk_omp
 */
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BLOQUE_MAX 256
#define USUARIOS_POR_TROZO 16   /* trozo de schedule(dynamic): ni tan chico que el reparto cueste, ni tan grande que desequilibre */

typedef struct { double s; int32_t id; } Par;

typedef struct {
    const float *U, *V;
    long n_usuarios;
    int n_items, dim, k, bloque;
    int32_t *out;
} Problema;

typedef struct { Par *h; double *ut; } Espacio;   /* memoria de trabajo de un hilo: heaps y bloque transpuesto */

typedef struct {
    const char *datos, *modo, *salida;
    int hilos, k, bloque, aleatorio;
    long U, I, D, semilla;
} Args;

/* Los scores se acumulan en double: el producto float x float es exacto en double y el resultado coincide con la
 * referencia de NumPy en float64. Empate: gana el mayor score y, a igualdad, el menor id. a es peor que b si pierde. */
static inline int peor(Par a, Par b) { return a.s < b.s || (a.s == b.s && a.id > b.id); }

static void hundir(Par *h, int n, int i) {
    for (;;) {
        int m = i, l = 2 * i + 1, r = l + 1;
        if (l < n && peor(h[l], h[m])) m = l;
        if (r < n && peor(h[r], h[m])) m = r;
        if (m == i) return;
        Par t = h[i]; h[i] = h[m]; h[m] = t;
        i = m;
    }
}

/* Heap de minimos con capacidad k: la raiz es el peor de los k mejores vistos. */
static inline void insertar(Par *h, int *n, int k, Par p) {
    if (*n < k) {
        h[(*n)++] = p;
        if (*n == k) for (int i = k / 2 - 1; i >= 0; i--) hundir(h, *n, i);
    } else if (peor(h[0], p)) {
        h[0] = p;
        hundir(h, *n, 0);
    }
}

/* Vacia el heap en out, de mejor a peor: el peor sale primero y se llena desde el final. */
static void cerrar(Par *h, int n, int32_t *out) {
    for (int i = n / 2 - 1; i >= 0; i--) hundir(h, n, i);
    for (int m = n; m > 0; m--) {
        out[m - 1] = h[0].id;
        h[0] = h[m - 1];
        hundir(h, m - 1, 0);
    }
}

/* Un usuario: recorre todo V, que se lee entero una vez por usuario. */
static void topk_usuario(const Problema *p, const float *u, Par *h, int32_t *out) {
    const int n_items = p->n_items, dim = p->dim, k = p->k;   /* copias locales: evitan recargar p en el bucle caliente */
    int n = 0;
    for (int j = 0; j < n_items; j++) {
        const float *v = p->V + (size_t)j * dim;
        double s = 0.0;
        for (int d = 0; d < dim; d++) s += (double)u[d] * (double)v[d];
        Par par = {s, j};
        insertar(h, &n, k, par);
    }
    cerrar(h, n, out);
}

/* Deja los nb usuarios del bloque transpuestos en ut[d * nb + b], para que el bucle sobre b sea contiguo. */
static void transponer_usuarios(const Problema *p, const float *u, int nb, double *ut) {
    for (int b = 0; b < nb; b++)
        for (int d = 0; d < p->dim; d++) ut[(size_t)d * nb + b] = (double)u[(size_t)b * p->dim + d];
}

/* Bloque de nb usuarios: cada fila v_j se lee una vez y alimenta nb productos escalares. Cada usuario suma en el
 * mismo orden que topk_usuario, asi que el resultado es identico. */
static void topk_bloque(const Problema *p, const float *u, int nb, Espacio *e, int32_t *out) {
    const int n_items = p->n_items, dim = p->dim, k = p->k;
    int n[BLOQUE_MAX] = {0};
    double s[BLOQUE_MAX];
    transponer_usuarios(p, u, nb, e->ut);
    for (int j = 0; j < n_items; j++) {
        const float *v = p->V + (size_t)j * dim;
        for (int b = 0; b < nb; b++) s[b] = 0.0;
        for (int d = 0; d < dim; d++) {
            double vd = (double)v[d];
            const double *col = e->ut + (size_t)d * nb;
            for (int b = 0; b < nb; b++) s[b] += col[b] * vd;
        }
        for (int b = 0; b < nb; b++) {
            Par par = {s[b], j};
            insertar(e->h + (size_t)b * k, &n[b], k, par);
        }
    }
    for (int b = 0; b < nb; b++) cerrar(e->h + (size_t)b * k, n[b], out + (size_t)b * k);
}

/* Unidad de trabajo i: un usuario (bloque 1) o un bloque de usuarios. */
static void trabajar(const Problema *p, long i, Espacio *e) {
    long u0 = i * p->bloque;
    int nb = (int)(p->n_usuarios - u0 < p->bloque ? p->n_usuarios - u0 : p->bloque);
    if (p->bloque == 1) topk_usuario(p, p->U + u0 * p->dim, e->h, p->out + (size_t)u0 * p->k);
    else topk_bloque(p, p->U + u0 * p->dim, nb, e, p->out + (size_t)u0 * p->k);
}

static int reservar(const Problema *p, Espacio *e) {
    e->h = malloc((size_t)p->bloque * p->k * sizeof(Par));
    e->ut = malloc((size_t)p->dim * p->bloque * sizeof(double));
    return e->h && e->ut;
}

static void liberar(Espacio *e) { free(e->h); free(e->ut); }

/* Calcula el top-k de todos los usuarios y devuelve los hilos reales usados. Devuelve 0 si falta memoria. */
static int calcular(const Problema *p, const Args *a, int *hilos_reales) {
    long unidades = (p->n_usuarios + p->bloque - 1) / p->bloque;
    int fallo = 0;
    *hilos_reales = 1;
    if (!strcmp(a->modo, "serie")) {
        Espacio e;
        if (!reservar(p, &e)) return 0;
        for (long i = 0; i < unidades; i++) trabajar(p, i, &e);
        liberar(&e);
        return 1;
    }
    int dinamico = !strcmp(a->modo, "dynamic");
    if (a->hilos > 0) omp_set_num_threads(a->hilos);
    omp_set_schedule(dinamico ? omp_sched_dynamic : omp_sched_static,
                     dinamico ? (USUARIOS_POR_TROZO > p->bloque ? USUARIOS_POR_TROZO / p->bloque : 1) : 0);
    #pragma omp parallel
    {
        Espacio e;
        int ok = reservar(p, &e);
        #pragma omp single
        *hilos_reales = omp_get_num_threads();
        if (!ok) {
            #pragma omp atomic write
            fallo = 1;
        }
        #pragma omp for schedule(runtime)
        for (long i = 0; i < unidades; i++)
            if (ok) trabajar(p, i, &e);
        liberar(&e);
    }
    return !fallo;
}

static void error(const char *msg, const char *detalle) {
    fprintf(stderr, "%s%s\n", msg, detalle);
    exit(1);
}

/* Valor numerico de "clave" en el texto de meta.json. */
static long campo(const char *meta, const char *clave) {
    char patron[64];
    snprintf(patron, sizeof patron, "\"%s\"", clave);
    const char *p = strstr(meta, patron);
    p = p ? strchr(p, ':') : NULL;
    if (!p) error("meta.json sin el campo ", clave);
    return atol(p + 1);
}

static void leer_args(int argc, char **argv, Args *a) {
    *a = (Args){"data/openmp", "serie", NULL, 0, 200, 1, 0, 0, 0, 0, 0};
    for (int i = 1; i < argc; i++) {
        int mas = i + 1 < argc;
        if (!strcmp(argv[i], "--datos") && mas) a->datos = argv[++i];
        else if (!strcmp(argv[i], "--modo") && mas) a->modo = argv[++i];
        else if (!strcmp(argv[i], "--hilos") && mas) a->hilos = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--k") && mas) a->k = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--bloque") && mas) a->bloque = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--salida") && mas) a->salida = argv[++i];
        else if (!strcmp(argv[i], "--aleatorio") && i + 4 < argc) {
            a->aleatorio = 1;
            a->U = atol(argv[i + 1]); a->I = atol(argv[i + 2]); a->D = atol(argv[i + 3]); a->semilla = atol(argv[i + 4]);
            i += 4;
        } else error("Argumento desconocido o incompleto: ", argv[i]);
    }
    if (strcmp(a->modo, "serie") && strcmp(a->modo, "static") && strcmp(a->modo, "dynamic")) error("Modo desconocido: ", a->modo);
    if (a->bloque < 1 || a->bloque > BLOQUE_MAX) error("--bloque fuera de rango (1 a 256)", "");
}

static float *leer(const char *ruta, size_t n) {
    FILE *f = fopen(ruta, "rb");
    float *x = malloc(n * sizeof(float));
    if (!f || !x || fread(x, sizeof(float), n, f) != n) error("No puedo leer ", ruta);
    fclose(f);
    return x;
}

static float *sintetico(size_t n, uint64_t semilla) {
    float *x = malloc(n * sizeof(float));
    uint64_t s = semilla * 2685821657736338717ULL + 88172645463325252ULL;
    if (!x) error("Sin memoria", "");
    for (size_t i = 0; i < n; i++) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        x[i] = (float)((s >> 11) * (1.0 / 9007199254740992.0)) * 2.0f - 1.0f;
    }
    return x;
}

static void cargar_datos(const Args *a, Problema *p) {
    long U = a->U, I = a->I, D = a->D;
    if (a->aleatorio) {
        p->U = sintetico((size_t)U * D, (uint64_t)a->semilla);
        p->V = sintetico((size_t)I * D, (uint64_t)a->semilla + 1);
    } else {
        char ruta[1024], meta[4096] = {0};
        snprintf(ruta, sizeof ruta, "%s/meta.json", a->datos);
        FILE *f = fopen(ruta, "rb");
        if (!f) error("No puedo leer ", ruta);
        fread(meta, 1, sizeof meta - 1, f);
        fclose(f);
        U = campo(meta, "n_usuarios"); I = campo(meta, "n_items"); D = campo(meta, "dim");
        snprintf(ruta, sizeof ruta, "%s/usuarios.f32", a->datos); p->U = leer(ruta, (size_t)U * D);
        snprintf(ruta, sizeof ruta, "%s/items.f32", a->datos); p->V = leer(ruta, (size_t)I * D);
    }
    if (a->k <= 0 || a->k > I) error("--k debe estar entre 1 y n_items", "");
    p->n_usuarios = U; p->n_items = (int)I; p->dim = (int)D; p->k = a->k; p->bloque = a->bloque;
    p->out = malloc((size_t)U * a->k * sizeof(int32_t));
    if (!p->out) error("Sin memoria para la salida", "");
}

static void imprimir_resultado(const Args *a, const Problema *p, int hilos, double seg) {
    if (a->salida) {
        FILE *f = fopen(a->salida, "wb");
        size_t n = (size_t)p->n_usuarios * p->k;
        if (!f || fwrite(p->out, sizeof(int32_t), n, f) != n) error("No puedo escribir ", a->salida);
        fclose(f);
    }
    printf("{\"experimento\": \"B\", \"implementacion\": \"c\", \"modo\": \"%s\", \"hilos\": %d, \"bloque\": %d, "
           "\"usuarios\": %ld, \"items\": %d, \"dim\": %d, \"segundos\": %.6f}\n",
           a->modo, hilos, p->bloque, p->n_usuarios, p->n_items, p->dim, seg);
}

int main(int argc, char **argv) {
    Args a;
    Problema p;
    int hilos;
    leer_args(argc, argv, &a);
    cargar_datos(&a, &p);
    double t0 = omp_get_wtime();
    if (!calcular(&p, &a, &hilos)) error("Sin memoria para los heaps", "");
    imprimir_resultado(&a, &p, hilos, omp_get_wtime() - t0);
    return 0;
}
