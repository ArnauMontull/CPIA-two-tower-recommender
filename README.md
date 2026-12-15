# Motor de Recomendación Cinematográfica Two-Tower (CPIA — UPC)

Implementación completa del proyecto de **Computer Programming and Its Applications (CPIA)**, Grado en Ingeniería Física (UPC).

**Autores:** Arnau Montull y Uriel Martínez.

El sistema combina una red neuronal **Two-Tower** en PyTorch (entrenada sobre MovieLens 32M + metadatos de TMDB, 23 335 películas en un espacio normalizado $\mathbb{R}^{128}$) con un **motor de búsqueda exacta Top-200 en C + OpenMP** (con bloqueo de caché y *min-heap*) conectado a Python mediante `ctypes`.

> **Nota CPIA (conexión Python ↔ C):** Python entrena el modelo en PyTorch y exporta sus matrices a archivos binarios `float32` (`modelo_exportado/`); C las lee directamente con `fread` y paraleliza el producto escalar exacto con OpenMP.

---

## Prueba rápida solo en C + OpenMP (sin instalar Python)

```bash
# Linux / macOS / Boada:
make -C c
./c/build/topk --validar modelo_exportado
```

```bat
:: Windows (con gcc en PATH, Simply Fortran o WinLibs):
c\build.bat
c\build\topk.exe --validar modelo_exportado
```

---

## Inicio rápido (paso a paso)

Requiere **Python 3.10+** y **GCC con soporte OpenMP** (en Linux/Boada `gcc` viene preinstalado; en Windows sirve MinGW-w64 / MSYS2 / Simply Fortran).

### 1. Entrar en la carpeta del proyecto

Si clonas desde GitHub:

```bash
git clone https://github.com/ArnauMontull/CPIA-two-tower-recommender.git
cd CPIA-two-tower-recommender
```

Si partes del archivo `.zip` de Atenea, descomprímelo y entra en la carpeta `E3_CPIA_MontullMartinez` antes de ejecutar los comandos siguientes.

### 2. Crear entorno virtual e instalar dependencias Python

**En Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(Si PowerShell bloquea la ejecución de scripts locales, ejecuta primero `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.)*

**En Linux / macOS / Boada:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Compilar el motor de inferencia en C + OpenMP

**En Windows (PowerShell, con `gcc` en `PATH`):**

```powershell
cd c
.\build.bat
cd ..
```

**En Linux / macOS / Boada:**

```bash
make -C c
```

Esto genera en `c/build/`:
- `libtopk.so` / `topk.dll` — biblioteca compartida invocada desde Python (`src/motor_c.py`).
- `topk` / `topk.exe` — ejecutable CLI en C puro (validación e inferencia).
- `topk_omp` / `topk_omp.exe` — kernel de benchmark paralelo OpenMP (soporta trazas Extrae/Paraver con `c/extrae.xml`).

> Si no se compila C, el CLI de Python sigue funcionando automáticamente con un respaldo equivalente en NumPy.

### 4. Probar tests, inferencia real y benchmark

El repositorio ya incluye los artefactos mínimos del modelo entrenado en `modelo_exportado/` (~12 MB: matriz precalculada $V \in \mathbb{R}^{23\,335 \times 128}$, pesos del MLP de usuario y catálogo de títulos) y dos perfiles de ejemplo (`ejemplos/perfil_arnau.csv` y `ejemplos/perfil_uriel.csv`), por lo que se puede probar al instante sin descargar MovieLens 32M:

```bash
# 1) Suite de tests automáticos (datos sintéticos + equivalencia exacta C vs NumPy)
pytest -q

# 2) Validación directa del binario C contra la referencia NumPy exportada
# Linux / macOS:
./c/build/topk --validar modelo_exportado
# Windows (PowerShell):
.\c\build\topk.exe --validar modelo_exportado

# 3) Recomendación real por terminal (Top-200 en C/OpenMP + reordenación MMR -> Top-20)
python -m src.recomendar --perfil ejemplos/perfil_arnau.csv
python -m src.recomendar --perfil ejemplos/perfil_uriel.csv

# 4) Benchmark reproducible de latencia C/OpenMP frente a NumPy (N = 23 335, d = 128)
python scripts/bench_topk_c.py --consultas 200 --calentamiento 20
```

---

## Estructura del repositorio

```text
.
├── config.yaml                  # Hiperparámetros del modelo y preprocesado
├── requirements.txt             # Dependencias Python mínimas
├── c/                           # Motor exacto Top-k y benchmark en C99 + OpenMP
│   ├── Makefile                 # Compilación multiplataforma (Linux, macOS, Windows)
│   ├── build.sh / build.bat     # Scripts rápidos de compilación
│   ├── topk.h / topk_interno.h  # API pública e interna del motor C
│   ├── topk.c / topk_modelo.c   # Producto escalar exacto + MLP de usuario en C (MMR en Python)
│   ├── topk_cli.c               # Ejecutable CLI de validación e inferencia
│   ├── topk_omp.c               # Kernel OpenMP (ingenuo y bloqueado) para escalado
│   └── extrae.xml               # Configuración de instrumentación Extrae / Paraver
├── src/
│   ├── preprocesamiento/        # Split cronológico sin fuga, señal adaptativa, historial y features
│   ├── datos.py                 # Carga de tensores y bolsas CSR
│   ├── modelo.py                # Arquitectura Two-Tower (TorreItem y TorreUsuario)
│   ├── perdida.py               # InfoNCE softmax in-batch con corrección logQ y máscara
│   ├── entrenar.py              # Bucle de entrenamiento (AdamW, warmup + coseno)
│   ├── evaluacion/metricas.py   # Recall@K y NDCG@K por lotes
│   ├── exportar_c.py            # Exporta PyTorch -> binarios little-endian para C
│   ├── motor_c.py               # Wrapper ctypes sobre libtopk + respaldo NumPy
│   └── recomendar.py            # CLI de recomendación (perfil CSV -> Top-200 C -> MMR -> Top-20)
├── scripts/
│   └── bench_topk_c.py          # Benchmark local de latencia y aceleración OpenMP
├── modelo_exportado/            # Artefactos mínimos del modelo entrenado (V, W1, b1, W2, b2, catalogo.csv)
├── ejemplos/                    # Perfiles de ejemplo (solo movieId, título, año y rating)
│   ├── perfil_arnau.csv
│   └── perfil_uriel.csv
└── tests/                       # Pruebas automáticas (modelo, pérdida, métricas, entrenamiento, motor C)
```

---

## Entrenamiento desde cero (opcional)

Para reentrenar el modelo completo se necesita descargar **MovieLens 32M** y metadatos de **TMDB** en `data/` y ejecutar el pipeline de preprocesado (`src/preprocesamiento/`), seguido de:

```bash
python -m src.entrenar --muestra completo --tau 0.05 --semilla 42
python -m src.exportar_c --muestra completo --checkpoint modelos/completo_tau0.05_s42/mejor.pt --salida modelo_exportado
```

---

## Glosario breve

- **Two-Tower:** arquitectura con dos redes separadas (torre de usuario y torre de película) que proyectan ambos al mismo espacio vectorial para comparar por producto escalar.
- **Embedding:** vector denso de números reales (`float32` en $\mathbb{R}^{128}$) que resume las características o gustos de una película o usuario.
- **Min-Heap:** árbol binario en array de tamaño $k$ que mantiene en $O(N \log k)$ los $k$ mayores scores sin ordenar todo el catálogo.
- **MMR (*Maximal Marginal Relevance*):** reordenación en Python sobre los $k$ candidatos devueltos por C para equilibrar relevancia y diversidad entre recomendaciones.
- **ctypes:** módulo estándar de Python para cargar la biblioteca compilada en C (`.so`/`.dll`/`.dylib`) y pasarle punteros de arrays NumPy sin copiar memoria.
- **CSR (*Compressed Sparse Row*):** formato compacto (`indptr`, `indices`, `pesos`) para guardar historiales dispersos de miles de usuarios en arrays contiguos.
- **InfoNCE / logQ:** función de pérdida contrastiva por lotes con corrección de sesgo de popularidad (`logQ`) para no penalizar injustamente películas frecuentes.
- **pytest:** marco de pruebas automáticas de Python que ejecuta la batería de verificación en `tests/`.
