"""Integración con el motor exacto top-k en C + OpenMP mediante ctypes y respaldo en NumPy."""
from __future__ import annotations

import ctypes
import os
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np

from .preprocesamiento.comun import RAIZ

CARPETA_C = RAIZ / "c"
CARPETA_BUILD = CARPETA_C / "build"

_MENSAJES_ERROR_C = {
    -1: "argumentos inválidos en el motor C (TOPK_ERR_ARGS)",
    -2: "error de entrada/salida leyendo archivos del modelo (TOPK_ERR_IO)",
    -3: "metadatos inválidos o incompatibles en meta.txt (TOPK_ERR_META)",
    -4: "sin memoria suficiente en el motor C (TOPK_ERR_MEM)",
    -5: "tamaño de archivo binario distinto al esperado (TOPK_ERR_TAMANO)",
}

_CACHE_LIBS: dict[Path, ctypes.CDLL] = {}
_DLL_DIR_HANDLES: list[object] = []
_DLL_DIRS_REGISTRADOS: set[Path] = set()


def ruta_biblioteca() -> Path:
    """Ruta por defecto de la biblioteca compartida compilada en `c/build/`."""
    if sys.platform == "win32":
        return CARPETA_BUILD / "topk.dll"
    if sys.platform == "darwin":
        return CARPETA_BUILD / "libtopk.dylib"
    return CARPETA_BUILD / "libtopk.so"


def ruta_cli() -> Path:
    """Ruta por defecto del ejecutable CLI compilado en `c/build/`."""
    return CARPETA_BUILD / ("topk.exe" if sys.platform == "win32" else "topk")


def _registrar_directorios_dll_windows() -> None:
    """Registra carpetas con `libgomp-1.dll` y la propia DLL usando handles persistentes."""
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return

    candidatos: list[Path] = [CARPETA_BUILD]

    gcc_path = shutil.which("gcc")
    if gcc_path:
        candidatos.append(Path(gcc_path).resolve().parent)

    candidatos.append(Path(r"C:\Program Files (x86)\Simply Fortran 3\mingw-w64\bin"))

    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        winget_dir = Path(local_app_data) / "Microsoft" / "WinGet" / "Packages"
        if winget_dir.is_dir():
            for pkg in winget_dir.glob("*WinLibs*"):
                candidatos.append(pkg / "mingw64" / "bin")

    candidatos.extend([
        Path(r"C:\msys64\ucrt64\bin"),
        Path(r"C:\msys64\mingw64\bin"),
    ])

    for d in candidatos:
        try:
            resuelto = d.resolve()
        except OSError:
            continue
        if not resuelto.is_dir() or resuelto in _DLL_DIRS_REGISTRADOS:
            continue
        if resuelto != CARPETA_BUILD.resolve() and not (resuelto / "libgomp-1.dll").is_file():
            continue
        try:
            handle = os.add_dll_directory(str(resuelto))
            _DLL_DIR_HANDLES.append(handle)
            _DLL_DIRS_REGISTRADOS.add(resuelto)
        except OSError:
            continue


def _configurar_firmas(lib: ctypes.CDLL) -> None:
    c_void = ctypes.c_void_p
    c_int = ctypes.c_int

    lib.topk_max_hilos.argtypes = []
    lib.topk_max_hilos.restype = c_int

    lib.topk_modelo_N.argtypes = [c_void]
    lib.topk_modelo_N.restype = c_int

    lib.topk_modelo_d.argtypes = [c_void]
    lib.topk_modelo_d.restype = c_int

    lib.topk_dot_exacto.argtypes = [
        c_void, c_void, c_int, c_int, c_void, c_int, c_int, c_int, c_void, c_void
    ]
    lib.topk_dot_exacto.restype = c_int

    lib.topk_lote_dot_exacto.argtypes = [
        c_void, c_void, c_int, c_int, c_int, c_void, c_void, c_int, c_int, c_void, c_void, c_void
    ]
    lib.topk_lote_dot_exacto.restype = c_int

    lib.topk_cargar_modelo.argtypes = [ctypes.c_char_p, ctypes.POINTER(c_void)]
    lib.topk_cargar_modelo.restype = c_int

    lib.topk_liberar_modelo.argtypes = [c_void]
    lib.topk_liberar_modelo.restype = None

    lib.topk_calcular_u.argtypes = [
        c_void, c_void, c_void, c_int, c_void, c_void, c_int, c_void
    ]
    lib.topk_calcular_u.restype = c_int

    lib.topk_recomendar_modelo.argtypes = [
        c_void, c_void, c_void, c_int, c_void, c_void, c_int, c_void, c_int, c_int, c_int, c_void, c_void, c_void
    ]
    lib.topk_recomendar_modelo.restype = c_int

    lib.topk_desde_carpeta.argtypes = [
        ctypes.c_char_p, c_int, c_int, c_void, c_void, c_void
    ]
    lib.topk_desde_carpeta.restype = c_int


def _describir_error_c(codigo: int) -> str:
    return _MENSAJES_ERROR_C.get(codigo, f"error desconocido del motor C (código {codigo})")


def cargar_biblioteca(ruta: Path | None = None) -> ctypes.CDLL:
    """Carga y cachea la biblioteca compartida del motor en C."""
    objetivo = Path(ruta) if ruta is not None else ruta_biblioteca()
    clave = objetivo.resolve()
    if clave in _CACHE_LIBS:
        return _CACHE_LIBS[clave]
    if not objetivo.is_file():
        raise FileNotFoundError(f"No existe la biblioteca C compilada en {objetivo}")

    _registrar_directorios_dll_windows()
    if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
        carpeta_lib = objetivo.resolve().parent
        if carpeta_lib.is_dir() and carpeta_lib not in _DLL_DIRS_REGISTRADOS:
            try:
                _DLL_DIR_HANDLES.append(os.add_dll_directory(str(carpeta_lib)))
                _DLL_DIRS_REGISTRADOS.add(carpeta_lib)
            except OSError:
                pass

    lib = ctypes.CDLL(str(objetivo))
    _configurar_firmas(lib)
    _CACHE_LIBS[clave] = lib
    return lib


def limpiar_cache_biblioteca() -> None:
    """Limpia la caché de bibliotecas cargadas (útil en tests)."""
    _CACHE_LIBS.clear()


def motor_disponible(ruta: Path | None = None) -> bool:
    """Indica si la biblioteca C/OpenMP está compilada y se puede cargar."""
    try:
        cargar_biblioteca(ruta)
        return True
    except OSError:
        return False


def max_hilos_c(ruta: Path | None = None) -> int:
    """Devuelve `omp_get_max_threads()` de la biblioteca C."""
    lib = cargar_biblioteca(ruta)
    return int(lib.topk_max_hilos())


def buscar_topk_numpy(V, u, excluidos, k: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Búsqueda exacta top-k en NumPy puro con desempate determinista (score desc, idx asc)."""
    V_arr = np.asarray(V, dtype=np.float32)
    u_arr = np.asarray(u, dtype=np.float32)
    if V_arr.ndim != 2 or u_arr.ndim != 1 or V_arr.shape[1] != u_arr.shape[0]:
        raise ValueError(f"Dimensiones incompatibles: V={V_arr.shape}, u={u_arr.shape}")

    N = V_arr.shape[0]
    if N == 0 or k <= 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

    scores = (V_arr @ u_arr).astype(np.float32, copy=True)
    if excluidos is not None:
        excl_arr = np.asarray(excluidos, dtype=np.int64).ravel()
        if excl_arr.size > 0:
            excl_arr = excl_arr[(excl_arr >= 0) & (excl_arr < N)]
            if excl_arr.size > 0:
                scores[excl_arr] = -np.inf

    validos = np.flatnonzero(np.isfinite(scores))
    if validos.size == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

    orden = np.lexsort((validos, -scores[validos]))[:k]
    top = validos[orden].astype(np.int32, copy=False)
    return top, scores[top].astype(np.float32, copy=False)


def _preparar_vector_i32(arr) -> tuple[np.ndarray, int | None, int]:
    if arr is None:
        vacio = np.empty(0, dtype=np.int32)
        return vacio, None, 0
    a = np.ascontiguousarray(arr, dtype=np.int32).ravel()
    return a, (a.ctypes.data if a.size > 0 else None), int(a.size)


def _preparar_vector_f32(arr) -> tuple[np.ndarray, int | None, int]:
    if arr is None:
        vacio = np.empty(0, dtype=np.float32)
        return vacio, None, 0
    a = np.ascontiguousarray(arr, dtype=np.float32).ravel()
    return a, (a.ctypes.data if a.size > 0 else None), int(a.size)


def buscar_topk_c(
    V,
    u,
    excluidos,
    k: int = 200,
    num_hilos: int | None = None,
    avisar_fallback: bool = True,
    ruta_lib: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Calcula el top-k exacto con OpenMP en C. Recurre a NumPy si falta la biblioteca."""
    try:
        lib = cargar_biblioteca(ruta_lib)
    except OSError as exc:
        if avisar_fallback:
            warnings.warn(
                f"Motor C no disponible ({exc}); usando NumPy como respaldo.",
                UserWarning,
                stacklevel=2,
            )
        return buscar_topk_numpy(V, u, excluidos, k=k)

    V_c = np.ascontiguousarray(V, dtype=np.float32)
    u_c = np.ascontiguousarray(u, dtype=np.float32)
    if V_c.ndim != 2 or u_c.ndim != 1 or V_c.shape[1] != u_c.shape[0]:
        raise ValueError(f"Dimensiones incompatibles: V={V_c.shape}, u={u_c.shape}")

    N, d = int(V_c.shape[0]), int(V_c.shape[1])
    if N <= 0 or d <= 0 or k <= 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

    excl_c, ptr_excl, n_excl = _preparar_vector_i32(excluidos)
    cap = min(int(k), N)
    out_idx = np.empty(cap, dtype=np.int32)
    out_scores = np.empty(cap, dtype=np.float32)
    hilos = 0 if num_hilos is None else int(num_hilos)

    cnt = lib.topk_dot_exacto(
        V_c.ctypes.data,
        u_c.ctypes.data,
        N,
        d,
        ptr_excl,
        n_excl,
        int(k),
        hilos,
        out_idx.ctypes.data,
        out_scores.ctypes.data,
    )
    if cnt < 0:
        raise RuntimeError(_describir_error_c(cnt))
    del excl_c
    return out_idx[:cnt], out_scores[:cnt]


def buscar_topk_lote_c(
    V,
    U,
    excl_indptr,
    excl_indices,
    k: int = 200,
    num_hilos: int | None = None,
    ruta_lib: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Búsqueda exacta top-k para un lote de B usuarios en paralelo con OpenMP."""
    lib = cargar_biblioteca(ruta_lib)
    V_c = np.ascontiguousarray(V, dtype=np.float32)
    U_c = np.ascontiguousarray(U, dtype=np.float32)
    if V_c.ndim != 2 or U_c.ndim != 2 or V_c.shape[1] != U_c.shape[1]:
        raise ValueError(f"Dimensiones incompatibles: V={V_c.shape}, U={U_c.shape}")

    N, d = int(V_c.shape[0]), int(V_c.shape[1])
    B = int(U_c.shape[0])
    k_int = int(k)
    if B <= 0 or N <= 0 or d <= 0 or k_int <= 0:
        k_out = max(k_int, 0)
        return (
            np.full((B, k_out), -1, dtype=np.int32),
            np.full((B, k_out), -np.inf, dtype=np.float32),
            np.zeros(B, dtype=np.int32),
        )

    if excl_indptr is not None:
        indptr_c = np.ascontiguousarray(excl_indptr, dtype=np.int64).ravel()
        if indptr_c.size != B + 1:
            raise ValueError(f"excl_indptr debe tener longitud {B + 1}, tiene {indptr_c.size}")
        if indptr_c[0] < 0 or not np.all(np.diff(indptr_c) >= 0):
            raise ValueError("excl_indptr debe ser no negativo y monótono no decreciente")
        indices_c, ptr_ix, _ = _preparar_vector_i32(excl_indices)
        if int(indptr_c[-1]) > indices_c.size:
            raise ValueError(
                f"excl_indptr[-1] ({int(indptr_c[-1])}) supera el tamaño de excl_indices ({indices_c.size})"
            )
        ptr_ip = indptr_c.ctypes.data
    else:
        indptr_c = None
        indices_c = None
        ptr_ip = None
        ptr_ix = None

    out_idx = np.full((B, k_int), -1, dtype=np.int32)
    out_scores = np.full((B, k_int), -np.inf, dtype=np.float32)
    out_counts = np.zeros(B, dtype=np.int32)
    hilos = 0 if num_hilos is None else int(num_hilos)

    rc = lib.topk_lote_dot_exacto(
        V_c.ctypes.data,
        U_c.ctypes.data,
        B,
        N,
        d,
        ptr_ip,
        ptr_ix,
        k_int,
        hilos,
        out_idx.ctypes.data,
        out_scores.ctypes.data,
        out_counts.ctypes.data,
    )
    if rc < 0:
        raise RuntimeError(_describir_error_c(rc))
    del indptr_c, indices_c
    return out_idx, out_scores, out_counts


def _leer_dim_meta(carpeta: Path) -> tuple[int, int]:
    meta_path = carpeta / "meta.txt"
    if not meta_path.is_file():
        return 1, 1
    N, d = 1, 1
    for linea in meta_path.read_text(encoding="utf-8", errors="replace").splitlines():
        limpia = linea.split("#", 1)[0].strip()
        if "=" not in limpia:
            continue
        clave, valor = (p.strip() for p in limpia.split("=", 1))
        if clave == "N":
            try:
                N = max(1, int(valor))
            except ValueError:
                pass
        elif clave == "d":
            try:
                d = max(1, int(valor))
            except ValueError:
                pass
    return N, d


def topk_desde_carpeta_c(
    carpeta: str | Path,
    k: int = 200,
    num_hilos: int | None = None,
    ruta_lib: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Carga modelo y usuario de ejemplo desde `carpeta` y devuelve `(indices, scores, u)`."""
    lib = cargar_biblioteca(ruta_lib)
    carpeta_path = Path(carpeta)
    N, d = _leer_dim_meta(carpeta_path)
    cap = max(1, min(max(int(k), 0), N))

    out_idx = np.empty(cap, dtype=np.int32)
    out_scores = np.empty(cap, dtype=np.float32)
    out_u = np.empty(d, dtype=np.float32)
    hilos = 0 if num_hilos is None else int(num_hilos)

    cnt = lib.topk_desde_carpeta(
        os.fsencode(carpeta_path),
        int(k),
        hilos,
        out_idx.ctypes.data,
        out_scores.ctypes.data,
        out_u.ctypes.data,
    )
    if cnt < 0:
        raise RuntimeError(_describir_error_c(cnt))
    return out_idx[:cnt], out_scores[:cnt], out_u


class MotorModeloC:
    """Mantiene un `ModeloC *` cargado en memoria para inferencia repetida sin recargar disco."""

    def __init__(self, carpeta: str | Path, ruta_lib: Path | None = None) -> None:
        self._lib = cargar_biblioteca(ruta_lib)
        self._ptr: int | None = None
        ptr = ctypes.c_void_p()
        rc = self._lib.topk_cargar_modelo(os.fsencode(Path(carpeta)), ctypes.byref(ptr))
        if rc != 0:
            raise RuntimeError(_describir_error_c(rc))
        self._ptr = ptr.value
        self.N = int(self._lib.topk_modelo_N(self._ptr))
        self.d = int(self._lib.topk_modelo_d(self._ptr))

    def recomendar(
        self,
        A_idx,
        A_w,
        B_idx,
        B_w,
        excluidos,
        k: int = 200,
        num_hilos: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._ptr is None:
            raise RuntimeError("El motor C ya fue cerrado.")

        a_idx_c, ptr_a_idx, nA = _preparar_vector_i32(A_idx)
        a_w_c, ptr_a_w, nAw = _preparar_vector_f32(A_w)
        b_idx_c, ptr_b_idx, nB = _preparar_vector_i32(B_idx)
        b_w_c, ptr_b_w, nBw = _preparar_vector_f32(B_w)
        if nA != nAw or nB != nBw:
            raise ValueError("Los índices y pesos de cada bolsa deben tener la misma longitud.")

        excl_c, ptr_excl, n_excl = _preparar_vector_i32(excluidos)
        cap = max(1, min(max(int(k), 0), self.N))
        out_idx = np.empty(cap, dtype=np.int32)
        out_scores = np.empty(cap, dtype=np.float32)
        out_u = np.empty(self.d, dtype=np.float32)
        hilos = 0 if num_hilos is None else int(num_hilos)

        cnt = self._lib.topk_recomendar_modelo(
            self._ptr,
            ptr_a_idx, ptr_a_w, nA,
            ptr_b_idx, ptr_b_w, nB,
            ptr_excl, n_excl,
            int(k), hilos,
            out_idx.ctypes.data,
            out_scores.ctypes.data,
            out_u.ctypes.data,
        )
        if cnt < 0:
            raise RuntimeError(_describir_error_c(cnt))
        del a_idx_c, a_w_c, b_idx_c, b_w_c, excl_c
        return out_idx[:cnt], out_scores[:cnt], out_u

    def close(self) -> None:
        if getattr(self, "_ptr", None) is not None:
            self._lib.topk_liberar_modelo(self._ptr)
            self._ptr = None

    def __enter__(self) -> "MotorModeloC":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


def recomendar_desde_carpeta_c(
    carpeta: str | Path,
    A_idx,
    A_w,
    B_idx,
    B_w,
    excluidos,
    k: int = 200,
    num_hilos: int | None = None,
    ruta_lib: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Abre `ModeloC` desde `carpeta`, calcula recomendaciones para las bolsas dadas y cierra."""
    with MotorModeloC(carpeta, ruta_lib=ruta_lib) as motor:
        return motor.recomendar(A_idx, A_w, B_idx, B_w, excluidos, k=k, num_hilos=num_hilos)
