"""Recomendación para un usuario nuevo: inferencia en C/OpenMP (con respaldo en NumPy) y reordenación MMR.

Uso por línea de comandos:
    python -m src.recomendar --perfil ejemplos/perfil_arnau.csv [--k 20] [--lam 0.7] [--hilos 0]
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from .modelo import UMBRAL_VACIA, Bolsa, DosTorres
from .motor_c import buscar_topk_c, buscar_topk_numpy, motor_disponible
from .preprocesamiento.comun import RAIZ

DIR_MODELO_DEFECTO = RAIZ / "modelo_exportado"


def recomendar_usuario(
    modelo: DosTorres,
    V,
    A: tuple,
    B: tuple,
    excluidos: np.ndarray,
    k: int = 20,
    usar_c: bool = False,
    num_hilos: int = 0,
):
    """(items [k], scores [k]) para un usuario nuevo con bolsas A y B = (indices, pesos)."""
    import torch

    bolsa = lambda ix, pw: Bolsa(np.array([0, len(ix)]), ix, pw)
    with torch.no_grad():
        u = modelo.vectores_usuarios(V, torch.tensor([0]), bolsa(*A), bolsa(*B))[0]
    V_np = V.detach().cpu().numpy().astype(np.float32, copy=False) if hasattr(V, "detach") else np.asarray(V, dtype=np.float32)
    u_np = u.detach().cpu().numpy().astype(np.float32, copy=False)
    excl_np = np.asarray(excluidos, dtype=np.int32)
    if usar_c and motor_disponible():
        return buscar_topk_c(V_np, u_np, excl_np, k=k, num_hilos=num_hilos)
    return buscar_topk_numpy(V_np, u_np, excl_np, k=k)


def mmr(V, candidatos: np.ndarray, scores: np.ndarray, k: int = 20, lam: float = 0.7) -> np.ndarray:
    """Reordenación MMR (Carbonell y Goldstein) sobre vectores L2-normalizados V."""
    V_np = V.detach().cpu().numpy() if hasattr(V, "detach") else np.asarray(V, dtype=np.float32)
    cand = np.asarray(candidatos, dtype=np.int64)
    sc = np.asarray(scores, dtype=np.float64)
    if len(cand) == 0:
        return cand
    C = V_np[cand]
    rel = (sc - sc.min()) / max(float(sc.max() - sc.min()), 1e-12)
    sim = C @ C.T
    elegidos = [0]
    while len(elegidos) < min(k, len(cand)):
        resto = np.setdiff1d(np.arange(len(cand)), elegidos)
        valor = lam * rel[resto] - (1.0 - lam) * sim[np.ix_(resto, elegidos)].max(axis=1)
        elegidos.append(int(resto[np.argmax(valor)]))
    return cand[elegidos]


def _cargar_modelo_exportado(carpeta: Path) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[int, tuple[str, str]]]:
    meta = json.loads((carpeta / "meta.json").read_text(encoding="utf-8"))
    N, d, d0, h1 = meta["N"], meta["d"], meta["d0"], meta["h1"]
    V = np.fromfile(carpeta / "V.f32", dtype="<f4").reshape(N, d)
    W1 = np.fromfile(carpeta / "W1.f32", dtype="<f4").reshape(h1, d0)
    b1 = np.fromfile(carpeta / "b1.f32", dtype="<f4")
    W2 = np.fromfile(carpeta / "W2.f32", dtype="<f4").reshape(d, h1)
    b2 = np.fromfile(carpeta / "b2.f32", dtype="<f4")
    movie_ids = np.fromfile(carpeta / "movie_ids.i32", dtype="<i4")

    catalogo: dict[int, tuple[str, str]] = {}
    ruta_cat = carpeta / "catalogo.csv"
    if ruta_cat.is_file():
        with ruta_cat.open(encoding="utf-8", newline="") as fp:
            for fila in csv.DictReader(fp):
                catalogo[int(fila["item_idx"])] = (fila["titulo"], fila["anio"])
    else:
        for i, mid in enumerate(movie_ids):
            catalogo[i] = (f"movieId={int(mid)}", "")

    return meta, V, W1, b1, W2, b2, catalogo


def _leer_perfil_csv(ruta_csv: Path, movie_id_a_idx: dict[int, int]) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], np.ndarray]:
    """Lee un CSV con columnas `movieId` y `rating` (vacío si solo vista/watched) y construye bolsas A, B y excluidos."""
    valoradas: list[tuple[int, float]] = []
    vistas: set[int] = set()

    with ruta_csv.open(encoding="utf-8", newline="") as fp:
        for fila in csv.DictReader(fp):
            mid = int(fila["movieId"])
            idx = movie_id_a_idx.get(mid)
            if idx is None:
                continue
            vistas.add(idx)
            r_txt = (fila.get("rating") or "").strip()
            if r_txt:
                valoradas.append((idx, float(r_txt)))

    if not valoradas:
        raise ValueError(f"El perfil {ruta_csv} no contiene ninguna película valorada presente en el catálogo.")

    media_u = float(np.mean([r for _, r in valoradas]))
    umbral_pos = min(4.0, media_u)
    umbral_bajo = media_u - 1.0

    a_idx, a_w, b_idx, b_w = [], [], [], []
    for idx, r in valoradas:
        if r >= umbral_pos:
            a_idx.append(idx)
            a_w.append(1.0 + max(0.0, r - media_u))
        elif r <= umbral_bajo:
            b_idx.append(idx)
            b_w.append(1.0)
        else:
            a_idx.append(idx)
            a_w.append(0.25)

    A = (np.asarray(a_idx, dtype=np.int32), np.asarray(a_w, dtype=np.float32))
    B = (np.asarray(b_idx, dtype=np.int32), np.asarray(b_w, dtype=np.float32))
    excl = np.asarray(sorted(vistas), dtype=np.int32)
    return A, B, excl


def _vector_usuario_numpy(V: np.ndarray, W1: np.ndarray, b1: np.ndarray, W2: np.ndarray, b2: np.ndarray,
                          A: tuple[np.ndarray, np.ndarray], B: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    d = V.shape[1]

    def media(idx: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, float]:
        if w.size == 0 or float(w.sum()) <= UMBRAL_VACIA:
            return np.zeros(d, dtype=np.float64), 1.0
        return (w[:, None].astype(np.float64) * V[idx].astype(np.float64)).sum(axis=0) / float(w.sum()), 0.0

    mA, fA = media(*A)
    mB, fB = media(*B)
    x = np.concatenate([mA, mB, [fA, fB, np.log1p(len(A[0]) + len(B[0]))]]).astype(np.float32)
    z = W2 @ np.maximum(0.0, W1 @ x + b1) + b2
    return (z / max(float(np.linalg.norm(z)), 1e-12)).astype(np.float32)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Recomienda películas desde terminal usando el motor C/OpenMP.")
    ap.add_argument("--perfil", type=Path, required=True, help="CSV con columnas movieId,rating (rating vacío = watched).")
    ap.add_argument("--modelo", type=Path, default=DIR_MODELO_DEFECTO, help="Carpeta con los binarios exportados del modelo.")
    ap.add_argument("--k", type=int, default=20, help="Número de recomendaciones finales (por defecto 20).")
    ap.add_argument("--candidatos", type=int, default=200, help="Número de candidatos antes de MMR (por defecto 200).")
    ap.add_argument("--lam", type=float, default=0.70, help="Parámetro lambda de MMR en [0, 1] (por defecto 0.70).")
    ap.add_argument("--hilos", type=int, default=0, help="Hilos OpenMP (0 = automático).")
    args = ap.parse_args(argv)

    if args.k <= 0:
        ap.error("--k debe ser un entero positivo (> 0).")
    if args.candidatos < args.k:
        ap.error("--candidatos debe ser mayor o igual que --k.")
    if not (0.0 <= args.lam <= 1.0):
        ap.error("--lam debe estar entre 0.0 y 1.0.")

    _, V, W1, b1, W2, b2, catalogo = _cargar_modelo_exportado(args.modelo)
    movie_ids = np.fromfile(args.modelo / "movie_ids.i32", dtype="<i4")
    movie_id_a_idx = {int(mid): i for i, mid in enumerate(movie_ids)}

    A, B, excl = _leer_perfil_csv(args.perfil, movie_id_a_idx)
    u = _vector_usuario_numpy(V, W1, b1, W2, b2, A, B)

    usar_c = motor_disponible()
    t0 = time.perf_counter()
    if usar_c:
        cand, scores = buscar_topk_c(V, u, excl, k=args.candidatos, num_hilos=args.hilos)
        motor_txt = "C + OpenMP"
    else:
        cand, scores = buscar_topk_numpy(V, u, excl, k=args.candidatos)
        motor_txt = "NumPy (compila c/ para usar C + OpenMP)"
    dt_ms = (time.perf_counter() - t0) * 1000.0

    finales = mmr(V, cand, scores, k=args.k, lam=args.lam)
    score_map = {int(i): float(s) for i, s in zip(cand, scores)}

    print(f"Perfil: {args.perfil.name} | Bolsa A: {len(A[0])} | Bolsa B: {len(B[0])} | Excluidas: {len(excl)}")
    print(f"Motor: {motor_txt} | Top-{args.candidatos} en {dt_ms:.2f} ms | MMR lambda={args.lam:.2f}\n")
    print(f"{'#':>2}  {'Score':>6}  {'Año':>4}  Título")
    print("-" * 58)
    for pos, idx in enumerate(finales, start=1):
        titulo, anio = catalogo.get(int(idx), (f"item_{idx}", ""))
        print(f"{pos:>2}  {score_map[int(idx)]:>6.3f}  {anio:>4}  {titulo}")


if __name__ == "__main__":
    main()
