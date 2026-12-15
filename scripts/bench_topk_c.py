"""Benchmark reproducible del motor top-k en C + OpenMP frente a NumPy.

Mide latencia por consulta (p50, p95, media) y rendimiento en lote sobre el tamaño real del catálogo
(N = 23 335, d = 128, k = 200, n_excl = 65) y guarda tabla, JSON y gráfica en `reports/`.

Uso: python scripts/bench_topk_c.py [--consultas 1000] [--calentamiento 50]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.motor_c import (
    buscar_topk_c,
    buscar_topk_lote_c,
    buscar_topk_numpy,
    max_hilos_c,
    motor_disponible,
)


def _normalizar(X: np.ndarray) -> np.ndarray:
    normas = np.linalg.norm(X, axis=1, keepdims=True)
    return (X / np.maximum(normas, 1e-12)).astype(np.float32)


def _topk_numpy_argpartition(V: np.ndarray, u: np.ndarray, excl: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    s = (V @ u).astype(np.float32, copy=True)
    if excl.size > 0:
        s[excl] = -np.inf
    cand = np.argpartition(-s, k - 1)[:k]
    orden = np.lexsort((cand, -s[cand]))
    top = cand[orden].astype(np.int32, copy=False)
    return top, s[top]


def _medir_consultas(fn, n_calentamiento: int, n_consultas: int) -> dict[str, float]:
    for i in range(n_calentamiento):
        fn(i % n_consultas)

    tiempos_ms = np.empty(n_consultas, dtype=np.float64)
    for i in range(n_consultas):
        t0 = time.perf_counter()
        fn(i)
        tiempos_ms[i] = (time.perf_counter() - t0) * 1000.0

    return {
        "p50_ms": float(np.percentile(tiempos_ms, 50)),
        "p95_ms": float(np.percentile(tiempos_ms, 95)),
        "media_ms": float(np.mean(tiempos_ms)),
        "min_ms": float(np.min(tiempos_ms)),
    }


def _lista_hilos(max_h: int) -> list[int]:
    hilos = {1, 2, 4, max_h}
    p = 1
    while p <= max_h:
        hilos.add(p)
        p *= 2
    return sorted(hilos)


def _generar_grafica(resultados_c: list[dict], res_np_lex: dict, res_np_arg: dict, salida_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hilos = [r["hilos"] for r in resultados_c]
    p50 = [r["p50_ms"] for r in resultados_c]
    p95 = [r["p95_ms"] for r in resultados_c]
    sp_c1 = [r["speedup_vs_c1"] for r in resultados_c]
    sp_np = [r["speedup_vs_numpy_lexsort"] for r in resultados_c]

    x = np.arange(len(hilos))
    etiquetas = [str(h) for h in hilos]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=150)
    fig.patch.set_facecolor("white")

    ax1.plot(x, p50, marker="o", linewidth=2.2, color="#1f4e79", label="C + OpenMP p50")
    ax1.plot(x, p95, marker="s", linewidth=1.8, linestyle="--", color="#4f81bd", label="C + OpenMP p95")
    ax1.axhline(5.0, color="#c0392b", linestyle=":", linewidth=1.5, label="Objetivo latencia (5.0 ms)")
    ax1.axhline(res_np_arg["p50_ms"], color="#7f8c8d", linestyle="-.", linewidth=1.2,
                label=f"NumPy argpartition p50 ({res_np_arg['p50_ms']:.2f} ms)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(etiquetas)
    ax1.set_xlabel("Hilos OpenMP")
    ax1.set_ylabel("Latencia por consulta (ms)")
    ax1.set_title(f"Latencia top-200 (N={23335}, d={128})")
    ax1.set_ylim(0, max(6.8, max(p95) * 1.42))
    ax1.grid(axis="y", alpha=0.3)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, fontsize=8.5, loc="upper right")

    ancho = 0.36
    ax2.bar(x - ancho / 2, sp_c1, width=ancho, color="#1f4e79", label="vs C (1 hilo)")
    ax2.bar(x + ancho / 2, sp_np, width=ancho, color="#2e8b57",
            label=f"vs NumPy lexsort ({res_np_lex['p50_ms']:.2f} ms)")
    max_sp = max(max(sp_c1), max(sp_np))
    ax2.set_ylim(0, max_sp * 1.32)
    ax2.set_xticks(x)
    ax2.set_xticklabels(etiquetas)
    ax2.set_xlabel("Hilos OpenMP")
    ax2.set_ylabel("Aceleración (×)")
    ax2.set_title("Aceleración según hilos (mediana p50)")
    ax2.grid(axis="y", alpha=0.3)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(salida_png, bbox_inches="tight")
    plt.close(fig)


def _nombre_cpu() -> str:
    if sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as clave:
                valor, _ = winreg.QueryValueEx(clave, "ProcessorNameString")
                if valor and str(valor).strip():
                    return str(valor).strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def ejecutar_benchmark(n_consultas: int = 1000, n_calentamiento: int = 50, semilla: int = 42) -> dict:
    if not motor_disponible():
        raise SystemExit(
            "La biblioteca C/OpenMP no está compilada. Ejecuta `c\\build.bat` (Windows) "
            "o `make -C c` / `bash c/build.sh` (Linux/macOS) antes de lanzar este benchmark."
        )

    N, d, k, n_excl = 23_335, 128, 200, 65
    rng = np.random.default_rng(semilla)
    V = _normalizar(rng.standard_normal((N, d)))
    U = _normalizar(rng.standard_normal((n_consultas, d)))

    excl_listas = [
        rng.choice(N, size=n_excl, replace=False).astype(np.int32)
        for _ in range(n_consultas)
    ]
    indptr = np.arange(0, (n_consultas + 1) * n_excl, n_excl, dtype=np.int64)
    indices = np.concatenate(excl_listas)

    res_np_lex = _medir_consultas(
        lambda i: buscar_topk_numpy(V, U[i], excl_listas[i], k=k),
        n_calentamiento,
        n_consultas,
    )
    res_np_arg = _medir_consultas(
        lambda i: _topk_numpy_argpartition(V, U[i], excl_listas[i], k=k),
        n_calentamiento,
        n_consultas,
    )

    max_h = max_hilos_c()
    hilos_probar = _lista_hilos(max_h)
    resultados_c: list[dict] = []
    for h in hilos_probar:
        med = _medir_consultas(
            lambda i, nh=h: buscar_topk_c(V, U[i], excl_listas[i], k=k, num_hilos=nh, avisar_fallback=False),
            n_calentamiento,
            n_consultas,
        )
        med["hilos"] = h
        resultados_c.append(med)

    p50_c1 = resultados_c[0]["p50_ms"]
    p50_lex = res_np_lex["p50_ms"]
    p50_arg = res_np_arg["p50_ms"]

    for r in resultados_c:
        r["speedup_vs_c1"] = p50_c1 / max(r["p50_ms"], 1e-9)
        r["speedup_vs_numpy_lexsort"] = p50_lex / max(r["p50_ms"], 1e-9)
        r["speedup_vs_numpy_argpartition"] = p50_arg / max(r["p50_ms"], 1e-9)

    buscar_topk_lote_c(V, U, indptr, indices, k=k, num_hilos=max_h)
    lote_ms = []
    for _ in range(5):
        t0 = time.perf_counter()
        buscar_topk_lote_c(V, U, indptr, indices, k=k, num_hilos=max_h)
        lote_ms.append((time.perf_counter() - t0) * 1000.0)
    lote_p50_ms = float(np.median(lote_ms))
    lote_res = {
        "usuarios": n_consultas,
        "hilos": max_h,
        "total_p50_ms": lote_p50_ms,
        "ms_por_usuario": lote_p50_ms / n_consultas,
        "usuarios_por_segundo": (n_consultas * 1000.0) / max(lote_p50_ms, 1e-9),
    }

    cpu_info = {
        "plataforma": platform.platform(),
        "procesador": _nombre_cpu(),
        "arquitectura": platform.machine(),
        "hilos_logicos_os": os.cpu_count(),
        "omp_max_hilos": max_h,
    }

    datos = {
        "parametros": {
            "N": N,
            "d": d,
            "k": k,
            "n_excl": n_excl,
            "semilla": semilla,
            "calentamiento": n_calentamiento,
            "consultas": n_consultas,
        },
        "cpu": cpu_info,
        "numpy_lexsort": res_np_lex,
        "numpy_argpartition": res_np_arg,
        "c_openmp": resultados_c,
        "c_lote": lote_res,
    }

    reports_dir = REPO / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "bench_topk_c.json").write_text(json.dumps(datos, indent=2), encoding="utf-8")

    lineas = [
        "# Benchmark del motor top-k en C + OpenMP",
        "",
        f"Catálogo simulado con el tamaño real: **N = {N:,}**, **d = {d}**, **k = {k}**, "
        f"**{n_excl} excluidas por usuario**, semilla `{semilla}`, {n_calentamiento} consultas de "
        f"calentamiento y {n_consultas} consultas medidas por variante.",
        "",
        "## Entorno de ejecución",
        "",
        f"- **Sistema:** {cpu_info['plataforma']}",
        f"- **Procesador:** {cpu_info['procesador']} ({cpu_info['arquitectura']})",
        f"- **Hilos lógicos (SO / OpenMP):** {cpu_info['hilos_logicos_os']} / {cpu_info['omp_max_hilos']}",
        "",
        "## Latencia por consulta (ms)",
        "",
        "| Variante | p50 (ms) | p95 (ms) | Media (ms) | vs NumPy lexsort | vs C (1 hilo) |",
        "|---|---:|---:|---:|---:|---:|",
        f"| NumPy (`lexsort` exacto) | {res_np_lex['p50_ms']:.3f} | {res_np_lex['p95_ms']:.3f} | "
        f"{res_np_lex['media_ms']:.3f} | 1.00× | {p50_c1 / max(p50_lex, 1e-9):.2f}× |",
        f"| NumPy (`argpartition` + ordenación) | {res_np_arg['p50_ms']:.3f} | {res_np_arg['p95_ms']:.3f} | "
        f"{res_np_arg['media_ms']:.3f} | {p50_lex / max(p50_arg, 1e-9):.2f}× | {p50_c1 / max(p50_arg, 1e-9):.2f}× |",
    ]
    for r in resultados_c:
        lineas.append(
            f"| C + OpenMP ({r['hilos']} {'hilo' if r['hilos'] == 1 else 'hilos'}) | "
            f"{r['p50_ms']:.3f} | {r['p95_ms']:.3f} | {r['media_ms']:.3f} | "
            f"{r['speedup_vs_numpy_lexsort']:.2f}× | {r['speedup_vs_c1']:.2f}× |"
        )

    lineas.extend([
        "",
        "## Rendimiento en lote",
        "",
        f"Con `buscar_topk_lote_c` ({lote_res['usuarios']} usuarios en paralelo con {lote_res['hilos']} hilos):",
        f"- **Tiempo total (mediana de 5 lotes):** {lote_res['total_p50_ms']:.2f} ms",
        f"- **Tiempo medio por usuario:** {lote_res['ms_por_usuario']:.4f} ms/usuario",
        f"- **Productividad:** {lote_res['usuarios_por_segundo']:,.0f} usuarios/s",
        "",
        "![Latencia y aceleración del motor top-k en C + OpenMP](bench_topk_c.png)",
        "",
    ])
    (reports_dir / "bench_topk_c.md").write_text("\n".join(lineas), encoding="utf-8")
    _generar_grafica(resultados_c, res_np_lex, res_np_arg, reports_dir / "bench_topk_c.png")
    return datos


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--consultas", type=int, default=1000)
    ap.add_argument("--calentamiento", type=int, default=50)
    ap.add_argument("--semilla", type=int, default=42)
    args = ap.parse_args(argv)
    datos = ejecutar_benchmark(args.consultas, args.calentamiento, args.semilla)
    print(f"Benchmark guardado en reports/bench_topk_c.{{json,md,png}} (lote: {datos['c_lote']['usuarios_por_segundo']:.0f} usuarios/s)")


if __name__ == "__main__":
    main()
