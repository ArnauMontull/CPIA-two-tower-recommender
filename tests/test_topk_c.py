"""Tests del motor top-k en C con OpenMP y su integración con Python.

Comprueba:
- equivalencia numérica y de ranking frente a NumPy en el tamaño real del catálogo (23 335 x 128)
- determinismo entre 1, 2, 4 y más hilos
- empates exactos (gana el índice menor), k > disponibles, exclusiones vacías/totales/duplicadas/fuera de rango
- ruta de ordenación completa (k == N)
- lectura del formato exportado por src/exportar_c.py (biblioteca y CLI --validar) y detección de archivos corruptos
- bolsas vacías y usuario sin historial sin NaN
- respaldo automático a NumPy con aviso cuando falta la biblioteca compilada
- integración completa recomendar_usuario + mmr
"""
from __future__ import annotations

import subprocess
import warnings

import numpy as np
import pytest
import torch

from src.datos import cargar
from src.recomendar import mmr, recomendar_usuario
from src.exportar_c import exportar, referencia_numpy
from src.modelo import DosTorres
from src.motor_c import (
    MotorModeloC,
    buscar_topk_c,
    buscar_topk_lote_c,
    buscar_topk_numpy,
    limpiar_cache_biblioteca,
    max_hilos_c,
    motor_disponible,
    recomendar_desde_carpeta_c,
    ruta_cli,
    topk_desde_carpeta_c,
)

from . import sintetico


def _normalizar_filas(X: np.ndarray) -> np.ndarray:
    normas = np.linalg.norm(X, axis=1, keepdims=True)
    return (X / np.maximum(normas, 1e-12)).astype(np.float32)


def _asegurar_ranking_equivalente(
    idx_c: np.ndarray,
    sc_c: np.ndarray,
    idx_ref: np.ndarray,
    sc_ref: np.ndarray,
    scores_completos: np.ndarray,
    atol: float = 1e-4,
) -> None:
    """Verifica que dos top-k coinciden en orden y scores, permitiendo intercambio solo en empates numéricos (< atol)."""
    assert len(idx_c) == len(idx_ref)
    assert len(np.unique(idx_c)) == len(idx_c)
    np.testing.assert_allclose(sc_c, sc_ref, atol=atol)
    np.testing.assert_allclose(sc_c, scores_completos[idx_c], atol=atol)
    for pos, (ic, ir) in enumerate(zip(idx_c.tolist(), idx_ref.tolist())):
        if ic != ir:
            assert abs(float(scores_completos[ic]) - float(scores_completos[ir])) < atol, (
                f"Posición {pos}: C devolvió {ic} ({scores_completos[ic]:.6f}) "
                f"y NumPy devolvió {ir} ({scores_completos[ir]:.6f})"
            )


def test_biblioteca_compilada_disponible():
    assert motor_disponible(), "La biblioteca C/OpenMP (c/build/topk.*) debe estar compilada"
    assert max_hilos_c() >= 1


def test_topk_c_coincide_con_numpy_catalogo_real_23335():
    rng = np.random.default_rng(42)
    N, d, k = 23_335, 128, 200
    V = _normalizar_filas(rng.standard_normal((N, d)))
    u = rng.standard_normal(d).astype(np.float32)
    u /= max(float(np.linalg.norm(u)), 1e-12)
    excl = rng.choice(N, size=200, replace=False).astype(np.int32)

    idx_np, sc_np = buscar_topk_numpy(V, u, excl, k=k)
    idx_c, sc_c = buscar_topk_c(V, u, excl, k=k, num_hilos=4)

    assert len(idx_c) == k
    assert not (set(idx_c.tolist()) & set(excl.tolist()))
    assert (np.diff(sc_c) <= 1e-6).all()

    scores_ref = (V @ u).astype(np.float32)
    _asegurar_ranking_equivalente(idx_c, sc_c, idx_np, sc_np, scores_ref, atol=1e-4)


def test_topk_c_hilos_1_2_4_max_identicos():
    rng = np.random.default_rng(7)
    N, d, k = 5_000, 128, 200
    V = _normalizar_filas(rng.standard_normal((N, d)))
    u = rng.standard_normal(d).astype(np.float32)
    u /= max(float(np.linalg.norm(u)), 1e-12)
    excl = rng.choice(N, size=120, replace=False).astype(np.int32)

    idx_1, sc_1 = buscar_topk_c(V, u, excl, k=k, num_hilos=1)
    hilos_probar = sorted({2, 4, max_hilos_c()})
    for h in hilos_probar:
        idx_h, sc_h = buscar_topk_c(V, u, excl, k=k, num_hilos=h)
        assert idx_h.tolist() == idx_1.tolist(), f"Diferencia de índices entre 1 y {h} hilos"
        np.testing.assert_allclose(sc_h, sc_1, atol=1e-6)


def test_topk_c_empates_exactos_gana_indice_menor():
    N, d, k = 500, 16, 20
    V = np.ones((N, d), dtype=np.float32)
    u = np.ones(d, dtype=np.float32)
    excl = np.array([0, 2, 5, 19], dtype=np.int32)

    idx_c, sc_c = buscar_topk_c(V, u, excl, k=k, num_hilos=4)
    esperados = [i for i in range(N) if i not in set(excl.tolist())][:k]
    assert idx_c.tolist() == esperados
    np.testing.assert_allclose(sc_c, np.full(k, float(d), dtype=np.float32), atol=1e-5)


def test_topk_c_k_mayor_que_disponibles():
    rng = np.random.default_rng(11)
    N, d, k = 300, 32, 200
    V = _normalizar_filas(rng.standard_normal((N, d)))
    u = rng.standard_normal(d).astype(np.float32)
    excl = rng.choice(N, size=150, replace=False).astype(np.int32)

    idx_c, sc_c = buscar_topk_c(V, u, excl, k=k, num_hilos=4)
    idx_np, sc_np = buscar_topk_numpy(V, u, excl, k=k)

    assert len(idx_c) == 150
    assert np.isfinite(sc_c).all()
    assert not (set(idx_c.tolist()) & set(excl.tolist()))
    _asegurar_ranking_equivalente(idx_c, sc_c, idx_np, sc_np, (V @ u).astype(np.float32))


def test_topk_c_bordes_exclusion_vacia_total_duplicados_y_fuera_de_rango():
    rng = np.random.default_rng(19)
    N, d = 120, 16
    V = _normalizar_filas(rng.standard_normal((N, d)))
    u = rng.standard_normal(d).astype(np.float32)

    # Sin excluidos
    idx_vacio, sc_vacio = buscar_topk_c(V, u, np.array([], dtype=np.int32), k=25, num_hilos=2)
    idx_none, sc_none = buscar_topk_c(V, u, None, k=25, num_hilos=2)
    assert len(idx_vacio) == 25 and idx_vacio.tolist() == idx_none.tolist()
    np.testing.assert_allclose(sc_vacio, sc_none, atol=1e-6)

    # Todos excluidos
    todos = np.arange(N, dtype=np.int32)
    idx_cero, sc_cero = buscar_topk_c(V, u, todos, k=20, num_hilos=2)
    assert len(idx_cero) == 0 and len(sc_cero) == 0

    # Duplicados y valores fuera de rango (-5, N, N+100) ignorados de forma segura
    excl_sucio = np.array([-5, 3, 3, 10, N, N + 100, 10], dtype=np.int32)
    excl_limpio = np.array([3, 10], dtype=np.int32)
    idx_s, sc_s = buscar_topk_c(V, u, excl_sucio, k=30, num_hilos=2)
    idx_l, sc_l = buscar_topk_c(V, u, excl_limpio, k=30, num_hilos=2)
    assert idx_s.tolist() == idx_l.tolist()
    np.testing.assert_allclose(sc_s, sc_l, atol=1e-6)
    assert 3 not in idx_s.tolist() and 10 not in idx_s.tolist()


def test_topk_c_k_igual_N_compatibilidad_pareja():
    rng = np.random.default_rng(23)
    N, d = 250, 64
    V = _normalizar_filas(rng.standard_normal((N, d)))
    u = rng.standard_normal(d).astype(np.float32)
    excl = np.array([0, 17, 99, 249], dtype=np.int32)

    idx_c, sc_c = buscar_topk_c(V, u, excl, k=N, num_hilos=4)
    idx_np, sc_np = buscar_topk_numpy(V, u, excl, k=N)

    assert len(idx_c) == N - len(excl)
    assert not (set(idx_c.tolist()) & set(excl.tolist()))
    _asegurar_ranking_equivalente(idx_c, sc_c, idx_np, sc_np, (V @ u).astype(np.float32))


def test_topk_lote_c_coincide_con_consultas_individuales():
    rng = np.random.default_rng(31)
    B, N, d, k = 12, 600, 32, 25
    V = _normalizar_filas(rng.standard_normal((N, d)))
    U = _normalizar_filas(rng.standard_normal((B, d)))

    listas_excl = [rng.choice(N, size=int(rng.integers(0, 40)), replace=False).astype(np.int32) for _ in range(B)]
    indptr = np.zeros(B + 1, dtype=np.int64)
    for b, arr in enumerate(listas_excl):
        indptr[b + 1] = indptr[b] + len(arr)
    indices = np.concatenate(listas_excl) if indptr[-1] > 0 else np.empty(0, dtype=np.int32)

    lote_idx, lote_sc, counts = buscar_topk_lote_c(V, U, indptr, indices, k=k, num_hilos=4)
    assert lote_idx.shape == (B, k) and lote_sc.shape == (B, k) and counts.shape == (B,)

    for b in range(B):
        idx_ref, sc_ref = buscar_topk_numpy(V, U[b], listas_excl[b], k=k)
        c = int(counts[b])
        assert c == len(idx_ref)
        _asegurar_ranking_equivalente(lote_idx[b, :c], lote_sc[b, :c], idx_ref, sc_ref, (V @ U[b]).astype(np.float32))


def test_topk_c_desde_exportar_c_y_cli_validar(tmp_path):
    datos = cargar(sintetico.crear(tmp_path / "sint"))
    torch.manual_seed(0)
    modelo = DosTorres.desde_config(datos.feats, sintetico.CFG).eval()
    carpeta = tmp_path / "export_c"
    meta = exportar(modelo, datos, carpeta)

    N, d = meta["N"], meta["d"]
    ref_u = np.fromfile(carpeta / "ref_u.f32", "<f4")
    ref_scores = np.fromfile(carpeta / "ref_scores.f32", "<f4")
    ref_top = np.fromfile(carpeta / "ref_top.i32", "<i4")
    excl = np.fromfile(carpeta / "usuario_excl.i32", "<i4")
    validos_ref = np.array([i for i in ref_top if np.isfinite(ref_scores[i])], dtype=np.int32)

    idx_c, sc_c, u_c = topk_desde_carpeta_c(carpeta, k=200, num_hilos=2)
    assert u_c.shape == (d,)
    np.testing.assert_allclose(u_c, ref_u, atol=1e-4)
    _asegurar_ranking_equivalente(idx_c, sc_c, validos_ref, ref_scores[validos_ref], ref_scores, atol=1e-4)
    assert not (set(idx_c.tolist()) & set(excl.tolist()))

    # Comprobación del ejecutable CLI --validar
    cli = ruta_cli()
    assert cli.exists(), f"Falta el ejecutable CLI compilado en {cli}"
    res = subprocess.run([str(cli), str(carpeta), "--hilos", "2", "--k", "200", "--validar"], capture_output=True, text=True)
    assert res.returncode == 0, f"CLI falló:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}"


def test_topk_c_error_tamano_archivo_y_meta_invalido(tmp_path):
    datos = cargar(sintetico.crear(tmp_path / "sint"))
    torch.manual_seed(0)
    modelo = DosTorres.desde_config(datos.feats, sintetico.CFG).eval()
    carpeta = tmp_path / "export_ok"
    exportar(modelo, datos, carpeta)

    # Archivo V.f32 truncado: debe fallar con RuntimeError
    carpeta_trunc = tmp_path / "export_trunc"
    carpeta_trunc.mkdir()
    for f in carpeta.iterdir():
        data = f.read_bytes()
        if f.name == "V.f32":
            data = data[:-4]
        (carpeta_trunc / f.name).write_bytes(data)
    with pytest.raises(RuntimeError):
        topk_desde_carpeta_c(carpeta_trunc, k=10, num_hilos=1)

    # orden_entrada alterado en meta.txt: debe fallar
    carpeta_meta = tmp_path / "export_meta_mal"
    carpeta_meta.mkdir()
    for f in carpeta.iterdir():
        if f.name == "meta.txt":
            txt = f.read_text(encoding="utf-8").replace(
                "media_A,media_B,vacia_A,vacia_B,log1p_n",
                "media_B,media_A,vacia_A,vacia_B,log1p_n",
            )
            (carpeta_meta / f.name).write_text(txt, encoding="utf-8")
        else:
            (carpeta_meta / f.name).write_bytes(f.read_bytes())
    with pytest.raises(RuntimeError):
        topk_desde_carpeta_c(carpeta_meta, k=10, num_hilos=1)


def test_topk_c_bolsa_b_vacia_y_usuario_sin_historial(tmp_path):
    datos = cargar(sintetico.crear(tmp_path / "sint"))
    torch.manual_seed(0)
    modelo = DosTorres.desde_config(datos.feats, sintetico.CFG).eval()
    carpeta = tmp_path / "export_c"
    meta = exportar(modelo, datos, carpeta)
    N, d = meta["N"], meta["d"]

    V = np.fromfile(carpeta / "V.f32", "<f4").reshape(N, d)
    W1 = np.fromfile(carpeta / "W1.f32", "<f4").reshape(meta["h1"], meta["d0"])
    b1 = np.fromfile(carpeta / "b1.f32", "<f4")
    W2 = np.fromfile(carpeta / "W2.f32", "<f4").reshape(d, meta["h1"])
    b2 = np.fromfile(carpeta / "b2.f32", "<f4")

    vacio_i = np.array([], dtype=np.int32)
    vacio_w = np.array([], dtype=np.float32)

    # Bolsa B vacía
    A_idx = np.array([1, 3, 5], dtype=np.int32)
    A_w = np.array([1.0, 2.0, 0.5], dtype=np.float32)
    idx_c, sc_c, u_c = recomendar_desde_carpeta_c(carpeta, A_idx, A_w, vacio_i, vacio_w, A_idx, k=10, num_hilos=2)
    u_ref, s_ref, top_ref = referencia_numpy(V, W1, b1, W2, b2, (A_idx, A_w), (vacio_i, vacio_w), A_idx)
    assert np.isfinite(u_c).all() and np.isfinite(sc_c).all()
    np.testing.assert_allclose(u_c, u_ref, atol=1e-4)
    _asegurar_ranking_equivalente(idx_c, sc_c, top_ref[:10], s_ref[top_ref[:10]], s_ref, atol=1e-4)

    # Usuario sin historial (A y B vacías) con MotorModeloC
    with MotorModeloC(carpeta) as motor:
        idx_0, sc_0, u_0 = motor.recomendar(vacio_i, vacio_w, vacio_i, vacio_w, vacio_i, k=10, num_hilos=2)
    u_ref0, s_ref0, top_ref0 = referencia_numpy(V, W1, b1, W2, b2, (vacio_i, vacio_w), (vacio_i, vacio_w), vacio_i)
    assert np.isfinite(u_0).all() and np.isfinite(sc_0).all()
    np.testing.assert_allclose(u_0, u_ref0, atol=1e-4)
    _asegurar_ranking_equivalente(idx_0, sc_0, top_ref0[:10], s_ref0[top_ref0[:10]], s_ref0, atol=1e-4)


def test_fallback_numpy_con_aviso_si_no_hay_biblioteca(tmp_path):
    rng = np.random.default_rng(99)
    V = _normalizar_filas(rng.standard_normal((100, 16)))
    u = rng.standard_normal(16).astype(np.float32)
    excl = np.array([0, 5, 10], dtype=np.int32)
    inexistente = tmp_path / "no_existe.dll"

    limpiar_cache_biblioteca()
    with warnings.catch_warnings(record=True) as avisos:
        warnings.simplefilter("always")
        idx_fb, sc_fb = buscar_topk_c(V, u, excl, k=15, avisar_fallback=True, ruta_lib=inexistente)
    assert any(issubclass(a.category, UserWarning) for a in avisos), "Debe avisar con UserWarning al caer a NumPy"

    idx_np, sc_np = buscar_topk_numpy(V, u, excl, k=15)
    assert idx_fb.tolist() == idx_np.tolist()
    np.testing.assert_allclose(sc_fb, sc_np, atol=1e-6)


def test_recomendar_usuario_y_mmr_integracion_c(tmp_path):
    datos = cargar(sintetico.crear(tmp_path / "sint"))
    torch.manual_seed(0)
    m = DosTorres.desde_config(datos.feats, sintetico.CFG).eval()
    with torch.no_grad():
        V = m.vectores_items()
    A = (np.array([1, 4, 7], dtype="int32"), np.array([1.0, 2.0, 1.5], dtype="float32"))
    B = (np.array([9], dtype="int32"), np.array([1.0], dtype="float32"))
    excl = np.array([1, 4, 7, 9], dtype="int32")

    top_c, sc_c = recomendar_usuario(m, V, A, B, excl, k=20, usar_c=True, num_hilos=2)
    top_np, sc_np = recomendar_usuario(m, V, A, B, excl, k=20, usar_c=False)

    assert len(top_c) == 20 and not (set(top_c.tolist()) & set(excl.tolist()))
    np.testing.assert_allclose(sc_c, sc_np, atol=1e-4)
    assert top_c.tolist() == top_np.tolist()

    # MMR sobre el top-k obtenido por C coincide con MMR sobre el top-k de NumPy
    eleg_c = mmr(V, top_c, sc_c, k=10, lam=0.7)
    eleg_np = mmr(V, top_np, sc_np, k=10, lam=0.7)
    assert eleg_c.tolist() == eleg_np.tolist()


def test_cli_recomendar_perfil_ejemplo(capsys):
    from pathlib import Path
    from src.recomendar import DIR_MODELO_DEFECTO, main

    if not (DIR_MODELO_DEFECTO / "V.f32").is_file():
        pytest.skip("Falta modelo_exportado/V.f32")

    perfil = Path(__file__).resolve().parents[1] / "ejemplos" / "perfil_arnau.csv"
    main(["--perfil", str(perfil), "--k", "5"])
    salida = capsys.readouterr().out
    assert "Perfil: perfil_arnau.csv" in salida
    assert "Top-200" in salida
    lineas_rec = [l for l in salida.splitlines() if l.strip() and l.strip()[0].isdigit()]
    assert len(lineas_rec) == 5
