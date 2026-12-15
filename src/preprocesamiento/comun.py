"""Rutas y utilidades compartidas por las etapas de preprocesamiento."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
DATA = RAIZ / "data"
CRUDOS_ML = DATA / "ml-32m"
CRUDOS_TMDB = DATA / "the_movies_dataset_kaggle"
PROCESADOS = DATA / "processed"
INFORMES = RAIZ / "reports"


def marcar(tarea: str, hecho: int, total: int, texto: str = "") -> None:
    """Gancho de progreso no-op mantenido por compatibilidad con el pipeline."""
    return None


def leer_ratings() -> pd.DataFrame:
    """ratings.csv con tipos compactos (~400 MB en RAM en lugar de ~1 GB)."""
    return pd.read_csv(
        CRUDOS_ML / "ratings.csv",
        engine="pyarrow",
        dtype={"userId": "int32", "movieId": "int32", "rating": "float32", "timestamp": "int64"},
    )
