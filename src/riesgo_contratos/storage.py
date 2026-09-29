"""Utilidades de almacenamiento sin dependencias pesadas (importables desde la API)."""

from __future__ import annotations

from pathlib import Path

import polars as pl

# Metadatos del modelo; se copian junto a la tabla de consulta para que la API los sirva.
META_FILE = "metadata.json"


def write_atomic(df: pl.DataFrame, path: Path) -> None:
    """Escribe a un temporal y renombra: un lector nunca ve un archivo a medio escribir."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    df.write_parquet(tmp, compression="zstd")
    tmp.replace(path)
