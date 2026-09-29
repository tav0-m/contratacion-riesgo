"""Ingesta del dataset SECOP II - Multas y Sanciones (pequeño: se descarga completo).

Uso:
    python -m riesgo_contratos.ingest_sanciones
"""

from __future__ import annotations

import logging
import sys
from datetime import UTC, datetime

import polars as pl
import requests

from .config import Settings
from .ingest import build_session
from .storage import write_atomic

logger = logging.getLogger(__name__)


def fetch_all(session: requests.Session, settings: Settings) -> list[dict]:
    endpoint = settings.endpoint_for(settings.sanciones_dataset_id)
    rows: list[dict] = []
    offset = 0
    while True:
        params = {"$order": ":id", "$limit": str(settings.page_size), "$offset": str(offset)}
        response = session.get(endpoint, params=params, timeout=settings.request_timeout_s)
        response.raise_for_status()
        page = response.json()
        rows.extend(page)
        if len(page) < settings.page_size:
            return rows
        offset += settings.page_size


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = Settings()
    try:
        rows = fetch_all(build_session(settings), settings)
    except requests.RequestException as exc:
        logger.error("Descarga de sanciones fallida: %s", exc)
        return 1

    columns = sorted({k for r in rows for k in r})
    df = pl.DataFrame(
        [{c: None if r.get(c) is None else str(r[c]) for c in columns} for r in rows],
        schema={c: pl.String for c in columns},
    ).with_columns(pl.lit(datetime.now(UTC)).alias("_ingested_at"))
    write_atomic(df, settings.sanciones_raw_path)
    logger.info("Sanciones -> %s (%d filas)", settings.sanciones_raw_path, df.height)
    return 0


if __name__ == "__main__":
    sys.exit(main())
