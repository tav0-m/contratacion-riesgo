"""Ingesta de SECOP II - Procesos de Contratación: condiciones ORIGINALES de cada contrato.

Por qué hace falta: el dataset de contratos solo guarda la última versión. Cuando un contrato se
prorroga, SECOP reescribe su valor, su fecha de fin y a menudo su duración. Usarlos como features
filtra el futuro. El proceso conserva el precio base y la duración definidos antes de firmar, y
no cambia con las prórrogas.

Particionado por mes de publicación: data/raw/secop_procesos/anio=YYYY/mes=MM.parquet

Uso:
    python -m riesgo_contratos.ingest_procesos --desde 2022-07 --hasta 2026-11
    python -m riesgo_contratos.ingest_procesos --actualizar
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime

import polars as pl
import requests

from .config import Settings
from .ingest import (
    build_session,
    mes_actual,
    meses_existentes,
    month_range,
    parse_month,
    partition_path,
    ventana_actualizacion,
)
from .storage import write_atomic

logger = logging.getLogger(__name__)

COLUMNS: tuple[str, ...] = (
    "id_del_portafolio",
    "precio_base",
    "duracion",
    "unidad_de_duracion",
    "respuestas_al_procedimiento",
    "proveedores_unicos_con",
    "adjudicado",
    "fecha_de_publicacion_del",
)
DESCARGAS_PARALELAS = 2


def filtro_mes(inicio: date, fin: date) -> str:
    return (
        f"fecha_de_publicacion_del >= '{inicio.isoformat()}T00:00:00' "
        f"AND fecha_de_publicacion_del < '{fin.isoformat()}T00:00:00'"
    )


def descargar_mes(settings: Settings, inicio: date, fin: date) -> tuple[pl.DataFrame, int]:
    """Filas del mes (todo como texto) y el conteo que reporta la API."""
    session = build_session(settings)
    session.headers["Accept"] = "text/csv"
    base = settings.endpoint_for(settings.procesos_dataset_id)
    where = filtro_mes(inicio, fin)
    paginas: list[pl.DataFrame] = []
    while True:
        params = {"$select": ",".join(COLUMNS), "$where": where, "$order": ":id",
                  "$limit": str(settings.page_size),
                  "$offset": str(len(paginas) * settings.page_size)}
        r = session.get(base.replace(".json", ".csv"), params=params,
                        timeout=settings.request_timeout_s)
        r.raise_for_status()
        pagina = pl.read_csv(r.content, schema=dict.fromkeys(COLUMNS, pl.String))
        paginas.append(pagina)
        if pagina.height < settings.page_size:
            break
    session.headers["Accept"] = "application/json"
    conteo = session.get(base, params={"$select": "count(*) AS n", "$where": where},
                         timeout=settings.request_timeout_s)
    conteo.raise_for_status()
    return pl.concat(paginas), int(conteo.json()[0]["n"])


def ingerir(settings: Settings, desde: date, hasta: date, *, force: bool) -> int:
    """Devuelve cuántos meses no cuadraron con el conteo de la API."""
    pendientes = [
        (a, b) for a, b in month_range(desde, hasta)
        if force or not partition_path(settings.procesos_raw_dir, a).exists()
    ]

    def procesar(mes: tuple[date, date]) -> bool:
        t0 = time.perf_counter()
        df, esperado = descargar_mes(settings, *mes)
        path = partition_path(settings.procesos_raw_dir, mes[0])
        write_atomic(df.with_columns(pl.lit(datetime.now(UTC)).alias("_ingested_at")), path)
        cuadra = df.height == esperado
        logger.log(logging.INFO if cuadra else logging.WARNING, "Procesos %s: %d filas (API %d) %.0fs",
                   f"{mes[0]:%Y-%m}", df.height, esperado, time.perf_counter() - t0)
        return cuadra

    with ThreadPoolExecutor(DESCARGAS_PARALELAS) as pool:
        return sum(not ok for ok in pool.map(procesar, pendientes))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingesta SECOP II - Procesos")
    parser.add_argument("--desde", type=parse_month, help="YYYY-MM")
    parser.add_argument("--hasta", type=parse_month, help="YYYY-MM")
    parser.add_argument("--actualizar", action="store_true",
                        help="Meses faltantes + refresco de los últimos cerrados")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = Settings()
    try:
        if args.actualizar:
            desde, hasta = ventana_actualizacion(
                meses_existentes(settings.procesos_raw_dir), mes_actual()
            )
            force = True
        elif args.desde and args.hasta:
            desde, hasta, force = args.desde, args.hasta, args.force
        else:
            parser.error("usa --actualizar, o bien --desde y --hasta")
        malos = ingerir(settings, desde, hasta, force=force)
    except (requests.RequestException, ValueError) as exc:
        logger.error("Ingesta de procesos fallida: %s", exc)
        return 1
    return 2 if malos else 0


if __name__ == "__main__":
    sys.exit(main())
