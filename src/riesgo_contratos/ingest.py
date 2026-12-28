"""Ingesta de contratos SECOP II (API Socrata de datos.gov.co) a Parquet crudo.

Capa "raw": los valores se guardan como texto, tal como los entrega la API. El tipado y la
limpieza ocurren en una etapa posterior, para poder reprocesar sin volver a descargar.

Particionado: data/raw/secop_contratos/anio=YYYY/mes=MM.parquet (por fecha de firma).

Los registros sin fecha de firma (~426 mil al 28-sep-2026) quedan fuera a propósito: verificado
contra la API, todos están en estado Borrador, Cancelado, "enviado Proveedor", "En aprobación" o
"Aprobado" (2 casos), es decir, contratos que nunca se firmaron ni ejecutaron.

Meses abiertos: el mes en curso (hora de Bogotá) no se descarga por defecto. Quedaría incompleto
y, como los meses existentes se omiten, nunca se completaría. Además SECOP registra contratos con
retraso, por eso la actualización automática re-descarga una ventana de meses cerrados recientes.

Uso:
    python -m riesgo_contratos.ingest --desde 2025-01 --hasta 2025-03
    python -m riesgo_contratos.ingest --actualizar            # meses faltantes + refresco de 3
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Iterator
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Protocol
from zoneinfo import ZoneInfo

import polars as pl
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .config import Settings
from .storage import write_atomic

logger = logging.getLogger(__name__)

ZONA_COLOMBIA = ZoneInfo("America/Bogota")
# Meses cerrados que se re-descargan en cada actualización (registro tardío en SECOP).
MESES_REFRESCO = 3

# Subconjunto explícito de columnas. Se excluyen a propósito datos sensibles que no aportan
# al problema: cuentas bancarias, documentos de supervisores/ordenadores y del representante legal.
COLUMNS: tuple[str, ...] = (
    "id_contrato",
    "proceso_de_compra",
    "referencia_del_contrato",
    "nombre_entidad",
    "nit_entidad",
    "codigo_entidad",
    "departamento",
    "ciudad",
    "orden",
    "sector",
    "rama",
    "entidad_centralizada",
    "estado_contrato",
    "codigo_de_categoria_principal",
    "descripcion_del_proceso",
    "objeto_del_contrato",
    "tipo_de_contrato",
    "modalidad_de_contratacion",
    "justificacion_modalidad_de",
    "fecha_de_firma",
    "fecha_de_inicio_del_contrato",
    "fecha_de_fin_del_contrato",
    "duraci_n_del_contrato",
    "dias_adicionados",
    "el_contrato_puede_ser_prorrogado",
    "tipodocproveedor",
    "documento_proveedor",
    "codigo_proveedor",
    "proveedor_adjudicado",
    "es_grupo",
    "es_pyme",
    "habilita_pago_adelantado",
    "origen_de_los_recursos",
    "destino_gasto",
    "valor_del_contrato",
    "valor_de_pago_adelantado",
    "valor_facturado",
    "valor_pagado",
    "valor_pendiente_de_pago",
    "espostconflicto",
    "ultima_actualizacion",
)


class HttpSession(Protocol):
    def get(self, url: str, *, params: dict[str, str], timeout: float) -> Any: ...


def build_session(settings: Settings) -> requests.Session:
    retry = Retry(
        total=settings.max_retries,
        backoff_factor=2,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
    )
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers["Accept"] = "application/json"
    if settings.app_token:
        session.headers["X-App-Token"] = settings.app_token
    return session


def parse_month(value: str) -> date:
    try:
        year, month = value.split("-")
        return date(int(year), int(month), 1)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Mes inválido '{value}', se espera YYYY-MM") from exc


def next_month(d: date) -> date:
    return date(d.year + d.month // 12, d.month % 12 + 1, 1)


def restar_meses(d: date, n: int) -> date:
    total = d.year * 12 + (d.month - 1) - n
    return date(total // 12, total % 12 + 1, 1)


def mes_actual(ahora: datetime | None = None) -> date:
    """Primer día del mes en curso según la hora de Colombia."""
    ahora = ahora or datetime.now(ZONA_COLOMBIA)
    return ahora.astimezone(ZONA_COLOMBIA).date().replace(day=1)


def meses_existentes(raw_dir: Path) -> list[date]:
    meses = []
    for path in raw_dir.glob("anio=*/mes=*.parquet"):
        anio = int(path.parent.name.split("=")[1])
        mes = int(path.stem.split("=")[1])
        meses.append(date(anio, mes, 1))
    return sorted(meses)


def ventana_actualizacion(
    existentes: list[date], actual: date, refresco: int = MESES_REFRESCO
) -> tuple[date, date]:
    """(desde, hasta): meses faltantes desde la última partición + los últimos `refresco` cerrados.

    Exige una carga inicial previa: sin particiones no se sabe desde dónde empezar.
    """
    if not existentes:
        raise ValueError("No hay particiones: haz primero la carga inicial con --desde/--hasta")
    if refresco < 1:
        raise ValueError("refresco debe ser >= 1")
    hasta = restar_meses(actual, 1)
    desde = min(next_month(max(existentes)), restar_meses(hasta, refresco - 1))
    return desde, hasta


def month_range(start: date, end: date) -> Iterator[tuple[date, date]]:
    """Genera (inicio, inicio_del_mes_siguiente) para cada mes entre start y end, inclusive."""
    if start > end:
        raise ValueError(f"'desde' ({start:%Y-%m}) es posterior a 'hasta' ({end:%Y-%m})")
    current = start.replace(day=1)
    while current <= end:
        following = next_month(current)
        yield current, following
        current = following


def month_filter(month_start: date, month_end: date) -> str:
    return (
        f"fecha_de_firma >= '{month_start.isoformat()}T00:00:00' "
        f"AND fecha_de_firma < '{month_end.isoformat()}T00:00:00'"
    )


def fetch_month(
    session: HttpSession, settings: Settings, month_start: date, month_end: date
) -> list[dict[str, str | None]]:
    """Descarga todas las filas de un mes paginando por offset con orden estable (:id)."""
    rows: list[dict[str, str | None]] = []
    offset = 0
    while True:
        params = {
            "$select": ",".join(COLUMNS),
            "$where": month_filter(month_start, month_end),
            "$order": ":id",
            "$limit": str(settings.page_size),
            "$offset": str(offset),
        }
        response = session.get(settings.endpoint, params=params, timeout=settings.request_timeout_s)
        response.raise_for_status()
        page = response.json()
        rows.extend(normalize_row(r) for r in page)
        logger.debug("%s offset=%d filas=%d", f"{month_start:%Y-%m}", offset, len(page))
        if len(page) < settings.page_size:
            return rows
        offset += settings.page_size


def normalize_row(row: dict[str, Any]) -> dict[str, str | None]:
    """Garantiza todas las columnas y todo como texto (la capa raw no tipa)."""
    return {c: None if row.get(c) is None else str(row[c]) for c in COLUMNS}


def count_month(session: HttpSession, settings: Settings, month_start: date, month_end: date) -> int:
    params = {"$select": "count(*) AS n", "$where": month_filter(month_start, month_end)}
    response = session.get(settings.endpoint, params=params, timeout=settings.request_timeout_s)
    response.raise_for_status()
    return int(response.json()[0]["n"])


def to_frame(rows: list[dict[str, str | None]], ingested_at: datetime) -> pl.DataFrame:
    schema = {c: pl.String for c in COLUMNS}
    return pl.DataFrame(rows, schema=schema).with_columns(
        pl.lit(ingested_at).alias("_ingested_at")
    )


def partition_path(raw_dir: Path, month_start: date) -> Path:
    return raw_dir / f"anio={month_start.year}" / f"mes={month_start.month:02d}.parquet"


def ingest(settings: Settings, start: date, end: date, *, force: bool = False) -> int:
    """Descarga los meses pedidos. Devuelve el número de meses cuyo conteo no cuadró con la API."""
    session = build_session(settings)
    mismatches = 0
    for month_start, month_end in month_range(start, end):
        label = f"{month_start:%Y-%m}"
        path = partition_path(settings.raw_dir, month_start)
        if path.exists() and not force:
            logger.info("%s ya existe, se omite (usa --force para re-descargar)", label)
            continue

        rows = fetch_month(session, settings, month_start, month_end)
        expected = count_month(session, settings, month_start, month_end)
        df = to_frame(rows, datetime.now(UTC))
        write_atomic(df, path)

        if df.height != expected:
            mismatches += 1
            logger.warning(
                "%s descargadas=%d esperadas=%d (la fuente pudo actualizarse durante la descarga)",
                label, df.height, expected,
            )
        logger.info("%s -> %s (%d filas)", label, path, df.height)
    return mismatches


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingesta SECOP II -> Parquet crudo")
    parser.add_argument("--desde", type=parse_month, help="YYYY-MM")
    parser.add_argument("--hasta", type=parse_month, help="YYYY-MM")
    parser.add_argument("--actualizar", action="store_true",
                        help=f"Meses faltantes + re-descarga de los últimos {MESES_REFRESCO} cerrados")
    parser.add_argument("--force", action="store_true", help="Re-descargar meses existentes")
    parser.add_argument("--permitir-mes-abierto", action="store_true",
                        help="Permite descargar el mes en curso (quedará incompleto)")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    if args.actualizar == bool(args.desde or args.hasta) or (
        not args.actualizar and not (args.desde and args.hasta)
    ):
        parser.error("usa --actualizar, o bien --desde y --hasta")

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    settings = Settings()
    actual = mes_actual()
    try:
        if args.actualizar:
            desde, hasta = ventana_actualizacion(meses_existentes(settings.raw_dir), actual)
            force = True  # la ventana de refresco se re-descarga siempre
            logger.info("Actualización: %s a %s", f"{desde:%Y-%m}", f"{hasta:%Y-%m}")
        else:
            desde, hasta, force = args.desde, args.hasta, args.force
            if hasta >= actual and not args.permitir_mes_abierto:
                logger.error("'hasta' (%s) incluye el mes en curso; quedaría incompleto. "
                             "Usa --permitir-mes-abierto si es intencional.", f"{hasta:%Y-%m}")
                return 1
        mismatches = ingest(settings, desde, hasta, force=force)
    except (requests.RequestException, ValueError) as exc:
        logger.error("Ingesta fallida: %s", exc)
        return 1
    return 2 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
