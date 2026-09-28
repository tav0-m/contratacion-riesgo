"""Constructores de datos sintéticos compartidos por los tests."""

from datetime import UTC, datetime

import polars as pl

from riesgo_contratos.clean import transform
from riesgo_contratos.ingest import COLUMNS


def raw_row(**overrides: str | None) -> dict[str, str | None]:
    base: dict[str, str | None] = {c: None for c in COLUMNS}
    base.update(
        id_contrato="CO1.PCCNTR.1",
        fecha_de_firma="2024-06-27T00:00:00.000",
        fecha_de_inicio_del_contrato="2024-07-02T00:00:00.000",
        fecha_de_fin_del_contrato="2024-09-01T00:00:00.000",
        duraci_n_del_contrato="2 Mes(es)",
        modalidad_de_contratacion="Contratación directa",
        estado_contrato="Cerrado",
        tipodocproveedor="Cédula de Ciudadanía",
        codigo_de_categoria_principal="V1.80111620",
        valor_del_contrato="5000000.000000",
        dias_adicionados="0",
        es_pyme="No",
    )
    base.update(overrides)
    return base


def run(rows: list[dict]) -> pl.DataFrame:
    raw = pl.DataFrame(rows, schema={c: pl.String for c in COLUMNS}).with_columns(
        pl.lit(datetime(2026, 1, 1, tzinfo=UTC)).alias("_ingested_at")
    )
    return transform(raw.lazy()).collect()
