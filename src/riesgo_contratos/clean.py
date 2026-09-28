"""Capa staging: raw (texto) -> tipado, normalizado, deduplicado y con banderas de calidad.

Principio: no se borran filas problemáticas, se marcan (flag_*). Qué hacer con ellas es una
decisión de modelado que se toma más adelante y de forma explícita.

Uso:
    python -m riesgo_contratos.clean
"""

from __future__ import annotations

import logging
import sys

import polars as pl

from .config import Settings
from .ingest import write_atomic

logger = logging.getLogger(__name__)

DATE_FMT = "%Y-%m-%dT%H:%M:%S%.3f"

DATE_COLUMNS = {
    "fecha_de_firma": "fecha_firma",
    "fecha_de_inicio_del_contrato": "fecha_inicio",
    "fecha_de_fin_del_contrato": "fecha_fin",
    "ultima_actualizacion": "ultima_actualizacion",
}

MONEY_COLUMNS = {
    "valor_del_contrato": "valor_contrato",
    "valor_de_pago_adelantado": "valor_pago_adelantado",
    "valor_facturado": "valor_facturado",
    "valor_pagado": "valor_pagado",
    "valor_pendiente_de_pago": "valor_pendiente_pago",
}

BOOL_COLUMNS = {
    "es_grupo": "es_grupo",
    "es_pyme": "es_pyme",
    "habilita_pago_adelantado": "habilita_pago_adelantado",
    "el_contrato_puede_ser_prorrogado": "prorrogable",
    "espostconflicto": "es_postconflicto",
}

CATEGORY_COLUMNS = {
    "departamento": "departamento",
    "ciudad": "ciudad",
    "orden": "orden",
    "sector": "sector",
    "rama": "rama",
    "entidad_centralizada": "entidad_centralizada",
    "estado_contrato": "estado_contrato",
    "tipo_de_contrato": "tipo_contrato",
    "modalidad_de_contratacion": "modalidad",
    "justificacion_modalidad_de": "justificacion_modalidad",
    "tipodocproveedor": "tipo_doc_proveedor",
    "origen_de_los_recursos": "origen_recursos",
    "destino_gasto": "destino_gasto",
}

PASSTHROUGH_COLUMNS = {
    "id_contrato": "id_contrato",
    "proceso_de_compra": "id_proceso",
    "referencia_del_contrato": "referencia_contrato",
    "nombre_entidad": "nombre_entidad",
    "nit_entidad": "nit_entidad",
    "codigo_entidad": "codigo_entidad",
    "codigo_de_categoria_principal": "codigo_unspsc",
    "descripcion_del_proceso": "descripcion_proceso",
    "objeto_del_contrato": "objeto_contrato",
    "documento_proveedor": "documento_proveedor",
    "codigo_proveedor": "codigo_proveedor",
    "proveedor_adjudicado": "nombre_proveedor",
}

# Unidades de SECOP -> días. Mes y año como promedio calendario.
DURATION_UNIT_DAYS = {
    "Dia(s)": 1.0,
    "Semana(s)": 7.0,
    "Mes(es)": 30.4375,
    "Año(s)": 365.25,
    "Hora(s)": 1.0 / 24.0,
}

PERSONA_NATURAL_DOCS = (
    "Cédula de Ciudadanía",
    "Cédula de Extranjería",
    "Pasaporte",
    "Tarjeta de Identidad",
    "Registro Civil",
    "Permiso por Protección Temporal",
    "Permiso especial de permanencia",
)

# Orden importa: la primera coincidencia gana ("... (con ofertas)" antes que el genérico).
MODALIDAD_GRUPOS: tuple[tuple[str, str], ...] = (
    ("directa (con ofertas)", "directa_con_ofertas"),
    ("contratacion directa", "directa"),
    ("regimen especial (con ofertas)", "regimen_especial_con_ofertas"),
    ("regimen especial", "regimen_especial"),
    ("minima cuantia", "minima_cuantia"),
    ("seleccion abreviada", "seleccion_abreviada"),
    ("concurso de meritos", "concurso_meritos"),
    ("licitacion", "licitacion"),
    ("enajenacion", "enajenacion"),
)
# Modalidades donde, por diseño, no compiten varios oferentes.
MODALIDADES_NO_COMPETITIVAS = ("directa", "regimen_especial")

# Salario mínimo mensual legal vigente (COP) por año, para topes normativos.
SMMLV: dict[int, float] = {2023: 1_160_000.0, 2024: 1_300_000.0, 2025: 1_423_500.0}
# Mínima cuantía = hasta el 10% de la menor cuantía, cuyo máximo es 1.000 SMMLV -> 100 SMMLV.
MINIMA_CUANTIA_TOPE_SMMLV = 100.0
# Por encima de 10 billones COP un único contrato es inverosímil (~2% del presupuesto nacional).
VALOR_INVEROSIMIL_COP = 1e13


def fold(expr: pl.Expr) -> pl.Expr:
    """Minúsculas, sin tildes y sin espacios sobrantes: clave de comparación robusta."""
    return (
        expr.str.strip_chars()
        .str.to_lowercase()
        .str.replace_many(["á", "é", "í", "ó", "ú", "ü", "ñ"], ["a", "e", "i", "o", "u", "u", "n"])
        .str.replace_all(r"\s+", " ")
    )


def modalidad_grupo(expr: pl.Expr) -> pl.Expr:
    folded = fold(expr)
    (needle, group), *rest = MODALIDAD_GRUPOS
    out = pl.when(folded.str.contains(needle, literal=True)).then(pl.lit(group))
    for needle, group in rest:
        out = out.when(folded.str.contains(needle, literal=True)).then(pl.lit(group))
    return out.otherwise(pl.lit("otra"))


def duration_days(expr: pl.Expr) -> pl.Expr:
    parts = expr.str.strip_chars().str.extract_groups(r"^(\d+(?:[.,]\d+)?)\s*(.+)$")
    amount = parts.struct.field("1").str.replace(",", ".").cast(pl.Float64, strict=False)
    factor = parts.struct.field("2").replace_strict(
        DURATION_UNIT_DAYS, default=None, return_dtype=pl.Float64
    )
    return amount * factor


def si_no(expr: pl.Expr) -> pl.Expr:
    folded = fold(expr)
    return pl.when(folded == "si").then(True).when(folded == "no").then(False).otherwise(None)


def transform(raw: pl.LazyFrame) -> pl.LazyFrame:
    typed = raw.select(
        *[pl.col(src).alias(dst) for src, dst in PASSTHROUGH_COLUMNS.items()],
        *[pl.col(src).str.strip_chars().alias(dst) for src, dst in CATEGORY_COLUMNS.items()],
        *[
            pl.col(src).str.to_datetime(DATE_FMT, strict=False).dt.date().alias(dst)
            for src, dst in DATE_COLUMNS.items()
        ],
        *[pl.col(src).cast(pl.Float64, strict=False).alias(dst) for src, dst in MONEY_COLUMNS.items()],
        *[si_no(pl.col(src)).alias(dst) for src, dst in BOOL_COLUMNS.items()],
        pl.col("dias_adicionados").cast(pl.Float64, strict=False).cast(pl.Int64, strict=False),
        pl.col("duraci_n_del_contrato").alias("duracion_texto"),
        pl.col("_ingested_at"),
    )

    enriched = typed.with_columns(
        # Estado con mayúsculas inconsistentes en la fuente ("terminado" vs "Cerrado").
        fold(pl.col("estado_contrato")).alias("estado_contrato"),
        modalidad_grupo(pl.col("modalidad")).alias("modalidad_grupo"),
        duration_days(pl.col("duracion_texto")).alias("duracion_pactada_dias"),
        (pl.col("fecha_fin") - pl.col("fecha_inicio")).dt.total_days().alias("duracion_calendario_dias"),
        (pl.col("fecha_inicio") - pl.col("fecha_firma")).dt.total_days().alias("dias_firma_a_inicio"),
        pl.col("codigo_unspsc").str.extract(r"(\d{2})", 1).alias("unspsc_segmento"),
        pl.col("codigo_unspsc").str.extract(r"(\d{4})", 1).alias("unspsc_familia"),
        pl.col("tipo_doc_proveedor").is_in(PERSONA_NATURAL_DOCS).alias("proveedor_persona_natural"),
        pl.col("fecha_firma").dt.year().alias("anio_firma"),
        pl.col("fecha_firma").dt.month().alias("mes_firma"),
    ).with_columns(
        (
            pl.col("valor_contrato")
            / pl.col("anio_firma").replace_strict(SMMLV, default=None, return_dtype=pl.Float64)
        ).alias("valor_smmlv"),
    ).with_columns(
        pl.col("modalidad_grupo").is_in(MODALIDADES_NO_COMPETITIVAS).alias("modalidad_no_competitiva"),
        (pl.col("valor_contrato").is_null() | (pl.col("valor_contrato") <= 0)).alias(
            "flag_valor_no_positivo"
        ),
        (pl.col("fecha_fin") < pl.col("fecha_inicio")).fill_null(False).alias("flag_fin_antes_inicio"),
        pl.col("fecha_inicio").is_null().alias("flag_sin_fecha_inicio"),
        pl.col("duracion_pactada_dias").is_null().alias("flag_duracion_no_parseable"),
        (
            (pl.col("modalidad_grupo") == "minima_cuantia")
            & (pl.col("valor_smmlv") > MINIMA_CUANTIA_TOPE_SMMLV)
        ).fill_null(False).alias("flag_minima_cuantia_sobre_tope"),
        (pl.col("valor_contrato") > VALOR_INVEROSIMIL_COP).fill_null(False).alias(
            "flag_valor_inverosimil"
        ),
    ).with_columns(
        # Resumen: excluir de agregados monetarios (sumas, promedios) mientras no se corrija.
        (pl.col("flag_minima_cuantia_sobre_tope") | pl.col("flag_valor_inverosimil")).alias(
            "flag_valor_no_confiable"
        ),
    )

    # Duplicados de id_contrato: se conserva la versión más reciente; desempate determinista.
    return enriched.sort(
        ["id_contrato", "ultima_actualizacion", "valor_contrato", "_ingested_at"],
        descending=[False, True, True, True],
        nulls_last=True,
    ).unique(subset="id_contrato", keep="first", maintain_order=True)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = Settings()
    files = sorted(settings.raw_dir.glob("anio=*/mes=*.parquet"))
    if not files:
        logger.error("No hay datos crudos en %s. Ejecuta primero la ingesta.", settings.raw_dir)
        return 1

    raw = pl.scan_parquet(files, hive_partitioning=False)
    n_raw = raw.select(pl.len()).collect().item()
    staged = transform(raw).collect(engine="streaming")
    write_atomic(staged, settings.staging_path)
    logger.info(
        "Staging -> %s | raw=%d staging=%d duplicados_eliminados=%d",
        settings.staging_path, n_raw, staged.height, n_raw - staged.height,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
