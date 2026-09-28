"""Baseline de reglas: señales de alerta explicables sobre las features point-in-time.

Cada regla es binaria y tiene una explicación legible. La puntuación es el número de reglas que
se activan; así cada contrato priorizado trae sus razones. Un null (dato insuficiente) nunca
activa una regla.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import polars as pl


@dataclass(frozen=True)
class Regla:
    nombre: str
    descripcion: str
    condicion: pl.Expr


REGLAS: tuple[Regla, ...] = (
    Regla(
        "directa_valor_atipico",
        "Contratación sin competencia con valor por encima del p90 de contratos similares",
        pl.col("modalidad_no_competitiva") & pl.col("valor_sobre_p90_pares"),
    ),
    Regla(
        "valor_5x_pares",
        "Valor al menos 5 veces la mediana de contratos similares",
        pl.col("valor_vs_pares_log10") >= math.log10(5),
    ),
    Regla(
        "proveedor_nuevo_valor_alto",
        "Proveedor sin contratos previos en SECOP II que gana un contrato sobre el p90 de sus pares",
        pl.col("proveedor_nuevo") & pl.col("valor_sobre_p90_pares"),
    ),
    Regla(
        "proveedor_dominante",
        "El proveedor ya concentraba más de la mitad del valor contratado por la entidad",
        pl.col("cuota_proveedor_previa") > 0.5,
    ),
    Regla(
        "firma_pre_restriccion_electoral",
        "Firmado en los 30 días previos a una restricción de la Ley de Garantías que le aplica",
        pl.col("firma_pre_restriccion"),
    ),
    Regla(
        "inicio_antes_de_firma",
        "La ejecución figura como iniciada antes de la firma del contrato",
        pl.col("inicio_antes_de_firma"),
    ),
    Regla(
        "valor_no_confiable",
        "Valor inconsistente con la norma o inverosímil (problema de transparencia del registro)",
        pl.col("flag_valor_no_confiable"),
    ),
    Regla(
        "directa_fin_de_anio",
        "Contratación sin competencia firmada en la segunda quincena de diciembre",
        pl.col("modalidad_no_competitiva") & pl.col("firma_fin_de_anio"),
    ),
)


def aplicar_reglas(df: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame | pl.LazyFrame:
    """Agrega una columna booleana `regla_<nombre>`, `score_reglas` y `razones` (lista)."""
    cols = [f"regla_{r.nombre}" for r in REGLAS]
    return df.with_columns(
        [r.condicion.fill_null(False).alias(f"regla_{r.nombre}") for r in REGLAS]
    ).with_columns(
        pl.sum_horizontal([pl.col(c).cast(pl.Int8) for c in cols]).alias("score_reglas"),
        pl.concat_list(
            [pl.when(pl.col(f"regla_{r.nombre}")).then(pl.lit(r.nombre)) for r in REGLAS]
        ).list.drop_nulls().alias("razones"),
    )
