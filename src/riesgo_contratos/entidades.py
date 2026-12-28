"""Reporte retrospectivo por entidad: patrones repetidos que no caben en una lista de contratos.

Pregunta: ¿qué entidades prorrogan mucho más de lo esperable para el tipo de contratos que
firman? Solo usa contratos cuyo fin original ya pasó (`corte`), así la etiqueta es observable.

- Observado (O): contratos con días adicionados > 50% de la duración pactada.
- Esperado (E): suma, contrato a contrato, de la tasa de su estrato (tipo x modalidad x tramo
  de duración) en el MISMO año de firma (la tasa deriva entre años).
- Marca "prórroga sistemática" solo si la cota inferior del IC 95% de Poisson exacto de O/E
  supera 2 y hay al menos 30 prórrogas: evita señalar entidades por azar o por tamaño pequeño.

Es un indicio para priorizar revisión, no una conclusión de irregularidad.

Uso:
    python -m riesgo_contratos.entidades
"""

from __future__ import annotations

import logging
import sys
from datetime import date

import polars as pl
from scipy.stats import chi2

from .config import Settings
from .evaluation import ESTRATO
from .storage import write_atomic

logger = logging.getLogger(__name__)

MIN_PRORROGAS = 30
UMBRAL_RAZON = 2.0


def poisson_ic95(observado: pl.Series) -> tuple[pl.Series, pl.Series]:
    """IC 95% exacto (Garwood) para un conteo de Poisson."""
    o = observado.to_numpy()
    lower = pl.Series([chi2.ppf(0.025, 2 * k) / 2 if k > 0 else 0.0 for k in o])
    upper = pl.Series([chi2.ppf(0.975, 2 * (k + 1)) / 2 for k in o])
    return lower, upper


def reporte_entidades(servicio: pl.DataFrame, corte: date) -> pl.DataFrame:
    obs = servicio.filter(pl.col("fecha_fin_original") <= corte).with_columns(
        ((pl.col("dias_adicionados").fill_null(0) / pl.col("duracion_pactada_dias")) > 0.5)
        .fill_null(False).cast(pl.Float64).alias("y")
    ).with_columns(pl.col("y").mean().over("anio_firma", *ESTRATO).alias("esperado"))

    retro = obs.group_by("codigo_entidad").agg(
        contratos_observables=pl.len(),
        prorrogas_observadas=pl.col("y").sum(),
        prorrogas_esperadas=pl.col("esperado").sum(),
    )
    lower, upper = poisson_ic95(retro["prorrogas_observadas"])
    retro = retro.with_columns(
        (pl.col("prorrogas_observadas") / pl.col("prorrogas_esperadas")).alias("razon_o_e"),
        (lower / retro["prorrogas_esperadas"]).alias("razon_o_e_ic_inf"),
        (upper / retro["prorrogas_esperadas"]).alias("razon_o_e_ic_sup"),
    ).with_columns(
        ((pl.col("razon_o_e_ic_inf") > UMBRAL_RAZON)
         & (pl.col("prorrogas_observadas") >= MIN_PRORROGAS)).alias("prorroga_sistematica")
    )

    perfil = servicio.group_by("codigo_entidad").agg(
        pl.col("nombre_entidad").mode().first(),
        pl.col("departamento").mode().first(),
        pl.col("orden").mode().first(),
        contratos=pl.len(),
        valor_fiable_total=pl.col("valor_fiable").sum(),
        pct_directa=(pl.col("modalidad_grupo") == "directa").mean(),
        score_exceso_medio=pl.col("score_exceso").mean(),
        contratos_top1pct_modelo=(pl.col("percentil_exceso") >= 99).sum(),
        contratos_2mas_alertas=(pl.col("score_reglas") >= 2).sum(),
    )
    return perfil.join(retro, on="codigo_entidad", how="left").sort(
        "razon_o_e_ic_inf", descending=True, nulls_last=True
    )


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = Settings()
    path = settings.serving_dir / "contratos.parquet"
    if not path.exists():
        logger.error("No existe %s. Ejecuta primero riesgo_contratos.score", path)
        return 1
    rep = reporte_entidades(pl.read_parquet(path), corte=settings.s1_2026_corte)
    write_atomic(rep, settings.serving_dir / "entidades.parquet")

    out_dir = settings.reports_dir / "entidades"
    out_dir.mkdir(parents=True, exist_ok=True)
    marcadas = rep.filter(pl.col("prorroga_sistematica"))
    marcadas.select(
        "nombre_entidad", "departamento", "orden", "contratos_observables", "prorrogas_observadas",
        pl.col("prorrogas_esperadas").round(1), pl.col("razon_o_e").round(2),
        pl.col("razon_o_e_ic_inf").round(2), pl.col("razon_o_e_ic_sup").round(2),
    ).write_csv(out_dir / "prorroga_sistematica.csv")
    logger.info("Entidades: %d | con prórroga sistemática: %d -> %s", rep.height, marcadas.height,
                out_dir / "prorroga_sistematica.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
