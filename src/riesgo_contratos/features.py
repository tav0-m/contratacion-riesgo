"""Señales de riesgo por contrato, calculadas "point-in-time".

Regla anti-fuga: cada feature usa solo información disponible en la fecha de firma del contrato.
- Features históricas (entidad, proveedor, par entidad-proveedor): acumulados de contratos
  firmados ESTRICTAMENTE antes de la fecha de firma (el mismo día no cuenta).
- Estadísticas de pares (mediana y p90 del valor por categoría UNSPSC x modalidad): se ajustan
  solo con contratos hasta `train_end` y se aplican a todo el periodo.
- No se usan columnas posteriores a la firma (estado, valor pagado, días adicionados...).
- Valor y duración salen del PROCESO (precio base y duración previos a la firma), no del contrato:
  SECOP reescribe los del contrato cuando se prorroga (79% cambia de valor y 49% de duración).
  Si un contrato no cruza con su proceso quedan nulos; usar el valor del contrato filtraría.
- El historial cuenta los últimos 365 días. Un acumulado sin límite crece siempre y deriva.

Uso:
    python -m riesgo_contratos.features
"""

from __future__ import annotations

import logging
import sys
from datetime import date

import polars as pl

from .clean import fold
from .config import Settings
from .normativa import (
    MINIMA_CUANTIA_TOPE_MAX_SMMLV,
    RESTRICCIONES_ELECTORALES,
    SMMLV,
    VALOR_INVEROSIMIL_COP,
)
from .storage import write_atomic

logger = logging.getLogger(__name__)

PEER_KEYS = ("unspsc_familia", "modalidad_grupo")
MIN_PEERS = 30  # grupos más pequeños caen al nivel "solo modalidad"
MIN_HISTORIA_ENTIDAD = 20  # contratos previos mínimos para calcular tasas/cuotas de la entidad
DIAS_PRE_RESTRICCION = 30
VENTANA_DIAS = 365
# Más allá, la distancia a una elección solo mide el paso del tiempo.
MAX_DIAS_A_RESTRICCION = 90
MIN_COBERTURA_PROCESOS = 0.9

UNIDAD_PROCESO_DIAS = {"hora": 1 / 24, "dia": 1.0, "semana": 7.0, "mes": 30.4375, "ano": 365.25}

# Columnas de staging que se usan; los textos largos (objeto, descripción) quedan fuera.
COLUMNAS_STAGING = (
    "id_contrato", "id_proceso", "nombre_entidad", "nit_entidad", "codigo_entidad",
    "documento_proveedor", "nombre_proveedor", "departamento", "orden", "sector", "tipo_contrato",
    "fecha_firma", "fecha_inicio", "valor_contrato", "es_grupo", "es_pyme",
    "habilita_pago_adelantado", "dias_adicionados", "modalidad_grupo", "dias_firma_a_inicio",
    "unspsc_segmento", "unspsc_familia", "proveedor_persona_natural", "es_interadministrativo",
    "entidad_territorial", "anio_firma", "mes_firma", "modalidad_no_competitiva",
)


def valid_provider(expr: pl.Expr) -> pl.Expr:
    """Documento de proveedor utilizable como identificador; 'No Definido' y similares -> null."""
    return pl.when(expr.str.contains(r"^\d{5,}$")).then(expr).otherwise(None)


def condiciones_originales(procesos: pl.LazyFrame) -> pl.LazyFrame:
    """Una fila por proceso con el precio, la duración y la competencia previos a la firma."""
    num = lambda c: pl.col(c).cast(pl.Float64, strict=False)
    unidad = fold(pl.col("unidad_de_duracion")).str.extract(r"^([a-z]+)", 1)
    return (
        procesos.sort("adjudicado", "fecha_de_publicacion_del", descending=True, nulls_last=True)
        .unique("id_del_portafolio", keep="first", maintain_order=True)
        .select(
            pl.col("id_del_portafolio").alias("id_proceso"),
            num("precio_base").alias("valor_original"),
            (num("duracion") * unidad.replace_strict(
                UNIDAD_PROCESO_DIAS, default=None, return_dtype=pl.Float64))
            .alias("duracion_original_dias"),
            num("respuestas_al_procedimiento").alias("n_ofertas"),
            num("proveedores_unicos_con").alias("n_proponentes"),
        )
    )


def prior_window(
    lf: pl.LazyFrame, keys: list[str], aggs: dict[str, pl.Expr], prefix: str,
    date_col: str = "fecha_firma", dias: int = VENTANA_DIAS,
) -> pl.LazyFrame:
    """Sumas por grupo en los `dias` anteriores a cada fecha, sin contar el mismo día.

    Devuelve una fila por (keys, fecha) con columnas `{prefix}{nombre}` para unir de vuelta.
    """
    daily = (
        lf.drop_nulls(keys)
        .group_by([*keys, date_col])
        .agg(**aggs)
        .sort([*keys, date_col])
    )
    acum = daily.with_columns([pl.col(c).cum_sum().over(keys).alias(f"_a_{c}") for c in aggs])
    # Lo acumulado hasta el día anterior al inicio de la ventana se resta.
    antes = acum.select(*keys, pl.col(date_col).alias("_f"), *[f"_a_{c}" for c in aggs]).sort("_f")
    return (
        acum.with_columns(pl.col(date_col).dt.offset_by(f"-{dias + 1}d").alias("_corte"))
        .sort("_corte")
        .join_asof(antes, left_on="_corte", right_on="_f", by=keys, suffix="_antes",
                   check_sortedness=False)
        .select(
            *keys,
            date_col,
            *[(pl.col(f"_a_{c}") - pl.col(c) - pl.col(f"_a_{c}_antes").fill_null(0))
              .alias(f"{prefix}{c}") for c in aggs],
        )
    )


def fit_peer_stats(train: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Mediana y p90 de log10(valor) por pares, ajustados solo con datos de entrenamiento."""
    base = train.filter(
        ~pl.col("flag_valor_no_confiable") & (pl.col("valor_original") > 0)
    ).with_columns(pl.col("valor_original").log10().alias("log_valor"))

    def stats(keys: list[str]) -> pl.DataFrame:
        return base.group_by(keys).agg(
            peer_n=pl.len(),
            peer_mediana=pl.col("log_valor").median(),
            peer_p90=pl.col("log_valor").quantile(0.9),
        )

    by_group = stats(list(PEER_KEYS)).filter(pl.col("peer_n") >= MIN_PEERS).drop_nulls(PEER_KEYS)
    by_modalidad = stats(["modalidad_grupo"])
    return by_group, by_modalidad


def dias_a_restriccion(fecha: pl.Expr, territorial: pl.Expr, directa: pl.Expr) -> pl.Expr:
    """Días hasta la próxima restricción electoral aplicable; null si falta más de 90 días."""
    candidates = []
    for r in RESTRICCIONES_ELECTORALES:
        aplica = territorial if r.solo_territoriales else directa
        dias = (pl.lit(r.inicio) - fecha).dt.total_days()
        candidates.append(pl.when(aplica & (dias > 0)).then(dias))
    proxima = pl.min_horizontal(candidates)
    return pl.when(proxima <= MAX_DIAS_A_RESTRICCION).then(proxima)


def nit9(expr: pl.Expr) -> pl.Expr:
    """NIT sin dígito de verificación ni separadores, para cruzar proveedores con entidades."""
    return expr.str.replace_all(r"\D", "").str.slice(0, 9)


def proveedor_tipo(nits_entidades: pl.Series) -> pl.Expr:
    """persona_natural | entidad_publica | consorcio_ut | persona_juridica.

    Entidad pública: su NIT aparece como entidad compradora en SECOP II, o el contrato es un
    convenio interadministrativo (la contraparte es pública por definición).
    """
    nombre = pl.col("nombre_proveedor").str.to_lowercase()
    return (
        pl.when(pl.col("proveedor_persona_natural")).then(pl.lit("persona_natural"))
        .when(
            nit9(pl.col("documento_proveedor")).is_in(nits_entidades.implode())
            | pl.col("es_interadministrativo")
        ).then(pl.lit("entidad_publica"))
        .when(nombre.str.contains(r"consorcio|uni[oó]n\s+temporal")).then(pl.lit("consorcio_ut"))
        .otherwise(pl.lit("persona_juridica"))
    )


def con_condiciones_originales(staging: pl.DataFrame, procesos: pl.LazyFrame) -> pl.DataFrame:
    """Sustituye valor, duración y topes por los previos a la firma.

    `valor_contrato` (el registrado hoy) se conserva solo para mostrarlo; ninguna feature lo usa.
    """
    smmlv = pl.col("anio_firma").replace_strict(SMMLV, default=None, return_dtype=pl.Float64)
    valor = pl.col("valor_original")
    return (
        staging.lazy().select(COLUMNAS_STAGING)
        .join(condiciones_originales(procesos), on="id_proceso", how="left")
        .with_columns(
            # Un proceso puede dar varios contratos y su precio base es el total: se reparte entre
            # ellos. Sin esto, dominaban el top del ranking con valores 10 veces mayores al real.
            pl.when(valor > 0).then(valor / pl.len().over("id_proceso")).alias("valor_original"),
            pl.when(pl.col("duracion_original_dias") > 0).then(pl.col("duracion_original_dias"))
            .alias("duracion_pactada_dias"),
        )
        .with_columns(
            (
                ((pl.col("modalidad_grupo") == "minima_cuantia")
                 & (valor / smmlv > MINIMA_CUANTIA_TOPE_MAX_SMMLV))
                | (valor > VALOR_INVEROSIMIL_COP)
            ).fill_null(False).alias("flag_valor_no_confiable"),
            (pl.col("fecha_inicio")
             + pl.duration(days=pl.col("duracion_pactada_dias").clip(upper_bound=36_500).ceil()))
            .alias("fecha_fin_original"),
        )
        .drop("duracion_original_dias")
        .collect()
    )


def build_features(
    staging: pl.DataFrame, procesos: pl.LazyFrame, warmup_end: date, train_end: date
) -> pl.DataFrame:
    nits_entidades = staging.select(nit9(pl.col("nit_entidad")).unique()).to_series()
    df = con_condiciones_originales(staging, procesos).with_columns(
        valid_provider(pl.col("documento_proveedor")).alias("proveedor_id"),
        pl.when(~pl.col("flag_valor_no_confiable") & (pl.col("valor_original") > 0))
        .then(pl.col("valor_original"))
        .alias("valor_fiable"),
        proveedor_tipo(nits_entidades).alias("proveedor_tipo"),
    ).with_columns(
        pl.col("valor_fiable").log10().alias("log_valor"),
        # Otros contratos idénticos (entidad, proveedor, valor, día). Se conocen al cierre del
        # día de firma, así que no es información futura.
        (pl.len().over("codigo_entidad", "proveedor_id", "valor_original", "fecha_firma") - 1)
        .alias("n_gemelos"),
    ).with_columns(
        pl.when(pl.col("proveedor_id").is_null() | pl.col("valor_original").is_null()).then(0).otherwise(pl.col("n_gemelos"))
        .alias("n_gemelos")
    )
    lf = df.lazy()

    entidad = prior_window(
        lf, ["codigo_entidad"],
        {"n": pl.len(), "n_directa": pl.col("modalidad_no_competitiva").sum(),
         "valor": pl.col("valor_fiable").fill_null(0).sum()},
        prefix="ent_prev_",
    )
    par = prior_window(
        lf, ["codigo_entidad", "proveedor_id"],
        {"n": pl.len(), "valor": pl.col("valor_fiable").fill_null(0).sum()},
        prefix="par_prev_",
    )
    proveedor = prior_window(lf, ["proveedor_id"], {"n": pl.len()}, prefix="prov_prev_")

    by_group, by_modalidad = fit_peer_stats(df.filter(pl.col("fecha_firma") <= train_end))

    out = (
        lf.join(entidad, on=["codigo_entidad", "fecha_firma"], how="left")
        .join(par, on=["codigo_entidad", "proveedor_id", "fecha_firma"], how="left")
        .join(proveedor, on=["proveedor_id", "fecha_firma"], how="left")
        .join(by_group.lazy(), on=list(PEER_KEYS), how="left")
        .join(by_modalidad.lazy(), on="modalidad_grupo", how="left", suffix="_modalidad")
        .with_columns(
            # Primera vez que la pareja (entidad, proveedor) aparece: el acumulado previo es 0.
            pl.col("par_prev_n", "par_prev_valor").fill_null(0),
            pl.coalesce("peer_mediana", "peer_mediana_modalidad").alias("peer_mediana"),
            pl.coalesce("peer_p90", "peer_p90_modalidad").alias("peer_p90"),
        )
        .with_columns(
            (pl.col("fecha_firma") > warmup_end).alias("historia_suficiente"),
            (pl.col("log_valor") - pl.col("peer_mediana")).alias("valor_vs_pares_log10"),
            (pl.col("log_valor") > pl.col("peer_p90")).alias("valor_sobre_p90_pares"),
            pl.when(pl.col("ent_prev_n") >= MIN_HISTORIA_ENTIDAD)
            .then(pl.col("ent_prev_n_directa") / pl.col("ent_prev_n"))
            .alias("ent_tasa_directa_previa"),
            pl.when((pl.col("ent_prev_n") >= MIN_HISTORIA_ENTIDAD) & (pl.col("ent_prev_valor") > 0))
            .then(pl.col("par_prev_valor") / pl.col("ent_prev_valor"))
            .alias("cuota_proveedor_previa"),
            pl.when(pl.col("proveedor_id").is_not_null())
            .then(pl.col("prov_prev_n").fill_null(0) == 0)
            .alias("proveedor_nuevo"),
            dias_a_restriccion(
                pl.col("fecha_firma"), pl.col("entidad_territorial"),
                pl.col("modalidad_no_competitiva"),
            ).alias("dias_a_restriccion"),
            ((pl.col("mes_firma") == 12) & (pl.col("fecha_firma").dt.day() >= 15)).alias(
                "firma_fin_de_anio"
            ),
            (pl.col("dias_firma_a_inicio") < 0).alias("inicio_antes_de_firma"),
        )
        .with_columns(
            pl.col("dias_a_restriccion").le(DIAS_PRE_RESTRICCION).fill_null(False).alias(
                "firma_pre_restriccion"
            ),
            # Antes de acumular historia, "proveedor nuevo" no es informativo.
            pl.when(pl.col("historia_suficiente")).then(pl.col("proveedor_nuevo")).alias(
                "proveedor_nuevo"
            ),
        )
        .drop("peer_mediana_modalidad", "peer_p90_modalidad", "peer_n_modalidad")
    )
    return out.collect()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = Settings()
    if not settings.staging_path.exists():
        logger.error("No existe %s. Ejecuta primero riesgo_contratos.clean", settings.staging_path)
        return 1
    archivos = sorted(settings.procesos_raw_dir.glob("anio=*/mes=*.parquet"))
    if not archivos:
        logger.error("Faltan los procesos. Ejecuta primero riesgo_contratos.ingest_procesos")
        return 1
    staging = pl.read_parquet(settings.staging_path, columns=list(COLUMNAS_STAGING))
    procesos = pl.scan_parquet(archivos, hive_partitioning=False)
    features = build_features(staging, procesos, settings.warmup_end, settings.train_end)
    cobertura = float(features["valor_original"].is_not_null().mean())
    logger.info("Contratos con condiciones originales: %.1f%%", cobertura * 100)
    if cobertura < MIN_COBERTURA_PROCESOS:
        logger.error("Cobertura de procesos insuficiente (mínimo %.0f%%)", MIN_COBERTURA_PROCESOS * 100)
        return 1
    if features.height != staging.height:
        logger.error("Las uniones cambiaron el número de filas: %d -> %d", staging.height, features.height)
        return 1
    write_atomic(features, settings.features_path)
    logger.info("Features -> %s (%d filas, %d columnas)", settings.features_path,
                features.height, features.width)
    return 0


if __name__ == "__main__":
    sys.exit(main())

