"""Evaluación temporal de rankings de riesgo contra etiquetas débiles.

No existe una etiqueta de corrupción. Se usan dos etiquetas débiles, con sus limitaciones
explícitas:
- y_sancion: el contrato tiene una multa/sanción/cláusula penal registrada en SECOP II (tipo
  de sanción "Multa" o "Clausula Penal"). Muy escasa: se reportan aciertos, no tasas.
- y_prorroga: los días adicionados superan el 50% de la duración pactada. Depende de la
  complejidad del contrato y deriva entre años, por eso se reporta además un lift ESTRATIFICADO:
  aciertos observados / aciertos esperados según la tasa de su estrato (tipo x modalidad) en el
  mismo periodo de evaluación.

Rankings comparados: aleatorio, "los más caros primero" (baseline ingenuo) y reglas.

Uso:
    python -m riesgo_contratos.evaluation
"""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Callable

import polars as pl

from .config import Settings
from .privacy import SaltMissingError, seudonimizar_proveedores
from .rules import REGLAS, REGLAS_VERSION, aplicar_reglas

logger = logging.getLogger(__name__)

KS = (100, 1_000, 10_000)
# El tramo de duración entra al estrato porque la etiqueta es relativa a la duración: 30 días
# de prórroga sobre un contrato de 26 días ya superan el 50%. Sin él, el lift premiaría
# simplemente encontrar contratos cortos (hallazgo del análisis de errores de la etapa 4).
ESTRATO = ("tipo_contrato", "modalidad_grupo", "tramo_duracion")
TRAMOS_DURACION = [30, 90, 180]
MAX_POR_ENTIDAD = 20
# No se usa la columna `tipo` (comentarios positivos/negativos): la fuente invirtió su significado
# entre septiembre y diciembre de 2026.
SANCIONES = ("Clausula Penal", "Multa")
SEED = 42


def tramo_duracion(expr: pl.Expr) -> pl.Expr:
    return (
        expr.cut(TRAMOS_DURACION, labels=["<=30", "31-90", "91-180", ">180"], left_closed=False)
        .cast(pl.String)
        .fill_null("desconocida")
    )


def etiquetas(df: pl.DataFrame, sanciones: pl.DataFrame) -> pl.DataFrame:
    sancionados = (
        sanciones.filter(
            pl.col("tipo_de_sancion").is_in(SANCIONES)
            & ~pl.col("estado").str.contains("Rechazado|Borrador")
        )["id_contrato"].unique().implode()
    )
    return df.with_columns(
        tramo_duracion(pl.col("duracion_pactada_dias")).alias("tramo_duracion"),
        pl.col("id_contrato").is_in(sancionados).alias("y_sancion"),
        (
            (pl.col("dias_adicionados").fill_null(0) / pl.col("duracion_pactada_dias")) > 0.5
        ).fill_null(False).alias("y_prorroga"),
    ).with_columns(
        pl.col("y_prorroga").cast(pl.Float64).mean().over(list(ESTRATO)).alias("tasa_estrato_prorroga")
    )


Ranker = Callable[[pl.DataFrame], pl.DataFrame]


def diversificar(ranked: pl.DataFrame, max_por_entidad: int = MAX_POR_ENTIDAD) -> pl.DataFrame:
    """Conserva el orden pero limita cuántos contratos de una misma entidad entran a la lista.

    Un auditor no puede revisar 900 contratos de la misma entidad: ese patrón se reporta una vez
    a nivel entidad y la lista de contratos se reparte entre más entidades.
    """
    return ranked.filter(pl.int_range(pl.len()).over("codigo_entidad") < max_por_entidad)


def ranking_aleatorio(df: pl.DataFrame) -> pl.DataFrame:
    return df.sample(fraction=1.0, shuffle=True, seed=SEED)


def ranking_valor(df: pl.DataFrame) -> pl.DataFrame:
    return df.sort("valor_fiable", descending=True, nulls_last=True)


def ranking_reglas(df: pl.DataFrame) -> pl.DataFrame:
    # Desempate por valor: entre contratos con las mismas alertas, primero los de mayor monto.
    return df.sort(["score_reglas", "valor_fiable"], descending=True, nulls_last=True)


RANKERS: dict[str, Ranker] = {
    "aleatorio": ranking_aleatorio,
    "valor_descendente": ranking_valor,
    "reglas": ranking_reglas,
}


def metricas_top_k(
    ranked: pl.DataFrame, ks: tuple[int, ...] = KS, poblacion: pl.DataFrame | None = None
) -> list[dict]:
    """Métricas del top-K. `poblacion` fija las tasas base cuando `ranked` es un subconjunto
    (p. ej. una lista diversificada); por defecto es el propio ranking."""
    n = ranked.height
    ref = ranked if poblacion is None else poblacion
    base_sancion = ref["y_sancion"].mean()
    base_prorroga = ref["y_prorroga"].mean()
    rows = []
    for k in ks:
        top = ranked.head(k)
        hits_p = int(top["y_prorroga"].sum())
        esperados_estrato = float(top["tasa_estrato_prorroga"].sum())
        rows.append({
            "k": k,
            "entidades_distintas": (
                top["codigo_entidad"].n_unique() if "codigo_entidad" in top.columns else None
            ),
            "sancion_aciertos": int(top["y_sancion"].sum()),
            "sancion_esperados_azar": base_sancion * k,
            "prorroga_precision": hits_p / k,
            "prorroga_lift": (hits_p / k) / base_prorroga if base_prorroga else None,
            "prorroga_lift_estratificado": hits_p / esperados_estrato if esperados_estrato else None,
        })
    logger.debug("Evaluado sobre %d contratos", n)
    return rows


def evaluar(test: pl.DataFrame) -> dict:
    resultados = {nombre: metricas_top_k(fn(test)) for nombre, fn in RANKERS.items()}
    activacion = {
        r.nombre: {
            "tasa": float(test[f"regla_{r.nombre}"].mean()),
            "prorroga_tasa_si_activa": float(
                test.filter(pl.col(f"regla_{r.nombre}"))["y_prorroga"].mean() or 0.0
            ),
            "sanciones_si_activa": int(test.filter(pl.col(f"regla_{r.nombre}"))["y_sancion"].sum()),
        }
        for r in REGLAS
    }
    return {
        "contratos_evaluados": test.height,
        "positivos": {
            "y_sancion": int(test["y_sancion"].sum()),
            "y_prorroga": int(test["y_prorroga"].sum()),
            "tasa_y_prorroga": float(test["y_prorroga"].mean()),
        },
        "rankings": resultados,
        "reglas": activacion,
        "distribucion_score": test["score_reglas"].value_counts().sort("score_reglas").to_dicts(),
    }


def tabla_markdown(res: dict) -> str:
    lines = [
        "| Ranking | K | Sanciones (azar esperado) | Prórroga precisión | Lift | Lift estratificado |",
        "|---|---|---|---|---|---|",
    ]
    for nombre, filas in res["rankings"].items():
        for f in filas:
            lines.append(
                f"| {nombre} | {f['k']:,} | {f['sancion_aciertos']} ({f['sancion_esperados_azar']:.1f}) "
                f"| {f['prorroga_precision']:.1%} | {f['prorroga_lift']:.2f} "
                f"| {f['prorroga_lift_estratificado']:.2f} |"
            )
    return "\n".join(lines)


MUESTRA_COLUMNAS = (
    "id_contrato", "fecha_firma", "nombre_entidad", "departamento", "modalidad_grupo",
    "tipo_contrato", "valor_contrato", "documento_proveedor", "nombre_proveedor",
    "proveedor_persona_natural", "score_reglas", "razones",
)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = Settings()
    if not settings.features_path.exists():
        logger.error("No existe %s. Ejecuta primero riesgo_contratos.features", settings.features_path)
        return 1

    features = pl.read_parquet(settings.features_path)
    scored = aplicar_reglas(features)

    test = etiquetas(
        scored.filter(
            pl.col("fecha_firma").is_between(settings.train_end, settings.test_end, closed="right")
            & pl.col("historia_suficiente")
            & pl.col("duracion_pactada_dias").is_not_null()
        ),
        pl.read_parquet(settings.sanciones_raw_path),
    )
    res = evaluar(test)
    out_dir = settings.reports_dir / "evaluacion"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"baseline_reglas_{REGLAS_VERSION}.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    tabla = tabla_markdown(res)
    (out_dir / f"baseline_reglas_{REGLAS_VERSION}.md").write_text(tabla + "\n", encoding="utf-8")
    logger.info("Evaluación sobre %d contratos de test\n%s", test.height, tabla)

    try:
        muestra = seudonimizar_proveedores(
            ranking_reglas(test).head(50).select(MUESTRA_COLUMNAS), settings.pseudo_salt
        ).with_columns(pl.col("razones").list.join("; "))
        muestra.write_csv(out_dir / f"top50_reglas_{REGLAS_VERSION}_2025.csv")
    except SaltMissingError as exc:
        logger.warning("No se publica la muestra top-50: %s", exc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
