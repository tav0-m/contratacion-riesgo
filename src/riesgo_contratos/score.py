"""Scoring por lotes: produce la tabla de consulta que sirve la API.

Por qué batch y no en tiempo real: las features necesitan la historia completa de entidad y
proveedor anterior a la firma. Los contratos ya están firmados y publicados cuando se evalúan, y
la revisión es diaria, no en milisegundos. Un scoring en línea exigiría un feature store en
tiempo real sin beneficio para el usuario.

La tabla de consulta:
- ya viene seudonimizada (la API nunca tiene cédulas de personas naturales en memoria);
- lleva la versión del modelo con la que se puntuó cada contrato (trazabilidad);
- incluye las razones de las reglas de todos los contratos y las 3 razones SHAP principales del
  5% de mayor riesgo (TreeSHAP es ~80 veces más caro que predecir; el resto queda vacío).

Uso:
    python -m riesgo_contratos.score
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import asdict

import numpy as np
import polars as pl

from .artifacts import ArtifactError, ModelArtifacts
from .config import Settings
from .evaluation import ESTRATO, tramo_duracion
from .model import CANDIDATO, ETIQUETAS_FEATURES, a_matriz
from .privacy import SaltMissingError, seudonimizar_proveedores
from .rules import aplicar_reglas
from .storage import META_FILE, write_atomic

logger = logging.getLogger(__name__)

CHUNK = 250_000
TOP_RAZONES = 3
# Razones SHAP solo para el 5% de mayor riesgo (~27 min -> ~1,5 min en 2,6 M contratos).
PERCENTIL_RAZONES = 95.0

COLUMNAS_SERVICIO = (
    "id_contrato", "fecha_firma", "anio_firma", "mes_firma", "codigo_entidad", "nombre_entidad",
    "departamento", "orden", "entidad_territorial", "modalidad_grupo", "tipo_contrato",
    "valor_contrato", "valor_original", "valor_fiable", "duracion_pactada_dias",
    "fecha_fin_original", "proveedor_tipo",
    "proveedor_persona_natural", "documento_proveedor", "nombre_proveedor", "score_prob",
    "score_exceso", "percentil_exceso", "score_reglas", "razones_reglas", "razones_modelo",
    "dias_adicionados", "tramo_duracion", "modelo_version",
)


def razones_top(booster, x: np.ndarray, features: list[str], top: int = TOP_RAZONES) -> list[list[str]]:
    """Las `top` features que más suben el riesgo de cada fila (vectorizado por bloques)."""
    out: list[list[str]] = []
    etiquetas = np.array([ETIQUETAS_FEATURES[f] for f in features])
    for start in range(0, len(x), CHUNK):
        contrib = booster.predict(x[start:start + CHUNK], pred_contrib=True)[:, :-1]
        idx = np.argsort(-contrib, axis=1)[:, :top]
        positivas = np.take_along_axis(contrib, idx, axis=1) > 0
        for fila_idx, fila_pos in zip(idx, positivas, strict=True):
            out.append(etiquetas[fila_idx[fila_pos]].tolist())
    return out


def puntuar(df: pl.DataFrame, art: ModelArtifacts) -> pl.DataFrame:
    """Puntaje para todos; razones SHAP solo para el top `PERCENTIL_RAZONES` (ver módulo)."""
    x = a_matriz(df, art.metadata.categorias)
    prob = np.concatenate([
        art.booster.predict(x[s:s + CHUNK]) for s in range(0, len(x), CHUNK)
    ]) if len(x) else np.array([])
    out = (
        df.with_columns(
            pl.Series("score_prob", prob, dtype=pl.Float64),
            tramo_duracion(pl.col("duracion_pactada_dias")).alias("tramo_duracion"),
        )
        .join(art.tasas, on=list(ESTRATO), how="left", maintain_order="left")
        .with_columns(
            (pl.col("score_prob") / pl.col("tasa_esperada").fill_null(art.metadata.tasa_global))
            .alias("score_exceso")
        )
        .with_columns(
            # "max": los empatados en el tope comparten el percentil más alto (entran al top X%).
            (pl.col("score_exceso").rank(method="max") / pl.len() * 100).round(2)
            .alias("percentil_exceso"),
            pl.lit(art.metadata.version).alias("modelo_version"),
        )
    )
    # TreeSHAP cuesta ~80x la predicción: se calcula donde un auditor va a mirar.
    mask = (out["percentil_exceso"] >= PERCENTIL_RAZONES).to_numpy()
    razones: list[list[str]] = [[] for _ in range(len(mask))]
    for i, r in zip(np.flatnonzero(mask),
                    razones_top(art.booster, x[mask], art.metadata.features), strict=True):
        razones[i] = r
    return out.with_columns(pl.Series("razones_modelo", razones, dtype=pl.List(pl.String)))


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = Settings()
    # Un modelo solo ordena la lista si pasó su criterio de adopción (model.py lo guarda en
    # models/). Si no, manda el ranking por reglas y el puntaje del candidato es experimental.
    adoptado = (settings.models_dir / META_FILE).exists()
    origen = settings.models_dir if adoptado else settings.models_dir / "candidato"
    try:
        art = ModelArtifacts.load(origen)
    except ArtifactError as exc:
        logger.error("%s", exc)
        return 1

    features = pl.read_parquet(settings.features_path).filter(pl.col("historia_suficiente"))
    scored = puntuar(aplicar_reglas(features), art).rename({"razones": "razones_reglas"})
    try:
        servicio = seudonimizar_proveedores(scored.select(COLUMNAS_SERVICIO), settings.pseudo_salt)
    except SaltMissingError as exc:
        logger.error("No se genera la tabla de consulta sin seudonimizar: %s", exc)
        return 1

    write_atomic(servicio, settings.serving_dir / "contratos.parquet")
    ranking = CANDIDATO if adoptado else "reglas"
    (settings.serving_dir / META_FILE).write_text(
        json.dumps(asdict(art.metadata) | {"ranking_principal": ranking}, ensure_ascii=False,
                   indent=2),
        encoding="utf-8",
    )
    logger.info("Tabla de consulta -> %s (%d contratos, modelo %s, ranking por %s)",
                settings.serving_dir, servicio.height, art.metadata.version, ranking)
    return 0


if __name__ == "__main__":
    sys.exit(main())
