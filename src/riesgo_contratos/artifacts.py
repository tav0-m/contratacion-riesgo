"""Artefactos del modelo: todo lo necesario para puntuar fuera del entrenamiento.

Un modelo sin sus categorías, tasas de estrato y lista de features no es reproducible: se
guardan juntos, con versión, y la carga verifica que sean coherentes entre sí.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import lightgbm as lgb
import polars as pl

from .storage import META_FILE

MODEL_FILE = "lgbm_prorroga.txt"
TASAS_FILE = "tasas_estrato.parquet"


class ArtifactError(RuntimeError):
    pass


@dataclass(frozen=True)
class Metadata:
    version: str
    entrenado_en: str
    features: list[str]
    categorias: dict[str, dict[str, int]]
    tasa_global: float
    reglas_version: str
    train_end: str
    metricas: dict


@dataclass(frozen=True)
class ModelArtifacts:
    booster: lgb.Booster
    metadata: Metadata
    tasas: pl.DataFrame

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(directory / MODEL_FILE, num_iteration=self.booster.best_iteration)
        (directory / META_FILE).write_text(
            json.dumps(asdict(self.metadata), ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        self.tasas.write_parquet(directory / TASAS_FILE)

    @classmethod
    def load(cls, directory: Path) -> ModelArtifacts:
        missing = [f for f in (MODEL_FILE, META_FILE, TASAS_FILE) if not (directory / f).exists()]
        if missing:
            raise ArtifactError(f"Faltan artefactos en {directory}: {missing}. Entrena con "
                                "`python -m riesgo_contratos.model`.")
        booster = lgb.Booster(model_file=str(directory / MODEL_FILE))
        metadata = Metadata(**json.loads((directory / META_FILE).read_text(encoding="utf-8")))
        if booster.feature_name() != metadata.features:
            raise ArtifactError("El modelo y metadata.json no tienen las mismas features.")
        return cls(booster, metadata, pl.read_parquet(directory / TASAS_FILE))
