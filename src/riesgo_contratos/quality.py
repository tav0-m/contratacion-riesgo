"""Tests de calidad de datos sobre la capa staging.

Cada check tiene severidad:
- error: invalida los datos para las etapas siguientes (el proceso sale con código 1).
- warn: se reporta y se vigila, pero no bloquea.

Uso:
    python -m riesgo_contratos.quality
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import asdict, dataclass
from typing import Literal

import polars as pl

from .config import Settings
from .normativa import SMMLV

logger = logging.getLogger(__name__)

Severity = Literal["error", "warn"]


@dataclass(frozen=True)
class CheckResult:
    name: str
    severity: Severity
    passed: bool
    observed: float
    threshold: float
    description: str


def _rate(df: pl.DataFrame, expr: pl.Expr) -> float:
    return float(df.select(expr.mean()).item() or 0.0)


def run_checks(df: pl.DataFrame) -> list[CheckResult]:
    n = df.height
    results = [
        CheckResult(
            name="filas_minimas",
            severity="error",
            passed=n >= 1,
            observed=float(n),
            threshold=1.0,
            description="Debe haber al menos una fila (umbral mínimo)",
        )
    ]
    # Resto de checks: el observado debe ser <= umbral máximo.
    specs: list[tuple[str, Severity, float, float, str]] = [
        (
            "id_contrato_duplicado",
            "error",
            float(n - df["id_contrato"].n_unique()),
            0.0,
            "id_contrato debe ser único tras deduplicar",
        ),
        (
            "id_contrato_nulo",
            "error",
            float(df["id_contrato"].null_count()),
            0.0,
            "id_contrato no puede ser nulo",
        ),
        (
            "fecha_firma_nula",
            "error",
            float(df["fecha_firma"].null_count()),
            0.0,
            "La ingesta filtra por fecha de firma: no debería haber nulos",
        ),
        (
            "anio_sin_smmlv",
            "error",
            float(df.filter(~pl.col("anio_firma").is_in(list(SMMLV))).height),
            0.0,
            "Hay contratos de un año sin SMMLV en normativa.py: los topes legales no se evalúan",
        ),
        (
            "valor_no_positivo_pct",
            "warn",
            _rate(df, pl.col("flag_valor_no_positivo")),
            0.01,
            "Contratos con valor nulo o <= 0",
        ),
        (
            "fin_antes_inicio_pct",
            "warn",
            _rate(df, pl.col("flag_fin_antes_inicio")),
            0.01,
            "Fecha de fin anterior a la de inicio",
        ),
        (
            "duracion_no_parseable_pct",
            "warn",
            _rate(df, pl.col("flag_duracion_no_parseable")),
            0.01,
            "Duración con unidad desconocida (posible cambio en la fuente)",
        ),
        (
            "modalidad_sin_mapear_pct",
            "warn",
            _rate(df, pl.col("modalidad_grupo") == "otra"),
            0.005,
            "Modalidades que no encajan en ningún grupo (posible categoría nueva)",
        ),
        (
            "valor_no_confiable_pct",
            "warn",
            _rate(df, pl.col("flag_valor_no_confiable")),
            0.03,
            "Mínima cuantía sobre tope legal o valor > 10 billones COP",
        ),
        (
            "sin_fecha_inicio_pct",
            "warn",
            _rate(df, pl.col("flag_sin_fecha_inicio")),
            0.02,
            "Contratos sin fecha de inicio",
        ),
    ]
    results.extend(
        CheckResult(
            name=name, severity=sev, passed=obs <= thr, observed=obs, threshold=thr, description=desc
        )
        for name, sev, obs, thr, desc in specs
    )
    return results


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = Settings()
    df = pl.read_parquet(settings.staging_path)
    results = run_checks(df)

    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    out = settings.reports_dir / "calidad_staging.json"
    out.write_text(
        json.dumps([asdict(r) for r in results], ensure_ascii=False, indent=2), encoding="utf-8"
    )

    for r in results:
        level = logging.INFO if r.passed else (logging.ERROR if r.severity == "error" else logging.WARNING)
        logger.log(level, "%-28s %s observado=%.6g umbral=%.6g", r.name,
                   "OK " if r.passed else "FALLA", r.observed, r.threshold)
    failed_errors = [r for r in results if r.severity == "error" and not r.passed]
    return 1 if failed_errors else 0


if __name__ == "__main__":
    sys.exit(main())
