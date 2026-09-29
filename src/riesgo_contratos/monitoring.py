"""Monitoreo de drift: PSI mensual de features y del score frente al periodo de entrenamiento.

Referencia ESTACIONAL: cada mes se compara con el mismo mes del año de entrenamiento (2024).
La contratación pública es muy estacional (duraciones hasta fin de año, picos de enero); contra
el año completo casi todo mes parecería "drift".

Variables excluidas de la regla de alerta (se reportan, pero no disparan alertas):
- Calendario (mes_firma): constante dentro de cada mes por definición.
- Drift por construcción: los acumulados históricos (crecen con el tiempo) y dias_a_restriccion
  (distancia a fechas fijas). Este último es un DEFECTO CONOCIDO del modelo v1: funciona como
  índice de tiempo. Corrección candidata para v2: truncarlo (p. ej. a 90 días), evaluada con un
  holdout nuevo, no con el ya usado.

PSI (Population Stability Index) = sum((a - e) * ln(a / e)) sobre bins definidos en la
referencia. Umbrales de uso común: < 0,10 estable; 0,10–0,25 vigilar; > 0,25 cambio relevante.
Los nulos son un bin propio (un aumento de faltantes también es drift).

Runbook ante alertas:
- PSI del score > 0,25 o >= 3 features > 0,25 en un mes: revisar la causa (¿cambio normativo,
  de registro o de comportamiento?) antes de usar la lista de ese mes.
- Si persiste 2 meses: reentrenar con datos recientes y repetir la evaluación pre-registrada;
  el modelo nuevo solo se promueve si pasa el mismo criterio de adopción.

Uso:
    python -m riesgo_contratos.monitoring
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from .config import Settings
from .eda import SURFACE, TEXT_PRIMARY, TEXT_SECONDARY, setup_style, title
from .model import CATEGORICAL, FEATURES

logger = logging.getLogger(__name__)

EPS = 1e-4
BINS = 10
UMBRAL_VIGILAR = 0.10
UMBRAL_ALERTA = 0.25
NO_ALERTA = {"mes_firma", "dias_a_restriccion", "ent_prev_n", "par_prev_n", "prov_prev_n"}
# Rampa secuencial azul de la paleta de referencia (claro -> oscuro).
RAMPA = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def _psi(e: np.ndarray, a: np.ndarray) -> float:
    e = np.clip(e, EPS, None)
    a = np.clip(a, EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_numerico(ref: pl.Series, act: pl.Series, bins: int = BINS) -> float:
    ref_f, act_f = ref.cast(pl.Float64), act.cast(pl.Float64)
    ref_ok = ref_f.drop_nulls().drop_nans().to_numpy()
    if len(ref_ok) == 0:
        return 0.0
    cortes = np.unique(np.quantile(ref_ok, np.linspace(0, 1, bins + 1)[1:-1]))

    def dist(s: pl.Series) -> np.ndarray:
        vals = s.drop_nulls().drop_nans().to_numpy()
        conteo = np.bincount(np.searchsorted(cortes, vals, side="right"), minlength=len(cortes) + 1)
        nulos = s.len() - len(vals)
        return np.append(conteo, nulos) / max(s.len(), 1)

    return _psi(dist(ref_f), dist(act_f))


def psi_categorico(ref: pl.Series, act: pl.Series) -> float:
    ref_s = ref.cast(pl.String).fill_null("<nulo>")
    act_s = act.cast(pl.String).fill_null("<nulo>")
    cats = sorted(set(ref_s.unique().to_list()) | set(act_s.unique().to_list()))

    def dist(s: pl.Series) -> np.ndarray:
        vc = dict(s.value_counts().iter_rows())
        return np.array([vc.get(c, 0) for c in cats], dtype=float) / max(s.len(), 1)

    return _psi(dist(ref_s), dist(act_s))


def psi_mensual(ref: pl.DataFrame, actual: pl.DataFrame, columnas: list[str]) -> pl.DataFrame:
    """PSI de cada mes de `actual` contra el MISMO mes calendario de `ref`."""
    filas = []
    for (anio, mes), grupo in actual.group_by(["anio_firma", "mes_firma"], maintain_order=True):
        ref_mes = ref.filter(pl.col("mes_firma") == mes)
        for c in columnas:
            fn = psi_categorico if c in CATEGORICAL else psi_numerico
            filas.append({"periodo": f"{anio}-{mes:02d}", "variable": c,
                          "psi": fn(ref_mes[c], grupo[c]), "alertable": c not in NO_ALERTA})
    return pl.DataFrame(filas).sort("periodo", "variable")


def plot_heatmap(psi: pl.DataFrame, out: Path, top: int = 12) -> None:
    # Solo variables que pueden disparar alertas, más el score (primera fila).
    orden = (
        psi.filter(pl.col("alertable") & (pl.col("variable") != "score_prob"))
        .group_by("variable").agg(pl.col("psi").max()).sort("psi", descending=True)
        .head(top - 1)["variable"].to_list()
    )
    orden = ["score_prob", *orden]
    tabla = psi.filter(pl.col("variable").is_in(orden)).pivot(
        on="periodo", index="variable", values="psi"
    )
    tabla = tabla.sort(pl.col("variable").replace_strict({v: i for i, v in enumerate(orden)}))
    periodos = [c for c in tabla.columns if c != "variable"]
    valores = tabla.select(periodos).to_numpy()

    cmap = matplotlib.colors.ListedColormap(RAMPA)
    norm = matplotlib.colors.BoundaryNorm([0, 0.05, 0.1, 0.25, 0.5, 1, 2, 1e9], cmap.N)
    fig, ax = plt.subplots(figsize=(11, 6))
    fig.subplots_adjust(top=0.82, left=0.2, right=0.98, bottom=0.12)
    title(
        fig,
        "Drift frente al mismo mes de 2024: PSI del score y de las variables más inestables",
        "PSI > 0,25 = cambio relevante. 2025 es estable; desde enero de 2026 el drift es "
        "generalizado, coincidiendo con la Ley\nde Garantías (contratación directa prohibida desde "
        "el 31-ene-2026). El monitoreo lo habría detectado el primer mes.",
    )
    ax.imshow(valores, aspect="auto", cmap=cmap, norm=norm)
    for i in range(valores.shape[0]):
        for j in range(valores.shape[1]):
            v = valores[i, j]
            ax.text(j, i, f"{v:.2f}".replace(".", ","), ha="center", va="center", fontsize=6.5,
                    color=SURFACE if v >= 0.25 else TEXT_PRIMARY)
    ax.set_xticks(range(len(periodos)), periodos, rotation=90, fontsize=8)
    ax.set_yticks(range(len(tabla)), [v if v != "score_prob" else "SCORE DEL MODELO"
                                       for v in tabla["variable"]], fontsize=8.5)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(colors=TEXT_SECONDARY, length=0)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = Settings()
    feats = pl.read_parquet(settings.features_path).filter(pl.col("historia_suficiente"))
    servicio = pl.read_parquet(settings.serving_dir / "contratos.parquet",
                               columns=["id_contrato", "score_prob"])
    df = feats.join(servicio, on="id_contrato", how="left")

    ref = df.filter(pl.col("fecha_firma") <= settings.train_end)
    actual = df.filter(pl.col("fecha_firma") > settings.train_end)
    psi = psi_mensual(ref, actual, [f for f in FEATURES if f != "mes_firma"] + ["score_prob"])

    out_dir = settings.reports_dir / "monitoreo"
    out_dir.mkdir(parents=True, exist_ok=True)
    psi.write_csv(out_dir / "psi_mensual.csv")
    setup_style()
    plot_heatmap(psi, out_dir / "psi_heatmap.png")

    alertas = (
        psi.group_by("periodo")
        .agg(
            psi_score=pl.col("psi").filter(pl.col("variable") == "score_prob").first(),
            features_en_alerta=pl.col("variable").filter(
                (pl.col("psi") > UMBRAL_ALERTA) & pl.col("alertable")
                & (pl.col("variable") != "score_prob")
            ),
            drift_estructural=pl.col("variable").filter(
                (pl.col("psi") > UMBRAL_ALERTA) & ~pl.col("alertable")
            ),
        )
        .with_columns(
            alerta=(pl.col("psi_score") > UMBRAL_ALERTA) | (pl.col("features_en_alerta").list.len() >= 3)
        )
        .sort("periodo")
    )
    (out_dir / "alertas.json").write_text(
        json.dumps(alertas.to_dicts(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("Meses en alerta: %s", alertas.filter(pl.col("alerta"))["periodo"].to_list())
    return 0


if __name__ == "__main__":
    sys.exit(main())
