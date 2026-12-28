"""Etapa 4: modelos de riesgo comparados contra reglas y baselines ingenuos.

v2. La v1 tenía fuga de información: usaba el valor y la duración del contrato, que SECOP reescribe
cuando hay prórroga. La v2 usa las condiciones originales del proceso (ver features.py).

Diseño pre-registrado (escrito el 28-dic-2026, ANTES de ver resultados de v2):

Particiones temporales (fecha de firma):
    train    2024          entrenamiento (2023 es solo historia para las features)
    valid    2025-S1       early stopping y selección de hiperparámetros
    test     2025-S2       informativo: ya se miró muchas veces durante la v1
    s1_2026  2026-S1       informativo: fue el holdout de v1 (Ley de Garantías)
    holdout  2026 jul-nov  decide la adopción; ningún modelo ni regla se ajustó mirándolo

    s1_2026 y holdout solo incluyen contratos cuyo fin ORIGINAL ya pasó. Filtrar por la fecha de fin
    registrada excluiría justo a los prorrogados, porque la prórroga la corre.

Modelos:
    lgbm_prob    LightGBM, P(prórroga > 50% de la duración original | datos a la firma)
    lgbm_exceso  lgbm_prob / tasa esperada de su estrato (tipo x modalidad x duración, suavizada,
                 de train): riesgo POR ENCIMA de lo normal para ese tipo de contrato
    iforest      Isolation Forest sobre features numéricas (anomalía, sin etiqueta)
    riesgo_x_materialidad
                 promedio de percentiles de lgbm_exceso y del valor

Criterio de adopción (único candidato: lgbm_exceso): se adopta si en el HOLDOUT supera a las reglas
y a "más caros primero" en lift estratificado @1.000 y @10.000. Las sanciones se reportan, pero no
deciden: son tan escasas que no distinguen entre rankings.
Resultado: v2 no se adoptó (reports/modelo/v2_registrada). Ese holdout ya está usado: las corridas
posteriores son informativas (Settings.holdout_usado).
Si no se adopta, los artefactos se guardan en models/candidato y no reemplazan al modelo en uso.

Uso:
    python -m riesgo_contratos.model
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import polars as pl
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score

from .artifacts import MODEL_FILE, TASAS_FILE, Metadata, ModelArtifacts
from .config import Settings
from .eda import SERIES_1, SURFACE, TEXT_SECONDARY, miles, setup_style, title
from .evaluation import ESTRATO, diversificar, etiquetas, metricas_top_k
from .privacy import SaltMissingError, seudonimizar_proveedores
from .rules import REGLAS_VERSION, aplicar_reglas
from .storage import META_FILE

logger = logging.getLogger(__name__)

SEED = 42

CANDIDATO = "lgbm_exceso"

# Excluidas a propósito porque SECOP las modifica más en contratos prorrogados que en el resto:
# fecha_inicio, prorrogable, destino_gasto y origen_recursos.
NUMERIC = [
    "log_valor", "valor_vs_pares_log10", "duracion_pactada_dias", "n_ofertas", "n_proponentes",
    "ent_prev_n", "ent_tasa_directa_previa", "cuota_proveedor_previa", "par_prev_n",
    "prov_prev_n", "dias_a_restriccion", "n_gemelos", "mes_firma",
]
BOOLEAN = [
    "modalidad_no_competitiva", "proveedor_nuevo", "firma_fin_de_anio", "inicio_antes_de_firma",
    "es_pyme", "es_grupo", "habilita_pago_adelantado", "es_interadministrativo",
    "entidad_territorial", "flag_valor_no_confiable",
]
CATEGORICAL = [
    "modalidad_grupo", "tipo_contrato", "orden", "sector", "departamento", "unspsc_segmento",
    "proveedor_tipo",
]
FEATURES = NUMERIC + BOOLEAN + CATEGORICAL

ETIQUETAS_FEATURES = {
    "log_valor": "Valor del contrato",
    "valor_vs_pares_log10": "Valor frente a contratos similares",
    "duracion_pactada_dias": "Duración pactada",
    "n_ofertas": "Ofertas recibidas",
    "n_proponentes": "Proponentes distintos",
    "ent_prev_n": "Contratos de la entidad en 12 meses",
    "ent_tasa_directa_previa": "Tasa histórica de contratación directa de la entidad",
    "cuota_proveedor_previa": "Cuota previa del proveedor en la entidad",
    "par_prev_n": "Contratos entre entidad y proveedor en 12 meses",
    "prov_prev_n": "Contratos del proveedor en 12 meses",
    "dias_a_restriccion": "Días hasta una restricción electoral",
    "n_gemelos": "Contratos gemelos",
    "mes_firma": "Mes de firma",
    "modalidad_no_competitiva": "Modalidad sin competencia",
    "proveedor_nuevo": "Proveedor nuevo",
    "firma_fin_de_anio": "Firma en la segunda quincena de diciembre",
    "inicio_antes_de_firma": "Inicio antes de la firma",
    "es_pyme": "Proveedor pyme",
    "es_grupo": "Proveedor en grupo",
    "habilita_pago_adelantado": "Pago adelantado habilitado",
    "es_interadministrativo": "Convenio interadministrativo",
    "entidad_territorial": "Entidad territorial",
    "flag_valor_no_confiable": "Valor no confiable",
    "modalidad_grupo": "Modalidad",
    "tipo_contrato": "Tipo de contrato",
    "orden": "Orden de la entidad",
    "sector": "Sector",
    "departamento": "Departamento",
    "unspsc_segmento": "Segmento UNSPSC",
    "proveedor_tipo": "Tipo de proveedor",
}

GRID = [
    {"num_leaves": 31, "min_data_in_leaf": 200},
    {"num_leaves": 31, "min_data_in_leaf": 1000},
    {"num_leaves": 127, "min_data_in_leaf": 200},
    {"num_leaves": 127, "min_data_in_leaf": 1000},
]
BASE_PARAMS = {
    "objective": "binary",
    "metric": "average_precision",
    "learning_rate": 0.05,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "seed": SEED,
    "verbose": -1,
    "num_threads": 0,
}
SUAVIZADO_ESTRATO = 100.0  # pseudo-observaciones hacia la tasa global
MUESTRA_IFOREST = 200_000
MUESTRA_SHAP = 100_000


# --- Datos -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Particiones:
    train: pl.DataFrame
    valid: pl.DataFrame
    test: pl.DataFrame
    s1_2026: pl.DataFrame
    holdout: pl.DataFrame


def particionar(df: pl.DataFrame, s: Settings, sanciones: pl.DataFrame) -> Particiones:
    """Parte por fecha de firma y etiqueta CADA periodo por separado.

    Las tasas por estrato del lift estratificado deben calcularse dentro del periodo evaluado:
    la tasa de prórroga deriva entre años y mezclarlos sesgaría la comparación.
    """
    # Sin duración original la etiqueta no se puede calcular; contarla como negativa sesgaría.
    base = df.filter(pl.col("historia_suficiente") & pl.col("duracion_pactada_dias").is_not_null())
    f = pl.col("fecha_firma")
    return Particiones(
        train=etiquetas(base.filter(f.is_between(s.warmup_end, s.train_end, closed="right")), sanciones),
        valid=etiquetas(base.filter(f.is_between(s.train_end, s.valid_end, closed="right")), sanciones),
        test=etiquetas(base.filter(f.is_between(s.valid_end, s.test_end, closed="right")), sanciones),
        s1_2026=etiquetas(
            base.filter(
                f.is_between(s.test_end, s.s1_2026_end, closed="right")
                & (pl.col("fecha_fin_original") <= s.s1_2026_corte)
            ),
            sanciones,
        ),
        holdout=etiquetas(
            base.filter(
                f.is_between(s.s1_2026_end, s.holdout_end, closed="right")
                & (pl.col("fecha_fin_original") <= s.holdout_end)
            ),
            sanciones,
        ),
    )


def fit_categorias(train: pl.DataFrame) -> dict[str, dict[str, int]]:
    """Códigos enteros por categoría, aprendidos solo en train. Lo no visto queda como faltante."""
    return {
        c: {v: i for i, v in enumerate(sorted(train[c].drop_nulls().unique().to_list()))}
        for c in CATEGORICAL
    }


def a_matriz(df: pl.DataFrame, categorias: dict[str, dict[str, int]]) -> np.ndarray:
    cols = [pl.col(c).cast(pl.Float64) for c in NUMERIC + BOOLEAN] + [
        pl.col(c).replace_strict(categorias[c], default=None, return_dtype=pl.Float64)
        for c in CATEGORICAL
    ]
    return df.select(cols).to_numpy()


def fit_tasas_estrato(train: pl.DataFrame) -> tuple[pl.DataFrame, float]:
    """Tasa de prórroga por estrato, suavizada hacia la global (estratos pequeños no explotan)."""
    global_rate = float(train["y_prorroga"].mean())
    tasas = train.group_by(list(ESTRATO)).agg(
        ((pl.col("y_prorroga").sum() + SUAVIZADO_ESTRATO * global_rate)
         / (pl.len() + SUAVIZADO_ESTRATO)).alias("tasa_esperada")
    )
    return tasas, global_rate


def rank_pct(expr: pl.Expr) -> pl.Expr:
    return expr.rank(method="average") / expr.count()


# --- Entrenamiento ---------------------------------------------------------------------------


def entrenar_lgbm(
    x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray, y_va: np.ndarray
) -> tuple[lgb.Booster, dict, list[dict]]:
    cat_idx = [FEATURES.index(c) for c in CATEGORICAL]
    historial = []
    mejor: tuple[float, lgb.Booster | None, dict] = (-1.0, None, {})
    for cfg in GRID:
        params = {**BASE_PARAMS, **cfg}
        dtrain = lgb.Dataset(x_tr, y_tr, feature_name=FEATURES, categorical_feature=cat_idx,
                             free_raw_data=False)
        dvalid = lgb.Dataset(x_va, y_va, reference=dtrain)
        booster = lgb.train(
            params, dtrain, num_boost_round=3000, valid_sets=[dvalid],
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        ap = average_precision_score(y_va, booster.predict(x_va, num_iteration=booster.best_iteration))
        historial.append({**cfg, "best_iteration": booster.best_iteration, "valid_ap": ap})
        logger.info("LightGBM %s -> iter=%d valid AP=%.4f", cfg, booster.best_iteration, ap)
        if ap > mejor[0]:
            mejor = (ap, booster, params | {"best_iteration": booster.best_iteration})
    assert mejor[1] is not None
    return mejor[1], mejor[2], historial


def entrenar_iforest(x_tr: np.ndarray) -> tuple[IsolationForest, np.ndarray]:
    medianas = np.nanmedian(x_tr, axis=0)
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(x_tr), size=min(MUESTRA_IFOREST, len(x_tr)), replace=False)
    modelo = IsolationForest(n_estimators=200, random_state=SEED, n_jobs=-1)
    modelo.fit(np.where(np.isnan(x_tr[idx]), medianas, x_tr[idx]))
    return modelo, medianas


def puntuar(
    df: pl.DataFrame, booster: lgb.Booster, categorias: dict, tasas: pl.DataFrame,
    global_rate: float, iforest: IsolationForest, medianas: np.ndarray,
) -> pl.DataFrame:
    x = a_matriz(df, categorias)
    x_num = x[:, : len(NUMERIC)]
    return (
        df.with_columns(
            pl.Series("lgbm_prob", booster.predict(x, num_iteration=booster.best_iteration)),
            pl.Series("iforest", -iforest.score_samples(np.where(np.isnan(x_num), medianas, x_num))),
        )
        .join(tasas, on=list(ESTRATO), how="left")
        .with_columns(
            (pl.col("lgbm_prob") / pl.col("tasa_esperada").fill_null(global_rate)).alias("lgbm_exceso")
        )
        .with_columns(
            ((rank_pct(pl.col("lgbm_exceso")) + rank_pct(pl.col("valor_fiable").fill_null(0))) / 2)
            .alias("riesgo_x_materialidad")
        )
    )


# --- Evaluación ------------------------------------------------------------------------------

RANKINGS = {
    # nombre: columnas de orden (descendente). Sufijo "_div": lista diversificada por entidad.
    "valor_descendente": ["valor_fiable"],
    "reglas": ["score_reglas", "valor_fiable"],
    "iforest": ["iforest"],
    "lgbm_prob": ["lgbm_prob"],
    "lgbm_exceso": ["lgbm_exceso"],
    "riesgo_x_materialidad": ["riesgo_x_materialidad"],
    "lgbm_exceso_div": ["lgbm_exceso"],
    "riesgo_x_materialidad_div": ["riesgo_x_materialidad"],
    "reglas_div": ["score_reglas", "valor_fiable"],
}


def evaluar_rankings(df: pl.DataFrame) -> dict[str, list[dict]]:
    out = {"aleatorio": metricas_top_k(df.sample(fraction=1.0, shuffle=True, seed=SEED))}
    for nombre, cols in RANKINGS.items():
        ranked = df.sort(cols, descending=True, nulls_last=True)
        if nombre.endswith("_div"):
            out[nombre] = metricas_top_k(diversificar(ranked), poblacion=df)
        else:
            out[nombre] = metricas_top_k(ranked)
    return out


def metricas_clasificacion(df: pl.DataFrame) -> dict[str, float]:
    y = df["y_prorroga"].to_numpy()
    p = df["lgbm_prob"].to_numpy()
    return {"roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
            "tasa_base": float(y.mean())}


def decision_adopcion(
    holdout: dict[str, list[dict]], candidato: str = CANDIDATO, *, holdout_usado: bool
) -> dict:
    """Aplica el criterio pre-registrado sobre las métricas del HOLDOUT."""
    lift = {n: {f["k"]: f["prorroga_lift_estratificado"] for f in filas}
            for n, filas in holdout.items()}
    supera = {
        rival: all(lift[candidato][k] > lift[rival][k] for k in (1_000, 10_000))
        for rival in ("reglas", "valor_descendente")
    }
    return {"candidato": candidato, "supera_a": supera, "holdout_usado": holdout_usado,
            "adoptado": all(supera.values()) and not holdout_usado}


def tabla_markdown(resultados: dict[str, dict[str, list[dict]]]) -> str:
    lines = [
        (
            "| Periodo | Ranking | K | Entidades | Sanciones (azar) | Prórroga precisión | Lift "
            "| Lift estratificado |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    for periodo, rankings in resultados.items():
        for nombre, filas in rankings.items():
            for f in filas:
                if f["k"] == 100:
                    continue
                lines.append(
                    f"| {periodo} | {nombre} | {f['k']:,} | {f['entidades_distintas']} "
                    f"| {f['sancion_aciertos']} "
                    f"({f['sancion_esperados_azar']:.1f}) | {f['prorroga_precision']:.1%} "
                    f"| {f['prorroga_lift']:.2f} | {f['prorroga_lift_estratificado']:.2f} |"
                )
    return "\n".join(lines)


# --- Explicabilidad --------------------------------------------------------------------------


def shap_global(booster: lgb.Booster, x: np.ndarray) -> pl.DataFrame:
    """Importancia global = media de |contribución SHAP| (TreeSHAP nativo de LightGBM)."""
    contrib = booster.predict(x, num_iteration=booster.best_iteration, pred_contrib=True)
    return pl.DataFrame({
        "feature": FEATURES,
        "descripcion": [ETIQUETAS_FEATURES[f] for f in FEATURES],
        "shap_medio_abs": np.abs(contrib[:, :-1]).mean(axis=0),
    }).sort("shap_medio_abs", descending=True)


def razones_shap(booster: lgb.Booster, x: np.ndarray, top: int = 3) -> list[str]:
    """Las `top` features que más empujan hacia arriba el riesgo de cada contrato."""
    contrib = booster.predict(x, num_iteration=booster.best_iteration, pred_contrib=True)[:, :-1]
    razones = []
    for fila in contrib:
        idx = [i for i in np.argsort(fila)[::-1][:top] if fila[i] > 0]
        razones.append("; ".join(ETIQUETAS_FEATURES[FEATURES[i]] for i in idx))
    return razones


def plot_shap(importancia: pl.DataFrame, out: Path) -> None:
    top = importancia.head(15).reverse()
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.subplots_adjust(top=0.84, left=0.42, right=0.95, bottom=0.08)
    title(
        fig,
        "¿Qué mueve el riesgo de prórroga según el modelo?",
        "Importancia global: contribución SHAP media absoluta (TreeSHAP), en log-odds, sobre "
        f"{miles(MUESTRA_SHAP)} contratos de test.",
    )
    ax.barh(top["descripcion"], top["shap_medio_abs"], color=SERIES_1, height=0.6)
    for i, v in enumerate(top["shap_medio_abs"]):
        ax.text(v, i, f" {v:.3f}", va="center", fontsize=8.5, color=TEXT_SECONDARY)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("|SHAP| medio")
    fig.set_facecolor(SURFACE)
    fig.savefig(out, dpi=150)
    plt.close(fig)


# --- Orquestación ----------------------------------------------------------------------------

MUESTRA_COLUMNAS = (
    "id_contrato", "fecha_firma", "nombre_entidad", "departamento", "modalidad_grupo",
    "tipo_contrato", "valor_contrato", "valor_original", "documento_proveedor", "nombre_proveedor",
    "proveedor_persona_natural", "proveedor_tipo", "lgbm_prob", "lgbm_exceso", "score_reglas",
    "razones",
)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = Settings()
    if not settings.features_path.exists():
        logger.error("No existe %s. Ejecuta primero riesgo_contratos.features", settings.features_path)
        return 1

    sanciones = pl.read_parquet(settings.sanciones_raw_path)
    p = particionar(aplicar_reglas(pl.read_parquet(settings.features_path)), settings, sanciones)
    tamanos = {k: getattr(p, k).height for k in ("train", "valid", "test", "s1_2026", "holdout")}
    logger.info("Particiones: %s", tamanos)
    if min(tamanos.values()) == 0:
        logger.error("Alguna partición está vacía; revisa la ingesta.")
        return 1

    categorias = fit_categorias(p.train)
    x_tr, x_va = a_matriz(p.train, categorias), a_matriz(p.valid, categorias)
    y_tr, y_va = p.train["y_prorroga"].to_numpy(), p.valid["y_prorroga"].to_numpy()

    mlflow.set_tracking_uri(f"sqlite:///{Path('mlflow.db').resolve().as_posix()}")
    mlflow.set_experiment("riesgo_contratos")
    with mlflow.start_run(run_name=f"v2_lgbm_iforest_reglas_{REGLAS_VERSION}"):
        mlflow.log_params({"reglas_version": REGLAS_VERSION, "n_features": len(FEATURES),
                           **{f"n_{k}": v for k, v in tamanos.items()}})

        booster, params, historial = entrenar_lgbm(x_tr, y_tr, x_va, y_va)
        mlflow.log_params({f"lgbm_{k}": v for k, v in params.items()})
        tasas, global_rate = fit_tasas_estrato(p.train)
        iforest, medianas = entrenar_iforest(x_tr[:, : len(NUMERIC)])

        punt = {
            k: puntuar(getattr(p, k), booster, categorias, tasas, global_rate, iforest, medianas)
            for k in ("valid", "test", "s1_2026", "holdout")
        }
        clasif = {k: metricas_clasificacion(v) for k, v in punt.items()}
        rankings = {k: evaluar_rankings(punt[k]) for k in ("test", "s1_2026", "holdout")}
        decision = decision_adopcion(rankings["holdout"], holdout_usado=settings.holdout_usado)
        for periodo, m in clasif.items():
            mlflow.log_metrics({f"{periodo}_{k}": v for k, v in m.items()})
        for periodo, rk in rankings.items():
            for nombre, filas in rk.items():
                for f in filas:
                    mlflow.log_metric(f"{periodo}_{nombre}_lift_estrat_k{f['k']}",
                                      f["prorroga_lift_estratificado"])
                    mlflow.log_metric(f"{periodo}_{nombre}_sanciones_k{f['k']}", f["sancion_aciertos"])

        out_dir = settings.reports_dir / "modelo"
        out_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(SEED)
        test_x = a_matriz(punt["test"], categorias)
        muestra = rng.choice(len(test_x), size=min(MUESTRA_SHAP, len(test_x)), replace=False)
        importancia = shap_global(booster, test_x[muestra])
        setup_style()
        plot_shap(importancia, out_dir / "shap_global.png")

        resumen = {
            "particiones": tamanos,
            "lgbm": {"params": params, "busqueda": historial},
            "clasificacion": clasif,
            "rankings": rankings,
            "decision_adopcion_holdout": decision,
            "shap_global_top15": importancia.head(15).to_dicts(),
        }
        (out_dir / "evaluacion.json").write_text(
            json.dumps(resumen, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
        )
        tabla = tabla_markdown(rankings)
        (out_dir / "evaluacion.md").write_text(tabla + "\n", encoding="utf-8")

        models_dir = settings.models_dir if decision["adoptado"] else settings.models_dir / "candidato"
        run_id = mlflow.active_run().info.run_id
        ModelArtifacts(
            booster=booster,
            metadata=Metadata(
                version=run_id[:8],
                entrenado_en=datetime.now(UTC).isoformat(timespec="seconds"),
                features=FEATURES,
                categorias=categorias,
                tasa_global=global_rate,
                reglas_version=REGLAS_VERSION,
                train_end=str(settings.train_end),
                metricas={"clasificacion": clasif, "decision_holdout": decision},
            ),
            tasas=tasas,
        ).save(models_dir)
        for nombre in (MODEL_FILE, META_FILE, TASAS_FILE):
            mlflow.log_artifact(str(models_dir / nombre), artifact_path="modelo")
        mlflow.log_artifacts(str(out_dir), artifact_path="reportes")

        principal = CANDIDATO if decision["adoptado"] else "reglas"
        # La lista publicada es la operativa: el ranking principal con tope por entidad.
        top = diversificar(
            punt["holdout"].sort(RANKINGS[principal], descending=True, nulls_last=True),
            max_por_entidad=5,
        ).head(50)
        top = top.with_columns(
            pl.Series("razones_modelo", razones_shap(booster, a_matriz(top, categorias)))
        )
        try:
            seudonimizar_proveedores(
                top.select(*MUESTRA_COLUMNAS, "razones_modelo"), settings.pseudo_salt
            ).with_columns(pl.col("razones").list.join("; ")).write_csv(
                out_dir / f"top50_{principal}_div_holdout.csv"
            )
        except SaltMissingError as exc:
            logger.warning("No se publica la muestra top-50: %s", exc)

    logger.info("Clasificación: %s", json.dumps(clasif, indent=1))
    logger.info("Decisión (holdout): %s", json.dumps(decision, indent=1, ensure_ascii=False))
    logger.info("Ranking principal: %s\n%s", principal, tabla)
    return 0


if __name__ == "__main__":
    sys.exit(main())

