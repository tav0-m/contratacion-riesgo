import math

import numpy as np
import polars as pl
import pytest

from riesgo_contratos.model import (
    CATEGORICAL,
    FEATURES,
    NUMERIC,
    SUAVIZADO_ESTRATO,
    a_matriz,
    decision_adopcion,
    entrenar_lgbm,
    fit_categorias,
    fit_tasas_estrato,
    rank_pct,
    razones_shap,
    shap_global,
)


def frame(n: int, **overrides) -> pl.DataFrame:
    data = {c: [1.0] * n for c in NUMERIC}
    data |= {c: [True] * n for c in FEATURES if c not in NUMERIC and c not in CATEGORICAL}
    data |= {c: ["a"] * n for c in CATEGORICAL}
    data |= overrides
    return pl.DataFrame(data)


def test_categoria_no_vista_en_train_queda_como_faltante():
    train = frame(2, modalidad_grupo=["directa", "licitacion"])
    cats = fit_categorias(train)
    x = a_matriz(frame(2, modalidad_grupo=["licitacion", "nueva_modalidad"]), cats)
    col = FEATURES.index("modalidad_grupo")
    assert x[0, col] == cats["modalidad_grupo"]["licitacion"]
    assert math.isnan(x[1, col])
    assert x.shape == (2, len(FEATURES))


def test_tasas_estrato_suavizadas_hacia_la_global():
    train = pl.DataFrame({
        "tipo_contrato": ["obra"] * 2 + ["servicios"] * 998,
        "modalidad_grupo": ["licitacion"] * 2 + ["directa"] * 998,
        "tramo_duracion": [">180"] * 1000,
        "y_prorroga": [True, True] + [False] * 998,
    })
    tasas, global_rate = fit_tasas_estrato(train)
    obra = tasas.filter(pl.col("tipo_contrato") == "obra")["tasa_esperada"][0]
    assert global_rate == pytest.approx(0.002)
    # Un estrato de 2 contratos con 100% de prórroga no queda en 1.0: se acerca a la global.
    assert obra == pytest.approx((2 + SUAVIZADO_ESTRATO * 0.002) / (2 + SUAVIZADO_ESTRATO))
    assert obra < 0.05


def test_rank_pct():
    out = pl.DataFrame({"v": [10.0, 30.0, 20.0, 40.0]}).select(rank_pct(pl.col("v")))
    assert out["v"].to_list() == [0.25, 0.75, 0.5, 1.0]


def _filas(lift_1k: float, lift_10k: float) -> list[dict]:
    return [
        {"k": 1_000, "prorroga_lift_estratificado": lift_1k},
        {"k": 10_000, "prorroga_lift_estratificado": lift_10k},
    ]


@pytest.mark.parametrize(
    ("modelo", "adoptado"),
    [
        (_filas(2.0, 2.0), True),
        (_filas(2.0, 1.7), False),  # no supera a las reglas @10.000
        (_filas(1.8, 2.0), False),  # no supera a "más caros primero" @1.000
    ],
)
def test_decision_adopcion(modelo, adoptado):
    holdout = {"lgbm_exceso": modelo, "reglas": _filas(1.5, 1.8),
               "valor_descendente": _filas(1.9, 1.2)}
    assert decision_adopcion(holdout, holdout_usado=False)["adoptado"] is adoptado
    assert decision_adopcion(holdout, holdout_usado=True)["adoptado"] is False


def test_no_usa_variables_que_secop_reescribe():
    prohibidas = {"valor_contrato", "fecha_fin", "fecha_inicio", "dias_firma_a_inicio", "prorrogable",
                  "destino_gasto", "origen_recursos", "dias_adicionados", "estado_contrato"}
    assert not prohibidas & set(FEATURES)


def test_lgbm_aprende_senal_y_shap_la_explica():
    rng = np.random.default_rng(0)
    n = 4000
    x = rng.normal(size=(n, len(FEATURES)))
    for c in CATEGORICAL:
        x[:, FEATURES.index(c)] = rng.integers(0, 3, size=n)
    senal = FEATURES.index("valor_vs_pares_log10")
    y = (x[:, senal] + rng.normal(scale=0.5, size=n) > 1.0).astype(int)

    booster, params, historial = entrenar_lgbm(x[:3000], y[:3000], x[3000:], y[3000:])
    assert len(historial) == 4 and params["best_iteration"] >= 1
    # PR-AUC de un ranking aleatorio = tasa base; exigir varias veces más demuestra aprendizaje.
    assert max(h["valid_ap"] for h in historial) > 3 * y[3000:].mean()

    importancia = shap_global(booster, x[3000:])
    assert importancia["feature"][0] == "valor_vs_pares_log10"
    caso = x[3000:3001].copy()
    caso[0, senal] = 3.0  # muy por encima del umbral de la señal
    assert "Valor frente a contratos similares" in razones_shap(booster, caso)[0]
