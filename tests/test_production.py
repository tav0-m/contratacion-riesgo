import json
import subprocess
import sys
from datetime import date
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import polars as pl
import pytest
from fastapi.testclient import TestClient

from riesgo_contratos.api import create_app
from riesgo_contratos.artifacts import ArtifactError, Metadata, ModelArtifacts
from riesgo_contratos.config import Settings
from riesgo_contratos.entidades import reporte_entidades
from riesgo_contratos.model import CATEGORICAL, FEATURES
from riesgo_contratos.monitoring import psi_categorico, psi_numerico
from riesgo_contratos.storage import META_FILE, write_atomic

# --- Empaquetado -----------------------------------------------------------------------------


def test_api_no_depende_del_stack_de_entrenamiento():
    """La imagen de la API no instala lightgbm/sklearn/mlflow/requests/matplotlib."""
    bloqueados = ["lightgbm", "sklearn", "mlflow", "requests", "matplotlib", "scipy"]
    code = (
        "import sys\n"
        + "".join(f"sys.modules[{m!r}] = None\n" for m in bloqueados)
        + "import riesgo_contratos.api\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


# --- Artefactos ------------------------------------------------------------------------------


def _booster() -> lgb.Booster:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, len(FEATURES)))
    for c in CATEGORICAL:
        x[:, FEATURES.index(c)] = rng.integers(0, 2, size=300)
    y = (x[:, 0] > 0).astype(int)
    return lgb.train({"objective": "binary", "verbose": -1, "min_data_in_leaf": 5},
                     lgb.Dataset(x, y, feature_name=FEATURES), num_boost_round=5)


def _metadata(features: list[str] = FEATURES) -> Metadata:
    return Metadata(version="abc12345", entrenado_en="2026-09-28T00:00:00+00:00",
                    features=features, categorias={c: {"a": 0} for c in CATEGORICAL},
                    tasa_global=0.03, reglas_version="v2", train_end="2024-12-31",
                    metricas={"x": 1})


def test_artefactos_ida_y_vuelta(tmp_path):
    tasas = pl.DataFrame({"tipo_contrato": ["x"], "tasa_esperada": [0.1]})
    ModelArtifacts(_booster(), _metadata(), tasas).save(tmp_path)
    cargado = ModelArtifacts.load(tmp_path)
    assert cargado.metadata == _metadata()
    assert cargado.booster.feature_name() == FEATURES
    assert cargado.tasas.equals(tasas)


def test_artefactos_incoherentes_fallan(tmp_path):
    with pytest.raises(ArtifactError, match="Faltan"):
        ModelArtifacts.load(tmp_path)
    ModelArtifacts(_booster(), _metadata(features=FEATURES[::-1]), pl.DataFrame({"a": [1]})).save(
        tmp_path
    )
    with pytest.raises(ArtifactError, match="mismas features"):
        ModelArtifacts.load(tmp_path)


# --- Monitoreo -------------------------------------------------------------------------------


def test_psi_numerico_estable_y_con_drift():
    rng = np.random.default_rng(0)
    ref = pl.Series(rng.normal(size=20_000))
    assert psi_numerico(ref, pl.Series(rng.normal(size=20_000))) < 0.01
    assert psi_numerico(ref, pl.Series(rng.normal(loc=1.0, size=20_000))) > 0.25


def test_psi_detecta_aumento_de_nulos():
    ref = pl.Series([1.0, 2.0, 3.0, 4.0] * 1000)
    act = pl.Series([1.0, None, None, None] * 1000)
    assert psi_numerico(ref, act) > 0.25


def test_psi_categorico_con_categoria_nueva():
    ref = pl.Series(["a"] * 500 + ["b"] * 500)
    assert psi_categorico(ref, ref) == pytest.approx(0.0)
    assert psi_categorico(ref, pl.Series(["a"] * 200 + ["c"] * 800)) > 0.25


# --- Reporte por entidad ---------------------------------------------------------------------


def _servicio(n_e1_prorroga: int) -> pl.DataFrame:
    """Entidad E1 con 100 contratos y n prorrogados; E2..E11 con 5% de prórroga (estrato común)."""
    filas = []
    for e in ["E1"] + [f"E{i}" for i in range(2, 12)]:
        n_pr = n_e1_prorroga if e == "E1" else 5
        for i in range(100):
            filas.append({
                "codigo_entidad": e, "nombre_entidad": e, "departamento": "D", "orden": "Nacional",
                "anio_firma": 2024, "tipo_contrato": "t", "modalidad_grupo": "directa",
                "tramo_duracion": "31-90", "fecha_fin_original": date(2024, 6, 1),
                "duracion_pactada_dias": 60.0, "dias_adicionados": 45 if i < n_pr else 0,
                "valor_fiable": 1.0, "score_exceso": 1.0, "percentil_exceso": 50.0,
                "score_reglas": 0,
            })
    return pl.DataFrame(filas)


def test_prorroga_sistematica_requiere_evidencia_fuerte():
    alta = reporte_entidades(_servicio(60), corte=date(2024, 12, 31))
    e1 = alta.filter(pl.col("codigo_entidad") == "E1").row(0, named=True)
    assert e1["prorrogas_observadas"] == 60
    assert e1["razon_o_e"] > 2 and e1["prorroga_sistematica"] is True

    # Pocas prórrogas: aunque la razón sea alta, no hay evidencia suficiente.
    baja = reporte_entidades(_servicio(12), corte=date(2024, 12, 31))
    assert baja.filter(pl.col("codigo_entidad") == "E1")["prorroga_sistematica"][0] is False


def test_contratos_no_terminados_no_cuentan():
    df = _servicio(60).with_columns(pl.lit(date(2026, 1, 1)).alias("fecha_fin_original"))
    rep = reporte_entidades(df, corte=date(2024, 12, 31))
    assert rep["contratos_observables"].null_count() == rep.height


# --- API -------------------------------------------------------------------------------------


def _serving(tmp_path, ranking: str = "lgbm_exceso") -> Settings:
    serving = tmp_path / "serving"
    contratos = pl.DataFrame({
        "id_contrato": ["C1", "C2", "C3"],
        "fecha_firma": [date(2025, 1, 10), date(2025, 1, 11), date(2025, 2, 1)],
        "codigo_entidad": ["E1", "E1", "E2"],
        "nombre_entidad": ["Alcaldía A", "Alcaldía A", "Hospital B"],
        "departamento": ["Antioquia", "Antioquia", "Cauca"],
        "modalidad_grupo": ["directa"] * 3,
        "tipo_contrato": ["Obra"] * 3,
        "valor_contrato": [1e6, 2e6, 3e6],
        "proveedor_tipo": ["persona_natural", "persona_juridica", "consorcio_ut"],
        "documento_proveedor": ["prov_abc", "900123", "900456"],
        "nombre_proveedor": ["[persona natural]", "EMPRESA SAS", "CONSORCIO X"],
        "valor_fiable": [1e6, 2e6, 3e6],
        "score_exceso": [5.0, 3.0, 4.0],
        "percentil_exceso": [99.9, 97.0, 98.0],
        "score_reglas": [2, 0, 1],
        "razones_reglas": [["valor_5x_pares"], [], ["contrato_gemelo"]],
        "razones_modelo": [["Duración pactada"], ["Valor del contrato"], []],
        "modelo_version": ["abc12345"] * 3,
    })
    write_atomic(contratos, serving / "contratos.parquet")
    write_atomic(pl.DataFrame({
        "codigo_entidad": ["E1"], "nombre_entidad": ["Alcaldía A"], "departamento": ["Antioquia"],
        "contratos": [2], "pct_directa": [1.0], "score_exceso_medio": [4.0],
        "contratos_top1pct_modelo": [1], "prorrogas_observadas": [40.0],
        "prorrogas_esperadas": [10.0], "razon_o_e": [4.0], "razon_o_e_ic_inf": [2.9],
        "prorroga_sistematica": [True],
    }), serving / "entidades.parquet")
    (serving / META_FILE).write_text(json.dumps({
        "version": "abc12345", "entrenado_en": "x", "reglas_version": "v2",
        "train_end": "2024-12-31", "metricas": {}, "ranking_principal": ranking,
    }), encoding="utf-8")
    return Settings(data_dir=tmp_path, _env_file=None)


def test_api_endpoints(tmp_path):
    with TestClient(create_app(_serving(tmp_path))) as client:
        assert client.get("/health").json() == {
            "estado": "ok", "contratos": 3, "modelo_version": "abc12345"}
        inicio = client.get("/", follow_redirects=False)
        assert inicio.status_code == 307 and inicio.headers["location"] == "/docs"

        c1 = client.get("/contratos/C1").json()
        assert c1["nombre_proveedor"] == "[persona natural]"
        assert c1["razones_reglas"] == ["valor_5x_pares"]
        assert client.get("/contratos/NOPE").status_code == 404

        r = client.get("/ranking", params={"desde": "2025-01-01", "hasta": "2025-12-31",
                                           "max_por_entidad": 1}).json()
        assert [c["id_contrato"] for c in r["contratos"]] == ["C1", "C3"]
        assert "NO implica" in r["aviso"]

        assert client.get("/entidades/E1").json()["prorroga_sistematica"] is True
        assert client.get("/ranking", params={"desde": "2025-01-01", "hasta": "2025-12-31",
                                              "k": 5000}).status_code == 422
        assert client.get("/ranking", params={"desde": "2025-12-31",
                                              "hasta": "2025-01-01"}).status_code == 422


def test_api_key_obligatoria_si_se_configura(tmp_path):
    settings = _serving(tmp_path).model_copy(update={"api_key": "secreta"})
    with TestClient(create_app(settings)) as client:
        assert client.get("/health").status_code == 200  # health siempre abierto
        assert client.get("/contratos/C1").status_code == 401
        assert client.get("/contratos/C1", headers={"X-API-Key": "mala"}).status_code == 401
        assert client.get("/contratos/C1", headers={"X-API-Key": "secreta"}).status_code == 200


# --- Scoring ---------------------------------------------------------------------------------


def test_puntuar_razones_solo_top_y_orden_estable():
    from riesgo_contratos.score import PERCENTIL_RAZONES, puntuar

    rng = np.random.default_rng(1)
    n = 400
    data = {f: rng.normal(size=n) for f in FEATURES if f not in CATEGORICAL}
    data |= {c: ["a"] * n for c in CATEGORICAL}
    df = pl.DataFrame(data).with_columns(
        pl.Series("tipo_contrato", rng.choice(["x", "y"], size=n)),
        pl.Series("modalidad_grupo", ["directa"] * n),
        pl.Series("duracion_pactada_dias", [60.0] * n),
        pl.Series("id", range(n)),
    )
    tasas = pl.DataFrame({"tipo_contrato": ["x", "y"], "modalidad_grupo": ["directa"] * 2,
                          "tramo_duracion": ["31-90"] * 2, "tasa_esperada": [0.1, 0.5]})
    art = ModelArtifacts(_booster(), _metadata(), tasas)
    out = puntuar(df, art)

    assert out["id"].to_list() == list(range(n))  # el join no reordena filas
    esperado = out["score_prob"] / out["tipo_contrato"].replace_strict({"x": 0.1, "y": 0.5})
    assert np.allclose(out["score_exceso"].to_numpy(), esperado.to_numpy())
    con_razones = out.filter(pl.col("razones_modelo").list.len() > 0)
    assert con_razones.height > 0
    assert (con_razones["percentil_exceso"] >= PERCENTIL_RAZONES).all()
    # Cada fila con razones las recibe de SU propio SHAP (no de otra fila).
    fila = out.sort("percentil_exceso", descending=True).row(0, named=True)
    x = a_matriz_desde(df.filter(pl.col("id") == fila["id"]))
    contrib = art.booster.predict(x, pred_contrib=True)[0, :-1]
    top = FEATURES[int(np.argmax(contrib))]
    from riesgo_contratos.model import ETIQUETAS_FEATURES
    assert fila["razones_modelo"][0] == ETIQUETAS_FEATURES[top]


def a_matriz_desde(df: pl.DataFrame) -> np.ndarray:
    from riesgo_contratos.model import a_matriz
    return a_matriz(df, _metadata().categorias)


def test_pipeline_no_arranca_sin_disco(monkeypatch):
    from riesgo_contratos import pipeline

    monkeypatch.setattr(pipeline.shutil, "disk_usage", lambda _: SimpleNamespace(free=1e9))
    monkeypatch.setattr(pipeline, "ejecutar", lambda *_: pytest.fail("no debía ejecutar pasos"))
    assert pipeline.main([]) == 1


def test_ranking_por_reglas_si_no_hay_modelo_adoptado(tmp_path):
    params = {"desde": "2025-01-01", "hasta": "2025-12-31"}
    with TestClient(create_app(_serving(tmp_path, ranking="reglas"))) as client:
        r = client.get("/ranking", params=params).json()
    assert r["criterio"] == "reglas"
    # Por número de alertas (2, 1, 0), no por el puntaje experimental del modelo (5, 4, 3 -> C1, C3, C2).
    assert [c["score_reglas"] for c in r["contratos"]] == [2, 1, 0]
