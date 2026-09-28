from datetime import UTC, date, datetime

import polars as pl
import pytest

from riesgo_contratos.clean import transform
from riesgo_contratos.ingest import COLUMNS
from riesgo_contratos.quality import run_checks


def raw_row(**overrides: str | None) -> dict[str, str | None]:
    base: dict[str, str | None] = {c: None for c in COLUMNS}
    base.update(
        id_contrato="CO1.PCCNTR.1",
        fecha_de_firma="2024-06-27T00:00:00.000",
        fecha_de_inicio_del_contrato="2024-07-02T00:00:00.000",
        fecha_de_fin_del_contrato="2024-09-01T00:00:00.000",
        duraci_n_del_contrato="2 Mes(es)",
        modalidad_de_contratacion="Contratación directa",
        estado_contrato="Cerrado",
        tipodocproveedor="Cédula de Ciudadanía",
        codigo_de_categoria_principal="V1.80111620",
        valor_del_contrato="5000000.000000",
        dias_adicionados="0",
        es_pyme="No",
    )
    base.update(overrides)
    return base


def run(rows: list[dict]) -> pl.DataFrame:
    raw = pl.DataFrame(rows, schema={c: pl.String for c in COLUMNS}).with_columns(
        pl.lit(datetime(2026, 1, 1, tzinfo=UTC)).alias("_ingested_at")
    )
    return transform(raw.lazy()).collect()


def test_tipado_basico():
    row = run([raw_row()]).row(0, named=True)
    assert row["fecha_firma"] == date(2024, 6, 27)
    assert row["valor_contrato"] == 5_000_000.0
    assert row["dias_adicionados"] == 0
    assert row["es_pyme"] is False
    assert row["dias_firma_a_inicio"] == 5
    assert row["duracion_calendario_dias"] == 61
    assert row["unspsc_segmento"] == "80" and row["unspsc_familia"] == "8011"
    assert row["proveedor_persona_natural"] is True


@pytest.mark.parametrize(
    ("texto", "esperado"),
    [("359 Dia(s)", 359.0), ("2 Semana(s)", 14.0), ("1 Año(s)", 365.25), ("48 Hora(s)", 2.0)],
)
def test_duracion_a_dias(texto, esperado):
    assert run([raw_row(duraci_n_del_contrato=texto)])["duracion_pactada_dias"][0] == pytest.approx(
        esperado
    )


def test_duracion_desconocida_se_marca():
    df = run([raw_row(duraci_n_del_contrato="3 Lustros")])
    assert df["duracion_pactada_dias"][0] is None
    assert df["flag_duracion_no_parseable"][0] is True


@pytest.mark.parametrize(
    ("modalidad", "grupo", "no_competitiva"),
    [
        ("Contratación directa", "directa", True),
        ("Contratación Directa (con ofertas)", "directa_con_ofertas", False),
        ("Contratación régimen especial (con ofertas)", "regimen_especial_con_ofertas", False),
        ("Seleccion Abreviada Menor Cuantia Sin Manifestacion Interes", "seleccion_abreviada", False),
        ("Licitación pública Obra Publica", "licitacion", False),
        ("Algo nuevo", "otra", False),
    ],
)
def test_modalidad_grupo(modalidad, grupo, no_competitiva):
    df = run([raw_row(modalidad_de_contratacion=modalidad)])
    assert df["modalidad_grupo"][0] == grupo
    assert df["modalidad_no_competitiva"][0] is no_competitiva


def test_estado_normalizado():
    assert run([raw_row(estado_contrato=" Terminado ")])["estado_contrato"][0] == "terminado"


def test_banderas_de_calidad():
    df = run([
        raw_row(
            valor_del_contrato="0",
            fecha_de_inicio_del_contrato="2024-09-01T00:00:00.000",
            fecha_de_fin_del_contrato="2024-07-01T00:00:00.000",
        )
    ])
    assert df["flag_valor_no_positivo"][0] is True
    assert df["flag_fin_antes_inicio"][0] is True


@pytest.mark.parametrize(
    ("modalidad", "valor", "sobre_tope", "inverosimil"),
    [
        ("Mínima cuantía", "100000000", False, False),  # 76,9 SMMLV de 2024
        ("Mínima cuantía", "200000000", True, False),  # 153,8 SMMLV
        ("Contratación directa", "200000000", False, False),  # el tope solo aplica a mínima cuantía
        ("Contratación directa", "2e13", False, True),
    ],
)
def test_banderas_de_valor(modalidad, valor, sobre_tope, inverosimil):
    df = run([raw_row(modalidad_de_contratacion=modalidad, valor_del_contrato=valor)])
    assert df["flag_minima_cuantia_sobre_tope"][0] is sobre_tope
    assert df["flag_valor_inverosimil"][0] is inverosimil
    assert df["flag_valor_no_confiable"][0] is (sobre_tope or inverosimil)


def test_deduplicacion_conserva_version_mas_reciente():
    df = run([
        raw_row(ultima_actualizacion="2024-01-01T00:00:00.000", valor_del_contrato="1"),
        raw_row(ultima_actualizacion="2025-01-01T00:00:00.000", valor_del_contrato="2"),
        raw_row(ultima_actualizacion=None, valor_del_contrato="3"),
    ])
    assert df.height == 1
    assert df["valor_contrato"][0] == 2.0


def test_quality_falla_si_falta_smmlv_del_anio():
    df = run([raw_row(fecha_de_firma="2031-01-15T00:00:00.000")])
    failed = {r.name for r in run_checks(df) if not r.passed and r.severity == "error"}
    assert "anio_sin_smmlv" in failed


def test_quality_detecta_duplicados_y_pasa_en_datos_limpios():
    clean = run([raw_row(id_contrato="a"), raw_row(id_contrato="b")])
    assert all(r.passed for r in run_checks(clean) if r.severity == "error")

    duplicated = pl.concat([clean, clean])
    failed = {r.name for r in run_checks(duplicated) if not r.passed}
    assert "id_contrato_duplicado" in failed
