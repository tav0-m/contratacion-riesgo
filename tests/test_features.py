from datetime import date

import polars as pl
import pytest
from helpers import raw_row, run

from riesgo_contratos.evaluation import diversificar, etiquetas, metricas_top_k
from riesgo_contratos.features import build_features, prior_window
from riesgo_contratos.ingest_procesos import COLUMNS as PROCESO_COLUMNS
from riesgo_contratos.privacy import SaltMissingError, pseudonimo, seudonimizar_proveedores
from riesgo_contratos.rules import REGLAS, aplicar_reglas

WARMUP_END = date(2023, 12, 31)
TRAIN_END = date(2024, 12, 31)


def contrato(i: int, fecha: str, **kw: str | None) -> dict:
    base = {
        "id_contrato": f"C{i}",
        "proceso_de_compra": f"P{i}",
        "fecha_de_firma": f"{fecha}T00:00:00.000",
        "fecha_de_inicio_del_contrato": f"{fecha}T00:00:00.000",
        "codigo_entidad": "E1",
        "documento_proveedor": "1000001",
        "orden": "Nacional",
    }
    base.update(kw)
    return raw_row(**base)


def proceso(contrato_raw: dict, **kw: str | None) -> dict:
    """Proceso con las mismas condiciones que el contrato, salvo que se indique otra cosa."""
    cantidad, unidad = contrato_raw["duraci_n_del_contrato"].split(" ")
    base = {"id_del_portafolio": contrato_raw["proceso_de_compra"],
            "precio_base": contrato_raw["valor_del_contrato"], "duracion": cantidad,
            "unidad_de_duracion": unidad, "respuestas_al_procedimiento": "0",
            "proveedores_unicos_con": "0", "adjudicado": "No",
            "fecha_de_publicacion_del": contrato_raw["fecha_de_firma"]}
    return base | kw


def features(rows: list[dict], procesos: list[dict] | None = None) -> pl.DataFrame:
    if procesos is None:
        procesos = [proceso(r) for r in rows]
    lf = pl.LazyFrame(procesos, schema=dict.fromkeys(PROCESO_COLUMNS, pl.String))
    return build_features(run(rows), lf, WARMUP_END, TRAIN_END).sort("id_contrato")


def test_prorroga_no_altera_las_features():
    """SECOP reescribe valor, duración y fecha de fin al prorrogar: nada de eso debe entrar."""
    original = contrato(1, "2024-03-01", valor_del_contrato="10000000",
                        duraci_n_del_contrato="4 Mes(es)")
    prorrogado = original | {"valor_del_contrato": "20000000", "duraci_n_del_contrato": "8 Mes(es)",
                             "fecha_de_fin_del_contrato": "2024-12-31T00:00:00.000",
                             "dias_adicionados": "120", "estado_contrato": "Modificado"}
    p = [proceso(original)]
    antes, despues = features([original], p), features([prorrogado], p)
    solo_registro = ["valor_contrato", "dias_adicionados"]
    assert antes.drop(solo_registro).equals(despues.drop(solo_registro))
    assert despues["valor_fiable"][0] == 10_000_000
    assert despues["duracion_pactada_dias"][0] == pytest.approx(4 * 30.4375)


def test_sin_proceso_queda_nulo_en_vez_de_usar_el_contrato():
    df = features([contrato(1, "2024-03-01")], procesos=[])
    assert df["valor_fiable"][0] is None and df["duracion_pactada_dias"][0] is None


def test_proceso_repetido_usa_el_adjudicado():
    c = contrato(1, "2024-03-01")
    df = features([c], [proceso(c, precio_base="1"),
                        proceso(c, precio_base="7", adjudicado="Si", unidad_de_duracion="día(s)")])
    assert df.height == 1 and df["valor_original"][0] == 7
    assert df["duracion_pactada_dias"][0] == 2


def test_precio_base_se_reparte_entre_los_contratos_del_proceso():
    a = contrato(1, "2024-03-01", proceso_de_compra="P")
    b = contrato(2, "2024-04-01", proceso_de_compra="P")
    df = features([a, b], [proceso(a, precio_base="900")])
    assert df["valor_original"].to_list() == [450, 450]


def test_historial_solo_cuenta_12_meses():
    df = features([contrato(1, "2024-01-10"), contrato(2, "2025-01-09"), contrato(3, "2025-01-10")])
    # El de 2025-01-09 ve al de hace 365 días; el del día siguiente ya no, pero ve al anterior.
    assert df["prov_prev_n"].to_list() == [0, 1, 1]
    lejos = features([contrato(1, "2024-01-10"), contrato(2, "2025-06-01")])
    assert lejos["prov_prev_n"].to_list() == [0, 0]
    assert lejos["proveedor_nuevo"].to_list() == [True, True]


# --- Anti-fuga -----------------------------------------------------------------------------


def test_prior_window_excluye_mismo_dia_y_futuro():
    lf = pl.LazyFrame(
        {
            "k": ["a", "a", "a", "a", "b"],
            "fecha_firma": [
                date(2024, 1, 1),
                date(2024, 1, 1),
                date(2024, 1, 2),
                date(2024, 1, 3),
                date(2024, 1, 1),
            ],
            "v": [1, 1, 5, 7, 100],
        }
    )
    out = prior_window(lf, ["k"], {"n": pl.len(), "v": pl.col("v").sum()}, prefix="p_")
    got = out.collect().sort("k", "fecha_firma")
    assert got.filter(pl.col("k") == "a")["p_n"].to_list() == [0, 2, 3]
    assert got.filter(pl.col("k") == "a")["p_v"].to_list() == [0, 2, 7]
    assert got.filter(pl.col("k") == "b")["p_n"].to_list() == [0]


def test_historia_de_proveedor_solo_usa_el_pasado():
    df = features(
        [
            contrato(1, "2024-03-01"),
            contrato(2, "2024-03-01"),  # mismo día: no se ven entre sí
            contrato(3, "2024-05-01"),
        ]
    )
    assert df["proveedor_nuevo"].to_list() == [True, True, False]
    assert df["par_prev_n"].to_list() == [0, 0, 2]


def test_proveedor_nuevo_es_null_durante_warmup_y_con_documento_invalido():
    df = features(
        [
            contrato(1, "2023-05-01"),
            contrato(2, "2024-05-01", documento_proveedor="No Definido"),
        ]
    )
    assert df["proveedor_nuevo"].to_list() == [None, None]


def test_estadisticas_de_pares_no_ven_el_periodo_de_test():
    train = [contrato(i, "2024-02-01", valor_del_contrato="10000000") for i in range(40)]
    test_normal = contrato(100, "2025-02-01", valor_del_contrato="10000000")
    base = features([*train, test_normal]).filter(pl.col("id_contrato") == "C100")
    # Agregar contratos gigantes en 2025 no debe mover la mediana de pares del contrato de test.
    gigantes = [contrato(200 + i, "2025-03-01", valor_del_contrato="9e11") for i in range(40)]
    con_gigantes = features([*train, test_normal, *gigantes]).filter(
        pl.col("id_contrato") == "C100"
    )
    assert base["peer_mediana"][0] == pytest.approx(7.0)
    assert con_gigantes["peer_mediana"][0] == pytest.approx(base["peer_mediana"][0])


def test_cuota_proveedor_requiere_historia_minima_de_la_entidad():
    pocos = [contrato(i, "2024-02-01") for i in range(5)] + [contrato(99, "2024-06-01")]
    assert (
        features(pocos).filter(pl.col("id_contrato") == "C99")["cuota_proveedor_previa"][0] is None
    )

    muchos = [contrato(i, "2024-02-01") for i in range(25)] + [contrato(99, "2024-06-01")]
    cuota = features(muchos).filter(pl.col("id_contrato") == "C99")["cuota_proveedor_previa"][0]
    assert cuota == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("orden", "fecha", "esperado"),
    [
        ("Territorial", "2023-06-10", True),  # 19 días antes del 29-jun-2023 (art. 38)
        ("Nacional", "2023-06-10", False),  # el art. 38 solo aplica a territoriales
        ("Territorial", "2023-05-01", False),  # 59 días antes: fuera de la ventana previa
        ("Territorial", "2023-07-15", False),  # ya dentro de la restricción, no antes
        ("Territorial", "2025-10-20", True),  # 19 días antes del 8-nov-2025
    ],
)
def test_firma_pre_restriccion(orden, fecha, esperado):
    assert features([contrato(1, fecha, orden=orden)])["firma_pre_restriccion"][0] is esperado


def test_proveedor_tipo():
    df = features(
        [
            contrato(1, "2024-03-01", nit_entidad="800111222", codigo_entidad="E1"),
            # Proveedor cuyo NIT (con dígito de verificación) es el de una entidad compradora.
            contrato(2, "2024-03-01", documento_proveedor="8001112221", tipodocproveedor="NIT"),
            contrato(
                3,
                "2024-03-01",
                documento_proveedor="9001234567",
                tipodocproveedor="NIT",
                proveedor_adjudicado="Consorcio Vías 2024",
            ),
            contrato(
                4,
                "2024-03-01",
                documento_proveedor="9007654321",
                tipodocproveedor="NIT",
                proveedor_adjudicado="Construcciones SAS",
            ),
            contrato(
                5,
                "2024-03-01",
                documento_proveedor="9007654322",
                tipodocproveedor="NIT",
                justificacion_modalidad_de="Contratos o convenios Interadministrativos",
            ),
        ]
    )
    assert df["proveedor_tipo"].to_list() == [
        "persona_natural",
        "entidad_publica",
        "consorcio_ut",
        "persona_juridica",
        "entidad_publica",
    ]


def test_contratos_gemelos():
    df = features(
        [
            contrato(1, "2024-03-01", valor_del_contrato="1000000"),
            contrato(2, "2024-03-01", valor_del_contrato="1000000"),
            contrato(3, "2024-03-01", valor_del_contrato="2000000"),
            contrato(4, "2024-03-02", valor_del_contrato="1000000"),
        ]
    )
    assert df["n_gemelos"].to_list() == [1, 1, 0, 0]


# --- Reglas --------------------------------------------------------------------------------


def test_reglas_nulls_no_activan_y_razones_explican_el_score():
    df = pl.DataFrame(
        {
            "modalidad_no_competitiva": [True, True],
            "valor_sobre_p90_pares": [True, None],
            "valor_vs_pares_log10": [1.0, None],
            "proveedor_nuevo": [None, None],
            "cuota_proveedor_previa": [None, None],
            "firma_pre_restriccion": [False, False],
            "inicio_antes_de_firma": [False, None],
            "flag_valor_no_confiable": [False, False],
            "firma_fin_de_anio": [False, False],
            "proveedor_tipo": ["persona_juridica", None],
            "n_gemelos": [0, None],
        }
    )
    out = aplicar_reglas(df)
    assert out["score_reglas"].to_list() == [2, 0]
    assert out["razones"][0].to_list() == ["directa_valor_atipico", "valor_5x_pares"]
    assert out["razones"][1].to_list() == []
    assert len({r.nombre for r in REGLAS}) == len(REGLAS)


# --- Evaluación ----------------------------------------------------------------------------


def test_etiqueta_de_sancion_ignora_registros_sin_sancion():
    df = pl.DataFrame(
        {
            "id_contrato": ["a", "b"],
            "dias_adicionados": [0, 60],
            "duracion_pactada_dias": [100.0, 100.0],
            "tipo_contrato": ["x", "x"],
            "modalidad_grupo": ["m", "m"],
        }
    )
    sanciones = pl.DataFrame(
        {"id_contrato": ["a", "b"], "tipo_de_sancion": ["No Definido", "Multa"],
        "estado": ["Publicado", "Publicado"]}
    )
    out = etiquetas(df, sanciones)
    assert out["y_sancion"].to_list() == [False, True]
    assert out["y_prorroga"].to_list() == [False, True]
    assert out["tasa_estrato_prorroga"].to_list() == [0.5, 0.5]


def test_metricas_top_k_lift_estratificado():
    # 4 contratos; el ranking pone primero a los 2 positivos de un estrato con tasa 0.5.
    ranked = pl.DataFrame(
        {
            "y_sancion": [True, False, False, False],
            "y_prorroga": [True, True, False, False],
            "tasa_estrato_prorroga": [0.5, 0.5, 0.5, 0.5],
        }
    )
    m = metricas_top_k(ranked, ks=(2,))[0]
    assert m["sancion_aciertos"] == 1 and m["sancion_esperados_azar"] == pytest.approx(0.5)
    assert m["prorroga_precision"] == 1.0
    assert m["prorroga_lift"] == pytest.approx(2.0)
    assert m["prorroga_lift_estratificado"] == pytest.approx(2.0)


# --- Privacidad ----------------------------------------------------------------------------


def test_seudonimo_determinista_y_dependiente_de_la_sal():
    assert pseudonimo("123456", "s1") == pseudonimo("123456", "s1")
    assert pseudonimo("123456", "s1") != pseudonimo("123456", "s2")
    assert pseudonimo(None, "s1") is None


def test_seudonimiza_solo_personas_naturales_y_exige_sal():
    df = pl.DataFrame(
        {
            "documento_proveedor": ["123456", "900123456"],
            "nombre_proveedor": ["JUAN PEREZ", "EMPRESA SAS"],
            "proveedor_persona_natural": [True, False],
        }
    )
    out = seudonimizar_proveedores(df, "sal")
    assert out["nombre_proveedor"].to_list() == ["[persona natural]", "EMPRESA SAS"]
    assert out["documento_proveedor"][0].startswith("prov_")
    assert out["documento_proveedor"][1] == "900123456"
    with pytest.raises(SaltMissingError):
        seudonimizar_proveedores(df, None)


def test_oculta_personas_no_declaradas_como_tales():
    casos = [
        # (documento, nombre, nombre esperado, ¿documento visible?)
        ("1065599144", "JOSE GREGORIO MARTINEZ", "[identidad reservada]", False),  # cédula como NIT
        ("53139898", "PAPELERIA MODERNA", "[identidad reservada]", False),  # comercio de persona
        ("900158981", "LUIS GARCÍA GARCIA", "[identidad reservada]", False),  # NIT con forma empresa
        ("No Definido", "DIEGO MEDINA", "[identidad reservada]", False),
        ("901551802", "ACME DE COLOMBIA", "ACME DE COLOMBIA", True),
        ("9015518021", "GARCIA LOPEZ S.A.S", "GARCIA LOPEZ S.A.S", True),
        ("72168047", "CONSORCIO DEG", "CONSORCIO DEG", False),  # cédula del representante
        ("No Definido", "UNIÓN TEMPORAL SALUD", "UNIÓN TEMPORAL SALUD", False),
    ]
    df = pl.DataFrame({
        "documento_proveedor": [c[0] for c in casos],
        "nombre_proveedor": [c[1] for c in casos],
        "proveedor_persona_natural": [False] * len(casos),
    })
    out = seudonimizar_proveedores(df, "sal")
    assert out["nombre_proveedor"].to_list() == [c[2] for c in casos]
    for original, final, caso in zip(
        df["documento_proveedor"], out["documento_proveedor"], casos, strict=True
    ):
        assert (final == original) is caso[3]
    # "No Definido" no se convierte en un seudónimo compartido por proveedores distintos.
    assert out["documento_proveedor"][3] is None and out["documento_proveedor"][7] is None


def test_tramo_duracion_y_estrato():
    df = pl.DataFrame(
        {
            "id_contrato": ["a", "b", "c", "d"],
            "dias_adicionados": [20, 0, 0, None],
            "duracion_pactada_dias": [26.0, 30.0, 200.0, None],
            "tipo_contrato": ["x"] * 4,
            "modalidad_grupo": ["m"] * 4,
        }
    )
    out = etiquetas(
        df,
        pl.DataFrame(
            {"id_contrato": [], "tipo_de_sancion": [], "estado": []}, schema={"id_contrato": pl.String, "tipo_de_sancion": pl.String, "estado": pl.String}
        ),
    )
    assert out["tramo_duracion"].to_list() == ["<=30", "<=30", ">180", "desconocida"]
    # La tasa esperada compara solo contra contratos de duración similar.
    assert out["tasa_estrato_prorroga"].to_list() == [0.5, 0.5, 0.0, 0.0]


def test_diversificar_limita_por_entidad_y_conserva_orden():
    ranked = pl.DataFrame({"codigo_entidad": ["A", "A", "B", "A", "C", "B"], "orden": range(6)})
    out = diversificar(ranked, max_por_entidad=2)
    assert out["orden"].to_list() == [0, 1, 2, 4, 5]
