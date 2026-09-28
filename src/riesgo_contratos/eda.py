"""Análisis exploratorio reproducible sobre la capa staging.

Genera en reports/eda/:
- metricas.json: cifras clave (fuente de verdad para el README)
- 01..04 *.png: gráficos estáticos

Regla: todo agregado monetario excluye flag_valor_no_confiable (ver clean.py).

Uso:
    python -m riesgo_contratos.eda
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl
from matplotlib.ticker import FuncFormatter, PercentFormatter

from .config import Settings
from .normativa import RESTRICCIONES_ELECTORALES

logger = logging.getLogger(__name__)

# Paleta de referencia (modo claro): slots categóricos 1-2, superficie y tintas de texto.
SERIES_1 = "#2a78d6"
SERIES_2 = "#eb6834"
SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
SHADE = "#f0efec"

MODALIDAD_LABELS = {
    "directa": "Directa",
    "regimen_especial": "Régimen especial",
    "minima_cuantia": "Mínima cuantía",
    "seleccion_abreviada": "Selección abreviada",
    "directa_con_ofertas": "Directa (con ofertas)",
    "regimen_especial_con_ofertas": "Rég. especial (con ofertas)",
    "licitacion": "Licitación",
    "concurso_meritos": "Concurso de méritos",
    "enajenacion": "Enajenación",
}


def setup_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.size": 10,
        "text.color": TEXT_PRIMARY,
        "axes.labelcolor": TEXT_SECONDARY,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "legend.frameon": False,
    })


def miles(x: float) -> str:
    """Separador de miles con punto, como se escribe en Colombia."""
    return f"{x:,.0f}".replace(",", ".")


def title(fig: plt.Figure, text: str, subtitle: str) -> None:
    fig.text(0.01, 0.98, text, fontsize=13, fontweight="bold", va="top")
    fig.text(0.01, 0.925, subtitle, fontsize=9.5, color=TEXT_SECONDARY, va="top")


def compute_metrics(df: pl.DataFrame) -> dict:
    fiable = df.filter(~pl.col("flag_valor_no_confiable") & (pl.col("valor_contrato") > 0))
    total_raw = df["valor_contrato"].sum()
    top = df["valor_contrato"].sort(descending=True)

    modalidad = (
        df.group_by("modalidad_grupo")
        .agg(
            n=pl.len(),
            pct_con_adiciones=(pl.col("dias_adicionados") > 0).mean(),
            pct_modificado=(pl.col("estado_contrato") == "modificado").mean(),
        )
        .join(
            fiable.group_by("modalidad_grupo").agg(
                valor=pl.col("valor_contrato").sum(), mediana=pl.col("valor_contrato").median()
            ),
            on="modalidad_grupo",
            how="left",
        )
        .with_columns(
            pct_contratos=pl.col("n") / pl.col("n").sum(),
            pct_valor=pl.col("valor") / pl.col("valor").sum(),
        )
        .sort("n", descending=True)
    )

    por_mes_orden = (
        df.filter(pl.col("orden").is_in(["Territorial", "Nacional"]))
        .group_by("anio_firma", "mes_firma", "orden")
        .agg(n=pl.len(), interadministrativos=pl.col("es_interadministrativo").sum())
        .sort("anio_firma", "mes_firma", "orden")
    )

    # Ley de Garantías 2023: jul-oct 2023 (ventana completa) vs. mismos meses de 2024.
    def ventana(anio: int) -> pl.DataFrame:
        return (
            por_mes_orden.filter((pl.col("anio_firma") == anio) & pl.col("mes_firma").is_between(7, 10))
            .group_by("orden")
            .agg(pl.col("n").mean(), pl.col("interadministrativos").mean())
        )

    garantias = ventana(2023).join(ventana(2024), on="orden", suffix="_2024")
    ley_garantias = {
        r["orden"]: {
            "cambio_contratos": r["n"] / r["n_2024"] - 1,
            "cambio_interadministrativos": r["interadministrativos"] / r["interadministrativos_2024"] - 1,
        }
        for r in garantias.iter_rows(named=True)
    }

    concentracion = (
        fiable.group_by("codigo_entidad", "documento_proveedor")
        .agg(v=pl.col("valor_contrato").sum())
        .with_columns(share=pl.col("v") / pl.col("v").sum().over("codigo_entidad"))
        .group_by("codigo_entidad")
        .agg(top_share=pl.col("share").max(), n_prov=pl.len())
        .filter(pl.col("n_prov") >= 20)
    )

    personas = df.group_by("proveedor_persona_natural").agg(
        n=pl.len(), valor=pl.col("valor_contrato").filter(~pl.col("flag_valor_no_confiable")).sum()
    )
    pn = personas.filter(pl.col("proveedor_persona_natural"))

    return {
        "contratos": df.height,
        "periodo": f"{df['fecha_firma'].min()} a {df['fecha_firma'].max()}",
        "valor": {
            "suma_ingenua_billones_cop": total_raw / 1e12,
            "pct_valor_top1": top.head(1).sum() / total_raw,
            "pct_valor_top10": top.head(10).sum() / total_raw,
            "contratos_valor_no_confiable": int(df["flag_valor_no_confiable"].sum()),
            "minima_cuantia_sobre_tope": int(df["flag_minima_cuantia_sobre_tope"].sum()),
            "suma_fiable_billones_cop": fiable["valor_contrato"].sum() / 1e12,
            "percentiles_millones_cop": {
                f"p{int(q * 100)}": fiable["valor_contrato"].quantile(q) / 1e6
                for q in (0.25, 0.5, 0.75, 0.99)
            },
        },
        "persona_natural": {
            "pct_contratos": pn["n"].item() / df.height,
            "pct_valor_fiable": pn["valor"].item() / personas["valor"].sum(),
        },
        "concentracion_entidades_20+_proveedores": {
            "entidades": concentracion.height,
            "mediana_cuota_proveedor_top": concentracion["top_share"].median(),
            "pct_entidades_top_mayor_50": (concentracion["top_share"] > 0.5).mean(),
        },
        "proxy_adiciones_por_anio": {
            str(r["anio_firma"]): r["pct"]
            for r in df.group_by("anio_firma")
            .agg(pct=(pl.col("dias_adicionados") > 0).mean())
            .sort("anio_firma")
            .iter_rows(named=True)
        },
        "ley_garantias_jul_oct_2023_vs_2024": ley_garantias,
        "proxy_adiciones_por_anio_y_orden": df.filter(pl.col("orden").is_in(["Territorial", "Nacional"]))
        .group_by("anio_firma", "orden")
        .agg(pct=(pl.col("dias_adicionados") > 0).mean())
        .sort("anio_firma", "orden")
        .to_dicts(),
        "modalidad": modalidad.to_dicts(),
        "por_mes_orden": por_mes_orden.to_dicts(),
    }


def _month_pos(d: date, y0: int) -> float:
    """Posición continua en el eje de meses (0 = enero de y0)."""
    return (d.year - y0) * 12 + (d.month - 1) + (d.day - 1) / 30.5


def plot_ley_garantias(por_mes_orden: pl.DataFrame, out: Path) -> None:
    y0 = int(por_mes_orden["anio_firma"].min())
    n_months = int(por_mes_orden.select(pl.len().over("orden")).max().item())
    idx = list(range(n_months))
    labels = [f"{y0 + i // 12}-{i % 12 + 1:02d}" for i in idx]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.6), sharex=True)
    fig.subplots_adjust(top=0.83, hspace=0.3, left=0.1, right=0.98, bottom=0.08)
    title(
        fig,
        "La Ley de Garantías se ve en los datos: experimento natural",
        "Antes de cada elección, las entidades territoriales no pueden firmar convenios "
        "interadministrativos (art. 38, Ley 996).\nJul–oct 2023 vs. 2024: convenios −87% en "
        "territoriales (−58% en nacionales, a menudo su contraparte), tras una avalancha el mes "
        "previo.",
    )
    for r in RESTRICCIONES_ELECTORALES:
        if not r.solo_territoriales:
            continue
        a, b = _month_pos(r.inicio, y0), min(_month_pos(r.fin, y0), n_months - 0.5)
        if a > n_months:
            continue
        for ax in (ax1, ax2):
            ax.axvspan(a, b, color=SHADE, zorder=0, lw=0)
        ax1.text((a + b) / 2, 0.97, "restricción\nart. 38", transform=ax1.get_xaxis_transform(),
                 ha="center", va="top", fontsize=8, color=TEXT_SECONDARY)

    series = (("Territorial", SERIES_1, "Entidades territoriales"),
              ("Nacional", SERIES_2, "Entidades nacionales"))
    for orden, color, label in series:
        s = por_mes_orden.filter(pl.col("orden") == orden).sort("anio_firma", "mes_firma")
        ax1.plot(idx, s["n"], color=color, lw=2, marker="o", ms=3.5, label=label)
        ax2.plot(idx, s["interadministrativos"], color=color, lw=2, marker="o", ms=3.5)

    ax1.set_ylabel("Contratos\nfirmados")
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:.0f} mil" if v else "0"))
    ax1.set_ylim(0, None)
    ax2.legend(*ax1.get_legend_handles_labels(), loc="upper center", ncol=2)
    ax2.set_ylabel("Convenios\ninteradministrativos")
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: miles(v)))
    ax2.set_ylim(0, None)
    ax2.set_xticks(idx[::3], labels[::3], fontsize=8.5)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_modalidad(modalidad: pl.DataFrame, out: Path) -> None:
    m = modalidad.filter(pl.col("modalidad_grupo") != "enajenacion").sort("n")
    labels = [MODALIDAD_LABELS.get(g, g) for g in m["modalidad_grupo"]]
    y = range(m.height)
    h = 0.38
    fig, ax = plt.subplots(figsize=(10, 5.6))
    fig.subplots_adjust(top=0.84, left=0.24, right=0.97, bottom=0.08)
    title(
        fig,
        "Cuántos contratos vs. cuánto dinero, por modalidad",
        "La contratación directa es el 77% de los contratos y el 33% del valor; los procesos "
        "competitivos\nconcentran pocos contratos de alto valor. El valor excluye contratos con "
        "datos no confiables.",
    )
    ax.barh([i + h / 2 + 0.02 for i in y], m["pct_contratos"], height=h, color=SERIES_1,
            label="% de contratos")
    ax.barh([i - h / 2 - 0.02 for i in y], m["pct_valor"], height=h, color=SERIES_2,
            label="% del valor")
    for i, (pc, pv) in enumerate(zip(m["pct_contratos"], m["pct_valor"], strict=True)):
        ax.text(pc + 0.005, i + h / 2 + 0.02, f"{pc:.1%}", va="center", fontsize=8,
                color=TEXT_SECONDARY)
        ax.text(pv + 0.005, i - h / 2 - 0.02, f"{pv:.1%}", va="center", fontsize=8,
                color=TEXT_SECONDARY)
    ax.set_yticks(list(y), labels)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_distribucion_valor(df: pl.DataFrame, out: Path) -> None:
    v = (
        df.filter(~pl.col("flag_valor_no_confiable") & (pl.col("valor_contrato") > 0))
        .select((pl.col("valor_contrato") / 1e6).log10().alias("log_m"))["log_m"]
    )
    fig, ax = plt.subplots(figsize=(10, 4.8))
    fig.subplots_adjust(top=0.8, left=0.08, right=0.97, bottom=0.13)
    title(
        fig,
        "Distribución del valor de los contratos (escala logarítmica)",
        "La mitad de los contratos vale menos de ~19 millones COP, pero la cola derecha abarca "
        "4 órdenes de magnitud:\nlos modelos deben usar log(valor) y comparaciones contra "
        "contratos similares, no el valor bruto.",
    )
    # Rango visible 100 mil COP – ~316.000 M COP; fuera quedan <0,1% de los contratos.
    ax.hist(v, bins=130, range=(-1, 5.5), color=SERIES_1, edgecolor=SURFACE, linewidth=0.3)
    for q, lbl in ((0.5, "mediana"), (0.99, "p99")):
        val = v.quantile(q)
        ax.axvline(val, color=TEXT_SECONDARY, lw=1, ls="--")
        ax.text(val, ax.get_ylim()[1] * 0.95, f" {lbl}: {miles(10**val)} M", fontsize=8.5,
                color=TEXT_SECONDARY, va="top")
    ax.set_xlim(-1, 5.5)
    ax.set_xticks(list(range(-1, 6)), ["100 mil", "1 M", "10 M", "100 M", "1.000 M",
                                       "10.000 M", "100.000 M"])
    ax.set_xlabel("Valor del contrato (COP)")
    ax.set_ylabel("Contratos")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda val, _: f"{val / 1000:.0f} mil" if val else "0"))
    ax.grid(axis="x", visible=False)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_adiciones(modalidad: pl.DataFrame, out: Path) -> None:
    m = modalidad.filter(pl.col("n") >= 1000).sort("pct_con_adiciones")
    labels = [MODALIDAD_LABELS.get(g, g) for g in m["modalidad_grupo"]]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    fig.subplots_adjust(top=0.8, left=0.24, right=0.95, bottom=0.08)
    title(
        fig,
        "Contratos con días adicionados, por modalidad",
        "Las adiciones dependen mucho de la complejidad del contrato (licitaciones y concursos): "
        "usarlas como\netiqueta de 'riesgo' sin controlar por tipo de contrato mediría "
        "complejidad, no irregularidad.",
    )
    ax.barh(labels, m["pct_con_adiciones"], color=SERIES_1, height=0.6)
    for i, p in enumerate(m["pct_con_adiciones"]):
        ax.text(p + 0.005, i, f"{p:.1%}", va="center", fontsize=8.5, color=TEXT_SECONDARY)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", visible=False)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = Settings()
    if not settings.staging_path.exists():
        logger.error("No existe %s. Ejecuta primero riesgo_contratos.clean", settings.staging_path)
        return 1

    df = pl.read_parquet(settings.staging_path)
    out_dir = settings.reports_dir / "eda"
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics = compute_metrics(df)
    (out_dir / "metricas.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )

    setup_style()
    modalidad = pl.DataFrame(metrics["modalidad"])
    plot_ley_garantias(pl.DataFrame(metrics["por_mes_orden"]), out_dir / "01_ley_de_garantias.png")
    plot_modalidad(modalidad, out_dir / "02_modalidad_contratos_vs_valor.png")
    plot_distribucion_valor(df, out_dir / "03_distribucion_valor.png")
    plot_adiciones(modalidad, out_dir / "04_adiciones_por_modalidad.png")
    logger.info("EDA -> %s", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
