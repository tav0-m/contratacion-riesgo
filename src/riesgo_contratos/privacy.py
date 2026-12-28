"""Seudonimización de identificadores de proveedores para salidas publicables.

HMAC-SHA256 con una sal secreta (RC_PSEUDO_SALT): el mismo documento produce siempre el mismo
seudónimo (se pueden seguir patrones), pero sin la sal no se puede revertir por fuerza bruta
sobre el espacio de cédulas.
"""

from __future__ import annotations

import hashlib
import hmac
from importlib import resources

import polars as pl

# Figuras colectivas en el nombre (sobre texto en minúsculas y sin tildes).
FIGURA_COLECTIVA = (
    r"consorcio|union\s+temp|\bu\.?\s?t\b|\bs\.?\s?a\.?\s?s\b|\bs\.?\s?a\b|\bltda|limitada"
    r"|\by cia\b|fundaci|asociaci|corporaci|cooperativ|\bjunta\b|municipio|alcaldia|gobernacion"
    r"|departamento de|\be\.?\s?s\.?\s?e\b|\be\.?\s?s\.?\s?p\b|hospital|universidad|instituto"
    r"|cabildo|resguardo|sindicat|federacion|promesa de sociedad"
)


class SaltMissingError(RuntimeError):
    pass


def pseudonimo(documento: str | None, salt: str) -> str | None:
    if documento is None:
        return None
    digest = hmac.new(salt.encode(), documento.encode(), hashlib.sha256).hexdigest()
    return f"prov_{digest[:12]}"


def _plegar(expr: pl.Expr) -> pl.Expr:
    """Minúsculas y sin tildes, para comparar nombres."""
    return expr.fill_null("").str.to_lowercase().str.replace_many(
        ["á", "é", "í", "ó", "ú", "ü", "ñ"], ["a", "e", "i", "o", "u", "u", "n"]
    )


def _nombres_frecuentes() -> pl.Series:
    texto = resources.files(__package__).joinpath("nombres_frecuentes.txt").read_text("utf-8")
    return pl.Series([p for p in texto.splitlines() if p and not p.startswith("#")])


def posible_persona(documento: pl.Expr, nombre: pl.Expr) -> pl.Expr:
    """True si el proveedor podría ser una persona aunque la fuente no lo declare así.

    SECOP registra personas con tipo de documento "NIT", "Otro" o "No Definido". Ante la duda se
    oculta. Un proveedor queda visible solo si su nombre indica una figura colectiva, o si su NIT
    tiene forma de empresa y su nombre no está compuesto solo por nombres y apellidos comunes.
    """
    plano = _plegar(nombre)
    palabras = plano.str.extract_all(r"[a-z]+")
    nombre_de_persona = palabras.list.len().is_between(2, 5) & palabras.list.eval(
        pl.element().is_in(_nombres_frecuentes().implode())
    ).list.all()
    return ~plano.str.contains(FIGURA_COLECTIVA) & (
        ~nit_de_empresa(documento) | nombre_de_persona
    )


def nit_de_empresa(documento: pl.Expr) -> pl.Expr:
    """NIT de persona jurídica: 9 dígitos que empiezan por 8 o 9, más el de verificación."""
    return documento.fill_null("").str.replace_all(r"\D", "").str.contains(r"^[89]\d{8,9}$")


def seudonimizar_proveedores(df: pl.DataFrame, salt: str | None) -> pl.DataFrame:
    """Oculta la identidad de las personas naturales, declaradas o posibles.

    - Persona declarada (cédula, pasaporte...): seudónimo y "[persona natural]".
    - Posible persona (ver `posible_persona`): seudónimo y "[identidad reservada]".
    - Empresas y entidades: visibles, porque su contratación con el Estado es pública. Si su
      documento no es un NIT de empresa (p. ej. la cédula del representante de un consorcio), el
      nombre se muestra pero el documento se seudonimiza.
    """
    if not salt:
        raise SaltMissingError(
            "Define RC_PSEUDO_SALT en .env (valor aleatorio largo) antes de publicar resultados."
        )
    doc, nombre = pl.col("documento_proveedor"), pl.col("nombre_proveedor")
    natural = pl.col("proveedor_persona_natural").fill_null(True)
    ocultar_doc = natural | posible_persona(doc, nombre) | ~nit_de_empresa(doc)
    # Un HMAC por documento único (no por fila): escala a millones de contratos. Los textos sin
    # número ("No Definido") quedan nulos: un seudónimo común los haría parecer un solo proveedor.
    docs = df.filter(ocultar_doc & doc.str.contains(r"\d"))["documento_proveedor"].unique()
    seudo = doc.replace_strict(
        {d: pseudonimo(d, salt) for d in docs}, default=None, return_dtype=pl.String
    )
    return df.with_columns(
        pl.when(ocultar_doc).then(seudo).otherwise(doc).alias("documento_proveedor"),
        pl.when(natural).then(pl.lit("[persona natural]"))
        .when(posible_persona(doc, nombre)).then(pl.lit("[identidad reservada]"))
        .otherwise(nombre)
        .alias("nombre_proveedor"),
    )
