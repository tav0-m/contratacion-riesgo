"""Seudonimización de identificadores de proveedores para salidas publicables.

HMAC-SHA256 con una sal secreta (RC_PSEUDO_SALT): el mismo documento produce siempre el mismo
seudónimo (se pueden seguir patrones), pero sin la sal no se puede revertir por fuerza bruta
sobre el espacio de cédulas.
"""

from __future__ import annotations

import hashlib
import hmac

import polars as pl


class SaltMissingError(RuntimeError):
    pass


def pseudonimo(documento: str | None, salt: str) -> str | None:
    if documento is None:
        return None
    digest = hmac.new(salt.encode(), documento.encode(), hashlib.sha256).hexdigest()
    return f"prov_{digest[:12]}"


def seudonimizar_proveedores(df: pl.DataFrame, salt: str | None) -> pl.DataFrame:
    """Reemplaza documento y nombre del proveedor cuando es persona natural.

    Las personas jurídicas (NIT) se dejan visibles: su contratación con el Estado es pública y
    no son datos personales. Las entidades públicas siempre se dejan visibles.
    """
    if not salt:
        raise SaltMissingError(
            "Define RC_PSEUDO_SALT en .env (valor aleatorio largo) antes de publicar resultados."
        )
    # Un HMAC por documento único (no por fila): escala a millones de contratos.
    docs = (
        df.filter(pl.col("proveedor_persona_natural"))["documento_proveedor"]
        .drop_nulls().unique().to_list()
    )
    seudo = pl.col("documento_proveedor").replace_strict(
        {d: pseudonimo(d, salt) for d in docs}, default=None, return_dtype=pl.String
    )
    natural = pl.col("proveedor_persona_natural")
    return df.with_columns(
        pl.when(natural).then(seudo).otherwise(pl.col("documento_proveedor")).alias(
            "documento_proveedor"
        ),
        pl.when(natural).then(pl.lit("[persona natural]")).otherwise(pl.col("nombre_proveedor"))
        .alias("nombre_proveedor"),
    )
