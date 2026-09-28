"""Parámetros normativos verificados, con su fuente. Único lugar donde viven estas constantes.

Al agregar un año nuevo de datos hay que agregar su SMMLV aquí; quality.py falla si falta.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

# Salario mínimo mensual legal vigente (COP).
# 2026: Decreto 1469 de 2025 (vigente tras decisión del Consejo de Estado, jul-2026).
SMMLV: dict[int, float] = {
    2023: 1_160_000.0,
    2024: 1_300_000.0,
    2025: 1_423_500.0,
    2026: 1_750_905.0,
}

# Ley 1150 de 2007, art. 2 num. 2 lit. b: la menor cuantía va de 280 a 1.000 SMMLV según el
# presupuesto anual de la entidad. Ley 1474 de 2011, art. 94: mínima cuantía = hasta el 10% de la
# menor cuantía. Sin el presupuesto de cada entidad se usa el tope MÁXIMO posible (100 SMMLV):
# la bandera es conservadora (no marca falsos positivos por este motivo; puede omitir casos).
MINIMA_CUANTIA_TOPE_MAX_SMMLV = 100.0

# Umbral de verosimilitud (no normativo): ~2% del Presupuesto General de la Nación en un contrato.
VALOR_INVEROSIMIL_COP = 1e13


@dataclass(frozen=True)
class RestriccionElectoral:
    """Ventana de la Ley 996 de 2005 (Ley de Garantías)."""

    nombre: str
    inicio: date
    fin: date  # día de la elección (o de la segunda vuelta, para el art. 33)
    articulo: str
    solo_territoriales: bool
    alcance: str


# Fuentes: Procuraduría / prensa (2023); Colombia Compra Eficiente, Circular 006 de 2025 (2026);
# Registraduría (segunda vuelta 21-jun-2026).
RESTRICCIONES_ELECTORALES: tuple[RestriccionElectoral, ...] = (
    RestriccionElectoral(
        nombre="territoriales_2023",
        inicio=date(2023, 6, 29),
        fin=date(2023, 10, 29),
        articulo="art. 38 parágrafo",
        solo_territoriales=True,
        alcance="Convenios interadministrativos con ejecución de recursos (entes territoriales)",
    ),
    RestriccionElectoral(
        nombre="congreso_2026",
        inicio=date(2025, 11, 8),
        fin=date(2026, 3, 8),
        articulo="art. 38 parágrafo",
        solo_territoriales=True,
        alcance="Convenios interadministrativos con ejecución de recursos (entes territoriales)",
    ),
    RestriccionElectoral(
        nombre="presidencial_2026",
        inicio=date(2026, 1, 31),
        fin=date(2026, 6, 21),
        articulo="art. 33",
        solo_territoriales=False,
        alcance="Contratación directa de todas las entidades públicas",
    ),
)
