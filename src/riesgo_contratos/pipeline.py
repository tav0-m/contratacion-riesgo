"""Orquestador del pipeline completo, con corte ante el primer paso fallido.

Pasos en orden: [ingesta de contratos, procesos y sanciones] -> clean -> quality -> features -> evaluation -> [model] -> score ->
entidades -> monitoring. Un check de calidad con severidad "error" detiene todo lo posterior.

Uso:
    python -m riesgo_contratos.pipeline                      # sin ingesta ni reentrenamiento
    python -m riesgo_contratos.pipeline --ingesta 2026-07 2026-08 --reentrenar
    python -m riesgo_contratos.pipeline --actualizar          # job mensual programado
"""

from __future__ import annotations

import argparse
import importlib
import logging
import shutil
import sys
import time
from pathlib import Path

logger = logging.getLogger("riesgo_contratos.pipeline")

# Archivos temporales más el crecimiento del archivo de paginación de Windows con poca RAM.
MIN_DISCO_GB = 4.0

PASOS_BASE = ["clean", "quality", "features", "evaluation"]
PASOS_SERVICIO = ["score", "entidades", "monitoring"]


def ejecutar(paso: str, argv: list[str] | None = None) -> int:
    modulo = importlib.import_module(f"riesgo_contratos.{paso}")
    inicio = time.perf_counter()
    codigo = modulo.main(argv) if argv is not None else modulo.main()
    logger.info("paso=%s codigo=%s duracion=%.1fs", paso, codigo, time.perf_counter() - inicio)
    return codigo


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pipeline de riesgo en contratación pública")
    parser.add_argument("--ingesta", nargs=2, metavar=("DESDE", "HASTA"),
                        help="Descargar meses YYYY-MM antes de procesar")
    parser.add_argument("--actualizar", action="store_true",
                        help="Ingesta automática: meses faltantes + refresco de meses recientes")
    parser.add_argument("--reentrenar", action="store_true",
                        help="Reentrenar y re-evaluar el modelo (criterio de adopción incluido)")
    args = parser.parse_args(argv)
    if args.ingesta and args.actualizar:
        parser.error("--ingesta y --actualizar son excluyentes")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    plan: list[tuple[str, list[str] | None]] = []
    if args.ingesta:
        plan.append(("ingest", ["--desde", args.ingesta[0], "--hasta", args.ingesta[1]]))
    elif args.actualizar:
        plan.append(("ingest", ["--actualizar"]))
    if args.ingesta or args.actualizar:
        plan.append(("ingest_procesos", ["--actualizar"]))
        plan.append(("ingest_sanciones", None))
    plan += [(p, None) for p in PASOS_BASE]
    if args.reentrenar:
        plan.append(("model", None))
    plan += [(p, None) for p in PASOS_SERVICIO]

    libre_gb = shutil.disk_usage(Path.cwd()).free / 1e9
    if libre_gb < MIN_DISCO_GB:
        logger.error("Solo hay %.1f GB libres y se necesitan %.0f: libera espacio antes de seguir",
                     libre_gb, MIN_DISCO_GB)
        return 1

    for paso, paso_argv in plan:
        codigo = ejecutar(paso, paso_argv)
        # ingest devuelve 2 si algún mes no cuadró con la API: se avisa pero no se detiene.
        if codigo not in (0, None) and not (paso.startswith("ingest") and codigo == 2):
            logger.error("Pipeline detenido en '%s' (código %s)", paso, codigo)
            return 1
    logger.info("Pipeline completo")
    return 0


if __name__ == "__main__":
    sys.exit(main())
