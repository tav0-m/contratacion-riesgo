"""API de consulta (solo lectura) sobre la tabla precalculada por `score.py`.

Seguridad por diseño:
- Solo lectura; sin endpoints que modifiquen datos ni que ejecuten el modelo.
- La tabla ya viene seudonimizada: la API nunca tiene cédulas de personas naturales.
- Clave opcional (RC_API_KEY) en la cabecera X-API-Key, comparada en tiempo constante.
- Parámetros acotados (k <= 1.000) para evitar respuestas enormes; el rate limiting se delega
  al gateway/reverse proxy.

Uso:
    uvicorn riesgo_contratos.api:app --port 8000
"""


import hmac
import json
import logging
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Annotated

import polars as pl
from fastapi import Depends, FastAPI, HTTPException, Query, Security
from fastapi.responses import RedirectResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel

from .config import Settings
from .evaluation import diversificar
from .storage import META_FILE

logger = logging.getLogger(__name__)

AVISO = ("Puntaje de priorización para revisión humana. Un puntaje alto NO implica "
         "irregularidad ni culpa.")


ORDEN = {
    "reglas": ["score_reglas", "valor_fiable"],
    "lgbm_exceso": ["score_exceso"],
}


class Contrato(BaseModel):
    id_contrato: str
    fecha_firma: date
    nombre_entidad: str | None
    departamento: str | None
    modalidad_grupo: str | None
    tipo_contrato: str | None
    valor_contrato: float | None  # el registrado hoy; puede incluir adiciones
    valor_original: float | None = None  # precio base previo a la firma: el que usa el modelo
    proveedor_tipo: str | None
    documento_proveedor: str | None
    nombre_proveedor: str | None
    score_exceso: float | None  # experimental mientras el ranking principal sea "reglas"
    percentil_exceso: float | None
    score_reglas: int
    razones_reglas: list[str]
    razones_modelo: list[str]
    modelo_version: str


class Ranking(BaseModel):
    aviso: str
    criterio: str  # "reglas" o el modelo adoptado
    total_candidatos: int
    contratos: list[Contrato]


class Entidad(BaseModel):
    codigo_entidad: str
    nombre_entidad: str | None
    departamento: str | None
    contratos: int
    pct_directa: float | None
    score_exceso_medio: float | None
    contratos_top1pct_modelo: int
    prorrogas_observadas: float | None
    prorrogas_esperadas: float | None
    razon_o_e: float | None
    razon_o_e_ic_inf: float | None
    prorroga_sistematica: bool | None


class Estado(BaseModel):
    estado: str
    contratos: int
    modelo_version: str


class Store:
    """Datos en memoria, cargados una vez al arrancar."""

    def __init__(self, serving_dir: Path) -> None:
        self.contratos = pl.read_parquet(serving_dir / "contratos.parquet")
        self.entidades = pl.read_parquet(serving_dir / "entidades.parquet")
        self.metadata = json.loads((serving_dir / META_FILE).read_text(encoding="utf-8"))


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.store = Store(settings.serving_dir)
        logger.info("Cargados %d contratos", app.state.store.contratos.height)
        yield

    app = FastAPI(
        title="Priorización de riesgo en contratación pública (SECOP II)",
        version="0.2.0",
        description=AVISO,
        lifespan=lifespan,
    )

    def autorizar(key: Annotated[str | None, Security(api_key_header)]) -> None:
        esperado = settings.api_key
        if esperado and not (key and hmac.compare_digest(key, esperado)):
            raise HTTPException(status_code=401, detail="API key inválida o ausente")

    def store() -> Store:
        return app.state.store

    StoreDep = Annotated[Store, Depends(store)]
    auth = [Depends(autorizar)]

    @app.get("/", include_in_schema=False)
    def inicio() -> RedirectResponse:
        return RedirectResponse("/docs")

    @app.get("/health", response_model=Estado)
    def health(s: StoreDep) -> Estado:
        return Estado(estado="ok", contratos=s.contratos.height,
                      modelo_version=s.metadata["version"])

    @app.get("/modelo", dependencies=auth)
    def modelo(s: StoreDep) -> dict:
        m = s.metadata
        return {"version": m["version"], "entrenado_en": m["entrenado_en"],
                "reglas_version": m["reglas_version"], "train_end": m["train_end"],
                "ranking_principal": m["ranking_principal"], "metricas": m["metricas"],
                "aviso": AVISO}

    @app.get("/contratos/{id_contrato}", response_model=Contrato, dependencies=auth)
    def contrato(id_contrato: str, s: StoreDep) -> Contrato:
        fila = s.contratos.filter(pl.col("id_contrato") == id_contrato)
        if fila.is_empty():
            raise HTTPException(status_code=404, detail="Contrato no encontrado")
        return Contrato(**fila.row(0, named=True))

    @app.get("/ranking", response_model=Ranking, dependencies=auth)
    def ranking(
        s: StoreDep,
        desde: date,
        hasta: date,
        k: Annotated[int, Query(ge=1, le=1000)] = 100,
        max_por_entidad: Annotated[int, Query(ge=1, le=100)] = 5,
        departamento: str | None = None,
    ) -> Ranking:
        if desde > hasta:
            raise HTTPException(status_code=422, detail="'desde' debe ser anterior a 'hasta'")
        df = s.contratos.filter(pl.col("fecha_firma").is_between(desde, hasta))
        if departamento:
            df = df.filter(pl.col("departamento") == departamento)
        criterio = s.metadata["ranking_principal"]
        ordenado = diversificar(
            df.sort(ORDEN[criterio], descending=True, nulls_last=True), max_por_entidad
        )
        return Ranking(
            aviso=AVISO,
            criterio=criterio,
            total_candidatos=df.height,
            contratos=[Contrato(**r) for r in ordenado.head(k).iter_rows(named=True)],
        )

    @app.get("/entidades/{codigo_entidad}", response_model=Entidad, dependencies=auth)
    def entidad(codigo_entidad: str, s: StoreDep) -> Entidad:
        fila = s.entidades.filter(pl.col("codigo_entidad") == codigo_entidad)
        if fila.is_empty():
            raise HTTPException(status_code=404, detail="Entidad no encontrada")
        return Entidad(**fila.row(0, named=True))

    return app


app = create_app()
