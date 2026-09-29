"""Configuración centralizada, leída de variables de entorno (prefijo RC_) o de .env."""

from datetime import date
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="RC_", extra="ignore")

    socrata_base_url: str = "https://www.datos.gov.co/resource"
    # SECOP II - Contratos Electrónicos
    dataset_id: str = "jbjy-vk9h"
    # SECOP II - Multas y Sanciones (validación externa débil, no etiqueta principal)
    sanciones_dataset_id: str = "it5q-hg94"
    app_token: str | None = None

    page_size: int = Field(default=50_000, gt=0, le=50_000)
    request_timeout_s: float = 120.0
    max_retries: int = 5

    data_dir: Path = Path("data")

    # Partición temporal. Antes de warmup_end las features históricas no tienen suficiente
    # historia; las estadísticas de pares se ajustan solo hasta train_end; se evalúa después.
    warmup_end: date = date(2023, 12, 31)
    train_end: date = date(2024, 12, 31)
    valid_end: date = date(2025, 6, 30)  # early stopping y selección de hiperparámetros
    test_end: date = date(2025, 12, 31)  # comparación de modelos
    holdout_end: date = date(2026, 6, 30)  # confirmación final, periodo nunca mirado

    # Sal secreta para seudonimizar proveedores en salidas publicables (nunca se versiona).
    pseudo_salt: str | None = None
    # Clave opcional de la API (cabecera X-API-Key). Vacía = API abierta (datos públicos).
    api_key: str | None = None

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw" / "secop_contratos"

    @property
    def staging_path(self) -> Path:
        return self.data_dir / "staging" / "contratos.parquet"

    @property
    def features_path(self) -> Path:
        return self.data_dir / "features" / "contratos_features.parquet"

    @property
    def models_dir(self) -> Path:
        return Path("models")

    @property
    def serving_dir(self) -> Path:
        return self.data_dir / "serving"

    @property
    def sanciones_raw_path(self) -> Path:
        return self.data_dir / "raw" / "secop_sanciones.parquet"

    @property
    def reports_dir(self) -> Path:
        return Path("reports")

    @property
    def endpoint(self) -> str:
        return self.endpoint_for(self.dataset_id)

    def endpoint_for(self, dataset_id: str) -> str:
        return f"{self.socrata_base_url}/{dataset_id}.json"
