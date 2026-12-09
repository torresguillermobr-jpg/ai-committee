"""Configuracion central del Comite de IA.

Reglas de diseno:
- Ninguna capacidad de modelo se asume: cada slug declara proveedor, si es
  modelo de razonamiento, su presupuesto de thinking y sus costos reales.
- Los perfiles (dev/prod) son la unica fuente de verdad de que modelos corre
  el comite. `main.py` y `orchestrator.py` no conocen slugs.
- Los precios se verificaron contra /api/v1/models de OpenRouter en dic 2026.
  Rotan: si el pre-flight del presupuesto deja de cuadrar, revisalos.
"""
from __future__ import annotations

from enum import Enum
from functools import lru_cache

from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Profile(str, Enum):
    DEV = "dev"
    PROD = "prod"


class Provider(str, Enum):
    OPENROUTER = "openrouter"
    GOOGLE = "google"


OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
GOOGLE_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"


class ModelConfig(BaseModel):
    """Capacidades declaradas de un modelo. Nada se asume."""
    model_config = {"frozen": True}

    slug: str
    provider: Provider
    is_reasoning: bool = False
    thinking_budget: int = Field(default=0, ge=0)
    reasoning_effort: str | None = None
    input_cost_per_1m: float = Field(default=0.0, ge=0.0)
    output_cost_per_1m: float = Field(default=0.0, ge=0.0)

    @property
    def supports_reasoning_param(self) -> bool:
        """OpenRouter acepta `reasoning.effort`; la API de Google no lo expone."""
        return self.reasoning_effort is not None and self.provider is Provider.OPENROUTER


class RoleConfig(BaseModel):
    """Parametros por rol. `temperature=None` significa omitir el parametro."""
    model_config = {"frozen": True}

    temperature: float | None = None
    max_tokens: int = Field(gt=0)
    timeout_s: float = Field(gt=0)


ROLES: dict[str, RoleConfig] = {
    "R1": RoleConfig(temperature=0.7, max_tokens=1000, timeout_s=45.0),
    "R2": RoleConfig(temperature=0.4, max_tokens=1800, timeout_s=45.0),
    "R3": RoleConfig(temperature=0.2, max_tokens=800, timeout_s=45.0),
    "AUDITOR": RoleConfig(temperature=0.1, max_tokens=2048, timeout_s=120.0),
    "MOTOR": RoleConfig(temperature=0.2, max_tokens=6000, timeout_s=60.0),
}


def effective_max_tokens(role: RoleConfig, model: ModelConfig) -> int:
    """Techo de salida real.

    En modelos thinking el razonamiento se factura como output y comparte el
    limite con el JSON final. Si no sumas el thinking_budget, el JSON se corta.
    """
    return role.max_tokens + model.thinking_budget


def resolve_temperature(role: RoleConfig, model: ModelConfig) -> float | None:
    """Los modelos de razonamiento ignoran o degradan con `temperature`."""
    return None if model.is_reasoning else role.temperature


class CommitteeConfig(BaseModel):
    model_config = {"frozen": True}

    competitors: list[ModelConfig] = Field(min_length=2, max_length=4)
    auditor: ModelConfig
    motor: ModelConfig


PROFILES: dict[Profile, CommitteeConfig] = {
    Profile.DEV: CommitteeConfig(
        competitors=[
            ModelConfig(
                slug="deepseek/deepseek-v4.1-flash",
                provider=Provider.OPENROUTER,
                is_reasoning=True,
                thinking_budget=2048,
                reasoning_effort="low",
                input_cost_per_1m=0.050,
                output_cost_per_1m=0.480,
            ),
            ModelConfig(
                slug="anthropic/claude-haiku-5.5",
                provider=Provider.OPENROUTER,
                is_reasoning=True,
                thinking_budget=2048,
                reasoning_effort="low",
                input_cost_per_1m=0.100,
                output_cost_per_1m=0.500,
            ),
            ModelConfig(
                # Muse Ember trae reasoning por defecto: sin thinking_budget
                # se come el techo de salida y devuelve contenido vacio.
                slug="meta/muse-ember",
                provider=Provider.OPENROUTER,
                is_reasoning=True,
                thinking_budget=2048,
                reasoning_effort="low",
                input_cost_per_1m=0.100,
                output_cost_per_1m=0.500,
            ),
        ],
        auditor=ModelConfig(
            # Familia distinta a los 3 competidores: sin self-preference bias.
            # thinking_budget=4096 para que el techo efectivo del rol AUDITOR
            # quede en 2048+4096=6144, dentro del rango del plan.
            slug="qwen/qwen4-35b-a3b",
            provider=Provider.OPENROUTER,
            is_reasoning=True,
            thinking_budget=4096,
            reasoning_effort="high",
            input_cost_per_1m=0.060,
            output_cost_per_1m=0.360,
        ),
        motor=ModelConfig(
            # Solapa con el competidor B. Aceptable en DEV: el Motor sintetiza
            # bajo un dictamen vinculante, no evalua. En PROD no hay solapa.
            slug="anthropic/claude-haiku-5.5",
            provider=Provider.OPENROUTER,
            input_cost_per_1m=0.100,
            output_cost_per_1m=0.500,
        ),
    ),
    Profile.PROD: CommitteeConfig(
        competitors=[
            ModelConfig(
                slug="deepseek/deepseek-chat",
                provider=Provider.OPENROUTER,
                input_cost_per_1m=0.257,
                output_cost_per_1m=1.029,
            ),
            ModelConfig(
                slug="google/gemini-3.7-flash",
                provider=Provider.OPENROUTER,
                input_cost_per_1m=0.750,
                output_cost_per_1m=3.750,
            ),
            ModelConfig(
                slug="qwen/qwen3-235b-a22b-2507",
                provider=Provider.OPENROUTER,
                input_cost_per_1m=0.140,
                output_cost_per_1m=0.800,
            ),
        ],
        auditor=ModelConfig(
            # Distinto de TODOS los competidores: si el Auditor tambien compite,
            # audita su propia propuesta y el dictamen pierde valor.
            slug="google/gemini-3.5-flash",
            provider=Provider.OPENROUTER,
            is_reasoning=True,
            thinking_budget=4096,
            reasoning_effort="high",
            input_cost_per_1m=1.500,
            output_cost_per_1m=9.000,
        ),
        motor=ModelConfig(
            slug="anthropic/claude-sonnet-5",
            provider=Provider.OPENROUTER,
            input_cost_per_1m=2.000,
            output_cost_per_1m=10.000,
        ),
    ),
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    committee_api_key: SecretStr
    committee_profile: Profile = Profile.DEV
    openrouter_api_key: SecretStr | None = None
    google_api_key: SecretStr | None = None
    max_session_cost_usd: float = Field(default=0.50, gt=0)
    max_round_input_tokens: int = Field(default=6000, gt=0)
    host: str = "0.0.0.0"
    port: int = Field(default=8000, gt=0, le=65535)
    log_level: str = "INFO"
    refresh_prices_on_startup: bool = True
    context_files: str = ""
    context_max_chars_per_file: int = Field(default=8000, gt=0)

    @property
    def committee(self) -> CommitteeConfig:
        return PROFILES[self.committee_profile]

    @property
    def context_paths(self) -> list[str]:
        """Rutas de las fuentes de la Ronda 0, separadas por coma o punto y coma."""
        return [
            p.strip()
            for p in self.context_files.replace(";", ",").split(",")
            if p.strip()
        ]

    def api_key_for(self, provider: Provider) -> str:
        match provider:
            case Provider.OPENROUTER:
                if self.openrouter_api_key is None:
                    raise RuntimeError("OPENROUTER_API_KEY no esta configurada")
                return self.openrouter_api_key.get_secret_value()
            case Provider.GOOGLE:
                if self.google_api_key is None:
                    raise RuntimeError("GOOGLE_API_KEY no esta configurada")
                return self.google_api_key.get_secret_value()

    @staticmethod
    def base_url_for(provider: Provider) -> str:
        return (
            OPENROUTER_BASE_URL
            if provider is Provider.OPENROUTER
            else GOOGLE_BASE_URL
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
