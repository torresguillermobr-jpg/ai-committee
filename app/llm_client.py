"""Cliente LLM unificado del Comité de IA.

Dos proveedores, un solo SDK (openai.AsyncOpenAI):
  - openrouter -> https://openrouter.ai/api/v1
  - google     -> https://generativelanguage.googleapis.com/v1beta/openai

Toda la política de parámetros (techo efectivo, temperature, reasoning) vive en
config.py. Este módulo solo la aplica y traduce al formato de cada proveedor.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, AsyncIterator, TypeVar

import httpx
from openai import APIStatusError, AsyncOpenAI
from pydantic import BaseModel, ValidationError

from app.config import (
    ModelConfig,
    Provider,
    RoleConfig,
    effective_max_tokens,
    get_settings,
    resolve_temperature,
)

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

DEFAULT_CLIENT_TIMEOUT_S = 180.0
MAX_RETRY_ERROR_CHARS = 1500


# --------------------------------------------------------------------------
# Tipos de retorno
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class LLMResult:
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: int
    retried: bool = False


@dataclass(frozen=True)
class StreamChunk:
    delta: str = ""
    input_tokens: int | None = None
    output_tokens: int | None = None
    finish_reason: str | None = None

# --------------------------------------------------------------------------
# Helpers puros
# --------------------------------------------------------------------------

def strip_fences(text: str) -> str:
    """Quita ```json ... ``` si el modelo los agregó igual."""
    t = text.strip()
    if not t.startswith("```"):
        return t
    t = t[3:]
    if t[:4].lower() == "json":
        t = t[4:]
    return t.rsplit("```", 1)[0].strip()


def estimate_tokens(text: str) -> int:
    """Estimación de respaldo cuando el proveedor devuelve usage=None."""
    return max(1, len(text) // 4)


def _retry_instruction(exc: ValidationError) -> str:
    detalle = str(exc)[:MAX_RETRY_ERROR_CHARS]
    return (
        "Tu respuesta anterior no validó contra el JSON Schema.\n"
        "Errores exactos de validación:\n"
        f"{detalle}\n\n"
        "Corregí EXACTAMENTE esos campos y devolvé solo el objeto JSON corregido."
    )


# --------------------------------------------------------------------------
# Clientes (singleton por proveedor -> reusa el pool de conexiones)
# --------------------------------------------------------------------------

@lru_cache(maxsize=4)
def _client(provider: Provider) -> AsyncOpenAI:
    settings = get_settings()
    return AsyncOpenAI(
        base_url=settings.base_url_for(provider),
        api_key=settings.api_key_for(provider),
        max_retries=1,  # maneja 429/5xx sin bloquear la ronda varios minutos
        timeout=DEFAULT_CLIENT_TIMEOUT_S,
    )


async def aclose_clients() -> None:
    """Cerrar en el shutdown de FastAPI (lifespan)."""
    for provider in Provider:
        try:
            client = _client(provider)
        except Exception:  # API key ausente en el perfil activo
            continue
        await client.close()
    _client.cache_clear()


# --------------------------------------------------------------------------
# Construcción de parámetros
# --------------------------------------------------------------------------

def _timeout_for(role: RoleConfig, *, stream: bool) -> float | httpx.Timeout:
    if not stream:
        return role.timeout_s
    # En streaming el timeout de LECTURA es el que corta si el modelo se cuelga
    # entre chunks. Un timeout total mataría una respuesta larga y sana.
    return httpx.Timeout(connect=15.0, read=role.timeout_s, write=15.0, pool=15.0)


def _build_params(
    model: ModelConfig,
    role: RoleConfig,
    messages: list[dict[str, str]],
    *,
    stream: bool,
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "model": model.slug,
        "messages": messages,
        # Per-call, NO envolver en asyncio.wait_for: eso mataría los reintentos
        # internos del SDK y el timeout de lectura del streaming.
        "timeout": _timeout_for(role, stream=stream),
    }

    max_out = effective_max_tokens(role, model)
    if model.provider is Provider.GOOGLE:
        params["max_completion_tokens"] = max_out
    else:
        params["max_tokens"] = max_out

    temperature = resolve_temperature(role, model)
    if temperature is not None:
        params["temperature"] = temperature

    if model.supports_reasoning_param:
        params["extra_body"] = {"reasoning": {"effort": model.reasoning_effort}}

    return params


# --------------------------------------------------------------------------
# Salida estructurada (R1 / R2 / R3 / Auditor)
# --------------------------------------------------------------------------

async def complete_json(
    *,
    model: ModelConfig,
    role: RoleConfig,
    system: str,
    user: str,
    schema: type[T],
) -> tuple[T, LLMResult]:
    """Una llamada estructurada con reintento único ante ValidationError.

    Propaga la excepción si el segundo intento también falla: el orquestador
    decide si descarta al competidor de la ronda.
    """
    client = _client(model.provider)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

    t0 = time.perf_counter()
    resp = await client.chat.completions.create(
        **_build_params(model, role, messages, stream=False),
        response_format={"type": "json_object"},
    )
    latency_ms = int((time.perf_counter() - t0) * 1000)

    if not resp.choices:
        raise RuntimeError(f"{model.slug} devolvió una respuesta sin choices")

    raw = resp.choices[0].message.content or ""
    if not raw.strip():
        choice = resp.choices[0]
        log.warning(
            "[%s] respuesta VACIA · finish_reason=%s",
            model.slug,
            getattr(choice, "finish_reason", None),
        )
    if resp.usage is not None:
        in_tok = resp.usage.prompt_tokens
        out_tok = resp.usage.completion_tokens
    else:
        in_tok = estimate_tokens(system + user)
        out_tok = estimate_tokens(raw)

    retried = False
    try:
        obj = schema.model_validate_json(strip_fences(raw))
    except ValidationError as exc:
        log.warning("[%s] ValidationError, reintento único: %s", model.slug, exc)
        retried = True

        retry_messages = messages + [
            {"role": "assistant", "content": raw},
            {"role": "user", "content": _retry_instruction(exc)},
        ]
        t1 = time.perf_counter()
        resp2 = await client.chat.completions.create(
            **_build_params(model, role, retry_messages, stream=False),
            response_format={"type": "json_object"},
        )
        latency_ms += int((time.perf_counter() - t1) * 1000)

        if not resp2.choices:
            raise RuntimeError(f"{model.slug} devolvió una respuesta sin choices (retry)")

        raw2 = resp2.choices[0].message.content or ""
        if resp2.usage is not None:
            in_tok += resp2.usage.prompt_tokens
            out_tok += resp2.usage.completion_tokens
        else:
            in_tok += estimate_tokens(_retry_instruction(exc))
            out_tok += estimate_tokens(raw2)

        obj = schema.model_validate_json(strip_fences(raw2))  # si falla, propaga
        raw = raw2

    return obj, LLMResult(
        text=raw,
        input_tokens=in_tok,
        output_tokens=out_tok,
        latency_ms=latency_ms,
        retried=retried,
    )


# --------------------------------------------------------------------------
# Streaming (Motor)
# --------------------------------------------------------------------------

async def stream_text(
    *,
    model: ModelConfig,
    role: RoleConfig,
    system: str,
    user: str,
) -> AsyncIterator[StreamChunk]:


    """Streaming de texto plano con usage al final.

    El último chunk trae `choices=[]` y `usage` poblado (include_usage=True).
    Si el proveedor rechaza stream_options, se reintenta sin él y el
    orquestador cae a estimate_tokens().
    """
    client = _client(model.provider)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    params = _build_params(model, role, messages, stream=True)
    params["stream"] = True
    params["stream_options"] = {"include_usage": True}

    try:
        stream = await client.chat.completions.create(**params)
    except APIStatusError as exc:
        if exc.status_code == 400 and "stream_options" in str(exc).lower():
            log.warning("[%s] stream_options rechazado, reintentando sin usage", model.slug)
            params.pop("stream_options", None)
            stream = await client.chat.completions.create(**params)
        else:
            raise

    async for chunk in stream:
        if chunk.usage is not None:
            yield StreamChunk(
                delta="",
                input_tokens=chunk.usage.prompt_tokens,
                output_tokens=chunk.usage.completion_tokens,
            )
        if not chunk.choices:
            continue
        choice = chunk.choices[0]
        if choice.finish_reason is not None:
            yield StreamChunk(delta="", finish_reason=choice.finish_reason)
        delta = choice.delta.content
        if delta:
            yield StreamChunk(delta=delta)