"""Refresco de precios contra OpenRouter (deuda tecnica de Fase 4).

Los precios de config.py son la unica fuente de verdad para el pre-flight y la
reconciliacion de costo. Rotan, asi que al arrancar los refrescamos contra
/api/v1/models de OpenRouter. Si algo falla, se mantienen los hardcodeados:
esto nunca debe tumbar el arranque del server.
"""
from __future__ import annotations

import logging

import httpx

from app.config import (
    OPENROUTER_BASE_URL,
    PROFILES,
    CommitteeConfig,
    ModelConfig,
    Provider,
)

log = logging.getLogger("committee")

PRICING_URL = f"{OPENROUTER_BASE_URL}/models"

Pricing = dict[str, tuple[float, float]]


def per_1m(value: object) -> float | None:
    """OpenRouter publica el precio en USD por token. Lo paso a por 1M."""
    try:
        per_token = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if per_token <= 0:
        return None
    return round(per_token * 1_000_000, 6)


async def fetch_pricing(
    *,
    timeout_s: float = 10.0,
    client: httpx.AsyncClient | None = None,
) -> Pricing:
    """Devuelve {slug: (in_por_1M, out_por_1M)}. {} si algo falla."""
    propio = client is None
    if propio:
        client = httpx.AsyncClient(timeout=timeout_s)
    try:
        resp = await client.get(PRICING_URL)
        resp.raise_for_status()
        payload = resp.json()
    except Exception as exc:
        log.warning("refresh_prices: no se pudo consultar OpenRouter (%s)", exc)
        return {}
    finally:
        if propio:
            await client.aclose()

    if not isinstance(payload, dict):
        log.warning("refresh_prices: respuesta inesperada de OpenRouter")
        return {}

    out: Pricing = {}
    for item in payload.get("data", []):
        slug = item.get("id")
        pricing = item.get("pricing") or {}
        inp = per_1m(pricing.get("prompt"))
        outp = per_1m(pricing.get("completion"))
        if slug and inp is not None and outp is not None:
            out[slug] = (inp, outp)
    return out


def _update_model(model: ModelConfig, pricing: Pricing) -> tuple[ModelConfig, str | None]:
    if model.provider is not Provider.OPENROUTER:
        return model, None
    found = pricing.get(model.slug)
    if found is None:
        return model, None
    new_in, new_out = found
    if (
        abs(new_in - model.input_cost_per_1m) < 1e-9
        and abs(new_out - model.output_cost_per_1m) < 1e-9
    ):
        return model, None
    actualizado = model.model_copy(
        update={"input_cost_per_1m": new_in, "output_cost_per_1m": new_out}
    )
    linea = (
        f"{model.slug}: in {model.input_cost_per_1m} -> {new_in} / "
        f"out {model.output_cost_per_1m} -> {new_out}"
    )
    return actualizado, linea


def _update_config(cfg: CommitteeConfig, pricing: Pricing) -> tuple[CommitteeConfig, list[str]]:
    cambios: list[str] = []

    def upd(m: ModelConfig) -> ModelConfig:
        nuevo, linea = _update_model(m, pricing)
        if linea:
            cambios.append(linea)
        return nuevo

    nuevo_cfg = cfg.model_copy(
        update={
            "competitors": [upd(m) for m in cfg.competitors],
            "auditor": upd(cfg.auditor),
            "motor": upd(cfg.motor),
        }
    )
    return nuevo_cfg, cambios


async def refresh_prices(
    *,
    timeout_s: float = 10.0,
    client: httpx.AsyncClient | None = None,
) -> list[str]:
    """Actualiza PROFILES in-place con los precios vivos de OpenRouter.

    Devuelve las lineas de cambio (para loguear). Nunca levanta excepcion: si
    OpenRouter no responde, deja los precios hardcodeados de config.py.
    """
    pricing = await fetch_pricing(timeout_s=timeout_s, client=client)
    if not pricing:
        return []

    lineas: list[str] = []
    for profile in list(PROFILES):
        cfg, cambios = _update_config(PROFILES[profile], pricing)
        PROFILES[profile] = cfg
        lineas.extend(f"[{profile.value}] {c}" for c in cambios)

    faltantes = sorted(
        {
            m.slug
            for cfg in PROFILES.values()
            for m in (*cfg.competitors, cfg.auditor, cfg.motor)
            if m.provider is Provider.OPENROUTER and m.slug not in pricing
        }
    )
    if faltantes:
        log.warning(
            "refresh_prices: sin datos en OpenRouter (se mantienen los hardcodeados): %s",
            faltantes,
        )

    return lineas
