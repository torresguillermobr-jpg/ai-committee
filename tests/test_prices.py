"""Tests de app/prices.py: refresco de precios desde OpenRouter."""
import asyncio

import httpx
import pytest

from app import prices
from app.config import PROFILES, Profile

PAYLOAD = {
    "data": [
        {"id": "deepseek/deepseek-v4.1-flash",
         "pricing": {"prompt": "0.00000007", "completion": "0.00000056"}},
        {"id": "anthropic/claude-haiku-5.5",
         "pricing": {"prompt": "0.00000010", "completion": "0.00000050"}},
        {"id": "meta/muse-ember",
         "pricing": {"prompt": "0.00000010", "completion": "0.00000050"}},
        {"id": "qwen/qwen4-35b-a3b",
         "pricing": {"prompt": "0.00000006", "completion": "0.00000036"}},
    ]
}

MISMOS_PRECIOS = {
    "data": [
        {"id": "deepseek/deepseek-v4.1-flash",
         "pricing": {"prompt": "0.00000005", "completion": "0.00000048"}},
        {"id": "anthropic/claude-haiku-5.5",
         "pricing": {"prompt": "0.00000010", "completion": "0.00000050"}},
        {"id": "meta/muse-ember",
         "pricing": {"prompt": "0.00000010", "completion": "0.00000050"}},
        {"id": "qwen/qwen4-35b-a3b",
         "pricing": {"prompt": "0.00000006", "completion": "0.00000036"}},
    ]
}


@pytest.fixture(autouse=True)
def _restaurar_profiles():
    snapshot = dict(PROFILES)
    yield
    PROFILES.clear()
    PROFILES.update(snapshot)


def _mock_client(payload):
    def handler(request):
        return httpx.Response(200, json=payload)
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _run(factory):
    return asyncio.run(factory())


def test_per_1m_convierte_a_millon():
    assert prices.per_1m("0.00000005") == pytest.approx(0.05)
    assert prices.per_1m("0.00000007") == pytest.approx(0.07)


def test_per_1m_ignora_invalidos():
    assert prices.per_1m("0") is None
    assert prices.per_1m("-1") is None
    assert prices.per_1m("abc") is None
    assert prices.per_1m(None) is None


def test_refresh_actualiza_precios():
    async def run():
        async with _mock_client(PAYLOAD) as client:
            return await prices.refresh_prices(client=client)

    cambios = _run(run)
    assert any("deepseek/deepseek-v4.1-flash" in c for c in cambios)
    dev = PROFILES[Profile.DEV]
    ds = next(m for m in dev.competitors if m.slug == "deepseek/deepseek-v4.1-flash")
    assert ds.input_cost_per_1m == pytest.approx(0.07)
    assert ds.output_cost_per_1m == pytest.approx(0.56)


def test_refresh_no_toca_slugs_desconocidos():
    payload = {"data": [{"id": "otro/modelo",
                         "pricing": {"prompt": "0.000001", "completion": "0.000002"}}]}

    async def run():
        async with _mock_client(payload) as client:
            return await prices.refresh_prices(client=client)

    assert _run(run) == []
    dev = PROFILES[Profile.DEV]
    ds = next(m for m in dev.competitors if m.slug == "deepseek/deepseek-v4.1-flash")
    assert ds.input_cost_per_1m == pytest.approx(0.050)


def test_refresh_ignora_precios_invalidos():
    payload = {"data": [{"id": "deepseek/deepseek-v4.1-flash",
                         "pricing": {"prompt": "0", "completion": "abc"}}]}

    async def run():
        async with _mock_client(payload) as client:
            return await prices.refresh_prices(client=client)

    assert _run(run) == []


def test_refresh_no_cambia_si_los_precios_son_iguales():
    async def run():
        async with _mock_client(MISMOS_PRECIOS) as client:
            return await prices.refresh_prices(client=client)

    assert _run(run) == []


def test_refresh_no_levanta_si_falla_la_red():
    def handler(request):
        raise httpx.ConnectError("sin red")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await prices.refresh_prices(client=client)

    assert _run(run) == []
