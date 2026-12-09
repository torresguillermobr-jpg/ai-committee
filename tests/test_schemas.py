"""Tests de Fase 2: contratos Pydantic, limpieza de fences y reintento único.

Ningún test toca la red: el cliente AsyncOpenAI se reemplaza por un fake.
"""
from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest
from openai import APIStatusError
from pydantic import ValidationError

from app import llm_client
from app.config import ModelConfig, Provider, RoleConfig
from app.prompts import schema_block
from app.schemas import (
    ConsensoRonda3,
    DictamenAuditor,
    PropuestaRonda1,
    RevisionRonda2,
)

MODEL = ModelConfig(
    slug="test/model",
    provider=Provider.OPENROUTER,
    input_cost_per_1m=1.0,
    output_cost_per_1m=2.0,
)
ROLE = RoleConfig(temperature=0.7, max_tokens=1000, timeout_s=45.0)

PROPUESTA_OK = '{"tesis":"t","plan_accion":["a"],"riesgos_principales":[],"confianza":70}'
PROPUESTA_MALA = '{"tesis":"t","plan_accion":[],"riesgos_principales":[],"confianza":70}'


# --------------------------------------------------------------------------
# Fakes
# --------------------------------------------------------------------------

def _resp(content: str, prompt_tokens: int = 100, completion_tokens: int = 50, usage: bool = True):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=(
            SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
            if usage
            else None
        ),
    )


def _chunk(delta: str | None = None, usage=None, finish_reason: str | None = None):
    choices = (
        [SimpleNamespace(delta=SimpleNamespace(content=delta), finish_reason=finish_reason)]
        if delta is not None or finish_reason is not None
        else []
    )
    return SimpleNamespace(choices=choices, usage=usage)
class _FakeStream:
    def __init__(self, chunks):
        self._chunks = chunks

    def __aiter__(self):
        return self._iter()

    async def _iter(self):
        for c in self._chunks:
            yield c


class _FakeCompletions:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls: list[dict] = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if not self._responses:
            raise AssertionError("create() llamado más veces de las esperadas")
        r = self._responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


class _FakeClient:
    def __init__(self, responses):
        self.chat = SimpleNamespace(completions=_FakeCompletions(responses))


@pytest.fixture
def fake_client(monkeypatch):
    """Instala un cliente falso y devuelve una función para configurarlo."""
    def _install(responses):
        client = _FakeClient(responses)
        monkeypatch.setattr(llm_client, "_client", lambda provider: client)
        return client
    return _install


def _status_error(status: int, message: str) -> APIStatusError:
    req = httpx.Request("POST", "https://example.com/v1/chat/completions")
    resp = httpx.Response(status, request=req, json={"error": {"message": message}})
    return APIStatusError(message, response=resp, body=None)


# --------------------------------------------------------------------------
# Contratos Pydantic
# --------------------------------------------------------------------------

def test_propuesta_ronda1_happy_path():
    p = PropuestaRonda1.model_validate(
        {"tesis": "t", "plan_accion": ["a"], "riesgos_principales": ["r"], "confianza": 80}
    )
    assert p.confianza == 80
    assert p.plan_accion == ["a"]


def test_propuesta_ronda1_confianza_fuera_de_rango():
    with pytest.raises(ValidationError):
        PropuestaRonda1.model_validate(
            {"tesis": "t", "plan_accion": ["a"], "riesgos_principales": [], "confianza": 101}
        )


def test_propuesta_ronda1_plan_accion_vacio_falla():
    with pytest.raises(ValidationError):
        PropuestaRonda1.model_validate(
            {"tesis": "t", "plan_accion": [], "riesgos_principales": [], "confianza": 50}
        )


def test_propuesta_ronda1_plan_accion_max_5():
    with pytest.raises(ValidationError):
        PropuestaRonda1.model_validate(
            {"tesis": "t", "plan_accion": ["a"] * 6, "riesgos_principales": [], "confianza": 50}
        )


def test_extra_ignore_no_rompe():
    """Con json_object el modelo agrega campos: no debe costarnos el reintento."""
    p = PropuestaRonda1.model_validate(
        {
            "tesis": "t",
            "plan_accion": ["a"],
            "riesgos_principales": [],
            "confianza": 50,
            "explicacion": "campo alucinado",
        }
    )
    assert not hasattr(p, "explicacion")


def test_str_strip_whitespace():
    p = PropuestaRonda1.model_validate(
        {"tesis": "  t  ", "plan_accion": ["  a  "], "riesgos_principales": [], "confianza": 50}
    )
    assert p.tesis == "t"
    assert p.plan_accion == ["a"]


def test_riesgos_principales_default_vacio():
    p = PropuestaRonda1.model_validate({"tesis": "t", "plan_accion": ["a"], "confianza": 50})
    assert p.riesgos_principales == []


def test_dictamen_auditor_veredicto_literal():
    with pytest.raises(ValidationError):
        DictamenAuditor.model_validate(
            {
                "fallos_logicos_detectados": [],
                "puntos_ciegos_comunes": [],
                "veredicto": "MAS_O_MENOS",
                "justificacion_auditoria": "x",
            }
        )


def test_consenso_ronda3_ajustes_default():
    c = ConsensoRonda3.model_validate({"voto_final": "Propuesta A", "nivel_acuerdo": 60})
    assert c.ajustes_obligatorios == []


def test_revision_ronda2_schema_anidado():
    """El $defs/$ref es la razón por la que usamos json_object y no json_schema."""
    s = RevisionRonda2.model_json_schema()
    assert "$defs" in s
    assert "CriticaIndividual" in s["$defs"]


def test_schema_block_sin_titles_y_con_palabra_json():
    block = schema_block(PropuestaRonda1)
    assert '"title"' not in block
    assert "JSON" in block


# --------------------------------------------------------------------------
# strip_fences
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "raw,esperado",
    [
        ('{"a":1}', '{"a":1}'),
        ('  {"a":1}  ', '{"a":1}'),
        ('```json\n{"a":1}\n```', '{"a":1}'),
        ('```\n{"a":1}\n```', '{"a":1}'),
        ('```json{"a":1}```', '{"a":1}'),
        ('```JSON\n{"a":1}\n```', '{"a":1}'),
        ('', ''),
    ],
)
def test_strip_fences(raw, esperado):
    assert llm_client.strip_fences(raw) == esperado


def test_strip_fences_no_toca_backticks_internos():
    """Backticks dentro de un string JSON no deben cortar el objeto."""
    raw = '{"tesis":"usar ```code``` en el prompt"}'
    assert llm_client.strip_fences(raw) == raw


def test_estimate_tokens_minimo_1():
    assert llm_client.estimate_tokens("") == 1
    assert llm_client.estimate_tokens("a" * 40) == 10


# --------------------------------------------------------------------------
# _build_params (lógica de costo: si esto se rompe, se rompe la factura)
# --------------------------------------------------------------------------

def test_build_params_no_reasoning():
    p = llm_client._build_params(MODEL, ROLE, [], stream=False)
    assert p["temperature"] == 0.7
    assert p["max_tokens"] == 1000
    assert "extra_body" not in p
    assert p["timeout"] == 45.0


def test_build_params_reasoning_openrouter():
    model = ModelConfig(
        slug="x", provider=Provider.OPENROUTER, is_reasoning=True,
        thinking_budget=4096, reasoning_effort="high",
    )
    role = RoleConfig(temperature=0.1, max_tokens=2048, timeout_s=120.0)
    p = llm_client._build_params(model, role, [], stream=False)
    assert "temperature" not in p
    assert p["max_tokens"] == 6144
    assert p["extra_body"] == {"reasoning": {"effort": "high"}}


def test_build_params_reasoning_sin_effort_no_manda_extra_body():
    """is_reasoning=True sin reasoning_effort: no se manda el parametro."""
    model = ModelConfig(
        slug="x", provider=Provider.OPENROUTER, is_reasoning=True, thinking_budget=4096
    )
    p = llm_client._build_params(model, ROLE, [], stream=False)
    assert "extra_body" not in p
    assert "temperature" not in p
    assert p["max_tokens"] == 1000 + 4096


def test_build_params_reasoning_google():
    model = ModelConfig(
        slug="gemini-2.5-pro", provider=Provider.GOOGLE, is_reasoning=True, thinking_budget=4096
    )
    role = RoleConfig(temperature=0.1, max_tokens=2048, timeout_s=120.0)
    p = llm_client._build_params(model, role, [], stream=False)
    assert "temperature" not in p
    assert p["max_completion_tokens"] == 6144
    assert "max_tokens" not in p
    assert "extra_body" not in p


def test_timeout_streaming_usa_read_timeout():
    role = RoleConfig(temperature=0.2, max_tokens=3000, timeout_s=60.0)
    t = llm_client._timeout_for(role, stream=True)
    assert isinstance(t, httpx.Timeout)
    assert t.read == 60.0


# --------------------------------------------------------------------------
# complete_json: reintento único
# --------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_complete_json_ok_sin_reintento(fake_client):
    client = fake_client([_resp(PROPUESTA_OK)])
    obj, res = await llm_client.complete_json(
        model=MODEL, role=ROLE, system="sys", user="usr", schema=PropuestaRonda1
    )
    assert isinstance(obj, PropuestaRonda1)
    assert res.retried is False
    assert (res.input_tokens, res.output_tokens) == (100, 50)
    assert len(client.chat.completions.calls) == 1
    assert client.chat.completions.calls[0]["response_format"] == {"type": "json_object"}


@pytest.mark.asyncio
async def test_complete_json_reintenta_una_vez_y_suma_tokens(fake_client):
    client = fake_client([
        _resp(PROPUESTA_MALA),
        _resp(PROPUESTA_OK, prompt_tokens=120, completion_tokens=60),
    ])
    obj, res = await llm_client.complete_json(
        model=MODEL, role=ROLE, system="sys", user="usr", schema=PropuestaRonda1
    )
    assert res.retried is True
    assert (res.input_tokens, res.output_tokens) == (220, 110)
    assert len(client.chat.completions.calls) == 2

    msgs = client.chat.completions.calls[1]["messages"]
    assert msgs[-2]["role"] == "assistant"
    assert msgs[-2]["content"] == PROPUESTA_MALA
    assert msgs[-1]["role"] == "user"
    assert "no validó" in msgs[-1]["content"]


@pytest.mark.asyncio
async def test_complete_json_propaga_si_falla_dos_veces(fake_client):
    client = fake_client([_resp(PROPUESTA_MALA), _resp(PROPUESTA_MALA)])
    with pytest.raises(ValidationError):
        await llm_client.complete_json(
            model=MODEL, role=ROLE, system="sys", user="usr", schema=PropuestaRonda1
        )
    assert len(client.chat.completions.calls) == 2


@pytest.mark.asyncio
async def test_complete_json_limpia_fences(fake_client):
    fake_client([_resp("```json\n" + PROPUESTA_OK + "\n```")])
    obj, res = await llm_client.complete_json(
        model=MODEL, role=ROLE, system="sys", user="usr", schema=PropuestaRonda1
    )
    assert obj.tesis == "t"
    assert res.retried is False


@pytest.mark.asyncio
async def test_complete_json_usage_none_usa_estimacion(fake_client):
    fake_client([_resp(PROPUESTA_OK, usage=False)])
    obj, res = await llm_client.complete_json(
        model=MODEL, role=ROLE, system="sys", user="usr", schema=PropuestaRonda1
    )
    assert res.input_tokens == llm_client.estimate_tokens("sys" + "usr")
    assert res.output_tokens == llm_client.estimate_tokens(PROPUESTA_OK)


# --------------------------------------------------------------------------
# stream_text (Motor)
# --------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_stream_text_emite_deltas_y_usage(fake_client):
    chunks = [
        _chunk("Hola "),
        _chunk("mundo"),
        _chunk(None, usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5)),
    ]
    client = fake_client([_FakeStream(chunks)])
    out = [c async for c in llm_client.stream_text(model=MODEL, role=ROLE, system="s", user="u")]
    assert "".join(c.delta for c in out) == "Hola mundo"
    assert out[-1].input_tokens == 10
    assert out[-1].output_tokens == 5
    assert client.chat.completions.calls[0]["stream"] is True
    assert client.chat.completions.calls[0]["stream_options"] == {"include_usage": True}


@pytest.mark.asyncio
async def test_stream_text_fallback_sin_stream_options(fake_client):
    err = _status_error(400, "Unsupported parameter: stream_options")
    client = fake_client([err, _FakeStream([_chunk("ok")])])
    out = [c async for c in llm_client.stream_text(model=MODEL, role=ROLE, system="s", user="u")]
    assert "".join(c.delta for c in out) == "ok"
    assert "stream_options" not in client.chat.completions.calls[1]

@pytest.mark.asyncio
async def test_stream_text_propaga_finish_reason(fake_client):
    fake_client([_FakeStream([_chunk("ok"), _chunk(None, finish_reason="length")])])
    out = [c async for c in llm_client.stream_text(model=MODEL, role=ROLE, system="s", user="u")]
    assert out[-1].finish_reason == "length"