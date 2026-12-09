"""Tests de Fase 3: estabilidad de alias, agregación/compactación y presupuesto."""
from __future__ import annotations

import pytest

from app.config import PROFILES, ModelConfig, Profile, Provider, RoleConfig
from app.orchestrator import (
    MAX_ITEM_CHARS,
    BudgetTracker,
    _agg_tokens,
    active_competitors,
    actual_call_cost,
    aggregate_critiques,
    alias_map,
    assign_aliases,
    build_session,
    compact_critiques,
    estimate_call_cost,
    quorum_ok,
)
from app.schemas import CriticaIndividual, PropuestaRonda1, RevisionRonda2

MODEL = ModelConfig(slug="test/model", provider=Provider.OPENROUTER)
ROLE = RoleConfig(temperature=0.7, max_tokens=1000, timeout_s=45.0)


def _propuesta() -> PropuestaRonda1:
    return PropuestaRonda1(tesis="t", plan_accion=["a"], confianza=50)


def _crit(alias: str, fortalezas: list[str], debilidades: list[str]) -> CriticaIndividual:
    return CriticaIndividual(id_propuesta=alias, fortalezas=fortalezas, debilidades=debilidades)


def _rev(*criticas: CriticaIndividual) -> RevisionRonda2:
    return RevisionRonda2(criticas=list(criticas), mejor_propuesta_ajena="Propuesta A")


def _session(profile: Profile = Profile.DEV, budget: float = 0.15):
    return build_session(
        session_id="s1",
        problem="p",
        history="",
        committee=PROFILES[profile],
        budget_limit_usd=budget,
        max_round_input_tokens=6000,
    )


# --------------------------------------------------------------------------
# Alias
# --------------------------------------------------------------------------

def test_assign_aliases_estables():
    assert assign_aliases(3) == ["Propuesta A", "Propuesta B", "Propuesta C"]
    assert assign_aliases(4) == ["Propuesta A", "Propuesta B", "Propuesta C", "Propuesta D"]


def test_assign_aliases_fuera_de_rango():
    with pytest.raises(ValueError):
        assign_aliases(1)
    with pytest.raises(ValueError):
        assign_aliases(5)


def test_alias_map_mapea_alias_a_slug():
    state = _session()
    m = alias_map(state)
    assert set(m) == {"Propuesta A", "Propuesta B", "Propuesta C"}
    assert m["Propuesta A"] == PROFILES[Profile.DEV].competitors[0].slug


def test_alias_no_se_reasigna_al_morir_un_competidor():
    """Si A cae en R1, B y C conservan su alias: las críticas ya los referencian."""
    state = _session()
    antes = alias_map(state)
    state.competitors[0].failed_round = "R1"          # A cae, nunca se activa
    state.competitors[1].active = True
    state.competitors[1].propuesta = _propuesta()
    state.competitors[2].active = True
    state.competitors[2].propuesta = _propuesta()
    assert alias_map(state) == antes
    assert [c.alias for c in active_competitors(state)] == ["Propuesta B", "Propuesta C"]


def test_quorum_minimo_2():
    state = _session()
    assert not quorum_ok(state)
    state.competitors[0].active = True
    state.competitors[0].propuesta = _propuesta()
    assert not quorum_ok(state)          # 1 activo: no alcanza
    state.competitors[1].active = True
    state.competitors[1].propuesta = _propuesta()
    assert quorum_ok(state)              # 2 activos: quórum
    assert len(active_competitors(state)) == 2


def test_activo_sin_propuesta_no_cuenta():
    """`active=True` sin propuesta válida no es un competidor activo."""
    state = _session()
    state.competitors[0].active = True
    state.competitors[1].active = True
    assert active_competitors(state) == []
    assert not quorum_ok(state)


# --------------------------------------------------------------------------
# Agregación de críticas
# --------------------------------------------------------------------------

def test_aggregate_invierte_por_propuesta_criticada():
    agg = aggregate_critiques([
        _rev(_crit("Propuesta A", ["buena"], ["vaga"]), _crit("Propuesta B", ["clara"], ["cara"])),
        _rev(_crit("Propuesta A", ["solida"], ["lenta"])),
    ])
    assert set(agg) == {"Propuesta A", "Propuesta B"}
    assert agg["Propuesta A"]["fortalezas"] == ["buena", "solida"]
    assert agg["Propuesta A"]["debilidades"] == ["vaga", "lenta"]
    assert agg["Propuesta B"]["fortalezas"] == ["clara"]


def test_aggregate_deduplica():
    agg = aggregate_critiques([
        _rev(_crit("Propuesta A", ["buena"], ["vaga"])),
        _rev(_crit("Propuesta A", ["buena"], ["vaga"])),
        _rev(_crit("Propuesta A", ["buena"], ["vaga"])),
    ])
    assert agg["Propuesta A"]["fortalezas"] == ["buena"]
    assert agg["Propuesta A"]["debilidades"] == ["vaga"]


def test_aggregate_sin_revisiones():
    assert aggregate_critiques([]) == {}


# --------------------------------------------------------------------------
# Compactación
# --------------------------------------------------------------------------

def test_compact_trunca_items_largos():
    agg = {"Propuesta A": {"fortalezas": ["f" * 500], "debilidades": []}}
    out = compact_critiques(agg, max_tokens=10_000)
    assert len(out["Propuesta A"]["fortalezas"][0]) == MAX_ITEM_CHARS


def test_compact_no_toca_nada_si_entra():
    agg = {"Propuesta A": {"fortalezas": ["buena"], "debilidades": ["vaga"]}}
    assert compact_critiques(agg, max_tokens=10_000) == agg


def test_compact_sacrifica_fortalezas_antes_que_debilidades():
    agg = {
        "Propuesta A": {"fortalezas": ["f" * 200] * 3, "debilidades": ["d" * 200] * 3},
        "Propuesta B": {"fortalezas": ["f" * 200] * 3, "debilidades": ["d" * 200] * 3},
    }
    out = compact_critiques(agg, max_tokens=400)
    total_f = sum(len(v["fortalezas"]) for v in out.values())
    total_d = sum(len(v["debilidades"]) for v in out.values())
    assert total_d == 6          # las debilidades no se tocaron
    assert total_f < 6           # las fortalezas sí
    assert _agg_tokens(out) <= 400


def test_compact_agg_vacia():
    assert compact_critiques({}, max_tokens=100) == {}


# --------------------------------------------------------------------------
# Presupuesto
# --------------------------------------------------------------------------

def test_estimate_call_cost_usa_techo_efectivo():
    model = ModelConfig(
        slug="x", provider=Provider.OPENROUTER, is_reasoning=True,
        thinking_budget=4096, reasoning_effort="high",
        input_cost_per_1m=1.25, output_cost_per_1m=10.0,
    )
    role = RoleConfig(temperature=0.1, max_tokens=2048, timeout_s=120.0)
    cost = estimate_call_cost(model, role, input_tokens_est=1000)
    assert cost == pytest.approx(1000 / 1e6 * 1.25 + 6144 / 1e6 * 10.0)


def test_actual_call_cost():
    model = ModelConfig(
        slug="x", provider=Provider.OPENROUTER,
        input_cost_per_1m=2.0, output_cost_per_1m=10.0,
    )
    assert actual_call_cost(model, 1000, 500) == pytest.approx(
        1000 / 1e6 * 2.0 + 500 / 1e6 * 10.0
    )


def test_budget_preflight_rechaza_si_no_entra():
    b = BudgetTracker(limit_usd=0.10)
    assert b.preflight([0.04, 0.04])
    assert not b.preflight([0.04, 0.07])
    b.reconcile(0.09)
    assert not b.preflight([0.02])


def test_budget_remaining_nunca_negativo():
    b = BudgetTracker(limit_usd=0.10)
    b.reconcile(0.25)
    assert b.remaining_usd == 0.0