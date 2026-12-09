"""Orquestador del Comité de IA: máquina de estados R1 -> R2 -> R3 -> Auditor -> Motor.

El orden de las rondas lo controla este código, nunca el criterio libre de un LLM.
`run_committee` es un generador asíncrono que emite chunks de texto para SSE; al
terminar, el `SessionState` que le pasaste tiene todo el resultado.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from typing import AsyncIterator, Callable, Iterable, TypeVar

from pydantic import BaseModel

from app.config import (
    ROLES,
    CommitteeConfig,
    ModelConfig,
    RoleConfig,
    effective_max_tokens,
    get_settings,
)
from app.context_sources import gather_context
from app.llm_client import complete_json, estimate_tokens, stream_text
from app.prompts import (
    PROMPT_VERSION,
    SYSTEM_PROMPTS,
    build_auditor_user,
    build_motor_user,
    build_r1_user,
    build_r2_user,
    build_r3_user,
)
from app.schemas import (
    ConsensoRonda3,
    DictamenAuditor,
    PropuestaRonda1,
    RevisionRonda2,
)

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

ALIAS_LETTERS = "ABCD"
MIN_QUORUM = 2
MAX_CONCURRENCY = 4
MAX_ITEM_CHARS = 200


# --------------------------------------------------------------------------
# Estado
# --------------------------------------------------------------------------

@dataclass
class CompetitorState:
    model: ModelConfig
    alias: str
    propuesta: PropuestaRonda1 | None = None
    revision: RevisionRonda2 | None = None
    consenso: ConsensoRonda3 | None = None
    active: bool = False          # se vuelve True al sobrevivir R1
    failed_round: str | None = None


@dataclass
class BudgetTracker:
    limit_usd: float
    spent_usd: float = 0.0

    @property
    def remaining_usd(self) -> float:
        return max(0.0, self.limit_usd - self.spent_usd)

    def preflight(self, estimates: list[float]) -> bool:
        """True si el acumulado + el peor caso de la ronda entra en el tope."""
        return self.spent_usd + sum(estimates) <= self.limit_usd

    def reconcile(self, cost_usd: float) -> None:
        self.spent_usd += cost_usd


@dataclass
class RoundRecord:
    round_name: str
    model_slug: str
    alias: str | None
    prompt_version: str
    raw_json: str
    latency_ms: int
    input_tokens: int
    output_tokens: int
    status: str  # ok | retried_ok | failed | timeout


@dataclass
class SessionState:
    session_id: str
    problem: str
    history: str
    competitors: list[CompetitorState]
    auditor: ModelConfig
    motor: ModelConfig
    budget: BudgetTracker
    max_round_input_tokens: int


    created_at: float = field(default_factory=time.time)
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    round_records: list[RoundRecord] = field(default_factory=list)
    dictamen: DictamenAuditor | None = None
    motor_finish_reason: str | None = None
    status: str = "running"   # running | completed | cancelled | budget_exceeded | quorum_failed | error
    error: str | None = None


# --------------------------------------------------------------------------
# Anonimizador
# --------------------------------------------------------------------------

def assign_aliases(n: int) -> list[str]:
    """Alias estables durante TODA la sesión: Propuesta A..D.

    Se asignan una sola vez, al abrir la sesión. Si un competidor muere en R1,
    su alias queda vacante: NO se reasigna, porque las críticas de R2 ya
    referencian los alias originales.
    """
    if not MIN_QUORUM <= n <= len(ALIAS_LETTERS):
        raise ValueError(
            f"Se esperan entre {MIN_QUORUM} y {len(ALIAS_LETTERS)} competidores, llegaron {n}"
        )
    return [f"Propuesta {ALIAS_LETTERS[i]}" for i in range(n)]


def build_session(
    *,
    session_id: str,
    problem: str,
    history: str,
    committee: CommitteeConfig,
    budget_limit_usd: float,
    max_round_input_tokens: int,
) -> SessionState:
    aliases = assign_aliases(len(committee.competitors))
    return SessionState(
        session_id=session_id,
        problem=problem,
        history=history,
        competitors=[
            CompetitorState(model=m, alias=a)
            for m, a in zip(committee.competitors, aliases)
        ],
        auditor=committee.auditor,
        motor=committee.motor,
        budget=BudgetTracker(limit_usd=budget_limit_usd),
        max_round_input_tokens=max_round_input_tokens,
    )


def active_competitors(state: SessionState) -> list[CompetitorState]:
    """Competidores que sobrevivieron R1 con una propuesta válida."""
    return [c for c in state.competitors if c.active and c.propuesta is not None]


def quorum_ok(state: SessionState) -> bool:
    return len(active_competitors(state)) >= MIN_QUORUM


def alias_map(state: SessionState) -> dict[str, str]:
    """Para persistir en sessions.alias_map_json (Fase 4)."""
    return {c.alias: c.model.slug for c in state.competitors}


# --------------------------------------------------------------------------
# Presupuesto
# --------------------------------------------------------------------------

def estimate_call_cost(model: ModelConfig, role: RoleConfig, input_tokens_est: int) -> float:
    """Peor caso: entrada estimada + TECHO EFECTIVO de salida.

    En modelos thinking el razonamiento se factura como output y comparte el
    límite con el JSON final. Si estimás con role.max_tokens pelado, el
    pre-flight te miente y te pasás del tope.
    """
    out_tokens = effective_max_tokens(role, model)
    return (
        input_tokens_est / 1_000_000 * model.input_cost_per_1m
        + out_tokens / 1_000_000 * model.output_cost_per_1m
    )


def actual_call_cost(model: ModelConfig, input_tokens: int, output_tokens: int) -> float:
    return (
        input_tokens / 1_000_000 * model.input_cost_per_1m
        + output_tokens / 1_000_000 * model.output_cost_per_1m
    )


# --------------------------------------------------------------------------
# Compactador
# --------------------------------------------------------------------------

def aggregate_critiques(revisions: Iterable[RevisionRonda2]) -> dict[str, dict[str, list[str]]]:
    """Invierte y agrega las críticas: de 'quién criticó' a 'quién fue criticado'.

    Deduplica: 4 críticos x 3 fortalezas = 12 ítems, pero la mayoría se repite.
    """
    agg: dict[str, dict[str, list[str]]] = {}
    for rev in revisions:
        for c in rev.criticas:
            bucket = agg.setdefault(c.id_propuesta, {"fortalezas": [], "debilidades": []})
            for f in c.fortalezas:
                if f not in bucket["fortalezas"]:
                    bucket["fortalezas"].append(f)
            for d in c.debilidades:
                if d not in bucket["debilidades"]:
                    bucket["debilidades"].append(d)
    return agg


def _agg_tokens(agg: dict[str, dict[str, list[str]]]) -> int:
    return estimate_tokens(json.dumps(agg, ensure_ascii=False))


def compact_critiques(
    agg: dict[str, dict[str, list[str]]],
    max_tokens: int,
) -> dict[str, dict[str, list[str]]]:
    """Recorta la agregación hasta entrar en max_tokens.

    Orden de sacrificio:
      1. Truncar cada ítem a MAX_ITEM_CHARS (los ítems largos son ruido).
      2. Vaciar fortalezas antes que debilidades: las debilidades son la señal.
      3. Siempre desde la lista más larga, para no vaciar una sola propuesta.
    """
    out = {
        alias: {
            "fortalezas": [f[:MAX_ITEM_CHARS] for f in v["fortalezas"]],
            "debilidades": [d[:MAX_ITEM_CHARS] for d in v["debilidades"]],
        }
        for alias, v in agg.items()
    }

    for campo in ("fortalezas", "debilidades"):
        while _agg_tokens(out) > max_tokens:
            alias = max(out, key=lambda a: len(out[a][campo]), default=None)
            if alias is None or not out[alias][campo]:
                break
            out[alias][campo].pop()

    return out


# --------------------------------------------------------------------------
# Rondas
# --------------------------------------------------------------------------

def _record_call(
    state: SessionState,
    *,
    round_name: str,
    model: ModelConfig,
    alias: str | None,
    input_tokens: int,
    output_tokens: int,
    res: object = None,
    status: str | None = None,
) -> None:
    """Acumula tokens y registra un RoundRecord (Fase 4)."""
    state.total_input_tokens += input_tokens
    state.total_output_tokens += output_tokens
    if status is None:
        status = "retried_ok" if getattr(res, "retried", False) else "ok"
    state.round_records.append(RoundRecord(
        round_name=round_name,
        model_slug=model.slug,
        alias=alias,
        prompt_version=PROMPT_VERSION,
        raw_json=str(getattr(res, "text", "") or ""),
        latency_ms=int(getattr(res, "latency_ms", 0) or 0),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        status=status,
    ))


async def _fan_out(
    state: SessionState,
    targets: list[CompetitorState],
    *,
    round_name: str,
    role: RoleConfig,
    system: str,
    build_user: Callable[[CompetitorState], str],
    schema: type[T],
    on_success: Callable[[CompetitorState, T], None],
) -> None:
    """Ejecuta una ronda en paralelo sobre `targets`, con pre-flight y reconciliacion."""
    if not targets:
        return

    estimates = [
        estimate_call_cost(c.model, role, estimate_tokens(system + build_user(c)))
        for c in targets
    ]
    if not state.budget.preflight(estimates):
        state.status = "budget_exceeded"
        log.warning(
            "[%s] pre-flight rechazado: gastado=%.4f estimado=%.4f tope=%.4f",
            round_name, state.budget.spent_usd, sum(estimates), state.budget.limit_usd,
        )
        return

    sem = asyncio.Semaphore(MAX_CONCURRENCY)

    async def one(c: CompetitorState) -> None:
        async with sem:
            try:
                obj, res = await complete_json(
                    model=c.model, role=role, system=system,
                    user=build_user(c), schema=schema,
                )
            except Exception as exc:
                c.failed_round = round_name
                _record_call(
                    state, round_name=round_name, model=c.model, alias=c.alias,
                    input_tokens=0, output_tokens=0,
                    status="timeout" if "Timeout" in type(exc).__name__ else "failed",
                )
                log.warning("[%s] %s (%s) fallo: %s", round_name, c.alias, c.model.slug, exc)
                return
            on_success(c, obj)
            state.budget.reconcile(
                actual_call_cost(c.model, res.input_tokens, res.output_tokens)
            )
            _record_call(
                state, round_name=round_name, model=c.model, alias=c.alias,
                input_tokens=res.input_tokens, output_tokens=res.output_tokens, res=res,
            )

    await asyncio.gather(*(one(c) for c in targets), return_exceptions=True)


async def _run_r1(state: SessionState) -> None:
    system = SYSTEM_PROMPTS["R1"]
    user = build_r1_user(state.problem, state.history)

    def on_success(c: CompetitorState, obj: PropuestaRonda1) -> None:
        c.propuesta = obj
        c.active = True

    await _fan_out(
        state, list(state.competitors),
        round_name="R1", role=ROLES["R1"], system=system,
        build_user=lambda _c: user,
        schema=PropuestaRonda1,
        on_success=on_success,
    )


def _critiques_for(state: SessionState) -> dict[str, dict[str, list[str]]]:
    """Agrega y compacta las críticas de R2 de los competidores activos."""
    agg = aggregate_critiques(
        c.revision for c in active_competitors(state) if c.revision is not None
    )
    return compact_critiques(agg, state.max_round_input_tokens)


def _votes(state: SessionState) -> dict[str, str]:
    return {
        c.model.slug: c.consenso.voto_final
        for c in active_competitors(state)
        if c.consenso is not None
    }


async def _run_r2(state: SessionState) -> None:
    targets = active_competitors(state)
    propuestas = {c.alias: c.propuesta for c in targets}
    system = SYSTEM_PROMPTS["R2"]
    user = build_r2_user(state.problem, propuestas)
    def on_success(c: CompetitorState, obj: RevisionRonda2) -> None:
        c.revision = obj

    await _fan_out(
        state, targets,
        round_name="R2", role=ROLES["R2"], system=system,
        build_user=lambda _c: user,
        schema=RevisionRonda2,
        on_success=on_success,
    )


async def _run_r3(state: SessionState) -> None:
    targets = active_competitors(state)
    criticas = _critiques_for(state)
    system = SYSTEM_PROMPTS["R3"]

    def on_success(c: CompetitorState, obj: ConsensoRonda3) -> None:
        c.consenso = obj

    await _fan_out(
        state, targets,
        round_name="R3", role=ROLES["R3"], system=system,
        build_user=lambda c: build_r3_user(
            state.problem, c.alias, c.propuesta, criticas, c.revision
        ),
        schema=ConsensoRonda3,
        on_success=on_success,
    )


async def _run_auditor(state: SessionState) -> None:
    role = ROLES["AUDITOR"]
    system = SYSTEM_PROMPTS["AUDITOR"]
    targets = active_competitors(state)
    propuestas = {c.alias: c.propuesta for c in targets}
    user = build_auditor_user(
        state.problem, propuestas, _critiques_for(state), _votes(state)
    )

    est = estimate_call_cost(state.auditor, role, estimate_tokens(system + user))
    if not state.budget.preflight([est]):
        state.status = "budget_exceeded"
        log.warning("[AUDITOR] pre-flight rechazado")
        return

    try:
        obj, res = await complete_json(
            model=state.auditor, role=role, system=system, user=user,
            schema=DictamenAuditor,
        )
    except Exception as exc:
        log.warning("[AUDITOR] %s falló: %s", state.auditor.slug, exc)
        _record_call(
            state, round_name="AUDITOR", model=state.auditor, alias=None,
            input_tokens=0, output_tokens=0,
            status="timeout" if "Timeout" in type(exc).__name__ else "failed",
        )
        return

    state.dictamen = obj
    state.budget.reconcile(
        actual_call_cost(state.auditor, res.input_tokens, res.output_tokens)
    )
    _record_call(
        state, round_name="AUDITOR", model=state.auditor, alias=None,
        input_tokens=res.input_tokens, output_tokens=res.output_tokens, res=res,
    )


_NEUTRAL_DICTAMEN = DictamenAuditor(
    fallos_logicos_detectados=[],
    puntos_ciegos_comunes=[],
    veredicto="APROBADO_CON_CONDICIONES",
    justificacion_auditoria=(
        "El Auditor no emitió dictamen (falló o se omitió por presupuesto). "
        "Sintetizá sin su guía y señalá explícitamente que no hubo auditoría."
    ),
)


async def _run_motor(state: SessionState) -> AsyncIterator[str]:
    role = ROLES["MOTOR"]
    system = SYSTEM_PROMPTS["MOTOR"]
    targets = active_competitors(state)
    propuestas = {c.alias: c.propuesta for c in targets}
    user = build_motor_user(
        state.problem, propuestas, _critiques_for(state), _votes(state),
        state.dictamen or _NEUTRAL_DICTAMEN,
    )

    est = estimate_call_cost(state.motor, role, estimate_tokens(system + user))
    if not state.budget.preflight([est]):
        state.status = "budget_exceeded"
        yield "\n\n> [abortado: presupuesto agotado antes del Motor]\n"
        return

    partes: list[str] = []
    in_tok = out_tok = 0
    async for chunk in stream_text(model=state.motor, role=role, system=system, user=user):
        if chunk.delta:
            partes.append(chunk.delta)
            yield chunk.delta
        if chunk.finish_reason is not None:
            state.motor_finish_reason = chunk.finish_reason
        if chunk.input_tokens is not None:
            in_tok = chunk.input_tokens
            out_tok = chunk.output_tokens or 0

    if in_tok == 0:
        # El proveedor no devolvió usage: estimación de respaldo.
        in_tok = estimate_tokens(system + user)
        out_tok = estimate_tokens("".join(partes))

    state.budget.reconcile(actual_call_cost(state.motor, in_tok, out_tok))
    _record_call(
        state, round_name="MOTOR", model=state.motor, alias=None,
        input_tokens=in_tok, output_tokens=out_tok, res=None,
    )


# --------------------------------------------------------------------------
# Máquina de estados
# --------------------------------------------------------------------------

async def run_committee(state: SessionState) -> AsyncIterator[str]:
    """Generador SSE. Emite texto; al terminar, `state` tiene el resultado completo."""
    try:
        yield f"> [sesión {state.session_id} · {len(state.competitors)} competidores]\n\n"

        # --- Ronda 0 (Fase 5): contexto aportado antes del debate ---
        bloque = ""
        try:
            _settings = get_settings()
            bloque = gather_context(
                _settings.context_paths, _settings.context_max_chars_per_file
            )
        except Exception:
            log.exception("Ronda 0: no se pudo armar el contexto")
        if bloque:
            state.problem = f"{state.problem.strip()}\n\n{bloque}"
            yield "> [R0 ok - contexto aportado]\n\n"

        await _run_r1(state)
        if state.status == "budget_exceeded":
            yield "\n> [abortado: presupuesto agotado en R1]\n"
            return

        n_active = len(active_competitors(state))
        if not quorum_ok(state):
            state.status = "quorum_failed"
            yield f"\n> [abortado: quórum insuficiente ({n_active}/{MIN_QUORUM})]\n"
            return
        yield f"> [R1 ✓ {n_active}/{len(state.competitors)}]\n\n"

        await _run_r2(state)
        if state.status == "budget_exceeded":
            yield "\n> [abortado: presupuesto agotado en R2]\n"
            return
        yield "> [R2 ✓]\n\n"

        await _run_r3(state)
        if state.status == "budget_exceeded":
            yield "\n> [abortado: presupuesto agotado en R3]\n"
            return
        yield "> [R3 ✓]\n\n"

        await _run_auditor(state)
        if state.status == "budget_exceeded":
            yield "\n> [abortado: presupuesto agotado en el Auditor]\n"
            return
        if state.dictamen is None:
            yield "> [Auditor FALLO - se sintetiza sin dictamen]\n\n"
        else:
            yield "> [Auditor ok]\n\n"

        yield "\n---\n\n"
        async for delta in _run_motor(state):
            yield delta

        if state.status == "running":
            state.status = "completed"

    except asyncio.CancelledError:
        state.status = "cancelled"
        raise
    except GeneratorExit:
        state.status = "cancelled"
        raise
    except Exception as exc:
        state.status = "error"
        state.error = str(exc)
        log.exception("Sesión %s falló", state.session_id)
        yield f"\n\n> [error: {exc}]\n"