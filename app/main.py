"""Puente SSE compatible con OpenAI para Open WebUI - Fase 3.

El comite corre de verdad: `run_committee` del orquestador produce los chunks.
El andamiaje de transporte de Fase 1 se mantiene intacto:
1. Auth Bearer con comparacion en tiempo constante.
2. Corrida unica activa: una peticion nueva cancela la anterior ("Regenerar").
3. Deteccion de desconexion del cliente con watcher + asyncio.wait.
4. Propagacion del finish_reason real y cierre explicito con [DONE].

NOTA: este archivo es ASCII puro a proposito. Los caracteres no-ASCII se
escriben con escapes \\u para que ningun editor o shell los corrompa.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import AsyncIterator, Literal

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from app.config import PROFILES, Profile, Settings, get_settings
from app.orchestrator import build_session, run_committee
from app.prices import refresh_prices
from app import storage

log = logging.getLogger("committee")

VIRTUAL_MODELS: dict[str, Profile] = {
    "comite-ia-dev": Profile.DEV,
    "comite-ia-prod": Profile.PROD,
}

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}

FinishReason = Literal["stop", "length", "error"]

# --------------------------------------------------------------------------- #
# Auth
# --------------------------------------------------------------------------- #

_bearer = HTTPBearer(auto_error=False)


async def require_auth(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    settings: Settings = Depends(get_settings),
) -> None:
    expected = settings.committee_api_key.get_secret_value().encode()
    provided = (credentials.credentials if credentials else "").encode()
    if not provided or not secrets.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API key inv\u00e1lida o ausente",
            headers={"WWW-Authenticate": "Bearer"},
        )


# --------------------------------------------------------------------------- #
# Contratos de entrada
# --------------------------------------------------------------------------- #

class ChatMessage(BaseModel):
    model_config = {"extra": "ignore"}
    role: str
    content: str | list[dict] | None = None


class ChatCompletionRequest(BaseModel):
    model_config = {"extra": "ignore"}
    model: str
    messages: list[ChatMessage] = Field(min_length=1)
    stream: bool = False


def _text_of(message: ChatMessage) -> str:
    """Texto plano de un mensaje, sea string o lista de partes multimodales."""
    content = message.content
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        ).strip()
    return ""


def _split_conversation(messages: list[ChatMessage]) -> tuple[str, str]:
    """Devuelve (historial, prompt).

    El historial excluye el ultimo mensaje de usuario: entra en R1 como
    contexto de solo lectura, no como parte del problema a resolver.
    """
    last_idx = next(
        (
            i
            for i in range(len(messages) - 1, -1, -1)
            if messages[i].role == "user" and _text_of(messages[i])
        ),
        -1,
    )
    if last_idx < 0:
        return "", ""
    history = "\n".join(
        f"{m.role}: {_text_of(m)}" for m in messages[:last_idx] if _text_of(m)
    )
    return history, _text_of(messages[last_idx])


def _is_internal_task(body: ChatCompletionRequest) -> bool:
    """Open WebUI manda tareas internas (titulo, tags) con el patron ### Task:.
    Sin este filtro, cada una dispara el comite completo."""
    return any("### Task:" in _text_of(m) for m in body.messages)


# --------------------------------------------------------------------------- #
# Transporte SSE
# --------------------------------------------------------------------------- #

def _sse_chunk(content: str, *, model: str, finish_reason: str | None = None) -> str:
    """Un chunk en el formato exacto que espera Open WebUI."""
    payload = {
        "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": {"content": content} if content else {},
                "finish_reason": finish_reason,
            }
        ],
    }
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@dataclass(frozen=True, slots=True)
class StreamEnd:
    """Centinela que el productor encola para cerrar el stream."""
    finish_reason: FinishReason


# --------------------------------------------------------------------------- #
# Corrida unica activa
# --------------------------------------------------------------------------- #

class ActiveRun:
    """Registro de la corrida en curso. Uso single-user: una sola a la vez.

    Sin lock a proposito: asyncio es cooperativo y no hay `await` entre la
    lectura y la escritura del estado, asi que la seccion critica es atomica.
    """

    def __init__(self) -> None:
        self._task: asyncio.Task[None] | None = None
        self._run_id: str | None = None

    def supersede(self) -> str | None:
        """Cancela la corrida anterior y devuelve su run_id (o None)."""
        previous_id, task = self._run_id, self._task
        self._task, self._run_id = None, None
        if task is not None and not task.done():
            task.cancel()
        return previous_id

    def register(self, task: asyncio.Task[None], run_id: str) -> None:
        self._task, self._run_id = task, run_id

    def release(self, run_id: str) -> None:
        if self._run_id == run_id:
            self._task, self._run_id = None, None


ACTIVE_RUN = ActiveRun()


# --------------------------------------------------------------------------- #
# Productor real: el comite
# --------------------------------------------------------------------------- #

async def _persist_run(state, prompt: str, profile, *, cancelled: bool) -> None:
    """Persiste la corrida sin que la cancelacion del productor la aborte.

    _sse_stream cancela al productor apenas emite StreamEnd, y ese cancel cae
    justo mientras se escribe en la base. Por eso la escritura corre en una
    task aparte (shield) y la esperamos aunque nos cancelen.
    """
    async def _write() -> None:
        try:
            alias_map: dict[str, str] = {}
            for c in getattr(state, "competitors", []):
                slug = getattr(getattr(c, "model", None), "slug", None)
                alias = getattr(c, "alias", None)
                if slug and alias:
                    alias_map[slug] = alias
            for r in getattr(state, "round_records", []):
                if getattr(r, "alias", None) and r.model_slug not in alias_map:
                    alias_map[r.model_slug] = r.alias

            status = "cancelled" if cancelled else getattr(state, "status", "unknown")
            created_at = float(getattr(state, "created_at", time.time()))
            duration_ms = int(max(0.0, time.time() - created_at) * 1000)

            await storage.save_run(
                session_id=state.session_id,
                profile=profile.value if hasattr(profile, "value") else str(profile),
                user_prompt=prompt,
                alias_map=alias_map,
                created_at=created_at,
                duration_ms=duration_ms,
                status=status,
                estimated_cost_usd=state.budget.spent_usd,
                total_input_tokens=state.total_input_tokens,
                total_output_tokens=state.total_output_tokens,
                round_records=state.round_records,
            )
            log.info(
                "Corrida %s persistida (status=%s, %d round_outputs)",
                state.session_id, status, len(state.round_records),
            )
        except Exception:
            log.exception("No se pudo persistir la corrida %s", getattr(state, "session_id", "?"))

    task = asyncio.ensure_future(_write())
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            pass
        raise


async def _committee_producer(
    queue: asyncio.Queue[str | StreamEnd],
    run_id: str,
    prompt: str,
    history: str,
    model: str,
    profile: Profile,
) -> None:
    settings = get_settings()
    state = build_session(
        session_id=run_id,
        problem=prompt,
        history=history,
        committee=PROFILES[profile],
        budget_limit_usd=settings.max_session_cost_usd,
        max_round_input_tokens=settings.max_round_input_tokens,
    )
    cancelled = False
    try:
        async for chunk in run_committee(state):
            await queue.put(_sse_chunk(chunk, model=model))

        finish: FinishReason = "stop"
        if state.status in {"error", "quorum_failed", "budget_exceeded"}:
            finish = "error"
        elif state.motor_finish_reason == "length":
            finish = "length"
        await queue.put(StreamEnd(finish))
    except asyncio.CancelledError:
        cancelled = True
        raise
    except Exception:
        log.exception("Fallo en la corrida %s", run_id)
        await queue.put(StreamEnd("error"))
    finally:
        await _persist_run(state, prompt, profile, cancelled=cancelled)
        log.info(
            "Corrida %s status=%s costo=$%.4f restante=$%.4f",
            run_id,
            state.status,
            state.budget.spent_usd,
            state.budget.remaining_usd,
        )
        for c in state.competitors:
            log.info(
                "  %s %s activo=%s fallo=%s",
                c.alias,
                c.model.slug,
                c.active,
                c.failed_round,
            )
        if state.dictamen is not None:
            log.info("  dictamen: %s", state.dictamen.veredicto)


async def _watch_disconnect(request: Request, interval_s: float = 0.5) -> None:
    """Termina cuando el cliente cierra el socket."""
    while True:
        if await request.is_disconnected():
            return
        await asyncio.sleep(interval_s)


async def _sse_stream(
    request: Request,
    run_id: str,
    prompt: str,
    history: str,
    model: str,
    profile: Profile,
) -> AsyncIterator[str]:
    queue: asyncio.Queue[str | StreamEnd] = asyncio.Queue()
    worker = asyncio.create_task(
        _committee_producer(queue, run_id, prompt, history, model, profile)
    )
    watcher = asyncio.create_task(_watch_disconnect(request))
    finish_reason: FinishReason = "stop"
    try:
        while True:
            getter = asyncio.create_task(queue.get())
            done, _ = await asyncio.wait(
                {getter, watcher}, return_when=asyncio.FIRST_COMPLETED
            )
            if watcher in done:
                getter.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await getter
                log.info("Cliente desconectado en la corrida %s", run_id)
                return
            item = getter.result()
            if isinstance(item, StreamEnd):
                finish_reason = item.finish_reason
                break
            yield item
    finally:
        for task in (worker, watcher):
            if not task.done():
                task.cancel()
        await asyncio.gather(worker, watcher, return_exceptions=True)

    if finish_reason == "length":
        yield _sse_chunk(
            "\n\n\u26a0\ufe0f El Motor alcanz\u00f3 el techo de tokens: "
            "el plan puede estar incompleto.\n",
            model=model,
        )
    elif finish_reason == "error":
        yield _sse_chunk(
            "\n\n\u26a0\ufe0f La corrida termin\u00f3 con error. "
            "Revis\u00e1 los logs del backend.\n",
            model=model,
        )
    wire_finish = "length" if finish_reason == "length" else "stop"
    yield _sse_chunk("", model=model, finish_reason=wire_finish)
    yield "data: [DONE]\n\n"


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #

@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(asctime)s %(levelname)-8s %(name)s | %(message)s",
    )
    log.info(
        "Comit\u00e9 de IA arrancando \u00b7 perfil=%s",
        settings.committee_profile.value,
    )
    for model in settings.committee.competitors:
        log.info("  competidor: %s (%s)", model.slug, model.provider.value)
    log.info("  auditor:    %s", settings.committee.auditor.slug)
    log.info("  motor:      %s", settings.committee.motor.slug)
    log.info("  tope por sesion: $%.2f", settings.max_session_cost_usd)
    await storage.init_db()
    if settings.refresh_prices_on_startup:
        cambios = await refresh_prices()
        for linea in cambios:
            log.info("precio actualizado | %s", linea)
        if not cambios:
            log.info("Precios: se usan los hardcodeados de config.py")
    yield
    log.info("Comit\u00e9 de IA detenido")


app = FastAPI(title="Comit\u00e9 de IA", version="0.3.0", lifespan=lifespan)


@app.get("/health")
async def health(settings: Settings = Depends(get_settings)) -> dict:
    return {
        "status": "ok",
        "profile": settings.committee_profile.value,
        "models": sorted(VIRTUAL_MODELS),
    }


@app.get("/v1/models")
async def list_models(_: None = Depends(require_auth)) -> dict:
    created = int(time.time())
    return {
        "object": "list",
        "data": [
            {
                "id": model_id,
                "object": "model",
                "created": created,
                "owned_by": "committee",
            }
            for model_id in VIRTUAL_MODELS
        ],
    }


@app.post("/v1/chat/completions")
async def chat_completions(
    body: ChatCompletionRequest,
    request: Request,
    _: None = Depends(require_auth),
) -> StreamingResponse:
    if body.model not in VIRTUAL_MODELS:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Modelo desconocido: {body.model}. Disponibles: {sorted(VIRTUAL_MODELS)}",
        )

    history, prompt = _split_conversation(body.messages)
    if not prompt:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No se encontr\u00f3 un mensaje de usuario con contenido de texto.",
        )

    if _is_internal_task(body):
        log.info("Tarea interna de Open WebUI detectada, se responde sin comite")
        async def task_stream() -> AsyncIterator[str]:
            yield _sse_chunk("OK", model=body.model)
            yield _sse_chunk("", model=body.model, finish_reason="stop")
            yield "data: [DONE]\n\n"
        return StreamingResponse(
            task_stream(),
            media_type="text/event-stream; charset=utf-8",
            headers=SSE_HEADERS,
        )

    profile = VIRTUAL_MODELS[body.model]
    run_id = uuid.uuid4().hex[:12]
    superseded = ACTIVE_RUN.supersede()
    if superseded:
        log.info("Corrida %s reemplazada por %s", superseded, run_id)

    async def event_stream() -> AsyncIterator[str]:
        task = asyncio.current_task()
        if task is not None:
            ACTIVE_RUN.register(task, run_id)
        try:
            async for chunk in _sse_stream(
                request, run_id, prompt, history, body.model, profile
            ):
                yield chunk
        except asyncio.CancelledError:
            log.info("Corrida %s cancelada", run_id)
            raise
        finally:
            ACTIVE_RUN.release(run_id)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream; charset=utf-8",
        headers=SSE_HEADERS,
    )