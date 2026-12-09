"""Persistencia SQLite asincrona del Comite de IA (Fase 4).

Una fila en `sessions` por corrida; una fila en `round_outputs` por cada
llamada a un modelo en cada ronda. WAL activado para permitir lecturas
externas mientras el servidor corre.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import aiosqlite

DB_PATH = Path("committee.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id          TEXT PRIMARY KEY,
    created_at          REAL    NOT NULL,
    profile             TEXT    NOT NULL,
    user_prompt         TEXT    NOT NULL,
    alias_map_json      TEXT    NOT NULL,
    total_input_tokens  INTEGER NOT NULL,
    total_output_tokens INTEGER NOT NULL,
    estimated_cost_usd  REAL    NOT NULL,
    duration_ms         INTEGER NOT NULL,
    status              TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS round_outputs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      TEXT    NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    round_name      TEXT    NOT NULL,
    model_id        TEXT    NOT NULL,
    anonymous_alias TEXT,
    prompt_version  TEXT    NOT NULL,
    raw_json        TEXT    NOT NULL,
    latency_ms      INTEGER NOT NULL,
    input_tokens    INTEGER NOT NULL,
    output_tokens   INTEGER NOT NULL,
    status          TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_round_outputs_session ON round_outputs(session_id);
CREATE INDEX IF NOT EXISTS idx_sessions_created ON sessions(created_at DESC);
"""


async def _connect(db_path: Path | str = DB_PATH) -> aiosqlite.Connection:
    db = await aiosqlite.connect(db_path)
    db.row_factory = aiosqlite.Row
    await db.execute("PRAGMA journal_mode=WAL;")
    await db.execute("PRAGMA foreign_keys=ON;")
    return db


async def init_db(db_path: Path | str = DB_PATH) -> None:
    """Crea el esquema si no existe. Idempotente."""
    db = await _connect(db_path)
    try:
        await db.executescript(SCHEMA)
        await db.commit()
    finally:
        await db.close()


async def save_run(
    *,
    session_id: str,
    profile: str,
    user_prompt: str,
    alias_map: dict[str, str],
    created_at: float,
    duration_ms: int,
    status: str,
    estimated_cost_usd: float,
    total_input_tokens: int,
    total_output_tokens: int,
    round_records: Iterable[Any] = (),
    db_path: Path | str = DB_PATH,
) -> None:
    """Persiste una corrida completa en una sola transaccion.

    Idempotente: re-guardar la misma session_id reemplaza la fila y sus
    round_outputs en vez de duplicarlos.
    """
    rows = [
        (
            session_id,
            r.round_name,
            r.model_slug,
            r.alias,
            r.prompt_version,
            r.raw_json,
            int(r.latency_ms),
            int(r.input_tokens),
            int(r.output_tokens),
            r.status,
        )
        for r in round_records
    ]

    db = await _connect(db_path)
    try:
        await db.execute(
            """
            INSERT OR REPLACE INTO sessions (
                session_id, created_at, profile, user_prompt, alias_map_json,
                total_input_tokens, total_output_tokens, estimated_cost_usd,
                duration_ms, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                float(created_at),
                profile,
                user_prompt,
                json.dumps(alias_map, ensure_ascii=False),
                int(total_input_tokens),
                int(total_output_tokens),
                float(estimated_cost_usd),
                int(duration_ms),
                status,
            ),
        )
        await db.execute("DELETE FROM round_outputs WHERE session_id = ?", (session_id,))
        if rows:
            await db.executemany(
                """
                INSERT INTO round_outputs (
                    session_id, round_name, model_id, anonymous_alias,
                    prompt_version, raw_json, latency_ms, input_tokens,
                    output_tokens, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        await db.commit()
    finally:
        await db.close()


async def get_session(session_id: str, db_path: Path | str = DB_PATH) -> dict | None:
    db = await _connect(db_path)
    try:
        cur = await db.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,))
        row = await cur.fetchone()
        return dict(row) if row else None
    finally:
        await db.close()


async def get_round_outputs(session_id: str, db_path: Path | str = DB_PATH) -> list[dict]:
    db = await _connect(db_path)
    try:
        cur = await db.execute(
            "SELECT * FROM round_outputs WHERE session_id = ? ORDER BY id", (session_id,)
        )
        rows = await cur.fetchall()
        return [dict(r) for r in rows]
    finally:
        await db.close()


async def recent_sessions(limit: int = 20, db_path: Path | str = DB_PATH) -> list[dict]:
    db = await _connect(db_path)
    try:
        cur = await db.execute(
            "SELECT * FROM sessions ORDER BY created_at DESC LIMIT ?", (int(limit),)
        )
        rows = await cur.fetchall()
        return [dict(r) for r in rows]
    finally:
        await db.close()