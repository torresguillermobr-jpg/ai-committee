"""Tests de storage.py (Fase 4). Usa DB temporal, no toca committee.db."""
import asyncio

from app import storage
from app.orchestrator import RoundRecord


def _rec(**kw):
    base = dict(
        round_name="R1", model_slug="deepseek/x", alias=None,
        prompt_version="v1", raw_json='{"a": 1}', latency_ms=120,
        input_tokens=10, output_tokens=20, status="ok",
    )
    base.update(kw)
    return RoundRecord(**base)


def _save(db, **kw):
    args = dict(
        session_id="s1", profile="dev", user_prompt="hola",
        alias_map={"deepseek/x": "Propuesta A"}, created_at=123.0,
        duration_ms=500, status="completed", estimated_cost_usd=0.001,
        total_input_tokens=10, total_output_tokens=20,
        round_records=[_rec()], db_path=db,
    )
    args.update(kw)
    return asyncio.run(storage.save_run(**args))


def test_init_db_creates_file(tmp_path):
    db = tmp_path / "t.db"
    asyncio.run(storage.init_db(db))
    assert db.exists()


def test_save_and_read_session(tmp_path):
    db = tmp_path / "t.db"
    asyncio.run(storage.init_db(db))
    _save(db)
    s = asyncio.run(storage.get_session("s1", db))
    assert s["session_id"] == "s1"
    assert s["total_input_tokens"] == 10
    assert s["total_output_tokens"] == 20
    assert s["status"] == "completed"
    assert s["alias_map_json"] == '{"deepseek/x": "Propuesta A"}'


def test_save_and_read_round_outputs(tmp_path):
    db = tmp_path / "t.db"
    asyncio.run(storage.init_db(db))
    _save(db)
    outs = asyncio.run(storage.get_round_outputs("s1", db))
    assert len(outs) == 1
    assert outs[0]["model_id"] == "deepseek/x"
    assert outs[0]["round_name"] == "R1"
    assert outs[0]["status"] == "ok"


def test_save_is_idempotent(tmp_path):
    db = tmp_path / "t.db"
    asyncio.run(storage.init_db(db))
    _save(db)
    _save(db)
    outs = asyncio.run(storage.get_round_outputs("s1", db))
    assert len(outs) == 1
    assert len(asyncio.run(storage.recent_sessions(db_path=db))) == 1


def test_recent_sessions_order(tmp_path):
    db = tmp_path / "t.db"
    asyncio.run(storage.init_db(db))
    _save(db, session_id="old", created_at=100.0)
    _save(db, session_id="new", created_at=200.0)
    rows = asyncio.run(storage.recent_sessions(db_path=db))
    assert [r["session_id"] for r in rows] == ["new", "old"]