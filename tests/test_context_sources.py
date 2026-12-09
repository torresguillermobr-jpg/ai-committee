"""Tests de app/context_sources.py (Ronda 0, Fase 5)."""
from app import context_sources as cs


def test_lee_archivo_y_arma_bloque(tmp_path):
    f = tmp_path / "contexto.md"
    f.write_text("# Notas\n\n- dato 1\n- dato 2\n", encoding="utf-8")
    res = cs.read_file_source(f)
    assert res.ok
    assert "dato 1" in res.content
    bloque = cs.build_context_block([res])
    assert cs.CONTEXT_MARKER in bloque
    assert "dato 1" in bloque


def test_archivo_inexistente_no_rompe(tmp_path):
    res = cs.read_file_source(tmp_path / "no-existe.md")
    assert not res.ok
    assert res.content == ""
    assert cs.build_context_block([res]) == ""


def test_archivo_vacio_no_aporta(tmp_path):
    f = tmp_path / "vacio.md"
    f.write_text("   \n\n", encoding="utf-8")
    assert not cs.read_file_source(f).ok


def test_trunca_al_maximo(tmp_path):
    f = tmp_path / "largo.md"
    f.write_text("x" * 5000, encoding="utf-8")
    res = cs.read_file_source(f, max_chars=100)
    assert res.ok
    assert res.detail == "truncado"
    assert cs.TRUNC_MARK in res.content
    assert len(res.content) <= 100 + len(cs.TRUNC_MARK)


def test_gather_junta_varias_fuentes(tmp_path):
    a = tmp_path / "a.md"
    a.write_text("contenido A", encoding="utf-8")
    b = tmp_path / "b.md"
    b.write_text("contenido B", encoding="utf-8")
    bloque = cs.gather_context([str(a), str(b)])
    assert "contenido A" in bloque
    assert "contenido B" in bloque


def test_gather_sin_fuentes_devuelve_vacio():
    assert cs.gather_context([]) == ""


def test_gather_ignora_las_que_fallan(tmp_path):
    a = tmp_path / "a.md"
    a.write_text("solo esta", encoding="utf-8")
    bloque = cs.gather_context([str(a), str(tmp_path / "no-existe.md")])
    assert "solo esta" in bloque
