"""Fuentes de contexto para la Ronda 0 (Fase 5).

Antes de R1 el orquestador junta un snapshot de datos y lo inyecta en el debate.
Deterministico: lo que corre lo define la config, nunca un LLM. La primera
fuente son archivos locales de texto/markdown que mantenes a mano.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("committee")

CONTEXT_MARKER = "=== CONTEXTO APORTADO (RONDA 0) ==="
TRUNC_MARK = "\n[...truncado]"


@dataclass(frozen=True)
class SourceResult:
    """Resultado de una fuente. `ok=False` significa que no aporto nada."""

    name: str
    content: str
    ok: bool
    detail: str = ""


def read_file_source(path: str | Path, max_chars: int = 8000) -> SourceResult:
    """Lee un archivo de texto y lo devuelve como snapshot. Nunca levanta."""
    p = Path(path)
    try:
        texto = p.read_text(encoding="utf-8")
    except FileNotFoundError:
        log.warning("Ronda 0: no existe la fuente %s", p)
        return SourceResult(str(p), "", False, "no existe")
    except UnicodeDecodeError:
        log.warning("Ronda 0: %s no es texto UTF-8", p)
        return SourceResult(str(p), "", False, "no es UTF-8")
    except OSError as exc:
        log.warning("Ronda 0: no se pudo leer %s (%s)", p, exc)
        return SourceResult(str(p), "", False, str(exc))

    texto = texto.strip()
    if not texto:
        return SourceResult(str(p), "", False, "vacio")

    if len(texto) > max_chars:
        return SourceResult(str(p), texto[:max_chars].rstrip() + TRUNC_MARK, True, "truncado")
    return SourceResult(str(p), texto, True, "ok")


def build_context_block(results: list[SourceResult]) -> str:
    """Arma el bloque inyectable. Devuelve '' si ninguna fuente aporto nada."""
    utiles = [r for r in results if r.ok and r.content]
    if not utiles:
        return ""
    partes = [CONTEXT_MARKER]
    for r in utiles:
        partes.append(f"--- fuente: {r.name} ---")
        partes.append(r.content)
    return "\n".join(partes)


def gather_context(paths: list[str], max_chars_per_file: int = 8000) -> str:
    """Lee todas las fuentes y devuelve el bloque de contexto (o '')."""
    resultados = [read_file_source(p, max_chars_per_file) for p in paths]
    if resultados and not any(r.ok for r in resultados):
        log.warning("Ronda 0: ninguna de las %d fuentes aporto contexto", len(resultados))
    return build_context_block(resultados)
