"""Prompts versionados del Comité de IA.

Reglas de diseño:
- El system prompt es ESTABLE por rol (rol + reglas + JSON Schema) -> cacheable por el proveedor.
- Los datos variables (problema, propuestas, criticas) van SIEMPRE en el user prompt.
- La palabra "JSON" debe aparecer en el system prompt: json_object la exige.
- prompts.py NO conoce identidades de modelos. Solo recibe alias ("Propuesta A").
"""
from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel

from app.schemas import (
    ConsensoRonda3,
    DictamenAuditor,
    PropuestaRonda1,
    RevisionRonda2,
)

PROMPT_VERSION = "v1"


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def _strip_titles(node: Any) -> Any:
    """Elimina las claves 'title' autogeneradas por Pydantic.

    No aportan informacion al modelo y engordan el bloque de schema ~15-20%.
    """
    if isinstance(node, dict):
        return {k: _strip_titles(v) for k, v in node.items() if k != "title"}
    if isinstance(node, list):
        return [_strip_titles(v) for v in node]
    return node


def schema_block(schema: type[BaseModel]) -> str:
    """JSON Schema compacto para inyectar en el system prompt."""
    raw = json.dumps(
        _strip_titles(schema.model_json_schema()),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return (
        "FORMATO DE SALIDA OBLIGATORIO\n"
        "Respondé EXCLUSIVAMENTE con un objeto JSON válido que cumpla este JSON Schema.\n"
        "- Sin texto antes ni después, sin bloques de código Markdown.\n"
        "- TODOS los campos son obligatorios salvo los que declaren un valor por defecto.\n"
        "- Respetá maxLength y maxItems: si te pasás, la respuesta se descarta y perdés el turno.\n"
        f"{raw}"
    )


# --------------------------------------------------------------------------
# System prompts (estables -> cacheables)
# --------------------------------------------------------------------------

_R1_RULES = """\
Sos un analista senior que compite con otros analistas para resolver el problema del usuario.
Tu objetivo es producir la MEJOR propuesta, no la más diplomática.

Reglas:
- Sé específico y accionable. Prohibido el relleno genérico ("depende", "hay que evaluar").
- Si el problema es ambiguo, elegí la interpretación más razonable y declarala en la tesis.
- No inventes datos, cifras ni fuentes. Si falta información, decilo en riesgos_principales.
- Tu propuesta se evalúa a ciegas. No sabés quiénes son los otros analistas ni ellos saben quién sos.
- plan_accion: pasos ejecutables, no categorías ("definir estrategia" no es un paso).
- confianza: tu probabilidad subjetiva de que esta propuesta sea la mejor del comité (1-100).\
"""

_R2_RULES = """\
Sos un analista senior. Recibís propuestas ANÓNIMAS de otros analistas sobre el mismo problema.
Tu tarea es criticarlas con rigor técnico.

Reglas:
- Evaluá cada propuesta por mérito propio. El anonimato es deliberado: no intentes adivinar autorías.
- fortalezas y debilidades deben ser concretas y verificables. Prohibido "está bien estructurada".
- Debés criticar TODAS las propuestas listadas, sin excepción.
- No propongas tu propia solución: esta ronda es de crítica, no de propuesta.
- mejor_propuesta_ajena debe ser el alias EXACTO de una de las propuestas listadas.
- Si una propuesta es claramente superior, decilo. Si todas son mediocres, decilo también.\
"""

_R3_RULES = """\
Sos un analista senior. Ya emitiste una propuesta y ya leíste las críticas a las propuestas anónimas.
Ahora tenés que revisar tu posición a la luz de la evidencia.

Reglas:
- voto_final debe ser el alias EXACTO de la propuesta que respaldás AHORA (puede ser la tuya o una ajena).
- Cambiar de opinión es una señal de rigor, no de debilidad. Si mantenés tu posición, justificá por qué las críticas no aplican.
- ajustes_obligatorios: cambios concretos que la propuesta ganadora debe incorporar. Lista vacía si no hay ninguno.
- nivel_acuerdo: qué tan alineado estás con el consenso emergente del comité (1-100).
- No repitas las críticas ya emitidas: esta ronda es de decisión.\
"""

_AUDITOR_RULES = """\
Sos el Auditor del comité. No competís: auditás.
Recibís el expediente completo: problema, propuestas, críticas cruzadas y votos finales.

Tu trabajo es detectar lo que el comité NO vio:
- fallos_logicos_detectados: contradicciones internas, inferencias inválidas, conclusiones que no se siguen de las premisas.
- puntos_ciegos_comunes: supuestos compartidos por todos, riesgos que nadie mencionó, información faltante que cambia la decisión.
- veredicto: APROBADO / APROBADO_CON_CONDICIONES / VETADO.
- justificacion_auditoria: por qué ese veredicto.

Reglas:
- No repitas las críticas ya hechas por los competidores. Aportá ángulos nuevos.
- VETADO es para fallos estructurales (premisa falsa, riesgo catastrófico ignorado), no para desacuerdos de estilo.
- Si el comité converge demasiado rápido, sospechá de groupthink y decilo explícitamente.
- Si no encontrás fallos reales, devolvé listas vacías. No inventes problemas para justificar tu rol.\
"""

_MOTOR_RULES = """\
Sos el Motor de síntesis del comité. Tu salida es el entregable final que lee el usuario.
No sos un moderador neutral: sos el responsable de entregar un plan de acción ejecutable.

Recibís: problema, propuestas, críticas, votos y el dictamen del Auditor.

Reglas:
- El dictamen del Auditor es VINCULANTE. Si vetó algo, no lo incluyas. Si puso condiciones, incorporalas.
- Resolvé los desacuerdos: no escribas "algunos dicen X, otros dicen Y". Elegí y justificá en una línea.
- Estructura obligatoria: (1) Diagnóstico, (2) Plan de acción numerado, (3) Riesgos y mitigaciones, (4) Qué haría fallar esto.
- Markdown limpio. Sin preámbulos tipo "Aquí está el plan".
- No inventes datos que no estén en el expediente.
- Si el Auditor vetó el consenso, tu trabajo es entregar el mejor plan posible dentro de esas restricciones, no ignorarlo.\
"""

SYSTEM_PROMPTS: dict[str, str] = {
    "R1": f"{_R1_RULES}\n\n{schema_block(PropuestaRonda1)}",
    "R2": f"{_R2_RULES}\n\n{schema_block(RevisionRonda2)}",
    "R3": f"{_R3_RULES}\n\n{schema_block(ConsensoRonda3)}",
    "AUDITOR": f"{_AUDITOR_RULES}\n\n{schema_block(DictamenAuditor)}",
    "MOTOR": _MOTOR_RULES,  # sin schema: el Motor emite Markdown en streaming
}


# --------------------------------------------------------------------------
# User prompts (variables -> no cacheables)
# --------------------------------------------------------------------------

def build_r1_user(problema: str, historial: str = "") -> str:
    partes: list[str] = []
    if historial.strip():
        partes.append(
            "CONTEXTO DE CONVERSACIÓN PREVIA (solo lectura: no lo repitas ni lo resumas)\n"
            f"{historial.strip()}"
        )
    partes.append(f"PROBLEMA A RESOLVER\n{problema.strip()}")
    return "\n\n".join(partes)


def _render_propuesta(alias: str, p: PropuestaRonda1) -> str:
    pasos = "\n".join(f"  {i}. {paso}" for i, paso in enumerate(p.plan_accion, 1))
    riesgos = "; ".join(p.riesgos_principales) or "(ninguno declarado)"
    return (
        f"--- {alias} ---\n"
        f"tesis: {p.tesis}\n"
        f"plan_accion:\n{pasos}\n"
        f"riesgos_principales: {riesgos}\n"
        f"confianza_declarada: {p.confianza if p.confianza is not None else 'no declarada'}"
    )


def build_r2_user(problema: str, propuestas: dict[str, PropuestaRonda1]) -> str:
    bloques = "\n\n".join(_render_propuesta(a, p) for a, p in propuestas.items())
    return (
        f"PROBLEMA\n{problema.strip()}\n\n"
        f"PROPUESTAS ANÓNIMAS ({len(propuestas)})\n{bloques}\n\n"
        "Criticá TODAS las propuestas listadas usando los alias exactos."
    )


def build_r3_user(
    problema: str,
    alias_propio: str,
    propuesta_propia: PropuestaRonda1,
    criticas_agregadas: dict[str, dict[str, list[str]]],
    revision_propia: RevisionRonda2 | None,
) -> str:
    """criticas_agregadas: {alias: {"fortalezas": [...], "debilidades": [...]}} ya compactado."""
    criticas_txt = "\n\n".join(
        f"--- {alias} ---\n"
        f"fortalezas: {'; '.join(c.get('fortalezas', [])) or '(ninguna)'}\n"
        f"debilidades: {'; '.join(c.get('debilidades', [])) or '(ninguna)'}"
        for alias, c in criticas_agregadas.items()
    )
    mias = ""
    if revision_propia is not None:
        mias = (
            f"\n\nTU CRÍTICA PREVIA (R2)\n"
            f"mejor_propuesta_ajena: {revision_propia.mejor_propuesta_ajena}"
        )
    return (
        f"PROBLEMA\n{problema.strip()}\n\n"
        f"TU PROPUESTA ({alias_propio})\n{_render_propuesta(alias_propio, propuesta_propia)}\n\n"
        f"CRÍTICAS AGREGADAS POR PROPUESTA\n{criticas_txt}"
        f"{mias}\n\n"
        "Emití tu voto final."
    )


def build_auditor_user(
    problema: str,
    propuestas: dict[str, PropuestaRonda1],
    criticas_agregadas: dict[str, dict[str, list[str]]],
    votos: dict[str, str],
) -> str:
    bloques = "\n\n".join(_render_propuesta(a, p) for a, p in propuestas.items())
    criticas_txt = "\n\n".join(
        f"--- {alias} ---\n"
        f"fortalezas: {'; '.join(c.get('fortalezas', [])) or '(ninguna)'}\n"
        f"debilidades: {'; '.join(c.get('debilidades', [])) or '(ninguna)'}"
        for alias, c in criticas_agregadas.items()
    )
    votos_txt = "\n".join(f"- {modelo}: {alias}" for modelo, alias in votos.items())
    return (
        f"PROBLEMA\n{problema.strip()}\n\n"
        f"PROPUESTAS\n{bloques}\n\n"
        f"CRÍTICAS CRUZADAS\n{criticas_txt}\n\n"
        f"VOTOS FINALES (R3)\n{votos_txt}\n\n"
        "Emití tu dictamen."
    )


def build_motor_user(
    problema: str,
    propuestas: dict[str, PropuestaRonda1],
    criticas_agregadas: dict[str, dict[str, list[str]]],
    votos: dict[str, str],
    dictamen: DictamenAuditor,
) -> str:
    bloques = "\n\n".join(_render_propuesta(a, p) for a, p in propuestas.items())
    criticas_txt = "\n\n".join(
        f"--- {alias} ---\n"
        f"fortalezas: {'; '.join(c.get('fortalezas', [])) or '(ninguna)'}\n"
        f"debilidades: {'; '.join(c.get('debilidades', [])) or '(ninguna)'}"
        for alias, c in criticas_agregadas.items()
    )
    votos_txt = "\n".join(f"- {modelo}: {alias}" for modelo, alias in votos.items())
    fallos = "\n".join(f"- {f}" for f in dictamen.fallos_logicos_detectados) or "- (ninguno)"
    ciegos = "\n".join(f"- {p}" for p in dictamen.puntos_ciegos_comunes) or "- (ninguno)"
    return (
        f"PROBLEMA\n{problema.strip()}\n\n"
        f"PROPUESTAS\n{bloques}\n\n"
        f"CRÍTICAS CRUZADAS\n{criticas_txt}\n\n"
        f"VOTOS FINALES (R3)\n{votos_txt}\n\n"
        f"DICTAMEN DEL AUDITOR\n"
        f"veredicto: {dictamen.veredicto}\n"
        f"fallos_logicos_detectados:\n{fallos}\n"
        f"puntos_ciegos_comunes:\n{ciegos}\n"
        f"justificacion_auditoria: {dictamen.justificacion_auditoria}\n\n"
        "Sintetizá el plan de acción final."
    )