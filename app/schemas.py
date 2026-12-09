"""Contratos de datos del Comité de IA (Pydantic v2).

Fuente única de verdad del formato de salida de cada rol.
Se inyectan como JSON Schema en el system prompt (response_format=json_object),
NUNCA como response_format={"type": "json_schema"} (rompe con $defs/$ref en varios proveedores).
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class _Base(BaseModel):
    # extra="ignore": tolerante a campos alucinados. Ver nota abajo.
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)


class PropuestaRonda1(_Base):
    tesis: str = Field(..., max_length=900, description="Tesis central en 1-2 frases.")
    plan_accion: list[str] = Field(
        ..., min_length=1, max_length=5, description="Pasos concretos y accionables."
    )
    riesgos_principales: list[str] = Field(
        default_factory=list, max_length=3, description="Riesgos reales, no genéricos."
    )
    confianza: int | None = Field(
        default=None, ge=1, le=100,
        description="Confianza en la propia propuesta (1-100).",
    )


class CriticaIndividual(_Base):
    id_propuesta: str = Field(..., description='Alias anónimo, ej. "Propuesta A".')
    fortalezas: list[str] = Field(..., min_length=1, max_length=3)
    debilidades: list[str] = Field(..., min_length=1, max_length=3)


class RevisionRonda2(_Base):
    criticas: list[CriticaIndividual] = Field(..., min_length=1)
    mejor_propuesta_ajena: str = Field(
        ..., description='Alias de la mejor propuesta ajena, ej. "Propuesta C".'
    )


class ConsensoRonda3(_Base):
    voto_final: str = Field(..., description="Alias de la propuesta que respalda tras leer las críticas.")
    ajustes_obligatorios: list[str] = Field(default_factory=list, max_length=5)
    nivel_acuerdo: int = Field(..., ge=1, le=100)


class DictamenAuditor(_Base):
    fallos_logicos_detectados: list[str] = Field(default_factory=list)
    puntos_ciegos_comunes: list[str] = Field(default_factory=list)
    veredicto: Literal["APROBADO", "APROBADO_CON_CONDICIONES", "VETADO"]
    justificacion_auditoria: str = Field(..., max_length=2500)