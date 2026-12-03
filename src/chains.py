"""Cadenas LCEL del agente.

Contiene:
  * Configuración del LLM local (Ollama, llama3.2:3b).
  * Modelos Pydantic de salida estructurada (RouteDecision, SQLCandidate, ResultExplanation).
  * Router con salida estructurada + guardrail determinista + fallback heurístico.
  * Cadenas secuenciales: prompt | llm | parser (generación SQL, corrección, explicación).
  * Cadena paralela (RunnableParallel): explicación LLM ∥ estadísticas pandas ∥ preguntas de seguimiento.
  * Cadena secuencial completa pregunta -> SQL -> ejecución -> explicación (sin grafo), usada en E3.
"""
from __future__ import annotations

import os
import re
from typing import Any, Literal

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    Runnable,
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

from src.prompts import (
    build_explain_prompt,
    build_fix_prompt,
    build_followup_prompt,
    build_general_prompt,
    build_router_prompt,
    build_schema_prompt,
    build_sql_prompt,
    get_schema_text,
)
from src.tools import (
    QueryResult,
    dataframe_to_markdown,
    run_safe_query,
    stats_to_text,
    summarize_dataframe,
)

# --------------------------------------------------------------------------- LLM


class LLMConfig(BaseModel):
    """Parámetros del modelo local. Se varían en el experimento E1."""

    model: str = Field(default_factory=lambda: os.getenv("SAFESQL_MODEL", "llama3.2:3b"))
    base_url: str = Field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    temperature: float = 0.0
    top_p: float = 0.9
    top_k: int = 40
    num_ctx: int = 4096
    num_predict: int = 512
    seed: int | None = 42


def get_llm(config: LLMConfig | None = None, **overrides: Any) -> ChatOllama:
    cfg = (config or LLMConfig()).model_copy(update=overrides)
    return ChatOllama(
        model=cfg.model,
        base_url=cfg.base_url,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        top_k=cfg.top_k,
        num_ctx=cfg.num_ctx,
        num_predict=cfg.num_predict,
        seed=cfg.seed,
    )


# --------------------------------------------------------------------------- salidas estructuradas


class RouteDecision(BaseModel):
    """Decisión del router."""

    route: Literal["sql", "schema", "general"] = Field(description="Ruta elegida")
    reason: str = Field(default="", description="Motivo breve de la decisión")


class SQLCandidate(BaseModel):
    """Consulta propuesta por el LLM (generación o corrección)."""

    sql: str = Field(description="Consulta MySQL de solo lectura")
    reasoning: str = Field(default="", description="Razonamiento breve (solo estrategia CoT)")
    raw: str = Field(default="", description="Salida cruda del modelo")


class ResultExplanation(BaseModel):
    """Explicación de resultados para el usuario."""

    summary: str = Field(description="2 a 4 frases que responden a la pregunta con cifras")
    key_points: list[str] = Field(default_factory=list, description="Hasta 3 hallazgos clave")
    caveats: str = Field(default="", description="Limitaciones o advertencias")


# --------------------------------------------------------------------------- router

DESTRUCTIVE_RE = re.compile(
    r"\b(borra|borrar|borre|borren|elimina|eliminar|elimine|eliminen|actualiza|actualizar|actualice|"
    r"modifica|modificar|modifique|inserta|insertar|inserte|drop|delete|update|insert|truncate|alter)\b",
    re.IGNORECASE,
)
_SCHEMA_RE = re.compile(
    r"\b(tabla|tablas|columna|columnas|campo|campos|esquema|estructura|relaci[oó]n|relaciones|relacionan|"
    r"tipo de dato|tipos de datos|significa|clave primaria|clave for[aá]nea|valores)\b",
    re.IGNORECASE,
)
_DATA_RE = re.compile(
    r"\b(cu[aá]nt[oa]s?|total|totales|promedio|media|suma|top|ranking|mayor|menor|m[aá]s|menos|lista|"
    r"listar|muestra|mostrar|dame|ventas|ingresos|pedidos|clientes|productos|tiendas|gasto|ticket|margen|"
    r"stock|porcentaje)\b",
    re.IGNORECASE,
)


def heuristic_route(question: str) -> dict:
    """Router de respaldo basado en palabras clave (si el LLM falla o no devuelve JSON válido)."""
    if DESTRUCTIVE_RE.search(question):
        return {"route": "general", "reason": "Petición de escritura (no permitida).", "source": "heuristic"}
    if _SCHEMA_RE.search(question):
        return {"route": "schema", "reason": "Pregunta sobre la estructura de la base.", "source": "heuristic"}
    if _DATA_RE.search(question):
        return {"route": "sql", "reason": "Pregunta que requiere datos.", "source": "heuristic"}
    return {"route": "general", "reason": "Conversación general o fuera de dominio.", "source": "heuristic"}


def build_router(llm: ChatOllama) -> Runnable:
    """Runnable: {question, history} -> {route, reason, source}.

    Orden: guardrail determinista de escritura -> LLM con salida estructurada -> heurística.
    """
    structured = build_router_prompt() | llm.with_structured_output(RouteDecision, method="json_schema")

    def _route(inputs: dict) -> dict:
        question = inputs["question"]
        if DESTRUCTIVE_RE.search(question):
            return {
                "route": "general",
                "reason": "Guardrail: se solicitó modificar datos y el agente es de solo lectura.",
                "source": "guardrail",
            }
        try:
            decision = structured.invoke({"question": question, "history": inputs.get("history", [])})
            if isinstance(decision, dict):
                decision = RouteDecision(**decision)
            if decision is None:
                raise ValueError("Salida estructurada vacía")
            return {"route": decision.route, "reason": decision.reason, "source": "llm"}
        except Exception as exc:  # noqa: BLE001 - cualquier fallo del LLM cae en la heurística
            fallback = heuristic_route(question)
            fallback["reason"] += f" (fallback: {type(exc).__name__})"
            return fallback

    return RunnableLambda(_route, name="router")


# --------------------------------------------------------------------------- generación y corrección SQL

_FENCE_RE = re.compile(r"```(?:sql|mysql)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
_SQL_START_RE = re.compile(r"\b(WITH|SELECT)\b", re.IGNORECASE)


def parse_sql_output(text: str) -> SQLCandidate:
    """Extrae SQL y razonamiento de la salida libre del modelo (robusto para modelos pequeños)."""
    text = text or ""
    match = _FENCE_RE.search(text)
    if match:
        sql, reasoning = match.group(1), text[: match.start()]
    else:
        start = _SQL_START_RE.search(text)
        if start:
            sql, reasoning = text[start.start():], text[: start.start()]
            sql = re.split(r"\n\s*\n", sql)[0]  # corta explicaciones posteriores
        else:
            sql, reasoning = text, ""
    sql = sql.replace("```", "").strip()
    if ";" in sql:
        sql = sql.split(";")[0].strip()
    reasoning = re.sub(r"^\s*razonamiento\s*:\s*", "", reasoning.strip(), flags=re.IGNORECASE)
    reasoning = reasoning.replace("```sql", "").replace("```", "").strip()
    return SQLCandidate(sql=sql, reasoning=reasoning, raw=text)


def build_sql_chain(llm: ChatOllama, strategy: str = "few_shot") -> Runnable:
    """Cadena secuencial: {schema, question, history} -> SQLCandidate."""
    return (
        build_sql_prompt(strategy) | llm | StrOutputParser() | RunnableLambda(parse_sql_output)
    ).with_config(run_name=f"sql_generation_{strategy}")


def build_fix_chain(llm: ChatOllama) -> Runnable:
    """Cadena secuencial: {schema, question, failed_sql, error, previous_attempts} -> SQLCandidate."""
    return (build_fix_prompt() | llm | StrOutputParser() | RunnableLambda(parse_sql_output)).with_config(
        run_name="sql_fix"
    )


# --------------------------------------------------------------------------- explicación y análisis


def _ensure_explanation(value: Any) -> ResultExplanation:
    if isinstance(value, ResultExplanation):
        return value
    if isinstance(value, dict):
        return ResultExplanation(**value)
    raise ValueError("Salida estructurada inválida")


def build_explain_chain(llm: ChatOllama) -> Runnable:
    """Explicación con salida estructurada Pydantic; si falla, cae a texto libre."""
    prompt = build_explain_prompt()
    structured = (
        prompt
        | llm.with_structured_output(ResultExplanation, method="json_schema")
        | RunnableLambda(_ensure_explanation)
    )
    fallback = (
        prompt
        | llm
        | StrOutputParser()
        | RunnableLambda(lambda text: ResultExplanation(summary=text.strip(), key_points=[]))
    )
    return structured.with_fallbacks([fallback]).with_config(run_name="explain_results")


def _parse_followups(text: str) -> list[str]:
    lines = [re.sub(r"^[\s\-\*\d\.\)]+", "", line).strip() for line in (text or "").splitlines()]
    return [line for line in lines if len(line) > 5][:3]


def build_followup_chain(llm: ChatOllama) -> Runnable:
    return (build_followup_prompt() | llm | StrOutputParser() | RunnableLambda(_parse_followups)).with_config(
        run_name="followups"
    )


def prepare_analysis_inputs(inputs: dict) -> dict:
    """Paso determinista previo al paralelo: DataFrame -> estadísticas y vista previa."""
    result: QueryResult = inputs["result"]
    df = result.to_dataframe()
    stats = summarize_dataframe(df)
    return {
        **inputs,
        "sql": inputs.get("sql") or result.sql,
        "row_count": result.row_count,
        "truncated_note": " (resultado truncado al máximo de filas permitido)" if result.truncated else "",
        "preview": dataframe_to_markdown(df, max_rows=15),
        "stats": stats,
        "stats_text": stats_to_text(stats),
    }


def build_analysis_chain(llm: ChatOllama, enable_followups: bool = False) -> Runnable:
    """Cadena paralela: {question, sql, result} -> {explanation, stats, [followups]}.

    prepare (pandas) -> RunnableParallel(explicación LLM ∥ estadísticas ∥ seguimiento LLM)
    """
    branches: dict[str, Runnable] = {
        "explanation": build_explain_chain(llm),
        "stats": RunnableLambda(lambda x: x["stats"], name="stats_passthrough"),
    }
    if enable_followups:
        branches["followups"] = build_followup_chain(llm)
    return (
        RunnableLambda(prepare_analysis_inputs, name="prepare_analysis") | RunnableParallel(**branches)
    ).with_config(run_name="parallel_analysis")


def render_answer(explanation: ResultExplanation, result: QueryResult, failed_attempts: int = 0) -> str:
    """Respuesta final en markdown."""
    parts = [explanation.summary.strip()]
    points = [p.strip() for p in explanation.key_points if p and p.strip()]
    if points:
        parts.append("\n".join(f"- {p}" for p in points))
    if explanation.caveats and explanation.caveats.strip():
        parts.append(f"_Nota: {explanation.caveats.strip()}_")
    if result.truncated:
        parts.append(f"_Se muestran solo las primeras {result.row_count} filas._")
    if failed_attempts:
        parts.append(f"_Consulta corregida automáticamente tras {failed_attempts} intento(s) fallido(s)._")
    return "\n\n".join(parts)


# --------------------------------------------------------------------------- rutas schema / general


def build_schema_chain(llm: ChatOllama) -> Runnable:
    """{schema, question, history} -> str"""
    return (build_schema_prompt() | llm | StrOutputParser()).with_config(run_name="schema_answer")


def build_general_chain(llm: ChatOllama) -> Runnable:
    """{question, history} -> str"""
    return (build_general_prompt() | llm | StrOutputParser()).with_config(run_name="general_answer")


# --------------------------------------------------------------------------- cadena secuencial completa (E3)


def build_sequential_chain(
    llm: ChatOllama,
    strategy: str = "few_shot",
    enable_followups: bool = False,
) -> Runnable:
    """Pipeline lineal sin router ni autocorrección: pregunta -> SQL -> ejecución -> explicación.

    Entrada: {"question": str, "history": list (opcional)}
    Salida: {"route", "sql", "result", "answer", "failed_attempts", "stats"}
    """
    schema_text = get_schema_text()
    sql_chain = build_sql_chain(llm, strategy)
    analysis_chain = build_analysis_chain(llm, enable_followups)

    def _execute(x: dict) -> QueryResult:
        return run_safe_query(x["candidate"].sql)

    def _analyze(x: dict) -> dict | None:
        result: QueryResult = x["result"]
        if not result.ok:
            return None
        return analysis_chain.invoke({"question": x["question"], "sql": result.sql, "result": result})

    def _format(x: dict) -> dict:
        result: QueryResult = x["result"]
        if result.ok and x["analysis"]:
            answer = render_answer(x["analysis"]["explanation"], result)
            stats = x["analysis"]["stats"]
        else:
            answer = f"No pude ejecutar la consulta generada. Error: {result.error}"
            stats = None
        return {
            "route": "sql",
            "sql": result.sql or x["candidate"].sql,
            "result": result.model_dump(),
            "answer": answer,
            "failed_attempts": 0 if result.ok else 1,
            "stats": stats,
        }

    return (
        RunnablePassthrough.assign(
            schema=lambda _: schema_text,
            history=lambda x: x.get("history", []),
        )
        | RunnablePassthrough.assign(candidate=sql_chain)
        | RunnablePassthrough.assign(result=RunnableLambda(_execute, name="safe_execute"))
        | RunnablePassthrough.assign(analysis=RunnableLambda(_analyze, name="analyze"))
        | RunnableLambda(_format, name="format_output")
    ).with_config(run_name="sequential_sql_chain")
