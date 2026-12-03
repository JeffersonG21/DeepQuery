"""StateGraph del agente SafeSQL.

Flujo:
    START -> start -> router ──sql────> generate_sql -> execute_sql ──ok──────────> analyze -> END
                          │                                 │  ▲
                          │                                 │  └── fix_sql <── error (quedan reintentos)
                          │                                 └──── error (sin reintentos) -> give_up -> END
                          ├──schema──> schema_answer -> END
                          └──general─> general_answer -> END

* Estado tipado (TypedDict) con historial de mensajes acumulado (reducer add_messages).
* Memoria conversacional por hilo con un checkpointer (MemorySaver) y thread_id.
* Bucle de autocorrección: el error exacto de MySQL se devuelve al LLM hasta max_retries veces.
"""
from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, BaseMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from src.chains import (
    LLMConfig,
    build_analysis_chain,
    build_fix_chain,
    build_general_chain,
    build_router,
    build_schema_chain,
    build_sql_chain,
    get_llm,
    render_answer,
)
from src.prompts import get_schema_text
from src.tools import QueryResult, run_safe_query


class AgentState(TypedDict, total=False):
    """Estado compartido entre nodos. Solo 'messages' se acumula entre turnos."""

    messages: Annotated[list[AnyMessage], add_messages]
    question: str
    route: str
    route_reason: str
    route_source: str
    sql: str
    sql_reasoning: str
    failed_attempts: int
    error: str | None
    error_type: str | None
    sql_history: list[dict]
    result: dict | None
    stats: dict | None
    answer: str
    followups: list[str]


@dataclass
class AgentConfig:
    llm: LLMConfig = field(default_factory=LLMConfig)
    sql_strategy: str = "few_shot"  # zero_shot | few_shot | cot
    max_retries: int = 3  # número máximo de correcciones tras un fallo
    enable_followups: bool = False
    history_window: int = 6  # mensajes previos que se pasan a los prompts


class SafeSQLAgent:
    """Agente conversacional NL -> SQL de solo lectura con memoria y autocorrección."""

    def __init__(self, config: AgentConfig | None = None, checkpointer: Any | None = None):
        self.config = config or AgentConfig()
        self.llm = get_llm(self.config.llm)
        self.schema_text = get_schema_text()

        self.router = build_router(self.llm)
        self.sql_chain = build_sql_chain(self.llm, self.config.sql_strategy)
        self.fix_chain = build_fix_chain(self.llm)
        self.analysis_chain = build_analysis_chain(self.llm, self.config.enable_followups)
        self.schema_chain = build_schema_chain(self.llm)
        self.general_chain = build_general_chain(self.llm)

        self.checkpointer = checkpointer or MemorySaver()
        self.graph = self._build_graph().compile(checkpointer=self.checkpointer)

    # ------------------------------------------------------------------ construcción

    def _build_graph(self) -> StateGraph:
        builder = StateGraph(AgentState)
        builder.add_node("start", self._start)
        builder.add_node("router", self._route_node)
        builder.add_node("generate_sql", self._generate_sql)
        builder.add_node("execute_sql", self._execute_sql)
        builder.add_node("fix_sql", self._fix_sql)
        builder.add_node("analyze", self._analyze)
        builder.add_node("give_up", self._give_up)
        builder.add_node("schema_answer", self._schema_answer)
        builder.add_node("general_answer", self._general_answer)

        builder.add_edge(START, "start")
        builder.add_edge("start", "router")
        builder.add_conditional_edges(
            "router",
            self._after_router,
            {"sql": "generate_sql", "schema": "schema_answer", "general": "general_answer"},
        )
        builder.add_edge("generate_sql", "execute_sql")
        builder.add_conditional_edges(
            "execute_sql",
            self._after_execute,
            {"analyze": "analyze", "fix": "fix_sql", "give_up": "give_up"},
        )
        builder.add_edge("fix_sql", "execute_sql")
        for terminal in ("analyze", "give_up", "schema_answer", "general_answer"):
            builder.add_edge(terminal, END)
        return builder

    # ------------------------------------------------------------------ utilidades

    def _history(self, state: AgentState) -> list[BaseMessage]:
        """Últimos mensajes previos al actual; añade el SQL usado para resolver seguimientos."""
        previous = state.get("messages", [])[:-1][-self.config.history_window:]
        history: list[BaseMessage] = []
        for msg in previous:
            sql = msg.additional_kwargs.get("sql") if isinstance(msg, AIMessage) else None
            if sql:
                history.append(AIMessage(content=f"{msg.content}\n[SQL usado: {sql}]"))
            else:
                history.append(msg)
        return history

    # ------------------------------------------------------------------ nodos

    def _start(self, state: AgentState) -> dict:
        """Extrae la pregunta y reinicia los campos por turno (el checkpointer conserva el estado)."""
        question = ""
        for msg in reversed(state.get("messages", [])):
            if isinstance(msg, HumanMessage):
                question = msg.content if isinstance(msg.content, str) else str(msg.content)
                break
        return {
            "question": question.strip(),
            "route": "",
            "route_reason": "",
            "route_source": "",
            "sql": "",
            "sql_reasoning": "",
            "failed_attempts": 0,
            "error": None,
            "error_type": None,
            "sql_history": [],
            "result": None,
            "stats": None,
            "answer": "",
            "followups": [],
        }

    def _route_node(self, state: AgentState) -> dict:
        decision = self.router.invoke({"question": state["question"], "history": self._history(state)})
        return {
            "route": decision["route"],
            "route_reason": decision["reason"],
            "route_source": decision["source"],
        }

    def _generate_sql(self, state: AgentState) -> dict:
        candidate = self.sql_chain.invoke(
            {"schema": self.schema_text, "question": state["question"], "history": self._history(state)}
        )
        return {"sql": candidate.sql, "sql_reasoning": candidate.reasoning}

    def _execute_sql(self, state: AgentState) -> dict:
        result = run_safe_query(state.get("sql", ""))
        log = list(state.get("sql_history", []))
        log.append(
            {
                "attempt": len(log) + 1,
                "sql": result.sql or state.get("sql", ""),
                "ok": result.ok,
                "error": result.error,
                "error_type": result.error_type,
            }
        )
        update: dict = {"result": result.model_dump(), "sql_history": log}
        if result.ok:
            update.update(error=None, error_type=None, sql=result.sql)
        else:
            update.update(
                error=result.error,
                error_type=result.error_type,
                failed_attempts=state.get("failed_attempts", 0) + 1,
            )
        return update

    def _fix_sql(self, state: AgentState) -> dict:
        previous = state.get("sql_history", [])[:-1]
        previous_text = (
            "\n".join(f"- {h['sql']}  -> error: {h['error']}" for h in previous) if previous else "(ninguno)"
        )
        candidate = self.fix_chain.invoke(
            {
                "schema": self.schema_text,
                "question": state["question"],
                "failed_sql": state.get("sql", ""),
                "error": state.get("error", ""),
                "previous_attempts": previous_text,
            }
        )
        return {"sql": candidate.sql}

    def _analyze(self, state: AgentState) -> dict:
        result = QueryResult(**state["result"])
        output = self.analysis_chain.invoke({"question": state["question"], "sql": result.sql, "result": result})
        answer = render_answer(output["explanation"], result, state.get("failed_attempts", 0))
        return {
            "answer": answer,
            "stats": output["stats"],
            "followups": output.get("followups", []),
            "messages": [AIMessage(content=answer, additional_kwargs={"sql": result.sql})],
        }

    def _give_up(self, state: AgentState) -> dict:
        attempts = len(state.get("sql_history", []))
        answer = (
            f"No logré generar una consulta válida tras {attempts} intento(s).\n\n"
            f"Último error: `{state.get('error')}`\n\n"
            "Prueba a reformular la pregunta con más detalle (por ejemplo, indicando el periodo, "
            "la métrica o la tabla que te interesa)."
        )
        return {"answer": answer, "messages": [AIMessage(content=answer)]}

    def _schema_answer(self, state: AgentState) -> dict:
        answer = self.schema_chain.invoke(
            {"schema": self.schema_text, "question": state["question"], "history": self._history(state)}
        )
        return {"answer": answer, "messages": [AIMessage(content=answer)]}

    def _general_answer(self, state: AgentState) -> dict:
        answer = self.general_chain.invoke({"question": state["question"], "history": self._history(state)})
        return {"answer": answer, "messages": [AIMessage(content=answer)]}

    # ------------------------------------------------------------------ aristas condicionales

    @staticmethod
    def _after_router(state: AgentState) -> str:
        route = state.get("route", "general")
        return route if route in ("sql", "schema", "general") else "general"

    def _after_execute(self, state: AgentState) -> str:
        if state.get("result") and state["result"].get("ok"):
            return "analyze"
        if state.get("failed_attempts", 0) <= self.config.max_retries:
            return "fix"
        return "give_up"

    # ------------------------------------------------------------------ API pública

    def ask(self, question: str, thread_id: str = "default") -> AgentState:
        """Ejecuta un turno de conversación y devuelve el estado final."""
        config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 30}
        return self.graph.invoke({"messages": [HumanMessage(content=question)]}, config=config)

    def stream_steps(self, question: str, thread_id: str = "default") -> Iterator[tuple[str, dict, float]]:
        """Ejecuta un turno paso a paso. Produce (nodo, actualización_del_estado, segundos_del_nodo).

        Al terminar, el estado completo se obtiene con final_state(thread_id).
        """
        config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 30}
        last = time.perf_counter()
        for chunk in self.graph.stream(
            {"messages": [HumanMessage(content=question)]}, config=config, stream_mode="updates"
        ):
            now = time.perf_counter()
            for node, update in chunk.items():
                yield node, update or {}, now - last
            last = now

    def final_state(self, thread_id: str = "default") -> AgentState:
        snapshot = self.graph.get_state({"configurable": {"thread_id": thread_id}})
        return snapshot.values if snapshot else {}

    def get_messages(self, thread_id: str = "default") -> list[BaseMessage]:
        snapshot = self.graph.get_state({"configurable": {"thread_id": thread_id}})
        return list(snapshot.values.get("messages", [])) if snapshot and snapshot.values else []

    def mermaid(self) -> str:
        return self.graph.get_graph().draw_mermaid()


def build_agent(config: AgentConfig | None = None, checkpointer: Any | None = None) -> SafeSQLAgent:
    return SafeSQLAgent(config, checkpointer)


# =============================================================================== traza legible

NODE_LABELS = {
    "start": "📥 Inicio del turno",
    "router": "🧭 Router",
    "generate_sql": "✍️ Generar SQL",
    "execute_sql": "🗄️ Ejecutar en MySQL",
    "fix_sql": "🔧 Autocorrección",
    "analyze": "📊 Análisis (explicación ∥ estadísticas)",
    "give_up": "🛑 Reintentos agotados",
    "schema_answer": "📚 Respuesta sobre el esquema",
    "general_answer": "💬 Respuesta general",
}


def summarize_step(node: str, update: dict, seconds: float) -> dict:
    """Convierte la actualización de un nodo en un paso de traza serializable (para UI y CLI)."""
    step = {"node": node, "label": NODE_LABELS.get(node, node), "seconds": round(seconds, 2),
            "detail": "", "sql": ""}

    if node == "start":
        step["detail"] = f"Pregunta: «{update.get('question', '')}»"
    elif node == "router":
        step["detail"] = (
            f"Ruta **{update.get('route')}** (decidido por: {update.get('route_source')}). "
            f"{update.get('route_reason', '')}"
        )
    elif node == "generate_sql":
        step["sql"] = update.get("sql", "")
        reasoning = update.get("sql_reasoning")
        step["detail"] = f"Razonamiento del modelo: {reasoning}" if reasoning else "El LLM propuso esta consulta:"
    elif node == "execute_sql":
        last = (update.get("sql_history") or [{}])[-1]
        result = update.get("result") or {}
        if result.get("ok"):
            extra = " (truncado)" if result.get("truncated") else ""
            step["detail"] = (
                f"✅ Intento {last.get('attempt')}: {result.get('row_count')} filas{extra} "
                f"en {result.get('elapsed_ms')} ms"
            )
        else:
            step["detail"] = (
                f"❌ Intento {last.get('attempt')} falló [{last.get('error_type')}]: {last.get('error')}"
            )
    elif node == "fix_sql":
        step["sql"] = update.get("sql", "")
        step["detail"] = "El LLM recibió el error de MySQL y propuso esta corrección:"
    elif node == "analyze":
        stats = update.get("stats") or {}
        step["detail"] = (
            f"Explicación generada por el LLM y resumen pandas de {stats.get('rows', 0)} filas "
            f"({len(stats.get('numeric', {}))} columnas numéricas), en paralelo."
        )
    else:
        step["detail"] = "Respuesta generada."
    return step
