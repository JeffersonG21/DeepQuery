"""Interfaz de SafeSQL Agent.

Streamlit:  streamlit run src/app.py
CLI:        python -m src.app --cli   (o: python src/app.py --cli)
"""
from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.chains import LLMConfig  # noqa: E402
from src.graph import AgentConfig, SafeSQLAgent  # noqa: E402
from src.prompts import SQL_STRATEGIES  # noqa: E402
from src.tools import check_connection, get_table_counts  # noqa: E402

EXAMPLE_QUESTIONS = [
    "¿Cuáles son las 5 categorías con más ingresos?",
    "¿Cuántos pedidos hubo por canal en 2024?",
    "¿Qué tablas tiene la base de datos?",
    "Muestra los 10 clientes que más han gastado",
    "¿Cuál fue el ingreso mensual en 2024?",
]
ROUTE_LABELS = {"sql": "🔎 Consulta SQL", "schema": "📚 Esquema", "general": "💬 General"}
OLLAMA_HINT = (
    "¿Está Ollama en ejecución? Arráncalo con `ollama serve` y descarga el modelo con "
    "`ollama pull llama3.2:3b`."
)


def state_to_turn(state: dict) -> dict:
    """Convierte el estado final del grafo en un mensaje para la UI."""
    result = state.get("result") or {}
    route = state.get("route", "")
    return {
        "role": "assistant",
        "content": state.get("answer", ""),
        "route": route,
        "route_reason": state.get("route_reason", ""),
        "sql": state.get("sql", "") if route == "sql" else "",
        "sql_history": state.get("sql_history", []),
        "columns": result.get("columns", []) if result.get("ok") else [],
        "rows": result.get("rows", []) if result.get("ok") else [],
        "stats": state.get("stats"),
        "followups": state.get("followups", []),
    }


# =============================================================================== Streamlit


def run_streamlit() -> None:
    import streamlit as st
    from langgraph.checkpoint.memory import MemorySaver

    st.set_page_config(page_title="SafeSQL Agent", page_icon="🛡️", layout="wide")
    st.markdown(
        """
        <style>
          .block-container {max-width: 1100px; padding-top: 2rem;}
          [data-testid="stChatMessage"] {border-radius: 12px;}
          code {font-size: 0.85rem;}
        </style>
        """,
        unsafe_allow_html=True,
    )

    @st.cache_resource(show_spinner=False)
    def get_checkpointer() -> MemorySaver:
        # Compartido entre agentes: la memoria sobrevive a cambios de configuración.
        return MemorySaver()

    @st.cache_resource(show_spinner=False)
    def get_agent(model: str, temperature: float, strategy: str, max_retries: int, followups: bool) -> SafeSQLAgent:
        config = AgentConfig(
            llm=LLMConfig(model=model, temperature=temperature),
            sql_strategy=strategy,
            max_retries=max_retries,
            enable_followups=followups,
        )
        return SafeSQLAgent(config, checkpointer=get_checkpointer())

    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # ---------------------------------------------------------------- barra lateral
    with st.sidebar:
        st.header("⚙️ Configuración")
        model = st.text_input("Modelo de Ollama", value=LLMConfig().model)
        temperature = st.slider("Temperatura", 0.0, 1.0, 0.0, 0.1)
        strategy = st.selectbox("Estrategia de prompting", SQL_STRATEGIES, index=1)
        max_retries = st.slider("Reintentos de autocorrección", 0, 5, 3)
        followups = st.toggle("Sugerir preguntas de seguimiento", value=False,
                              help="Añade una llamada extra al LLM (en paralelo).")

        if st.button("🧹 Nueva conversación", use_container_width=True):
            st.session_state.thread_id = str(uuid.uuid4())
            st.session_state.messages = []
            st.rerun()

        st.divider()
        st.subheader("🗄️ Base de datos (MySQL)")
        connected, info = check_connection()
        if connected:
            st.caption(f"`{info}` · solo lectura")
            for table, count in get_table_counts().items():
                st.markdown(f"- **{table}**: {count:,} filas")
        else:
            st.error(f"Sin conexión: {info}\n\n¿Está el contenedor en marcha y ejecutaste `python data/seed_db.py`?")

        st.divider()
        st.subheader("💡 Ejemplos")
        for i, example in enumerate(EXAMPLE_QUESTIONS):
            if st.button(example, key=f"ex-{i}", use_container_width=True):
                st.session_state.pending = example
                st.rerun()

    agent = get_agent(model, temperature, strategy, max_retries, followups)

    # ---------------------------------------------------------------- encabezado
    st.title("🛡️ SafeSQL Agent")
    st.caption(
        "Pregunta en lenguaje natural sobre la tienda. El agente genera SQL de **solo lectura**, "
        "lo ejecuta en MySQL, corrige sus errores y explica los resultados. Modelo local vía Ollama."
    )

    # ---------------------------------------------------------------- historial
    for idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] != "assistant":
                continue
            if msg.get("route"):
                label = ROUTE_LABELS.get(msg["route"], msg["route"])
                st.caption(f"Ruta: {label} · {msg.get('route_reason', '')}")
            if msg.get("columns"):
                df = pd.DataFrame(msg["rows"], columns=msg["columns"])
                st.dataframe(df, use_container_width=True, hide_index=True)
            if msg.get("sql"):
                with st.expander("SQL generado"):
                    st.code(msg["sql"], language="sql")
                    history = msg.get("sql_history", [])
                    if len(history) > 1:
                        st.markdown("**Bucle de autocorrección**")
                        for h in history:
                            status = "✅ ejecutada" if h["ok"] else f"❌ {h['error']}"
                            st.markdown(f"Intento {h['attempt']}: {status}")
                            st.code(h["sql"], language="sql")
            if msg.get("stats") and msg["stats"].get("rows"):
                with st.expander("Resumen estadístico (pandas)"):
                    st.json(msg["stats"])
            for j, question in enumerate(msg.get("followups", [])):
                if st.button(f"↪ {question}", key=f"fu-{idx}-{j}"):
                    st.session_state.pending = question
                    st.rerun()

    # ---------------------------------------------------------------- entrada
    prompt = st.chat_input("Pregunta sobre ventas, clientes, productos o tiendas…")
    if not prompt and st.session_state.get("pending"):
        prompt = st.session_state.pop("pending")

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Pensando…"):
                try:
                    turn = state_to_turn(agent.ask(prompt, thread_id=st.session_state.thread_id))
                except Exception as exc:  # noqa: BLE001
                    turn = {"role": "assistant", "content": f"⚠️ Error: `{exc}`\n\n{OLLAMA_HINT}"}
        st.session_state.messages.append(turn)
        st.rerun()


# =============================================================================== CLI


def run_cli(args: argparse.Namespace) -> None:
    config = AgentConfig(
        llm=LLMConfig(model=args.model, temperature=args.temperature),
        sql_strategy=args.strategy,
        max_retries=args.max_retries,
    )
    agent = SafeSQLAgent(config)
    thread_id = str(uuid.uuid4())

    print("=" * 70)
    print(" SafeSQL Agent (CLI) — modelo:", config.llm.model)
    print(" Comandos: /nuevo (reinicia memoria), /salir")
    print("=" * 70)
    connected, info = check_connection()
    print(f" Base de datos: {info}" if connected else f"⚠️  Sin conexión a MySQL: {info}")

    while True:
        try:
            question = input("\nTú > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in {"/salir", "salir", "exit", "quit"}:
            break
        if question.lower() == "/nuevo":
            thread_id = str(uuid.uuid4())
            print("Memoria reiniciada.")
            continue

        try:
            state = agent.ask(question, thread_id=thread_id)
        except Exception as exc:  # noqa: BLE001
            print(f"⚠️  Error: {exc}\n{OLLAMA_HINT}")
            continue

        print(f"\n[ruta: {state.get('route')} · {state.get('route_reason', '')}]")
        if state.get("route") == "sql":
            for h in state.get("sql_history", []):
                mark = "OK " if h["ok"] else "ERR"
                print(f"  intento {h['attempt']} [{mark}] {h['sql']}")
                if not h["ok"]:
                    print(f"           -> {h['error']}")
            result = state.get("result") or {}
            if result.get("ok") and result.get("columns"):
                df = pd.DataFrame(result["rows"], columns=result["columns"])
                print("\n" + df.head(20).to_string(index=False))
                if len(df) > 20:
                    print(f"... ({len(df) - 20} filas más)")
        print(f"\nSafeSQL > {state.get('answer', '')}")


# =============================================================================== entrada


def main() -> None:
    parser = argparse.ArgumentParser(description="SafeSQL Agent")
    parser.add_argument("--cli", action="store_true", help="Usar la interfaz de línea de comandos")
    parser.add_argument("--model", default=LLMConfig().model)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--strategy", choices=SQL_STRATEGIES, default="few_shot")
    parser.add_argument("--max-retries", type=int, default=3)
    args, _ = parser.parse_known_args()

    if args.cli:
        run_cli(args)
    else:
        run_streamlit()


if __name__ == "__main__":
    main()
