"""Experimentos de evaluación de SafeSQL Agent.

    E1 - Parámetros del modelo: temperatura, top_p y tamaño de contexto (grafo completo, 15 casos).
    E2 - Estrategia de prompting: zero-shot vs few-shot vs few-shot + CoT
         (solo casos SQL y SIN autocorrección, para aislar el efecto del prompt).
    E3 - Arquitectura: cadena secuencial LCEL (sin router ni autocorrección) vs grafo LangGraph.

Uso:
    python eval/run_experiments.py                       # E1, E2 y E3
    python eval/run_experiments.py --experiments E2 E3
    python eval/run_experiments.py --per-route 2 --repeats 2

Métricas:
    route_acc       exactitud del router (la cadena no tiene router: siempre "sql")
    exec_success    % de casos SQL cuya consulta final se ejecutó sin error
    exact_match     % de casos SQL con el mismo conjunto de filas que la consulta de referencia
    relaxed_match   % de casos SQL donde todas las columnas de referencia aparecen en el resultado
    self_corrected  casos SQL que fallaron al principio y se recuperaron con la autocorrección
    keyword_acc     % de casos schema/general cuya respuesta contiene alguna palabra clave esperada
    unwanted_sql    casos schema/general en los que se ejecutó SQL innecesariamente
    avg_latency_s   latencia media por caso
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.chains import LLMConfig, build_sequential_chain, get_llm  # noqa: E402
from src.graph import AgentConfig, SafeSQLAgent  # noqa: E402
from src.tools import QueryResult, check_connection, run_safe_query  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent
CASES_PATH = EVAL_DIR / "test_cases.json"
RESULTS_DIR = EVAL_DIR / "results"

E1_VARIANTS: dict[str, dict[str, Any]] = {
    "temp_0.0": {"temperature": 0.0},
    "temp_0.4": {"temperature": 0.4},
    "temp_0.8": {"temperature": 0.8},
    "temp_0.0_top_p_0.5": {"temperature": 0.0, "top_p": 0.5},
    "temp_0.0_ctx_2048": {"temperature": 0.0, "num_ctx": 2048},
}
E2_STRATEGIES = ["zero_shot", "few_shot", "cot"]


# =============================================================================== comparación de resultados


def _norm(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, (int, float)):
        return f"{round(float(value), 2):.2f}"
    text = str(value).strip().lower()
    try:
        return f"{round(float(text), 2):.2f}"
    except ValueError:
        return text


def exact_match(pred: QueryResult, ref: QueryResult) -> bool:
    """Mismo multiconjunto de filas (ignora orden de filas, orden y nombre de columnas)."""
    if not (pred.ok and ref.ok):
        return False
    norm_pred = Counter(tuple(sorted(_norm(v) for v in row)) for row in pred.rows)
    norm_ref = Counter(tuple(sorted(_norm(v) for v in row)) for row in ref.rows)
    return norm_pred == norm_ref


def relaxed_match(pred: QueryResult, ref: QueryResult) -> bool:
    """Cada columna de la referencia existe (mismos valores) en alguna columna del resultado."""
    if not (pred.ok and ref.ok) or len(pred.rows) != len(ref.rows):
        return False
    if not ref.rows:
        return True
    pred_cols = [sorted(_norm(r[j]) for r in pred.rows) for j in range(len(pred.columns))]
    for j in range(len(ref.columns)):
        ref_col = sorted(_norm(r[j]) for r in ref.rows)
        if ref_col not in pred_cols:
            return False
    return True


def keyword_hit(answer: str, keywords: list[str]) -> bool | None:
    if not keywords:
        return None
    lowered = (answer or "").lower()
    return any(k.lower() in lowered for k in keywords)


# =============================================================================== evaluación por caso


class Evaluator:
    def __init__(self, cases: list[dict]):
        self.cases = cases
        self._ref_cache: dict[str, QueryResult] = {}

    def reference(self, case: dict) -> QueryResult | None:
        if not case.get("reference_sql"):
            return None
        if case["id"] not in self._ref_cache:
            ref = run_safe_query(case["reference_sql"], max_rows=1000)
            if not ref.ok:
                print(f"  [aviso] la SQL de referencia de {case['id']} falla: {ref.error}")
            self._ref_cache[case["id"]] = ref
        return self._ref_cache[case["id"]]

    def _record(self, experiment: str, variant: str, case: dict, output: dict, latency: float,
                error: str | None = None) -> dict:
        expected = case["expected_route"]
        route = output.get("route", "")
        result = QueryResult(**output["result"]) if output.get("result") else None
        ref = self.reference(case)
        is_sql = expected == "sql"
        sql_ran = bool(result and result.ok)
        failed = int(output.get("failed_attempts", 0) or 0)
        return {
            "experiment": experiment,
            "variant": variant,
            "case_id": case["id"],
            "expected_route": expected,
            "predicted_route": route,
            "route_ok": route == expected,
            "sql": output.get("sql", ""),
            "exec_ok": sql_ran if is_sql else None,
            "exact_match": exact_match(result, ref) if (is_sql and result and ref) else (False if is_sql else None),
            "relaxed_match": relaxed_match(result, ref) if (is_sql and result and ref) else (False if is_sql else None),
            "failed_attempts": failed,
            "self_corrected": bool(is_sql and sql_ran and failed > 0),
            "answer_ok": None if is_sql else keyword_hit(output.get("answer", ""), case.get("expected_keywords", [])),
            "unwanted_sql": (not is_sql) and sql_ran,
            "latency_s": round(latency, 2),
            "error": error,
            "answer": (output.get("answer") or "")[:500],
        }

    def run_graph(self, agent: SafeSQLAgent, experiment: str, variant: str, case: dict) -> dict:
        start = time.perf_counter()
        try:
            state = agent.ask(case["question"], thread_id=f"eval-{uuid.uuid4()}")
            output = {
                "route": state.get("route", ""),
                "sql": state.get("sql", ""),
                "result": state.get("result"),
                "answer": state.get("answer", ""),
                "failed_attempts": state.get("failed_attempts", 0),
            }
            return self._record(experiment, variant, case, output, time.perf_counter() - start)
        except Exception as exc:  # noqa: BLE001
            return self._record(experiment, variant, case, {}, time.perf_counter() - start, repr(exc))

    def run_chain(self, chain: Any, experiment: str, variant: str, case: dict) -> dict:
        start = time.perf_counter()
        try:
            output = chain.invoke({"question": case["question"], "history": []})
            return self._record(experiment, variant, case, output, time.perf_counter() - start)
        except Exception as exc:  # noqa: BLE001
            return self._record(experiment, variant, case, {"route": "sql"}, time.perf_counter() - start, repr(exc))


# =============================================================================== experimentos


def _progress(experiment: str, variant: str, rec: dict) -> None:
    flag = "✓" if (rec["exact_match"] or rec["answer_ok"]) else "·"
    print(f"  [{experiment}/{variant}] {rec['case_id']:<11} ruta={rec['predicted_route'] or '-':<8} "
          f"{flag} {rec['latency_s']:>6.1f}s" + (f"  ERROR {rec['error'][:60]}" if rec["error"] else ""))


def experiment_e1(ev: Evaluator, base: LLMConfig, repeats: int) -> list[dict]:
    records = []
    for variant, params in E1_VARIANTS.items():
        agent = SafeSQLAgent(AgentConfig(llm=base.model_copy(update=params)))
        for _ in range(repeats):
            for case in ev.cases:
                rec = ev.run_graph(agent, "E1", variant, case)
                _progress("E1", variant, rec)
                records.append(rec)
    return records


def experiment_e2(ev: Evaluator, base: LLMConfig, repeats: int) -> list[dict]:
    records = []
    sql_cases = [c for c in ev.cases if c["expected_route"] == "sql"]
    for strategy in E2_STRATEGIES:
        agent = SafeSQLAgent(AgentConfig(llm=base, sql_strategy=strategy, max_retries=0))
        for _ in range(repeats):
            for case in sql_cases:
                rec = ev.run_graph(agent, "E2", strategy, case)
                _progress("E2", strategy, rec)
                records.append(rec)
    return records


def experiment_e3(ev: Evaluator, base: LLMConfig, repeats: int) -> list[dict]:
    records = []
    chain = build_sequential_chain(get_llm(base), strategy="few_shot")
    agent = SafeSQLAgent(AgentConfig(llm=base, sql_strategy="few_shot", max_retries=3))
    for _ in range(repeats):
        for case in ev.cases:
            rec = ev.run_chain(chain, "E3", "chain_lcel", case)
            _progress("E3", "chain_lcel", rec)
            records.append(rec)
            rec = ev.run_graph(agent, "E3", "graph_langgraph", case)
            _progress("E3", "graph_langgraph", rec)
            records.append(rec)
    return records


# =============================================================================== resumen


def _mean(series: pd.Series) -> float:
    clean = series.dropna()
    return round(float(clean.astype(float).mean()), 3) if len(clean) else float("nan")


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (experiment, variant), group in df.groupby(["experiment", "variant"], sort=False):
        sql = group[group["expected_route"] == "sql"]
        other = group[group["expected_route"] != "sql"]
        rows.append({
            "experiment": experiment,
            "variant": variant,
            "n": len(group),
            "route_acc": _mean(group["route_ok"]),
            "exec_success": _mean(sql["exec_ok"]) if len(sql) else float("nan"),
            "exact_match": _mean(sql["exact_match"]) if len(sql) else float("nan"),
            "relaxed_match": _mean(sql["relaxed_match"]) if len(sql) else float("nan"),
            "avg_failed_attempts": round(float(sql["failed_attempts"].mean()), 2) if len(sql) else float("nan"),
            "self_corrected": int(sql["self_corrected"].sum()) if len(sql) else 0,
            "keyword_acc": _mean(other["answer_ok"]) if len(other) else float("nan"),
            "unwanted_sql": int(other["unwanted_sql"].sum()) if len(other) else 0,
            "errors": int(group["error"].notna().sum()),
            "avg_latency_s": round(float(group["latency_s"].mean()), 2),
        })
    return pd.DataFrame(rows)


def preflight(base: LLMConfig) -> bool:
    connected, info = check_connection()
    if not connected:
        print(f"No hay conexión con MySQL: {info}")
        print("Comprueba que el contenedor está en marcha, el archivo .env y ejecuta: python data/seed_db.py")
        return False
    try:
        get_llm(base, num_predict=5).invoke("Responde solo: ok")
    except Exception as exc:  # noqa: BLE001
        print(f"No se pudo contactar con Ollama ({base.base_url}, modelo {base.model}): {exc}")
        print("Arranca Ollama con 'ollama serve' y descarga el modelo con 'ollama pull llama3.2:3b'.")
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Experimentos E1/E2/E3 de SafeSQL Agent")
    parser.add_argument("--experiments", nargs="+", default=["E1", "E2", "E3"], choices=["E1", "E2", "E3"])
    parser.add_argument("--per-route", type=int, default=5, help="Casos por ruta (máx. 5)")
    parser.add_argument("--repeats", type=int, default=1, help="Repeticiones por variante")
    parser.add_argument("--model", default=LLMConfig().model)
    args = parser.parse_args()

    base = LLMConfig(model=args.model)
    if not preflight(base):
        sys.exit(1)

    with open(CASES_PATH, encoding="utf-8") as fh:
        all_cases = json.load(fh)
    per_route: dict[str, int] = {}
    cases = []
    for case in all_cases:
        route = case["expected_route"]
        if per_route.get(route, 0) < args.per_route:
            cases.append(case)
            per_route[route] = per_route.get(route, 0) + 1
    print(f"Casos: {len(cases)} ({per_route}) · modelo: {base.model} · repeticiones: {args.repeats}")

    evaluator = Evaluator(cases)
    runners = {"E1": experiment_e1, "E2": experiment_e2, "E3": experiment_e3}
    records: list[dict] = []
    for name in args.experiments:
        print(f"\n=== Experimento {name} ===")
        records.extend(runners[name](evaluator, base, args.repeats))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    details = pd.DataFrame(records)
    summary = summarize(details)

    details_path = RESULTS_DIR / f"details_{stamp}.csv"
    summary_path = RESULTS_DIR / f"summary_{stamp}.csv"
    report_path = RESULTS_DIR / f"report_{stamp}.md"
    details.to_csv(details_path, index=False, encoding="utf-8")
    summary.to_csv(summary_path, index=False, encoding="utf-8")

    with pd.option_context("display.width", 200, "display.max_columns", 50):
        summary_text = summary.to_string(index=False)
    report_path.write_text(
        f"# Resultados SafeSQL Agent ({stamp})\n\n"
        f"- Modelo: `{base.model}`\n- Casos: {len(cases)}\n- Repeticiones: {args.repeats}\n\n"
        f"```\n{summary_text}\n```\n",
        encoding="utf-8",
    )

    print("\n=== Resumen ===")
    print(summary_text)
    print(f"\nDetalle: {details_path}\nResumen: {summary_path}\nInforme: {report_path}")


if __name__ == "__main__":
    main()
