"""Prueba dirigida del bucle de autocorrección (nodo fix_sql).

En lugar de esperar a que el modelo se equivoque, se le pasa una consulta rota a propósito con un
error conocido de MySQL. Se repite el mismo bucle que usa el grafo: ejecutar -> si falla, fix_sql
con el error exacto -> ejecutar, hasta 3 correcciones. Después se compara el resultado con una
consulta de referencia para saber si la corrección, además de ejecutarse, responde a la pregunta.

Uso:
    python eval/test_repair.py                        # temperaturas 0.0 y 0.4
    python eval/test_repair.py --temperatures 0.0
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = Path(__file__).resolve().parent
for p in (ROOT, EVAL_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import pandas as pd  # noqa: E402

from run_experiments import exact_match  # noqa: E402
from src.chains import LLMConfig, build_fix_chain, get_llm  # noqa: E402
from src.prompts import get_schema_text  # noqa: E402
from src.tools import check_connection, run_safe_query  # noqa: E402

RESULTS_DIR = EVAL_DIR / "results"
MAX_REPAIRS = 3  # igual que max_retries del grafo

REVENUE = "ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2)"

CASES = [
    {
        "id": "fix_1054",
        "error": "1054 unknown column (falta un JOIN)",
        "question": "¿Cuáles son los ingresos por categoría de producto en pedidos completados?",
        "broken_sql": (
            f"SELECT category, {REVENUE} AS ingresos FROM orders o "
            "JOIN order_items oi ON oi.order_id = o.order_id "
            "WHERE o.status = 'completado' GROUP BY category"
        ),
        "reference_sql": (
            f"SELECT p.category, {REVENUE} AS ingresos FROM order_items oi "
            "JOIN orders o ON o.order_id = oi.order_id JOIN products p ON p.product_id = oi.product_id "
            "WHERE o.status = 'completado' GROUP BY p.category"
        ),
    },
    {
        "id": "fix_1052",
        "error": "1052 columna ambigua",
        "question": "¿Cuántos pedidos distintos tienen al menos un producto con descuento?",
        "broken_sql": (
            "SELECT COUNT(DISTINCT order_id) AS pedidos FROM orders o "
            "JOIN order_items oi ON oi.order_id = o.order_id WHERE oi.discount > 0"
        ),
        "reference_sql": (
            "SELECT COUNT(DISTINCT o.order_id) AS pedidos FROM orders o "
            "JOIN order_items oi ON oi.order_id = o.order_id WHERE oi.discount > 0"
        ),
    },
    {
        "id": "fix_1055",
        "error": "1055 ONLY_FULL_GROUP_BY",
        "question": "¿Cuántos pedidos hay por canal?",
        "broken_sql": "SELECT channel, store_id, COUNT(*) AS pedidos FROM orders GROUP BY channel",
        "reference_sql": "SELECT channel, COUNT(*) AS pedidos FROM orders GROUP BY channel",
    },
    {
        "id": "fix_1248",
        "error": "1248 subconsulta sin alias",
        "question": "¿Cuál es el promedio de pedidos por cliente?",
        "broken_sql": (
            "SELECT ROUND(AVG(n), 2) AS promedio FROM "
            "(SELECT customer_id, COUNT(*) AS n FROM orders GROUP BY customer_id)"
        ),
        "reference_sql": (
            "SELECT ROUND(AVG(n), 2) AS promedio FROM "
            "(SELECT customer_id, COUNT(*) AS n FROM orders GROUP BY customer_id) AS t"
        ),
    },
    {
        "id": "fix_1064",
        "error": "1064 sintaxis (TOP en vez de LIMIT)",
        "question": "Muestra los 5 productos más caros con su precio.",
        "broken_sql": "SELECT TOP 5 product_name, unit_price FROM products ORDER BY unit_price DESC",
        "reference_sql": "SELECT product_name, unit_price FROM products ORDER BY unit_price DESC LIMIT 5",
    },
    {
        "id": "fix_1305",
        "error": "1305 función inexistente (strftime)",
        "question": "¿Cuántos pedidos hubo en cada año?",
        "broken_sql": (
            "SELECT strftime('%Y', order_date) AS anio, COUNT(*) AS pedidos FROM orders GROUP BY anio"
        ),
        "reference_sql": (
            "SELECT YEAR(order_date) AS anio, COUNT(*) AS pedidos FROM orders GROUP BY YEAR(order_date)"
        ),
    },
    {
        "id": "fix_1111",
        "error": "1111 agregado en WHERE",
        "question": "¿Qué clientes tienen más de 10 pedidos?",
        "broken_sql": (
            "SELECT customer_id, COUNT(*) AS pedidos FROM orders WHERE COUNT(*) > 10 GROUP BY customer_id"
        ),
        "reference_sql": (
            "SELECT customer_id, COUNT(*) AS pedidos FROM orders GROUP BY customer_id HAVING COUNT(*) > 10"
        ),
    },
]


def run_case(fix_chain, schema: str, case: dict) -> dict:
    """Reproduce el bucle execute_sql -> fix_sql del grafo para una consulta rota."""
    history: list[dict] = []
    sql = case["broken_sql"]
    result = run_safe_query(sql)
    history.append({"sql": sql, "error": result.error})
    first_error = result.error or ""
    repairs = 0
    start = time.perf_counter()

    while not result.ok and repairs < MAX_REPAIRS:
        previous = history[:-1]
        previous_text = (
            "\n".join(f"- {h['sql']}  -> error: {h['error']}" for h in previous) if previous else "(ninguno)"
        )
        candidate = fix_chain.invoke(
            {
                "schema": schema,
                "question": case["question"],
                "failed_sql": sql,
                "error": result.error or "",
                "previous_attempts": previous_text,
            }
        )
        repairs += 1
        sql = candidate.sql
        result = run_safe_query(sql)
        history.append({"sql": sql, "error": result.error})

    reference = run_safe_query(case["reference_sql"])
    if not reference.ok:
        raise RuntimeError(f"La consulta de referencia de {case['id']} falla: {reference.error}")

    return {
        "case_id": case["id"],
        "error_type": case["error"],
        "first_error": first_error,
        "repaired": result.ok,
        "correct": bool(result.ok and exact_match(result, reference)),
        "repairs_used": repairs,
        "final_sql": sql,
        "final_error": result.error or "",
        "repair_latency_s": round(time.perf_counter() - start, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prueba dirigida del bucle de autocorrección")
    parser.add_argument("--temperatures", nargs="+", type=float, default=[0.0, 0.4])
    parser.add_argument("--model", default=LLMConfig().model)
    args = parser.parse_args()

    ok, message = check_connection()
    if not ok:
        sys.exit(f"Sin conexión a MySQL: {message}")

    schema = get_schema_text()
    records = []
    for temperature in args.temperatures:
        fix_chain = build_fix_chain(get_llm(LLMConfig(model=args.model, temperature=temperature)))
        for case in CASES:
            rec = {"temperature": temperature, **run_case(fix_chain, schema, case)}
            records.append(rec)
            flag = "✓" if rec["correct"] else ("~" if rec["repaired"] else "✗")
            print(f"  [T={temperature}] {flag} {rec['case_id']:<9} reparaciones={rec['repairs_used']} "
                  f"{rec['repair_latency_s']:>6.1f}s  {rec['final_error'][:70]}")

    df = pd.DataFrame(records)
    summary = (
        df.groupby("temperature")
        .agg(cases=("case_id", "count"), repaired=("repaired", "sum"), correct=("correct", "sum"),
             avg_repairs=("repairs_used", "mean"), avg_latency_s=("repair_latency_s", "mean"))
        .round(2)
        .reset_index()
    )

    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    df.to_csv(RESULTS_DIR / f"repair_details_{stamp}.csv", index=False, encoding="utf-8")
    summary.to_csv(RESULTS_DIR / f"repair_summary_{stamp}.csv", index=False, encoding="utf-8")

    print("\nResumen (repaired = se ejecuta; correct = mismo resultado que la referencia):")
    print(summary.to_string(index=False))
    print(f"\nGuardado en {RESULTS_DIR}")


if __name__ == "__main__":
    main()
