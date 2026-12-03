"""Herramientas seguras: ejecución de SQL de solo lectura en MySQL (Docker) y resumen estadístico con pandas.

Defensa en profundidad (cuatro capas independientes):
  1. Validación estática: una sola sentencia, debe empezar por SELECT/WITH, sin palabras clave
     de escritura ni comentarios ejecutables de MySQL (/*! ... */). Se analiza fuera de literales.
  2. Usuario de MySQL con permiso únicamente SELECT sobre la base del proyecto (lo crea seed_db.py).
  3. Cada consulta corre dentro de START TRANSACTION READ ONLY y se cierra con ROLLBACK.
  4. Límites: MAX_EXECUTION_TIME en el servidor, read_timeout en el cliente y máximo de filas.
  Además, PyMySQL no habilita CLIENT.MULTI_STATEMENTS, así que no se pueden encadenar sentencias.
"""
from __future__ import annotations

import json
import os
import re
import time
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Any

import pandas as pd
import pymysql
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from src.config import MySQLSettings, get_mysql_settings

MAX_ROWS = int(os.getenv("SAFESQL_MAX_ROWS", "200"))
QUERY_TIMEOUT_S = float(os.getenv("SAFESQL_QUERY_TIMEOUT", "5"))

FORBIDDEN_KEYWORDS = (
    "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE", "TRUNCATE", "RENAME", "GRANT", "REVOKE",
    "LOCK", "UNLOCK", "CALL", "HANDLER", "LOAD", "LOAD_FILE", "DO", "SET", "INTO", "OUTFILE", "DUMPFILE",
    "PREPARE", "EXECUTE", "DEALLOCATE", "BEGIN", "COMMIT", "ROLLBACK", "SAVEPOINT", "START",
    "FLUSH", "RESET", "KILL", "SHUTDOWN", "SLEEP", "BENCHMARK", "GET_LOCK", "RELEASE_LOCK",
)
ALLOWED_FIRST_KEYWORDS = ("SELECT", "WITH")

# Códigos de error de MySQL
_TIMEOUT_CODES = {3024}
_PERMISSION_CODES = {1044, 1142, 1143, 1227, 1290, 1792}
_AUTH_CODES = {1045, 1698}
_CONNECTION_CODES = {2002, 2003, 2005, 2006, 2013, 2055}

_FENCE_RE = re.compile(r"```(?:sql|mysql)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)


class SQLValidationError(ValueError):
    """La consulta no supera la validación de solo lectura."""


class QueryResult(BaseModel):
    """Resultado normalizado de una ejecución (exitosa o fallida)."""

    ok: bool
    sql: str
    columns: list[str] = Field(default_factory=list)
    rows: list[list[Any]] = Field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    error: str | None = None
    error_type: str | None = None  # validation | syntax | timeout | connection
    elapsed_ms: float = 0.0

    def to_dataframe(self) -> pd.DataFrame:
        if not self.columns:
            return pd.DataFrame()
        return pd.DataFrame(self.rows, columns=dedupe_columns(self.columns))


# =============================================================================== utilidades


def dedupe_columns(columns: list[str]) -> list[str]:
    """Hace únicos los nombres de columna (p. ej. dos 'city' -> 'city', 'city_2')."""
    seen: dict[str, int] = {}
    out = []
    for col in columns:
        name = str(col)
        if name in seen:
            seen[name] += 1
            out.append(f"{name}_{seen[name]}")
        else:
            seen[name] = 1
            out.append(name)
    return out


def clean_sql(raw: str) -> str:
    """Extrae el SQL de bloques markdown y elimina prefijos y ';' finales."""
    if not raw:
        return ""
    text = raw.strip()
    match = _FENCE_RE.search(text)
    if match:
        text = match.group(1)
    text = text.replace("```", "")
    text = re.sub(r"^\s*(sql|mysql)\s*:\s*", "", text, flags=re.IGNORECASE).strip()
    while text.endswith(";"):
        text = text[:-1].rstrip()
    return text


def _mask_literals_and_comments(sql: str) -> str:
    """Sustituye literales por '' y elimina comentarios (sintaxis MySQL) para analizar palabras clave.

    Rechaza comentarios ejecutables /*! ... */ y hints /*+ ... */, porque MySQL sí los ejecuta.
    """
    out: list[str] = []
    i, n = 0, len(sql)
    while i < n:
        ch = sql[i]
        if ch in ("'", '"'):
            quote, j = ch, i + 1
            while j < n:
                if sql[j] == "\\":
                    j += 2
                    continue
                if sql[j] == quote:
                    if j + 1 < n and sql[j + 1] == quote:
                        j += 2
                        continue
                    break
                j += 1
            out.append("''")
            i = j + 1
        elif ch == "`":
            j = sql.find("`", i + 1)
            j = n - 1 if j == -1 else j
            out.append(sql[i:j + 1])
            i = j + 1
        elif sql.startswith("/*", i):
            if sql.startswith("/*!", i) or sql.startswith("/*+", i):
                raise SQLValidationError("No se permiten comentarios ejecutables de MySQL (/*! */ o /*+ */).")
            j = sql.find("*/", i + 2)
            i = n if j == -1 else j + 2
            out.append(" ")
        elif ch == "#" or (sql.startswith("--", i) and (i + 2 >= n or sql[i + 2].isspace())):
            j = sql.find("\n", i)
            i = n if j == -1 else j
            out.append(" ")
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def validate_sql(sql: str) -> str:
    """Devuelve el SQL limpio si es una única consulta de lectura; si no, lanza SQLValidationError."""
    cleaned = clean_sql(sql)
    if not cleaned:
        raise SQLValidationError("La consulta está vacía.")

    scan = _mask_literals_and_comments(cleaned).strip()
    if ";" in scan:
        raise SQLValidationError("Solo se permite una sentencia SQL por consulta.")

    first = re.match(r"\s*\(*\s*([A-Za-z_]+)", scan)
    if not first or first.group(1).upper() not in ALLOWED_FIRST_KEYWORDS:
        raise SQLValidationError("Solo se permiten consultas de lectura que empiecen por SELECT o WITH.")

    upper = scan.upper()
    for keyword in FORBIDDEN_KEYWORDS:
        if re.search(rf"\b{keyword}\b", upper):
            raise SQLValidationError(f"Palabra clave no permitida en modo solo lectura: {keyword}.")
    return cleaned


def _to_jsonable(value: Any) -> Any:
    """Convierte tipos de PyMySQL (Decimal, date...) a tipos serializables."""
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, timedelta):
        return str(value)
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", errors="replace")
    return value


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 2)


def connect_read_only(settings: MySQLSettings | None = None, timeout_s: float = QUERY_TIMEOUT_S):
    """Conexión con el usuario de solo lectura a la base del proyecto."""
    s = settings or get_mysql_settings()
    return pymysql.connect(
        host=s.host,
        port=s.port,
        user=s.ro_user,
        password=s.ro_password,
        database=s.database,
        charset="utf8mb4",
        autocommit=False,
        connect_timeout=5,
        read_timeout=int(timeout_s) + 5,
        write_timeout=10,
    )


def _classify_error(exc: pymysql.MySQLError, timeout_s: float) -> tuple[str, str]:
    code = exc.args[0] if exc.args and isinstance(exc.args[0], int) else None
    message = str(exc.args[1]) if len(exc.args) > 1 else str(exc)
    if code in _TIMEOUT_CODES:
        return "timeout", f"La consulta superó el límite de {timeout_s:g} s y fue cancelada."
    if code in _PERMISSION_CODES:
        return "validation", f"Operación no permitida (solo lectura): {message}"
    if code in _AUTH_CODES:
        return "connection", f"Acceso denegado: revisa MYSQL_RO_USER y MYSQL_RO_PASSWORD en .env ({message})"
    if code in _CONNECTION_CODES or (code is not None and code >= 2000):
        return "connection", f"No se pudo conectar con MySQL: {message}"
    return "syntax", f"Error MySQL {code}: {message}" if code else message


# =============================================================================== ejecución


def run_safe_query(
    sql: str,
    max_rows: int = MAX_ROWS,
    timeout_s: float = QUERY_TIMEOUT_S,
    settings: MySQLSettings | None = None,
) -> QueryResult:
    """Valida y ejecuta una consulta de solo lectura. Nunca lanza excepciones: devuelve QueryResult."""
    start = time.perf_counter()
    raw = sql or ""

    try:
        cleaned = validate_sql(raw)
    except SQLValidationError as exc:
        return QueryResult(ok=False, sql=clean_sql(raw), error=str(exc), error_type="validation",
                           elapsed_ms=_elapsed_ms(start))

    try:
        conn = connect_read_only(settings, timeout_s)
    except pymysql.MySQLError as exc:
        error_type, message = _classify_error(exc, timeout_s)
        return QueryResult(ok=False, sql=cleaned, error=message, error_type=error_type,
                           elapsed_ms=_elapsed_ms(start))

    try:
        with conn.cursor() as cur:
            cur.execute(f"SET SESSION MAX_EXECUTION_TIME = {int(timeout_s * 1000)}")
            cur.execute("START TRANSACTION READ ONLY")
            cur.execute(cleaned)  # sin parámetros: PyMySQL no interpreta los '%' de DATE_FORMAT
            columns = [d[0] for d in (cur.description or [])]
            fetched = cur.fetchmany(max_rows + 1)
        conn.rollback()
        truncated = len(fetched) > max_rows
        rows = [[_to_jsonable(v) for v in row] for row in fetched[:max_rows]]
        return QueryResult(ok=True, sql=cleaned, columns=columns, rows=rows, row_count=len(rows),
                           truncated=truncated, elapsed_ms=_elapsed_ms(start))
    except pymysql.MySQLError as exc:
        error_type, message = _classify_error(exc, timeout_s)
        return QueryResult(ok=False, sql=cleaned, error=message, error_type=error_type,
                           elapsed_ms=_elapsed_ms(start))
    finally:
        try:
            conn.close()
        except pymysql.MySQLError:
            pass


def check_connection() -> tuple[bool, str]:
    """Comprueba que el usuario de solo lectura puede conectarse."""
    s = get_mysql_settings()
    result = run_safe_query("SELECT 1")
    if result.ok:
        return True, f"{s.ro_user}@{s.host}:{s.port}/{s.database}"
    return False, result.error or "Error desconocido"


def get_table_counts() -> dict[str, int]:
    """Número de filas por tabla de la base del proyecto (útil para la barra lateral)."""
    tables = run_safe_query(
        "SELECT table_name FROM information_schema.tables "
        "WHERE table_schema = DATABASE() AND table_type = 'BASE TABLE' ORDER BY table_name"
    )
    if not tables.ok:
        return {}
    counts: dict[str, int] = {}
    for (name,) in tables.rows:
        if re.fullmatch(r"\w+", str(name)):
            res = run_safe_query(f"SELECT COUNT(*) FROM `{name}`")
            counts[str(name)] = int(res.rows[0][0]) if res.ok else -1
    return counts


# =============================================================================== estadísticas


def _round(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    return round(float(value), 2)


def summarize_dataframe(df: pd.DataFrame, max_categories: int = 5) -> dict:
    """Resumen estadístico JSON-serializable: métricas numéricas y valores más frecuentes."""
    summary: dict[str, Any] = {
        "rows": int(len(df)),
        "columns": [str(c) for c in df.columns],
        "numeric": {},
        "categorical": {},
    }
    if df.empty:
        return summary

    df = df.copy()
    df.columns = dedupe_columns(list(df.columns))
    for col in df.columns:
        series = df[col]
        non_null = int(series.notna().sum())
        numeric = pd.to_numeric(series, errors="coerce")
        if non_null > 0 and int(numeric.notna().sum()) == non_null:
            count = int(numeric.count())
            summary["numeric"][col] = {
                "count": count,
                "sum": _round(numeric.sum()),
                "mean": _round(numeric.mean()),
                "median": _round(numeric.median()),
                "std": _round(numeric.std()) if count > 1 else 0.0,
                "min": _round(numeric.min()),
                "max": _round(numeric.max()),
            }
        else:
            counts = series.astype(str).value_counts().head(max_categories)
            summary["categorical"][col] = {
                "unique": int(series.nunique()),
                "top": {str(k): int(v) for k, v in counts.items()},
            }
    return summary


def stats_to_text(stats: dict) -> str:
    """Convierte el resumen estadístico en texto compacto para el prompt."""
    if not stats or stats.get("rows", 0) == 0:
        return "Sin filas."
    lines = [f"Filas: {stats['rows']}. Columnas: {', '.join(stats['columns'])}."]
    for col, s in stats.get("numeric", {}).items():
        lines.append(
            f"- {col}: suma={s['sum']}, media={s['mean']}, mediana={s['median']}, "
            f"mín={s['min']}, máx={s['max']}"
        )
    for col, s in stats.get("categorical", {}).items():
        top = ", ".join(f"{k} ({v})" for k, v in s["top"].items())
        lines.append(f"- {col}: {s['unique']} valores distintos; más frecuentes: {top}")
    return "\n".join(lines)


def dataframe_to_markdown(df: pd.DataFrame, max_rows: int = 15) -> str:
    """Tabla markdown sin dependencias externas (evita requerir 'tabulate')."""
    if df.empty:
        return "(sin filas)"

    def fmt(value: Any) -> str:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return "NULL"
        if isinstance(value, float):
            return f"{value:,.2f}"
        return str(value).replace("|", "/")

    head = df.head(max_rows)
    header = "| " + " | ".join(map(str, head.columns)) + " |"
    sep = "| " + " | ".join("---" for _ in head.columns) + " |"
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in head.itertuples(index=False)]
    extra = [f"... ({len(df) - max_rows} filas más)"] if len(df) > max_rows else []
    return "\n".join([header, sep, *body, *extra])


# =============================================================================== herramientas LangChain


@tool
def sql_query_tool(query: str) -> str:
    """Ejecuta UNA consulta SQL de solo lectura (SELECT o WITH, dialecto MySQL 8) sobre la base de la
    tienda y devuelve un JSON con columnas, filas (máx. 50) o el error de MySQL."""
    result = run_safe_query(query)
    payload = result.model_dump()
    payload["rows"] = payload["rows"][:50]
    return json.dumps(payload, ensure_ascii=False, default=str)


@tool
def stats_summary_tool(query: str) -> str:
    """Ejecuta una consulta SQL de solo lectura y devuelve un resumen estadístico (pandas) del resultado:
    suma, media, mediana, mínimo y máximo de columnas numéricas y valores frecuentes de las de texto."""
    result = run_safe_query(query)
    if not result.ok:
        return json.dumps({"ok": False, "error": result.error}, ensure_ascii=False)
    stats = summarize_dataframe(result.to_dataframe())
    return json.dumps({"ok": True, "stats": stats}, ensure_ascii=False, default=str)


SAFE_TOOLS = [sql_query_tool, stats_summary_tool]
