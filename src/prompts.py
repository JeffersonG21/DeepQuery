"""ChatPromptTemplates del agente: roles, variables, historial y ejemplos few-shot.

Nota: las plantillas usan formato f-string de LangChain; por eso los textos fijos no contienen
llaves literales. El esquema y los ejemplos se inyectan como variables.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from langchain_core.prompts import (
    ChatPromptTemplate,
    FewShotChatMessagePromptTemplate,
    MessagesPlaceholder,
)

SCHEMA_INFO_PATH = Path(__file__).resolve().parents[1] / "data" / "schema_info.json"
SQL_STRATEGIES = ("zero_shot", "few_shot", "cot")


# --------------------------------------------------------------------------- esquema


@lru_cache(maxsize=4)
def load_schema_info(path: str | None = None) -> dict:
    with open(path or SCHEMA_INFO_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def format_schema(info: dict | None = None) -> str:
    """Esquema compacto en texto, pensado para modelos pequeños con contexto limitado."""
    info = info or load_schema_info()
    lines: list[str] = [f"Motor: {info.get('dialect', 'MySQL 8')}. {info.get('description', '')}", ""]
    for table, meta in info["tables"].items():
        lines.append(f"Tabla {table}: {meta['description']}")
        for col in meta["columns"]:
            key = f" [{col['key']}]" if col.get("key") else ""
            values = ""
            if col.get("values"):
                values = " Valores: " + ", ".join(f"'{v}'" for v in col["values"]) + "."
            lines.append(f"  - {col['name']} {col['type']}{key}: {col['description']}.{values}")
        lines.append("")
    lines.append("Relaciones:")
    lines.extend(f"  - {rel}" for rel in info.get("relationships", []))
    lines.append("")
    lines.append("Reglas de negocio:")
    lines.extend(f"  - {rule}" for rule in info.get("business_rules", []))
    return "\n".join(lines)


@lru_cache(maxsize=1)
def get_schema_text() -> str:
    return format_schema()


def get_table_names() -> list[str]:
    return list(load_schema_info()["tables"].keys())


def format_router_examples() -> str:
    examples = load_schema_info().get("router_examples", [])
    return "\n".join(f'- "{ex["question"]}" -> {ex["route"]}' for ex in examples)


# --------------------------------------------------------------------------- router

ROUTER_SYSTEM = """Eres el enrutador de un asistente de datos de una tienda minorista.
Clasifica el ÚLTIMO mensaje del usuario en UNA de estas rutas:

- "sql": pide datos concretos que requieren consultar la base (conteos, totales, rankings, listados,
  promedios, tendencias, comparaciones), incluidas preguntas de seguimiento sobre resultados anteriores.
- "schema": pregunta por la ESTRUCTURA de la base de datos: qué tablas o columnas hay, qué significa
  un campo, tipos de datos, relaciones entre tablas o valores permitidos de un campo.
- "general": saludos, agradecimientos, preguntas sobre el asistente, temas ajenos a la tienda, o
  peticiones de modificar, borrar, insertar o crear datos (no está permitido).

Tablas disponibles: {table_names}

Ejemplos:
{router_examples}

Responde en JSON con los campos "route" (sql, schema o general) y "reason" (motivo breve en español)."""


def build_router_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            ("system", ROUTER_SYSTEM),
            MessagesPlaceholder("history", optional=True),
            ("human", "{question}"),
        ]
    ).partial(table_names=", ".join(get_table_names()), router_examples=format_router_examples())


# --------------------------------------------------------------------------- generación SQL

SQL_SYSTEM_BASE = """Eres un experto en MySQL 8 que traduce preguntas en español a UNA consulta SQL de solo lectura.

Esquema de la base de datos:
{schema}

Reglas obligatorias:
1. Genera exactamente una sentencia SELECT (o WITH ... SELECT). Nunca INSERT, UPDATE, DELETE, DROP,
   ALTER, CREATE, SET, CALL ni SELECT ... INTO.
2. Usa solo tablas y columnas que existan en el esquema. Califica columnas con alias de tabla en los JOIN.
3. Sintaxis MySQL 8: las fechas son DATE; usa YEAR(col) para años, MONTH(col) para meses y
   DATE_FORMAT(col, '%Y-%m') para año-mes. Concatena con CONCAT(). No uses strftime(), TOP ni ILIKE.
   Los datos terminan en 2024: para 'último mes', 'este año' o 'reciente' usa como referencia
   (SELECT MAX(order_date) FROM orders). Nunca uses CURDATE(), NOW() ni CURRENT_DATE.
4. Toda columna no agregada del SELECT debe ir en GROUP BY (modo ONLY_FULL_GROUP_BY).
   Toda subconsulta en FROM necesita alias (AS t).
5. Ingresos o ventas = SUM(oi.quantity * oi.unit_price * (1 - oi.discount)) solo con pedidos
   status = 'completado', salvo que se pida otra cosa.
6. Usa alias claros en español y ROUND(valor, 2) para importes.
7. Para rankings o listados incluye ORDER BY y LIMIT (máximo 50 filas si no se indica).
8. Si la pregunta depende de la conversación previa, usa el historial para completarla."""

SQL_OUTPUT_DIRECT = "\nResponde ÚNICAMENTE con la consulta dentro de un bloque ```sql ... ```, sin explicaciones."

SQL_OUTPUT_COT = (
    "\nPrimero escribe una línea que empiece por 'Razonamiento:' con 1 a 3 frases sobre qué tablas, "
    "uniones, filtros y agregaciones necesitas. Después escribe la consulta en un bloque ```sql ... ```."
)


def _few_shot_examples(strategy: str) -> list[dict]:
    examples = []
    for ex in load_schema_info().get("few_shot_examples", []):
        sql_block = f"```sql\n{ex['sql']}\n```"
        if strategy == "cot":
            answer = f"Razonamiento: {ex['reasoning']}\n{sql_block}"
        else:
            answer = sql_block
        examples.append({"question": ex["question"], "answer": answer})
    return examples


def build_few_shot_block(strategy: str = "few_shot") -> FewShotChatMessagePromptTemplate:
    example_prompt = ChatPromptTemplate.from_messages([("human", "{question}"), ("ai", "{answer}")])
    return FewShotChatMessagePromptTemplate(
        examples=_few_shot_examples(strategy),
        example_prompt=example_prompt,
    )


def build_sql_prompt(strategy: str = "few_shot") -> ChatPromptTemplate:
    """Prompt de generación SQL. Variables: schema, question, history (opcional).

    - zero_shot: solo instrucciones + esquema.
    - few_shot:  instrucciones + esquema + 9 ejemplos pregunta -> SQL.
    - cot:       few-shot con razonamiento breve antes del SQL (chain-of-thought).
    """
    if strategy not in SQL_STRATEGIES:
        raise ValueError(f"Estrategia desconocida: {strategy}. Usa una de {SQL_STRATEGIES}")

    system = SQL_SYSTEM_BASE + (SQL_OUTPUT_COT if strategy == "cot" else SQL_OUTPUT_DIRECT)
    messages: list = [("system", system)]
    if strategy in ("few_shot", "cot"):
        messages.append(build_few_shot_block(strategy))
    messages.append(MessagesPlaceholder("history", optional=True))
    messages.append(("human", "{question}"))
    return ChatPromptTemplate.from_messages(messages)


# --------------------------------------------------------------------------- autocorrección

FIX_SYSTEM = """Eres un depurador de consultas MySQL 8. Recibes una consulta que falló y el error exacto de MySQL.
Tu tarea es devolver una versión corregida que se ejecute sin errores y responda a la pregunta.

Esquema de la base de datos:
{schema}

Errores frecuentes de MySQL y cómo corregirlos:
- 1054 "Unknown column" o 1146 "Table doesn't exist": revisa los nombres exactos en el esquema y los alias.
- 1052 "Column is ambiguous": califica la columna con el alias de su tabla.
- 1305 "FUNCTION does not exist": MySQL no tiene strftime(); usa YEAR(), MONTH() o DATE_FORMAT(col, '%Y-%m').
- 1064 "You have an error in your SQL syntax": revisa comas, paréntesis, comillas simples para textos y el
  orden SELECT, FROM, JOIN, WHERE, GROUP BY, HAVING, ORDER BY, LIMIT. No uses TOP.
- 1055 "ONLY_FULL_GROUP_BY": añade al GROUP BY todas las columnas no agregadas del SELECT.
- 1111 "Invalid use of group function": mueve la condición sobre agregados de WHERE a HAVING.
- 1248 "Every derived table must have its own alias": añade AS t a la subconsulta del FROM.
- Error de validación de solo lectura: reescribe la consulta como un único SELECT sin modificar datos.

Responde ÚNICAMENTE con la consulta corregida dentro de un bloque ```sql ... ```."""

FIX_HUMAN = """Pregunta del usuario: {question}

Consulta que falló:
```sql
{failed_sql}
```

Error de MySQL: {error}

Intentos anteriores fallidos (no los repitas):
{previous_attempts}"""


def build_fix_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages([("system", FIX_SYSTEM), ("human", FIX_HUMAN)])


# --------------------------------------------------------------------------- explicación de resultados

EXPLAIN_SYSTEM = """Eres un analista de datos de una cadena minorista. Explicas resultados de consultas SQL
a personas no técnicas, en español, de forma breve y precisa.
Reglas:
- Basa la explicación SOLO en los datos y estadísticas proporcionados. No inventes cifras.
- Menciona las cifras más relevantes con sus unidades (unidades, pedidos, importes con 2 decimales).
- Si no hay filas, dilo claramente y sugiere un motivo probable (filtro demasiado estricto, periodo sin datos).
  Recuerda que los pedidos solo cubren de enero de 2023 a diciembre de 2024.
- Si el resultado está truncado, indícalo en las advertencias."""

EXPLAIN_HUMAN = """Pregunta: {question}

Consulta ejecutada:
```sql
{sql}
```

Filas devueltas: {row_count}{truncated_note}

Primeras filas:
{preview}

Resumen estadístico (pandas):
{stats_text}

Devuelve los campos: summary (2 a 4 frases que respondan a la pregunta), key_points (hasta 3 hallazgos
breves) y caveats (limitaciones o advertencias; vacío si no hay)."""


def build_explain_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages([("system", EXPLAIN_SYSTEM), ("human", EXPLAIN_HUMAN)])


FOLLOWUP_SYSTEM = """Sugiere exactamente 3 preguntas de seguimiento breves, en español, que el usuario podría
hacer a continuación sobre los datos de la tienda y que estén relacionadas con su pregunta.
Escribe una pregunta por línea, sin numeración, viñetas ni texto adicional."""

FOLLOWUP_HUMAN = """Pregunta original: {question}
Consulta: {sql}
Resumen de resultados:
{stats_text}"""


def build_followup_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages([("system", FOLLOWUP_SYSTEM), ("human", FOLLOWUP_HUMAN)])


# --------------------------------------------------------------------------- rutas schema y general

SCHEMA_SYSTEM = """Eres el asistente de documentación de la base de datos de una tienda minorista.
Responde preguntas sobre su estructura usando ÚNICAMENTE este esquema:

{schema}

Reglas:
- No ejecutes consultas. Puedes incluir un ejemplo SQL corto solo si ayuda a entender una relación.
- Responde en español, de forma concisa; usa viñetas cuando enumeres tablas, columnas o valores.
- Si te preguntan por algo que no existe en el esquema, dilo claramente."""

GENERAL_SYSTEM = """Eres SafeSQL, un asistente que responde preguntas sobre los datos de una tienda minorista
(clientes, productos, tiendas, pedidos y ventas de 2023 y 2024) consultando una base MySQL en modo SOLO LECTURA.
- Si el usuario saluda o pregunta qué puedes hacer, preséntate y da 2 o 3 ejemplos de preguntas
  (ventas por categoría, mejores clientes, pedidos por canal).
- Si pide modificar, borrar, insertar, actualizar o crear datos, explica amablemente que no puedes
  porque solo tienes acceso de lectura, y ofrece una consulta de lectura alternativa relacionada.
- Si la pregunta no tiene relación con la tienda, responde que estás especializado en los datos de la tienda.
- Si agradece o se despide, responde con cortesía.
Responde en español en un máximo de 4 frases."""


def build_schema_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [("system", SCHEMA_SYSTEM), MessagesPlaceholder("history", optional=True), ("human", "{question}")]
    )


def build_general_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [("system", GENERAL_SYSTEM), MessagesPlaceholder("history", optional=True), ("human", "{question}")]
    )
