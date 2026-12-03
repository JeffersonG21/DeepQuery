# 🛡️ SafeSQL Agent

Agente conversacional **local** que traduce preguntas en lenguaje natural a **consultas SQL de solo lectura** sobre la base **MySQL 8 (en Docker)** de una tienda minorista, **explica los resultados** y **corrige sus propios errores de sintaxis**.

- **LLM:** [Ollama](https://ollama.com) con `llama3.2:3b`, en local y sin APIs de pago.
- **Base de datos:** MySQL 8 en un contenedor Docker, usando una base propia (`retail`).
- **Orquestación:** LangChain (LCEL) + LangGraph.
- **Interfaz:** chat en Streamlit y modo CLI.

---

## Arquitectura

```mermaid
flowchart TD
    S([Pregunta]) --> start[start<br/>prepara el turno]
    start --> router{router<br/>guardrail + LLM estructurado + heurística}
    router -- sql --> gen[generate_sql<br/>prompt few-shot]
    router -- schema --> sch[schema_answer]
    router -- general --> gen2[general_answer]
    gen --> exec[execute_sql<br/>validación + usuario MySQL solo SELECT]
    exec -- ok --> an[analyze<br/>explicación LLM ∥ estadísticas pandas]
    exec -- error y quedan reintentos --> fix[fix_sql<br/>LLM recibe el error de MySQL]
    fix --> exec
    exec -- reintentos agotados --> gu[give_up]
    an --> E([Fin])
    gu --> E
    sch --> E
    gen2 --> E
```

| Componente | Archivo | Qué hace |
|---|---|---|
| Configuración | `src/config.py`, `.env` | Datos de conexión a MySQL (host, puerto, base, usuarios). |
| Datos sintéticos | `data/seed_db.py` | Crea la base `retail` en tu servidor MySQL (500 clientes, 56 productos, 8 tiendas, 4000 pedidos y unas 10 000 líneas) y un usuario de solo lectura. |
| Esquema y few-shot | `data/schema_info.json` | Descripción de tablas y columnas, valores permitidos, reglas de negocio, 9 ejemplos pregunta→SQL en dialecto MySQL y ejemplos para el router. |
| Prompts | `src/prompts.py` | `ChatPromptTemplate` con roles, variables, historial (`MessagesPlaceholder`) y `FewShotChatMessagePromptTemplate`. Tres estrategias SQL: `zero_shot`, `few_shot` y `cot`. |
| Herramientas | `src/tools.py` | Ejecución segura en MySQL (`run_safe_query`) y resumen estadístico con pandas. También se exponen como `@tool` de LangChain. |
| Cadenas | `src/chains.py` | Cadenas secuenciales LCEL, salida estructurada con Pydantic, cadena paralela (`RunnableParallel`) y la cadena lineal completa usada en E3. |
| Grafo | `src/graph.py` | `StateGraph` con estado tipado, memoria por hilo (`MemorySaver` + `thread_id`), router de 3 rutas y bucle de autocorrección. |
| Interfaz | `src/app.py` | Chat en Streamlit y CLI. |
| Evaluación | `eval/` | 15 casos (5 por ruta) y los experimentos E1, E2 y E3. |

### Convivencia con otras bases del mismo servidor
El servidor MySQL de Docker puede alojar varias bases independientes. El proyecto **solo crea y usa `retail`**:
- `seed_db.py` **se niega** a trabajar sobre cualquier base listada en `MYSQL_PROTECTED_DATABASES` (por ejemplo `Luxe_Fashion`) y sobre las del sistema (`mysql`, `sys`, etc.).
- Si `retail` ya existe y contiene tablas ajenas al proyecto, se detiene (salvo que uses `--force`). Solo borra y recrea sus 5 tablas.
- **Nunca** ejecuta `DROP DATABASE`.
- El usuario del agente (`safesql_ro`) tiene **únicamente** `GRANT SELECT ON retail.*`, así que no puede ver ni modificar otras bases.

### Seguridad: solo lectura en cuatro capas
1. **Validación estática:** una sola sentencia, debe empezar por `SELECT` o `WITH` y no puede contener palabras clave de escritura (`INSERT`, `UPDATE`, `SET`, `INTO OUTFILE`, `SLEEP`…). Se rechazan los comentarios ejecutables `/*! */` de MySQL.
2. **Usuario MySQL con solo `SELECT`** sobre `retail`.
3. **`START TRANSACTION READ ONLY`** en cada consulta, cerrada siempre con `ROLLBACK`.
4. **Límites:** `MAX_EXECUTION_TIME` de 5 s en el servidor, `read_timeout` en el cliente y un máximo de 200 filas devueltas. PyMySQL no permite encadenar varias sentencias.

### Router de 3 rutas
`sql` (preguntas sobre datos), `schema` (estructura de la base) y `general` (saludos, temas fuera de dominio y peticiones de escritura, que se rechazan). El router aplica primero un guardrail determinista contra las escrituras, después el LLM con salida estructurada y, si este falla, una heurística por palabras clave.

### Autocorrección
Si MySQL devuelve un error (por ejemplo `1054 Unknown column`, `1064 syntax`, `1055 ONLY_FULL_GROUP_BY` o `1248 derived table alias`), el nodo `fix_sql` recibe la consulta fallida y el **mensaje exacto del error** y propone una nueva versión. Lo repite hasta `max_retries` veces (3 por defecto).

---

## Instalación

Requisitos: Python 3.11 o superior, Ollama y Docker con un contenedor MySQL 8 en marcha.

```bash
# 1. Modelo local
ollama pull llama3.2:3b

# 2. Entorno Python
cd safesql-agent
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt

# 3. Configuración
copy .env.example .env          # Linux/Mac: cp .env.example .env
#   - MYSQL_ADMIN_PASSWORD: la contraseña de root de tu contenedor (MYSQL_ROOT_PASSWORD)
#   - MYSQL_RO_PASSWORD:    elige una para el usuario de solo lectura

# 4. Comprobar que el contenedor está en marcha
docker ps                       # debe aparecer mysql:8 con el puerto 3306

# 5. Crear la base retail y el usuario de solo lectura
python data/seed_db.py
```

Para comprobar que se creó correctamente sin tocar nada más:
```bash
docker exec -it db_project-db-1 mysql -u safesql_ro -p -e "SHOW DATABASES; SELECT COUNT(*) FROM retail.orders;"
```
`SHOW DATABASES` solo debería mostrar `retail` (y `information_schema`, `performance_schema`), porque el usuario no tiene acceso a las demás bases.

## Uso

```bash
streamlit run src/app.py                 # interfaz web
python -m src.app --cli                  # interfaz de terminal
python -m src.app --cli --strategy cot --temperature 0.2
```

### Variables de entorno (`.env`)
| Variable | Por defecto | Descripción |
|---|---|---|
| `MYSQL_HOST` / `MYSQL_PORT` | `127.0.0.1` / `3306` | Servidor MySQL del contenedor |
| `MYSQL_DATABASE` | `retail` | Base del proyecto |
| `MYSQL_ADMIN_USER` / `MYSQL_ADMIN_PASSWORD` | `root` / — | Solo los usa `seed_db.py` |
| `MYSQL_RO_USER` / `MYSQL_RO_PASSWORD` | `safesql_ro` / — | Usuario de solo lectura del agente |
| `MYSQL_PROTECTED_DATABASES` | — | Bases que nunca se tocan, separadas por comas |
| `SAFESQL_MODEL` | `llama3.2:3b` | Modelo de Ollama |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Servidor de Ollama |
| `SAFESQL_MAX_ROWS` / `SAFESQL_QUERY_TIMEOUT` | `200` / `5` | Límites por consulta |

---

## Evaluación

```bash
python eval/run_experiments.py                    # E1 + E2 + E3
python eval/run_experiments.py --experiments E3
python eval/run_experiments.py --per-route 2      # prueba rápida
```

| Experimento | Qué compara | Diseño |
|---|---|---|
| **E1: Parámetros** | `temperature` 0.0 / 0.4 / 0.8, `top_p` 0.5 y `num_ctx` 2048 | Grafo completo con los 15 casos |
| **E2: Prompting** | zero-shot vs few-shot vs few-shot + CoT | Solo los 5 casos SQL y sin autocorrección |
| **E3: Cadena vs grafo** | Cadena LCEL lineal vs grafo LangGraph | Los 15 casos |

Los resultados se guardan en `eval/results/`.

---

## Estructura

```text
safesql-agent/
├── README.md
├── requirements.txt
├── .env.example
├── data/
│   ├── seed_db.py
│   └── schema_info.json
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── prompts.py
│   ├── tools.py
│   ├── chains.py
│   ├── graph.py
│   └── app.py
└── eval/
    ├── test_cases.json
    └── run_experiments.py
```

## Solución de problemas
- **`Can't connect to MySQL server` (2003):** el contenedor no está en marcha (`docker start db_project-db-1`) o el puerto no es 3306.
- **`Access denied` (1045):** revisa las contraseñas de `.env`. Si cambias `MYSQL_RO_PASSWORD`, vuelve a ejecutar `seed_db.py` para actualizarla.
- **`cryptography is required for sha256_password or caching_sha2_password`:** ejecuta `pip install cryptography`.
- **Error de Ollama / `Connection refused`:** ejecuta `ollama serve` y comprueba el modelo con `ollama list`.
