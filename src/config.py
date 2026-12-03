"""Configuración de conexión a MySQL (Docker). Lee variables de entorno y, si existe, el archivo .env."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

try:  # python-dotenv es opcional: si no está, se usan solo las variables de entorno
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
except ImportError:  # pragma: no cover
    pass

SYSTEM_DATABASES = {"mysql", "sys", "information_schema", "performance_schema"}


@dataclass(frozen=True)
class MySQLSettings:
    host: str
    port: int
    database: str
    ro_user: str
    ro_password: str
    admin_user: str
    admin_password: str
    protected_databases: frozenset[str]


def get_mysql_settings() -> MySQLSettings:
    protected = {
        name.strip().lower()
        for name in os.getenv("MYSQL_PROTECTED_DATABASES", "").split(",")
        if name.strip()
    }
    return MySQLSettings(
        host=os.getenv("MYSQL_HOST", "127.0.0.1"),
        port=int(os.getenv("MYSQL_PORT", "3306")),
        database=os.getenv("MYSQL_DATABASE", "retail"),
        ro_user=os.getenv("MYSQL_RO_USER", "safesql_ro"),
        ro_password=os.getenv("MYSQL_RO_PASSWORD", ""),
        admin_user=os.getenv("MYSQL_ADMIN_USER", "root"),
        admin_password=os.getenv("MYSQL_ADMIN_PASSWORD", ""),
        protected_databases=frozenset(protected | SYSTEM_DATABASES),
    )
