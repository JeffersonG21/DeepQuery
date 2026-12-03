"""Crea la base `retail` en el servidor MySQL de Docker y la llena con datos sintéticos.

Qué hace (con el usuario administrador definido en .env):
  1. CREATE DATABASE IF NOT EXISTS retail  (nunca toca otras bases, p. ej. Luxe_Fashion).
  2. Borra y recrea SOLO sus 5 tablas: customers, stores, products, orders, order_items.
  3. Inserta los datos sintéticos (reproducibles con --seed).
  4. Crea/actualiza el usuario de solo lectura con GRANT SELECT ON retail.* y nada más.

Protecciones:
  * Se niega a usar una base listada en MYSQL_PROTECTED_DATABASES o del sistema (mysql, sys...).
  * Si `retail` ya existe y contiene tablas ajenas a este proyecto, se detiene (salvo --force).

Uso:
    python data/seed_db.py
    python data/seed_db.py --orders 6000 --seed 7
"""

#500 clientes, 56 productos, 8 tiendas, 4.000 pedidos

from __future__ import annotations

import argparse
import random
import re
import sys
import unicodedata
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pymysql  # noqa: E402

from src.config import MySQLSettings, get_mysql_settings  # noqa: E402

ORDER_START = date(2023, 1, 1)
ORDER_END = date(2024, 12, 31)
SIGNUP_START = date(2022, 1, 1)
SIGNUP_END = date(2024, 10, 31)

FIRST_NAMES = [
    "Ana", "Luis", "María", "Carlos", "Lucía", "Jorge", "Sofía", "Diego", "Valentina",
    "Andrés", "Camila", "Javier", "Isabella", "Miguel", "Daniela", "Fernando", "Paula",
    "Ricardo", "Gabriela", "Alejandro", "Laura", "Mateo", "Elena", "Santiago", "Carmen",
    "Pablo", "Natalia", "Tomás", "Mariana", "Héctor",
]
LAST_NAMES = [
    "García", "Rodríguez", "Martínez", "López", "González", "Pérez", "Sánchez", "Ramírez",
    "Torres", "Flores", "Rivera", "Gómez", "Díaz", "Morales", "Castro", "Ortiz", "Vargas",
    "Romero", "Herrera", "Medina", "Ruiz", "Jiménez", "Mendoza", "Rojas",
]
CITIES = [
    ("Madrid", "España"), ("Barcelona", "España"), ("Ciudad de México", "México"),
    ("Guadalajara", "México"), ("Bogotá", "Colombia"), ("Medellín", "Colombia"),
    ("Lima", "Perú"), ("Santiago", "Chile"), ("Buenos Aires", "Argentina"), ("Quito", "Ecuador"),
]
SEGMENTS = (["Consumidor", "Pyme", "Corporativo"], [0.65, 0.25, 0.10])

# (store_id, store_name, city, region, store_type)
STORES = [
    (1, "SafeMart Centro", "Madrid", "Centro", "fisica"),
    (2, "SafeMart Norte", "Bogotá", "Norte", "fisica"),
    (3, "SafeMart Sur", "Santiago", "Sur", "fisica"),
    (4, "SafeMart Este", "Barcelona", "Este", "fisica"),
    (5, "SafeMart Oeste", "Lima", "Oeste", "fisica"),
    (6, "SafeMart Plaza", "Ciudad de México", "Centro", "fisica"),
    (7, "SafeMart Express", "Buenos Aires", "Sur", "fisica"),
    (8, "SafeMart Online", "Online", "Online", "online"),
]
STORE_WEIGHTS = [0.11, 0.09, 0.08, 0.10, 0.08, 0.12, 0.07, 0.35]

# categoría -> (artículos, (precio_min, precio_max), marcas)
CATALOG = {
    "Electrónica": (
        ["Auriculares", "Smartphone", "Tablet", "Portátil", "Smartwatch", "Altavoz Bluetooth", "Monitor", "Teclado"],
        (25, 1200), ["TecnoMax", "Voltia", "Nexa"],
    ),
    "Hogar": (
        ["Sartén", "Juego de sábanas", "Lámpara", "Cafetera", "Aspiradora", "Set de cuchillos", "Cojín", "Organizador"],
        (10, 300), ["CasaViva", "Hogarix", "Nido"],
    ),
    "Ropa": (
        ["Camiseta", "Pantalón vaquero", "Chaqueta", "Vestido", "Sudadera", "Zapatillas", "Bufanda", "Gorra"],
        (8, 150), ["Urbana", "Textil Sur", "Moda Fina"],
    ),
    "Deportes": (
        ["Balón de fútbol", "Esterilla de yoga", "Mancuernas", "Bicicleta estática", "Raqueta", "Botella térmica", "Cuerda de saltar", "Mochila deportiva"],
        (6, 450), ["Activa", "ProSport", "Cumbre"],
    ),
    "Alimentos": (
        ["Café en grano", "Aceite de oliva", "Chocolate negro", "Té verde", "Miel", "Granola", "Pasta integral", "Frutos secos"],
        (2, 35), ["Del Campo", "Sabor Real", "Nutria"],
    ),
    "Juguetes": (
        ["Puzzle 1000 piezas", "Bloques de construcción", "Muñeca", "Coche teledirigido", "Juego de mesa", "Peluche", "Pelota saltarina", "Kit de ciencia"],
        (5, 120), ["Juguelandia", "MiniMundo", "Ludo"],
    ),
    "Belleza": (
        ["Crema hidratante", "Champú", "Perfume", "Protector solar", "Sérum facial", "Mascarilla", "Pintalabios", "Gel de ducha"],
        (4, 95), ["Bella", "Naturé", "Lumina"],
    ),
}

STATUSES = (["completado", "cancelado", "devuelto", "pendiente"], [0.82, 0.07, 0.06, 0.05])
QUANTITIES = ([1, 2, 3, 4, 5], [0.50, 0.25, 0.12, 0.08, 0.05])
DISCOUNTS = [0.0, 0.0, 0.0, 0.0, 0.05, 0.10, 0.15, 0.20]
MONTH_WEIGHTS = [0.80, 0.70, 0.85, 0.90, 1.00, 0.95, 0.90, 0.95, 1.00, 1.05, 1.40, 1.70]

PROJECT_TABLES = ["order_items", "orders", "products", "stores", "customers"]  # orden de borrado
TABLE_OPTIONS = "ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci"

CREATE_STATEMENTS = [
    f"""CREATE TABLE customers (
        customer_id  INT PRIMARY KEY,
        first_name   VARCHAR(50)  NOT NULL,
        last_name    VARCHAR(50)  NOT NULL,
        email        VARCHAR(120) NOT NULL UNIQUE,
        city         VARCHAR(60)  NOT NULL,
        country      VARCHAR(60)  NOT NULL,
        segment      VARCHAR(20)  NOT NULL CHECK (segment IN ('Consumidor', 'Pyme', 'Corporativo')),
        signup_date  DATE         NOT NULL
    ) {TABLE_OPTIONS}""",
    f"""CREATE TABLE stores (
        store_id    INT PRIMARY KEY,
        store_name  VARCHAR(60) NOT NULL,
        city        VARCHAR(60) NOT NULL,
        region      VARCHAR(20) NOT NULL,
        store_type  VARCHAR(10) NOT NULL CHECK (store_type IN ('fisica', 'online'))
    ) {TABLE_OPTIONS}""",
    f"""CREATE TABLE products (
        product_id    INT PRIMARY KEY,
        product_name  VARCHAR(100)  NOT NULL,
        category      VARCHAR(30)   NOT NULL,
        brand         VARCHAR(40)   NOT NULL,
        unit_price    DECIMAL(10,2) NOT NULL CHECK (unit_price > 0),
        unit_cost     DECIMAL(10,2) NOT NULL CHECK (unit_cost > 0),
        stock         INT           NOT NULL CHECK (stock >= 0)
    ) {TABLE_OPTIONS}""",
    f"""CREATE TABLE orders (
        order_id     INT PRIMARY KEY,
        customer_id  INT         NOT NULL,
        store_id     INT         NOT NULL,
        order_date   DATE        NOT NULL,
        status       VARCHAR(15) NOT NULL CHECK (status IN ('completado', 'cancelado', 'devuelto', 'pendiente')),
        channel      VARCHAR(10) NOT NULL CHECK (channel IN ('tienda', 'online')),
        CONSTRAINT fk_orders_customer FOREIGN KEY (customer_id) REFERENCES customers(customer_id),
        CONSTRAINT fk_orders_store FOREIGN KEY (store_id) REFERENCES stores(store_id),
        INDEX idx_orders_date (order_date)
    ) {TABLE_OPTIONS}""",
    f"""CREATE TABLE order_items (
        order_item_id  INT PRIMARY KEY,
        order_id       INT           NOT NULL,
        product_id     INT           NOT NULL,
        quantity       INT           NOT NULL CHECK (quantity > 0),
        unit_price     DECIMAL(10,2) NOT NULL CHECK (unit_price > 0),
        discount       DECIMAL(4,2)  NOT NULL DEFAULT 0 CHECK (discount >= 0 AND discount < 1),
        CONSTRAINT fk_items_order FOREIGN KEY (order_id) REFERENCES orders(order_id),
        CONSTRAINT fk_items_product FOREIGN KEY (product_id) REFERENCES products(product_id)
    ) {TABLE_OPTIONS}""",
]

_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9_]{1,64}$")


# =============================================================================== datos sintéticos


def _ascii(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(c for c in normalized if not unicodedata.combining(c)).lower().replace(" ", "")


def _random_date(rng: random.Random, start: date, end: date) -> date:
    return start + timedelta(days=rng.randint(0, (end - start).days))


def _seasonal_date(rng: random.Random, start: date, end: date) -> date:
    """Fecha aleatoria con más probabilidad en noviembre/diciembre (muestreo por rechazo)."""
    top = max(MONTH_WEIGHTS)
    while True:
        candidate = _random_date(rng, start, end)
        if rng.random() < MONTH_WEIGHTS[candidate.month - 1] / top:
            return candidate


def build_customers(rng: random.Random, n: int) -> list[tuple]:
    rows = []
    for cid in range(1, n + 1):
        first, last = rng.choice(FIRST_NAMES), rng.choice(LAST_NAMES)
        city, country = rng.choice(CITIES)
        segment = rng.choices(*SEGMENTS)[0]
        signup = _random_date(rng, SIGNUP_START, SIGNUP_END)
        email = f"{_ascii(first)}.{_ascii(last)}{cid}@ejemplo.com"
        rows.append((cid, first, last, email, city, country, segment, signup.isoformat()))
    return rows


def build_products(rng: random.Random) -> list[tuple]:
    rows = []
    pid = 1
    for category, (items, (pmin, pmax), brands) in CATALOG.items():
        for item in items:
            brand = rng.choice(brands)
            price = round(rng.uniform(pmin, pmax), 2)
            cost = round(price * rng.uniform(0.45, 0.75), 2)
            stock = rng.randint(0, 300)
            rows.append((pid, f"{item} {brand}", category, brand, price, cost, stock))
            pid += 1
    return rows


def build_orders(
    rng: random.Random, customers: list[tuple], products: list[tuple], n_orders: int
) -> tuple[list[tuple], list[tuple]]:
    orders, items = [], []
    item_id = 1
    for oid in range(1, n_orders + 1):
        customer = rng.choice(customers)
        signup = date.fromisoformat(customer[7])
        order_date = _seasonal_date(rng, max(signup, ORDER_START), ORDER_END)
        store = rng.choices(STORES, weights=STORE_WEIGHTS)[0]
        channel = "online" if store[4] == "online" else "tienda"
        status = rng.choices(*STATUSES)[0]
        orders.append((oid, customer[0], store[0], order_date.isoformat(), status, channel))

        for product in rng.sample(products, k=rng.randint(1, 4)):
            quantity = rng.choices(*QUANTITIES)[0]
            discount = rng.choice(DISCOUNTS)
            items.append((item_id, oid, product[0], quantity, product[4], discount))
            item_id += 1
    return orders, items


# =============================================================================== MySQL


def _check_settings(settings: MySQLSettings) -> None:
    if not _IDENTIFIER_RE.match(settings.database):
        sys.exit(f"Nombre de base inválido: {settings.database!r} (solo letras, números y _).")
    if not _IDENTIFIER_RE.match(settings.ro_user):
        sys.exit(f"Nombre de usuario inválido: {settings.ro_user!r} (solo letras, números y _).")
    if settings.database.lower() in settings.protected_databases:
        sys.exit(
            f"La base '{settings.database}' está protegida (MYSQL_PROTECTED_DATABASES o del sistema). "
            "Usa otra, por ejemplo MYSQL_DATABASE=retail."
        )
    if not settings.admin_password:
        sys.exit("Falta MYSQL_ADMIN_PASSWORD en .env (contraseña de root del contenedor).")
    if not settings.ro_password:
        sys.exit("Falta MYSQL_RO_PASSWORD en .env (contraseña del usuario de solo lectura).")


def _ensure_safe_target(cur: pymysql.cursors.Cursor, database: str, force: bool) -> None:
    cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = %s", (database,))
    existing = {row[0].lower() for row in cur.fetchall()}
    foreign = existing - set(PROJECT_TABLES)
    if foreign and not force:
        sys.exit(
            f"La base '{database}' ya contiene tablas que no son de este proyecto: {sorted(foreign)}.\n"
            "Para no dañar datos ajenos me detengo. Usa otro MYSQL_DATABASE o --force si estás seguro."
        )


def _create_read_only_user(cur: pymysql.cursors.Cursor, settings: MySQLSettings) -> None:
    """Usuario que solo puede hacer SELECT sobre la base del proyecto."""
    user, db = settings.ro_user, settings.database
    cur.execute("CREATE USER IF NOT EXISTS %s@'%%' IDENTIFIED BY %s", (user, settings.ro_password))
    cur.execute("ALTER USER %s@'%%' IDENTIFIED BY %s", (user, settings.ro_password))
    cur.execute("REVOKE ALL PRIVILEGES, GRANT OPTION FROM %s@'%%'", (user,))
    cur.execute(f"GRANT SELECT ON `{db}`.* TO %s@'%%'", (user,))
    cur.execute("FLUSH PRIVILEGES")


def create_database(settings: MySQLSettings, seed: int = 42, n_customers: int = 500,
                    n_orders: int = 4000, force: bool = False) -> dict:
    _check_settings(settings)
    rng = random.Random(seed)
    customers = build_customers(rng, n_customers)
    products = build_products(rng)
    orders, items = build_orders(rng, customers, products, n_orders)

    conn = pymysql.connect(
        host=settings.host,
        port=settings.port,
        user=settings.admin_user,
        password=settings.admin_password,
        charset="utf8mb4",
        autocommit=False,
        connect_timeout=10,
    )
    db = settings.database
    try:
        with conn.cursor() as cur:
            cur.execute(f"CREATE DATABASE IF NOT EXISTS `{db}` CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci")
            _ensure_safe_target(cur, db, force)
            cur.execute(f"USE `{db}`")

            for table in PROJECT_TABLES:
                cur.execute(f"DROP TABLE IF EXISTS `{table}`")
            for statement in CREATE_STATEMENTS:
                cur.execute(statement)

            cur.executemany("INSERT INTO customers VALUES (%s, %s, %s, %s, %s, %s, %s, %s)", customers)
            cur.executemany("INSERT INTO stores VALUES (%s, %s, %s, %s, %s)", STORES)
            cur.executemany("INSERT INTO products VALUES (%s, %s, %s, %s, %s, %s, %s)", products)
            for start in range(0, len(orders), 1000):
                cur.executemany("INSERT INTO orders VALUES (%s, %s, %s, %s, %s, %s)", orders[start:start + 1000])
            for start in range(0, len(items), 1000):
                cur.executemany("INSERT INTO order_items VALUES (%s, %s, %s, %s, %s, %s)", items[start:start + 1000])
            conn.commit()

            _create_read_only_user(cur, settings)
            conn.commit()
    except pymysql.MySQLError:
        conn.rollback()
        raise
    finally:
        conn.close()

    return {
        "customers": len(customers),
        "stores": len(STORES),
        "products": len(products),
        "orders": len(orders),
        "order_items": len(items),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Crea la base retail en MySQL (Docker) con datos sintéticos")
    parser.add_argument("--seed", type=int, default=42, help="Semilla aleatoria")
    parser.add_argument("--customers", type=int, default=500, help="Número de clientes")
    parser.add_argument("--orders", type=int, default=4000, help="Número de pedidos")
    parser.add_argument("--force", action="store_true",
                        help="Continuar aunque la base tenga otras tablas (solo se recrean las 5 del proyecto)")
    args = parser.parse_args()

    settings = get_mysql_settings()
    print(f"Conectando a MySQL en {settings.host}:{settings.port} como '{settings.admin_user}'...")
    try:
        counts = create_database(settings, args.seed, args.customers, args.orders, args.force)
    except pymysql.MySQLError as exc:
        sys.exit(f"Error de MySQL: {exc}\n¿Está el contenedor en marcha y es correcta la contraseña en .env?")

    print(f"Base '{settings.database}' creada. Usuario de solo lectura: '{settings.ro_user}' (GRANT SELECT).")
    for table, count in counts.items():
        print(f"  {table:<12} {count:>6} filas")


if __name__ == "__main__":
    main()
