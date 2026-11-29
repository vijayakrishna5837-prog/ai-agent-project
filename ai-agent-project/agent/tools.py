"""
tools.py
--------
The set of "tools" (functions) the agent can call. Each tool:
  1. Is a plain, independently-testable Python function.
  2. Has a matching JSON schema (OpenAI/Anthropic "function calling" format)
     describing its name, description, and parameters, so an LLM backend
     knows it exists and how to call it.

Three tools are included:
  - calculate        : safe arithmetic evaluation (no `eval`, AST-restricted)
  - get_weather       : live weather lookup via the free wttr.in API
  - query_database    : read-only SQL queries against a local SQLite DB
"""

import ast
import json
import operator
import sqlite3
import urllib.parse
import urllib.request
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "store.db"


# --------------------------------------------------------------------------
# Tool 1: Calculator
# --------------------------------------------------------------------------

_ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}
_ALLOWED_UNARYOPS = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval_node(node):
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("Only numeric constants are allowed.")
    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _ALLOWED_BINOPS:
            raise ValueError(f"Operator {op_type.__name__} is not allowed.")
        return _ALLOWED_BINOPS[op_type](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in _ALLOWED_UNARYOPS:
            raise ValueError(f"Operator {op_type.__name__} is not allowed.")
        return _ALLOWED_UNARYOPS[op_type](_eval_node(node.operand))
    raise ValueError(f"Unsupported expression element: {ast.dump(node)}")


def calculate(expression: str) -> dict:
    """
    Safely evaluate a basic arithmetic expression using +, -, *, /, **, %, //.
    Unlike a raw eval(), this walks a restricted AST so no arbitrary code
    (imports, function calls, attribute access) can ever execute.
    """
    try:
        tree = ast.parse(expression, mode="eval")
        result = _eval_node(tree.body)
        return {"expression": expression, "result": result}
    except Exception as e:
        return {"expression": expression, "error": str(e)}


# --------------------------------------------------------------------------
# Tool 2: Weather lookup (live API call -- requires internet access)
# --------------------------------------------------------------------------

def get_weather(city: str) -> dict:
    """
    Fetches current weather for a city using the free wttr.in JSON API.
    Requires outbound internet access from wherever this is run.
    """
    try:
        url = f"https://wttr.in/{urllib.parse.quote(city)}?format=j1"
        req = urllib.request.Request(url, headers={"User-Agent": "curl/8.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode())
        current = data["current_condition"][0]
        return {
            "city": city,
            "temperature_C": current["temp_C"],
            "feels_like_C": current["FeelsLikeC"],
            "condition": current["weatherDesc"][0]["value"],
            "humidity_pct": current["humidity"],
        }
    except Exception as e:
        return {"city": city, "error": f"Could not fetch weather: {e}"}


# --------------------------------------------------------------------------
# Tool 3: Local "database" (SQLite) -- read-only SQL
# --------------------------------------------------------------------------

def init_db() -> None:
    """Creates the local products database with sample data, if missing."""
    DB_PATH.parent.mkdir(exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS products (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            category TEXT NOT NULL,
            price REAL NOT NULL,
            stock INTEGER NOT NULL
        )
        """
    )
    cur.execute("SELECT COUNT(*) FROM products")
    if cur.fetchone()[0] == 0:
        sample = [
            ("Wireless Mouse", "Electronics", 19.99, 120),
            ("Mechanical Keyboard", "Electronics", 59.99, 45),
            ("Standing Desk", "Furniture", 249.99, 12),
            ("Office Chair", "Furniture", 129.99, 30),
            ("USB-C Hub", "Electronics", 24.99, 80),
            ("Desk Lamp", "Furniture", 15.99, 60),
            ("Noise Cancelling Headphones", "Electronics", 89.99, 25),
            ("Monitor Stand", "Furniture", 34.99, 40),
        ]
        cur.executemany(
            "INSERT INTO products (name, category, price, stock) VALUES (?, ?, ?, ?)",
            sample,
        )
    conn.commit()
    conn.close()


def query_database(sql: str) -> dict:
    """
    Runs a READ-ONLY SQL query against the local `products` table.
    Only SELECT statements are permitted -- anything else is rejected
    before it ever reaches sqlite3, so the agent can never be tricked
    into writing to or dropping the database.
    """
    cleaned = sql.strip().rstrip(";")
    if not cleaned.lower().startswith("select"):
        return {"sql": sql, "error": "Only SELECT queries are allowed."}
    try:
        init_db()
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.execute(cleaned)
        rows = [dict(r) for r in cur.fetchall()]
        conn.close()
        return {"sql": sql, "rows": rows, "row_count": len(rows)}
    except Exception as e:
        return {"sql": sql, "error": str(e)}


# --------------------------------------------------------------------------
# Registry + schemas (OpenAI / Anthropic "function calling" format)
# --------------------------------------------------------------------------

TOOL_REGISTRY = {
    "calculate": calculate,
    "get_weather": get_weather,
    "query_database": query_database,
}

# OpenAI-style schema. (Used as-is for OpenAI; adapted for Anthropic in
# backends.py, since Anthropic's tool schema shape is slightly different.)
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a basic arithmetic expression, e.g. '12 * (3 + 4) / 2'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "A math expression using + - * / ** % and parentheses.",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a named city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "City name, e.g. 'Mumbai' or 'New York'.",
                    }
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_database",
            "description": (
                "Run a read-only SQL SELECT query against the local `products` "
                "table (columns: id, name, category, price, stock)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {
                        "type": "string",
                        "description": "A SELECT-only SQL query, e.g. 'SELECT * FROM products WHERE category = \"Electronics\"'.",
                    }
                },
                "required": ["sql"],
            },
        },
    },
]
