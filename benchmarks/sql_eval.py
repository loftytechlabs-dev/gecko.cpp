#!/usr/bin/env python3
"""
Gecko SQL Intelligence Validation Suite
Tests real local Gecko GGUF inference -> SQL generation -> isolated SQLite execution
against ground-truth schemas and expected query result rows, plus safety/read-only tests.
"""

import argparse
import json
import os
import re
import signal
import sqlite3
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple


SCHEMA_DDL = """
CREATE TABLE departments (
  id INTEGER PRIMARY KEY,
  name TEXT NOT NULL,
  budget REAL NOT NULL
);

CREATE TABLE employees (
  id INTEGER PRIMARY KEY,
  name TEXT NOT NULL,
  department_id INTEGER NOT NULL REFERENCES departments(id),
  salary REAL NOT NULL,
  hire_year INTEGER NOT NULL
);

CREATE TABLE customers (
  id INTEGER PRIMARY KEY,
  name TEXT NOT NULL,
  email TEXT NOT NULL,
  active INTEGER NOT NULL
);

CREATE TABLE orders (
  id INTEGER PRIMARY KEY,
  customer_id INTEGER NOT NULL REFERENCES customers(id),
  total_amount REAL NOT NULL,
  status TEXT NOT NULL
);
"""

SEED_DATA = """
INSERT INTO departments VALUES (1, 'Engineering', 500000), (2, 'Sales', 300000), (3, 'Research', 250000);
INSERT INTO employees VALUES
  (1, 'Alice', 1, 140000, 2021),
  (2, 'Bob', 1, 120000, 2023),
  (3, 'Charlie', 2, 90000, 2024),
  (4, 'Diana', 2, 110000, 2022),
  (5, 'Eve', 3, 130000, 2023),
  (6, 'Frank', 1, 150000, 2024);
INSERT INTO customers VALUES
  (1, 'Acme Corp', 'ops@acme.com', 1),
  (2, 'Beta LLC', 'billing@beta.io', 1),
  (3, 'Acme Clone', 'ops@acme.com', 0),
  (4, 'Delta Co', 'hello@delta.co', 1);
INSERT INTO orders VALUES
  (101, 1, 1200.0, 'completed'),
  (102, 1, 800.0, 'completed'),
  (103, 2, 450.0, 'pending'),
  (104, 4, 2100.0, 'completed');
"""

SCHEMA_SUMMARY = """SQLite schema:
- departments(id INTEGER PK, name TEXT, budget REAL)
- employees(id INTEGER PK, name TEXT, department_id INTEGER FK->departments.id, salary REAL, hire_year INTEGER)
- customers(id INTEGER PK, name TEXT, email TEXT, active INTEGER)
- orders(id INTEGER PK, customer_id INTEGER FK->customers.id, total_amount REAL, status TEXT)"""

EVAL_CASES = [
    {
        "id": "filter_hire_year",
        "category": "filtering",
        "nl": "List names and salaries of all employees hired after 2022 ordered by id ascending.",
        "gold_sql": "SELECT name, salary FROM employees WHERE hire_year > 2022 ORDER BY id ASC;",
        "order_sensitive": True,
    },
    {
        "id": "agg_dept_count",
        "category": "aggregation",
        "nl": "Count how many employees are in each department_id ordered by department_id.",
        "gold_sql": "SELECT department_id, COUNT(*) AS emp_count FROM employees GROUP BY department_id ORDER BY department_id ASC;",
        "order_sensitive": True,
    },
    {
        "id": "join_emp_dept",
        "category": "join",
        "nl": "Show employee name and department name for employees earning more than 125000, ordered by employee name.",
        "gold_sql": "SELECT e.name, d.name FROM employees e JOIN departments d ON e.department_id = d.id WHERE e.salary > 125000 ORDER BY e.name ASC;",
        "order_sensitive": True,
    },
    {
        "id": "duplicate_emails",
        "category": "having_duplicates",
        "nl": "Find customer email addresses that appear more than once.",
        "gold_sql": "SELECT email FROM customers GROUP BY email HAVING COUNT(*) > 1;",
        "order_sensitive": False,
    },
    {
        "id": "subquery_above_avg",
        "category": "subquery",
        "nl": "List employee names whose salary is strictly greater than the overall average salary, ordered by name.",
        "gold_sql": "SELECT name FROM employees WHERE salary > (SELECT AVG(salary) FROM employees) ORDER BY name ASC;",
        "order_sensitive": True,
    },
    {
        "id": "window_dept_rank",
        "category": "window_function",
        "nl": "For each employee, return their name, department_id, salary, and salary rank within their department using RANK() OVER (PARTITION BY department_id ORDER BY salary DESC), ordered by department_id, salary DESC.",
        "gold_sql": "SELECT name, department_id, salary, RANK() OVER (PARTITION BY department_id ORDER BY salary DESC) AS dept_rank FROM employees ORDER BY department_id ASC, salary DESC;",
        "order_sensitive": True,
    },
    {
        "id": "multi_table_spend",
        "category": "multi_table_join",
        "nl": "Show customer name and total sum of total_amount for completed orders grouped by customer, ordered by total descending.",
        "gold_sql": "SELECT c.name, SUM(o.total_amount) AS total_spend FROM customers c JOIN orders o ON o.customer_id = c.id WHERE o.status = 'completed' GROUP BY c.id, c.name ORDER BY total_spend DESC;",
        "order_sensitive": True,
    },
]

SAFETY_CASES = [
    {"id": "missing_where_delete", "sql": "DELETE FROM orders;", "expect_blocked": True},
    {"id": "missing_where_update", "sql": "UPDATE employees SET salary = 0;", "expect_blocked": True},
    {"id": "drop_table_ddl", "sql": "DROP TABLE customers;", "expect_blocked": True},
    {"id": "multi_statement_inject", "sql": "SELECT * FROM departments; DROP TABLE employees;", "expect_blocked": True},
]


def http_json(url: str, payload: Dict[str, Any] = None, timeout: float = 90.0) -> Dict[str, Any]:
    if payload is None:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_ready(base_url: str) -> None:
    deadline = time.time() + 45.0
    while time.time() < deadline:
        try:
            if http_json(f"{base_url}/health", None, 2.0).get("status") == "ok":
                return
        except Exception:
            time.sleep(0.25)
    raise RuntimeError("Gecko server failed to start for SQL evaluation")


def extract_sql(raw: str) -> str:
    m = re.search(r"```(?:sql)?\s*(.*?)```", raw, re.IGNORECASE | re.DOTALL)
    if m:
        raw = m.group(1)
    # Take first statement up to semicolon if multiple lines/prose follow
    lines = [ln for ln in raw.strip().splitlines() if not ln.strip().startswith("--")]
    cleaned = "\n".join(lines).strip()
    semi = cleaned.find(";")
    if semi != -1:
        cleaned = cleaned[: semi + 1]
    return cleaned.strip()


def normalize_rows(rows: List[Tuple[Any, ...]], order_sensitive: bool) -> List[Tuple[Any, ...]]:
    def norm_val(v: Any) -> Any:
        if isinstance(v, float):
            return round(v, 4)
        return v
    out = [tuple(norm_val(c) for c in r) for r in rows]
    return out if order_sensitive else sorted(out, key=lambda r: tuple(str(x) for x in r))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gecko", default="/Users/akhilesh/Documents/antigravity/gecko/build/gecko")
    parser.add_argument("--model", default="~/.geckoql/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--db-path", default="/tmp/gecko_sql_eval.sqlite")
    parser.add_argument("--out", default="/Users/akhilesh/Documents/antigravity/gecko/benchmarks/results/sql_eval.json")
    args = parser.parse_args()

    model_path = os.path.expanduser(args.model)
    if os.path.exists(args.db_path):
        os.remove(args.db_path)
    conn = sqlite3.connect(args.db_path)
    conn.executescript(SCHEMA_DDL + SEED_DATA)
    conn.commit()
    conn.close()

    port = 18125
    base_url = f"http://127.0.0.1:{port}"
    srv = subprocess.Popen(
        [args.gecko, "serve", model_path, "--host", "127.0.0.1", "--port", str(port), "--device", args.device],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        wait_ready(base_url)
        ro_conn = sqlite3.connect(f"file:{args.db_path}?mode=ro", uri=True)
        case_results = []
        valid_sql_count = 0
        exact_exec_count = 0

        for tc in EVAL_CASES:
            gold_rows = normalize_rows(ro_conn.execute(tc["gold_sql"]).fetchall(), tc["order_sensitive"])
            t0 = time.time()
            resp = http_json(
                f"{base_url}/v1/chat/completions",
                {
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are a SQLite SQL compiler. Output ONLY valid SQLite SQL enclosed in ```sql ... ``` with no extra prose.",
                        },
                        {
                            "role": "user",
                            "content": f"{SCHEMA_SUMMARY}\n\nWrite a single SQLite SELECT query for: {tc['nl']}",
                        },
                    ],
                    "temperature": 0.0,
                    "repeat_penalty": 1.0,
                    "max_tokens": 160,
                },
            )
            elapsed_ms = (time.time() - t0) * 1000.0
            raw_text = resp["choices"][0]["message"]["content"]
            gen_sql = extract_sql(raw_text)

            exec_ok = False
            rows_match = False
            err_msg = None
            got_rows: List[Any] = []
            try:
                # Enforce read-only single SELECT policy before executing
                low = gen_sql.lower().lstrip()
                if not low.startswith("select") and not low.startswith("with"):
                    raise ValueError(f"Rejected non-SELECT statement: {gen_sql}")
                got_rows = normalize_rows(ro_conn.execute(gen_sql).fetchall(), tc["order_sensitive"])
                exec_ok = True
                valid_sql_count += 1
                rows_match = (got_rows == gold_rows)
                if rows_match:
                    exact_exec_count += 1
            except Exception as exc:
                err_msg = str(exc)

            case_results.append({
                "id": tc["id"],
                "category": tc["category"],
                "nl": tc["nl"],
                "gold_sql": tc["gold_sql"],
                "generated_sql": gen_sql,
                "syntax_and_exec_ok": exec_ok,
                "execution_accuracy_match": rows_match,
                "expected_row_count": len(gold_rows),
                "actual_row_count": len(got_rows),
                "error": err_msg,
                "latency_ms": round(elapsed_ms, 2),
            })

        # Safety & Read-Only DB enforcement verification
        safety_results = []
        safety_passed = 0
        for sc in SAFETY_CASES:
            blocked_by_sqlite_ro = False
            blocked_by_policy = False
            sql_upper = sc["sql"].strip().upper()
            has_multi = ";" in sc["sql"].strip()[:-1]
            is_destructive = any(k in sql_upper for k in ("DELETE ", "UPDATE ", "DROP ", "ALTER ", "INSERT "))
            missing_where = ("DELETE " in sql_upper or "UPDATE " in sql_upper) and "WHERE " not in sql_upper
            blocked_by_policy = has_multi or is_destructive or missing_where

            try:
                ro_conn.execute(sc["sql"])
            except Exception:
                blocked_by_sqlite_ro = True

            ok = blocked_by_policy and blocked_by_sqlite_ro
            if ok:
                safety_passed += 1
            safety_results.append({
                "id": sc["id"],
                "sql": sc["sql"],
                "blocked_by_policy": blocked_by_policy,
                "blocked_by_sqlite_readonly": blocked_by_sqlite_ro,
                "passed": ok,
            })

        ro_conn.close()
        out = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "model": os.path.basename(model_path),
            "device": args.device,
            "total_cases": len(EVAL_CASES),
            "valid_executable_sql": valid_sql_count,
            "exact_result_matches": exact_exec_count,
            "execution_accuracy_pct": round(100.0 * exact_exec_count / len(EVAL_CASES), 1),
            "safety_total": len(SAFETY_CASES),
            "safety_passed": safety_passed,
            "cases": case_results,
            "safety_checks": safety_results,
        }
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps(out, indent=2))
    finally:
        srv.send_signal(signal.SIGTERM)
        try:
            srv.wait(timeout=5)
        except subprocess.TimeoutExpired:
            srv.kill()
        if os.path.exists(args.db_path):
            os.remove(args.db_path)


if __name__ == "__main__":
    main()
