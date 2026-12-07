"""
tests/test_multi_project_verification.py
========================================
Complete end-to-end verification of DevFactory AI across three distinct software
project domains (zero Groq API calls; all 7 real agents, real G1-G6 quality gates,
real file/shell tools, and real pytest execution):

- Test A: To-Do List web application using Flask and SQLite.
- Test B: Expense Tracker using Python and SQLite (includes an injected defect
  so Stage 4 real pytest failure feeds actual tracebacks into Stage 5 DebuggerAgent).
- Test C: Library Management System using Python.

NOTE: These automated regression tests use scripted/mocked LLM responses so they
consume zero Groq quota while executing real generated application code & pytest
suites inside isolated per-run workspaces.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

from agent.llm_client import LLMResponse, ToolCallRequest
from config import DEFAULT_MODEL, Config
from devfactory.artifacts.store import ArtifactStore
from devfactory.observability.events import EventLogger
from devfactory.orchestrator.gates import validate_requirements_lines
from devfactory.orchestrator.pipeline import FactoryPipeline, PipelineConfig


TEST_A_IDEA = (
    "Build a To-Do List web application using Flask and SQLite. "
    "Users can add, view, complete, and delete tasks."
)
TEST_B_IDEA = (
    "Build an Expense Tracker using Python and SQLite. "
    "Users can add expenses, categorize expenses, view total spending, "
    "and see a category-wise summary."
)
TEST_C_IDEA = (
    "Build a Library Management System. "
    "Users can add books, search books, issue books, and return books."
)


def _make_cfg(workspace_dir: Path, project_root: Path) -> Config:
    return Config(
        groq_api_key="gsk_mock_multi_project_verify_123456",
        model_name=DEFAULT_MODEL,
        max_iterations=10,
        execution_timeout_seconds=30,
        require_user_approval=False,
        workspace_dir=workspace_dir,
        project_root=project_root,
        max_tool_output_chars=12000,
        max_history_messages=20,
    )


def get_project_specs() -> dict[str, dict[str, Any]]:
    """Return realistic domain-specific specifications & source payloads for Tests A, B, and C."""
    # ------------------------------------------------------------------
    # Test A: To-Do List Web Application (Flask + SQLite)
    # ------------------------------------------------------------------
    todo_db_py = '''"""SQLite persistence layer for the Flask To-Do List web application."""

import sqlite3
from pathlib import Path
from typing import Any


def get_connection(db_path: str | Path) -> sqlite3.Connection:
    """Open a SQLite connection with row dictionary access."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str | Path) -> None:
    """Create the tasks table if it does not already exist."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                completed INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        conn.commit()


def create_task(db_path: str | Path, title: str) -> dict[str, Any]:
    """Insert a new task row and return the created task."""
    clean = title.strip()
    if not clean:
        raise ValueError("Task title cannot be empty.")
    with get_connection(db_path) as conn:
        cur = conn.execute("INSERT INTO tasks (title, completed) VALUES (?, 0)", (clean,))
        conn.commit()
        row = conn.execute("SELECT id, title, completed FROM tasks WHERE id = ?", (cur.lastrowid,)).fetchone()
    return {"id": row["id"], "title": row["title"], "completed": bool(row["completed"])}


def list_tasks(db_path: str | Path) -> list[dict[str, Any]]:
    """Return all tasks ordered by ascending id."""
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT id, title, completed FROM tasks ORDER BY id ASC").fetchall()
    return [{"id": r["id"], "title": r["title"], "completed": bool(r["completed"])} for r in rows]


def mark_task_complete(db_path: str | Path, task_id: int) -> dict[str, Any] | None:
    """Mark an existing task as completed."""
    with get_connection(db_path) as conn:
        cur = conn.execute("UPDATE tasks SET completed = 1 WHERE id = ?", (task_id,))
        conn.commit()
        if cur.rowcount == 0:
            return None
        row = conn.execute("SELECT id, title, completed FROM tasks WHERE id = ?", (task_id,)).fetchone()
    return {"id": row["id"], "title": row["title"], "completed": bool(row["completed"])}


def remove_task(db_path: str | Path, task_id: int) -> bool:
    """Delete a task by ID and return whether a row was removed."""
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
        conn.commit()
        return cur.rowcount > 0
'''

    todo_main_py = '''"""Flask application entrypoint for the To-Do List web application."""

import os
from pathlib import Path
from flask import Flask, jsonify, request
from src.db import create_task, init_db, list_tasks, mark_task_complete, remove_task


def create_app(db_path: str | Path | None = None) -> Flask:
    """Create and configure the Flask To-Do List application."""
    resolved_db = Path(db_path or os.getenv("TODO_DB_PATH", "todo_tasks.db"))
    app = Flask(__name__)
    app.config["DB_PATH"] = str(resolved_db)
    init_db(resolved_db)

    @app.route("/tasks", methods=["GET"])
    def get_tasks_route():
        """View all to-do tasks."""
        return jsonify({"tasks": list_tasks(app.config["DB_PATH"])}), 200

    @app.route("/tasks", methods=["POST"])
    def add_task_route():
        """Add a new to-do task."""
        payload = request.get_json(silent=True) or {}
        title = str(payload.get("title", "")).strip()
        if not title:
            return jsonify({"error": "title is required"}), 400
        created = create_task(app.config["DB_PATH"], title)
        return jsonify(created), 201

    @app.route("/tasks/<int:task_id>/complete", methods=["PATCH"])
    def complete_task_route(task_id: int):
        """Mark a to-do task completed."""
        updated = mark_task_complete(app.config["DB_PATH"], task_id)
        if updated is None:
            return jsonify({"error": "task not found"}), 404
        return jsonify(updated), 200

    @app.route("/tasks/<int:task_id>", methods=["DELETE"])
    def delete_task_route(task_id: int):
        """Delete a to-do task."""
        deleted = remove_task(app.config["DB_PATH"], task_id)
        if not deleted:
            return jsonify({"error": "task not found"}), 404
        return jsonify({"deleted": True, "id": task_id}), 200

    return app


app = create_app()
'''

    todo_test_py = '''"""Requirement-traced tests for the Flask + SQLite To-Do List app."""

from src.main import create_app


def test_r001_add_task_and_empty_rejection(tmp_path):
    """[R-001] Adding a valid task returns 201 and empty titles return 400."""
    app = create_app(tmp_path / "todo_r001.db")
    client = app.test_client()

    res = client.post("/tasks", json={"title": "Write Flask routes"})
    assert res.status_code == 201
    body = res.get_json()
    assert body["title"] == "Write Flask routes"
    assert body["completed"] is False

    bad = client.post("/tasks", json={"title": "   "})
    assert bad.status_code == 400


def test_r002_view_tasks(tmp_path):
    """[R-002] Listing tasks returns all persisted SQLite tasks."""
    app = create_app(tmp_path / "todo_r002.db")
    client = app.test_client()
    client.post("/tasks", json={"title": "Buy groceries"})
    client.post("/tasks", json={"title": "Read docs"})

    res = client.get("/tasks")
    assert res.status_code == 200
    tasks = res.get_json()["tasks"]
    assert [t["title"] for t in tasks] == ["Buy groceries", "Read docs"]


def test_r003_complete_task_and_missing_task(tmp_path):
    """[R-003] Completing an existing task sets completed=True and missing returns 404."""
    app = create_app(tmp_path / "todo_r003.db")
    client = app.test_client()
    tid = client.post("/tasks", json={"title": "Deploy API"}).get_json()["id"]

    res = client.patch(f"/tasks/{tid}/complete")
    assert res.status_code == 200
    assert res.get_json()["completed"] is True

    missing = client.patch("/tasks/9999/complete")
    assert missing.status_code == 404


def test_r004_delete_task_and_missing_task(tmp_path):
    """[R-004] Deleting a task removes it from SQLite and missing returns 404."""
    app = create_app(tmp_path / "todo_r004.db")
    client = app.test_client()
    tid = client.post("/tasks", json={"title": "Old task"}).get_json()["id"]

    del_res = client.delete(f"/tasks/{tid}")
    assert del_res.status_code == 200
    assert del_res.get_json()["deleted"] is True
    assert client.get("/tasks").get_json()["tasks"] == []

    missing = client.delete(f"/tasks/{tid}")
    assert missing.status_code == 404
'''

    # ------------------------------------------------------------------
    # Test B: Expense Tracker (Python + SQLite) with real defect -> DebuggerAgent fix
    # ------------------------------------------------------------------
    exp_db_py = '''"""SQLite database helpers for the Expense Tracker."""

import sqlite3
from pathlib import Path
from typing import Any


def connect_expense_db(db_path: str | Path) -> sqlite3.Connection:
    """Connect to SQLite expense database and ensure schema exists."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS expenses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            description TEXT NOT NULL,
            category TEXT NOT NULL,
            amount REAL NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def insert_expense(db_path: str | Path, description: str, category: str, amount: float) -> dict[str, Any]:
    """Persist an expense record in SQLite."""
    with connect_expense_db(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO expenses (description, category, amount) VALUES (?, ?, ?)",
            (description, category, float(amount)),
        )
        conn.commit()
        row = conn.execute(
            "SELECT id, description, category, amount FROM expenses WHERE id = ?",
            (cur.lastrowid,),
        ).fetchone()
    return {
        "id": row["id"],
        "description": row["description"],
        "category": row["category"],
        "amount": float(row["amount"]),
    }


def fetch_all_expenses(db_path: str | Path) -> list[dict[str, Any]]:
    """Fetch all expenses from SQLite."""
    with connect_expense_db(db_path) as conn:
        rows = conn.execute("SELECT id, description, category, amount FROM expenses ORDER BY id ASC").fetchall()
    return [
        {"id": r["id"], "description": r["description"], "category": r["category"], "amount": float(r["amount"])}
        for r in rows
    ]
'''

    exp_bug_line = "            summary[cat] = float(row['amount'])"
    exp_fix_line = (
        "            summary[cat] = round(summary.get(cat, 0.0) + float(row['amount']), 2)"
    )
    exp_tracker_buggy = f'''"""Business logic for recording and summarizing categorized expenses."""

from pathlib import Path
from typing import Any
from src.db import fetch_all_expenses, insert_expense


class ExpenseTracker:
    """Manages categorized expenses backed by SQLite."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)

    def add_expense(self, description: str, category: str, amount: float) -> dict[str, Any]:
        """Add an expense under a category with positive amount validation."""
        clean_desc = description.strip()
        clean_cat = (category or "Uncategorized").strip() or "Uncategorized"
        if not clean_desc:
            raise ValueError("Expense description is required.")
        if amount <= 0:
            raise ValueError("Expense amount must be positive.")
        return insert_expense(self.db_path, clean_desc, clean_cat, amount)

    def get_total_spending(self) -> float:
        """Compute total spending across all expenses."""
        rows = fetch_all_expenses(self.db_path)
        return round(sum(float(r["amount"]) for r in rows), 2)

    def get_category_summary(self) -> dict[str, float]:
        """Return category-wise total spending."""
        summary: dict[str, float] = {{}}
        for row in fetch_all_expenses(self.db_path):
            cat = row["category"]
{exp_bug_line}
        return summary
'''

    exp_main_py = '''"""Entrypoint exposing ExpenseTracker operations."""

from pathlib import Path
from src.tracker import ExpenseTracker


def create_tracker(db_path: str | Path = "expenses.db") -> ExpenseTracker:
    """Instantiate an ExpenseTracker configured for db_path."""
    return ExpenseTracker(db_path)
'''

    exp_test_py = '''"""Requirement-traced tests for the SQLite Expense Tracker."""

import pytest
from src.main import create_tracker


def test_r001_add_expense_validation(tmp_path):
    """[R-001] Adding a positive expense persists it; zero/negative fails."""
    tracker = create_tracker(tmp_path / "exp1.db")
    rec = tracker.add_expense("Train ticket", "Transport", 18.5)
    assert rec["description"] == "Train ticket"
    assert rec["amount"] == 18.5

    with pytest.raises(ValueError):
        tracker.add_expense("Invalid", "Transport", -5.0)


def test_r002_categorize_expenses(tmp_path):
    """[R-002] Expenses preserve assigned category and default empty categories."""
    tracker = create_tracker(tmp_path / "exp2.db")
    r1 = tracker.add_expense("Coffee", "Food", 4.5)
    r2 = tracker.add_expense("Misc item", "  ", 2.0)
    assert r1["category"] == "Food"
    assert r2["category"] == "Uncategorized"


def test_r003_total_spending(tmp_path):
    """[R-003] Total spending sums all stored SQLite expenses."""
    tracker = create_tracker(tmp_path / "exp3.db")
    tracker.add_expense("Lunch", "Food", 12.0)
    tracker.add_expense("Book", "Education", 25.5)
    assert tracker.get_total_spending() == 37.5


def test_r004_category_wise_summary(tmp_path):
    """[R-004] Category summary accumulates multiple expenses within each category."""
    tracker = create_tracker(tmp_path / "exp4.db")
    tracker.add_expense("Breakfast", "Food", 5.0)
    tracker.add_expense("Dinner", "Food", 10.0)
    tracker.add_expense("Bus", "Transport", 3.5)

    summary = tracker.get_category_summary()
    assert summary == {"Food": 15.0, "Transport": 3.5}
'''

    # ------------------------------------------------------------------
    # Test C: Library Management System (Python)
    # ------------------------------------------------------------------
    lib_catalog_py = '''"""In-memory book catalog for the Library Management System."""

from dataclasses import dataclass


@dataclass
class BookRecord:
    """Represents a book stored in the library catalog."""

    book_id: str
    title: str
    author: str
    issued_to: str | None = None


class BookCatalog:
    """Provides add and search operations for library books."""

    def __init__(self) -> None:
        self._books: dict[str, BookRecord] = {}

    def add_book(self, book_id: str, title: str, author: str) -> BookRecord:
        """Add a new book record or reject duplicate/blank inputs."""
        bid = book_id.strip()
        if not bid or not title.strip() or not author.strip():
            raise ValueError("book_id, title, and author are required.")
        if bid in self._books:
            raise ValueError(f"Book '{bid}' already exists.")
        rec = BookRecord(book_id=bid, title=title.strip(), author=author.strip())
        self._books[bid] = rec
        return rec

    def get_book(self, book_id: str) -> BookRecord:
        """Retrieve a book record by book_id."""
        if book_id not in self._books:
            raise KeyError(f"Book '{book_id}' not found.")
        return self._books[book_id]

    def search_books(self, query: str) -> list[BookRecord]:
        """Search books by case-insensitive substring in title or author."""
        q = query.strip().lower()
        return [
            b for b in self._books.values()
            if q in b.title.lower() or q in b.author.lower()
        ]
'''

    lib_circ_py = '''"""Book issue and return workflow for the Library Management System."""

from src.catalog import BookCatalog, BookRecord


class CirculationDesk:
    """Manages book borrowing and return state transitions."""

    def __init__(self, catalog: BookCatalog) -> None:
        self.catalog = catalog

    def issue_book(self, book_id: str, member_name: str) -> BookRecord:
        """Issue an available book to a library member."""
        member = member_name.strip()
        if not member:
            raise ValueError("member_name is required.")
        book = self.catalog.get_book(book_id)
        if book.issued_to is not None:
            raise ValueError(f"Book '{book_id}' is already issued to {book.issued_to}.")
        book.issued_to = member
        return book

    def return_book(self, book_id: str) -> BookRecord:
        """Return an issued book and mark it available again."""
        book = self.catalog.get_book(book_id)
        if book.issued_to is None:
            raise ValueError(f"Book '{book_id}' is not currently issued.")
        book.issued_to = None
        return book
'''

    lib_main_py = '''"""Library Management System facade entrypoint."""

from src.catalog import BookCatalog
from src.circulation import CirculationDesk


def create_library_system() -> tuple[BookCatalog, CirculationDesk]:
    """Create a configured BookCatalog and CirculationDesk pair."""
    catalog = BookCatalog()
    desk = CirculationDesk(catalog)
    return catalog, desk
'''

    lib_test_py = '''"""Requirement-traced tests for the Library Management System."""

import pytest
from src.main import create_library_system


def test_r001_add_books_and_duplicate_rejected():
    """[R-001] Adding a book stores metadata and rejects duplicates."""
    catalog, _ = create_library_system()
    rec = catalog.add_book("B-1", "Clean Architecture", "Robert Martin")
    assert rec.title == "Clean Architecture"
    assert rec.issued_to is None

    with pytest.raises(ValueError):
        catalog.add_book("B-1", "Clean Architecture", "Robert Martin")


def test_r002_search_books():
    """[R-002] Searching matches books by title or author substring."""
    catalog, _ = create_library_system()
    catalog.add_book("B-1", "Fluent Python", "Luciano Ramalho")
    catalog.add_book("B-2", "Design Patterns", "Erich Gamma")

    by_title = catalog.search_books("python")
    assert [b.book_id for b in by_title] == ["B-1"]
    by_author = catalog.search_books("gamma")
    assert [b.book_id for b in by_author] == ["B-2"]


def test_r003_issue_book_and_double_issue_rejected():
    """[R-003] Issuing sets borrower and blocks issuing an already-borrowed book."""
    catalog, desk = create_library_system()
    catalog.add_book("B-1", "Refactoring", "Martin Fowler")

    issued = desk.issue_book("B-1", "Alice")
    assert issued.issued_to == "Alice"

    with pytest.raises(ValueError):
        desk.issue_book("B-1", "Bob")


def test_r004_return_book_and_non_issued_rejected():
    """[R-004] Returning clears borrower and rejects returning unissued books."""
    catalog, desk = create_library_system()
    catalog.add_book("B-1", "Domain Driven Design", "Eric Evans")
    desk.issue_book("B-1", "Alice")

    returned = desk.return_book("B-1")
    assert returned.issued_to is None

    with pytest.raises(ValueError):
        desk.return_book("B-1")
'''

    return {
        "test_a": {
            "run_id": "run_todo_flask_sqlite",
            "idea": TEST_A_IDEA,
            "project_name": "FlaskTodoSQLite",
            "marker_terms": ["flask", "sqlite", "task"],
            "forbidden_terms": ["student skill", "expense", "library", "borrow"],
            "requirements_md": (
                "# FlaskTodoSQLite Requirements\n\n"
                f"Idea: {TEST_A_IDEA}\n\n"
                "- R-001: Add Task\n- R-002: View Tasks\n- R-003: Complete Task\n- R-004: Delete Task\n"
            ),
            "requirements_json": {
                "project_name": "FlaskTodoSQLite",
                "summary": "Flask and SQLite To-Do List web application supporting task creation, viewing, completion, and deletion.",
                "requirements": [
                    {
                        "id": "R-001",
                        "title": "Add Task",
                        "description": "Allow users to add a new task stored in SQLite via POST /tasks.",
                        "priority": "P0",
                        "acceptance_criteria": [
                            "Given valid title When POST /tasks Then 201 task returned"
                        ],
                    },
                    {
                        "id": "R-002",
                        "title": "View Tasks",
                        "description": "Allow users to retrieve all tasks stored in SQLite via GET /tasks.",
                        "priority": "P0",
                        "acceptance_criteria": [
                            "Given tasks exist When GET /tasks Then JSON list returned"
                        ],
                    },
                    {
                        "id": "R-003",
                        "title": "Complete Task",
                        "description": "Allow users to mark a task complete via PATCH /tasks/{id}/complete.",
                        "priority": "P0",
                        "acceptance_criteria": [
                            "Given task id When PATCH /tasks/{id}/complete Then completed=True"
                        ],
                    },
                    {
                        "id": "R-004",
                        "title": "Delete Task",
                        "description": "Allow users to delete a task via DELETE /tasks/{id}.",
                        "priority": "P0",
                        "acceptance_criteria": [
                            "Given task id When DELETE /tasks/{id} Then task removed"
                        ],
                    },
                ],
            },
            "design_md": "# FlaskTodoSQLite Design\nFlask REST API over SQLite `tasks` table (`src/db.py`, `src/main.py`).\n",
            "manifest_json": {
                "modules": ["db", "main"],
                "files": ["src/db.py", "src/main.py", "tests/test_tasks.py"],
                "endpoints": [
                    "GET /tasks",
                    "POST /tasks",
                    "PATCH /tasks/{task_id}/complete",
                    "DELETE /tasks/{task_id}",
                ],
                "data_models": ["Task(id: int, title: str, completed: bool)"],
                "requirement_map": {
                    "R-001": ["src/db.py", "src/main.py", "tests/test_tasks.py"],
                    "R-002": ["src/db.py", "src/main.py", "tests/test_tasks.py"],
                    "R-003": ["src/db.py", "src/main.py", "tests/test_tasks.py"],
                    "R-004": ["src/db.py", "src/main.py", "tests/test_tasks.py"],
                },
            },
            "src_files": {
                "src/db.py": todo_db_py,
                "src/main.py": todo_main_py,
            },
            "test_file": "tests/test_tasks.py",
            "test_code": todo_test_py,
            "bug_file": None,
            "bug_line": None,
            "fix_line": None,
            "expected_debugging_status": "skipped",
            "review_json": {
                "verdict": "pass",
                "summary": "FlaskTodoSQLite uses parameterized SQLite queries and satisfies R-001..R-004.",
                "findings": [],
            },
            "readme_md": (
                "# FlaskTodoSQLite\n\n"
                "## Overview\nFlask and SQLite To-Do List web application to add, view, complete, and delete tasks.\n\n"
                "## Key Features\n- Add tasks (`POST /tasks`)\n- View tasks (`GET /tasks`)\n"
                "- Complete tasks (`PATCH /tasks/<id>/complete`)\n- Delete tasks (`DELETE /tasks/<id>`)\n\n"
                "## Technology Stack\n- Python 3.12\n- Flask\n- SQLite\n\n"
                "## Setup\n`pip install -r requirements.txt`\n\n"
                "## Usage\nRun `flask --app src.main run`.\n\n"
                "## Tests\nRun `pytest`.\n\n"
                "## Project Structure\n- `src/db.py`\n- `src/main.py`\n- `tests/test_tasks.py`\n\n"
                "## Requirements Traceability\nR-001, R-002, R-003, R-004 covered in `tests/test_tasks.py`.\n"
            ),
            "arch_md": "# FlaskTodoSQLite Architecture\nSQLite database layer (`src/db.py`) backing Flask endpoints (`src/main.py`).\n",
        },
        "test_b": {
            "run_id": "run_expense_tracker_sqlite",
            "idea": TEST_B_IDEA,
            "project_name": "ExpenseTrackerSQLite",
            "marker_terms": ["expense", "category", "sqlite"],
            "forbidden_terms": ["student skill", "flask", "todo", "library"],
            "requirements_md": (
                "# ExpenseTrackerSQLite Requirements\n\n"
                f"Idea: {TEST_B_IDEA}\n\n"
                "- R-001: Add Expense\n- R-002: Categorize Expense\n"
                "- R-003: View Total Spending\n- R-004: Category-wise Summary\n"
            ),
            "requirements_json": {
                "project_name": "ExpenseTrackerSQLite",
                "summary": "Python and SQLite Expense Tracker supporting categorized expense recording and summaries.",
                "requirements": [
                    {
                        "id": "R-001",
                        "title": "Add Expense",
                        "description": "Add validated positive expense entries to SQLite.",
                        "priority": "P0",
                        "acceptance_criteria": [
                            "Given positive expense When added Then persisted in SQLite"
                        ],
                    },
                    {
                        "id": "R-002",
                        "title": "Categorize Expenses",
                        "description": "Assign and normalize expense categories.",
                        "priority": "P0",
                        "acceptance_criteria": [
                            "Given category When stored Then category preserved"
                        ],
                    },
                    {
                        "id": "R-003",
                        "title": "View Total Spending",
                        "description": "Calculate cumulative spending across all expenses.",
                        "priority": "P0",
                        "acceptance_criteria": [
                            "Given expenses When total requested Then sum returned"
                        ],
                    },
                    {
                        "id": "R-004",
                        "title": "Category-wise Summary",
                        "description": "Aggregate spending totals grouped per category.",
                        "priority": "P0",
                        "acceptance_criteria": [
                            "Given multi-entry categories When summarized Then per-category sums match"
                        ],
                    },
                ],
            },
            "design_md": "# ExpenseTrackerSQLite Design\nSQLite store (`src/db.py`), tracker domain logic (`src/tracker.py`), entrypoint (`src/main.py`).\n",
            "manifest_json": {
                "modules": ["db", "tracker", "main"],
                "files": ["src/db.py", "src/tracker.py", "src/main.py", "tests/test_expenses.py"],
                "endpoints": [],
                "data_models": ["Expense(id: int, description: str, category: str, amount: float)"],
                "requirement_map": {
                    "R-001": ["src/db.py", "src/tracker.py", "tests/test_expenses.py"],
                    "R-002": ["src/tracker.py", "tests/test_expenses.py"],
                    "R-003": ["src/tracker.py", "tests/test_expenses.py"],
                    "R-004": ["src/tracker.py", "tests/test_expenses.py"],
                },
            },
            "src_files": {
                "src/db.py": exp_db_py,
                "src/tracker.py": exp_tracker_buggy,
                "src/main.py": exp_main_py,
            },
            "test_file": "tests/test_expenses.py",
            "test_code": exp_test_py,
            "bug_file": "src/tracker.py",
            "bug_line": exp_bug_line,
            "fix_line": exp_fix_line,
            "expected_debugging_status": "completed",
            "review_json": {
                "verdict": "pass",
                "summary": "ExpenseTrackerSQLite verified with parameterized SQLite and category aggregation fix.",
                "findings": [],
            },
            "readme_md": (
                "# ExpenseTrackerSQLite\n\n"
                "## Overview\nPython and SQLite Expense Tracker for recording expenses, categorizing spending, and viewing totals.\n\n"
                "## Key Features\n- Add expenses\n- Categorize expenses\n- View total spending\n- Category-wise summary\n\n"
                "## Technology Stack\n- Python 3.12\n- SQLite (`sqlite3`)\n\n"
                "## Setup\nNo external packages required; run with Python 3.12.\n\n"
                "## Usage\nImport `create_tracker` from `src.main`.\n\n"
                "## Tests\nRun `pytest`.\n\n"
                "## Project Structure\n- `src/db.py`\n- `src/tracker.py`\n- `src/main.py`\n- `tests/test_expenses.py`\n\n"
                "## Requirements Traceability\nR-001..R-004 covered in `tests/test_expenses.py`.\n"
            ),
            "arch_md": "# ExpenseTrackerSQLite Architecture\nLayered SQLite storage (`src/db.py`) and aggregation logic (`src/tracker.py`).\n",
        },
        "test_c": {
            "run_id": "run_library_mgmt_sys",
            "idea": TEST_C_IDEA,
            "project_name": "LibraryManagementSystem",
            "marker_terms": ["library", "book", "issue", "return"],
            "forbidden_terms": ["student skill", "flask", "expense", "todo"],
            "requirements_md": (
                "# LibraryManagementSystem Requirements\n\n"
                f"Idea: {TEST_C_IDEA}\n\n"
                "- R-001: Add Books\n- R-002: Search Books\n"
                "- R-003: Issue Books\n- R-004: Return Books\n"
            ),
            "requirements_json": {
                "project_name": "LibraryManagementSystem",
                "summary": "Library Management System supporting book cataloging, search, issuing, and returning.",
                "requirements": [
                    {
                        "id": "R-001",
                        "title": "Add Books",
                        "description": "Register new books in the library catalog.",
                        "priority": "P0",
                        "acceptance_criteria": [
                            "Given book metadata When added Then stored as available"
                        ],
                    },
                    {
                        "id": "R-002",
                        "title": "Search Books",
                        "description": "Search catalog books by title or author.",
                        "priority": "P0",
                        "acceptance_criteria": [
                            "Given query When searched Then matching books returned"
                        ],
                    },
                    {
                        "id": "R-003",
                        "title": "Issue Books",
                        "description": "Issue available books to a borrower and prevent double-issue.",
                        "priority": "P0",
                        "acceptance_criteria": [
                            "Given available book When issued Then borrower recorded"
                        ],
                    },
                    {
                        "id": "R-004",
                        "title": "Return Books",
                        "description": "Accept returned books and clear borrower assignment.",
                        "priority": "P0",
                        "acceptance_criteria": [
                            "Given issued book When returned Then marked available"
                        ],
                    },
                ],
            },
            "design_md": "# LibraryManagementSystem Design\nCatalog (`src/catalog.py`) and circulation (`src/circulation.py`) facade.\n",
            "manifest_json": {
                "modules": ["catalog", "circulation", "main"],
                "files": [
                    "src/catalog.py",
                    "src/circulation.py",
                    "src/main.py",
                    "tests/test_library.py",
                ],
                "endpoints": [],
                "data_models": [
                    "BookRecord(book_id: str, title: str, author: str, issued_to: str | None)"
                ],
                "requirement_map": {
                    "R-001": ["src/catalog.py", "tests/test_library.py"],
                    "R-002": ["src/catalog.py", "tests/test_library.py"],
                    "R-003": ["src/circulation.py", "tests/test_library.py"],
                    "R-004": ["src/circulation.py", "tests/test_library.py"],
                },
            },
            "src_files": {
                "src/catalog.py": lib_catalog_py,
                "src/circulation.py": lib_circ_py,
                "src/main.py": lib_main_py,
            },
            "test_file": "tests/test_library.py",
            "test_code": lib_test_py,
            "bug_file": None,
            "bug_line": None,
            "fix_line": None,
            "expected_debugging_status": "skipped",
            "review_json": {
                "verdict": "pass",
                "summary": "LibraryManagementSystem cleanly separates catalog and circulation concerns for R-001..R-004.",
                "findings": [],
            },
            "readme_md": (
                "# LibraryManagementSystem\n\n"
                "## Overview\nPython Library Management System to add, search, issue, and return books.\n\n"
                "## Key Features\n- Add books\n- Search books\n- Issue books\n- Return books\n\n"
                "## Technology Stack\n- Python 3.12\n\n"
                "## Setup\nNo external packages required; uses Python 3.12 standard library.\n\n"
                "## Usage\nCall `create_library_system()` from `src.main`.\n\n"
                "## Tests\nRun `pytest`.\n\n"
                "## Project Structure\n- `src/catalog.py`\n- `src/circulation.py`\n- `src/main.py`\n- `tests/test_library.py`\n\n"
                "## Requirements Traceability\nR-001..R-004 covered in `tests/test_library.py`.\n"
            ),
            "arch_md": "# LibraryManagementSystem Architecture\nCatalog storage (`src/catalog.py`) + circulation service (`src/circulation.py`).\n",
        },
    }


class ScriptedDomainLLM:
    """Deterministic mocked LLM client driving all 7 real DevFactory agents per project spec."""

    def __init__(self, spec: dict[str, Any]) -> None:
        self.spec = spec
        self.model_name = DEFAULT_MODEL
        self.captured_prompts: dict[str, list[str]] = {
            "requirements": [],
            "design": [],
            "development": [],
            "testing": [],
            "debugging": [],
            "review": [],
            "documentation": [],
        }

    def format_tool_schema(self, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return []

    def chat(self, messages: list[dict[str, Any]], **_kwargs: Any) -> LLMResponse:
        system_msg = str(messages[0].get("content", "")) if messages else ""
        first_user = next(
            (str(m.get("content", "")) for m in messages if m.get("role") == "user"), ""
        )
        tool_count = sum(1 for m in messages if m.get("role") == "tool")

        # 1. Requirements stage
        if "Produce requirements for product idea:" in first_user:
            self.captured_prompts["requirements"].append(first_user)
            if tool_count == 0:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="tc_req_md",
                            tool_name="create_file",
                            arguments={
                                "filename": "artifacts/requirements.md",
                                "content": self.spec["requirements_md"],
                                "overwrite": True,
                            },
                        )
                    ],
                    prompt_tokens=30,
                    completion_tokens=40,
                )
            return LLMResponse(
                content=json.dumps(self.spec["requirements_json"]),
                prompt_tokens=40,
                completion_tokens=60,
            )

        # 2. Design stage
        if "Create technical design and manifest for:" in first_user:
            self.captured_prompts["design"].append(first_user)
            if tool_count == 0:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="tc_des_md",
                            tool_name="create_file",
                            arguments={
                                "filename": "artifacts/design.md",
                                "content": self.spec["design_md"],
                                "overwrite": True,
                            },
                        )
                    ],
                    prompt_tokens=35,
                    completion_tokens=45,
                )
            return LLMResponse(
                content=json.dumps(self.spec["manifest_json"]),
                prompt_tokens=40,
                completion_tokens=60,
            )

        # 3. Development stage
        m_dev = re.search(r"Implement source module '([^']+)'", first_user)
        if m_dev:
            target_file = m_dev.group(1).replace("\\", "/")
            self.captured_prompts["development"].append(first_user)
            if tool_count == 0:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id=f"tc_dev_{target_file}",
                            tool_name="create_file",
                            arguments={
                                "filename": target_file,
                                "content": self.spec["src_files"][target_file],
                                "overwrite": True,
                            },
                        )
                    ],
                    prompt_tokens=40,
                    completion_tokens=80,
                )
            return LLMResponse(
                content=f"Created {target_file}.", prompt_tokens=20, completion_tokens=15
            )

        # 4. Testing stage
        if "Author comprehensive pytest tests" in first_user:
            self.captured_prompts["testing"].append(first_user)
            if tool_count == 0:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="tc_tst_create",
                            tool_name="create_file",
                            arguments={
                                "filename": self.spec["test_file"],
                                "content": self.spec["test_code"],
                                "overwrite": True,
                            },
                        )
                    ],
                    prompt_tokens=45,
                    completion_tokens=90,
                )
            return LLMResponse(
                content=f"Authored {self.spec['test_file']}.",
                prompt_tokens=20,
                completion_tokens=15,
            )

        # 5. Debugging stage
        if "Diagnose and fix the following" in first_user:
            self.captured_prompts["debugging"].append(first_user)
            if tool_count == 0 and self.spec.get("bug_file"):
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="tc_dbg_edit",
                            tool_name="edit_file",
                            arguments={
                                "filename": self.spec["bug_file"],
                                "old_text": self.spec["bug_line"],
                                "new_text": self.spec["fix_line"],
                            },
                        )
                    ],
                    prompt_tokens=40,
                    completion_tokens=40,
                )
            return LLMResponse(content="Patched defect.", prompt_tokens=20, completion_tokens=15)

        # 6. Review stage
        if (
            "read-only correctness, security, maintainability" in first_user
            or "Reviewer" in system_msg
        ):
            self.captured_prompts["review"].append(first_user)
            return LLMResponse(
                content=json.dumps(self.spec["review_json"]),
                prompt_tokens=35,
                completion_tokens=45,
            )

        # 7. Documentation stage
        if "Generate accurate documentation for project" in first_user:
            self.captured_prompts["documentation"].append(first_user)
            if tool_count == 0:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="tc_doc_readme",
                            tool_name="create_file",
                            arguments={
                                "filename": "README.md",
                                "content": self.spec["readme_md"],
                                "overwrite": True,
                            },
                        )
                    ],
                    prompt_tokens=30,
                    completion_tokens=50,
                )
            if tool_count == 1:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="tc_doc_arch",
                            tool_name="create_file",
                            arguments={
                                "filename": "docs/ARCHITECTURE.md",
                                "content": self.spec["arch_md"],
                                "overwrite": True,
                            },
                        )
                    ],
                    prompt_tokens=25,
                    completion_tokens=35,
                )
            return LLMResponse(
                content="Documentation complete.", prompt_tokens=15, completion_tokens=10
            )

        raise AssertionError(f"Unexpected LLM prompt: {first_user[:200]}")


def run_verified_project(
    base_dir: Path, spec: dict[str, Any]
) -> tuple[Any, ScriptedDomainLLM, ArtifactStore]:
    """Execute the full 7-stage FactoryPipeline on `spec` using offline env Python for G3 venv checks."""
    project_root = Path(__file__).resolve().parent.parent
    store = ArtifactStore(run_id=spec["run_id"], base_dir=base_dir)
    el = EventLogger(run_id=spec["run_id"], base_dir=base_dir)
    llm = ScriptedDomainLLM(spec)

    def _offline_env_python(project_dir: Path, req_file: Path):
        raw_text = (
            req_file.read_text(encoding="utf-8", errors="replace") if req_file.exists() else ""
        )
        specs, errs = validate_requirements_lines(raw_text)
        if errs:
            return False, "; ".join(errs), Path(sys.executable), specs
        return True, None, Path(sys.executable), specs

    with patch(
        "devfactory.orchestrator.gates._ensure_and_install_venv", side_effect=_offline_env_python
    ):
        pipeline = FactoryPipeline(
            config=PipelineConfig(
                idea=spec["idea"],
                run_id=spec["run_id"],
                use_stage_routing=False,
                max_debug_cycles=2,
            ),
            store=store,
            event_logger=el,
            llm_client=llm,
            app_config=_make_cfg(store.project_dir, project_root),
        )
        state = pipeline.run()

    return state, llm, store


def test_complete_seven_stage_verification_across_three_distinct_projects(tmp_path):
    """
    Verify Tests A (Flask+SQLite Todo), B (Python+SQLite Expense Tracker with Debugger loop),
    and C (Library Management System) end-to-end through all 7 real agents, gates G1-G6,
    real pytest execution, runtime Flask route verification, and strict cross-run isolation.
    """
    base_dir = tmp_path / "runs"
    specs = get_project_specs()

    completed_artifacts: dict[str, str] = {}

    for key in ("test_a", "test_b", "test_c"):
        spec = specs[key]
        state, llm, store = run_verified_project(base_dir, spec)

        # 1-2. Independent run & exact project idea stored in state.json
        assert state.run_id == spec["run_id"]
        assert state.idea == spec["idea"]
        assert state.status == "completed", (
            f"{key} failed: stages={ {k: v.error for k, v in state.stages.items()} }"
        )
        saved_state = json.loads((store.run_dir / "state.json").read_text(encoding="utf-8"))
        assert saved_state["idea"] == spec["idea"]
        assert state.stages["debugging"].status == spec["expected_debugging_status"]

        vs = state.get_validation_status()
        assert vs["artifacts_generated"] is True
        assert vs["startup_verified"] is True
        assert vs["tests_passed"] is True
        assert vs["fully_validated"] is True
        assert vs["verdict_label"] == "FULLY VALIDATED"

        # 3. Project-specific requirements
        req_json = json.loads(
            (store.artifacts_dir / "requirements.json").read_text(encoding="utf-8")
        )
        assert req_json["project_name"] == spec["project_name"]
        assert len(req_json["requirements"]) == 4

        # 4-5. Project-specific design & manifest modules/files
        man_json = json.loads((store.artifacts_dir / "manifest.json").read_text(encoding="utf-8"))
        assert man_json["modules"] == spec["manifest_json"]["modules"]
        assert man_json["files"] == spec["manifest_json"]["files"]

        # 6. Development generated all manifest source files
        for rel_src in spec["src_files"]:
            assert (store.project_dir / rel_src).is_file()

        # 7. Testing ran real pytest & achieved passing test report
        assert (store.project_dir / spec["test_file"]).is_file()
        test_rep = json.loads(
            (store.artifacts_dir / "test_report.json").read_text(encoding="utf-8")
        )
        assert test_rep["total"] == 4
        assert test_rep["passed"] == 4
        assert test_rep["failed"] == 0
        assert test_rep["coverage"] >= 80.0

        # 8. Debugging verification (Test B must receive real AssertionError traceback & patch bug)
        if key == "test_b":
            assert len(llm.captured_prompts["debugging"]) >= 1
            dbg_prompt = llm.captured_prompts["debugging"][0]
            assert "test_r004_category_wise_summary" in dbg_prompt
            assert "AssertionError" in dbg_prompt
            assert "Expense Tracker" in dbg_prompt and "get_category_summary" in dbg_prompt
            patched_tracker = (store.project_dir / "src" / "tracker.py").read_text(encoding="utf-8")
            assert spec["fix_line"] in patched_tracker
            assert spec["bug_line"] not in patched_tracker
        else:
            assert len(llm.captured_prompts["debugging"]) == 0

        # 9. Review evaluated generated project with zero critical/major defects
        rev_json = json.loads((store.artifacts_dir / "review.json").read_text(encoding="utf-8"))
        assert rev_json["verdict"] == "pass"
        assert len(llm.captured_prompts["review"]) == 1
        assert spec["idea"] in llm.captured_prompts["review"][0]

        # 10. Documentation matches exact project
        readme_text = (store.project_dir / "README.md").read_text(encoding="utf-8")
        assert spec["project_name"] in readme_text
        for term in spec["marker_terms"]:
            assert term in readme_text.lower()

        # Traceability & Run Report generated
        trace_json = json.loads(
            (store.artifacts_dir / "traceability.json").read_text(encoding="utf-8")
        )
        assert len(trace_json) == 4
        assert all(row["status"] == "PASSED" for row in trace_json)
        assert all(row["tests"] and row["source_files"] for row in trace_json)
        run_report = (store.run_dir / "RUN_REPORT.md").read_text(encoding="utf-8")
        assert "FULLY VALIDATED" in run_report

        # 12. Zero cross-project or hardcoded Student Skill leakage anywhere in run artifacts
        bundle = "\n".join(
            [
                saved_state["idea"],
                json.dumps(req_json),
                json.dumps(man_json),
                *((store.project_dir / sf).read_text(encoding="utf-8") for sf in spec["src_files"]),
                (store.project_dir / spec["test_file"]).read_text(encoding="utf-8"),
                readme_text,
                run_report,
            ]
        ).lower()
        for bad in spec["forbidden_terms"]:
            assert bad not in bundle, f"Unexpected term '{bad}' leaked into {spec['run_id']}"
        completed_artifacts[key] = bundle

    # Explicit cross-run workspace isolation check
    todo_dir = base_dir / specs["test_a"]["run_id"]
    exp_dir = base_dir / specs["test_b"]["run_id"]
    lib_dir = base_dir / specs["test_c"]["run_id"]
    assert not (todo_dir / "project" / "src" / "tracker.py").exists()
    assert not (exp_dir / "project" / "src" / "catalog.py").exists()
    assert not (lib_dir / "project" / "src" / "db.py").exists()
    assert (
        completed_artifacts["test_a"]
        != completed_artifacts["test_b"]
        != completed_artifacts["test_c"]
    )
