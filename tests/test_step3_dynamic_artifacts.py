"""
tests/test_step3_dynamic_artifacts.py
=====================================
Deterministic end-to-end verification across four distinct project ideas & tech stacks
(zero live Groq calls; real 7-stage FactoryPipeline, real agents, real G1-G6 gates,
real run_tests() execution, real ReviewAgent, DocumenterAgent, and Traceability):

1. Personal Habit Tracker using Python and SQLite (CLI + sqlite3).
2. Online Bookstore Management System (FastAPI + Pydantic + sqlite3).
3. To-Do List application using Flask and SQLite (Flask + sqlite3).
4. Event Metrics Aggregator using FastAPI and In-Memory Ring Buffer (FastAPI + collections.deque).

Also verifies stale-artifact rejection, missing markdown rejection, review checks
for dependencies/test quality, and traceability completeness.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

from agent.llm_client import LLMResponse, ToolCallRequest
from config import DEFAULT_MODEL, Config
from devfactory.agents.base import AgentContext
from devfactory.agents.design import create_design_agent
from devfactory.agents.requirements import create_requirements_agent
from devfactory.agents.review import perform_static_code_review
from devfactory.artifacts.store import ArtifactStore
from devfactory.observability.events import EventLogger
from devfactory.orchestrator.gates import evaluate_gate_g1, validate_requirements_lines
from devfactory.orchestrator.pipeline import FactoryPipeline, PipelineConfig
from devfactory.orchestrator.traceability import build_traceability_matrix


def _make_cfg(workspace_dir: Path, project_root: Path) -> Config:
    return Config(
        groq_api_key="gsk_mock_step3_dynamic_1234567890",
        model_name=DEFAULT_MODEL,
        max_iterations=10,
        execution_timeout_seconds=30,
        require_user_approval=False,
        workspace_dir=workspace_dir,
        project_root=project_root,
        max_tool_output_chars=12000,
        max_history_messages=20,
    )


def _four_project_specs() -> list[dict[str, Any]]:
    # ------------------------------------------------------------------
    # 1. Personal Habit Tracker (Python CLI + SQLite)
    # ------------------------------------------------------------------
    habit_models_py = '''"""Domain models for Habit Tracker."""

from dataclasses import dataclass


@dataclass
class HabitItem:
    """Represents a personal habit."""

    id: int | None
    name: str
'''
    habit_tracker_py = '''"""SQLite habit persistence and streak calculation."""

import sqlite3
from pathlib import Path


def init_habit_db(db_path: str | Path) -> None:
    """Create habits and completions tables."""
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS habits (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL UNIQUE)"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS habit_logs (id INTEGER PRIMARY KEY AUTOINCREMENT, habit_id INTEGER NOT NULL, day TEXT NOT NULL)"
        )
        conn.commit()


def create_habit(db_path: str | Path, name: str) -> int:
    """Create a habit and return its ID."""
    clean = name.strip()
    if not clean:
        raise ValueError("Habit name cannot be empty.")
    init_habit_db(db_path)
    with sqlite3.connect(str(db_path)) as conn:
        cur = conn.execute("INSERT INTO habits (name) VALUES (?)", (clean,))
        conn.commit()
        return int(cur.lastrowid)


def log_habit_day(db_path: str | Path, habit_id: int, day: str) -> None:
    """Record a daily completion."""
    init_habit_db(db_path)
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute("INSERT INTO habit_logs (habit_id, day) VALUES (?, ?)", (habit_id, day))
        conn.commit()


def get_habit_count(db_path: str | Path) -> int:
    """Count total habits."""
    init_habit_db(db_path)
    with sqlite3.connect(str(db_path)) as conn:
        row = conn.execute("SELECT COUNT(*) FROM habits").fetchone()
        return int(row[0])
'''
    habit_test_py = '''"""Requirement-traced tests for Habit Tracker."""

from src.models import HabitItem
from src.tracker import create_habit, get_habit_count, log_habit_day


def test_r001_create_habit(tmp_path):
    """[R-001] Create habit persists in SQLite."""
    db = tmp_path / "habits.db"
    hid = create_habit(db, "Meditate")
    assert hid == 1
    item = HabitItem(id=hid, name="Meditate")
    assert item.name == "Meditate"


def test_r002_log_habit_completion(tmp_path):
    """[R-002] Record daily completion updates stored logs."""
    db = tmp_path / "habits.db"
    hid = create_habit(db, "Exercise")
    log_habit_day(db, hid, "2026-12-03")
    assert get_habit_count(db) == 1


def test_r003_habit_query_latency(tmp_path):
    """[R-003] Habit count remains fast on populated SQLite DB."""
    db = tmp_path / "habits.db"
    for i in range(20):
        create_habit(db, f"Habit_{i}")
    assert get_habit_count(db) == 20
'''

    # ------------------------------------------------------------------
    # 2. Online Bookstore Management System (FastAPI + SQLite)
    # ------------------------------------------------------------------
    book_main_py = '''"""FastAPI Online Bookstore Management API."""

import os
import sqlite3
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="OnlineBookstoreAPI")


class BookCreate(BaseModel):
    """Payload for adding a book."""

    title: str
    category: str
    stock: int = 1


def _conn() -> sqlite3.Connection:
    db_file = os.getenv("BOOKSTORE_DB_PATH", "bookstore.db")
    conn = sqlite3.connect(db_file)
    conn.row_factory = sqlite3.Row
    conn.execute(
        "CREATE TABLE IF NOT EXISTS books (id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL, category TEXT NOT NULL, stock INTEGER NOT NULL)"
    )
    conn.commit()
    return conn


@app.post("/books", status_code=201)
def add_book(payload: BookCreate) -> dict:
    """Create a catalog book."""
    with _conn() as conn:
        cur = conn.execute(
            "INSERT INTO books (title, category, stock) VALUES (?, ?, ?)",
            (payload.title, payload.category, payload.stock),
        )
        conn.commit()
        return {
            "id": int(cur.lastrowid),
            "title": payload.title,
            "category": payload.category,
            "stock": payload.stock,
        }


@app.get("/books")
def list_books(category: str | None = None) -> dict:
    """Browse books optionally filtered by category."""
    with _conn() as conn:
        if category:
            rows = conn.execute("SELECT id, title, category, stock FROM books WHERE category = ?", (category,)).fetchall()
        else:
            rows = conn.execute("SELECT id, title, category, stock FROM books").fetchall()
        return {"books": [dict(r) for r in rows]}


@app.post("/books/{book_id}/purchase")
def purchase_book(book_id: int) -> dict:
    """Decrement stock when purchasing a book."""
    with _conn() as conn:
        row = conn.execute("SELECT stock FROM books WHERE id = ?", (book_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Book not found")
        if int(row["stock"]) <= 0:
            raise HTTPException(status_code=400, detail="Out of stock")
        conn.execute("UPDATE books SET stock = stock - 1 WHERE id = ?", (book_id,))
        conn.commit()
        return {"purchased": True, "book_id": book_id}
'''
    book_test_py = '''"""Requirement-traced tests for Online Bookstore."""

import pytest
from fastapi import HTTPException
from src.main import BookCreate, add_book, list_books, purchase_book


def test_r001_add_and_browse_books(tmp_path, monkeypatch):
    """[R-001] Admins add books and customers browse catalog by category."""
    monkeypatch.setenv("BOOKSTORE_DB_PATH", str(tmp_path / "books.db"))
    created = add_book(BookCreate(title="Clean Code", category="Tech", stock=3))
    assert created["title"] == "Clean Code"
    assert created["stock"] == 3
    listed = list_books(category="Tech")
    assert listed["books"][0]["title"] == "Clean Code"


def test_r002_purchase_book_decrements_stock(tmp_path, monkeypatch):
    """[R-002] Purchasing a book decrements available stock."""
    monkeypatch.setenv("BOOKSTORE_DB_PATH", str(tmp_path / "books_buy.db"))
    bid = add_book(BookCreate(title="Dune", category="SciFi", stock=1))["id"]
    buy = purchase_book(bid)
    assert buy["purchased"] is True
    assert list_books(category="SciFi")["books"][0]["stock"] == 0


def test_r003_bookstore_missing_book_returns_404(tmp_path, monkeypatch):
    """[R-003] Missing book raises HTTPException 404."""
    monkeypatch.setenv("BOOKSTORE_DB_PATH", str(tmp_path / "books_404.db"))
    with pytest.raises(HTTPException) as exc:
        purchase_book(999)
    assert exc.value.status_code == 404
'''

    # ------------------------------------------------------------------
    # 3. To-Do List application using Flask and SQLite
    # ------------------------------------------------------------------
    todo_main_py = '''"""Flask To-Do List application backed by SQLite."""

import os
import sqlite3
from flask import Flask, jsonify, request


def create_app(db_path: str | None = None) -> Flask:
    """Build Flask app."""
    app = Flask(__name__)
    app.config["DB"] = db_path or os.getenv("TODO_DB_PATH", "todo_list.db")

    def _init():
        with sqlite3.connect(app.config["DB"]) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS todos (id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL, done INTEGER DEFAULT 0)"
            )
            conn.commit()

    _init()

    @app.route("/todos", methods=["POST"])
    def add_todo():
        """Create a new to-do task."""
        data = request.get_json(silent=True) or {}
        title = str(data.get("title", "")).strip()
        if not title:
            return jsonify({"error": "empty title"}), 400
        with sqlite3.connect(app.config["DB"]) as conn:
            cur = conn.execute("INSERT INTO todos (title, done) VALUES (?, 0)", (title,))
            conn.commit()
            return jsonify({"id": int(cur.lastrowid), "title": title, "done": False}), 201

    @app.route("/todos", methods=["GET"])
    def list_todos():
        """List all to-do tasks."""
        with sqlite3.connect(app.config["DB"]) as conn:
            rows = conn.execute("SELECT id, title, done FROM todos").fetchall()
            return jsonify({"todos": [{"id": r[0], "title": r[1], "done": bool(r[2])} for r in rows]}), 200

    return app


app = create_app()
'''
    todo_test_py = '''"""Requirement-traced tests for Flask To-Do List."""

from src.main import create_app


def test_r001_add_todo(tmp_path):
    """[R-001] Create a to-do task via Flask endpoint."""
    client = create_app(str(tmp_path / "todo.db")).test_client()
    res = client.post("/todos", json={"title": "Pay bills"})
    assert res.status_code == 201
    assert res.get_json()["title"] == "Pay bills"


def test_r002_list_todos(tmp_path):
    """[R-002] Retrieve persisted to-do tasks."""
    client = create_app(str(tmp_path / "todo2.db")).test_client()
    client.post("/todos", json={"title": "Buy coffee"})
    res = client.get("/todos")
    assert res.status_code == 200
    assert len(res.get_json()["todos"]) == 1
'''

    # ------------------------------------------------------------------
    # 4. Event Metrics Aggregator (FastAPI + In-Memory Ring Buffer)
    # ------------------------------------------------------------------
    metrics_buffer_py = '''"""In-memory ring buffer for real-time telemetry events."""

from collections import deque


class RingBufferStore:
    """Fixed-capacity ring buffer storing telemetry metrics."""

    def __init__(self, maxlen: int = 100) -> None:
        self._buf: deque[dict] = deque(maxlen=maxlen)

    def push(self, source: str, value: float) -> dict:
        """Append event and return stored entry."""
        item = {"source": source, "value": float(value)}
        self._buf.append(item)
        return item

    def stats(self) -> dict:
        """Compute aggregate count and average."""
        count = len(self._buf)
        avg = (sum(x["value"] for x in self._buf) / count) if count else 0.0
        return {"count": count, "average": round(avg, 3)}
'''
    metrics_main_py = '''"""FastAPI entrypoint for Event Metrics Aggregator."""

from fastapi import FastAPI
from pydantic import BaseModel
from src.buffer import RingBufferStore

app = FastAPI(title="EventMetricsAggregator")
store = RingBufferStore(maxlen=50)


class MetricEvent(BaseModel):
    """Telemetry payload."""

    source: str
    value: float


@app.post("/events", status_code=201)
def ingest_event(payload: MetricEvent) -> dict:
    """Ingest a telemetry metric event into the ring buffer."""
    return store.push(payload.source, payload.value)


@app.get("/events/stats")
def get_stats() -> dict:
    """Return aggregated telemetry statistics."""
    return store.stats()
'''
    metrics_test_py = '''"""Requirement-traced tests for Event Metrics Aggregator."""

from src.main import MetricEvent, get_stats, ingest_event, store


def test_r001_ingest_metric_event():
    """[R-001] Ingesting telemetry event stores it in the ring buffer."""
    store._buf.clear()
    res = ingest_event(MetricEvent(source="cpu", value=42.5))
    assert res["source"] == "cpu"
    assert res["value"] == 42.5


def test_r002_get_event_stats():
    """[R-002] Aggregated stats return accurate count and average."""
    store._buf.clear()
    ingest_event(MetricEvent(source="mem", value=10.0))
    ingest_event(MetricEvent(source="mem", value=30.0))
    stats = get_stats()
    assert stats["count"] == 2
    assert stats["average"] == 20.0
'''

    return [
        {
            "run_id": "step3_habit_tracker",
            "idea": "Personal Habit Tracker using Python and SQLite.",
            "project_name": "PersonalHabitTracker",
            "expected_terms": ["habit", "sqlite"],
            "forbidden_terms": ["bookstore", "ring buffer", "todo"],
            "requirements_md": "# Personal Habit Tracker\nTracks daily habits and streaks in SQLite.\n",
            "requirements_json": {
                "project_name": "PersonalHabitTracker",
                "summary": "CLI habit tracker storing daily habits and completions in SQLite.",
                "target_audience": "Individuals tracking daily habits.",
                "constraints": ["Python 3.10+", "Local SQLite only"],
                "assumptions": ["Single local user"],
                "requirements": [
                    {
                        "id": "R-001",
                        "title": "Create Habit",
                        "description": "Create new habit in SQLite",
                        "priority": "P0",
                        "acceptance_criteria": ["Given name When created Then stored in SQLite."],
                    },
                    {
                        "id": "R-002",
                        "title": "Log Habit Completion",
                        "description": "Log daily completion",
                        "priority": "P0",
                        "acceptance_criteria": ["Given habit When logged Then completion recorded."],
                    },
                ],
                "non_functional_requirements": [
                    {
                        "id": "R-003",
                        "title": "Habit Query Latency",
                        "description": "Query remains fast",
                        "priority": "P1",
                        "acceptance_criteria": ["Given 20 habits When queried Then returns 20."],
                    }
                ],
            },
            "design_md": "# PersonalHabitTracker Design\nLayered SQLite models and tracker module.\n",
            "manifest_json": {
                "modules": ["models", "tracker"],
                "files": ["src/models.py", "src/tracker.py", "tests/test_tracker.py"],
                "endpoints": [],
                "data_models": ["HabitItem(id: int, name: str)"],
                "requirement_map": {
                    "R-001": ["src/models.py", "src/tracker.py", "tests/test_tracker.py"],
                    "R-002": ["src/tracker.py", "tests/test_tracker.py"],
                    "R-003": ["src/tracker.py", "tests/test_tracker.py"],
                },
            },
            "src_code": {"src/models.py": habit_models_py, "src/tracker.py": habit_tracker_py},
            "test_file": "tests/test_tracker.py",
            "test_code": habit_test_py,
            "readme_md": "# PersonalHabitTracker\n## Setup\n`pip install -r requirements.txt`\n## Usage\nTrack habits in SQLite.\n## Tests\n`pytest`\n",
            "arch_md": "# Architecture\nSQLite-backed `src/models.py` and `src/tracker.py`.\n",
        },
        {
            "run_id": "step3_online_bookstore",
            "idea": "Online Bookstore Management System.",
            "project_name": "OnlineBookstoreManagement",
            "expected_terms": ["bookstore", "books"],
            "forbidden_terms": ["habit", "ring buffer", "todo"],
            "requirements_md": "# Online Bookstore Management System\nREST API for browsing and purchasing books.\n",
            "requirements_json": {
                "project_name": "OnlineBookstoreManagement",
                "summary": "FastAPI bookstore management service for browsing and purchasing books.",
                "target_audience": "Bookstore shoppers and admins.",
                "constraints": ["FastAPI REST API", "SQLite persistence"],
                "assumptions": ["Admin adds catalog stock"],
                "requirements": [
                    {
                        "id": "R-001",
                        "title": "Add and Browse Books",
                        "description": "Add books and filter by category",
                        "priority": "P0",
                        "acceptance_criteria": ["Given category When GET /books Then matching books returned."],
                    },
                    {
                        "id": "R-002",
                        "title": "Purchase Book",
                        "description": "Decrement stock on purchase",
                        "priority": "P0",
                        "acceptance_criteria": ["Given stock>0 When purchased Then stock decreases."],
                    },
                ],
                "non_functional_requirements": [
                    {
                        "id": "R-003",
                        "title": "Bookstore Error Handling",
                        "description": "Return 404 for missing book IDs",
                        "priority": "P1",
                        "acceptance_criteria": ["Given missing book When purchased Then 404 returned."],
                    }
                ],
            },
            "design_md": "# OnlineBookstoreManagement Design\nFastAPI service with SQLite books table.\n",
            "manifest_json": {
                "modules": ["main"],
                "files": ["src/main.py", "tests/test_books.py"],
                "endpoints": ["POST /books", "GET /books", "POST /books/{book_id}/purchase"],
                "data_models": ["BookCreate(title: str, category: str, stock: int)"],
                "requirement_map": {
                    "R-001": ["src/main.py", "tests/test_books.py"],
                    "R-002": ["src/main.py", "tests/test_books.py"],
                    "R-003": ["src/main.py", "tests/test_books.py"],
                },
            },
            "src_code": {"src/main.py": book_main_py},
            "test_file": "tests/test_books.py",
            "test_code": book_test_py,
            "readme_md": "# OnlineBookstoreManagement\n## Setup\n`pip install -r requirements.txt`\n## Usage\n`uvicorn src.main:app`\n## Tests\n`pytest`\n",
            "arch_md": "# Architecture\nFastAPI bookstore endpoints over SQLite.\n",
        },
        {
            "run_id": "step3_flask_todo",
            "idea": "To-Do List application using Flask and SQLite.",
            "project_name": "FlaskTodoSQLite",
            "expected_terms": ["todo", "flask"],
            "forbidden_terms": ["bookstore", "habit", "ring buffer"],
            "requirements_md": "# Flask To-Do List Application\nFlask REST endpoints for managing todos in SQLite.\n",
            "requirements_json": {
                "project_name": "FlaskTodoSQLite",
                "summary": "Flask web application for creating and listing to-do tasks in SQLite.",
                "target_audience": "Task planners",
                "constraints": ["Flask web framework", "SQLite storage"],
                "assumptions": ["Single workspace DB"],
                "requirements": [
                    {
                        "id": "R-001",
                        "title": "Add Todo",
                        "description": "Create a to-do task",
                        "priority": "P0",
                        "acceptance_criteria": ["Given title When POST /todos Then 201 returned."],
                    },
                    {
                        "id": "R-002",
                        "title": "List Todos",
                        "description": "Fetch persisted to-do tasks",
                        "priority": "P0",
                        "acceptance_criteria": ["Given saved tasks When GET /todos Then list returned."],
                    },
                ],
                "non_functional_requirements": [],
            },
            "design_md": "# FlaskTodoSQLite Design\nFlask factory app (`create_app`) with SQLite `todos` table.\n",
            "manifest_json": {
                "modules": ["main"],
                "files": ["src/main.py", "tests/test_todos.py"],
                "endpoints": ["POST /todos", "GET /todos"],
                "data_models": ["Todo(id: int, title: str, done: bool)"],
                "requirement_map": {
                    "R-001": ["src/main.py", "tests/test_todos.py"],
                    "R-002": ["src/main.py", "tests/test_todos.py"],
                },
            },
            "src_code": {"src/main.py": todo_main_py},
            "test_file": "tests/test_todos.py",
            "test_code": todo_test_py,
            "readme_md": "# FlaskTodoSQLite\n## Setup\n`pip install -r requirements.txt`\n## Usage\nRun Flask to-do app.\n## Tests\n`pytest`\n",
            "arch_md": "# Architecture\nFlask `create_app` + SQLite `todos` table.\n",
        },
        {
            "run_id": "step3_event_metrics_ringbuf",
            "idea": "Event Metrics Aggregator using FastAPI and In-Memory Ring Buffer.",
            "project_name": "EventMetricsAggregator",
            "expected_terms": ["metrics", "ring"],
            "forbidden_terms": ["bookstore", "habit", "todo"],
            "requirements_md": "# Event Metrics Aggregator\nFastAPI service storing telemetry events in an in-memory ring buffer.\n",
            "requirements_json": {
                "project_name": "EventMetricsAggregator",
                "summary": "FastAPI service aggregating telemetry events in an in-memory ring buffer.",
                "target_audience": "Platform engineers monitoring live metrics.",
                "constraints": ["FastAPI", "In-memory deque ring buffer (no database)"],
                "assumptions": ["Bounded memory retention"],
                "requirements": [
                    {
                        "id": "R-001",
                        "title": "Ingest Metric Event",
                        "description": "Push telemetry event into ring buffer",
                        "priority": "P0",
                        "acceptance_criteria": ["Given event When POST /events Then buffered."],
                    },
                    {
                        "id": "R-002",
                        "title": "Get Event Stats",
                        "description": "Compute ring buffer event stats",
                        "priority": "P1",
                        "acceptance_criteria": ["Given events When GET /events/stats Then count and average returned."],
                    },
                ],
                "non_functional_requirements": [],
            },
            "design_md": "# EventMetricsAggregator Design\nFastAPI endpoints backed by `RingBufferStore` (`collections.deque`).\n",
            "manifest_json": {
                "modules": ["buffer", "main"],
                "files": ["src/buffer.py", "src/main.py", "tests/test_metrics.py"],
                "endpoints": ["POST /events", "GET /events/stats"],
                "data_models": ["MetricEvent(source: str, value: float)"],
                "requirement_map": {
                    "R-001": ["src/buffer.py", "src/main.py", "tests/test_metrics.py"],
                    "R-002": ["src/buffer.py", "src/main.py", "tests/test_metrics.py"],
                },
            },
            "src_code": {"src/buffer.py": metrics_buffer_py, "src/main.py": metrics_main_py},
            "test_file": "tests/test_metrics.py",
            "test_code": metrics_test_py,
            "readme_md": "# EventMetricsAggregator\n## Setup\n`pip install -r requirements.txt`\n## Usage\n`uvicorn src.main:app`\n## Tests\n`pytest`\n",
            "arch_md": "# Architecture\nFastAPI + `RingBufferStore` in-memory ring buffer.\n",
        },
    ]


class _DynamicProjectLLM:
    """Deterministic scripted LLM responding strictly to the active spec."""

    def __init__(self, spec: dict[str, Any]) -> None:
        self.spec = spec
        self.prompts_by_stage: dict[str, list[str]] = {
            "requirements": [],
            "design": [],
            "development": [],
            "testing": [],
            "review": [],
            "documentation": [],
        }

    def format_tool_schema(self, registry) -> list[dict[str, Any]]:
        return registry.get_groq_schemas()

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
    ) -> LLMResponse:
        system_msg = str(messages[0].get("content", "")) if messages else ""
        first_user = next(
            (str(m.get("content", "")) for m in messages if m.get("role") == "user"), ""
        )
        tool_count = sum(1 for m in messages if m.get("role") == "tool")

        if "Produce requirements for product idea:" in first_user:
            self.prompts_by_stage["requirements"].append(first_user)
            if tool_count == 0:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="r1",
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
            if tool_count == 1:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="r2",
                            tool_name="create_file",
                            arguments={
                                "filename": "artifacts/requirements.json",
                                "content": json.dumps(self.spec["requirements_json"], indent=2),
                                "overwrite": True,
                            },
                        )
                    ],
                    prompt_tokens=30,
                    completion_tokens=50,
                )
            return LLMResponse(
                content=json.dumps(self.spec["requirements_json"]),
                prompt_tokens=15,
                completion_tokens=15,
            )

        if "Create technical design and manifest for:" in first_user:
            self.prompts_by_stage["design"].append(first_user)
            if tool_count == 0:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="d1",
                            tool_name="create_file",
                            arguments={
                                "filename": "artifacts/design.md",
                                "content": self.spec["design_md"],
                                "overwrite": True,
                            },
                        )
                    ],
                    prompt_tokens=30,
                    completion_tokens=40,
                )
            if tool_count == 1:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="d2",
                            tool_name="create_file",
                            arguments={
                                "filename": "artifacts/manifest.json",
                                "content": json.dumps(self.spec["manifest_json"], indent=2),
                                "overwrite": True,
                            },
                        )
                    ],
                    prompt_tokens=30,
                    completion_tokens=50,
                )
            return LLMResponse(
                content=json.dumps(self.spec["manifest_json"]),
                prompt_tokens=15,
                completion_tokens=15,
            )

        if "Implement source module '" in first_user:
            self.prompts_by_stage["development"].append(first_user)
            target = first_user.split("Implement source module '", 1)[1].split("'", 1)[0]
            if tool_count == 0:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id=f"c_{target}",
                            tool_name="create_file",
                            arguments={
                                "filename": target,
                                "content": self.spec["src_code"][target],
                                "overwrite": True,
                            },
                        )
                    ],
                    prompt_tokens=35,
                    completion_tokens=60,
                )
            return LLMResponse(content=f"Done {target}.", prompt_tokens=15, completion_tokens=10)

        if "Author comprehensive pytest tests" in first_user:
            self.prompts_by_stage["testing"].append(first_user)
            if tool_count == 0:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="t1",
                            tool_name="create_file",
                            arguments={
                                "filename": self.spec["test_file"],
                                "content": self.spec["test_code"],
                                "overwrite": True,
                            },
                        )
                    ],
                    prompt_tokens=35,
                    completion_tokens=60,
                )
            return LLMResponse(content="Tests written.", prompt_tokens=15, completion_tokens=10)

        if "read-only correctness, security, maintainability" in first_user or "Reviewer" in system_msg:
            self.prompts_by_stage["review"].append(first_user)
            return LLMResponse(
                content=json.dumps({"verdict": "pass", "summary": "Clean.", "findings": []}),
                prompt_tokens=25,
                completion_tokens=25,
            )

        if "Generate accurate documentation for project" in first_user:
            self.prompts_by_stage["documentation"].append(first_user)
            if tool_count == 0:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="doc1",
                            tool_name="create_file",
                            arguments={
                                "filename": "README.md",
                                "content": self.spec["readme_md"],
                                "overwrite": True,
                            },
                        )
                    ],
                    prompt_tokens=25,
                    completion_tokens=35,
                )
            if tool_count == 1:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="doc2",
                            tool_name="create_file",
                            arguments={
                                "filename": "docs/ARCHITECTURE.md",
                                "content": self.spec["arch_md"],
                                "overwrite": True,
                            },
                        )
                    ],
                    prompt_tokens=20,
                    completion_tokens=25,
                )
            return LLMResponse(content="Docs written.", prompt_tokens=10, completion_tokens=10)

        raise AssertionError(f"Unexpected prompt: {first_user[:160]}")


def test_four_distinct_projects_produce_unique_complete_artifacts(tmp_path):
    """Run 4 distinct project ideas + stacks end-to-end and verify artifact completeness & isolation."""
    base_dir = tmp_path / "runs"
    project_root = Path(__file__).resolve().parent.parent

    def _offline_venv(project_dir: Path, req_file: Path):
        raw_text = req_file.read_text(encoding="utf-8", errors="replace") if req_file.exists() else ""
        specs, errs = validate_requirements_lines(raw_text)
        if errs:
            return False, "; ".join(errs), Path(sys.executable), specs
        return True, None, Path(sys.executable), specs

    for spec in _four_project_specs():
        store = ArtifactStore(run_id=spec["run_id"], base_dir=base_dir)
        el = EventLogger(run_id=spec["run_id"], base_dir=base_dir)
        llm = _DynamicProjectLLM(spec)

        with patch("devfactory.orchestrator.gates._ensure_and_install_venv", side_effect=_offline_venv):
            pipe = FactoryPipeline(
                config=PipelineConfig(
                    idea=spec["idea"],
                    run_id=spec["run_id"],
                    use_stage_routing=False,
                    global_max_tokens=200_000,
                ),
                store=store,
                event_logger=el,
                llm_client=llm,
                app_config=_make_cfg(store.project_dir, project_root),
            )
            state = pipe.run()

        assert state.status == "completed", f"{spec['run_id']} failed: {state.stop_reason}"
        assert state.get_validation_status()["fully_validated"] is True
        assert state.idea == spec["idea"]

        # Verify all stage deliverables exist, are non-empty, and are project-specific
        assert (store.artifacts_dir / "requirements.md").read_text(encoding="utf-8").strip()
        req_json = json.loads((store.artifacts_dir / "requirements.json").read_text(encoding="utf-8"))
        assert req_json["project_name"] == spec["project_name"]

        assert (store.artifacts_dir / "design.md").read_text(encoding="utf-8").strip()
        man_json = json.loads((store.artifacts_dir / "manifest.json").read_text(encoding="utf-8"))
        assert man_json["files"] == spec["manifest_json"]["files"]

        for rel_src in spec["src_code"]:
            assert (store.project_dir / rel_src).is_file()
        assert (store.project_dir / spec["test_file"]).is_file()

        test_rep = json.loads((store.artifacts_dir / "test_report.json").read_text(encoding="utf-8"))
        assert test_rep["total"] >= 2
        assert test_rep["passed"] == test_rep["total"]
        assert test_rep["failed"] == 0
        assert test_rep["coverage"] >= 80.0

        rev_json = json.loads((store.artifacts_dir / "review.json").read_text(encoding="utf-8"))
        assert rev_json["verdict"] == "pass"
        assert (store.artifacts_dir / "review.md").read_text(encoding="utf-8").strip()

        readme = (store.project_dir / "README.md").read_text(encoding="utf-8")
        arch_doc = (store.project_dir / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")
        assert spec["project_name"] in readme
        assert arch_doc.strip()
        combined_text = f"{json.dumps(req_json)}\n{readme}\n{arch_doc}".lower()
        for expected in spec["expected_terms"]:
            assert expected in combined_text
        for forbidden in spec["forbidden_terms"]:
            assert forbidden not in combined_text

        # Traceability checks: includes acceptance_criteria, test_files, test_result, gate_evidence, and NFRs
        trace_entries = json.loads(
            (store.artifacts_dir / "traceability.json").read_text(encoding="utf-8")
        )
        expected_ids = [
            r["id"]
            for r in (
                spec["requirements_json"].get("requirements", [])
                + spec["requirements_json"].get("non_functional_requirements", [])
            )
        ]
        assert [row["requirement_id"] for row in trace_entries] == expected_ids
        for row in trace_entries:
            assert row["acceptance_criteria"]
            assert row["test_files"] == [spec["test_file"]]
            assert row["test_result"]["status"] == "PASSED"
            assert row["status"] == "PASSED"
            assert "requirements" in row["gate_evidence"]
            assert "documentation" in row["gate_evidence"]

        print(
            f"[PROJECT {spec['run_id']}] idea={spec['idea']!r} "
            f"files={len(spec['src_code']) + 1} "
            f"tests={test_rep['passed']}/{test_rep['total']} "
            f"cov={test_rep['coverage']}% "
            f"review={rev_json['verdict']} "
            f"trace={len(trace_entries)}/{len(expected_ids)}"
        )


def test_stale_cross_run_artifacts_and_missing_markdown_rejected(tmp_path):
    """Stale/unrelated artifacts and missing requirements.md or design.md must fail stage validation."""
    base_dir = tmp_path / "runs"

    # 1. Habit Tracker requirements placed inside Online Bookstore run must fail G1 alignment
    stale_dir = tmp_path / "stale_g1"
    stale_dir.mkdir()
    (stale_dir / "requirements.json").write_text(
        json.dumps(
            {
                "project_name": "PersonalHabitTracker",
                "summary": "Tracks personal habits and daily streaks.",
                "requirements": [
                    {
                        "id": "R-001",
                        "title": "Create Habit",
                        "description": "Create habit",
                        "priority": "P0",
                        "acceptance_criteria": ["Given habit When added Then stored."],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    g1_stale = evaluate_gate_g1(
        stale_dir, project_idea="Online Bookstore Management System for selling books"
    )
    assert g1_stale.passed is False
    assert "stale" in g1_stale.message.lower() or "does not match" in g1_stale.message.lower()

    # 2. Gate G1 rejects missing requirements.md when require_markdown=True
    g1_missing_md = evaluate_gate_g1(
        stale_dir,
        project_idea="Personal Habit Tracker",
        require_markdown=True,
    )
    assert g1_missing_md.passed is False
    assert "requirements.md" in g1_missing_md.message

    # 2b. RequirementsAgent synthesizes requirements.md from valid JSON if missing,
    #     and fails if requirements.md is explicitly empty.
    store_req = ArtifactStore(run_id="missing_req_md", base_dir=base_dir)
    cfg_req = _make_cfg(store_req.run_dir, Path(__file__).resolve().parent.parent)
    from unittest.mock import MagicMock

    mock_req_llm = MagicMock()
    mock_req_llm.format_tool_schema.return_value = []
    req_payload = {
        "project_name": "BookstoreCatalog",
        "summary": "Catalog books for online bookstore",
        "requirements": [
            {
                "id": "R-001",
                "title": "Browse Books",
                "description": "Browse bookstore catalog",
                "priority": "P0",
                "acceptance_criteria": ["Given catalog When queried Then books returned."],
            }
        ],
    }
    mock_req_llm.chat.return_value = LLMResponse(
        content=json.dumps(req_payload), prompt_tokens=10, completion_tokens=10
    )
    req_out = create_requirements_agent().run(
        AgentContext(
            run_id="missing_req_md",
            task="Produce requirements for Online Bookstore Management System",
            store=store_req,
            config=cfg_req,
            llm_client=mock_req_llm,
            project_idea="Online Bookstore Management System",
        )
    )
    assert req_out.success is True
    assert (store_req.artifacts_dir / "requirements.md").is_file()
    assert "BookstoreCatalog" in (store_req.artifacts_dir / "requirements.md").read_text(
        encoding="utf-8"
    )

    store_empty_req = ArtifactStore(run_id="empty_req_md", base_dir=base_dir)
    (store_empty_req.artifacts_dir / "requirements.md").write_text("   \n", encoding="utf-8")
    empty_req_out = create_requirements_agent().run(
        AgentContext(
            run_id="empty_req_md",
            task="Produce requirements for Online Bookstore Management System",
            store=store_empty_req,
            config=_make_cfg(store_empty_req.run_dir, Path(__file__).resolve().parent.parent),
            llm_client=mock_req_llm,
            project_idea="Online Bookstore Management System",
        )
    )
    assert empty_req_out.success is False
    assert "requirements.md" in (empty_req_out.error or "")

    # 3. DesignAgent synthesizes design.md from valid manifest if missing,
    #    and fails if design.md is explicitly empty; Gate G2 with require_markdown=True rejects missing design.md.
    store_des = ArtifactStore(run_id="missing_des_md", base_dir=base_dir)
    store_des.save_json("requirements.json", req_payload)
    mock_des_llm = MagicMock()
    mock_des_llm.format_tool_schema.return_value = []
    manifest_payload = {
        "modules": ["books"],
        "files": ["src/books.py", "tests/test_books.py"],
        "requirement_map": {"R-001": ["src/books.py", "tests/test_books.py"]},
    }
    mock_des_llm.chat.return_value = LLMResponse(
        content=json.dumps(manifest_payload), prompt_tokens=10, completion_tokens=10
    )
    des_out = create_design_agent().run(
        AgentContext(
            run_id="missing_des_md",
            task="Design Online Bookstore Management System",
            store=store_des,
            config=_make_cfg(store_des.run_dir, Path(__file__).resolve().parent.parent),
            llm_client=mock_des_llm,
            project_idea="Online Bookstore Management System",
        )
    )
    assert des_out.success is True
    assert (store_des.artifacts_dir / "design.md").is_file()

    (store_des.artifacts_dir / "design.md").unlink()
    from devfactory.orchestrator.gates import evaluate_gate_g2

    g2_missing_md = evaluate_gate_g2(store_des.artifacts_dir, require_markdown=True)
    assert g2_missing_md.passed is False
    assert "design.md" in g2_missing_md.message

    store_empty_des = ArtifactStore(run_id="empty_des_md", base_dir=base_dir)
    store_empty_des.save_json("requirements.json", req_payload)
    (store_empty_des.artifacts_dir / "design.md").write_text("   \n", encoding="utf-8")
    empty_des_out = create_design_agent().run(
        AgentContext(
            run_id="empty_des_md",
            task="Design Online Bookstore Management System",
            store=store_empty_des,
            config=_make_cfg(store_empty_des.run_dir, Path(__file__).resolve().parent.parent),
            llm_client=mock_des_llm,
            project_idea="Online Bookstore Management System",
        )
    )
    assert empty_des_out.success is False
    assert "design.md" in (empty_des_out.error or "")


def test_review_flags_unsafe_deps_and_vacuous_tests_and_traceability_never_fakes_untested(tmp_path):
    """Static review flags unsafe requirements.txt and vacuous tests; traceability keeps untested UNTESTED."""
    store = ArtifactStore(run_id="rev_and_trace", base_dir=tmp_path / "runs")
    (store.project_dir / "src").mkdir(parents=True, exist_ok=True)
    (store.project_dir / "tests").mkdir(parents=True, exist_ok=True)
    (store.project_dir / "src" / "app.py").write_text(
        '"""App."""\n\n\ndef ping() -> str:\n    """Ping."""\n    return "ok"\n',
        encoding="utf-8",
    )
    (store.project_dir / "requirements.txt").write_text("python-jose==3.3.0\n", encoding="utf-8")
    (store.project_dir / "tests" / "test_app.py").write_text(
        "def test_r001_vacuous():\n    x = 1\n    assert x is not None\n",
        encoding="utf-8",
    )

    findings = perform_static_code_review(store.project_dir, artifacts_dir=store.artifacts_dir)
    cats = {f.category for f in findings}
    assert "dependencies" in cats
    assert "test_quality" in cats

    # Even with passing test_report.json, an unverified R-002 stays UNTESTED
    store.save_json(
        "requirements.json",
        {
            "project_name": "PingApp",
            "summary": "Ping service",
            "requirements": [
                {
                    "id": "R-001",
                    "title": "Ping",
                    "description": "Ping endpoint",
                    "priority": "P0",
                    "acceptance_criteria": ["Given ping When called Then ok"],
                },
                {
                    "id": "R-002",
                    "title": "Health Check",
                    "description": "Health endpoint",
                    "priority": "P1",
                    "acceptance_criteria": ["Given health When called Then healthy"],
                },
            ],
        },
    )
    store.save_json(
        "manifest.json",
        {"requirement_map": {"R-001": ["src/app.py"], "R-002": ["src/app.py"]}},
    )
    store.save_json("test_report.json", {"total": 1, "passed": 1, "failed": 0, "coverage": 100.0})

    matrix, _ = build_traceability_matrix(store)
    by_id = {row["requirement_id"]: row for row in matrix}
    assert by_id["R-002"]["status"] == "UNTESTED"
    assert by_id["R-002"]["test_files"] == []
