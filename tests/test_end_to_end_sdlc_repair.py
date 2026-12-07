"""
tests/test_end_to_end_sdlc_repair.py
====================================

Deterministic regression tests verifying end-to-end SDLC repair and reliability:
1. Three distinct user ideas executed through all 7 stages + Traceability + RUN_REPORT:
   - Project A: Job Portal System
   - Project B: Online Bookstore Management
   - Project C: Asynchronous URL Shortener
2. Per-project isolation, zero hardcoded template leakage, actual test execution,
   passed/failed/skipped/total + HTML coverage reporting.
3. Duplicate concurrent execution lock (.run.lock) and stale in_progress detection/resume.
4. Unhandled crash & traceability/gate failure prevention of false 'completed' status.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

import devfactory.ui.app as ui_app
from agent.llm_client import LLMResponse, ToolCallRequest
from config import DEFAULT_MODEL, Config
from devfactory.artifacts.store import ArtifactStore
from devfactory.observability.events import EventLogger
from devfactory.orchestrator.gates import validate_requirements_lines
from devfactory.orchestrator.pipeline import (
    FactoryPipeline,
    PipelineConfig,
    is_run_actively_locked,
)
from devfactory.orchestrator.state import PipelineState


def _make_cfg(workspace_dir: Path, project_root: Path) -> Config:
    return Config(
        groq_api_key="gsk_mock_sdlc_repair_key_12345",
        model_name=DEFAULT_MODEL,
        max_iterations=8,
        execution_timeout_seconds=25,
        require_user_approval=False,
        workspace_dir=workspace_dir,
        project_root=project_root,
        max_tool_output_chars=8000,
        max_history_messages=16,
    )


def _three_project_specs() -> list[dict[str, Any]]:
    return [
        {
            "run_id": "sdlc_proj_a_job_portal",
            "idea": (
                "Build a web-based job portal where employers can post jobs, "
                "candidates can create profiles, search for jobs, and submit applications."
            ),
            "project_name": "JobPortalSystem",
            "requirements_md": (
                "# JobPortalSystem Requirements\n"
                "- R-001: Employer Post Job\n"
                "- R-002: Candidate Profile and Job Search\n"
                "- R-003: Candidate Application Submission\n"
            ),
            "requirements_json": {
                "project_name": "JobPortalSystem",
                "summary": "Web-based job portal for employers and candidates with search and applications.",
                "target_audience": "Employers and job candidates",
                "constraints": ["Python 3.10+", "SQLite persistence", "FastAPI web layer"],
                "assumptions": ["Local SQLite database file"],
                "requirements": [
                    {
                        "id": "R-001",
                        "title": "Employer Post Job",
                        "description": "Employers can post new job openings.",
                        "priority": "P0",
                        "acceptance_criteria": [
                            "Given employer job data When post_job called Then job saved with id."
                        ],
                    },
                    {
                        "id": "R-002",
                        "title": "Candidate Profile and Job Search",
                        "description": "Candidates create profiles and search jobs by keyword.",
                        "priority": "P0",
                        "acceptance_criteria": [
                            "Given jobs When search keyword matches Then matching jobs returned."
                        ],
                    },
                    {
                        "id": "R-003",
                        "title": "Submit Job Application",
                        "description": "Candidates submit applications to open jobs.",
                        "priority": "P0",
                        "acceptance_criteria": [
                            "Given valid job and candidate When apply called Then application recorded."
                        ],
                    },
                ],
                "non_functional_requirements": [],
            },
            "design_md": "# JobPortalSystem Design\nSQLite job/candidate/application repository + FastAPI routes.\n",
            "manifest_json": {
                "modules": ["portal_db", "main"],
                "files": ["src/portal_db.py", "src/main.py", "tests/test_portal.py"],
                "endpoints": ["POST /jobs", "GET /jobs/search", "POST /applications"],
                "data_models": ["JobPost", "CandidateProfile", "JobApplication"],
                "requirement_map": {
                    "R-001": ["src/portal_db.py", "src/main.py", "tests/test_portal.py"],
                    "R-002": ["src/portal_db.py", "src/main.py", "tests/test_portal.py"],
                    "R-003": ["src/portal_db.py", "src/main.py", "tests/test_portal.py"],
                },
            },
            "src_code": {
                "src/portal_db.py": (
                    '"""SQLite store for JobPortalSystem."""\n\n'
                    "import sqlite3\n"
                    "from pathlib import Path\n\n\n"
                    "def init_portal_db(db_path: str | Path) -> None:\n"
                    '    """Create jobs, candidates, and applications tables."""\n'
                    "    with sqlite3.connect(str(db_path)) as conn:\n"
                    '        conn.execute("CREATE TABLE IF NOT EXISTS jobs (id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL, company TEXT NOT NULL)")\n'
                    '        conn.execute("CREATE TABLE IF NOT EXISTS candidates (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, skills TEXT NOT NULL)")\n'
                    '        conn.execute("CREATE TABLE IF NOT EXISTS applications (id INTEGER PRIMARY KEY AUTOINCREMENT, job_id INTEGER NOT NULL, candidate_id INTEGER NOT NULL)")\n'
                    "        conn.commit()\n\n\n"
                    "def create_job_record(db_path: str | Path, title: str, company: str) -> int:\n"
                    '    """Persist a job opening."""\n'
                    "    init_portal_db(db_path)\n"
                    "    with sqlite3.connect(str(db_path)) as conn:\n"
                    '        cur = conn.execute("INSERT INTO jobs (title, company) VALUES (?, ?)", (title.strip(), company.strip()))\n'
                    "        conn.commit()\n"
                    "        return int(cur.lastrowid)\n\n\n"
                    "def search_job_records(db_path: str | Path, query: str) -> list[dict]:\n"
                    '    """Search jobs by title substring."""\n'
                    "    init_portal_db(db_path)\n"
                    "    with sqlite3.connect(str(db_path)) as conn:\n"
                    '        rows = conn.execute("SELECT id, title, company FROM jobs WHERE LOWER(title) LIKE ?", (f"%{query.lower()}%",)).fetchall()\n'
                    '        return [{"id": r[0], "title": r[1], "company": r[2]} for r in rows]\n\n\n'
                    "def submit_application_record(db_path: str | Path, job_id: int, candidate_id: int) -> int:\n"
                    '    """Record candidate application for an existing job."""\n'
                    "    init_portal_db(db_path)\n"
                    "    with sqlite3.connect(str(db_path)) as conn:\n"
                    '        job = conn.execute("SELECT id FROM jobs WHERE id = ?", (job_id,)).fetchone()\n'
                    "        if not job:\n"
                    '            raise ValueError("Job not found")\n'
                    '        cur = conn.execute("INSERT INTO applications (job_id, candidate_id) VALUES (?, ?)", (job_id, candidate_id))\n'
                    "        conn.commit()\n"
                    "        return int(cur.lastrowid)\n"
                ),
                "src/main.py": (
                    '"""FastAPI portal endpoints."""\n\n'
                    "import os\n"
                    "from fastapi import FastAPI, HTTPException\n"
                    "from pydantic import BaseModel\n"
                    "from src.portal_db import create_job_record, search_job_records, submit_application_record\n\n"
                    'app = FastAPI(title="JobPortalSystem")\n\n\n'
                    "class JobIn(BaseModel):\n"
                    "    title: str\n"
                    "    company: str\n\n\n"
                    "class AppIn(BaseModel):\n"
                    "    job_id: int\n"
                    "    candidate_id: int\n\n\n"
                    "def _db() -> str:\n"
                    '    return os.environ.get("JOB_PORTAL_DB", "portal.db")\n\n\n'
                    '@app.post("/jobs", status_code=201)\n'
                    "def post_job(payload: JobIn) -> dict:\n"
                    '    """Employer posts a job."""\n'
                    "    jid = create_job_record(_db(), payload.title, payload.company)\n"
                    '    return {"id": jid, "title": payload.title}\n\n\n'
                    '@app.get("/jobs/search")\n'
                    "def search_jobs(q: str = \"\") -> dict:\n"
                    '    """Candidate searches jobs."""\n'
                    '    return {"items": search_job_records(_db(), q)}\n\n\n'
                    '@app.post("/applications", status_code=201)\n'
                    "def apply_job(payload: AppIn) -> dict:\n"
                    '    """Candidate submits application."""\n'
                    "    try:\n"
                    "        aid = submit_application_record(_db(), payload.job_id, payload.candidate_id)\n"
                    '        return {"application_id": aid}\n'
                    "    except ValueError as exc:\n"
                    "        raise HTTPException(status_code=404, detail=str(exc)) from exc\n"
                ),
            },
            "test_file": "tests/test_portal.py",
            "test_code": (
                '"""JobPortalSystem tests."""\n\n'
                "import pytest\n"
                "from fastapi import HTTPException\n"
                "from src.main import AppIn, JobIn, apply_job, post_job, search_jobs\n\n\n"
                "def test_r001_employer_post_job(tmp_path, monkeypatch):\n"
                '    """[R-001] Employer posts job and receives created id."""\n'
                '    monkeypatch.setenv("JOB_PORTAL_DB", str(tmp_path / "jobs.db"))\n'
                '    out = post_job(JobIn(title="Backend Engineer", company="Acme"))\n'
                "    assert out[\"id\"] == 1 and out[\"title\"] == \"Backend Engineer\"\n\n\n"
                "def test_r002_candidate_profile_search_jobs(tmp_path, monkeypatch):\n"
                '    """[R-002] Candidate searches jobs by keyword."""\n'
                '    monkeypatch.setenv("JOB_PORTAL_DB", str(tmp_path / "jobs.db"))\n'
                '    post_job(JobIn(title="Python Developer", company="Beta"))\n'
                '    res = search_jobs("python")\n'
                "    assert len(res[\"items\"]) == 1 and res[\"items\"][0][\"company\"] == \"Beta\"\n\n\n"
                "def test_r003_submit_application_and_missing_job_404(tmp_path, monkeypatch):\n"
                '    """[R-003] Candidate applies to existing job and missing job returns 404."""\n'
                '    monkeypatch.setenv("JOB_PORTAL_DB", str(tmp_path / "jobs.db"))\n'
                '    created = post_job(JobIn(title="QA Lead", company="Gamma"))\n'
                "    applied = apply_job(AppIn(job_id=created[\"id\"], candidate_id=7))\n"
                "    assert applied[\"application_id\"] == 1\n"
                "    with pytest.raises(HTTPException) as exc:\n"
                "        apply_job(AppIn(job_id=999, candidate_id=7))\n"
                "    assert exc.value.status_code == 404\n\n\n"
                "@pytest.mark.skip(reason='Optional skipped smoke verification check')\n"
                "def test_r003_optional_skipped_smoke():\n"
                '    """[R-003] Optional skipped test verifying skipped count reporting."""\n'
                "    assert 1 == 1\n"
            ),
            "readme_md": (
                "# JobPortalSystem\n\n"
                "Web-based job portal for employers and candidates.\n\n"
                "## Setup\n`pip install -r requirements.txt`\n\n"
                "## Usage\n`uvicorn src.main:app --reload`\n- `POST /jobs`, `GET /jobs/search`, `POST /applications`\n\n"
                "## Tests\n`pytest`\n"
            ),
            "arch_md": "# JobPortalSystem Architecture\nFastAPI handlers backed by SQLite in `src/portal_db.py`.\n",
            "expected_terms": ["jobportalsystem", "employer", "candidate", "application"],
            "forbidden_terms": ["shortlink", "bookstore", "urldao"],
            "expected_skipped": 1,
        },
        {
            "run_id": "sdlc_proj_b_online_bookstore",
            "idea": (
                "Build an online bookstore where users can browse books, search by title or author, "
                "add books to a cart, and manage orders."
            ),
            "project_name": "OnlineBookstoreSystem",
            "requirements_md": (
                "# OnlineBookstoreSystem Requirements\n"
                "- R-001: Browse and Search Books by Title or Author\n"
                "- R-002: Cart and Order Management\n"
            ),
            "requirements_json": {
                "project_name": "OnlineBookstoreSystem",
                "summary": "Online bookstore supporting catalog browsing, author/title search, cart, and order management.",
                "target_audience": "Online book buyers and store admins",
                "constraints": ["Python 3.10+", "Flask and SQLite"],
                "assumptions": ["Single local SQLite store"],
                "requirements": [
                    {
                        "id": "R-001",
                        "title": "Browse and Search Books",
                        "description": "Search books by title or author.",
                        "priority": "P0",
                        "acceptance_criteria": [
                            "Given catalog books When searched by author Then matches returned."
                        ],
                    },
                    {
                        "id": "R-002",
                        "title": "Cart and Order Checkout",
                        "description": "Add books to cart and place an order.",
                        "priority": "P0",
                        "acceptance_criteria": [
                            "Given book in cart When order placed Then stock decrements and order saved."
                        ],
                    },
                ],
                "non_functional_requirements": [],
            },
            "design_md": "# OnlineBookstoreSystem Design\nFlask + SQLite catalog, cart, and order endpoints.\n",
            "manifest_json": {
                "modules": ["store_app"],
                "files": ["src/store_app.py", "tests/test_store.py"],
                "endpoints": ["GET /books", "POST /cart/add", "POST /orders"],
                "data_models": ["Book", "Order"],
                "requirement_map": {
                    "R-001": ["src/store_app.py", "tests/test_store.py"],
                    "R-002": ["src/store_app.py", "tests/test_store.py"],
                },
            },
            "src_code": {
                "src/store_app.py": (
                    '"""Flask Online Bookstore app."""\n\n'
                    "import os\n"
                    "import sqlite3\n"
                    "from flask import Flask, jsonify, request\n\n"
                    "app = Flask(__name__)\n\n\n"
                    "def _conn() -> sqlite3.Connection:\n"
                    '    db_path = os.environ.get("BOOKSTORE_DB", "bookstore.db")\n'
                    "    conn = sqlite3.connect(db_path)\n"
                    "    conn.row_factory = sqlite3.Row\n"
                    '    conn.execute("CREATE TABLE IF NOT EXISTS books (id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL, author TEXT NOT NULL, stock INTEGER NOT NULL)")\n'
                    '    conn.execute("CREATE TABLE IF NOT EXISTS cart (id INTEGER PRIMARY KEY AUTOINCREMENT, book_id INTEGER NOT NULL, qty INTEGER NOT NULL)")\n'
                    '    conn.execute("CREATE TABLE IF NOT EXISTS orders (id INTEGER PRIMARY KEY AUTOINCREMENT, book_id INTEGER NOT NULL, qty INTEGER NOT NULL)")\n'
                    "    conn.commit()\n"
                    "    return conn\n\n\n"
                    '@app.route("/cart/add", methods=["POST"])\n'
                    "def add_to_cart():\n"
                    '    """Add book to cart."""\n'
                    "    data = request.get_json() or {}\n"
                    "    with _conn() as conn:\n"
                    '        cur = conn.execute("INSERT INTO cart (book_id, qty) VALUES (?, ?)", (int(data["book_id"]), int(data.get("qty", 1))))\n'
                    "        conn.commit()\n"
                    '        return jsonify({"cart_item_id": cur.lastrowid}), 201\n\n\n'
                    '@app.route("/books", methods=["POST"])\n'
                    "def add_book():\n"
                    '    """Add book to catalog."""\n'
                    "    data = request.get_json() or {}\n"
                    "    with _conn() as conn:\n"
                    '        cur = conn.execute("INSERT INTO books (title, author, stock) VALUES (?, ?, ?)", (data["title"], data["author"], int(data.get("stock", 1))))\n'
                    "        conn.commit()\n"
                    '        return jsonify({"id": cur.lastrowid, "title": data["title"]}), 201\n\n\n'
                    '@app.route("/books", methods=["GET"])\n'
                    "def search_books():\n"
                    '    """Browse or search books by title or author."""\n'
                    '    q = (request.args.get("q") or "").strip().lower()\n'
                    "    with _conn() as conn:\n"
                    '        rows = conn.execute("SELECT id, title, author, stock FROM books WHERE LOWER(title) LIKE ? OR LOWER(author) LIKE ?", (f"%{q}%", f"%{q}%")).fetchall()\n'
                    "        return jsonify([dict(r) for r in rows]), 200\n\n\n"
                    '@app.route("/orders", methods=["POST"])\n'
                    "def place_order():\n"
                    '    """Place order and decrement stock."""\n'
                    "    data = request.get_json() or {}\n"
                    '    bid, qty = int(data["book_id"]), int(data.get("qty", 1))\n'
                    "    with _conn() as conn:\n"
                    '        row = conn.execute("SELECT stock FROM books WHERE id = ?", (bid,)).fetchone()\n'
                    "        if not row:\n"
                    '            return jsonify({"error": "Book not found"}), 404\n'
                    "        if int(row['stock']) < qty:\n"
                    '            return jsonify({"error": "Insufficient stock"}), 400\n'
                    '        conn.execute("UPDATE books SET stock = stock - ? WHERE id = ?", (qty, bid))\n'
                    '        cur = conn.execute("INSERT INTO orders (book_id, qty) VALUES (?, ?)", (bid, qty))\n'
                    "        conn.commit()\n"
                    '        return jsonify({"order_id": cur.lastrowid}), 201\n'
                ),
            },
            "test_file": "tests/test_store.py",
            "test_code": (
                '"""OnlineBookstoreSystem tests."""\n\n'
                "from src.store_app import app\n\n\n"
                "def test_r001_browse_and_search_books_by_author(tmp_path, monkeypatch):\n"
                '    """[R-001] Books searched by author/title."""\n'
                '    monkeypatch.setenv("BOOKSTORE_DB", str(tmp_path / "b.db"))\n'
                "    c = app.test_client()\n"
                '    r1 = c.post("/books", json={"title": "Clean Architecture", "author": "Martin", "stock": 4})\n'
                "    assert r1.status_code == 201\n"
                '    r2 = c.get("/books?q=martin")\n'
                "    assert len(r2.get_json()) == 1 and r2.get_json()[0][\"title\"] == \"Clean Architecture\"\n\n\n"
                "def test_r002_place_order_and_insufficient_stock(tmp_path, monkeypatch):\n"
                '    """[R-002] Order placement updates stock and blocks insufficient stock."""\n'
                '    monkeypatch.setenv("BOOKSTORE_DB", str(tmp_path / "b2.db"))\n'
                "    c = app.test_client()\n"
                '    bid = c.post("/books", json={"title": "Dune", "author": "Herbert", "stock": 1}).get_json()["id"]\n'
                '    cart_r = c.post("/cart/add", json={"book_id": bid, "qty": 1})\n'
                "    assert cart_r.status_code == 201\n"
                '    ok = c.post("/orders", json={"book_id": bid, "qty": 1})\n'
                "    assert ok.status_code == 201\n"
                '    bad = c.post("/orders", json={"book_id": bid, "qty": 1})\n'
                "    assert bad.status_code == 400\n"
            ),
            "readme_md": (
                "# OnlineBookstoreSystem\n\n"
                "Flask + SQLite bookstore management system.\n\n"
                "## Setup\n`pip install -r requirements.txt`\n\n"
                "## Usage\n`flask --app src.store_app run`\n\n"
                "## Tests\n`pytest`\n"
            ),
            "arch_md": "# OnlineBookstoreSystem Architecture\nFlask application with SQLite persistence in `src/store_app.py`.\n",
            "expected_terms": ["onlinebookstoresystem", "author", "order"],
            "forbidden_terms": ["jobportalsystem", "shortlink"],
            "expected_skipped": 0,
        },
        {
            "run_id": "sdlc_proj_c_url_shortener",
            "idea": (
                "Build an asynchronous URL shortener that accepts long URLs, generates short links, "
                "redirects users, and tracks click statistics."
            ),
            "project_name": "AsyncUrlShortener",
            "requirements_md": (
                "# AsyncUrlShortener Requirements\n"
                "- R-001: Generate Short Link\n"
                "- R-002: Redirect and Track Click Statistics\n"
            ),
            "requirements_json": {
                "project_name": "AsyncUrlShortener",
                "summary": "Asynchronous URL shortener generating short links, handling redirects, and tracking click stats.",
                "target_audience": "Web users and link owners",
                "constraints": ["Python 3.10+", "Async FastAPI + in-memory/SQLite stats"],
                "assumptions": ["Valid HTTP/HTTPS long URLs"],
                "requirements": [
                    {
                        "id": "R-001",
                        "title": "Generate Short Link",
                        "description": "Accept long URL and return unique short code.",
                        "priority": "P0",
                        "acceptance_criteria": [
                            "Given long URL When shorten called Then short code returned."
                        ],
                    },
                    {
                        "id": "R-002",
                        "title": "Redirect and Click Stats",
                        "description": "Resolve short code to original URL and increment click count.",
                        "priority": "P0",
                        "acceptance_criteria": [
                            "Given short code When visited Then click count increments and target returned."
                        ],
                    },
                ],
                "non_functional_requirements": [],
            },
            "design_md": "# AsyncUrlShortener Design\nAsync FastAPI service with deterministic short codes and click counter.\n",
            "manifest_json": {
                "modules": ["shortener"],
                "files": ["src/shortener.py", "tests/test_shortener.py"],
                "endpoints": ["POST /shorten", "GET /{code}", "GET /stats/{code}"],
                "data_models": ["ShortLink(code: str, url: str, clicks: int)"],
                "requirement_map": {
                    "R-001": ["src/shortener.py", "tests/test_shortener.py"],
                    "R-002": ["src/shortener.py", "tests/test_shortener.py"],
                },
            },
            "src_code": {
                "src/shortener.py": (
                    '"""Async FastAPI URL Shortener."""\n\n'
                    "import hashlib\n"
                    "from fastapi import FastAPI, HTTPException\n"
                    "from fastapi.responses import RedirectResponse\n"
                    "from pydantic import BaseModel\n\n"
                    'app = FastAPI(title="AsyncUrlShortener")\n'
                    "_LINKS: dict[str, dict] = {}\n\n\n"
                    "class ShortenRequest(BaseModel):\n"
                    "    url: str\n\n\n"
                    '@app.post("/shorten", status_code=201)\n'
                    "async def create_short_link(payload: ShortenRequest) -> dict:\n"
                    '    """Create deterministic short link for a long URL."""\n'
                    '    if not payload.url.startswith(("http://", "https://")):\n'
                    '        raise HTTPException(status_code=422, detail="Invalid URL scheme")\n'
                    "    code = hashlib.sha256(payload.url.encode('utf-8')).hexdigest()[:8]\n"
                    "    if code not in _LINKS:\n"
                    '        _LINKS[code] = {"url": payload.url, "clicks": 0}\n'
                    '    return {"code": code, "url": payload.url}\n\n\n'
                    '@app.get("/{code}")\n'
                    "async def redirect_short_link(code: str) -> RedirectResponse:\n"
                    '    """Redirect to original URL and increment click counter."""\n'
                    "    entry = _LINKS.get(code)\n"
                    "    if not entry:\n"
                    '        raise HTTPException(status_code=404, detail="Short link not found")\n'
                    '    entry["clicks"] += 1\n'
                    '    return RedirectResponse(url=entry["url"], status_code=307)\n\n\n'
                    '@app.get("/stats/{code}")\n'
                    "async def get_link_stats(code: str) -> dict:\n"
                    '    """Return click statistics for a short code."""\n'
                    "    entry = _LINKS.get(code)\n"
                    "    if not entry:\n"
                    '        raise HTTPException(status_code=404, detail="Short link not found")\n'
                    '    return {"code": code, "url": entry["url"], "clicks": entry["clicks"]}\n'
                ),
            },
            "test_file": "tests/test_shortener.py",
            "test_code": (
                '"""AsyncUrlShortener tests."""\n\n'
                "import pytest\n"
                "from fastapi import HTTPException\n"
                "from src.shortener import ShortenRequest, _LINKS, create_short_link, get_link_stats, redirect_short_link\n\n\n"
                "def _await(coro):\n"
                "    try:\n"
                "        while True:\n"
                "            coro.send(None)\n"
                "    except StopIteration as stop:\n"
                "        return stop.value\n\n\n"
                "def test_r001_generate_short_link_and_reject_invalid_url():\n"
                '    """[R-001] Valid URL creates short code and bad URL raises 422."""\n'
                "    _LINKS.clear()\n"
                '    created = _await(create_short_link(ShortenRequest(url="https://example.com/docs")))\n'
                '    assert len(created["code"]) == 8\n'
                "    with pytest.raises(HTTPException) as exc:\n"
                '        _await(create_short_link(ShortenRequest(url="ftp://bad")))\n'
                "    assert exc.value.status_code == 422\n\n\n"
                "def test_r002_redirect_increments_click_stats():\n"
                '    """[R-002] Redirecting increments click counter accurately."""\n'
                "    _LINKS.clear()\n"
                '    created = _await(create_short_link(ShortenRequest(url="https://example.org/home")))\n'
                '    resp = _await(redirect_short_link(created["code"]))\n'
                "    assert resp.status_code == 307\n"
                '    stats = _await(get_link_stats(created["code"]))\n'
                '    assert stats["clicks"] == 1\n'
            ),
            "readme_md": (
                "# AsyncUrlShortener\n\n"
                "Asynchronous URL shortener built with FastAPI.\n\n"
                "## Setup\n`pip install -r requirements.txt`\n\n"
                "## Usage\n`uvicorn src.shortener:app`\n\n"
                "## Tests\n`pytest`\n"
            ),
            "arch_md": "# AsyncUrlShortener Architecture\nAsync route handlers and in-memory link store in `src/shortener.py`.\n",
            "expected_terms": ["asyncurlshortener", "short", "click"],
            "forbidden_terms": ["jobportalsystem", "onlinebookstoresystem"],
            "expected_skipped": 0,
        },
    ]


class _ScriptedIdeaLLM:
    """Deterministic multi-stage LLM double tailored strictly to the given project spec."""

    def __init__(self, spec: dict[str, Any]) -> None:
        self.spec = spec

    @staticmethod
    def format_tool_schema(tools: Any) -> list[dict[str, Any]]:
        if hasattr(tools, "list_tools"):
            return [{"name": str(n)} for n in tools.list_tools()]
        return [{"name": getattr(t, "name", str(t))} for t in tools]

    def chat(self, messages: list[dict[str, Any]], tools=None, temperature: float = 0.2):
        sys_msg = str(messages[0].get("content", "")) if messages else ""
        first_user = next(
            (str(m.get("content", "")) for m in messages if m.get("role") == "user"), ""
        )
        tool_count = sum(1 for m in messages if m.get("role") == "tool")

        if "Requirements Analyst" in sys_msg:
            if tool_count == 0:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="req_md",
                            tool_name="create_file",
                            arguments={
                                "filename": "artifacts/requirements.md",
                                "content": self.spec["requirements_md"],
                                "overwrite": True,
                            },
                        )
                    ],
                    prompt_tokens=20,
                    completion_tokens=20,
                )
            if tool_count == 1:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="req_json",
                            tool_name="create_file",
                            arguments={
                                "filename": "artifacts/requirements.json",
                                "content": json.dumps(self.spec["requirements_json"], indent=2),
                                "overwrite": True,
                            },
                        )
                    ],
                    prompt_tokens=20,
                    completion_tokens=20,
                )
            return LLMResponse(content="Done requirements.", prompt_tokens=10, completion_tokens=5)

        if "System Architect" in sys_msg:
            if tool_count == 0:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="des_md",
                            tool_name="create_file",
                            arguments={
                                "filename": "artifacts/design.md",
                                "content": self.spec["design_md"],
                                "overwrite": True,
                            },
                        )
                    ],
                    prompt_tokens=20,
                    completion_tokens=20,
                )
            if tool_count == 1:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="man_json",
                            tool_name="create_file",
                            arguments={
                                "filename": "artifacts/manifest.json",
                                "content": json.dumps(self.spec["manifest_json"], indent=2),
                                "overwrite": True,
                            },
                        )
                    ],
                    prompt_tokens=20,
                    completion_tokens=20,
                )
            return LLMResponse(content="Done design.", prompt_tokens=10, completion_tokens=5)

        if "Implement source module '" in first_user:
            target = first_user.split("Implement source module '", 1)[1].split("'", 1)[0]
            if tool_count == 0:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id=f"src_{target}",
                            tool_name="create_file",
                            arguments={
                                "filename": target,
                                "content": self.spec["src_code"][target],
                                "overwrite": True,
                            },
                        )
                    ],
                    prompt_tokens=30,
                    completion_tokens=40,
                )
            return LLMResponse(content=f"Done {target}.", prompt_tokens=10, completion_tokens=5)

        if "Author comprehensive pytest tests" in first_user:
            if tool_count == 0:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="tst_1",
                            tool_name="create_file",
                            arguments={
                                "filename": self.spec["test_file"],
                                "content": self.spec["test_code"],
                                "overwrite": True,
                            },
                        )
                    ],
                    prompt_tokens=30,
                    completion_tokens=40,
                )
            return LLMResponse(content="Done tests.", prompt_tokens=10, completion_tokens=5)

        if "read-only correctness, security, maintainability" in first_user or "Reviewer" in sys_msg:
            return LLMResponse(
                content=json.dumps({"verdict": "pass", "summary": "Clean review.", "findings": []}),
                prompt_tokens=20,
                completion_tokens=15,
            )

        if "Generate accurate documentation for project" in first_user:
            if tool_count == 0:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="doc_1",
                            tool_name="create_file",
                            arguments={
                                "filename": "README.md",
                                "content": self.spec["readme_md"],
                                "overwrite": True,
                            },
                        )
                    ],
                    prompt_tokens=20,
                    completion_tokens=20,
                )
            if tool_count == 1:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="doc_2",
                            tool_name="create_file",
                            arguments={
                                "filename": "docs/ARCHITECTURE.md",
                                "content": self.spec["arch_md"],
                                "overwrite": True,
                            },
                        )
                    ],
                    prompt_tokens=20,
                    completion_tokens=20,
                )
            return LLMResponse(content="Done docs.", prompt_tokens=10, completion_tokens=5)

        raise AssertionError(f"Unexpected LLM prompt: {first_user[:140]}")


def test_three_real_project_ideas_complete_all_sdlc_deliverables_with_htmlcov(tmp_path):
    """Projects A, B, and C complete G1-G6, skipped counts, htmlcov, traceability, and RUN_REPORT."""
    base_dir = tmp_path / "runs"
    repo_root = Path(__file__).resolve().parent.parent

    def _offline_venv(project_dir: Path, req_file: Path):
        raw = req_file.read_text(encoding="utf-8", errors="replace") if req_file.exists() else ""
        specs, errs = validate_requirements_lines(raw)
        if errs:
            return False, "; ".join(errs), Path(sys.executable), specs
        return True, None, Path(sys.executable), specs

    for spec in _three_project_specs():
        store = ArtifactStore(run_id=spec["run_id"], base_dir=base_dir)
        el = EventLogger(run_id=spec["run_id"], base_dir=base_dir)
        llm = _ScriptedIdeaLLM(spec)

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
                app_config=_make_cfg(store.project_dir, repo_root),
            )
            state = pipe.run()

        assert state.status == "completed", f"{spec['run_id']} failed: {state.stop_reason}"
        assert state.idea == spec["idea"]
        assert state.get_validation_status()["fully_validated"] is True
        assert not (store.run_dir / ".run.lock").exists()

        # Verify all required artifacts
        for art_name in (
            "requirements.md",
            "requirements.json",
            "design.md",
            "manifest.json",
            "test_report.json",
            "review.json",
            "review.md",
            "traceability.json",
            "traceability.md",
        ):
            assert (store.artifacts_dir / art_name).is_file(), f"Missing {art_name}"
        assert (store.project_dir / "README.md").is_file()
        assert (store.project_dir / "docs" / "ARCHITECTURE.md").is_file()
        assert (store.project_dir / "htmlcov" / "index.html").is_file()
        assert (store.run_dir / "RUN_REPORT.md").is_file()

        tr = json.loads((store.artifacts_dir / "test_report.json").read_text(encoding="utf-8"))
        assert tr["skipped"] == spec["expected_skipped"]
        assert tr["passed"] > 0 and tr["failed"] == 0 and tr["coverage"] >= 80.0
        report_txt = (store.run_dir / "RUN_REPORT.md").read_text(encoding="utf-8")
        assert f"- **Skipped**: {spec['expected_skipped']}" in report_txt

        # Verify project-specific outputs and absence of unrelated project markers
        combined = "\n".join(
            [
                (store.artifacts_dir / "requirements.json").read_text(encoding="utf-8"),
                (store.artifacts_dir / "design.md").read_text(encoding="utf-8"),
                (store.project_dir / "README.md").read_text(encoding="utf-8"),
                (store.project_dir / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8"),
            ]
        ).lower()
        for term in spec["expected_terms"]:
            assert term in combined
        for bad in spec["forbidden_terms"]:
            assert bad not in combined


def test_run_lock_prevents_duplicate_execution_and_stale_in_progress_resumes(tmp_path):
    """Live .run.lock blocks concurrent duplicate execution; stale in_progress can resume safely."""
    base_dir = tmp_path / "runs"
    run_id = "run_lock_and_stale_test"
    store = ArtifactStore(run_id=run_id, base_dir=base_dir)
    el = EventLogger(run_id=run_id, base_dir=base_dir)

    st = PipelineState(run_id=run_id, idea="Async URL shortener", status="in_progress")
    st.current_stage = "design"
    st.mark_stage_completed("requirements", tokens=100, iterations=1, duration=0.5, gate_passed=True)
    st.save(store)

    # 1. Active PID lock blocks duplicate pipeline start and disables dashboard resume
    (store.run_dir / ".run.lock").write_text(
        json.dumps({"pid": os.getpid(), "token": "active_tok", "run_id": run_id}),
        encoding="utf-8",
    )
    locked, pid = is_run_actively_locked(store.run_dir)
    assert locked is True and pid == os.getpid()
    snap_locked = ui_app.build_dashboard_snapshot(base_dir, run_id)
    assert snap_locked["live_status"]["can_resume"] is False
    assert "duplicate execution blocked" in snap_locked["live_status"]["resume_reason"].lower()

    with pytest.raises(RuntimeError, match="already executing"):
        FactoryPipeline(
            config=PipelineConfig(idea="Async URL shortener", run_id=run_id, resume=True),
            store=store,
            event_logger=el,
        ).run()

    # 2. Dead PID lock represents a stale interrupted run -> dashboard enables safe resume and pipeline recovers
    (store.run_dir / ".run.lock").write_text(
        json.dumps({"pid": 99999999, "token": "dead_tok", "run_id": run_id}),
        encoding="utf-8",
    )
    snap_stale = ui_app.build_dashboard_snapshot(base_dir, run_id)
    assert snap_stale["live_status"]["status"] == "interrupted"
    assert snap_stale["live_status"]["can_resume"] is True

    p_resume = FactoryPipeline(
        config=PipelineConfig(idea="Async URL shortener", run_id=run_id, resume=True),
        store=store,
        event_logger=el,
    )
    def _ok_stage(stg_name: str, status: str = "completed"):
        def _fn() -> tuple[bool, str | None]:
            p_resume.state.mark_stage_completed(
                stg_name, tokens=10, iterations=1, duration=0.1, gate_passed=True
            )
            if status == "skipped":
                p_resume.state.mark_stage_skipped(stg_name, "0 defects", gate_passed=True)
            return True, None
        return _fn

    with (
        patch.object(p_resume, "_run_design_stage", side_effect=_ok_stage("design")),
        patch.object(p_resume, "_run_development_stage", side_effect=_ok_stage("development")),
        patch.object(p_resume, "_run_testing_stage", side_effect=_ok_stage("testing")),
        patch.object(p_resume, "_run_debugging_stage", side_effect=_ok_stage("debugging", "skipped")),
        patch.object(p_resume, "_run_review_stage", side_effect=_ok_stage("review")),
        patch.object(p_resume, "_run_documentation_stage", side_effect=_ok_stage("documentation")),
        patch("devfactory.orchestrator.pipeline.build_traceability_matrix"),
    ):
        final_st = p_resume.run()

    assert final_st.status == "completed"
    assert final_st.stages["requirements"].reused is True
    assert not (store.run_dir / ".run.lock").exists()


def test_traceability_error_or_unhandled_crash_prevents_completed_status(tmp_path):
    """Unhandled exceptions and traceability errors fail cleanly instead of leaving in_progress or completed."""
    base_dir = tmp_path / "runs"
    run_id = "run_no_false_complete"
    store = ArtifactStore(run_id=run_id, base_dir=base_dir)
    el = EventLogger(run_id=run_id, base_dir=base_dir)

    pipe = FactoryPipeline(
        config=PipelineConfig(idea="Online bookstore app", run_id=run_id),
        store=store,
        event_logger=el,
    )
    with (
        patch.object(pipe, "_run_requirements_stage", return_value=(True, None)),
        patch.object(pipe, "_run_design_stage", return_value=(True, None)),
        patch.object(pipe, "_run_development_stage", return_value=(True, None)),
        patch.object(pipe, "_run_testing_stage", return_value=(True, None)),
        patch.object(pipe, "_run_debugging_stage", return_value=(True, None)),
        patch.object(pipe, "_run_review_stage", return_value=(True, None)),
        patch.object(pipe, "_run_documentation_stage", return_value=(True, None)),
        patch(
            "devfactory.orchestrator.pipeline.build_traceability_matrix",
            side_effect=RuntimeError("Traceability corruption"),
        ),
    ):
        out = pipe.run()

    assert out.status == "failed"
    assert "Traceability generation failed" in (out.stop_reason or "")
    assert not (store.run_dir / ".run.lock").exists()

    # Unhandled crash inside stage marks status failed (never stranded as in_progress)
    run_id2 = "run_crash_no_strand"
    store2 = ArtifactStore(run_id=run_id2, base_dir=base_dir)
    pipe2 = FactoryPipeline(
        config=PipelineConfig(idea="Job portal", run_id=run_id2),
        store=store2,
        event_logger=EventLogger(run_id=run_id2, base_dir=base_dir),
    )
    with patch.object(
        pipe2, "_run_stage_with_recovery", side_effect=RuntimeError("Unexpected boom")
    ):
        out2 = pipe2.run()

    assert out2.status == "failed"
    assert "Unexpected boom" in (out2.stop_reason or "")
    assert not (store2.run_dir / ".run.lock").exists()
