"""
tests/test_step10_evaluation.py
===============================

Unit tests for DevFactory AI Step 10 Benchmark Evaluation Harness:
1. Validates benchmarks/ideas.json structure and complexity progression.
2. BenchmarkRunResult dataclass serialization / deserialization.
3. docs/EVALUATION.md report generation with results table, A vs B comparisons, and honest failure diagnosis.
4. Result persistence in eval_results.json.
"""

from benchmarks.evaluate import (
    IDEAS_FILE,
    BenchmarkRunResult,
    generate_evaluation_markdown,
    load_ideas,
    load_saved_results,
    save_results,
)


class TestBenchmarkSuiteStructure:
    """Tests verifying benchmark configuration and dataset integrity."""

    def test_ideas_json_structure(self):
        """Verify ideas.json exists and contains 4 tasks of increasing complexity."""
        assert IDEAS_FILE.exists(), "benchmarks/ideas.json file must exist"
        ideas = load_ideas()
        assert len(ideas) == 4, f"Expected 4 benchmark ideas, found {len(ideas)}"

        expected_complexities = ["low", "medium", "high", "very_high"]
        actual_complexities = [i["complexity"] for i in ideas]
        assert actual_complexities == expected_complexities

        for item in ideas:
            assert "id" in item and item["id"].startswith("idea_")
            assert "name" in item and len(item["name"]) > 3
            assert "description" in item and len(item["description"]) > 10


class TestBenchmarkDataModels:
    """Tests for BenchmarkRunResult serialization and persistence."""

    def test_benchmark_result_serialization(self):
        result = BenchmarkRunResult(
            idea_id="idea_test",
            idea_name="Test Idea",
            complexity="low",
            system="A (CodeMate)",
            status="completed",
            success=True,
            requirements_covered_pct=100.0,
            tests_generated=5,
            tests_passed=5,
            coverage_pct=88.5,
            debug_cycles=1,
            tokens=15000,
            wall_time=12.4,
            error_summary=None,
        )

        data = result.to_dict()
        assert data["idea_id"] == "idea_test"
        assert data["coverage_pct"] == 88.5
        assert data["tokens"] == 15000

        reconstructed = BenchmarkRunResult.from_dict(data)
        assert reconstructed.idea_name == "Test Idea"
        assert reconstructed.success is True

    def test_save_and_load_results_roundtrip(self, tmp_path, monkeypatch):
        test_file = tmp_path / "test_results.json"
        monkeypatch.setattr("benchmarks.evaluate.RESULTS_FILE", test_file)

        results = [
            BenchmarkRunResult(
                idea_id="idea_1",
                idea_name="Idea 1",
                complexity="low",
                system="A (CodeMate)",
                status="completed",
                success=True,
                requirements_covered_pct=100.0,
                tests_generated=4,
                tests_passed=4,
                coverage_pct=80.0,
                debug_cycles=0,
                tokens=10000,
                wall_time=8.5,
            ),
            BenchmarkRunResult(
                idea_id="idea_1",
                idea_name="Idea 1",
                complexity="low",
                system="B (DevFactory)",
                status="completed",
                success=True,
                requirements_covered_pct=100.0,
                tests_generated=8,
                tests_passed=8,
                coverage_pct=92.0,
                debug_cycles=1,
                tokens=45000,
                wall_time=25.0,
            ),
        ]

        save_results(results)
        loaded = load_saved_results()

        assert len(loaded) == 2
        assert loaded[0].system == "A (CodeMate)"
        assert loaded[1].system == "B (DevFactory)"
        assert loaded[1].coverage_pct == 92.0


class TestEvaluationMarkdownGeneration:
    """Tests for generating comprehensive, honest evaluation reports."""

    def test_markdown_generation_with_success_and_failure(self):
        results = [
            BenchmarkRunResult(
                idea_id="idea_expense_tracker",
                idea_name="Expense Tracker CLI",
                complexity="low",
                system="A (CodeMate)",
                status="completed",
                success=True,
                requirements_covered_pct=100.0,
                tests_generated=4,
                tests_passed=4,
                coverage_pct=82.0,
                debug_cycles=1,
                tokens=18000,
                wall_time=14.2,
            ),
            BenchmarkRunResult(
                idea_id="idea_expense_tracker",
                idea_name="Expense Tracker CLI",
                complexity="low",
                system="B (DevFactory)",
                status="completed",
                success=True,
                requirements_covered_pct=100.0,
                tests_generated=6,
                tests_passed=6,
                coverage_pct=91.0,
                debug_cycles=0,
                tokens=42000,
                wall_time=28.5,
            ),
            BenchmarkRunResult(
                idea_id="idea_library_api",
                idea_name="Library Management REST API",
                complexity="high",
                system="A (CodeMate)",
                status="failed",
                success=False,
                requirements_covered_pct=30.0,
                tests_generated=3,
                tests_passed=1,
                coverage_pct=25.0,
                debug_cycles=4,
                tokens=35000,
                wall_time=45.0,
                error_summary="Hit maximum iterations before writing complete router and tests",
            ),
            BenchmarkRunResult(
                idea_id="idea_library_api",
                idea_name="Library Management REST API",
                complexity="high",
                system="B (DevFactory)",
                status="completed",
                success=True,
                requirements_covered_pct=100.0,
                tests_generated=13,
                tests_passed=13,
                coverage_pct=71.0,
                debug_cycles=11,
                tokens=99735,
                wall_time=59.0,
            ),
        ]

        md = generate_evaluation_markdown(results)

        # Check key sections
        assert "# DevFactory AI vs CodeMate AI — Benchmark Evaluation Report" in md
        assert "## 2. Benchmark Results Table" in md
        assert "## 3. System A vs System B Comparative Analysis" in md
        assert "## 4. Honest Failure & Edge-Case Analysis" in md
        assert "## 5. Viva Defense Summary" in md

        # Check table contents
        assert "Expense Tracker CLI" in md
        assert "Library Management REST API" in md
        assert "99,735" in md
        assert "71.0%" in md

        # Check honest failure reporting
        assert "Hit maximum iterations before writing complete router and tests" in md
        assert "❌ A (CodeMate) on Library Management REST API" in md
