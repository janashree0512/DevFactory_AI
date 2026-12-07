"""
devfactory/artifacts/store.py
=============================

ArtifactStore bound to an isolated runs/<run_id>/ execution folder.
Manages persistent JSON and Markdown artifacts, as well as the
isolated target codebase workspace under runs/<run_id>/project/.
"""

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any


class ArtifactStore:
    """
    Manages persistent storage and retrieval of artifacts and code
    for a single DevFactory execution run.
    """

    def __init__(self, run_id: str, base_dir: Path | None = None):
        self.run_id = run_id
        self.base_dir = Path(base_dir).resolve() if base_dir else Path("runs").resolve()
        self.run_dir = self.base_dir / run_id
        self.artifacts_dir = self.run_dir / "artifacts"
        self.project_dir = self.run_dir / "project"

        # Ensure directory structure exists
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.project_dir.mkdir(parents=True, exist_ok=True)

    def _normalize_name(self, name: str, extension: str) -> str:
        name_clean = name.strip()
        if not name_clean.endswith(extension):
            name_clean = f"{name_clean}{extension}"
        return name_clean

    def save_json(self, name: str, data: Any) -> Path:
        """
        Save a dictionary, list, or dataclass model as formatted JSON.
        """
        filename = self._normalize_name(name, ".json")
        target_path = self.artifacts_dir / filename

        # Convert dataclasses or models with to_dict()
        if hasattr(data, "to_dict") and callable(data.to_dict):
            payload = data.to_dict()
        elif is_dataclass(data):
            payload = asdict(data)
        else:
            payload = data

        with open(target_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        return target_path

    def load_json(self, name: str) -> Any:
        """
        Load and parse a JSON artifact by name.
        """
        filename = self._normalize_name(name, ".json")
        target_path = self.artifacts_dir / filename
        if not target_path.exists():
            raise FileNotFoundError(
                f"Artifact JSON not found: '{filename}' in {self.artifacts_dir}"
            )

        with open(target_path, encoding="utf-8") as f:
            return json.load(f)

    def save_markdown(self, name: str, content: str) -> Path:
        """
        Save markdown or text content as an artifact.
        """
        filename = self._normalize_name(name, ".md")
        target_path = self.artifacts_dir / filename
        target_path.write_text(content, encoding="utf-8")
        return target_path

    def load_markdown(self, name: str) -> str:
        """
        Load markdown or text content of an artifact.
        """
        filename = self._normalize_name(name, ".md")
        target_path = self.artifacts_dir / filename
        if not target_path.exists():
            raise FileNotFoundError(
                f"Artifact Markdown not found: '{filename}' in {self.artifacts_dir}"
            )
        return target_path.read_text(encoding="utf-8")

    def save_project_file(self, rel_path: str, content: str) -> Path:
        """
        Save code or resources directly into the run's project workspace.
        """
        target = (self.project_dir / rel_path).resolve()
        target.relative_to(self.project_dir.resolve())  # Jail check
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target

    def load_project_file(self, rel_path: str) -> str:
        """
        Load code or file from the run's project workspace.
        """
        target = (self.project_dir / rel_path).resolve()
        target.relative_to(self.project_dir.resolve())
        if not target.exists():
            raise FileNotFoundError(f"Project file not found: '{rel_path}' in {self.project_dir}")
        return target.read_text(encoding="utf-8")

    def list_artifacts(self) -> list[str]:
        """
        List all saved artifact filenames in this run.
        """
        if not self.artifacts_dir.exists():
            return []
        return sorted([p.name for p in self.artifacts_dir.iterdir() if p.is_file()])

    def list_project_files(self) -> list[str]:
        """
        List all relative paths of files in the project directory.
        """
        if not self.project_dir.exists():
            return []
        files = []
        for p in self.project_dir.rglob("*"):
            if p.is_file():
                rel = str(p.relative_to(self.project_dir)).replace("\\", "/")
                files.append(rel)
        return sorted(files)
