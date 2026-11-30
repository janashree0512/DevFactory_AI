"""
devfactory/observability/events.py
==================================

Append-only event logger storing execution records in runs/<run_id>/events.jsonl.
Tracks timestamps, SDLC stages, agent activity, tool calls, and lifecycle events.
"""

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from devfactory.observability.redaction import sanitize_data


@dataclass
class DevFactoryEvent:
    """Represents a single immutable runtime event in an SDLC execution run."""
    timestamp: str
    run_id: str
    stage: str
    agent: str
    event_type: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DevFactoryEvent":
        return cls(
            timestamp=str(data.get("timestamp", "")),
            run_id=str(data.get("run_id", "")),
            stage=str(data.get("stage", "")),
            agent=str(data.get("agent", "")),
            event_type=str(data.get("event_type", "")),
            details=dict(data.get("details", {}))
        )


class EventLogger:
    """
    Append-only thread-safe event logger bound to runs/<run_id>/events.jsonl.
    """

    def __init__(self, run_id: str, base_dir: Path | None = None, events_path: Path | None = None):
        self.run_id = run_id
        if events_path:
            self.events_file = Path(events_path).resolve()
        else:
            base = Path(base_dir).resolve() if base_dir else Path("runs").resolve()
            self.events_file = base / run_id / "events.jsonl"

        self.events_file.parent.mkdir(parents=True, exist_ok=True)

    def log(
        self,
        stage: str,
        agent: str,
        event_type: str,
        details: dict[str, Any] | None = None
    ) -> DevFactoryEvent:
        """
        Append an event to the events.jsonl file and return the created event instance.
        """
        now_iso = datetime.now(timezone.utc).isoformat()
        cleaned_details = sanitize_data(details or {})
        event = DevFactoryEvent(
            timestamp=now_iso,
            run_id=self.run_id,
            stage=stage,
            agent=agent,
            event_type=event_type,
            details=cleaned_details
        )

        line = json.dumps(event.to_dict()) + "\n"
        with open(self.events_file, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()

        return event

    def read_events(self) -> list[dict[str, Any]]:
        """
        Read all logged events from the events.jsonl file.
        """
        if not self.events_file.exists():
            return []

        events: list[dict[str, Any]] = []
        with open(self.events_file, encoding="utf-8") as f:
            for line in f:
                line_str = line.strip()
                if line_str:
                    try:
                        events.append(json.loads(line_str))
                    except json.JSONDecodeError:
                        continue
        return events

    def filter_events(
        self,
        agent: str | None = None,
        stage: str | None = None,
        event_type: str | None = None
    ) -> list[dict[str, Any]]:
        """
        Filter recorded events by agent name, stage, or event type.
        """
        events = self.read_events()
        filtered = []
        for e in events:
            if agent and e.get("agent") != agent:
                continue
            if stage and e.get("stage") != stage:
                continue
            if event_type and e.get("event_type") != event_type:
                continue
            filtered.append(e)
        return filtered
