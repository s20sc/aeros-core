"""Execution trace: record, visualize, and export task execution steps."""

from __future__ import annotations

import datetime
import json
import logging
import threading
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TraceStep:
    """Immutable record of a single execution step."""

    step_id: str
    skill: str
    status: str  # "running" | "success" | "failed"
    reason: str | None = None
    attempt: int = 1
    timestamp: str = ""
    timestamp_ms: float = 0.0
    world_state: dict[str, Any] | None = None


class ExecutionTrace:
    """Thread-safe execution trace that records, visualizes, and exports task steps."""

    def __init__(self) -> None:
        self._task: str = ""
        self._steps: list[TraceStep] = []
        self._result: str = "idle"
        self._started_at: str = ""
        self._finished_at: str = ""
        self._live_path: Path | None = None
        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self, task_name: str) -> None:
        """Begin a new trace for the given task, resetting any previous state."""
        with self._lock:
            self._task = task_name
            self._steps = []
            self._result = "running"
            self._started_at = datetime.datetime.now().isoformat(timespec="seconds")
            self._finished_at = ""
        self._write_live()

    def add_step(
        self,
        step_id: str,
        skill: str,
        status: str,
        reason: str | None = None,
        attempt: int = 1,
        world_state: dict[str, Any] | None = None,
    ) -> None:
        """Append a step record; no-op if trace has not been started."""
        with self._lock:
            if not self._task:
                logger.warning("add_step called before start(); ignoring step %s", step_id)
                return
            now = datetime.datetime.now()
            step = TraceStep(
                step_id=step_id,
                skill=skill,
                status=status,
                reason=reason,
                attempt=attempt,
                timestamp=now.isoformat(timespec="seconds"),
                timestamp_ms=now.timestamp() * 1000,
                world_state=world_state,
            )
            self._steps.append(step)
        self._write_live()

    def finish(self, result: str) -> None:
        """Mark the trace as finished with the given result string."""
        with self._lock:
            self._result = result
            self._finished_at = datetime.datetime.now().isoformat(timespec="seconds")
        self._write_live()

    # ------------------------------------------------------------------
    # Read / export
    # ------------------------------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        """Return a deep copy of the current trace as a plain dict."""
        with self._lock:
            steps_list: list[dict[str, Any]] = []
            for s in self._steps:
                d = asdict(s)
                # rename step_id -> id and timestamp -> time for wire format compatibility
                d["id"] = d.pop("step_id")
                d["time"] = d.pop("timestamp")
                d["time_ms"] = d.pop("timestamp_ms")
                steps_list.append(d)
            return {
                "task": self._task,
                "started_at": self._started_at,
                "finished_at": self._finished_at,
                "result": self._result,
                "steps": steps_list,
            }

    def export_json(self) -> str:
        """Serialize the current trace to a JSON string."""
        return json.dumps(self.snapshot(), indent=2)

    def save(self, directory: str | Path = ".") -> Path | None:
        """Write the trace JSON to a timestamped file; returns the path or None."""
        with self._lock:
            if not self._task:
                logger.warning("save() called with no active trace; nothing written")
                return None
            ts = self._started_at.replace(":", "-")
        dest = Path(directory)
        dest.mkdir(parents=True, exist_ok=True)
        filepath = dest / f"trace_{ts}.json"
        filepath.write_text(self.export_json(), encoding="utf-8")
        logger.info("Trace exported to %s", filepath)
        return filepath

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------

    def visualize(self) -> str:
        """Return a compact one-line execution graph string."""
        with self._lock:
            task = self._task
            result = self._result
            steps = list(self._steps)

        if not task:
            return "No execution trace yet."

        grouped: OrderedDict[str, dict[str, Any]] = OrderedDict()
        for step in steps:
            sid = step.step_id
            if sid not in grouped:
                grouped[sid] = {"skill": step.skill, "fail_count": 0, "final_status": "running"}
            if step.status == "failed":
                grouped[sid]["fail_count"] += 1
            grouped[sid]["final_status"] = step.status

        nodes: list[str] = []
        for info in grouped.values():
            label: str = info["skill"]
            fc: int = info["fail_count"]
            fs: str = info["final_status"]
            if fc > 0 and fs == "success":
                label = f"{label}(retry x{fc})"
            elif fc > 0 and fs == "failed":
                label = f"{label}(FAIL x{fc})"
            nodes.append(label)

        chain = " -> ".join(nodes)
        return f"{task} [{result}]:\n  {chain}"

    def generate_mermaid(self) -> str | None:
        """Return a Mermaid LR flowchart string, or None if no trace exists."""
        with self._lock:
            task = self._task
            steps = list(self._steps)

        if not task:
            return None

        # Collapse repeated step_ids into final status per step
        step_results: dict[str, dict[str, Any]] = {}
        for step in steps:
            sid = step.step_id
            if sid not in step_results:
                step_results[sid] = {
                    "skill": step.skill,
                    "status": "running",
                    "reason": None,
                    "attempts": 0,
                }
            step_results[sid]["status"] = step.status
            step_results[sid]["reason"] = step.reason
            if step.status == "running":
                step_results[sid]["attempts"] += 1

        lines: list[str] = ["graph LR"]
        ordered = list(step_results.items())

        for i, (sid, info) in enumerate(ordered):
            skill_safe = info["skill"].replace(".", "_")
            label: str = info["skill"]
            status: str = info["status"]
            label_extra = ""

            if status == "failed":
                reason = info.get("reason") or "failed"
                label_extra = f"\\n{reason}"

            attempts: int = info["attempts"]
            if attempts > 1:
                label_extra += f"\\n({attempts} attempts)"

            node_id = f"{sid}_{skill_safe}"
            lines.append(f'    {node_id}["{label}{label_extra}"]')

            if i > 0:
                prev_sid, prev_info = ordered[i - 1]
                prev_skill = prev_info["skill"].replace(".", "_")
                prev_node = f"{prev_sid}_{prev_skill}"
                if "_recovery" in sid:
                    lines.append(f"    {prev_node} -.->|fallback| {node_id}")
                else:
                    lines.append(f"    {prev_node} --> {node_id}")

        lines.append("")
        lines.append("    classDef success fill:#2d6,stroke:#1a4,color:#fff")
        lines.append("    classDef failed fill:#d33,stroke:#a11,color:#fff")

        for sid, info in step_results.items():
            skill_safe = info["skill"].replace(".", "_")
            node_id = f"{sid}_{skill_safe}"
            if info["status"] == "success":
                lines.append(f"    class {node_id} success")
            elif info["status"] == "failed":
                lines.append(f"    class {node_id} failed")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Live path
    # ------------------------------------------------------------------

    def set_live_path(self, path: str | Path) -> None:
        """Set a file path where the trace is written after every mutation."""
        with self._lock:
            self._live_path = Path(path)

    def _write_live(self) -> None:
        """Write current trace to the live path if one is configured."""
        with self._lock:
            live_path = self._live_path
        if live_path is None:
            return
        try:
            live_path.parent.mkdir(parents=True, exist_ok=True)
            live_path.write_text(self.export_json(), encoding="utf-8")
        except OSError:
            logger.exception("Failed to write live trace to %s", live_path)
