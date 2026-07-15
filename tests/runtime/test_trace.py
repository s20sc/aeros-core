"""Tests for ExecutionTrace and TraceStep."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from aeros.runtime.trace import ExecutionTrace, TraceStep

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def trace() -> ExecutionTrace:
    """Return a fresh ExecutionTrace instance."""
    return ExecutionTrace()


@pytest.fixture()
def started_trace(trace: ExecutionTrace) -> ExecutionTrace:
    """Return a trace that has been started with a sample task."""
    trace.start("pick_and_place")
    return trace


@pytest.fixture()
def full_trace(started_trace: ExecutionTrace) -> ExecutionTrace:
    """Return a trace with a few steps and finished."""
    started_trace.add_step("s1", "perception.detect", "success")
    started_trace.add_step("s2", "arm.reach", "failed", reason="collision", attempt=1)
    started_trace.add_step("s2", "arm.reach", "success", attempt=2)
    started_trace.finish("success")
    return started_trace


# ---------------------------------------------------------------------------
# 1. start + add_step + finish basic flow
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_basic_lifecycle(trace: ExecutionTrace) -> None:
    """start/add_step/finish update the trace state correctly."""
    trace.start("test_task")
    snap = trace.snapshot()
    assert snap["task"] == "test_task"
    assert snap["result"] == "running"
    assert snap["steps"] == []

    trace.add_step("s1", "skill.foo", "success")
    snap = trace.snapshot()
    assert len(snap["steps"]) == 1
    assert snap["steps"][0]["id"] == "s1"
    assert snap["steps"][0]["skill"] == "skill.foo"
    assert snap["steps"][0]["status"] == "success"

    trace.finish("success")
    snap = trace.snapshot()
    assert snap["result"] == "success"
    assert snap["finished_at"] != ""


@pytest.mark.unit
def test_add_step_before_start_is_noop(trace: ExecutionTrace) -> None:
    """add_step before start should not raise and should not add steps."""
    trace.add_step("s1", "skill.foo", "running")
    assert trace.snapshot()["steps"] == []


@pytest.mark.unit
def test_start_resets_previous_trace(trace: ExecutionTrace) -> None:
    """Calling start() a second time resets all previous state."""
    trace.start("task_a")
    trace.add_step("s1", "skill.a", "success")
    trace.start("task_b")
    snap = trace.snapshot()
    assert snap["task"] == "task_b"
    assert snap["steps"] == []


# ---------------------------------------------------------------------------
# 2. snapshot returns correct structure
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_snapshot_structure(full_trace: ExecutionTrace) -> None:
    """snapshot() contains all expected top-level keys."""
    snap = full_trace.snapshot()
    assert set(snap.keys()) == {"task", "started_at", "finished_at", "result", "steps"}
    assert snap["task"] == "pick_and_place"
    assert snap["result"] == "success"
    assert len(snap["steps"]) == 3  # two s2 entries + one s1


@pytest.mark.unit
def test_snapshot_step_wire_keys(full_trace: ExecutionTrace) -> None:
    """Each step dict uses wire-format keys: id, time, time_ms (not step_id/timestamp)."""
    step = full_trace.snapshot()["steps"][0]
    assert "id" in step
    assert "time" in step
    assert "time_ms" in step
    assert "step_id" not in step
    assert "timestamp" not in step


@pytest.mark.unit
def test_snapshot_is_independent_copy(started_trace: ExecutionTrace) -> None:
    """Mutating the returned snapshot dict must not affect the trace internals."""
    snap1 = started_trace.snapshot()
    snap1["task"] = "mutated"
    snap2 = started_trace.snapshot()
    assert snap2["task"] == "pick_and_place"


# ---------------------------------------------------------------------------
# 3. export_json returns valid JSON
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_export_json_valid(full_trace: ExecutionTrace) -> None:
    """export_json() returns a string that parses as valid JSON."""
    raw = full_trace.export_json()
    assert isinstance(raw, str)
    parsed = json.loads(raw)
    assert parsed["task"] == "pick_and_place"
    assert isinstance(parsed["steps"], list)


@pytest.mark.unit
def test_export_json_empty_trace(trace: ExecutionTrace) -> None:
    """export_json() on an un-started trace returns valid JSON with empty state."""
    raw = trace.export_json()
    parsed = json.loads(raw)
    assert parsed["result"] == "idle"
    assert parsed["steps"] == []


# ---------------------------------------------------------------------------
# 4. save writes to file
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_save_creates_file(full_trace: ExecutionTrace, tmp_path: Path) -> None:
    """save() writes a JSON file and returns the path."""
    result_path = full_trace.save(tmp_path)
    assert result_path is not None
    assert result_path.exists()
    parsed = json.loads(result_path.read_text(encoding="utf-8"))
    assert parsed["task"] == "pick_and_place"


@pytest.mark.unit
def test_save_without_start_returns_none(trace: ExecutionTrace, tmp_path: Path) -> None:
    """save() returns None when no trace has been started."""
    assert trace.save(tmp_path) is None


@pytest.mark.unit
def test_save_creates_directory(full_trace: ExecutionTrace, tmp_path: Path) -> None:
    """save() creates nested directories if they don't exist."""
    nested = tmp_path / "a" / "b" / "c"
    path = full_trace.save(nested)
    assert path is not None and path.exists()


# ---------------------------------------------------------------------------
# 5. visualize returns string
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_visualize_returns_string(full_trace: ExecutionTrace) -> None:
    """visualize() returns a non-empty string."""
    result = full_trace.visualize()
    assert isinstance(result, str)
    assert "pick_and_place" in result
    assert "success" in result


@pytest.mark.unit
def test_visualize_no_trace(trace: ExecutionTrace) -> None:
    """visualize() on an un-started trace returns a descriptive string."""
    result = trace.visualize()
    assert isinstance(result, str)
    assert "No execution trace" in result


@pytest.mark.unit
def test_visualize_shows_retry(started_trace: ExecutionTrace) -> None:
    """visualize() annotates steps that had failures before success."""
    started_trace.add_step("s1", "arm.reach", "failed", attempt=1)
    started_trace.add_step("s1", "arm.reach", "success", attempt=2)
    result = started_trace.visualize()
    assert "retry x1" in result


# ---------------------------------------------------------------------------
# 6. generate_mermaid returns valid Mermaid code
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_generate_mermaid_structure(full_trace: ExecutionTrace) -> None:
    """generate_mermaid() returns a string starting with 'graph LR'."""
    mermaid = full_trace.generate_mermaid()
    assert mermaid is not None
    assert mermaid.startswith("graph LR")
    assert "classDef success" in mermaid
    assert "classDef failed" in mermaid


@pytest.mark.unit
def test_generate_mermaid_no_trace(trace: ExecutionTrace) -> None:
    """generate_mermaid() returns None when no trace has been started."""
    assert trace.generate_mermaid() is None


@pytest.mark.unit
def test_generate_mermaid_recovery_arrow(started_trace: ExecutionTrace) -> None:
    """generate_mermaid() uses dotted arrow for recovery steps."""
    started_trace.add_step("s1", "arm.reach", "failed")
    started_trace.add_step("s1_recovery", "arm.recover", "success")
    mermaid = started_trace.generate_mermaid()
    assert mermaid is not None
    assert "-.->|fallback|" in mermaid


@pytest.mark.unit
def test_generate_mermaid_class_applied(full_trace: ExecutionTrace) -> None:
    """generate_mermaid() applies success/failed class to correct nodes."""
    mermaid = full_trace.generate_mermaid()
    assert mermaid is not None
    lines = mermaid.splitlines()
    class_lines = [line for line in lines if line.strip().startswith("class ")]
    assert any("success" in line for line in class_lines)


# ---------------------------------------------------------------------------
# 7. Thread safety
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_thread_safety_concurrent_add_step(trace: ExecutionTrace) -> None:
    """Concurrent add_step calls from multiple threads must not lose data."""
    trace.start("concurrent_task")
    n_threads = 20
    steps_per_thread = 10

    def worker(thread_id: int) -> None:
        for i in range(steps_per_thread):
            trace.add_step(f"t{thread_id}_s{i}", "skill.x", "success")

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    snap = trace.snapshot()
    assert len(snap["steps"]) == n_threads * steps_per_thread


@pytest.mark.unit
def test_thread_safety_concurrent_snapshot(trace: ExecutionTrace) -> None:
    """snapshot() called concurrently with add_step must not raise."""
    trace.start("concurrent_snap")
    errors: list[Exception] = []

    def writer() -> None:
        for i in range(50):
            trace.add_step(f"s{i}", "skill.y", "running")

    def reader() -> None:
        for _ in range(50):
            try:
                trace.snapshot()
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

    t1 = threading.Thread(target=writer)
    t2 = threading.Thread(target=reader)
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert errors == []


# ---------------------------------------------------------------------------
# 8. live_path auto-write
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_live_path_written_on_start(trace: ExecutionTrace, tmp_path: Path) -> None:
    """set_live_path causes the file to be written on start()."""
    live = tmp_path / "live.json"
    trace.set_live_path(live)
    trace.start("live_task")
    assert live.exists()
    parsed = json.loads(live.read_text(encoding="utf-8"))
    assert parsed["task"] == "live_task"


@pytest.mark.unit
def test_live_path_updated_on_add_step(trace: ExecutionTrace, tmp_path: Path) -> None:
    """add_step updates the live file."""
    live = tmp_path / "live.json"
    trace.set_live_path(live)
    trace.start("live_task")
    trace.add_step("s1", "skill.a", "success")
    parsed = json.loads(live.read_text(encoding="utf-8"))
    assert len(parsed["steps"]) == 1


@pytest.mark.unit
def test_live_path_updated_on_finish(trace: ExecutionTrace, tmp_path: Path) -> None:
    """finish() updates the live file with the final result."""
    live = tmp_path / "live.json"
    trace.set_live_path(live)
    trace.start("live_task")
    trace.finish("success")
    parsed = json.loads(live.read_text(encoding="utf-8"))
    assert parsed["result"] == "success"


@pytest.mark.unit
def test_live_path_creates_nested_dir(trace: ExecutionTrace, tmp_path: Path) -> None:
    """set_live_path handles non-existent parent directories."""
    live = tmp_path / "a" / "b" / "live.json"
    trace.set_live_path(live)
    trace.start("live_task")
    assert live.exists()


# ---------------------------------------------------------------------------
# TraceStep dataclass
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_trace_step_is_frozen() -> None:
    """TraceStep is immutable — attribute assignment must raise."""
    step = TraceStep(step_id="s1", skill="foo", status="success")
    with pytest.raises(AttributeError):
        step.skill = "bar"  # type: ignore[misc]


@pytest.mark.unit
def test_trace_step_defaults() -> None:
    """TraceStep has sensible defaults for optional fields."""
    step = TraceStep(step_id="s1", skill="foo", status="running")
    assert step.reason is None
    assert step.attempt == 1
    assert step.world_state is None
