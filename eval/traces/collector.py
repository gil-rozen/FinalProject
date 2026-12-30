"""
Non-interactive trace & artifact collector for `ManagerAgent`.

`HarnessState.__post_init__` overwrites `eval/traces/_scratch/active_traces.jsonl`
on every run. This collector invokes `ManagerAgent.execute_workflow(task.user_spec)`
headlessly (never passing `task.category` or `task.task_id` to the agent), clears
any stale active trace before launch, and immediately snapshots generated
artifacts under the standardized per-task layout:

    eval/traces/_scratch/artifacts/
        suite_manifest.json        # active suite run_id, task_ids, and collected paths
        <task_id>/
            candidate_game.py      # latest repeat copy for quick inspection
            traces.jsonl           # latest repeat copy for quick inspection
            run_metadata.json      # latest repeat metadata
            rep_<idx>/
                candidate_game.py  # isolated repeat snapshot
                traces.jsonl       # isolated repeat snapshot
                run_metadata.json  # isolated repeat metadata
"""

from dataclasses import dataclass
import datetime
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import uuid

from eval.config import (
    REPO_ROOT,
    SCRATCH_ARTIFACTS_DIR,
    STATE_TRACE_FILE,
    atomic_write_text,
    ensure_path_within_root,
    redact_secrets,
    repeat_artifact_dir,
    task_artifact_dir,
    validate_safe_task_id,
)
from eval.tasks import TASKS, TaskSpec


@dataclass(frozen=True)
class CollectedRun:
    task_id: str
    rep_index: int
    task_dir: Path
    run_dir: Path
    trace_path: Path
    code_path: Path
    metadata_path: Path
    latest_trace_path: Path
    latest_code_path: Path
    latest_metadata_path: Path
    trace_copied: bool
    is_complete: bool
    syntax_valid: bool
    execution_success: bool
    game_name: str
    app_archetype: str
    run_id: Optional[str] = None
    error: Optional[str] = None


def _ensure_repo_on_sys_path() -> None:
    repo_str = str(REPO_ROOT)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)


def _validate_rep_index(rep_index: int) -> None:
    if isinstance(rep_index, bool) or not isinstance(rep_index, int) or rep_index < 0:
        raise ValueError(f"rep_index must be a non-negative integer, got {rep_index!r}")


def _validate_repetitions(repetitions: int) -> None:
    if isinstance(repetitions, bool) or not isinstance(repetitions, int) or repetitions < 1:
        raise ValueError(f"repetitions must be an integer >= 1, got {repetitions!r}")


def _resolve_artifacts_root(
    artifacts_root: Optional[Path] = None,
    scratch_root: Optional[Path] = None,
) -> Path:
    if artifacts_root is not None:
        return Path(artifacts_root)
    if scratch_root is not None:
        return Path(scratch_root) / "artifacts"
    return SCRATCH_ARTIFACTS_DIR


def _clear_active_trace(trace_path: Path) -> None:
    """Remove any stale active trace file before a run starts."""
    try:
        if trace_path.exists() and trace_path.is_file():
            trace_path.unlink()
    except OSError:
        pass


def _resolve_model_name(
    state: Optional[Any] = None,
    llm_client: Optional[Any] = None,
    model: Optional[str] = None,
) -> str:
    if model and isinstance(model, str):
        return model
    llm_model = getattr(llm_client, "model", None) if llm_client is not None else None
    if llm_model and isinstance(llm_model, str):
        return llm_model
    state_model = getattr(state, "model", None) if state is not None else None
    if state_model and isinstance(state_model, str):
        return state_model
    try:
        _ensure_repo_on_sys_path()
        from config import OLLAMA_MODEL

        if OLLAMA_MODEL and isinstance(OLLAMA_MODEL, str):
            return OLLAMA_MODEL
    except Exception:
        pass
    return "unknown"


def clean_task_repeat_dirs(
    task_id: str,
    artifacts_root: Optional[Path] = None,
    scratch_root: Optional[Path] = None,
) -> None:
    """
    Remove stale `rep_*` subdirectories AND stale top-level quick-inspection
    copies (`traces.jsonl`, `candidate_game.py`, `run_metadata.json`) under
    `<artifacts_root>/<task_id>/` so partial/crashed suites can never mix runs.
    """
    validate_safe_task_id(task_id)
    root = _resolve_artifacts_root(artifacts_root=artifacts_root, scratch_root=scratch_root).resolve()
    t_dir = ensure_path_within_root(task_artifact_dir(task_id, artifacts_root=root), root, label="task_dir")
    if not t_dir.exists() or not t_dir.is_dir() or t_dir.is_symlink():
        return
    for child in t_dir.iterdir():
        if child.is_symlink():
            try:
                child.unlink()
            except OSError:
                pass
            continue
        if child.is_dir() and child.name.startswith("rep_"):
            ensure_path_within_root(child, t_dir, label="repeat_dir")
            shutil.rmtree(child, ignore_errors=True)
        elif child.is_file() and child.name in ("traces.jsonl", "candidate_game.py", "run_metadata.json"):
            try:
                child.unlink()
            except OSError:
                pass


def prepare_all_task_artifact_dirs(
    tasks: Sequence[TaskSpec] = TASKS,
    artifacts_root: Optional[Path] = None,
    scratch_root: Optional[Path] = None,
) -> Dict[str, Path]:
    """Create `eval/traces/_scratch/artifacts/<task_id>/` for every task in `tasks`."""
    root = _resolve_artifacts_root(artifacts_root=artifacts_root, scratch_root=scratch_root)
    created: Dict[str, Path] = {}
    for task in tasks:
        t_dir = task_artifact_dir(task.task_id, artifacts_root=root)
        t_dir.mkdir(parents=True, exist_ok=True)
        created[task.task_id] = t_dir
    return created


def prepare_run_dir(
    task_id: str,
    rep_index: int,
    artifacts_root: Optional[Path] = None,
    scratch_root: Optional[Path] = None,
) -> Path:
    """Create and return `eval/traces/_scratch/artifacts/<task_id>/rep_<idx>/`."""
    _validate_rep_index(rep_index)
    root = _resolve_artifacts_root(artifacts_root=artifacts_root, scratch_root=scratch_root)
    run_dir = repeat_artifact_dir(task_id, rep_index, artifacts_root=root)
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def snapshot_state_artifacts(
    task: TaskSpec,
    rep_index: int,
    state: Optional[Any],
    source_trace_path: Optional[Path] = None,
    artifacts_root: Optional[Path] = None,
    scratch_root: Optional[Path] = None,
    run_id: Optional[str] = None,
    model: Optional[str] = None,
    llm_client: Optional[Any] = None,
    error: Optional[str] = None,
) -> CollectedRun:
    """
    Immediately copy `eval/traces/_scratch/active_traces.jsonl` and atomically write
    candidate code + metadata into `eval/traces/_scratch/artifacts/<task_id>/rep_<idx>/`,
    refreshing top-level `eval/traces/_scratch/artifacts/<task_id>/` copies.
    """
    _validate_rep_index(rep_index)
    root = _resolve_artifacts_root(artifacts_root=artifacts_root, scratch_root=scratch_root)
    t_dir = task_artifact_dir(task.task_id, artifacts_root=root)
    run_dir = prepare_run_dir(task.task_id, rep_index, artifacts_root=root)

    trace_dest = run_dir / "traces.jsonl"
    code_dest = run_dir / "candidate_game.py"
    metadata_dest = run_dir / "run_metadata.json"

    latest_trace_dest = t_dir / "traces.jsonl"
    latest_code_dest = t_dir / "candidate_game.py"
    latest_metadata_dest = t_dir / "run_metadata.json"

    if source_trace_path is not None:
        src_trace = Path(source_trace_path)
    elif state is not None and getattr(state, "trace_file", None):
        src_trace = Path(state.trace_file)
    else:
        src_trace = STATE_TRACE_FILE

    trace_copied = False
    if src_trace.exists() and src_trace.is_file():
        trace_content = src_trace.read_text(encoding="utf-8", errors="replace")
        atomic_write_text(trace_dest, trace_content)
        trace_copied = True
    else:
        atomic_write_text(trace_dest, "")

    code_text = getattr(state, "current_code", "") if state is not None else ""
    if code_text and not code_text.endswith("\n"):
        code_text = code_text + "\n"
    atomic_write_text(code_dest, code_text or "")

    is_complete = bool(getattr(state, "is_complete", False)) if state is not None else False
    syntax_valid = bool(getattr(state, "syntax_valid", False)) if state is not None else False
    execution_success = bool(getattr(state, "execution_success", False)) if state is not None else False
    game_name = str(getattr(state, "game_name", "") or "") if state is not None else ""
    app_archetype = str(getattr(state, "app_archetype", "") or "") if state is not None else ""
    user_spec = str(getattr(state, "user_spec", "") or "") if state is not None else ""
    if not user_spec:
        user_spec = task.user_spec
    development_plan = str(getattr(state, "development_plan", "") or "") if state is not None else ""
    resolved_model = _resolve_model_name(state=state, llm_client=llm_client, model=model)
    safe_error = redact_secrets(error)

    metadata: Dict[str, Any] = {
        "run_id": run_id,
        "task_id": task.task_id,
        "category": task.category,  # Recorded for offline reporting only; never passed to the agent.
        "rep_index": rep_index,
        "collected_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "model": resolved_model,
        "user_spec": user_spec,
        "development_plan": development_plan,
        "source_trace_path": str(src_trace),
        "trace_copied": trace_copied,
        "is_complete": is_complete,
        "syntax_valid": syntax_valid,
        "execution_success": execution_success,
        "game_name": game_name,
        "app_archetype": app_archetype,
        "iteration": int(getattr(state, "iteration", 0)) if state is not None else 0,
        "syntax_error": getattr(state, "syntax_error", None) if state is not None else None,
        "runtime_error": getattr(state, "runtime_error", None) if state is not None else None,
        "subtasks": getattr(state, "subtasks", []) if state is not None else [],
        "shared_state_contract": getattr(state, "shared_state_contract", "") if state is not None else "",
        "code_lines": len(code_text.splitlines()) if code_text else 0,
        "collector_error": safe_error,
    }
    metadata_json = json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    atomic_write_text(metadata_dest, metadata_json)

    # Refresh top-level quick-inspection copies atomically
    atomic_write_text(latest_trace_dest, trace_dest.read_text(encoding="utf-8", errors="replace"))
    atomic_write_text(latest_code_dest, code_text or "")
    atomic_write_text(latest_metadata_dest, metadata_json)

    return CollectedRun(
        task_id=task.task_id,
        rep_index=rep_index,
        task_dir=t_dir,
        run_dir=run_dir,
        trace_path=trace_dest,
        code_path=code_dest,
        metadata_path=metadata_dest,
        latest_trace_path=latest_trace_dest,
        latest_code_path=latest_code_dest,
        latest_metadata_path=latest_metadata_dest,
        trace_copied=trace_copied,
        is_complete=is_complete,
        syntax_valid=syntax_valid,
        execution_success=execution_success,
        game_name=game_name,
        app_archetype=app_archetype,
        run_id=run_id,
        error=safe_error,
    )


def collect_task_run(
    task: TaskSpec,
    rep_index: int = 0,
    llm_client: Optional[Any] = None,
    manager_factory: Optional[Callable[..., Any]] = None,
    artifacts_root: Optional[Path] = None,
    scratch_root: Optional[Path] = None,
    active_trace_path: Optional[Path] = None,
    run_id: Optional[str] = None,
    ui_callback: Optional[Callable[[Any], None]] = None,
) -> CollectedRun:
    """
    Run `ManagerAgent.execute_workflow` for a single task repetition and snapshot
    `eval/traces/_scratch/active_traces.jsonl` + candidate code into
    `artifacts/<task_id>/rep_<idx>/` before the next run overwrites it.
    """
    _validate_rep_index(rep_index)
    _ensure_repo_on_sys_path()
    from state import TRACE_FILE_PATH

    active_trace = Path(active_trace_path) if active_trace_path is not None else Path(TRACE_FILE_PATH)
    # Clear any prior run's active trace before launch so an early crash cannot copy stale data.
    _clear_active_trace(active_trace)

    callback = ui_callback if ui_callback is not None else (lambda _state: None)

    active_llm = llm_client
    state: Optional[Any] = None
    error_msg: Optional[str] = None
    try:
        if manager_factory is not None:
            manager = manager_factory(llm=active_llm, ui_callback=callback)
        else:
            from agents.manager_agent import ManagerAgent
            from llm_client import OllamaClient

            active_llm = active_llm if active_llm is not None else OllamaClient()
            manager = ManagerAgent(llm=active_llm, ui_callback=callback)

        # Pass ONLY `task.user_spec` — never pass `task.category` or `task.task_id`.
        state = manager.execute_workflow(task.user_spec)
    except Exception as exc:
        error_msg = redact_secrets(f"{type(exc).__name__}: {exc}")

    source_trace = Path(getattr(state, "trace_file", active_trace)) if state is not None else active_trace
    return snapshot_state_artifacts(
        task=task,
        rep_index=rep_index,
        state=state,
        source_trace_path=source_trace,
        artifacts_root=artifacts_root,
        scratch_root=scratch_root,
        run_id=run_id,
        llm_client=active_llm,
        error=error_msg,
    )


def _write_suite_manifest(
    manifest_path: Path,
    run_id: str,
    started_at: str,
    completed_at: Optional[str],
    repetitions: int,
    artifacts_root: Path,
    tasks: Sequence[TaskSpec],
    runs: Sequence[CollectedRun],
) -> None:
    resolved_root = artifacts_root.resolve()
    payload: Dict[str, Any] = {
        "schema_version": "1.0",
        "status": "completed" if completed_at is not None else "in_progress",
        "run_id": run_id,
        "started_at": started_at,
        "completed_at": completed_at,
        "repetitions": repetitions,
        "artifacts_root": str(resolved_root),
        "task_ids": [t.task_id for t in tasks],
        "expected_runs": len(tasks) * repetitions,
        "collected_runs": len(runs),
        "runs": [
            {
                "run_id": run_id,
                "task_id": r.task_id,
                "rep_index": r.rep_index,
                "run_dir": str(r.run_dir.resolve()),
                "trace_path": str(r.trace_path.resolve()),
                "code_path": str(r.code_path.resolve()),
                "metadata_path": str(r.metadata_path.resolve()),
                "latest_trace_path": str(r.latest_trace_path.resolve()),
                "latest_code_path": str(r.latest_code_path.resolve()),
                "latest_metadata_path": str(r.latest_metadata_path.resolve()),
                "trace_copied": r.trace_copied,
                "is_complete": r.is_complete,
                "syntax_valid": r.syntax_valid,
                "execution_success": r.execution_success,
                "error": r.error,
            }
            for r in runs
        ],
    }
    atomic_write_text(
        manifest_path,
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
    )


def load_validated_suite_manifest(
    artifacts_root: Path | str,
    task_ids: Optional[Sequence[str]] = None,
    run_id: Optional[str] = None,
    require_code: bool = False,
) -> Optional[List[Tuple[str, int, Path, Optional[Path]]]]:
    """
    Load and strictly validate `<artifacts_root>/suite_manifest.json` when present.
    - Never swallows corrupt JSON or malformed schema silently (raises `ValueError`).
    - Enforces path containment inside `artifacts_root` against symlink/traversal escapes.
    - Returns `None` ONLY when `suite_manifest.json` does not exist on disk; when it
      exists, its filtered run list is authoritative (never falls back to stale dirs).
    """
    root = Path(artifacts_root).resolve()
    manifest_path = root / "suite_manifest.json"
    if not manifest_path.exists():
        return None
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise ValueError(f"Invalid suite_manifest.json at '{manifest_path}' (must be a regular file).")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Corrupt suite_manifest.json at '{manifest_path}': {exc}") from exc

    if not isinstance(manifest, dict) or not isinstance(manifest.get("runs"), list):
        raise ValueError(f"Malformed suite_manifest.json schema at '{manifest_path}': missing 'runs' list.")

    manifest_run_id = manifest.get("run_id")
    if run_id is not None and manifest_run_id != run_id:
        return []

    allowed = set(task_ids) if task_ids is not None else None
    targets: List[Tuple[str, int, Path, Optional[Path]]] = []
    for idx, entry in enumerate(manifest["runs"]):
        if not isinstance(entry, dict):
            raise ValueError(f"Malformed run entry #{idx} in '{manifest_path}'.")
        tid = validate_safe_task_id(str(entry.get("task_id", "")))
        if allowed is not None and tid not in allowed:
            continue
        if run_id is not None and entry.get("run_id") not in (None, run_id):
            continue
        raw_rep = entry.get("rep_index", 0)
        if isinstance(raw_rep, bool) or not isinstance(raw_rep, int) or raw_rep < 0:
            raise ValueError(f"Invalid rep_index {raw_rep!r} in '{manifest_path}' entry #{idx}.")

        raw_trace = entry.get("trace_path")
        if not raw_trace or not isinstance(raw_trace, str):
            raise ValueError(f"Missing trace_path in '{manifest_path}' entry #{idx}.")
        t_candidate = Path(raw_trace)
        if not t_candidate.is_absolute():
            t_candidate = root / t_candidate
        t_path = ensure_path_within_root(t_candidate, root, label="manifest trace_path")

        raw_code = entry.get("code_path")
        c_path: Optional[Path] = None
        if raw_code:
            if not isinstance(raw_code, str):
                raise ValueError(f"Invalid code_path in '{manifest_path}' entry #{idx}.")
            c_candidate = Path(raw_code)
            if not c_candidate.is_absolute():
                c_candidate = root / c_candidate
            c_path = ensure_path_within_root(c_candidate, root, label="manifest code_path")
        elif require_code:
            raise ValueError(f"Missing required code_path in '{manifest_path}' entry #{idx}.")

        targets.append((tid, raw_rep, t_path, c_path))

    return targets


def collect_suite(
    tasks: Sequence[TaskSpec] = TASKS,
    repetitions: int = 1,
    llm_client: Optional[Any] = None,
    manager_factory: Optional[Callable[..., Any]] = None,
    artifacts_root: Optional[Path] = None,
    scratch_root: Optional[Path] = None,
    active_trace_path: Optional[Path] = None,
    run_id: Optional[str] = None,
    clean_prior_repeats: bool = True,
    ui_callback: Optional[Callable[[Any], None]] = None,
) -> List[CollectedRun]:
    """
    Run all tasks sequentially for `repetitions` repetitions, isolating each run's
    artifacts, clearing stale `rep_*` dirs and top-level snapshots per task by default,
    and atomically writing `<artifacts_root>/suite_manifest.json` keyed by `run_id`.
    """
    _validate_repetitions(repetitions)
    root = _resolve_artifacts_root(artifacts_root=artifacts_root, scratch_root=scratch_root)
    started_at = datetime.datetime.now().isoformat(timespec="seconds")
    suite_run_id = run_id or f"suite_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    manifest_path = root / "suite_manifest.json"

    prepare_all_task_artifact_dirs(tasks=tasks, artifacts_root=root)
    if clean_prior_repeats:
        for task in tasks:
            clean_task_repeat_dirs(task.task_id, artifacts_root=root)

    results: List[CollectedRun] = []
    _write_suite_manifest(
        manifest_path=manifest_path,
        run_id=suite_run_id,
        started_at=started_at,
        completed_at=None,
        repetitions=repetitions,
        artifacts_root=root,
        tasks=tasks,
        runs=results,
    )

    for task in tasks:
        for rep_idx in range(repetitions):
            collected = collect_task_run(
                task=task,
                rep_index=rep_idx,
                llm_client=llm_client,
                manager_factory=manager_factory,
                artifacts_root=root,
                active_trace_path=active_trace_path,
                run_id=suite_run_id,
                ui_callback=ui_callback,
            )
            results.append(collected)
            _write_suite_manifest(
                manifest_path=manifest_path,
                run_id=suite_run_id,
                started_at=started_at,
                completed_at=None,
                repetitions=repetitions,
                artifacts_root=root,
                tasks=tasks,
                runs=results,
            )

    _write_suite_manifest(
        manifest_path=manifest_path,
        run_id=suite_run_id,
        started_at=started_at,
        completed_at=datetime.datetime.now().isoformat(timespec="seconds"),
        repetitions=repetitions,
        artifacts_root=root,
        tasks=tasks,
        runs=results,
    )
    return results
