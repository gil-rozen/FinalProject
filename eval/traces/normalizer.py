"""
Schema normalizer for agent pipeline traces (`traces.jsonl`).

Supports the current `PlanningAgent` / `user_spec` schema produced by `state.py`
and `agents/manager_agent.py`, while explicitly flagging legacy (`Research Agent`
/ `user_prompt`), I/O-corrupt, or incomplete/malformed traces without crashing.
"""

from collections import Counter
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union


LEGACY_STAGE_NAMES = {"research"}
LEGACY_AGENT_NAMES = {"Research Agent"}
CURRENT_AGENT_NAMES = {"Planning Agent"}


@dataclass
class NormalizedTrace:
    source_path: Optional[str] = None
    schema_status: str = "empty"  # current | legacy | incomplete | legacy_incomplete | empty
    is_legacy: bool = False
    is_incomplete: bool = False
    flags: List[str] = field(default_factory=list)
    malformed_line_count: int = 0
    total_event_count: int = 0

    user_spec: Optional[str] = None
    model: Optional[str] = None
    game_name: Optional[str] = None
    app_archetype: Optional[str] = None

    started_at: Optional[str] = None
    ended_at: Optional[str] = None
    duration_sec: Optional[float] = None
    llm_duration_sec: Optional[float] = None

    is_complete: Optional[bool] = None
    syntax_valid: Optional[bool] = None
    execution_success: Optional[bool] = None
    first_shot_success: Optional[bool] = None

    subtask_count: int = 0
    subtask_methods: List[str] = field(default_factory=list)
    subtask_retries: int = 0
    microtask_failures: int = 0
    repair_iterations: int = 0
    max_repair_iterations: Optional[int] = None

    llm_calls: int = 0
    llm_failed_attempts: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    token_limit_hits: int = 0

    failure_stage: Optional[str] = None
    exception_stage: Optional[str] = None
    final_error_category: Optional[str] = None
    final_code_lines: Optional[int] = None

    stages_seen: List[str] = field(default_factory=list)
    stage_sequence: List[str] = field(default_factory=list)
    agents_seen: List[str] = field(default_factory=list)
    error_categories: Dict[str, int] = field(default_factory=dict)

    plan_event: Optional[Dict[str, Any]] = None
    log_events: List[Dict[str, Any]] = field(default_factory=list)
    llm_call_events: List[Dict[str, Any]] = field(default_factory=list)
    verification_events: List[Dict[str, Any]] = field(default_factory=list)
    subtask_results: List[Dict[str, Any]] = field(default_factory=list)
    events: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _reject_nonfinite_json_constant(token: str) -> Any:
    raise json.JSONDecodeError(f"Non-finite JSON constant {token!r} is not permitted", token, 0)


def _load_jsonl_records(
    trace_path: Union[str, Path],
) -> Tuple[List[Optional[Dict[str, Any]]], List[str]]:
    """
    Read a JSONL trace into ordered line records (`dict` for valid JSON objects,
    `None` for malformed lines) while preserving already-parsed lines on mid-file
    `OSError` and recording explicit file/I/O flags.
    """
    path = Path(trace_path)
    io_flags: List[str] = []
    if not path.exists():
        return [], ["file_not_found"]
    if not path.is_file():
        return [], ["not_a_file", "io_error"]

    records: List[Optional[Dict[str, Any]]] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    parsed = json.loads(line, parse_constant=_reject_nonfinite_json_constant)
                except (json.JSONDecodeError, ValueError):
                    records.append(None)
                    continue
                if isinstance(parsed, dict):
                    records.append(parsed)
                else:
                    records.append(None)
    except OSError:
        io_flags.append("io_error")
    return records, io_flags


def load_jsonl_events(trace_path: Union[str, Path]) -> Tuple[List[Dict[str, Any]], int]:
    """Read JSON objects from a JSONL file without crashing on missing or malformed lines."""
    records, _ = _load_jsonl_records(trace_path)
    events = [rec for rec in records if rec is not None]
    malformed = sum(1 for rec in records if rec is None)
    return events, malformed


def _add_flag(flags: List[str], flag: str) -> None:
    if flag not in flags:
        flags.append(flag)


def _as_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool) or value is None:
        return default
    try:
        if isinstance(value, float) and not math.isfinite(value):
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return default
    try:
        val = float(value)
        return val if math.isfinite(val) else default
    except (TypeError, ValueError):
        return default


def _as_optional_bool(value: Any, flags: Optional[List[str]] = None) -> Optional[bool]:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
    if flags is not None:
        _add_flag(flags, "malformed_boolean_field")
    return None


def _slice_latest_run(raw_events: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], bool]:
    """If multiple runs exist in one trace file, isolate the final `run_start` slice."""
    start_indices = [idx for idx, ev in enumerate(raw_events) if ev.get("event") == "run_start"]
    if not start_indices:
        return list(raw_events), False
    if len(start_indices) > 1:
        return list(raw_events[start_indices[-1]:]), True
    return list(raw_events[start_indices[0]:]), False


def _slice_latest_records(
    records: Sequence[Optional[Dict[str, Any]]],
) -> Tuple[List[Dict[str, Any]], int, int, bool]:
    """
    Isolate the active final `run_start` slice and attribute `malformed_line_count`
    strictly to lines belonging to that active run slice (separating prior-run corrupt lines).
    """
    start_indices = [
        idx for idx, rec in enumerate(records)
        if rec is not None and rec.get("event") == "run_start"
    ]
    if not start_indices:
        events = [rec for rec in records if rec is not None]
        malformed = sum(1 for rec in records if rec is None)
        return events, malformed, 0, False

    cut_idx = start_indices[-1]
    prior_slice = records[:cut_idx]
    active_slice = records[cut_idx:]
    prior_malformed = sum(1 for rec in prior_slice if rec is None)
    active_malformed = sum(1 for rec in active_slice if rec is None)
    active_events = [rec for rec in active_slice if rec is not None]
    return active_events, active_malformed, prior_malformed, (len(start_indices) > 1)


def normalize_events(
    raw_events: Sequence[Dict[str, Any]],
    source_path: Optional[str] = None,
    malformed_line_count: int = 0,
    extra_flags: Optional[Sequence[str]] = None,
    already_sliced: bool = False,
) -> NormalizedTrace:
    """
    Normalize a sequence of raw trace events into `NormalizedTrace`.

    - Recognizes current `PlanningAgent` / `user_spec` events cleanly.
    - Explicitly flags legacy (`Research Agent` / `user_prompt` / `stage == "research"`),
      I/O errors, and incomplete traces (missing `run_start`, `run_end`, or malformed lines).
    """
    flags: List[str] = []
    for ef in extra_flags or ():
        _add_flag(flags, ef)
    if malformed_line_count > 0:
        _add_flag(flags, "malformed_json_lines")

    if not raw_events:
        _add_flag(flags, "empty_trace")
        return NormalizedTrace(
            source_path=source_path,
            schema_status="empty",
            is_legacy=False,
            is_incomplete=True,
            flags=flags,
            malformed_line_count=malformed_line_count,
            total_event_count=0,
        )

    if already_sliced:
        sliced_events = list(raw_events)
    else:
        sliced_events, had_multiple_runs = _slice_latest_run(raw_events)
        if had_multiple_runs:
            _add_flag(flags, "multiple_runs_sliced_to_latest")

    run_start: Optional[Dict[str, Any]] = None
    run_end: Optional[Dict[str, Any]] = None
    plan_event: Optional[Dict[str, Any]] = None

    log_events: List[Dict[str, Any]] = []
    llm_call_events: List[Dict[str, Any]] = []
    verification_events: List[Dict[str, Any]] = []
    raw_subtask_results: List[Dict[str, Any]] = []
    normalized_events: List[Dict[str, Any]] = []

    stages_seen: List[str] = []
    stage_sequence: List[str] = []
    agents_seen: List[str] = []
    error_counts: Counter = Counter()

    is_legacy = False
    is_incomplete = "io_error" in flags

    for ev in sliced_events:
        ev_copy = dict(ev)
        ev_type = ev_copy.get("event")
        stage = ev_copy.get("stage")
        agent_name = ev_copy.get("agent_name")

        if isinstance(stage, str) and stage:
            if stage not in stages_seen:
                stages_seen.append(stage)
            if not stage_sequence or stage_sequence[-1] != stage:
                stage_sequence.append(stage)
            if stage in LEGACY_STAGE_NAMES:
                is_legacy = True
                _add_flag(flags, "legacy_research_stage")

        if isinstance(agent_name, str) and agent_name:
            if agent_name not in agents_seen:
                agents_seen.append(agent_name)
            if agent_name in LEGACY_AGENT_NAMES:
                is_legacy = True
                _add_flag(flags, "legacy_research_agent")

        if "user_prompt" in ev_copy and "user_spec" not in ev_copy:
            is_legacy = True
            _add_flag(flags, "legacy_user_prompt_field")
            ev_copy["user_spec"] = ev_copy["user_prompt"]

        if ev_type == "run_start" and run_start is None:
            run_start = ev_copy
        elif ev_type == "run_end":
            run_end = ev_copy
        elif ev_type == "plan":
            plan_event = ev_copy
        elif ev_type == "log":
            log_events.append(ev_copy)
        elif ev_type == "llm_call":
            llm_call_events.append(ev_copy)
        elif ev_type == "verification":
            if "passed" in ev_copy:
                ev_copy["passed"] = _as_optional_bool(ev_copy.get("passed"), flags=flags)
            verification_events.append(ev_copy)
            err_cat = ev_copy.get("error_category")
            if err_cat and err_cat != "none":
                error_counts[str(err_cat)] += 1
        elif ev_type == "subtask_result":
            if "passed" in ev_copy:
                ev_copy["passed"] = _as_optional_bool(ev_copy.get("passed"), flags=flags)
            raw_subtask_results.append(ev_copy)
        elif not ev_type:
            is_incomplete = True
            _add_flag(flags, "event_missing_type")

        normalized_events.append(ev_copy)

    # Deduplicate repeated subtask_result events per (subtask_index, target_method),
    # keeping final subtask pass status while preserving max retry count for that subtask.
    dedup_subtasks: Dict[Tuple[Any, Any], Dict[str, Any]] = {}
    unkeyed_subtasks: List[Dict[str, Any]] = []
    for sr in raw_subtask_results:
        s_idx = sr.get("subtask_index")
        s_meth = sr.get("target_method")
        if s_idx is None and not s_meth:
            unkeyed_subtasks.append(sr)
            continue
        key = (s_idx, s_meth)
        if key in dedup_subtasks:
            prev_retries = _as_int(dedup_subtasks[key].get("retries"), 0)
            curr_retries = _as_int(sr.get("retries"), 0)
            merged = dict(sr)
            merged["retries"] = max(prev_retries, curr_retries)
            dedup_subtasks[key] = merged
        else:
            dedup_subtasks[key] = sr
    subtask_results = list(dedup_subtasks.values()) + unkeyed_subtasks

    if run_start is None:
        is_incomplete = True
        _add_flag(flags, "missing_run_start")
    if run_end is None:
        is_incomplete = True
        _add_flag(flags, "missing_run_end")
    if plan_event is None:
        _add_flag(flags, "missing_plan_event")

    # Resolve user_spec from run_start or run_end
    user_spec: Optional[str] = None
    for candidate in (run_start, run_end):
        if candidate and isinstance(candidate.get("user_spec"), str):
            user_spec = candidate["user_spec"]
            break
    if user_spec is None:
        is_incomplete = True
        _add_flag(flags, "missing_user_spec")

    # Compute aggregates from events as fallback when run_end is absent or partial
    computed_prompt_tokens = sum(_as_int(c.get("prompt_tokens"), 0) for c in llm_call_events if c.get("success") is True)
    computed_completion_tokens = sum(_as_int(c.get("completion_tokens"), 0) for c in llm_call_events if c.get("success") is True)
    computed_failed_llm = sum(1 for c in llm_call_events if not bool(c.get("success")))
    computed_llm_duration = round(sum(_as_float(c.get("duration_sec"), 0.0) or 0.0 for c in llm_call_events), 3)
    token_limit_hits = sum(1 for c in llm_call_events if c.get("hit_token_limit") is True)
    computed_subtask_retries = sum(_as_int(sr.get("retries"), 0) for sr in subtask_results)
    computed_microtask_failures = sum(1 for sr in subtask_results if sr.get("passed") is False)

    max_verif_repair_iter = max(
        (_as_int(v.get("repair_iteration"), 0) for v in verification_events),
        default=0,
    )
    # Count distinct entries into the "repair" stage in stage_sequence so runs that crash
    # mid-repair before post-repair verification still reflect their repair attempt.
    repair_stage_entries = sum(1 for stg in stage_sequence if stg == "repair")
    computed_repair_iterations = max(max_verif_repair_iter, repair_stage_entries)

    # Extract summary fields preferring run_end when available
    end = run_end or {}
    plan = plan_event or {}

    model = end.get("model") or (llm_call_events[0].get("model") if llm_call_events else None)
    game_name = end.get("game_name") or plan.get("game_name")
    app_archetype = end.get("app_archetype") or plan.get("app_archetype")

    subtask_methods_raw = plan.get("subtask_methods")
    if isinstance(subtask_methods_raw, list):
        subtask_methods = [str(m) for m in subtask_methods_raw]
    else:
        subtask_methods = [str(sr.get("target_method")) for sr in subtask_results if sr.get("target_method")]

    subtask_count = _as_int(
        end.get("subtask_count", plan.get("subtask_count", len(subtask_methods))),
        default=len(subtask_methods),
    )

    prompt_tokens = _as_int(end.get("prompt_tokens"), computed_prompt_tokens) if "prompt_tokens" in end else computed_prompt_tokens
    completion_tokens = (
        _as_int(end.get("completion_tokens"), computed_completion_tokens)
        if "completion_tokens" in end
        else computed_completion_tokens
    )
    total_tokens = (
        _as_int(end.get("total_tokens"), prompt_tokens + completion_tokens)
        if "total_tokens" in end
        else prompt_tokens + completion_tokens
    )

    duration_sec = _as_float(end.get("duration_sec"))
    if duration_sec is None and normalized_events:
        duration_sec = _as_float(normalized_events[-1].get("elapsed_sec"))

    llm_duration_sec = _as_float(end.get("llm_duration_sec"), computed_llm_duration)

    norm_is_complete = _as_optional_bool(end.get("is_complete"), flags=flags) if "is_complete" in end else None
    norm_syntax_valid = _as_optional_bool(end.get("syntax_valid"), flags=flags) if "syntax_valid" in end else None
    norm_exec_success = _as_optional_bool(end.get("execution_success"), flags=flags) if "execution_success" in end else None
    norm_first_shot = _as_optional_bool(end.get("first_shot_success"), flags=flags) if "first_shot_success" in end else None

    if is_incomplete and norm_is_complete is True:
        # An incomplete/corrupted trace missing run_start/user_spec or hitting I/O error cannot be complete
        norm_is_complete = False

    if is_legacy and is_incomplete:
        schema_status = "legacy_incomplete"
    elif is_legacy:
        schema_status = "legacy"
    elif is_incomplete:
        schema_status = "incomplete"
    else:
        schema_status = "current"

    return NormalizedTrace(
        source_path=source_path,
        schema_status=schema_status,
        is_legacy=is_legacy,
        is_incomplete=is_incomplete,
        flags=flags,
        malformed_line_count=malformed_line_count,
        total_event_count=len(normalized_events),
        user_spec=user_spec,
        model=model,
        game_name=game_name,
        app_archetype=app_archetype,
        started_at=run_start.get("timestamp") if run_start else normalized_events[0].get("timestamp"),
        ended_at=end.get("timestamp") if run_end else normalized_events[-1].get("timestamp"),
        duration_sec=duration_sec,
        llm_duration_sec=llm_duration_sec,
        is_complete=norm_is_complete,
        syntax_valid=norm_syntax_valid,
        execution_success=norm_exec_success,
        first_shot_success=norm_first_shot,
        subtask_count=subtask_count,
        subtask_methods=subtask_methods,
        subtask_retries=max(
            computed_subtask_retries,
            _as_int(end.get("subtask_retries"), computed_subtask_retries) if "subtask_retries" in end else 0,
        ),
        microtask_failures=max(
            computed_microtask_failures,
            _as_int(end.get("microtask_failures"), computed_microtask_failures) if "microtask_failures" in end else 0,
        ),
        repair_iterations=max(
            computed_repair_iterations,
            _as_int(end.get("repair_iterations"), computed_repair_iterations) if "repair_iterations" in end else 0,
        ),
        max_repair_iterations=_as_int(end.get("max_repair_iterations")) if "max_repair_iterations" in end else None,
        llm_calls=_as_int(end.get("llm_calls"), len(llm_call_events)) if "llm_calls" in end else len(llm_call_events),
        llm_failed_attempts=_as_int(end.get("llm_failed_attempts"), computed_failed_llm)
        if "llm_failed_attempts" in end
        else computed_failed_llm,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        token_limit_hits=token_limit_hits,
        failure_stage=end.get("failure_stage"),
        exception_stage=end.get("exception_stage"),
        final_error_category=end.get("final_error_category"),
        final_code_lines=_as_int(end.get("final_code_lines")) if "final_code_lines" in end else None,
        stages_seen=stages_seen,
        stage_sequence=stage_sequence,
        agents_seen=agents_seen,
        error_categories=dict(error_counts),
        plan_event=plan_event,
        log_events=log_events,
        llm_call_events=llm_call_events,
        verification_events=verification_events,
        subtask_results=subtask_results,
        events=normalized_events,
    )


def normalize_trace_file(trace_path: Union[str, Path]) -> NormalizedTrace:
    """Load and normalize a `traces.jsonl` file, returning a `NormalizedTrace` without crashing."""
    path = Path(trace_path)
    records, io_flags = _load_jsonl_records(path)
    if "file_not_found" in io_flags:
        return NormalizedTrace(
            source_path=str(path),
            schema_status="empty",
            is_legacy=False,
            is_incomplete=True,
            flags=io_flags,
        )

    active_events, active_malformed, prior_malformed, had_multiple = _slice_latest_records(records)
    extra: List[str] = list(io_flags)
    if had_multiple:
        extra.append("multiple_runs_sliced_to_latest")
    if prior_malformed > 0:
        extra.append("prior_run_malformed_json_lines")

    return normalize_events(
        active_events,
        source_path=str(path),
        malformed_line_count=active_malformed,
        extra_flags=extra,
        already_sliced=True,
    )
