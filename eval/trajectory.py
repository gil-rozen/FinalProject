"""
Deterministic offline trajectory evaluator (Phase 4).

Consumes `NormalizedTrace` (from `eval/traces/normalizer.py`) and optional
`candidate_code` (from `candidate_game.py`) with zero LLM or external judge
calls, producing 0.0-100.0 sub-scores and suite/category/task aggregates:

- `contracts_and_sandbox` (40%): AST syntax check on `candidate_code` (strictly
  gating sandbox/completion credit when `candidate_game.py` is missing, empty, or
  broken), microtask/full AST/sandbox verification signals (no hidden inflation
  when verification stages are skipped), and `is_complete`.
- `trajectory_and_monotonicity` (35%): consecutive-collapsed stage-sequence
  alignment (`stage_edit_distance` against expected template lengths, exposing
  stage ping-ponging) plus sequential repair monotonicity across verification
  steps (never overwriting repeated `repair_iteration` entries).
- `reliability_and_efficiency` (25%): strict `first_shot_success` vs.
  `recovered_flag` (never trusting inconsistent `run_end` claims), non-double-counted
  penalties for retries/repairs/failures, and warnings for `malformed_json_lines`.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.config import (  # noqa: E402
    SCRATCH_ARTIFACTS_DIR,
    ensure_path_within_root,
    redact_secrets,
    validate_safe_task_id,
)
from eval.tasks import TASKS, TASKS_BY_ID  # noqa: E402
from eval.traces.collector import load_validated_suite_manifest  # noqa: E402
from eval.traces.normalizer import NormalizedTrace, normalize_trace_file  # noqa: E402

CONTRACTS_AND_SANDBOX_WEIGHT = 0.40
TRAJECTORY_AND_MONOTONICITY_WEIGHT = 0.35
RELIABILITY_AND_EFFICIENCY_WEIGHT = 0.25

EXPECTED_HAPPY_STAGES: Tuple[str, ...] = (
    "init",
    "planning",
    "microtask",
    "full_ast",
    "sandbox",
    "done",
)
EXPECTED_REPAIR_TEMPLATES: Tuple[Tuple[str, ...], ...] = (
    ("init", "planning", "microtask", "full_ast", "sandbox", "repair", "full_ast", "sandbox", "done"),
    ("init", "planning", "microtask", "full_ast", "repair", "full_ast", "sandbox", "done"),
    ("init", "planning", "microtask", "full_ast", "sandbox", "repair", "sandbox", "done"),
    ("init", "planning", "microtask", "full_ast", "sandbox", "repair", "done"),
    ("init", "planning", "microtask", "full_ast", "repair", "sandbox", "done"),
)


# ---------------------------------------------------------------------------
# Public Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class TrajectoryReport:
    task_id: str
    rep_index: int
    score: float
    contracts_and_sandbox: float
    trajectory_and_monotonicity: float
    reliability_and_efficiency: float
    is_complete: bool
    first_shot_success: bool
    recovered_flag: bool
    schema_status: str
    is_incomplete: bool
    is_legacy: bool
    malformed_json_lines: int
    final_error_category: str
    stage_edit_distance: int
    regression_count: int
    identical_error_loop_count: int
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    category: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TaskTrajectorySummary:
    task_id: str
    category: str
    run_count: int
    mean_score: float
    min_score: float
    max_score: float
    spread: float
    mean_contracts_and_sandbox: float
    mean_trajectory_and_monotonicity: float
    mean_reliability_and_efficiency: float
    completion_rate_pct: float
    first_pass_rate_pct: float
    recovery_rate_pct: float
    runs: List[TrajectoryReport] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["runs"] = [r.to_dict() for r in self.runs]
        return data


@dataclass
class SuiteTrajectorySummary:
    overall_avg_score: float
    task_count: int
    total_runs: int
    completion_rate_pct: float
    first_pass_rate_pct: float
    recovery_rate_pct: float
    per_task: Dict[str, TaskTrajectorySummary] = field(default_factory=dict)
    per_category: Dict[str, float] = field(default_factory=dict)
    schema_status_counts: Dict[str, int] = field(default_factory=dict)
    final_error_categories: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "overall_avg_score": self.overall_avg_score,
            "task_count": self.task_count,
            "total_runs": self.total_runs,
            "completion_rate_pct": self.completion_rate_pct,
            "first_pass_rate_pct": self.first_pass_rate_pct,
            "recovery_rate_pct": self.recovery_rate_pct,
            "per_task": {k: v.to_dict() for k, v in self.per_task.items()},
            "per_category": dict(self.per_category),
            "schema_status_counts": dict(self.schema_status_counts),
            "final_error_categories": dict(self.final_error_categories),
        }


# ---------------------------------------------------------------------------
# Deterministic Helper Calculations
# ---------------------------------------------------------------------------

def _clamp(value: float, lo: float = 0.0, hi: float = 100.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Trajectory score must be numeric, got {value!r}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"Trajectory score must be finite (no NaN/Inf), got {value!r}")
    return round(max(lo, min(hi, val)), 2)


def _levenshtein(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    m, n = len(seq_a), len(seq_b)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        for j in range(1, n + 1):
            cost = 0 if seq_a[i - 1] == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[n]


def _resolve_category(
    task_id: str,
    category: Optional[str] = None,
    trace_path: Optional[Path] = None,
) -> str:
    if category:
        return category
    if task_id in TASKS_BY_ID:
        return TASKS_BY_ID[task_id].category
    if trace_path is not None:
        meta_path = trace_path.parent / "run_metadata.json"
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(meta.get("category"), str) and meta["category"]:
                    return meta["category"]
            except Exception:
                pass
    return "uncategorized"


def _check_ast_syntax(
    candidate_code: Optional[str],
    trace: NormalizedTrace,
    require_candidate_code: bool = False,
) -> Tuple[bool, str, Optional[str]]:
    """
    Validate syntax directly via `ast.parse` when `candidate_code` is provided.
    When evaluating on-disk artifacts (`require_candidate_code=True`), a missing
    `candidate_game.py` fails explicitly instead of trusting trace claims.
    """
    if candidate_code is not None:
        if not candidate_code.strip():
            return False, "candidate_code", "Empty candidate code"
        try:
            ast.parse(candidate_code)
            return True, "candidate_code", None
        except SyntaxError as exc:
            return False, "candidate_code", f"SyntaxError at line {exc.lineno}: {exc.msg}"

    if require_candidate_code:
        return False, "missing_candidate_file", "candidate_game.py missing or unreadable on disk"

    if trace.syntax_valid is True:
        return True, "trace_fallback", None
    full_ast_events = [v for v in trace.verification_events if v.get("check") == "full_ast"]
    if full_ast_events and full_ast_events[-1].get("passed") is True:
        return True, "trace_fallback", None
    return False, "trace_fallback", None


def _score_contracts_and_sandbox(
    trace: NormalizedTrace,
    candidate_code: Optional[str],
    require_candidate_code: bool = False,
) -> Tuple[float, Dict[str, Any]]:
    """
    Score contracts & sandbox health (0-100) without double-counting syntax/AST
    or inflating runs where `candidate_game.py` or verification checks are missing:
    - Static contracts (30 pts max):
        * Final AST & syntax validity: 15 pts (5 pts partial if syntax valid or passed earlier)
        * Microtask AST adherence (`subtask_results` / `microtask_ast`): 15 pts
          (0 pts when microtask events are omitted in current schema)
    - Runtime sandbox execution (45 pts; gated to <=10 pts if final `candidate_code` is broken,
      0 pts if `candidate_game.py` is missing on disk)
    - End-to-end workflow completion (`is_complete`): 25 pts (0 pts if final `candidate_code`
      is missing or fails `ast.parse`)
    """
    ast_ok, ast_source, ast_err = _check_ast_syntax(
        candidate_code,
        trace,
        require_candidate_code=require_candidate_code,
    )
    code_checked = (candidate_code is not None) or require_candidate_code

    full_ast_events = [v for v in trace.verification_events if v.get("check") == "full_ast"]
    latest_full_ast_passed = bool(full_ast_events[-1].get("passed") is True) if full_ast_events else False
    any_full_ast_passed = any(v.get("passed") is True for v in full_ast_events)
    full_ast_ok = bool(trace.syntax_valid is True or latest_full_ast_passed)

    if code_checked:
        if ast_ok and (full_ast_ok or not full_ast_events):
            static_ast_pts = 15.0
        elif ast_ok:
            static_ast_pts = 5.0
        elif candidate_code is not None and any_full_ast_passed:
            static_ast_pts = 5.0
        else:
            static_ast_pts = 0.0
    else:
        if full_ast_ok:
            static_ast_pts = 15.0
        elif any_full_ast_passed:
            static_ast_pts = 5.0
        else:
            static_ast_pts = 0.0

    # Microtask AST signal — require real microtask verification evidence (no 15/15 free pass on missing stages)
    microtask_source = "none"
    if trace.subtask_results:
        passed_st = sum(1 for sr in trace.subtask_results if sr.get("passed") is True)
        microtask_rate = passed_st / len(trace.subtask_results)
        microtask_pts = 15.0 * microtask_rate
        microtask_source = "subtask_results"
    else:
        micro_verifs = [v for v in trace.verification_events if v.get("check") == "microtask_ast"]
        if micro_verifs:
            passed_mv = sum(1 for v in micro_verifs if v.get("passed") is True)
            microtask_rate = passed_mv / len(micro_verifs)
            microtask_pts = 15.0 * microtask_rate
            microtask_source = "microtask_ast_events"
        elif trace.is_legacy and trace.is_complete is True and (not code_checked or ast_ok):
            # Pre-PlanningAgent legacy traces had no microtask decomposition stage; grant bounded legacy partial credit
            microtask_rate = 0.5
            microtask_pts = 7.5
            microtask_source = "legacy_partial"
        else:
            microtask_rate = 0.0
            microtask_pts = 0.0

    # Sandbox execution signal (45 pts; strictly gated if final candidate file is missing or syntax-invalid)
    sandbox_events = [v for v in trace.verification_events if v.get("check") == "sandbox"]
    latest_sandbox_passed = bool(sandbox_events[-1].get("passed") is True) if sandbox_events else False
    any_sandbox_passed = any(v.get("passed") is True for v in sandbox_events)
    trace_sandbox_ok = bool(
        (latest_sandbox_passed or (not sandbox_events and trace.execution_success is True))
        and not trace.is_incomplete
    )

    if code_checked and not ast_ok:
        # Final code on disk is missing, empty, or fails ast.parse — cannot earn final sandbox pass
        if candidate_code is not None and any_sandbox_passed:
            sandbox_pts = 10.0
        else:
            sandbox_pts = 0.0
        sandbox_passed_final = False
    else:
        if trace_sandbox_ok:
            sandbox_pts = 45.0
            sandbox_passed_final = True
        elif any_sandbox_passed:
            sandbox_pts = 10.0
            sandbox_passed_final = False
        else:
            sandbox_pts = 0.0
            sandbox_passed_final = False

    # Completion credit requires trace completion AND (when code is checked) valid Python syntax
    complete_ok = bool(trace.is_complete is True and not trace.is_incomplete and (not code_checked or ast_ok))
    complete_pts = 25.0 if complete_ok else 0.0
    score = _clamp(static_ast_pts + microtask_pts + sandbox_pts + complete_pts)

    details = {
        "ast_ok": ast_ok,
        "ast_check_source": ast_source,
        "ast_syntax_error": ast_err,
        "microtask_source": microtask_source,
        "microtask_pass_rate": round(microtask_rate, 3),
        "full_ast_passed_final": bool(full_ast_ok and (not code_checked or ast_ok)),
        "sandbox_passed_final": sandbox_passed_final,
        "points": {
            "static_ast_and_syntax": round(static_ast_pts, 2),
            "microtask_ast": round(microtask_pts, 2),
            "sandbox": round(sandbox_pts, 2),
            "is_complete": round(complete_pts, 2),
        },
    }
    return score, details


def _analyze_repair_timeline(trace: NormalizedTrace) -> Dict[str, Any]:
    """
    Build sequential verification severity steps from `full_ast` & `sandbox`
    verification events without overwriting repeated/unnumbered iterations:
      severity 0 = passed (no static or runtime failure)
      severity 1 = full_ast passed, sandbox failed
      severity 2 = full_ast failed
    """
    steps: List[Tuple[int, Dict[str, Dict[str, Any]]]] = []
    for ev in trace.verification_events:
        check = ev.get("check")
        if check not in ("full_ast", "sandbox"):
            continue
        raw_iter = ev.get("repair_iteration")
        rep_iter: Optional[int] = None
        if not isinstance(raw_iter, bool) and raw_iter is not None:
            try:
                rep_iter = int(raw_iter)
            except (TypeError, ValueError):
                rep_iter = None

        check_key = str(check)
        if (
            not steps
            or (rep_iter is not None and rep_iter != steps[-1][0])
            or (check_key in steps[-1][1])
        ):
            step_iter = rep_iter if rep_iter is not None else (steps[-1][0] + 1 if steps else 0)
            steps.append((step_iter, {check_key: ev}))
        else:
            steps[-1][1][check_key] = ev

    timeline: List[Dict[str, Any]] = []
    for step_idx, (rep_iter, checks) in enumerate(steps):
        ast_ev = checks.get("full_ast")
        sb_ev = checks.get("sandbox")

        ast_passed = ast_ev.get("passed") if ast_ev is not None else None
        sb_passed = sb_ev.get("passed") if sb_ev is not None else None

        if ast_passed is False:
            severity = 2
            err_cat = str(ast_ev.get("error_category") or "syntax_error")
        elif sb_passed is False:
            severity = 1
            err_cat = str(sb_ev.get("error_category") or "runtime_exception")
        elif sb_passed is True or (ast_passed is True and sb_ev is None and trace.is_complete is True):
            severity = 0
            err_cat = "none"
        else:
            severity = 1
            err_cat = "incomplete_verification"

        timeline.append({
            "step_index": step_idx,
            "repair_iteration": rep_iter,
            "severity": severity,
            "error_category": err_cat,
            "full_ast_passed": ast_passed,
            "sandbox_passed": sb_passed,
        })

    improvement_count = 0
    regression_count = 0
    identical_error_loop_count = 0
    stalled_step_count = 0

    for prev, curr in zip(timeline, timeline[1:]):
        if curr["severity"] < prev["severity"]:
            improvement_count += 1
        elif curr["severity"] > prev["severity"]:
            regression_count += 1
        elif curr["severity"] > 0:
            if curr["error_category"] == prev["error_category"]:
                identical_error_loop_count += 1
            else:
                stalled_step_count += 1

    return {
        "timeline": timeline,
        "improvement_count": improvement_count,
        "regression_count": regression_count,
        "identical_error_loop_count": identical_error_loop_count,
        "stalled_step_count": stalled_step_count,
    }


def _score_trajectory_and_monotonicity(trace: NormalizedTrace) -> Tuple[float, Dict[str, Any]]:
    """
    Score stage alignment & repair monotonicity (0-100):
    - Stage sequence alignment (50 pts): Levenshtein distance of consecutive-collapsed
      `stage_sequence` against expected milestone templates (normalized by `len(best_template)`).
    - Repair monotonicity (50 pts): requires actual verification events (0 pts when omitted
      in current schema), rewards monotonic error reduction, and penalizes regressions (`-15`),
      identical-error loops (`-10`), and lateral stalls (`-4`).
    """
    stage_seq = list(trace.stage_sequence) if trace.stage_sequence else list(trace.stages_seen)
    if "repair" in stage_seq:
        templates = EXPECTED_REPAIR_TEMPLATES
    else:
        templates = (EXPECTED_HAPPY_STAGES,)

    best_template = min(templates, key=lambda tmpl: (_levenshtein(stage_seq, tmpl), abs(len(stage_seq) - len(tmpl))))
    stage_edit_distance = _levenshtein(stage_seq, best_template)
    skipped_stages = [s for s in dict.fromkeys(best_template) if s not in stage_seq]
    unexpected_stages = [s for s in dict.fromkeys(stage_seq) if s not in best_template]

    if not stage_seq:
        stage_pts = 0.0
    else:
        denom = float(max(len(best_template), 1))
        stage_pts = 50.0 * max(0.0, 1.0 - (stage_edit_distance / denom))

    repair_info = _analyze_repair_timeline(trace)
    timeline = repair_info["timeline"]
    regression_count = repair_info["regression_count"]
    identical_loop_count = repair_info["identical_error_loop_count"]
    stalled_count = repair_info["stalled_step_count"]

    if not timeline:
        # Do not grant 50/50 monotonicity credit when verification checks were skipped entirely
        mono_pts = 25.0 if (trace.is_legacy and trace.is_complete is True) else 0.0
    elif len(timeline) == 1:
        sev0 = timeline[0]["severity"]
        if sev0 == 0:
            mono_pts = 50.0
        elif sev0 == 1:
            mono_pts = 20.0
        else:
            mono_pts = 10.0
    else:
        first_sev = timeline[0]["severity"]
        last_sev = timeline[-1]["severity"]
        if last_sev == 0:
            base_mono = 50.0
        elif last_sev < first_sev:
            base_mono = 25.0
        else:
            base_mono = 15.0
        mono_pts = max(
            0.0,
            min(
                50.0,
                base_mono
                - 15.0 * regression_count
                - 10.0 * identical_loop_count
                - 4.0 * stalled_count,
            ),
        )

    score = _clamp(stage_pts + mono_pts)
    details = {
        "stages_seen": list(trace.stages_seen),
        "stage_sequence": stage_seq,
        "expected_template": list(best_template),
        "stage_edit_distance": stage_edit_distance,
        "skipped_stages": skipped_stages,
        "unexpected_stages": unexpected_stages,
        "repair_timeline": timeline,
        "improvement_count": repair_info["improvement_count"],
        "regression_count": regression_count,
        "identical_error_loop_count": identical_loop_count,
        "stalled_step_count": stalled_count,
        "points": {
            "stage_alignment": round(stage_pts, 2),
            "monotonicity": round(mono_pts, 2),
        },
    }
    return score, details


def _score_reliability_and_efficiency(
    trace: NormalizedTrace,
    ast_ok: bool = True,
    code_checked: bool = False,
) -> Tuple[float, Dict[str, Any]]:
    """
    Score reliability & efficiency (0-100) without trusting inconsistent `first_shot_success`
    flags or double-penalizing recovered runs.
    """
    is_complete = bool(trace.is_complete is True and not trace.is_incomplete and (not code_checked or ast_ok))
    has_retries_or_repairs = bool(
        trace.repair_iterations > 0
        or trace.subtask_retries > 0
        or trace.microtask_failures > 0
    )
    first_shot = bool(
        is_complete
        and not has_retries_or_repairs
        and (trace.first_shot_success is not False)
    )
    recovered_flag = bool(is_complete and not first_shot and has_retries_or_repairs)

    if trace.schema_status == "empty" or trace.total_event_count == 0:
        base_pts = 0.0
    elif first_shot:
        base_pts = 100.0
    elif recovered_flag:
        # Avoid double-counting a -15 base drop on top of per-repair / per-retry deductions
        base_pts = 96.0
    elif is_complete:
        base_pts = 88.0
    elif (not code_checked and trace.syntax_valid is True) or (code_checked and ast_ok):
        base_pts = 30.0
    elif trace.plan_event is not None:
        base_pts = 15.0
    else:
        base_pts = 8.0

    penalties = {
        "subtask_retries": min(20.0, 4.0 * max(0, trace.subtask_retries)),
        "microtask_failures": min(24.0, 6.0 * max(0, trace.microtask_failures)),
        "repair_iterations": min(30.0, 6.0 * max(0, trace.repair_iterations)),
        "token_limit_hits": min(15.0, 5.0 * max(0, trace.token_limit_hits)),
        "llm_failed_attempts": min(15.0, 5.0 * max(0, trace.llm_failed_attempts)),
        "malformed_json_lines": min(15.0, 5.0 * max(0, trace.malformed_line_count)),
        "incomplete_trace": 15.0 if (trace.is_incomplete and base_pts > 0.0) else 0.0,
    }
    total_penalty = sum(penalties.values())
    score = _clamp(base_pts - total_penalty)

    details = {
        "is_complete_effective": is_complete,
        "first_shot_success": first_shot,
        "recovered_flag": recovered_flag,
        "base_points": base_pts,
        "penalties": penalties,
        "subtask_retries": trace.subtask_retries,
        "microtask_failures": trace.microtask_failures,
        "repair_iterations": trace.repair_iterations,
        "token_limit_hits": trace.token_limit_hits,
        "llm_failed_attempts": trace.llm_failed_attempts,
        "llm_calls": trace.llm_calls,
        "total_tokens": trace.total_tokens,
        "duration_sec": trace.duration_sec,
    }
    return score, details


# ---------------------------------------------------------------------------
# Public Evaluation API
# ---------------------------------------------------------------------------

def evaluate_trace_trajectory(
    trace: NormalizedTrace,
    task_id: str = "unknown",
    rep_index: int = 0,
    candidate_code: Optional[str] = None,
    category: Optional[str] = None,
    trace_path: Optional[Path | str] = None,
    code_path: Optional[Path | str] = None,
    require_candidate_code: bool = False,
) -> TrajectoryReport:
    """Compute deterministic trajectory scores and diagnostics from a `NormalizedTrace`."""
    resolved_trace_path = Path(trace_path) if trace_path is not None else (Path(trace.source_path) if trace.source_path else None)
    resolved_category = _resolve_category(task_id, category=category, trace_path=resolved_trace_path)

    cs_score, cs_details = _score_contracts_and_sandbox(
        trace,
        candidate_code=candidate_code,
        require_candidate_code=require_candidate_code,
    )
    tm_score, tm_details = _score_trajectory_and_monotonicity(trace)
    code_checked = (candidate_code is not None) or require_candidate_code
    re_score, re_details = _score_reliability_and_efficiency(
        trace,
        ast_ok=bool(cs_details["ast_ok"]),
        code_checked=code_checked,
    )

    total_score = _clamp(
        CONTRACTS_AND_SANDBOX_WEIGHT * cs_score
        + TRAJECTORY_AND_MONOTONICITY_WEIGHT * tm_score
        + RELIABILITY_AND_EFFICIENCY_WEIGHT * re_score
    )

    effective_complete = bool(re_details["is_complete_effective"])
    final_err = trace.final_error_category
    if code_checked and not cs_details["ast_ok"]:
        if cs_details["ast_check_source"] == "missing_candidate_file":
            final_err = "missing_candidate_code"
        elif not final_err or final_err == "none":
            final_err = "syntax_error"
    elif not final_err:
        if effective_complete:
            final_err = "none"
        elif trace.schema_status == "empty":
            final_err = "empty_trace"
        elif trace.is_incomplete:
            final_err = "incomplete_trace"
        elif tm_details["repair_timeline"]:
            final_err = str(tm_details["repair_timeline"][-1]["error_category"])
        else:
            final_err = "unknown"

    diagnostics: Dict[str, Any] = {
        "trace_path": str(resolved_trace_path) if resolved_trace_path else None,
        "code_path": str(code_path) if code_path is not None else None,
        "flags": list(trace.flags),
        "failure_stage": trace.failure_stage,
        "exception_stage": trace.exception_stage,
        "model": trace.model,
        "game_name": trace.game_name,
        "app_archetype": trace.app_archetype,
        "error_categories": dict(trace.error_categories),
        "contracts_and_sandbox": cs_details,
        "trajectory_and_monotonicity": tm_details,
        "reliability_and_efficiency": re_details,
    }

    return TrajectoryReport(
        task_id=task_id,
        rep_index=rep_index,
        score=total_score,
        contracts_and_sandbox=cs_score,
        trajectory_and_monotonicity=tm_score,
        reliability_and_efficiency=re_score,
        is_complete=effective_complete,
        first_shot_success=bool(re_details["first_shot_success"]),
        recovered_flag=bool(re_details["recovered_flag"]),
        schema_status=trace.schema_status,
        is_incomplete=bool(trace.is_incomplete),
        is_legacy=bool(trace.is_legacy),
        malformed_json_lines=int(trace.malformed_line_count),
        final_error_category=str(final_err),
        stage_edit_distance=int(tm_details["stage_edit_distance"]),
        regression_count=int(tm_details["regression_count"]),
        identical_error_loop_count=int(tm_details["identical_error_loop_count"]),
        diagnostics=diagnostics,
        category=resolved_category,
    )


def evaluate_run_trajectory(
    task_id: str,
    trace_path: Path | str,
    rep_index: int = 0,
    code_path: Optional[Path | str] = None,
    category: Optional[str] = None,
) -> TrajectoryReport:
    """
    Load `traces.jsonl` and sibling/explicit `candidate_game.py` from disk and score trajectory.
    When `code_path` is explicitly supplied (or expected in a run directory), missing
    `candidate_game.py` is penalized rather than hidden behind trace-only fallbacks.
    """
    t_path = Path(trace_path)
    trace = normalize_trace_file(t_path)

    resolved_code_path: Optional[Path] = None
    candidate_code: Optional[str] = None
    require_code = False

    if code_path is not None:
        resolved_code_path = Path(code_path)
        require_code = True
    else:
        sibling_code = t_path.parent / "candidate_game.py"
        if sibling_code.exists():
            resolved_code_path = sibling_code
            require_code = True
        elif t_path.exists() and not trace.is_legacy:
            # Current-schema run directory missing candidate_game.py must not score 100 from trace alone
            resolved_code_path = sibling_code
            require_code = True

    if resolved_code_path is not None and resolved_code_path.exists() and resolved_code_path.is_file():
        try:
            candidate_code = resolved_code_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            candidate_code = None

    return evaluate_trace_trajectory(
        trace=trace,
        task_id=task_id,
        rep_index=rep_index,
        candidate_code=candidate_code,
        category=category,
        trace_path=t_path,
        code_path=resolved_code_path,
        require_candidate_code=require_code,
    )


# ---------------------------------------------------------------------------
# Artifact Discovery & Sequential Suite Aggregation
# ---------------------------------------------------------------------------

def discover_trajectory_targets(
    artifacts_root: Path | str = SCRATCH_ARTIFACTS_DIR,
    task_ids: Optional[Sequence[str]] = None,
    run_id: Optional[str] = None,
) -> List[Tuple[str, int, Path, Optional[Path]]]:
    """
    Discover `(task_id, rep_index, trace_path, code_path)` entries under `artifacts_root`.
    Strictly validates `suite_manifest.json` when present (never silently falling back
    to stale `rep_*` or top-level files on manifest errors).
    """
    root = Path(artifacts_root).resolve()
    manifest_targets = load_validated_suite_manifest(
        artifacts_root=root,
        task_ids=task_ids,
        run_id=run_id,
        require_code=False,
    )
    if manifest_targets is not None:
        return manifest_targets

    if run_id is not None:
        return []

    ordered_ids = list(task_ids) if task_ids is not None else [t.task_id for t in TASKS]
    targets: List[Tuple[str, int, Path, Optional[Path]]] = []
    for tid in ordered_ids:
        validate_safe_task_id(tid)
        t_dir = ensure_path_within_root(root / tid, root, label="task_dir")
        if not t_dir.exists() or not t_dir.is_dir():
            continue
        rep_dirs = sorted(
            (p for p in t_dir.iterdir() if p.is_dir() and not p.is_symlink() and re.fullmatch(r"rep_\d+", p.name)),
            key=lambda p: int(p.name.split("_", 1)[1]),
        )
        if rep_dirs:
            for r_dir in rep_dirs:
                rep_idx = int(r_dir.name.split("_", 1)[1])
                t_p = ensure_path_within_root(r_dir / "traces.jsonl", root, label="trace_path")
                c_p = ensure_path_within_root(r_dir / "candidate_game.py", root, label="code_path")
                targets.append((tid, rep_idx, t_p, c_p))
        elif (t_dir / "traces.jsonl").is_file():
            t_p = ensure_path_within_root(t_dir / "traces.jsonl", root, label="trace_path")
            c_p = ensure_path_within_root(t_dir / "candidate_game.py", root, label="code_path")
            targets.append((tid, 0, t_p, c_p))

    return targets


def summarize_trajectory_reports(reports: Sequence[TrajectoryReport]) -> SuiteTrajectorySummary:
    """Aggregate per-run `TrajectoryReport`s into per-task, per-category, and suite metrics."""
    grouped: Dict[str, List[TrajectoryReport]] = {}
    schema_counts: Counter = Counter()
    error_counts: Counter = Counter()

    for rep in reports:
        grouped.setdefault(rep.task_id, []).append(rep)
        schema_counts[rep.schema_status] += 1
        if rep.final_error_category and rep.final_error_category != "none":
            error_counts[rep.final_error_category] += 1

    per_task: Dict[str, TaskTrajectorySummary] = {}
    cat_scores: Dict[str, List[float]] = {}

    for tid, task_runs in grouped.items():
        n = len(task_runs)
        scores = [_clamp(r.score) for r in task_runs]
        mean_s = round(sum(scores) / n, 2)
        min_s = round(min(scores), 2)
        max_s = round(max(scores), 2)
        spread = round(max_s - min_s, 2)
        category = task_runs[0].category or _resolve_category(tid)

        per_task[tid] = TaskTrajectorySummary(
            task_id=tid,
            category=category,
            run_count=n,
            mean_score=mean_s,
            min_score=min_s,
            max_score=max_s,
            spread=spread,
            mean_contracts_and_sandbox=round(sum(_clamp(r.contracts_and_sandbox) for r in task_runs) / n, 2),
            mean_trajectory_and_monotonicity=round(sum(_clamp(r.trajectory_and_monotonicity) for r in task_runs) / n, 2),
            mean_reliability_and_efficiency=round(sum(_clamp(r.reliability_and_efficiency) for r in task_runs) / n, 2),
            completion_rate_pct=round(100.0 * sum(1 for r in task_runs if r.is_complete) / n, 2),
            first_pass_rate_pct=round(100.0 * sum(1 for r in task_runs if r.first_shot_success) / n, 2),
            recovery_rate_pct=round(100.0 * sum(1 for r in task_runs if r.recovered_flag) / n, 2),
            runs=list(task_runs),
        )
        cat_scores.setdefault(category, []).append(mean_s)

    per_category = {
        cat: round(sum(vals) / len(vals), 2)
        for cat, vals in sorted(cat_scores.items())
    }
    task_means = [t.mean_score for t in per_task.values()]
    overall_avg = round(sum(task_means) / len(task_means), 2) if task_means else 0.0

    total_n = len(reports)
    completion_pct = round(100.0 * sum(1 for r in reports if r.is_complete) / total_n, 2) if total_n else 0.0
    first_pass_pct = round(100.0 * sum(1 for r in reports if r.first_shot_success) / total_n, 2) if total_n else 0.0
    recovery_pct = round(100.0 * sum(1 for r in reports if r.recovered_flag) / total_n, 2) if total_n else 0.0

    return SuiteTrajectorySummary(
        overall_avg_score=overall_avg,
        task_count=len(per_task),
        total_runs=total_n,
        completion_rate_pct=completion_pct,
        first_pass_rate_pct=first_pass_pct,
        recovery_rate_pct=recovery_pct,
        per_task=per_task,
        per_category=per_category,
        schema_status_counts=dict(schema_counts),
        final_error_categories=dict(error_counts),
    )


def evaluate_suite_trajectory(
    artifacts_root: Path | str = SCRATCH_ARTIFACTS_DIR,
    targets: Optional[Sequence[Tuple[str, int, Path | str, Optional[Path | str]]]] = None,
    task_ids: Optional[Sequence[str]] = None,
    run_id: Optional[str] = None,
) -> SuiteTrajectorySummary:
    """Sequentially evaluate trajectory quality across discovered or explicit run targets."""
    resolved_targets: List[Tuple[str, int, Path, Optional[Path]]]
    if targets is not None:
        resolved_targets = [
            (tid, int(rep), Path(tp), Path(cp) if cp is not None else None)
            for tid, rep, tp, cp in targets
        ]
    else:
        resolved_targets = discover_trajectory_targets(
            artifacts_root=artifacts_root,
            task_ids=task_ids,
            run_id=run_id,
        )

    reports = [
        evaluate_run_trajectory(
            task_id=tid,
            trace_path=tp,
            rep_index=rep_idx,
            code_path=cp,
        )
        for tid, rep_idx, tp, cp in resolved_targets
    ]
    return summarize_trajectory_reports(reports)


def _main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Deterministic offline trajectory evaluator.")
    parser.add_argument("--artifacts-root", type=str, default=str(SCRATCH_ARTIFACTS_DIR))
    parser.add_argument("--run-id", type=str, default=None, help="Optional suite_manifest.json run_id filter.")
    args = parser.parse_args(argv)

    try:
        summary = evaluate_suite_trajectory(
            artifacts_root=Path(args.artifacts_root),
            run_id=args.run_id,
        )
    except Exception as exc:
        print(f"[TRAJECTORY ERROR] {type(exc).__name__}: {redact_secrets(str(exc))}", file=sys.stderr)
        return 1

    if summary.total_runs == 0:
        print(
            f"[TRAJECTORY ERROR] No trajectory artifacts found under '{args.artifacts_root}'.",
            file=sys.stderr,
        )
        return 1

    print(json.dumps(summary.to_dict(), indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
