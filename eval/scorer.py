"""
Composite multi-stage evaluator and atomic overwrite-in-place results writer (`eval/scorer.py`).

Combines all three evaluation stages on a finite 0.0-100.0 scale using `CROSS_STAGE_WEIGHTS`:
- Playability (`eval/playability.py`): 35%
- Trajectory (`eval/trajectory.py`): 35%
- TruLens GPA Semantic Judge (`eval/trulens_judge.py`): 30%

Integrity guarantees:
- Strictly rejects `NaN` / `Infinity` in stage inputs, weights, and `grades.jsonl` (`allow_nan=False`).
- Separates live LLM judge metrics from provisional `fallback_heuristic` metrics, surfaces
  `is_incomplete`, `is_legacy`, `malformed_json_lines`, `schema_valid`, and split quota/circuit-breaker
  counters in `SuiteGradeReport` and `summary.txt`.
- Refuses to silently overwrite `eval_results/` or exit `0` when live judging fails (unless
  `--allow-fallback` is explicitly requested), and guards canonical `eval_results/` against
  accidental clobbering by partial `--tasks` subsets or `--offline` debug runs (unless
  `--output-dir <dir>` or `--allow-partial-overwrite` is supplied).
- Writes `summary.txt` and `grades.jsonl` atomically via sibling temp files + `os.replace`.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, field
import datetime
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.config import (  # noqa: E402
    CROSS_STAGE_WEIGHTS,
    EVAL_RESULTS_DIR,
    JudgeConfig,
    SCRATCH_ARTIFACTS_DIR,
    atomic_write_text,
    ensure_path_within_root,
    redact_secrets,
    validate_safe_task_id,
    validate_stage_weights,
)
from eval.playability import (  # noqa: E402
    DEFAULT_PLAYABILITY_TIMEOUT_SEC,
    FAILURE_RUNTIME_CRASH,
    PlayabilityReport,
    evaluate_candidate_playability,
)
from eval.tasks import TASKS, TASKS_BY_ID, get_task  # noqa: E402
from eval.traces.collector import collect_suite, load_validated_suite_manifest  # noqa: E402
from eval.trajectory import (  # noqa: E402
    TrajectoryReport,
    evaluate_run_trajectory,
)
from eval.trulens_judge import (  # noqa: E402
    BACKEND_FALLBACK_HEURISTIC,
    JudgeRateLimiter,
    JudgeReport,
    evaluate_artifact_with_trulens_judge,
)


# ---------------------------------------------------------------------------
# Public Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class RunGrade:
    task_id: str
    category: str
    rep_index: int
    final_score: float
    letter_grade: str
    playability_score: float
    trajectory_score: float
    judge_score: float
    playability_failure_kind: str
    trajectory_is_complete: bool
    first_shot_success: bool
    recovered_flag: bool
    final_error_category: str
    judge_backend_used: str
    judge_model: str
    fallback_reason: Optional[str]
    quota_or_rate_limit_hit: bool
    schema_valid: bool
    is_provisional_heuristic: bool = False
    api_quota_error: bool = False
    quota_retried_ok: bool = False
    circuit_breaker_skipped: bool = False
    divergence_flags: List[str] = field(default_factory=list)
    schema_status: str = "current"
    is_incomplete: bool = False
    is_legacy: bool = False
    malformed_json_lines: int = 0
    stage_weights: Dict[str, float] = field(default_factory=lambda: dict(CROSS_STAGE_WEIGHTS))
    playability: Dict[str, Any] = field(default_factory=dict)
    trajectory: Dict[str, Any] = field(default_factory=dict)
    judge: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TaskGradeSummary:
    task_id: str
    category: str
    run_count: int
    mean_score: float
    min_score: float
    max_score: float
    spread: float
    letter_grade: str
    mean_playability: float
    mean_trajectory: float
    mean_judge: float
    mean_llm_judge: Optional[float] = None
    mean_heuristic_judge: Optional[float] = None
    llm_judged_runs: int = 0
    heuristic_fallback_runs: int = 0
    incomplete_runs: int = 0
    legacy_runs: int = 0
    malformed_json_lines: int = 0
    is_provisional: bool = False
    runs: List[RunGrade] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["runs"] = [r.to_dict() for r in self.runs]
        return data


@dataclass
class SuiteGradeReport:
    evaluated_at: str
    git_commit: str
    overall_score: float
    letter_grade: str
    overall_playability: float
    overall_trajectory: float
    overall_judge: float
    task_count: int
    total_runs: int
    completion_rate_pct: float
    first_pass_rate_pct: float
    evaluation_mode: str = "live_llm"
    is_provisional: bool = False
    overall_llm_judge: Optional[float] = None
    overall_heuristic_judge: Optional[float] = None
    llm_judged_runs: int = 0
    heuristic_fallback_runs: int = 0
    judge_schema_invalid_runs: int = 0
    api_quota_errors: int = 0
    quota_retried_ok_runs: int = 0
    circuit_breaker_skips: int = 0
    incomplete_runs: int = 0
    legacy_runs: int = 0
    malformed_json_lines_total: int = 0
    schema_status_counts: Dict[str, int] = field(default_factory=dict)
    stage_weights: Dict[str, float] = field(default_factory=lambda: dict(CROSS_STAGE_WEIGHTS))
    per_task: Dict[str, TaskGradeSummary] = field(default_factory=dict)
    per_category: Dict[str, float] = field(default_factory=dict)
    playability_failure_counts: Dict[str, int] = field(default_factory=dict)
    judge_backend_counts: Dict[str, int] = field(default_factory=dict)
    judge_fallback_reasons: Dict[str, int] = field(default_factory=dict)
    quota_or_rate_limit_hits: int = 0
    divergence_counts: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "evaluated_at": self.evaluated_at,
            "git_commit": self.git_commit,
            "evaluation_mode": self.evaluation_mode,
            "is_provisional": self.is_provisional,
            "overall_score": self.overall_score,
            "letter_grade": self.letter_grade,
            "overall_playability": self.overall_playability,
            "overall_trajectory": self.overall_trajectory,
            "overall_judge": self.overall_judge,
            "overall_llm_judge": self.overall_llm_judge,
            "overall_heuristic_judge": self.overall_heuristic_judge,
            "task_count": self.task_count,
            "total_runs": self.total_runs,
            "completion_rate_pct": self.completion_rate_pct,
            "first_pass_rate_pct": self.first_pass_rate_pct,
            "llm_judged_runs": self.llm_judged_runs,
            "heuristic_fallback_runs": self.heuristic_fallback_runs,
            "judge_schema_invalid_runs": self.judge_schema_invalid_runs,
            "api_quota_errors": self.api_quota_errors,
            "quota_retried_ok_runs": self.quota_retried_ok_runs,
            "circuit_breaker_skips": self.circuit_breaker_skips,
            "incomplete_runs": self.incomplete_runs,
            "legacy_runs": self.legacy_runs,
            "malformed_json_lines_total": self.malformed_json_lines_total,
            "schema_status_counts": dict(self.schema_status_counts),
            "stage_weights": dict(self.stage_weights),
            "per_task": {k: v.to_dict() for k, v in self.per_task.items()},
            "per_category": dict(self.per_category),
            "playability_failure_counts": dict(self.playability_failure_counts),
            "judge_backend_counts": dict(self.judge_backend_counts),
            "judge_fallback_reasons": dict(self.judge_fallback_reasons),
            "quota_or_rate_limit_hits": self.quota_or_rate_limit_hits,
            "divergence_counts": dict(self.divergence_counts),
        }


# ---------------------------------------------------------------------------
# Helpers & Composite Math
# ---------------------------------------------------------------------------

def _clamp(value: float, lo: float = 0.0, hi: float = 100.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Composite score input must be numeric, got {value!r}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"Composite score input must be finite (no NaN/Inf), got {value!r}")
    return round(max(lo, min(hi, val)), 2)


def _letter_grade(score: float) -> str:
    s = _clamp(score)
    if s >= 90.0:
        return "A"
    if s >= 80.0:
        return "B"
    if s >= 70.0:
        return "C"
    if s >= 60.0:
        return "D"
    return "F"


def _current_git_commit() -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return "unknown"


_CANONICAL_TASK_ORDER = {t.task_id: idx for idx, t in enumerate(TASKS)}


def _task_sort_key(task_id: str) -> Tuple[int, str]:
    if task_id in _CANONICAL_TASK_ORDER:
        return (0, f"{_CANONICAL_TASK_ORDER[task_id]:04d}")
    return (1, task_id)


def score_run(
    playability: PlayabilityReport,
    trajectory: TrajectoryReport,
    judge: JudgeReport,
    stage_weights: Optional[Mapping[str, float]] = None,
) -> RunGrade:
    """Combine Playability (35%), Trajectory (35%), and Semantic Judge (30%) into a `RunGrade`."""
    weights = validate_stage_weights(stage_weights if stage_weights is not None else CROSS_STAGE_WEIGHTS)

    play_score = 0.0 if playability.failure_kind == FAILURE_RUNTIME_CRASH else _clamp(playability.score)
    traj_score = _clamp(trajectory.score)
    judge_score = _clamp(judge.score)

    final = _clamp(
        weights["playability"] * play_score
        + weights["trajectory"] * traj_score
        + weights["semantic_judge"] * judge_score
    )
    category = (
        judge.category
        if judge.category and judge.category != "uncategorized"
        else (playability.category or trajectory.category or (TASKS_BY_ID[playability.task_id].category if playability.task_id in TASKS_BY_ID else "uncategorized"))
    )
    is_provisional_heur = bool(
        getattr(judge, "is_provisional_heuristic", False)
        or judge.judge_backend_used == BACKEND_FALLBACK_HEURISTIC
    )

    return RunGrade(
        task_id=playability.task_id,
        category=category,
        rep_index=playability.rep_index,
        final_score=final,
        letter_grade=_letter_grade(final),
        playability_score=play_score,
        trajectory_score=traj_score,
        judge_score=judge_score,
        playability_failure_kind=playability.failure_kind,
        trajectory_is_complete=bool(trajectory.is_complete),
        first_shot_success=bool(trajectory.first_shot_success),
        recovered_flag=bool(trajectory.recovered_flag),
        final_error_category=trajectory.final_error_category,
        judge_backend_used=judge.judge_backend_used,
        judge_model=judge.judge_model,
        fallback_reason=judge.fallback_reason,
        quota_or_rate_limit_hit=bool(judge.quota_or_rate_limit_hit),
        schema_valid=bool(judge.schema_valid),
        is_provisional_heuristic=is_provisional_heur,
        api_quota_error=bool(getattr(judge, "api_quota_error", False)),
        quota_retried_ok=bool(getattr(judge, "quota_retried_ok", False)),
        circuit_breaker_skipped=bool(getattr(judge, "circuit_breaker_skipped", False)),
        divergence_flags=list(judge.divergence_flags),
        schema_status=trajectory.schema_status,
        is_incomplete=bool(trajectory.is_incomplete or judge.is_incomplete),
        is_legacy=bool(trajectory.is_legacy or judge.is_legacy),
        malformed_json_lines=max(int(trajectory.malformed_json_lines), int(judge.malformed_json_lines)),
        stage_weights=weights,
        playability={
            "score": play_score,
            "boot_score": 0.0 if playability.failure_kind == FAILURE_RUNTIME_CRASH else _clamp(playability.boot_score),
            "interaction_score": 0.0 if playability.failure_kind == FAILURE_RUNTIME_CRASH else _clamp(playability.interaction_score),
            "rules_score": 0.0 if playability.failure_kind == FAILURE_RUNTIME_CRASH else _clamp(playability.rules_score),
            "failure_kind": playability.failure_kind,
            "duration_sec": playability.duration_sec,
        },
        trajectory={
            "score": traj_score,
            "contracts_and_sandbox": _clamp(trajectory.contracts_and_sandbox),
            "trajectory_and_monotonicity": _clamp(trajectory.trajectory_and_monotonicity),
            "reliability_and_efficiency": _clamp(trajectory.reliability_and_efficiency),
            "stage_edit_distance": trajectory.stage_edit_distance,
            "regression_count": trajectory.regression_count,
            "identical_error_loop_count": trajectory.identical_error_loop_count,
        },
        judge={
            "score": judge_score,
            "plan_quality": _clamp(judge.plan_quality),
            "plan_adherence": _clamp(judge.plan_adherence),
            "spec_alignment": _clamp(judge.spec_alignment),
            "judge_backend_used": judge.judge_backend_used,
            "judge_model": judge.judge_model,
            "is_provisional_heuristic": is_provisional_heur,
            "fallback_reason": judge.fallback_reason,
            "judge_latency_sec": judge.judge_latency_sec,
            "judge_input_chars": judge.diagnostics.get("judge_input_chars"),
            "estimated_input_tokens": judge.diagnostics.get("estimated_input_tokens"),
            "truncated_fields": judge.diagnostics.get("truncated_fields", []),
        },
    )


def summarize_suite_grades(
    run_grades: Sequence[RunGrade],
    stage_weights: Optional[Mapping[str, float]] = None,
    git_commit: Optional[str] = None,
    offline_requested: bool = False,
) -> SuiteGradeReport:
    """Aggregate per-run `RunGrade` objects into a `SuiteGradeReport` with full integrity telemetry."""
    weights = validate_stage_weights(stage_weights if stage_weights is not None else CROSS_STAGE_WEIGHTS)
    grouped: Dict[str, List[RunGrade]] = {}
    play_fail_counts: Counter = Counter()
    backend_counts: Counter = Counter()
    fallback_counts: Counter = Counter()
    divergence_counts: Counter = Counter()
    schema_counts: Counter = Counter()

    quota_hits = 0
    api_quota_errors = 0
    quota_retried_ok_runs = 0
    circuit_breaker_skips = 0
    schema_invalid_runs = 0
    incomplete_runs = 0
    legacy_runs = 0
    malformed_lines_total = 0

    for orig_rg in run_grades:
        p_s = _clamp(orig_rg.playability_score)
        t_s = _clamp(orig_rg.trajectory_score)
        j_s = _clamp(orig_rg.judge_score)
        if stage_weights is not None and orig_rg.stage_weights != weights:
            recomputed_final = _clamp(
                weights["playability"] * p_s
                + weights["trajectory"] * t_s
                + weights["semantic_judge"] * j_s
            )
            rg = RunGrade(
                **{
                    **orig_rg.to_dict(),
                    "final_score": recomputed_final,
                    "letter_grade": _letter_grade(recomputed_final),
                    "stage_weights": dict(weights),
                }
            )
        else:
            rg = orig_rg

        grouped.setdefault(rg.task_id, []).append(rg)
        play_fail_counts[rg.playability_failure_kind] += 1
        backend_counts[rg.judge_backend_used] += 1
        schema_counts[rg.schema_status] += 1
        if rg.fallback_reason:
            fallback_counts[rg.fallback_reason] += 1
        if rg.quota_or_rate_limit_hit:
            quota_hits += 1
        if rg.api_quota_error:
            api_quota_errors += 1
        if rg.quota_retried_ok:
            quota_retried_ok_runs += 1
        if rg.circuit_breaker_skipped:
            circuit_breaker_skips += 1
        if not rg.schema_valid:
            schema_invalid_runs += 1
        if rg.is_incomplete:
            incomplete_runs += 1
        if rg.is_legacy:
            legacy_runs += 1
        malformed_lines_total += max(0, int(rg.malformed_json_lines))
        for df in rg.divergence_flags:
            divergence_counts[df] += 1

    per_task: Dict[str, TaskGradeSummary] = {}
    cat_scores: Dict[str, List[float]] = {}
    task_llm_means: List[float] = []
    task_heur_means: List[float] = []

    for tid in sorted(grouped.keys(), key=_task_sort_key):
        runs = sorted(grouped[tid], key=lambda r: r.rep_index)
        n = len(runs)
        scores = [_clamp(r.final_score) for r in runs]
        mean_s = round(sum(scores) / n, 2)
        min_s = round(min(scores), 2)
        max_s = round(max(scores), 2)
        spread = round(max_s - min_s, 2)
        category = runs[0].category

        llm_vals = [_clamp(r.judge_score) for r in runs if not r.is_provisional_heuristic]
        heur_vals = [_clamp(r.judge_score) for r in runs if r.is_provisional_heuristic]
        mean_llm = round(sum(llm_vals) / len(llm_vals), 2) if llm_vals else None
        mean_heur = round(sum(heur_vals) / len(heur_vals), 2) if heur_vals else None
        if mean_llm is not None:
            task_llm_means.append(mean_llm)
        if mean_heur is not None:
            task_heur_means.append(mean_heur)

        t_inc = sum(1 for r in runs if r.is_incomplete)
        t_leg = sum(1 for r in runs if r.is_legacy)
        t_malf = sum(max(0, int(r.malformed_json_lines)) for r in runs)
        t_provisional = bool(heur_vals or t_inc > 0 or t_leg > 0 or t_malf > 0)

        per_task[tid] = TaskGradeSummary(
            task_id=tid,
            category=category,
            run_count=n,
            mean_score=mean_s,
            min_score=min_s,
            max_score=max_s,
            spread=spread,
            letter_grade=_letter_grade(mean_s),
            mean_playability=round(sum(_clamp(r.playability_score) for r in runs) / n, 2),
            mean_trajectory=round(sum(_clamp(r.trajectory_score) for r in runs) / n, 2),
            mean_judge=round(sum(_clamp(r.judge_score) for r in runs) / n, 2),
            mean_llm_judge=mean_llm,
            mean_heuristic_judge=mean_heur,
            llm_judged_runs=len(llm_vals),
            heuristic_fallback_runs=len(heur_vals),
            incomplete_runs=t_inc,
            legacy_runs=t_leg,
            malformed_json_lines=t_malf,
            is_provisional=t_provisional,
            runs=list(runs),
        )
        cat_scores.setdefault(category, []).append(mean_s)

    per_category = {
        cat: round(sum(vals) / len(vals), 2)
        for cat, vals in sorted(cat_scores.items())
    }
    task_summaries = list(per_task.values())
    if task_summaries:
        overall_score = round(sum(t.mean_score for t in task_summaries) / len(task_summaries), 2)
        overall_play = round(sum(t.mean_playability for t in task_summaries) / len(task_summaries), 2)
        overall_traj = round(sum(t.mean_trajectory for t in task_summaries) / len(task_summaries), 2)
        overall_judge = round(sum(t.mean_judge for t in task_summaries) / len(task_summaries), 2)
        completion_pct = round(
            sum(100.0 * sum(1 for r in t.runs if r.trajectory_is_complete) / t.run_count for t in task_summaries)
            / len(task_summaries),
            2,
        )
        first_pass_pct = round(
            sum(100.0 * sum(1 for r in t.runs if r.first_shot_success) / t.run_count for t in task_summaries)
            / len(task_summaries),
            2,
        )
    else:
        overall_score = overall_play = overall_traj = overall_judge = 0.0
        completion_pct = first_pass_pct = 0.0

    total_n = len(run_grades)
    llm_runs_n = sum(t.llm_judged_runs for t in task_summaries)
    heur_runs_n = sum(t.heuristic_fallback_runs for t in task_summaries)
    overall_llm_judge = round(sum(task_llm_means) / len(task_llm_means), 2) if task_llm_means else None
    overall_heur_judge = round(sum(task_heur_means) / len(task_heur_means), 2) if task_heur_means else None

    if offline_requested or (total_n > 0 and heur_runs_n == total_n and set(fallback_counts.keys()) <= {"judge_disabled", "heuristic_requested"}):
        eval_mode = "provisional_offline_heuristic"
    elif heur_runs_n == 0 and total_n > 0:
        eval_mode = "live_llm"
    elif llm_runs_n == 0 and heur_runs_n > 0:
        eval_mode = "provisional_full_fallback"
    else:
        eval_mode = "provisional_mixed_fallback"

    is_provisional = bool(
        eval_mode != "live_llm"
        or incomplete_runs > 0
        or legacy_runs > 0
        or malformed_lines_total > 0
    )

    return SuiteGradeReport(
        evaluated_at=datetime.datetime.now().isoformat(timespec="seconds"),
        git_commit=git_commit or _current_git_commit(),
        evaluation_mode=eval_mode,
        is_provisional=is_provisional,
        overall_score=overall_score,
        letter_grade=_letter_grade(overall_score),
        overall_playability=overall_play,
        overall_trajectory=overall_traj,
        overall_judge=overall_judge,
        overall_llm_judge=overall_llm_judge,
        overall_heuristic_judge=overall_heur_judge,
        task_count=len(per_task),
        total_runs=total_n,
        completion_rate_pct=completion_pct,
        first_pass_rate_pct=first_pass_pct,
        llm_judged_runs=llm_runs_n,
        heuristic_fallback_runs=heur_runs_n,
        judge_schema_invalid_runs=schema_invalid_runs,
        api_quota_errors=api_quota_errors,
        quota_retried_ok_runs=quota_retried_ok_runs,
        circuit_breaker_skips=circuit_breaker_skips,
        incomplete_runs=incomplete_runs,
        legacy_runs=legacy_runs,
        malformed_json_lines_total=malformed_lines_total,
        schema_status_counts=dict(schema_counts),
        stage_weights=weights,
        per_task=per_task,
        per_category=per_category,
        playability_failure_counts=dict(play_fail_counts),
        judge_backend_counts=dict(backend_counts),
        judge_fallback_reasons=dict(fallback_counts),
        quota_or_rate_limit_hits=quota_hits,
        divergence_counts=dict(divergence_counts),
    )


# ---------------------------------------------------------------------------
# Atomic Overwrite-in-Place Output Writers (`eval_results/summary.txt` & `grades.jsonl`)
# ---------------------------------------------------------------------------

def _task_flag_tags(ts: TaskGradeSummary) -> str:
    tags: List[str] = []
    if ts.heuristic_fallback_runs > 0:
        tags.append("HEUR")
    if ts.incomplete_runs > 0:
        tags.append("INC")
    if ts.legacy_runs > 0:
        tags.append("LEG")
    if ts.malformed_json_lines > 0:
        tags.append("MALF")
    if any(r.playability_failure_kind == FAILURE_RUNTIME_CRASH for r in ts.runs):
        tags.append("CRASH")
    return ",".join(tags) if tags else "OK"


def format_summary_text(report: SuiteGradeReport) -> str:
    llm_str = f"{report.overall_llm_judge:6.2f}" if report.overall_llm_judge is not None else "   N/A"
    heur_str = f"{report.overall_heuristic_judge:6.2f}" if report.overall_heuristic_judge is not None else "   N/A"
    grade_tag = f"{report.letter_grade} [PROVISIONAL]" if report.is_provisional else report.letter_grade

    lines: List[str] = [
        "======================================================================",
        "  AUTONOMOUS MULTI-AGENT GAME HARNESS — EVALUATION SUMMARY",
        "======================================================================",
        f"Evaluated At : {report.evaluated_at}",
        f"Git Commit   : {report.git_commit}",
        f"Eval Mode    : {report.evaluation_mode} (Provisional: {report.is_provisional})",
        f"Tasks / Runs : {report.task_count} tasks / {report.total_runs} runs",
        f"Stage Weights: Playability {round(report.stage_weights['playability']*100, 1):.1f}% | "
        f"Trajectory {round(report.stage_weights['trajectory']*100, 1):.1f}% | "
        f"Semantic Judge {round(report.stage_weights['semantic_judge']*100, 1):.1f}%",
    ]
    if report.is_provisional:
        lines.append(
            f"WARNING      : PROVISIONAL GRADE (heuristic_runs={report.heuristic_fallback_runs}/{report.total_runs}, "
            f"incomplete={report.incomplete_runs}, legacy={report.legacy_runs}, "
            f"malformed_lines={report.malformed_json_lines_total})"
        )

    lines.extend([
        "----------------------------------------------------------------------",
        f"OVERALL SCORE: {report.overall_score:6.2f} / 100.00  (Grade: {grade_tag})",
        f"  Playability: {report.overall_playability:6.2f} / 100.00",
        f"  Trajectory : {report.overall_trajectory:6.2f} / 100.00  "
        f"(Complete: {report.completion_rate_pct:.1f}% | First-Shot: {report.first_pass_rate_pct:.1f}%)",
        f"  GPA Judge  : {report.overall_judge:6.2f} / 100.00  "
        f"(LLM-Only: {llm_str} [{report.llm_judged_runs} runs] | Heuristic: {heur_str} [{report.heuristic_fallback_runs} runs])",
        "",
        "PER-CATEGORY SCORES:",
    ])
    for cat, val in sorted(report.per_category.items()):
        lines.append(f"  - {cat:26s}: {val:6.2f}")

    lines.extend([
        "",
        "PER-TASK BREAKDOWN:",
        f"  {'Task':<18s} {'Category':<23s} {'Runs':>4s} {'Play':>6s} {'Traj':>6s} {'Judge':>6s} {'Final':>6s} {'Sprd':>5s} {'Grd':>3s}  {'Flags'}",
        "  " + "-" * 96,
    ])
    for tid, ts in report.per_task.items():
        lines.append(
            f"  {tid:<18s} {ts.category:<23s} {ts.run_count:>4d} "
            f"{ts.mean_playability:>6.2f} {ts.mean_trajectory:>6.2f} {ts.mean_judge:>6.2f} "
            f"{ts.mean_score:>6.2f} {ts.spread:>5.2f} {ts.letter_grade:>3s}  {_task_flag_tags(ts)}"
        )

    lines.extend([
        "",
        "ARTIFACT & JUDGE INTEGRITY:",
        f"  Trace Schema Status  : {report.schema_status_counts or {'none': 0}}",
        f"  Trace Integrity Flags: incomplete_runs={report.incomplete_runs}, legacy_runs={report.legacy_runs}, malformed_json_lines={report.malformed_json_lines_total}",
        f"  Playability Failures : {report.playability_failure_counts}",
        f"  Judge Backends       : {report.judge_backend_counts}",
        f"  Judge Fallback Causes: {report.judge_fallback_reasons or {'none': report.total_runs}}",
        f"  Judge Schema Invalid : {report.judge_schema_invalid_runs}",
        f"  Quota & Breakers     : api_429_errors={report.api_quota_errors}, retried_ok={report.quota_retried_ok_runs}, circuit_breaker_skips={report.circuit_breaker_skips}",
        f"  Cross-Stage Diverge  : {report.divergence_counts or {'none': 0}}",
        "======================================================================",
    ])
    return "\n".join(lines) + "\n"


def write_eval_results(
    report: SuiteGradeReport,
    output_dir: Path | str = EVAL_RESULTS_DIR,
) -> Tuple[Path, Path]:
    """
    Atomically overwrite `summary.txt` and `grades.jsonl` cleanly in place via
    sibling temp files + `os.replace`, pre-validating strict RFC 8259 JSON (`allow_nan=False`).
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_path = out_dir / "summary.txt"
    grades_path = out_dir / "grades.jsonl"

    summary_payload = format_summary_text(report)

    jsonl_lines: List[str] = []
    suite_record = {"record_type": "suite_summary", **report.to_dict()}
    suite_record["per_task"] = {
        tid: {k: v for k, v in ts.to_dict().items() if k != "runs"}
        for tid, ts in report.per_task.items()
    }
    jsonl_lines.append(json.dumps(suite_record, ensure_ascii=False, allow_nan=False))

    for ts in report.per_task.values():
        for rg in ts.runs:
            jsonl_lines.append(
                json.dumps({"record_type": "run_grade", **rg.to_dict()}, ensure_ascii=False, allow_nan=False)
            )

    jsonl_payload = "\n".join(jsonl_lines) + "\n"

    # Write both files atomically only after both payloads serialized cleanly
    atomic_write_text(grades_path, jsonl_payload)
    atomic_write_text(summary_path, summary_payload)
    return summary_path, grades_path


# ---------------------------------------------------------------------------
# Full Pipeline Discovery & Execution
# ---------------------------------------------------------------------------

def discover_eval_targets(
    artifacts_root: Path | str = SCRATCH_ARTIFACTS_DIR,
    task_ids: Optional[Sequence[str]] = None,
    run_id: Optional[str] = None,
) -> List[Tuple[str, int, Path, Path]]:
    """
    Discover `(task_id, rep_index, trace_path, code_path)` tuples under `artifacts_root`.
    Strictly validates `suite_manifest.json` when present (never silently falling back
    to stale files on disk).
    """
    root = Path(artifacts_root).resolve()
    manifest_targets = load_validated_suite_manifest(
        artifacts_root=root,
        task_ids=task_ids,
        run_id=run_id,
        require_code=True,
    )
    if manifest_targets is not None:
        return [(tid, rep_idx, tp, cp) for tid, rep_idx, tp, cp in manifest_targets if cp is not None]

    if run_id is not None:
        return []

    ordered_ids = list(task_ids) if task_ids is not None else [t.task_id for t in TASKS]
    targets: List[Tuple[str, int, Path, Path]] = []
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
                if t_p.is_file() or c_p.is_file():
                    targets.append((tid, rep_idx, t_p, c_p))
        else:
            t_p = ensure_path_within_root(t_dir / "traces.jsonl", root, label="trace_path")
            c_p = ensure_path_within_root(t_dir / "candidate_game.py", root, label="code_path")
            if t_p.is_file() or c_p.is_file():
                targets.append((tid, 0, t_p, c_p))

    return targets


def run_evaluation_pipeline(
    artifacts_root: Path | str = SCRATCH_ARTIFACTS_DIR,
    output_dir: Path | str = EVAL_RESULTS_DIR,
    targets: Optional[Sequence[Tuple[str, int, Path | str, Path | str]]] = None,
    task_ids: Optional[Sequence[str]] = None,
    run_id: Optional[str] = None,
    collect: bool = False,
    repetitions: int = 1,
    offline: bool = False,
    judge_config: Optional[JudgeConfig] = None,
    provider_factory: Optional[Callable[[JudgeConfig], Any]] = None,
    rate_limiter: Optional[JudgeRateLimiter] = None,
    playability_timeout_sec: float = DEFAULT_PLAYABILITY_TIMEOUT_SEC,
    allow_judge_fallback: bool = False,
    allow_partial_overwrite: bool = False,
) -> Tuple[SuiteGradeReport, Path, Path]:
    """
    Execute the complete evaluation pipeline (optional collection -> Playability ->
    Trajectory -> TruLens GPA Judge -> Composite Scorer) and atomically write
    `summary.txt` and `grades.jsonl`.
    """
    if not math.isfinite(float(playability_timeout_sec)) or float(playability_timeout_sec) <= 0.0:
        raise ValueError(f"playability_timeout_sec must be > 0, got {playability_timeout_sec!r}")

    root = Path(artifacts_root)
    out_path = Path(output_dir)
    is_canonical_output = out_path.resolve() == EVAL_RESULTS_DIR.resolve()

    if judge_config is not None:
        cfg = judge_config
    else:
        cfg = JudgeConfig.from_env(enabled=(not offline))

    effective_offline = bool(offline or not cfg.enabled or (cfg.provider or "").strip().lower() == BACKEND_FALLBACK_HEURISTIC)

    if collect:
        selected_tasks = [get_task(tid) for tid in task_ids] if task_ids else list(TASKS)
        if is_canonical_output and not allow_partial_overwrite:
            canonical_ids = {t.task_id for t in TASKS}
            requested_ids = {t.task_id for t in selected_tasks}
            if effective_offline or requested_ids != canonical_ids:
                raise PermissionError(
                    "Refusing to overwrite canonical tracked 'eval_results/' with a partial '--tasks' subset "
                    "or '--offline' heuristic run. Pass '--output-dir <dir>' for scratch runs or "
                    "'--allow-partial-overwrite' to explicitly overwrite 'eval_results/'."
                )
        collected = collect_suite(
            tasks=selected_tasks,
            repetitions=repetitions,
            artifacts_root=root,
            run_id=run_id,
        )
        resolved_targets = [
            (r.task_id, r.rep_index, r.trace_path, r.code_path)
            for r in collected
        ]
    elif targets is not None:
        resolved_targets = [
            (validate_safe_task_id(tid), int(rep), Path(tp), Path(cp))
            for tid, rep, tp, cp in targets
        ]
    else:
        resolved_targets = discover_eval_targets(
            artifacts_root=root,
            task_ids=task_ids,
            run_id=run_id,
        )

    if not resolved_targets:
        raise FileNotFoundError(
            f"No collected evaluation artifacts found under '{root}'. "
            "Pass --collect to generate runs via Ollama or --artifacts-root <dir>."
        )

    if is_canonical_output and not allow_partial_overwrite:
        canonical_ids = {t.task_id for t in TASKS}
        evaluated_ids = {tid for tid, _, _, _ in resolved_targets}
        if effective_offline or evaluated_ids != canonical_ids:
            raise PermissionError(
                "Refusing to overwrite canonical tracked 'eval_results/' with a partial task set "
                f"({sorted(evaluated_ids)}) or '--offline' heuristic mode. Pass '--output-dir <dir>' "
                "or '--allow-partial-overwrite'."
            )

    limiter = rate_limiter
    if limiter is None and cfg.enabled:
        limiter = JudgeRateLimiter(
            min_request_interval_sec=cfg.min_request_interval_sec,
            max_calls_per_suite=cfg.max_calls_per_suite,
            stop_on_quota_exhaustion=cfg.stop_suite_on_quota_exhaustion,
            stop_on_fatal_error=cfg.stop_suite_on_fatal_error,
            enabled=(provider_factory is None and not effective_offline),
        )

    run_grades: List[RunGrade] = []
    for tid, rep_idx, trace_p, code_p in resolved_targets:
        play_rep = evaluate_candidate_playability(
            task_id=tid,
            code_path=code_p,
            rep_index=rep_idx,
            timeout_sec=playability_timeout_sec,
        )
        traj_rep = evaluate_run_trajectory(
            task_id=tid,
            trace_path=trace_p,
            rep_index=rep_idx,
            code_path=code_p,
        )
        judge_rep = evaluate_artifact_with_trulens_judge(
            task_id=tid,
            trace_path=trace_p,
            rep_index=rep_idx,
            code_path=code_p,
            config=cfg,
            provider_factory=provider_factory,
            rate_limiter=limiter,
            playability_score=play_rep.score,
            playability_failure_kind=play_rep.failure_kind,
            trajectory_score=traj_rep.score,
        )
        run_grades.append(score_run(play_rep, traj_rep, judge_rep))

    suite_report = summarize_suite_grades(run_grades, offline_requested=effective_offline)

    # C4 protection: never silently substitute heuristic fallback for live LLM judging
    if not effective_offline and not allow_judge_fallback:
        if suite_report.llm_judged_runs == 0:
            raise RuntimeError(
                f"Live semantic judge failed across all {suite_report.total_runs} run(s) "
                f"(fallback_reasons={suite_report.judge_fallback_reasons}). Refusing to write heuristic "
                "fallback scores as live grades. Fix API credentials/model or pass --offline / --allow-fallback."
            )
        if is_canonical_output and suite_report.heuristic_fallback_runs > 0:
            raise RuntimeError(
                f"Live semantic judge fell back to heuristic on {suite_report.heuristic_fallback_runs}/"
                f"{suite_report.total_runs} run(s) (reasons={suite_report.judge_fallback_reasons}). "
                "Refusing to overwrite canonical 'eval_results/' with mixed LLM/heuristic grades without --allow-fallback."
            )

    summary_path, grades_path = write_eval_results(suite_report, output_dir=out_path)
    return suite_report, summary_path, grades_path


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the full evaluation pipeline (Playability + Trajectory + TruLens GPA Judge "
            "+ Composite Scorer) and atomically write summary.txt and grades.jsonl."
        )
    )
    parser.add_argument("--artifacts-root", type=str, default=str(SCRATCH_ARTIFACTS_DIR), help="Directory containing collected task artifacts.")
    parser.add_argument("--output-dir", type=str, default=str(EVAL_RESULTS_DIR), help="Overwrite-in-place output directory (default: eval_results/).")
    parser.add_argument("--tasks", nargs="+", default=None, help="Optional subset of task IDs to evaluate (e.g., --tasks pong calculator).")
    parser.add_argument("--run-id", type=str, default=None, help="Optional suite_manifest.json run_id filter.")
    parser.add_argument("--collect", action="store_true", help="Generate fresh candidate runs via ManagerAgent/Ollama before scoring.")
    parser.add_argument("--repetitions", type=int, default=1, help="Number of repetitions per task when --collect is set.")
    parser.add_argument("--offline", "--skip-judge", dest="offline", action="store_true", help="Disable live Gemini judge calls and use provisional fallback_heuristic.")
    parser.add_argument("--allow-fallback", action="store_true", help="Allow provisional fallback_heuristic output if live Gemini judging fails or hits quota.")
    parser.add_argument("--allow-partial-overwrite", action="store_true", help="Permit overwriting canonical eval_results/ during --offline or partial --tasks runs.")
    parser.add_argument("--timeout", type=float, default=DEFAULT_PLAYABILITY_TIMEOUT_SEC, help="Per-run playability subprocess timeout in seconds.")
    parser.add_argument(
        "--judge-model",
        type=str,
        default=None,
        help="Override Gemini judge model name (default: gemini-3.5-flash-lite; fast fallback: gemini-3.1-flash-lite).",
    )
    parser.add_argument("--min-interval", type=float, default=None, help="Override min_request_interval_sec for live judge pacing.")
    parser.add_argument("--max-judge-calls", type=int, default=None, help="Override max_calls_per_suite cap (-1 = unlimited).")
    parser.add_argument("--max-rate-limit-retries", type=int, default=None, help="Override max_rate_limit_retries on HTTP 429.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        if args.repetitions < 1:
            raise ValueError(f"--repetitions must be >= 1, got {args.repetitions}")
        if not math.isfinite(args.timeout) or args.timeout <= 0.0:
            raise ValueError(f"--timeout must be > 0, got {args.timeout}")
        if args.min_interval is not None and (not math.isfinite(args.min_interval) or args.min_interval < 0.0):
            raise ValueError(f"--min-interval must be >= 0, got {args.min_interval}")
        if args.max_judge_calls is not None and args.max_judge_calls < -1:
            raise ValueError(f"--max-judge-calls must be >= -1 (-1 = unlimited), got {args.max_judge_calls}")
        if args.max_rate_limit_retries is not None and args.max_rate_limit_retries < 0:
            raise ValueError(f"--max-rate-limit-retries must be >= 0, got {args.max_rate_limit_retries}")

        base_cfg = JudgeConfig.from_env(enabled=(not args.offline))
        cfg = JudgeConfig(
            enabled=base_cfg.enabled,
            framework=base_cfg.framework,
            provider=base_cfg.provider,
            model=args.judge_model.strip() if (args.judge_model and args.judge_model.strip()) else base_cfg.model,
            base_url=base_cfg.base_url,
            api_key_env=base_cfg.api_key_env,
            temperature=base_cfg.temperature,
            timeout_sec=base_cfg.timeout_sec,
            divergence_threshold=base_cfg.divergence_threshold,
            allow_fallback_heuristic=base_cfg.allow_fallback_heuristic,
            min_request_interval_sec=args.min_interval if args.min_interval is not None else base_cfg.min_request_interval_sec,
            max_calls_per_run=base_cfg.max_calls_per_run,
            max_calls_per_suite=args.max_judge_calls if args.max_judge_calls is not None else base_cfg.max_calls_per_suite,
            max_rate_limit_retries=(
                args.max_rate_limit_retries
                if args.max_rate_limit_retries is not None
                else base_cfg.max_rate_limit_retries
            ),
            rate_limit_backoff_sec=base_cfg.rate_limit_backoff_sec,
            stop_suite_on_quota_exhaustion=base_cfg.stop_suite_on_quota_exhaustion,
            stop_suite_on_fatal_error=base_cfg.stop_suite_on_fatal_error,
            spec_max_chars=base_cfg.spec_max_chars,
            plan_max_chars=base_cfg.plan_max_chars,
            contract_max_chars=base_cfg.contract_max_chars,
            context_max_chars=base_cfg.context_max_chars,
            code_max_chars=base_cfg.code_max_chars,
        )

        report, summary_path, grades_path = run_evaluation_pipeline(
            artifacts_root=Path(args.artifacts_root),
            output_dir=Path(args.output_dir),
            task_ids=args.tasks,
            run_id=args.run_id,
            collect=args.collect,
            repetitions=args.repetitions,
            offline=args.offline,
            judge_config=cfg,
            playability_timeout_sec=args.timeout,
            allow_judge_fallback=args.allow_fallback,
            allow_partial_overwrite=args.allow_partial_overwrite,
        )
    except Exception as exc:
        print(f"[EVAL ERROR] {type(exc).__name__}: {redact_secrets(str(exc))}", file=sys.stderr)
        return 1

    print(format_summary_text(report), end="")
    print(f"Wrote atomic overwrite-in-place outputs:\n  - {summary_path}\n  - {grades_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
