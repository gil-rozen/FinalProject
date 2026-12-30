"""
Offline evaluation harness package for the Autonomous Multi-Agent Game Harness.

Uses PEP 562 lazy module attribute loading so lightweight subprocess workers
(such as `python eval/playability.py --worker`) do not eagerly import the entire
scoring, collection, and TruLens stack on package initialization.
"""

from __future__ import annotations

import importlib
from typing import Any, Dict, List, Tuple

_EXPORTS: Dict[str, Tuple[str, str]] = {
    # eval.config
    "REPO_ROOT": ("eval.config", "REPO_ROOT"),
    "EVAL_ROOT": ("eval.config", "EVAL_ROOT"),
    "LEGACY_ARCHIVE_DIR": ("eval.config", "LEGACY_ARCHIVE_DIR"),
    "TRACES_DIR": ("eval.config", "TRACES_DIR"),
    "SCRATCH_DIR": ("eval.config", "SCRATCH_DIR"),
    "SCRATCH_ARTIFACTS_DIR": ("eval.config", "SCRATCH_ARTIFACTS_DIR"),
    "VERSION_GRADES_DIR": ("eval.config", "VERSION_GRADES_DIR"),
    "EVAL_RESULTS_DIR": ("eval.config", "EVAL_RESULTS_DIR"),
    "EVAL_SUMMARY_TXT_PATH": ("eval.config", "EVAL_SUMMARY_TXT_PATH"),
    "EVAL_GRADES_JSONL_PATH": ("eval.config", "EVAL_GRADES_JSONL_PATH"),
    "STATE_TRACE_FILE": ("eval.config", "STATE_TRACE_FILE"),
    "CROSS_STAGE_WEIGHTS": ("eval.config", "CROSS_STAGE_WEIGHTS"),
    "GPA_METRIC_WEIGHTS": ("eval.config", "GPA_METRIC_WEIGHTS"),
    "JudgeConfig": ("eval.config", "JudgeConfig"),
    "DEFAULT_GEMINI_JUDGE_MODEL": ("eval.config", "DEFAULT_GEMINI_JUDGE_MODEL"),
    "FALLBACK_GEMINI_JUDGE_MODEL": ("eval.config", "FALLBACK_GEMINI_JUDGE_MODEL"),
    "DEFAULT_JUDGE_CONFIG": ("eval.config", "DEFAULT_JUDGE_CONFIG"),
    "DEFAULT_JUDGE_CODE_MAX_CHARS": ("eval.config", "DEFAULT_JUDGE_CODE_MAX_CHARS"),
    "DEFAULT_JUDGE_CONTEXT_MAX_CHARS": ("eval.config", "DEFAULT_JUDGE_CONTEXT_MAX_CHARS"),
    "task_artifact_dir": ("eval.config", "task_artifact_dir"),
    "repeat_artifact_dir": ("eval.config", "repeat_artifact_dir"),
    "atomic_write_text": ("eval.config", "atomic_write_text"),
    "redact_secrets": ("eval.config", "redact_secrets"),
    "validate_stage_weights": ("eval.config", "validate_stage_weights"),
    # eval.playability
    "FAILURE_NONE": ("eval.playability", "FAILURE_NONE"),
    "FAILURE_RUNTIME_CRASH": ("eval.playability", "FAILURE_RUNTIME_CRASH"),
    "FAILURE_ADAPTER_MISMATCH": ("eval.playability", "FAILURE_ADAPTER_MISMATCH"),
    "FAILURE_BEHAVIORAL_FAILURE": ("eval.playability", "FAILURE_BEHAVIORAL_FAILURE"),
    "PlayabilityCheck": ("eval.playability", "PlayabilityCheck"),
    "PlayabilityReport": ("eval.playability", "PlayabilityReport"),
    "TaskPlayabilitySummary": ("eval.playability", "TaskPlayabilitySummary"),
    "SuitePlayabilitySummary": ("eval.playability", "SuitePlayabilitySummary"),
    "discover_suite_targets": ("eval.playability", "discover_suite_targets"),
    "evaluate_candidate_playability": ("eval.playability", "evaluate_candidate_playability"),
    "evaluate_suite_playability": ("eval.playability", "evaluate_suite_playability"),
    "summarize_playability_reports": ("eval.playability", "summarize_playability_reports"),
    # eval.trajectory
    "CONTRACTS_AND_SANDBOX_WEIGHT": ("eval.trajectory", "CONTRACTS_AND_SANDBOX_WEIGHT"),
    "TRAJECTORY_AND_MONOTONICITY_WEIGHT": ("eval.trajectory", "TRAJECTORY_AND_MONOTONICITY_WEIGHT"),
    "RELIABILITY_AND_EFFICIENCY_WEIGHT": ("eval.trajectory", "RELIABILITY_AND_EFFICIENCY_WEIGHT"),
    "TrajectoryReport": ("eval.trajectory", "TrajectoryReport"),
    "TaskTrajectorySummary": ("eval.trajectory", "TaskTrajectorySummary"),
    "SuiteTrajectorySummary": ("eval.trajectory", "SuiteTrajectorySummary"),
    "discover_trajectory_targets": ("eval.trajectory", "discover_trajectory_targets"),
    "evaluate_trace_trajectory": ("eval.trajectory", "evaluate_trace_trajectory"),
    "evaluate_run_trajectory": ("eval.trajectory", "evaluate_run_trajectory"),
    "summarize_trajectory_reports": ("eval.trajectory", "summarize_trajectory_reports"),
    "evaluate_suite_trajectory": ("eval.trajectory", "evaluate_suite_trajectory"),
    # eval.trulens_judge
    "BACKEND_TRULENS_GOOGLE": ("eval.trulens_judge", "BACKEND_TRULENS_GOOGLE"),
    "BACKEND_TRULENS_LITELLM": ("eval.trulens_judge", "BACKEND_TRULENS_LITELLM"),
    "BACKEND_CUSTOM_PROVIDER": ("eval.trulens_judge", "BACKEND_CUSTOM_PROVIDER"),
    "BACKEND_FALLBACK_HEURISTIC": ("eval.trulens_judge", "BACKEND_FALLBACK_HEURISTIC"),
    "TRULENS_CORE_AVAILABLE": ("eval.trulens_judge", "TRULENS_CORE_AVAILABLE"),
    "TRULENS_GOOGLE_AVAILABLE": ("eval.trulens_judge", "TRULENS_GOOGLE_AVAILABLE"),
    "TRULENS_LITELLM_AVAILABLE": ("eval.trulens_judge", "TRULENS_LITELLM_AVAILABLE"),
    "trulens_availability": ("eval.trulens_judge", "trulens_availability"),
    "JudgeRateLimiter": ("eval.trulens_judge", "JudgeRateLimiter"),
    "JudgeReport": ("eval.trulens_judge", "JudgeReport"),
    "TaskJudgeSummary": ("eval.trulens_judge", "TaskJudgeSummary"),
    "SuiteJudgeSummary": ("eval.trulens_judge", "SuiteJudgeSummary"),
    "compute_cross_stage_divergence_flags": ("eval.trulens_judge", "compute_cross_stage_divergence_flags"),
    "evaluate_run_with_trulens_judge": ("eval.trulens_judge", "evaluate_run_with_trulens_judge"),
    "evaluate_artifact_with_trulens_judge": ("eval.trulens_judge", "evaluate_artifact_with_trulens_judge"),
    "summarize_judge_reports": ("eval.trulens_judge", "summarize_judge_reports"),
    "evaluate_suite_with_trulens_judge": ("eval.trulens_judge", "evaluate_suite_with_trulens_judge"),
    # eval.scorer
    "RunGrade": ("eval.scorer", "RunGrade"),
    "TaskGradeSummary": ("eval.scorer", "TaskGradeSummary"),
    "SuiteGradeReport": ("eval.scorer", "SuiteGradeReport"),
    "score_run": ("eval.scorer", "score_run"),
    "summarize_suite_grades": ("eval.scorer", "summarize_suite_grades"),
    "format_summary_text": ("eval.scorer", "format_summary_text"),
    "write_eval_results": ("eval.scorer", "write_eval_results"),
    "discover_eval_targets": ("eval.scorer", "discover_eval_targets"),
    "run_evaluation_pipeline": ("eval.scorer", "run_evaluation_pipeline"),
}

__all__: List[str] = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    module = importlib.import_module(mod_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> List[str]:
    return sorted(set(globals().keys()) | set(__all__))
