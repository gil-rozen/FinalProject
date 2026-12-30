"""Configuration, paths, atomic I/O, secret redaction, and judge settings for `eval/`."""

from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
from typing import Dict, Mapping, Optional, Sequence, Tuple
import uuid

# ---------------------------------------------------------------------------
# Repository & Evaluation Paths
# ---------------------------------------------------------------------------
EVAL_ROOT: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = EVAL_ROOT.parent

LEGACY_ARCHIVE_DIR: Path = EVAL_ROOT / "legacy_archive"
TRACES_DIR: Path = EVAL_ROOT / "traces"
SCRATCH_DIR: Path = TRACES_DIR / "_scratch"
SCRATCH_ARTIFACTS_DIR: Path = SCRATCH_DIR / "artifacts"
VERSION_GRADES_DIR: Path = EVAL_ROOT / "version_grades"
VERSION_INDEX_PATH: Path = VERSION_GRADES_DIR / "index.json"

# Tracked overwrite-in-place final evaluation outputs (no version/timestamp suffixes)
EVAL_RESULTS_DIR: Path = REPO_ROOT / "eval_results"
EVAL_SUMMARY_TXT_PATH: Path = EVAL_RESULTS_DIR / "summary.txt"
EVAL_GRADES_JSONL_PATH: Path = EVAL_RESULTS_DIR / "grades.jsonl"

# Matches `state.TRACE_FILE_PATH` (active per-run trace inside ignored scratch dir).
STATE_TRACE_FILE: Path = SCRATCH_DIR / "active_traces.jsonl"

_SAFE_TASK_ID_RX = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


def validate_safe_task_id(task_id: str) -> str:
    """Reject empty task IDs or path-traversal segments (`..`, `/`, `\\`)."""
    if not isinstance(task_id, str) or not _SAFE_TASK_ID_RX.fullmatch(task_id):
        raise ValueError(f"Unsafe or invalid task_id: {task_id!r}")
    return task_id


def ensure_path_within_root(target_path: Path, root_path: Path, label: str = "artifact path") -> Path:
    """Resolve `target_path` and verify it remains contained inside `root_path`."""
    resolved_root = Path(root_path).resolve()
    resolved_target = Path(target_path).resolve()
    try:
        resolved_target.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(
            f"{label} '{resolved_target}' escapes allowed root '{resolved_root}'."
        ) from exc
    return resolved_target


def task_artifact_dir(task_id: str, artifacts_root: Optional[Path] = None) -> Path:
    """Return `eval/traces/_scratch/artifacts/<task_id>/` (or custom root)."""
    validate_safe_task_id(task_id)
    base = Path(artifacts_root) if artifacts_root is not None else SCRATCH_ARTIFACTS_DIR
    return base / task_id


def repeat_artifact_dir(
    task_id: str,
    rep_index: int,
    artifacts_root: Optional[Path] = None,
) -> Path:
    """Return `eval/traces/_scratch/artifacts/<task_id>/rep_<idx>/` (or custom root)."""
    if isinstance(rep_index, bool) or not isinstance(rep_index, int) or rep_index < 0:
        raise ValueError(f"rep_index must be a non-negative integer, got {rep_index!r}")
    return task_artifact_dir(task_id, artifacts_root=artifacts_root) / f"rep_{rep_index}"


def atomic_write_text(dest: Path | str, content: str, encoding: str = "utf-8") -> Path:
    """
    Atomically write `content` to `dest` via a sibling temporary file + `os.replace`
    so crashes or interrupts never leave truncated or desynchronized output files.
    """
    target = Path(dest)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        with tmp_path.open("w", encoding=encoding, newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    return target


# ---------------------------------------------------------------------------
# Run & Trace Settings
# ---------------------------------------------------------------------------
DEFAULT_REPETITIONS: int = 1
TRACE_SCHEMA_VERSION: str = "v2_planning_agent"

# ---------------------------------------------------------------------------
# Cross-Stage & Semantic Judge Weights
# ---------------------------------------------------------------------------
SCORE_SCALE_MAX: float = 100.0
CROSS_STAGE_WEIGHTS: Dict[str, float] = {
    "playability": 0.35,
    "trajectory": 0.35,
    "semantic_judge": 0.30,
}
GPA_METRIC_WEIGHTS: Dict[str, float] = {
    "plan_quality": 1.0 / 3.0,
    "plan_adherence": 1.0 / 3.0,
    "spec_alignment": 1.0 / 3.0,
}
# Legacy placeholder breakdown kept for backwards compatibility with Phase 1 checks
SCORE_WEIGHTS: Dict[str, float] = {
    "static_ast_validity": 15.0,
    "sandbox_execution_stability": 20.0,
    "spec_functional_alignment": 35.0,
    "ui_interaction_quality": 15.0,
    "efficiency_and_reliability": 15.0,
}


def validate_stage_weights(
    weights: Mapping[str, float],
    expected_keys: Sequence[str] = ("playability", "trajectory", "semantic_judge"),
) -> Dict[str, float]:
    """Validate that normalized stage weights are finite, non-negative, and sum to 1.0."""
    if not isinstance(weights, Mapping):
        raise ValueError(f"stage_weights must be a mapping, got {type(weights).__name__}")
    missing = [k for k in expected_keys if k not in weights]
    extra = [k for k in weights if k not in expected_keys]
    if missing or extra:
        raise ValueError(f"stage_weights keys mismatch (missing={missing}, unexpected={extra})")

    normalized: Dict[str, float] = {}
    for key in expected_keys:
        raw = weights[key]
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"stage_weights[{key!r}] must be numeric, got {raw!r}")
        val = float(raw)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"stage_weights[{key!r}] must be finite and >= 0.0, got {val!r}")
        normalized[key] = val

    total = sum(normalized.values())
    if abs(total - 1.0) > 1e-4:
        raise ValueError(
            f"stage_weights must sum to 1.0 on a 0..1 scale, got sum={total:.6f} ({normalized})"
        )
    return normalized


# ---------------------------------------------------------------------------
# Independent External LLM Judge Config & Secret Redaction
# Default: "gemini-3.5-flash-lite" (overridable via EVAL_JUDGE_MODEL or
# --judge-model; fast fallback: "gemini-3.1-flash-lite").
# ---------------------------------------------------------------------------
DEFAULT_GEMINI_JUDGE_MODEL: str = "gemini-3.5-flash-lite"
FALLBACK_GEMINI_JUDGE_MODEL: str = "gemini-3.1-flash-lite"
DEFAULT_JUDGE_SPEC_MAX_CHARS: int = 3000
DEFAULT_JUDGE_PLAN_MAX_CHARS: int = 2500
DEFAULT_JUDGE_CONTRACT_MAX_CHARS: int = 2000
DEFAULT_JUDGE_CONTEXT_MAX_CHARS: int = 2000
DEFAULT_JUDGE_CODE_MAX_CHARS: int = 25000
JUDGE_API_KEY_ENV_VARS: Tuple[str, ...] = (
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "EVAL_JUDGE_API_KEY",
)

_GOOGLE_KEY_RX = re.compile(r"\bAIza[0-9A-Za-z\-_]{16,}\b")
_KV_SECRET_RX = re.compile(
    r"(?i)(\b(?:api[_-]?key|key|token|secret|password|authorization)\b\s*[=:]\s*)(['\"]?)([^\s&'\",;]+)\2"
)
_BEARER_RX = re.compile(r"(?i)(\bBearer\s+)[A-Za-z0-9\-._~+/]+=*")
_SECRET_ENV_NAME_RX = re.compile(r"(?i)(?:API_KEY|SECRET|TOKEN|PASSWORD|CREDENTIAL|PRIVATE_KEY|AUTH)")


def redact_secrets(text: Optional[str]) -> Optional[str]:
    """Scrub API keys, bearer tokens, and current secret env values from error/log strings."""
    if text is None or not isinstance(text, str) or not text:
        return text
    out = text
    for env_name, env_val in os.environ.items():
        if (env_name in JUDGE_API_KEY_ENV_VARS or _SECRET_ENV_NAME_RX.search(env_name)) and env_val:
            trimmed = env_val.strip()
            if len(trimmed) >= 8 and trimmed in out:
                out = out.replace(trimmed, "[REDACTED_ENV_SECRET]")
    out = _GOOGLE_KEY_RX.sub("[REDACTED_GOOGLE_KEY]", out)
    out = _BEARER_RX.sub(r"\1[REDACTED_TOKEN]", out)
    out = _KV_SECRET_RX.sub(r"\1\2[REDACTED]\2", out)
    return out


def _env_str(name: str, default: str) -> str:
    raw = os.environ.get(name)
    if raw is None:
        return default
    stripped = raw.strip()
    return stripped if stripped else default


def _env_float(name: str, default: float, min_value: Optional[float] = None) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid float in environment variable {name}={raw!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"Non-finite float in environment variable {name}={raw!r}")
    if min_value is not None and val < min_value:
        raise ValueError(f"Environment variable {name}={val} must be >= {min_value}")
    return val


def _env_int(name: str, default: int, min_value: Optional[int] = None) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid integer in environment variable {name}={raw!r}") from exc
    if min_value is not None and val < min_value:
        raise ValueError(f"Environment variable {name}={val} must be >= {min_value}")
    return val


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    lowered = raw.strip().lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean in environment variable {name}={raw!r}")


@dataclass(frozen=True)
class JudgeConfig:
    enabled: bool = False
    framework: str = "trulens"
    provider: str = "google"  # "google" | "litellm" | "fallback_heuristic"
    model: str = DEFAULT_GEMINI_JUDGE_MODEL
    base_url: str = ""
    api_key_env: str = "GEMINI_API_KEY"
    temperature: float = 0.0
    timeout_sec: float = 45.0
    divergence_threshold: float = 30.0
    allow_fallback_heuristic: bool = True
    # Free-tier RPM/RPD pacing & call-cap guards (~4.5s ~= <=13 RPM safe for 15 RPM free tier)
    min_request_interval_sec: float = 4.5
    max_calls_per_run: int = 1
    max_calls_per_suite: int = 50  # -1 = unlimited, 0 = zero live calls allowed
    max_rate_limit_retries: int = 0  # 0 = immediate fallback_heuristic on 429/quota
    rate_limit_backoff_sec: float = 5.0
    stop_suite_on_quota_exhaustion: bool = True
    stop_suite_on_fatal_error: bool = True
    # Prompt payload sizing caps (chars)
    spec_max_chars: int = DEFAULT_JUDGE_SPEC_MAX_CHARS
    plan_max_chars: int = DEFAULT_JUDGE_PLAN_MAX_CHARS
    contract_max_chars: int = DEFAULT_JUDGE_CONTRACT_MAX_CHARS
    context_max_chars: int = DEFAULT_JUDGE_CONTEXT_MAX_CHARS
    code_max_chars: int = DEFAULT_JUDGE_CODE_MAX_CHARS

    @classmethod
    def from_env(cls, enabled: bool = True) -> "JudgeConfig":
        raw_base_url = os.environ.get("EVAL_JUDGE_BASE_URL")
        return cls(
            enabled=enabled,
            provider=_env_str("EVAL_JUDGE_PROVIDER", "google").lower(),
            model=_env_str("EVAL_JUDGE_MODEL", DEFAULT_GEMINI_JUDGE_MODEL),
            base_url=raw_base_url.strip() if raw_base_url is not None else "",
            api_key_env=_env_str("EVAL_JUDGE_API_KEY_ENV", "GEMINI_API_KEY"),
            temperature=_env_float("EVAL_JUDGE_TEMPERATURE", 0.0, min_value=0.0),
            timeout_sec=_env_float("EVAL_JUDGE_TIMEOUT_SEC", 45.0, min_value=0.01),
            divergence_threshold=_env_float("EVAL_JUDGE_DIVERGENCE_THRESHOLD", 30.0, min_value=0.0),
            min_request_interval_sec=_env_float("EVAL_JUDGE_MIN_INTERVAL_SEC", 4.5, min_value=0.0),
            max_calls_per_run=_env_int("EVAL_JUDGE_MAX_CALLS_PER_RUN", 1, min_value=0),
            max_calls_per_suite=_env_int("EVAL_JUDGE_MAX_CALLS_PER_SUITE", 50, min_value=-1),
            max_rate_limit_retries=_env_int("EVAL_JUDGE_MAX_RATE_LIMIT_RETRIES", 0, min_value=0),
            rate_limit_backoff_sec=_env_float("EVAL_JUDGE_RATE_LIMIT_BACKOFF_SEC", 5.0, min_value=0.0),
            stop_suite_on_quota_exhaustion=_env_bool("EVAL_JUDGE_STOP_ON_QUOTA", True),
            stop_suite_on_fatal_error=_env_bool("EVAL_JUDGE_STOP_ON_FATAL", True),
            spec_max_chars=_env_int("EVAL_JUDGE_SPEC_MAX_CHARS", DEFAULT_JUDGE_SPEC_MAX_CHARS, min_value=256),
            plan_max_chars=_env_int("EVAL_JUDGE_PLAN_MAX_CHARS", DEFAULT_JUDGE_PLAN_MAX_CHARS, min_value=256),
            contract_max_chars=_env_int("EVAL_JUDGE_CONTRACT_MAX_CHARS", DEFAULT_JUDGE_CONTRACT_MAX_CHARS, min_value=256),
            context_max_chars=_env_int("EVAL_JUDGE_CONTEXT_MAX_CHARS", DEFAULT_JUDGE_CONTEXT_MAX_CHARS, min_value=256),
            code_max_chars=_env_int("EVAL_JUDGE_CODE_MAX_CHARS", DEFAULT_JUDGE_CODE_MAX_CHARS, min_value=512),
        )


DEFAULT_JUDGE_CONFIG = JudgeConfig()
