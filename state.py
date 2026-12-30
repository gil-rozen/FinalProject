from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Any
import datetime
import json
import os
# [TRACE] high-resolution timer used for elapsed_sec on every trace event
import time

# [TRACE] single active trace file inside eval/traces/_scratch/, overwritten on every run
TRACE_FILE_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "eval",
    "traces",
    "_scratch",
    "active_traces.jsonl",
)


# [TRACE] maps raw AST / sandbox error messages to short categories so the analyzer can count them
_ERROR_CATEGORY_RULES = [
    ("Generated code is empty", "empty_code"),
    ("SyntaxError", "syntax_error"),
    ("AST Parse Error", "syntax_error"),
    ("Security Violation", "forbidden_import"),
    ("Do not import", "disallowed_library"),
    ("Forbidden function 'input()'", "forbidden_input"),
    ("Undefined Method Error", "undefined_method"),
    ("Undefined Attribute Error", "undefined_attribute"),
    ("Method Signature Mismatch Error", "signature_mismatch"),
    ("Incomplete Sub-Task Error", "incomplete_method"),
    ("Incomplete Implementation Error", "incomplete_method"),
    ("Scaffold Attribute Collision Error", "scaffold_collision"),
    ("Tuple Unpack Arity Error", "tuple_unpack_arity"),
    ("Tkinter Coords", "canvas_coords_misuse"),
    ("Tkinter Canvas Movement Error", "canvas_api_misuse"),
    ("Tkinter Canvas Item Config Error", "canvas_api_misuse"),
    ("Tkinter Canvas Shape Creation Error", "canvas_api_misuse"),
    ("UI Verification Failed", "empty_ui"),
    ("Sandbox internal execution error", "sandbox_internal_error"),
    ("Traceback (most recent call last)", "runtime_exception"),
    ("Process crashed", "runtime_crash"),
]


# [TRACE] helper used by Syntax / Sandbox agents to tag failures with a category
def classify_error(message: Optional[str]) -> str:
    if not message:
        return "none"
    for needle, category in _ERROR_CATEGORY_RULES:
        if needle in message:
            return category
    return "other"


@dataclass
class AgentLog:
    timestamp: str
    agent_name: str
    message: str
    level: str = "INFO"  # INFO, SUCCESS, WARNING, ERROR

@dataclass
class HarnessState:
    user_spec: str
    game_name: str = ""
    app_archetype: str = "CANVAS_ARCADE"  # "CANVAS_ARCADE" or "WIDGET_GRID"
    shared_state_contract: str = ""
    development_plan: str = ""
    subtasks: List[Dict[str, str]] = field(default_factory=list)
    current_subtask_index: int = 0
    current_code: str = ""

    # Validation & Execution status
    syntax_valid: bool = False
    syntax_error: Optional[str] = None
    execution_success: bool = False
    runtime_error: Optional[str] = None

    iteration: int = 0
    is_complete: bool = False
    logs: List[AgentLog] = field(default_factory=list)

    # [TRACE] trace file location + per-run counters used for the run_end summary
    trace_file: str = field(default=TRACE_FILE_PATH, repr=False)
    current_stage: str = "init"            # planning / microtask / full_ast / sandbox / repair
    subtask_retries: int = 0               # total micro-task retries across all sub-tasks
    microtask_failures: int = 0            # sub-tasks committed while still failing validation
    llm_calls: int = 0                     # every HTTP attempt to the model (incl. failed attempts)
    llm_failed_attempts: int = 0           # attempts that raised a request error
    prompt_tokens: int = 0                 # Ollama prompt_eval_count (summed)
    completion_tokens: int = 0             # Ollama eval_count (summed)
    llm_duration_sec: float = 0.0          # wall-clock time spent waiting on the model
    _start_perf: float = field(default=0.0, init=False, repr=False)

    # [TRACE] overwrite the trace file at the start of each run and write the run_start event
    def __post_init__(self):
        self._start_perf = time.perf_counter()
        trace_dir = os.path.dirname(self.trace_file)
        if trace_dir:
            os.makedirs(trace_dir, exist_ok=True)
        with open(self.trace_file, "w", encoding="utf-8"):
            pass
        self.record_event("run_start", user_spec=self.user_spec)

    # [TRACE] seconds since this run started
    def elapsed(self) -> float:
        return round(time.perf_counter() - self._start_perf, 3)

    # [TRACE] generic structured event writer (one JSON object per line)
    def record_event(self, event_type: str, **fields: Any):
        record = {
            "event": event_type,
            "timestamp": datetime.datetime.now().isoformat(timespec="milliseconds"),
            "elapsed_sec": self.elapsed(),
            "stage": self.current_stage,
        }
        record.update(fields)
        try:
            with open(self.trace_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        except OSError:
            pass  # tracing must never break the harness

    # [TRACE] called by OllamaClient (via callback) for every model attempt
    def record_llm_call(self, call: Dict[str, Any]):
        self.llm_calls += 1
        if call.get("success"):
            self.prompt_tokens += int(call.get("prompt_tokens") or 0)
            self.completion_tokens += int(call.get("completion_tokens") or 0)
        else:
            self.llm_failed_attempts += 1
        self.llm_duration_sec = round(self.llm_duration_sec + float(call.get("duration_sec") or 0.0), 3)
        self.record_event("llm_call", **call)

    def add_log(self, agent_name: str, message: str, level: str = "INFO"):
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        entry = AgentLog(timestamp=ts, agent_name=agent_name, message=message, level=level)
        self.logs.append(entry)
        # [TRACE] mirror every agent log into the trace file
        self.record_event("log", agent_name=agent_name, message=message, level=level)
