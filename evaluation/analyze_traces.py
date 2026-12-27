"""
Standalone Benchmark & Trace Analyzer for the Autonomous Multi-Agent Game Harness.

Usage:
    python evaluation/analyze_traces.py
    python evaluation/analyze_traces.py --reset-baseline
    python evaluation/analyze_traces.py --reinit-baseline

Behavior:
    1. Runs the 5 fixed benchmark tasks sequentially through ManagerAgent (headless).
    2. Captures each task's isolated trace slice from `traces.jsonl`, refreshes per-task
       code & trace artifacts under `benchmark_artifacts/<task_id>/`, and evaluates
       granular functional, UI/state, and edge-case completeness (0% - 100%) in an
       isolated Tkinter test subprocess.
    3. On the FIRST run (or when `--reset-baseline` / `--reinit-baseline` is passed),
       saves the metrics to `baseline.json` as the 1.000x reference baseline.
    4. On all SUBSEQUENT runs, compares current performance against `baseline.json`
       (where Baseline = 1.000x) per task and overall.
    5. Writes human-readable and machine-readable results to `analysis_results.txt`
       and `analysis_results.json`.
"""

import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from typing import Any, Dict, List, Optional

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(EVAL_DIR)
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from config import OLLAMA_MODEL
from llm_client import OllamaClient
from agents.manager_agent import ManagerAgent
from state import TRACE_FILE_PATH
from tools.sandbox import CANVAS_SIZE_SHIM, SandboxRunner

BASELINE_FILE_PATH = os.path.join(EVAL_DIR, "baseline.json")
BASELINE_ARCHIVE_PATH = os.path.join(EVAL_DIR, "baseline_prev.json")
RESULTS_TXT_PATH = os.path.join(EVAL_DIR, "analysis_results.txt")
RESULTS_JSON_PATH = os.path.join(EVAL_DIR, "analysis_results.json")
ARTIFACTS_DIR = os.path.join(EVAL_DIR, "benchmark_artifacts")

# Fixed 5-task benchmark suite (prompts are natural user requests; task evaluators below are task-specific)
BENCHMARK_TASKS: List[Dict[str, str]] = [
    {
        "id": "pong",
        "name": "Pong (2 Players)",
        "prompt": "Create a playable Pong game with score tracking for 2 players",
    },
    {
        "id": "calculator",
        "name": "Calculator",
        "prompt": "Create a working desktop Calculator application",
    },
    {
        "id": "hangman",
        "name": "Hangman",
        "prompt": "Create a playable Hangman word guessing game",
    },
    {
        "id": "simon",
        "name": "Simon (Without Noise)",
        "prompt": "Create a playable Simon memory game without sound or noise",
    },
    {
        "id": "breakout",
        "name": "Breakout",
        "prompt": "Create a playable Breakout brick-breaker game with score tracking",
    },
]

TASK_CHECK_NAMES: Dict[str, List[str]] = {
    "pong": [
        "syntax_and_boot",
        "entities_rendered",
        "player1_controls",
        "player2_controls",
        "ball_movement_and_bounce",
        "paddle_deflection",
        "two_player_scoring_and_reset",
        "no_runtime_errors_on_loop",
    ],
    "calculator": [
        "syntax_and_boot",
        "keypad_layout",
        "digit_entry_display",
        "addition_and_subtraction",
        "multiplication_and_division",
        "chained_or_clear_state",
        "edge_cases_and_zero_division",
    ],
    "hangman": [
        "syntax_and_boot",
        "masked_word_and_controls",
        "correct_guess_reveals_letter",
        "wrong_guess_tracks_penalty",
        "duplicate_guess_no_double_penalty",
        "invalid_input_handled",
        "win_condition",
        "loss_and_reset",
    ],
    "simon": [
        "syntax_boot_and_silent",
        "four_color_pads",
        "sequence_generation",
        "visual_playback_and_turn_gating",
        "correct_input_advances_round",
        "wrong_input_triggers_gameover",
        "reset_functionality",
    ],
    "breakout": [
        "syntax_and_boot",
        "paddle_ball_and_bricks_rendered",
        "paddle_controls",
        "ball_movement_and_wall_bounce",
        "brick_collision_and_scoring",
        "bottom_out_and_reset",
        "no_runtime_errors_on_loop",
    ],
}

EVAL_SUBPROCESS_TIMEOUT = 15.0


# ---------------------------------------------------------------------------
# Trace File Parser (Isolated Per-Run Slicing)
# ---------------------------------------------------------------------------

def clear_trace_file(trace_path: str) -> None:
    """Clears `traces.jsonl` before starting a task so stale events cannot leak across tasks."""
    try:
        with open(trace_path, "w", encoding="utf-8"):
            pass
    except OSError:
        pass


def extract_latest_trace_lines(trace_path: str) -> List[str]:
    """
    Reads raw JSONL lines from `trace_path` and slices from the last `run_start`
    event onward so saved per-task traces never mix events across tasks or runs.
    """
    raw_entries: List[tuple] = []
    if os.path.exists(trace_path):
        with open(trace_path, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                raw_entries.append((ev, line))

    if not raw_entries:
        return []

    last_start_idx = 0
    for idx, (ev, _) in enumerate(raw_entries):
        if ev.get("event") == "run_start":
            last_start_idx = idx
    return [line for _, line in raw_entries[last_start_idx:]]


def save_task_artifacts(
    task_id: str,
    code: str,
    trace_path: str,
    artifacts_dir: str = ARTIFACTS_DIR,
) -> Dict[str, str]:
    """
    Overwrites and refreshes the latest generated code (`candidate_game.py`) and
    isolated trace log (`traces.jsonl`) under `benchmark_artifacts/<task_id>/`.
    Clears/marks files when code or traces are absent so stale artifacts never linger.
    """
    task_dir = os.path.join(artifacts_dir, task_id)
    os.makedirs(task_dir, exist_ok=True)

    code_path = os.path.join(task_dir, "candidate_game.py")
    if code and code.strip():
        code_content = code if code.endswith("\n") else code + "\n"
    else:
        code_content = f"# No candidate code produced for task '{task_id}' in the latest run.\n"
    with open(code_path, "w", encoding="utf-8") as f:
        f.write(code_content)

    trace_dest_path = os.path.join(task_dir, "traces.jsonl")
    latest_lines = extract_latest_trace_lines(trace_path)
    with open(trace_dest_path, "w", encoding="utf-8") as f:
        if latest_lines:
            f.write("\n".join(latest_lines) + "\n")

    return {
        "task_dir": task_dir,
        "code_path": code_path,
        "trace_path": trace_dest_path,
    }


def parse_trace_file(trace_path: str) -> Dict[str, Any]:
    """
    Reads `traces.jsonl` for the just-completed run and extracts structured metrics.
    If multiple runs were appended to the same file, slices from the last `run_start`
    event onward so events from earlier tasks are never mixed in.
    """
    all_events: List[Dict[str, Any]] = []
    if os.path.exists(trace_path):
        with open(trace_path, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    all_events.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

    # Isolate the latest run slice if traces.jsonl contains appended runs
    last_start_idx = 0
    for idx, ev in enumerate(all_events):
        if ev.get("event") == "run_start":
            last_start_idx = idx
    events = all_events[last_start_idx:] if all_events else []

    run_end: Dict[str, Any] = {}
    plan_event: Dict[str, Any] = {}
    llm_events: List[Dict[str, Any]] = []
    verifications: List[Dict[str, Any]] = []
    subtask_results: List[Dict[str, Any]] = []

    for ev in events:
        etype = ev.get("event")
        if etype == "run_end":
            run_end = ev
        elif etype == "plan":
            plan_event = ev
        elif etype == "llm_call":
            llm_events.append(ev)
        elif etype == "verification":
            verifications.append(ev)
        elif etype == "subtask_result":
            subtask_results.append(ev)

    token_limit_hits = sum(1 for c in llm_events if c.get("hit_token_limit"))
    error_counts: Counter = Counter()
    for v in verifications:
        if not v.get("passed"):
            cat = v.get("error_category", "other")
            if cat and cat != "none":
                error_counts[cat] += 1

    stage_llm_seconds: Counter = Counter()
    stage_tokens: Counter = Counter()
    for c in llm_events:
        st = c.get("stage", "unknown")
        stage_llm_seconds[st] += float(c.get("duration_sec") or 0.0)
        stage_tokens[st] += int(c.get("prompt_tokens") or 0) + int(c.get("completion_tokens") or 0)

    return {
        "event_count": len(events),
        "model": run_end.get("model", OLLAMA_MODEL),
        "game_name": run_end.get("game_name", plan_event.get("game_name", "")),
        "app_archetype": run_end.get("app_archetype", plan_event.get("app_archetype", "")),
        "is_complete": bool(run_end.get("is_complete", False)),
        "syntax_valid": bool(run_end.get("syntax_valid", False)),
        "execution_success": bool(run_end.get("execution_success", False)),
        "first_shot_success": bool(run_end.get("first_shot_success", False)),
        "subtask_count": int(run_end.get("subtask_count", len(subtask_results))),
        "subtask_methods": plan_event.get("subtask_methods", []),
        "subtask_retries": int(run_end.get("subtask_retries", 0)),
        "microtask_failures": int(run_end.get("microtask_failures", 0)),
        "repair_iterations": int(run_end.get("repair_iterations", 0)),
        "total_retries_and_repairs": int(run_end.get("subtask_retries", 0)) + int(run_end.get("repair_iterations", 0)),
        "llm_calls": int(run_end.get("llm_calls", len(llm_events))),
        "llm_failed_attempts": int(run_end.get("llm_failed_attempts", 0)),
        "prompt_tokens": int(run_end.get("prompt_tokens", 0)),
        "completion_tokens": int(run_end.get("completion_tokens", 0)),
        "total_tokens": int(run_end.get("total_tokens", 0)),
        "token_limit_hits": token_limit_hits,
        "llm_duration_sec": round(float(run_end.get("llm_duration_sec", 0.0)), 3),
        "duration_sec": round(float(run_end.get("duration_sec", 0.0)), 3),
        "failure_stage": run_end.get("failure_stage", "unknown"),
        "final_error_category": run_end.get("final_error_category", "unknown"),
        "final_code_lines": int(run_end.get("final_code_lines", 0)),
        "error_categories": dict(error_counts),
        "stage_llm_seconds": {k: round(v, 3) for k, v in stage_llm_seconds.items()},
        "stage_tokens": dict(stage_tokens),
    }


# ---------------------------------------------------------------------------
# Subprocess Task-Specific Functional Evaluator
# ---------------------------------------------------------------------------

_EVALUATOR_HARNESS_SCRIPT = CANVAS_SIZE_SHIM + r'''
import ast
import inspect
import json
import math
import os
import re
import sys
import time
import traceback
import tkinter as tk
from tkinter import ttk, messagebox

# Prevent modal dialogs, system bells, or blocking mainloops during automated grading
messagebox.showinfo = lambda *a, **kw: "ok"
messagebox.showwarning = lambda *a, **kw: "ok"
messagebox.showerror = lambda *a, **kw: "ok"
messagebox.askyesno = lambda *a, **kw: True
messagebox.askokcancel = lambda *a, **kw: True
messagebox.askretrycancel = lambda *a, **kw: False
tk.Misc.bell = lambda self, *a, **kw: None
tk.Misc.mainloop = lambda self, *a, **kw: None

_CALLBACK_ERRORS = []
_FAST_TIMERS = False
_SCHEDULED_AFTER_CALLS = []
_orig_after = tk.Misc.after


def _capture_callback_exception(self, exc, val, tb):
    _CALLBACK_ERRORS.append(f"{exc.__name__}: {val}")


tk.Tk.report_callback_exception = _capture_callback_exception


def _patched_after(self, ms, func=None, *args):
    if func is not None:
        fname = getattr(func, "__name__", str(func))
        _SCHEDULED_AFTER_CALLS.append((ms, fname))
        if _FAST_TIMERS and isinstance(ms, (int, float)) and ms > 25 and fname != "game_loop":
            ms = 5
    return _orig_after(self, ms, func, *args)


tk.Misc.after = _patched_after


class _KeyEvent:
    def __init__(self, keysym):
        self.keysym = keysym
        self.char = keysym if len(keysym) == 1 else ""


def _pump(root, cycles=4):
    for _ in range(cycles):
        try:
            root.update_idletasks()
            root.update()
        except Exception:
            break


def _pump_timers(root, rounds=6, delay=0.012):
    """Pumps Tkinter event loop with short sleeps so accelerated after() timers fire."""
    for _ in range(rounds):
        time.sleep(delay)
        try:
            root.update_idletasks()
            root.update()
        except Exception:
            break


def _collect_widgets(widget):
    buttons, canvases, labels, entries = [], [], [], []
    try:
        children = widget.winfo_children()
    except Exception:
        return buttons, canvases, labels, entries
    for ch in children:
        if isinstance(ch, (tk.Button, ttk.Button)):
            buttons.append(ch)
        elif isinstance(ch, tk.Canvas):
            canvases.append(ch)
        elif isinstance(ch, (tk.Entry, ttk.Entry)):
            entries.append(ch)
        elif isinstance(ch, (tk.Label, ttk.Label)):
            labels.append(ch)
        b, c, l, e = _collect_widgets(ch)
        buttons.extend(b)
        canvases.extend(c)
        labels.extend(l)
        entries.extend(e)
    return buttons, canvases, labels, entries


def _all_ui_text(app, root):
    parts = []
    if hasattr(app, "display_var"):
        try:
            parts.append(str(app.display_var.get()))
        except Exception:
            pass
    _, canvases, labels, entries = _collect_widgets(root)
    for e in entries:
        try:
            parts.append(str(e.get()))
        except Exception:
            pass
    for l in labels:
        try:
            parts.append(str(l.cget("text")))
        except Exception:
            pass
    for c in canvases:
        try:
            for item in c.find_all():
                if c.type(item) == "text":
                    parts.append(str(c.itemcget(item, "text")))
        except Exception:
            pass
    return "\n".join(p for p in parts if p is not None)


def _canvas_dims(canvas):
    w, h = 600.0, 400.0
    if canvas is None:
        return w, h
    try:
        cw = float(canvas.cget("width"))
        if cw > 1:
            w = cw
    except Exception:
        pass
    try:
        ch = float(canvas.cget("height"))
        if ch > 1:
            h = ch
    except Exception:
        pass
    return w, h


def _boot_candidate(code_path):
    with open(code_path, "r", encoding="utf-8") as f:
        src = f.read()
    if not src.strip():
        return None, None, src, "Generated code is empty."
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return None, None, src, f"SyntaxError at line {e.lineno}: {e.msg}"

    try:
        import candidate_game
    except Exception as e:
        return None, None, src, f"Import error: {type(e).__name__}: {e}"

    classes = [
        obj for _, obj in inspect.getmembers(candidate_game, inspect.isclass)
        if obj.__module__ == "candidate_game"
    ]
    if not classes:
        return None, None, src, "No game class defined in module."

    # Preserve class declaration order from AST
    cls_names = [n.name for n in tree.body if isinstance(n, ast.ClassDef)]
    cls_map = {c.__name__: c for c in classes}
    game_cls = cls_map.get(cls_names[0], classes[0]) if cls_names else classes[0]

    root = tk.Tk()
    try:
        root.attributes("-alpha", 0.0)
    except Exception:
        pass
    root.geometry("600x450")

    try:
        sig = inspect.signature(game_cls.__init__)
        params = [
            p for p in sig.parameters.values()
            if p.name != "self" and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
        app = game_cls(root) if params else game_cls()
    except Exception as e:
        return None, None, src, f"Init error: {type(e).__name__}: {e}"

    if hasattr(app, "root") and isinstance(app.root, tk.Misc):
        root = app.root
    _pump(root, 4)
    return app, root, src, None


def _canvas_shapes(canvas):
    shapes = []
    if canvas is None:
        return shapes
    cw, ch = _canvas_dims(canvas)
    for cid in canvas.find_all():
        itype = canvas.type(cid)
        if itype in ("text", "line", "image", "window"):
            continue
        coords = list(canvas.coords(cid))
        if len(coords) >= 4:
            x1, y1, x2, y2 = coords[0], coords[1], coords[2], coords[3]
            w = abs(x2 - x1)
            h = abs(y2 - y1)
            if w >= cw - 50 and h >= ch - 50:
                continue  # background rect
            shapes.append({
                "id": int(cid),
                "type": itype,
                "coords": [x1, y1, x2, y2],
                "w": w,
                "h": h,
                "cx": (x1 + x2) / 2.0,
                "cy": (y1 + y2) / 2.0,
            })
    return shapes


def _send_key_and_step(app, root, canvas, keysym, steps=3):
    if hasattr(app, "pressed_keys") and isinstance(app.pressed_keys, set):
        app.pressed_keys.add(keysym)
    try:
        if hasattr(app, "on_key_press"):
            app.on_key_press(_KeyEvent(keysym))
        elif hasattr(app, "handle_key"):
            app.handle_key(keysym)
    except Exception:
        pass
    for tgt in ([root] + ([canvas] if canvas else [])):
        try:
            tgt.event_generate(f"<KeyPress-{keysym}>", when="tail")
        except Exception:
            pass
    _pump(root, 1)
    for _ in range(steps):
        if hasattr(app, "update_game"):
            try:
                app.update_game()
            except Exception:
                break
    _pump(root, 1)
    if hasattr(app, "pressed_keys") and isinstance(app.pressed_keys, set):
        app.pressed_keys.discard(keysym)
    for tgt in ([root] + ([canvas] if canvas else [])):
        try:
            tgt.event_generate(f"<KeyRelease-{keysym}>", when="tail")
        except Exception:
            pass


def _make_skipped(names, reason):
    return [{"name": n, "passed": False, "detail": reason} for n in names]


# ---- 1. PONG EVALUATOR (8 checks) ----
def eval_pong(code_path):
    remaining_names = [
        "entities_rendered",
        "player1_controls",
        "player2_controls",
        "ball_movement_and_bounce",
        "paddle_deflection",
        "two_player_scoring_and_reset",
        "no_runtime_errors_on_loop",
    ]
    checks = []
    app, root, src, err = _boot_candidate(code_path)
    if err:
        return [{"name": "syntax_and_boot", "passed": False, "detail": err}] + _make_skipped(remaining_names, "Skipped (failed boot)")

    _, canvases, _, _ = _collect_widgets(root)
    canvas = getattr(app, "canvas", canvases[0] if canvases else None)
    cw, ch = _canvas_dims(canvas)
    shapes = _canvas_shapes(canvas) if canvas else []
    boot_ok = canvas is not None and len(shapes) >= 3
    checks.append({
        "name": "syntax_and_boot",
        "passed": boot_ok,
        "detail": f"Booted with {len(shapes)} canvas shapes ({int(cw)}x{int(ch)})",
    })
    if not boot_ok:
        return checks + _make_skipped(remaining_names, "Missing canvas or insufficient shapes")

    def _locate_pong_entities():
        sh = _canvas_shapes(canvas)
        left_c = [s for s in sh if s["cx"] < cw * 0.4 and s["h"] >= 20 and s["w"] >= 2]
        right_c = [s for s in sh if s["cx"] > cw * 0.6 and s["h"] >= 20 and s["w"] >= 2]
        p1 = min(left_c, key=lambda s: s["cx"]) if left_c else None
        p2 = max(right_c, key=lambda s: s["cx"]) if right_c else None
        pids = {x["id"] for x in (p1, p2) if x is not None}
        ball_c = [s for s in sh if s["id"] not in pids and 4 <= s["w"] <= 60 and 4 <= s["h"] <= 60]
        ovals = [s for s in ball_c if s["type"] == "oval"]
        ball = ovals[0] if ovals else (ball_c[0] if ball_c else None)
        return (
            p1["id"] if p1 else None,
            p2["id"] if p2 else None,
            ball["id"] if ball else None,
        )

    p1_id, p2_id, ball_id = _locate_pong_entities()
    entities_ok = p1_id is not None and p2_id is not None and ball_id is not None
    checks.append({
        "name": "entities_rendered",
        "passed": entities_ok,
        "detail": f"left_paddle={p1_id}, right_paddle={p2_id}, ball={ball_id}",
    })

    def _test_paddle_controls_and_clamp(paddle_id, up_keys, down_keys):
        if paddle_id is None:
            return False, "Paddle not found"
        moved_up = False
        moved_down = False
        clamped_top = False
        clamped_bottom = False

        # Find working up/down keys and verify movement
        active_up = up_keys[0]
        for ks in up_keys:
            cur = list(canvas.coords(paddle_id))
            _send_key_and_step(app, root, canvas, ks, steps=2)
            nxt = list(canvas.coords(paddle_id))
            if len(cur) >= 4 and len(nxt) >= 4 and nxt[1] < cur[1] - 0.5:
                moved_up = True
                active_up = ks
                break

        active_down = down_keys[0]
        for ks in down_keys:
            cur = list(canvas.coords(paddle_id))
            _send_key_and_step(app, root, canvas, ks, steps=2)
            nxt = list(canvas.coords(paddle_id))
            if len(cur) >= 4 and len(nxt) >= 4 and nxt[1] > cur[1] + 0.5:
                moved_down = True
                active_down = ks
                break

        if not moved_up:
            # Retry up after moving down (in case paddle started at top edge)
            for ks in up_keys:
                cur = list(canvas.coords(paddle_id))
                _send_key_and_step(app, root, canvas, ks, steps=2)
                nxt = list(canvas.coords(paddle_id))
                if len(cur) >= 4 and len(nxt) >= 4 and nxt[1] < cur[1] - 0.5:
                    moved_up = True
                    active_up = ks
                    break

        # Drive paddle to top edge to verify clamping
        if moved_up:
            stale = 0
            for _ in range(55):
                if getattr(app, "game_over", False):
                    app.game_over = False
                cur = list(canvas.coords(paddle_id))
                _send_key_and_step(app, root, canvas, active_up, steps=1)
                nxt = list(canvas.coords(paddle_id))
                if len(nxt) < 4:
                    break
                if nxt[1] < -5:
                    break
                if abs(nxt[1] - cur[1]) < 0.05:
                    stale += 1
                    if stale >= 3:
                        break
                else:
                    stale = 0
            top_c = list(canvas.coords(paddle_id))
            clamped_top = len(top_c) >= 4 and top_c[1] >= -5.0

        # Drive paddle to bottom edge to verify clamping
        if moved_down:
            stale = 0
            for _ in range(75):
                if getattr(app, "game_over", False):
                    app.game_over = False
                cur = list(canvas.coords(paddle_id))
                _send_key_and_step(app, root, canvas, active_down, steps=1)
                nxt = list(canvas.coords(paddle_id))
                if len(nxt) < 4:
                    break
                if nxt[3] > ch + 5:
                    break
                if abs(nxt[3] - cur[3]) < 0.05:
                    stale += 1
                    if stale >= 3:
                        break
                else:
                    stale = 0
            bot_c = list(canvas.coords(paddle_id))
            clamped_bottom = len(bot_c) >= 4 and bot_c[3] <= ch + 5.0

        ok = bool(moved_up and moved_down and clamped_top and clamped_bottom)
        return ok, f"up={moved_up}, down={moved_down}, clamp_top={clamped_top}, clamp_bot={clamped_bottom}"

    # Check 3: Player 1 controls + clamp
    try:
        p1_ok, p1_det = _test_paddle_controls_and_clamp(p1_id, ("w", "W"), ("s", "S"))
    except Exception as e:
        p1_ok, p1_det = False, f"Exception: {e}"
    checks.append({"name": "player1_controls", "passed": p1_ok, "detail": p1_det})

    # Check 4: Player 2 controls + clamp
    try:
        p2_ok, p2_det = _test_paddle_controls_and_clamp(p2_id, ("Up",), ("Down",))
    except Exception as e:
        p2_ok, p2_det = False, f"Exception: {e}"
    checks.append({"name": "player2_controls", "passed": p2_ok, "detail": p2_det})

    # Helper to reset cleanly between physics checks
    def _safe_reset():
        if hasattr(app, "reset_game"):
            try:
                app.reset_game()
                _pump(root, 2)
            except Exception:
                pass
        return _locate_pong_entities()

    # Check 5: Ball movement & top/bottom wall bounce
    ball_moved = False
    ball_bounced = False
    bounce_det = ""
    try:
        p1_id, p2_id, ball_id = _safe_reset()
        if ball_id is not None and hasattr(app, "update_game"):
            c0 = list(canvas.coords(ball_id))
            bw = max(8.0, c0[2] - c0[0]) if len(c0) >= 4 else 14.0
            bh = max(8.0, c0[3] - c0[1]) if len(c0) >= 4 else 14.0
            positions = [(c0[0], c0[1])]
            dy_signs = set()
            for _ in range(160):
                if ball_id not in canvas.find_all():
                    break
                prev = list(canvas.coords(ball_id))
                app.update_game()
                if ball_id not in canvas.find_all():
                    break
                cur = list(canvas.coords(ball_id))
                if len(cur) < 4:
                    break
                positions.append((cur[0], cur[1]))
                dy = cur[1] - prev[1]
                if abs(dy) > 0.01:
                    dy_signs.add(1 if dy > 0 else -1)
                if cur[0] < cw * 0.2 or cur[2] > cw * 0.8:
                    canvas.coords(ball_id, cw / 2.0 - bw / 2.0, cur[1], cw / 2.0 + bw / 2.0, cur[1] + bh)
            distinct_pos = {(round(x, 1), round(y, 1)) for x, y in positions}
            ball_moved = len(distinct_pos) >= 4
            ball_bounced = len(dy_signs) >= 2
            bounce_det = f"moved={ball_moved} ({len(distinct_pos)} pos), vertical_bounce={ball_bounced}"
        else:
            bounce_det = "Missing ball or update_game"
    except Exception as e:
        bounce_det = f"Exception: {e}"
    checks.append({"name": "ball_movement_and_bounce", "passed": bool(ball_moved and ball_bounced), "detail": bounce_det})

    # Check 6: Paddle deflection (horizontal dx reverses upon paddle collision)
    deflect_ok = False
    deflect_det = ""
    try:
        p1_id, p2_id, ball_id = _safe_reset()
        if p1_id is not None and p2_id is not None and ball_id is not None and hasattr(app, "update_game"):
            # Measure initial dx direction
            dx_init = 0.0
            for _ in range(5):
                b0 = list(canvas.coords(ball_id))
                app.update_game()
                b1 = list(canvas.coords(ball_id))
                if len(b0) >= 4 and len(b1) >= 4 and abs(b1[0] - b0[0]) > 0.05:
                    dx_init = b1[0] - b0[0]
                    break

            if abs(dx_init) > 0.05:
                bc = list(canvas.coords(ball_id))
                bw = max(8.0, bc[2] - bc[0])
                bh = max(8.0, bc[3] - bc[1])
                target_pid = p2_id if dx_init > 0 else p1_id
                pc = list(canvas.coords(target_pid))
                pcy = (pc[1] + pc[3]) / 2.0

                # Try placing ball overlapping or just touching the incoming side of the target paddle
                offsets = (
                    [(pc[0] - bw + 2, pcy - bh / 2.0), (pc[0] - bw / 2.0, pcy - bh / 2.0)]
                    if dx_init > 0
                    else [(pc[2] - 2, pcy - bh / 2.0), (pc[2] - bw / 2.0, pcy - bh / 2.0)]
                )
                for bx, by in offsets:
                    canvas.coords(ball_id, bx, by, bx + bw, by + bh)
                    for _ in range(6):
                        prev_b = list(canvas.coords(ball_id))
                        app.update_game()
                        if ball_id not in canvas.find_all():
                            break
                        cur_b = list(canvas.coords(ball_id))
                        if len(prev_b) >= 4 and len(cur_b) >= 4:
                            step_dx = cur_b[0] - prev_b[0]
                            if (dx_init > 0 and step_dx < -0.05) or (dx_init < 0 and step_dx > 0.05):
                                deflect_ok = True
                                break
                    if deflect_ok:
                        break
                deflect_det = f"dx_init={dx_init:.1f}, reversed={deflect_ok}"
            else:
                deflect_det = "Ball has zero horizontal velocity"
        else:
            deflect_det = "Missing paddles/ball or update_game"
    except Exception as e:
        deflect_det = f"Exception: {e}"
    checks.append({"name": "paddle_deflection", "passed": deflect_ok, "detail": deflect_det})

    # Check 7: Two-player scoring, clean relaunch (no score-spam), and reset
    score_reset_ok = False
    score_det = ""
    try:
        p1_id, p2_id, ball_id = _safe_reset()

        def _score_snapshot():
            attrs = tuple(
                getattr(app, k, None)
                for k in ("score1", "score2", "p1_score", "p2_score", "left_score", "right_score", "player1_score", "player2_score", "score")
            )
            return (attrs, _all_ui_text(app, root))

        def _test_side_score(edge_x_positions):
            nonlocal ball_id
            snap0 = _score_snapshot()
            scored = False
            no_spam_and_relaunched = False
            bc = list(canvas.coords(ball_id)) if (ball_id and ball_id in canvas.find_all()) else [290, 190, 304, 204]
            bw = max(8.0, bc[2] - bc[0]) if len(bc) >= 4 else 14.0
            bh = max(8.0, bc[3] - bc[1]) if len(bc) >= 4 else 14.0
            for tx in edge_x_positions:
                if ball_id in canvas.find_all():
                    canvas.coords(ball_id, tx, ch / 2.0 - bh / 2.0, tx + bw, ch / 2.0 + bh / 2.0)
                for _ in range(5):
                    app.update_game()
                    _pump(root, 1)
                    if _score_snapshot() != snap0:
                        scored = True
                        break
                if scored:
                    break

            if scored:
                # Step 4 more frames to confirm ball relaunched inside bounds and score does not spam every frame
                snap_after_score = _score_snapshot()
                spam_changes = 0
                for _ in range(4):
                    if getattr(app, "game_over", False):
                        break
                    app.update_game()
                    _pump(root, 1)
                    if _score_snapshot() != snap_after_score:
                        spam_changes += 1
                        snap_after_score = _score_snapshot()
                _, _, cur_ball = _locate_pong_entities()
                if cur_ball is not None:
                    ball_id = cur_ball
                in_bounds = False
                if ball_id is not None and ball_id in canvas.find_all():
                    c_post = list(canvas.coords(ball_id))
                    if len(c_post) >= 4:
                        cx = (c_post[0] + c_post[2]) / 2.0
                        in_bounds = 15.0 <= cx <= cw - 15.0
                no_spam_and_relaunched = (spam_changes == 0) and (in_bounds or bool(getattr(app, "game_over", False)))
            return scored, no_spam_and_relaunched

        if ball_id is not None and hasattr(app, "update_game"):
            right_scored, right_clean = _test_side_score((cw + 6, cw - 1, cw + 20))
            p1_id, p2_id, ball_id = _safe_reset()
            left_scored, left_clean = _test_side_score((-22, 1, -35))
            reset_ok = False
            if hasattr(app, "reset_game"):
                app.reset_game()
                _pump(root, 2)
                reset_ok = not bool(getattr(app, "game_over", False))
            score_reset_ok = bool(right_scored and left_scored and right_clean and left_clean and reset_ok)
            score_det = f"right={right_scored}(clean={right_clean}), left={left_scored}(clean={left_clean}), reset={reset_ok}"
        else:
            score_det = "Missing ball or update_game"
    except Exception as e:
        score_det = f"Exception: {e}"
    checks.append({"name": "two_player_scoring_and_reset", "passed": score_reset_ok, "detail": score_det})

    # Check 8: No runtime errors across varied game loop frames
    loop_ok = False
    loop_det = ""
    try:
        _CALLBACK_ERRORS.clear()
        p1_id, p2_id, ball_id = _safe_reset()
        if hasattr(app, "update_game"):
            for i in range(40):
                if i % 10 == 0:
                    _send_key_and_step(app, root, canvas, "w", steps=1)
                elif i % 10 == 3:
                    _send_key_and_step(app, root, canvas, "Down", steps=1)
                elif i % 10 == 6:
                    _send_key_and_step(app, root, canvas, "s", steps=1)
                elif i % 10 == 8:
                    _send_key_and_step(app, root, canvas, "Up", steps=1)
                app.update_game()
            _pump(root, 2)
            loop_ok = len(_CALLBACK_ERRORS) == 0
            loop_det = "40 frames + key inputs with 0 errors" if loop_ok else f"Callback errors: {_CALLBACK_ERRORS[:2]}"
        else:
            loop_det = "Missing update_game"
    except Exception as e:
        loop_det = f"Crash in loop: {type(e).__name__}: {e}"
    checks.append({"name": "no_runtime_errors_on_loop", "passed": loop_ok, "detail": loop_det})
    return checks


# ---- 2. CALCULATOR EVALUATOR (7 checks) ----
def eval_calculator(code_path):
    remaining_names = [
        "keypad_layout",
        "digit_entry_display",
        "addition_and_subtraction",
        "multiplication_and_division",
        "chained_or_clear_state",
        "edge_cases_and_zero_division",
    ]
    checks = []
    app, root, src, err = _boot_candidate(code_path)
    if err:
        return [{"name": "syntax_and_boot", "passed": False, "detail": err}] + _make_skipped(remaining_names, "Skipped (failed boot)")

    def _build_btn_map():
        btns, _, _, _ = _collect_widgets(root)
        bmap = {}
        for b in btns:
            try:
                lbl = str(b.cget("text")).strip()
                if lbl and lbl not in bmap:
                    bmap[lbl] = b
            except Exception:
                pass
        return btns, bmap

    buttons, btn_map = _build_btn_map()
    _, _, labels, entries = _collect_widgets(root)
    has_display = hasattr(app, "display_var") or len(labels) > 0 or len(entries) > 0
    boot_ok = len(buttons) >= 12 and has_display
    checks.append({
        "name": "syntax_and_boot",
        "passed": boot_ok,
        "detail": f"Booted with {len(buttons)} buttons, display={has_display}",
    })

    def _find_btn(candidates):
        for c in candidates:
            if c in btn_map:
                return btn_map[c]
        upper_c = [c.upper() for c in candidates]
        for lbl, b in btn_map.items():
            if lbl.upper() in upper_c:
                return b
        return None

    digits_present = all(_find_btn([str(d)]) is not None for d in range(10))
    add_btn = _find_btn(["+"])
    sub_btn = _find_btn(["-", "−"])
    mul_btn = _find_btn(["*", "×", "x", "X"])
    div_btn = _find_btn(["/", "÷"])
    eq_btn = _find_btn(["=", "Enter", "EVAL"])
    clr_btn = _find_btn(["C", "AC", "CE", "CLR", "Clear"])
    dec_btn = _find_btn(["."])

    layout_ok = bool(digits_present and add_btn and sub_btn and mul_btn and div_btn and eq_btn and clr_btn)
    checks.append({
        "name": "keypad_layout",
        "passed": layout_ok,
        "detail": f"digits={digits_present}, ops={all([add_btn, sub_btn, mul_btn, div_btn])}, eq={eq_btn is not None}, clear={clr_btn is not None}, dot={dec_btn is not None}",
    })

    def _press_token(tok):
        alias_groups = {
            "*": ["*", "×", "x", "X"],
            "/": ["/", "÷"],
            "-": ["-", "−"],
            "=": ["=", "Enter", "EVAL"],
            "C": ["C", "AC", "CE", "CLR", "Clear"],
        }
        b = _find_btn(alias_groups.get(tok, [tok]))
        if b is not None:
            b.invoke()
        elif hasattr(app, "on_button_click"):
            app.on_button_click(tok)
        _pump(root, 2)

    def _read_calc_display():
        if hasattr(app, "display_var"):
            try:
                v = str(app.display_var.get()).strip()
                if v != "":
                    return v
            except Exception:
                pass
        _, _, lbls, ents = _collect_widgets(root)
        for e in ents:
            try:
                v = str(e.get()).strip()
                if v != "":
                    return v
            except Exception:
                pass
        for l in lbls:
            try:
                v = str(l.cget("text")).strip()
                if v != "":
                    return v
            except Exception:
                pass
        return ""

    def _hard_reset():
        nonlocal buttons, btn_map
        cb = _find_btn(["C", "AC", "CE", "CLR", "Clear"])
        if cb is not None:
            try:
                cb.invoke()
                _pump(root, 2)
            except Exception:
                pass
        txt = _read_calc_display()
        if txt not in ("", "0", "0.0") and hasattr(app, "reset_game"):
            try:
                app.reset_game()
                _pump(root, 2)
                buttons, btn_map = _build_btn_map()
            except Exception:
                pass

    def _matches_number(text, target):
        if not text:
            return False
        nums = re.findall(r"-?\d+(?:\.\d+)?", text)
        if not nums:
            return False
        try:
            return abs(float(nums[-1]) - float(target)) < 1e-4
        except ValueError:
            return False

    # Check 3: Multi-digit & optional decimal entry
    digit_ok = False
    digit_det = ""
    try:
        _hard_reset()
        _press_token("4")
        _press_token("2")
        disp_int = _read_calc_display()
        int_ok = "42" in disp_int
        dec_ok = True
        disp_dec = "N/A"
        if _find_btn(["."]) is not None:
            _hard_reset()
            for t in ("3", ".", "5"):
                _press_token(t)
            disp_dec = _read_calc_display()
            dec_ok = "3.5" in disp_dec
        digit_ok = bool(int_ok and dec_ok)
        digit_det = f"42=>{disp_int!r}, 3.5=>{disp_dec!r}"
    except Exception as e:
        digit_det = f"Exception: {e}"
    checks.append({"name": "digit_entry_display", "passed": digit_ok, "detail": digit_det})

    # Check 4: Addition, subtraction, and negative/signed result
    add_sub_ok = False
    detail_as = ""
    try:
        _hard_reset()
        for t in ("7", "+", "5", "="):
            _press_token(t)
        d_add = _read_calc_display()

        _hard_reset()
        for t in ("9", "-", "4", "="):
            _press_token(t)
        d_sub = _read_calc_display()

        _hard_reset()
        for t in ("3", "-", "8", "="):
            _press_token(t)
        d_neg = _read_calc_display()

        add_sub_ok = _matches_number(d_add, 12) and _matches_number(d_sub, 5) and _matches_number(d_neg, -5)
        detail_as = f"7+5=>{d_add!r}, 9-4=>{d_sub!r}, 3-8=>{d_neg!r}"
    except Exception as e:
        detail_as = f"Exception: {e}"
    checks.append({"name": "addition_and_subtraction", "passed": add_sub_ok, "detail": detail_as})

    # Check 5: Multiplication and division (including fractional result)
    mul_div_ok = False
    detail_md = ""
    try:
        _hard_reset()
        for t in ("6", "*", "7", "="):
            _press_token(t)
        d_mul = _read_calc_display()

        _hard_reset()
        for t in ("8", "/", "2", "="):
            _press_token(t)
        d_div = _read_calc_display()

        _hard_reset()
        for t in ("5", "/", "2", "="):
            _press_token(t)
        d_frac = _read_calc_display()

        mul_div_ok = _matches_number(d_mul, 42) and _matches_number(d_div, 4) and _matches_number(d_frac, 2.5)
        detail_md = f"6*7=>{d_mul!r}, 8/2=>{d_div!r}, 5/2=>{d_frac!r}"
    except Exception as e:
        detail_md = f"Exception: {e}"
    checks.append({"name": "multiplication_and_division", "passed": mul_div_ok, "detail": detail_md})

    # Check 6: Clear/reset clears display and internal state cleanly so subsequent calculations are unaffected
    clear_state_ok = False
    detail_cs = ""
    try:
        _hard_reset()
        for t in ("8", "+", "5", "="):
            _press_token(t)
        _press_token("C")
        after_c1 = _read_calc_display()
        cleared_1 = "13" not in after_c1
        for t in ("4", "+", "1", "="):
            _press_token(t)
        d_after1 = _read_calc_display()

        # Also test clearing mid-expression
        _press_token("9")
        _press_token("+")
        _press_token("9")
        _press_token("C")
        for t in ("3", "*", "3", "="):
            _press_token(t)
        d_after2 = _read_calc_display()

        clear_state_ok = bool(cleared_1 and _matches_number(d_after1, 5) and _matches_number(d_after2, 9))
        detail_cs = f"post_clear1={after_c1!r}, 4+1=>{d_after1!r}, mid_clear_3*3=>{d_after2!r}"
    except Exception as e:
        detail_cs = f"Exception: {e}"
    checks.append({"name": "chained_or_clear_state", "passed": clear_state_ok, "detail": detail_cs})

    # Check 7: Division by zero, repeated operators, invalid input, and recovery
    edge_ok = False
    detail_edge = ""
    try:
        _CALLBACK_ERRORS.clear()
        _hard_reset()
        for t in ("5", "/", "0", "="):
            _press_token(t)
        _hard_reset()
        for t in ("+", "+", "="):
            _press_token(t)
        _hard_reset()
        for t in ("5", "+", "*", "2", "="):
            _press_token(t)
        if hasattr(app, "on_button_click"):
            try:
                app.on_button_click("")
                _pump(root, 1)
            except Exception as exc:
                _CALLBACK_ERRORS.append(f"empty_click:{exc}")

        _hard_reset()
        for t in ("2", "+", "6", "="):
            _press_token(t)
        d_rec = _read_calc_display()
        recovered = _matches_number(d_rec, 8)
        no_cb_err = len(_CALLBACK_ERRORS) == 0
        edge_ok = bool(recovered and no_cb_err)
        detail_edge = f"recovered_2+6=>{d_rec!r}, cb_errors={len(_CALLBACK_ERRORS)}"
    except Exception as e:
        detail_edge = f"Crash on edge case: {e}"
    checks.append({"name": "edge_cases_and_zero_division", "passed": edge_ok, "detail": detail_edge})
    return checks


# ---- 3. HANGMAN EVALUATOR (8 checks) ----
def eval_hangman(code_path):
    remaining_names = [
        "masked_word_and_controls",
        "correct_guess_reveals_letter",
        "wrong_guess_tracks_penalty",
        "duplicate_guess_no_double_penalty",
        "invalid_input_handled",
        "win_condition",
        "loss_and_reset",
    ]
    checks = []
    app, root, src, err = _boot_candidate(code_path)
    if err:
        return [{"name": "syntax_and_boot", "passed": False, "detail": err}] + _make_skipped(remaining_names, "Skipped (failed boot)")

    def _find_secret_word():
        ignore_vals = {"CANVAS_ARCADE", "WIDGET_GRID", "NORMAL", "DISABLED", "CENTER", "WHITE", "BLACK", "FLAT", "SUNKEN"}
        preferred_keys = ("word", "secret", "target", "answer", "puzzle", "solution", "chosen")
        candidates = []
        for k, v in app.__dict__.items():
            if isinstance(v, str):
                s = v.strip()
                if 2 <= len(s) <= 20 and s.isalpha() and s.upper() not in ignore_vals:
                    prio = 0 if any(pk in k.lower() for pk in preferred_keys) else 1
                    candidates.append((prio, k, s))
            elif isinstance(v, list) and 2 <= len(v) <= 20 and all(isinstance(ch, str) and len(ch) == 1 and ch.isalpha() for ch in v):
                s = "".join(v)
                prio = 0 if any(pk in k.lower() for pk in preferred_keys) else 1
                candidates.append((prio, k, s))
        candidates.sort(key=lambda x: x[0])
        return candidates[0][2] if candidates else None

    buttons, canvases, _, entries = _collect_widgets(root)
    secret = _find_secret_word()
    has_controls = len(buttons) > 0 or len(canvases) > 0 or len(entries) > 0
    boot_ok = bool(has_controls and secret)
    checks.append({
        "name": "syntax_and_boot",
        "passed": boot_ok,
        "detail": f"controls={has_controls} (btns={len(buttons)}, cv={len(canvases)}), secret_selected={bool(secret)}",
    })

    def _guess_letter(ch):
        btns, _, _, ent_list = _collect_widgets(root)
        for b in btns:
            try:
                txt = str(b.cget("text")).strip().upper()
                if txt == ch.upper():
                    b.invoke()
                    _pump(root, 2)
                    return
            except Exception:
                pass
        if ent_list:
            try:
                ent_list[0].delete(0, tk.END)
                ent_list[0].insert(0, ch.upper())
                for b in btns:
                    if str(b.cget("text")).strip().lower() in ("guess", "submit", "try", "ok", "enter"):
                        b.invoke()
                        _pump(root, 2)
                        return
            except Exception:
                pass
        if hasattr(app, "on_button_click"):
            try:
                app.on_button_click(ch.upper())
                _pump(root, 2)
                return
            except Exception:
                pass
        if hasattr(app, "handle_key"):
            try:
                app.handle_key(ch.lower())
                _pump(root, 2)
                return
            except Exception:
                pass
        try:
            root.event_generate(f"<KeyPress-{ch.lower()}>", when="tail")
            _pump(root, 2)
        except Exception:
            pass

    def _penalty_counters():
        num_attrs = {
            k: v for k, v in app.__dict__.items()
            if isinstance(v, int) and not isinstance(v, bool)
        }
        _, cv_list, _, _ = _collect_widgets(root)
        cv_items = sum(len(c.find_all()) for c in cv_list)
        return num_attrs, cv_items

    ui_init = _all_ui_text(app, root)
    has_mask = ("_" in ui_init) or ("-" in ui_init)
    letter_btns = [b for b in buttons if len(str(b.cget("text")).strip()) == 1 and str(b.cget("text")).strip().isalpha()]
    controls_ready = len(letter_btns) >= 10 or len(entries) > 0 or hasattr(app, "handle_key") or hasattr(app, "on_button_click")
    checks.append({
        "name": "masked_word_and_controls",
        "passed": bool(secret and has_mask and controls_ready),
        "detail": f"mask_visible={has_mask}, letter_buttons={len(letter_btns)}, controls_ready={controls_ready}",
    })

    if not secret:
        return checks + _make_skipped(remaining_names[1:], "No secret word attribute detected")

    # Check 3: Correct guess reveals letter across all matching positions
    correct_ok = False
    secret_u = secret.upper()
    # Prefer a letter occurring multiple times if present, to test multi-position reveal
    unrevealed = [ch for ch in secret_u if ch not in ui_init.upper()] or list(secret_u)
    freq = {ch: secret_u.count(ch) for ch in set(unrevealed)}
    first_good = max(freq.keys(), key=lambda c: freq[c])
    expected_occ = secret_u.count(first_good)
    underscores_before = ui_init.count("_")
    correct_det = ""
    try:
        _guess_letter(first_good)
        ui_after_good = _all_ui_text(app, root)
        underscores_after = ui_after_good.count("_")
        if underscores_before >= len(secret_u):
            revealed_slots = underscores_before - underscores_after
            correct_ok = revealed_slots >= expected_occ and (first_good in ui_after_good.upper())
            correct_det = f"Guessed {first_good!r} (expected {expected_occ} slots, revealed {revealed_slots})"
        else:
            correct_ok = (underscores_after < underscores_before) or (first_good in ui_after_good.upper())
            correct_det = f"Guessed {first_good!r}, underscores {underscores_before}->{underscores_after}"
    except Exception as e:
        correct_det = f"Exception: {e}"
    checks.append({"name": "correct_guess_reveals_letter", "passed": correct_ok, "detail": correct_det})

    # Check 4: Wrong guess tracks penalty
    wrong_ok = False
    secret_set = set(secret_u)
    wrong_pool = [c for c in "ZXQJKVBPYGFWMUCLDRHSNIOATE" if c not in secret_set]
    wrong_letter = wrong_pool[0] if wrong_pool else None
    wrong_det = ""
    if wrong_letter:
        c0, cv0 = _penalty_counters()
        ui0 = _all_ui_text(app, root)
        u0 = ui0.count("_")
        try:
            _guess_letter(wrong_letter)
            c1, cv1 = _penalty_counters()
            ui1 = _all_ui_text(app, root)
            u1 = ui1.count("_")
            penalty_changed = (c1 != c0) or (cv1 != cv0) or (ui1 != ui0)
            wrong_ok = bool(penalty_changed and u1 == u0)
            wrong_det = f"Guessed wrong {wrong_letter!r}: counters_changed={c1 != c0}, canvas_changed={cv1 != cv0}, ui_changed={ui1 != ui0}"
        except Exception as e:
            wrong_det = f"Exception: {e}"
    checks.append({"name": "wrong_guess_tracks_penalty", "passed": wrong_ok, "detail": wrong_det})

    # Check 5: Duplicate guess causes no double penalty
    dup_ok = False
    dup_det = ""
    if wrong_letter:
        try:
            _CALLBACK_ERRORS.clear()
            c_before_dup, cv_before_dup = _penalty_counters()
            _guess_letter(wrong_letter)
            _guess_letter(first_good)
            c_after_dup, cv_after_dup = _penalty_counters()
            no_double_pen = (c_after_dup == c_before_dup) and (cv_after_dup == cv_before_dup)
            dup_ok = bool(no_double_pen and len(_CALLBACK_ERRORS) == 0)
            dup_det = f"Repeated {wrong_letter!r}/{first_good!r}: counters_unchanged={c_after_dup == c_before_dup}, canvas_unchanged={cv_after_dup == cv_before_dup}"
        except Exception as e:
            dup_det = f"Exception: {e}"
    checks.append({"name": "duplicate_guess_no_double_penalty", "passed": dup_ok, "detail": dup_det})

    # Check 6: Invalid input handled without crashing
    invalid_ok = False
    invalid_det = ""
    try:
        _CALLBACK_ERRORS.clear()
        c_inv0, _ = _penalty_counters()
        for bad_val in ("", "1", "@", "AB"):
            if hasattr(app, "on_button_click"):
                try:
                    app.on_button_click(bad_val)
                except Exception as exc:
                    _CALLBACK_ERRORS.append(f"on_button_click({bad_val!r}):{exc}")
            elif hasattr(app, "handle_key"):
                try:
                    app.handle_key(bad_val)
                except Exception as exc:
                    _CALLBACK_ERRORS.append(f"handle_key({bad_val!r}):{exc}")
            _pump(root, 1)
        c_inv1, _ = _penalty_counters()
        invalid_ok = len(_CALLBACK_ERRORS) == 0
        invalid_det = f"cb_errors={len(_CALLBACK_ERRORS)}, counters_stable={c_inv0 == c_inv1}"
    except Exception as e:
        invalid_det = f"Crash on invalid input: {e}"
    checks.append({"name": "invalid_input_handled", "passed": invalid_ok, "detail": invalid_det})

    # Check 7: Win condition
    win_ok = False
    win_det = ""
    try:
        for ch in sorted(secret_set):
            _guess_letter(ch)
        ui_win = _all_ui_text(app, root).upper()
        win_ok = (
            bool(getattr(app, "game_over", False))
            or ("_" not in ui_win and secret_u in re.sub(r"\s+", "", ui_win))
            or any(w in ui_win for w in ("WIN", "WON", "CONGRAT", "CORRECT", "SOLVED", "VICTORY"))
        )
        win_det = f"game_over={getattr(app, 'game_over', False)}, underscores_left={ui_win.count('_')}"
    except Exception as e:
        win_det = f"Exception: {e}"
    checks.append({"name": "win_condition", "passed": win_ok, "detail": win_det})

    # Check 8: Loss condition + reset
    loss_reset_ok = False
    loss_det = ""
    try:
        if hasattr(app, "reset_game"):
            app.reset_game()
            _pump(root, 2)
        secret2 = (_find_secret_word() or secret).upper()
        wrong_pool2 = [c for c in "ZXQJKVBPYGFWMUCLDRHSNIOATE" if c not in set(secret2)]
        for wc in wrong_pool2[:14]:
            _guess_letter(wc)
            if getattr(app, "game_over", False):
                break
        ui_loss = _all_ui_text(app, root).upper()
        lost_detected = (
            bool(getattr(app, "game_over", False))
            or any(w in ui_loss for w in ("GAME OVER", "LOSE", "LOST", "OUT OF", "FAILED", "HANGED"))
            or (secret2 in re.sub(r"\s+", "", ui_loss))
        )
        reset_worked = False
        if hasattr(app, "reset_game"):
            app.reset_game()
            _pump(root, 2)
            ui_reset = _all_ui_text(app, root)
            reset_worked = (not bool(getattr(app, "game_over", True))) and (("_" in ui_reset) or ("-" in ui_reset))
        loss_reset_ok = bool(lost_detected and reset_worked)
        loss_det = f"lost_detected={lost_detected}, reset_worked={reset_worked}"
    except Exception as e:
        loss_det = f"Exception: {e}"
    checks.append({"name": "loss_and_reset", "passed": loss_reset_ok, "detail": loss_det})
    return checks


# ---- 4. SIMON (WITHOUT NOISE) EVALUATOR (7 checks) ----
def eval_simon(code_path):
    global _FAST_TIMERS
    _FAST_TIMERS = True
    _SCHEDULED_AFTER_CALLS.clear()
    _CALLBACK_ERRORS.clear()

    remaining_names = [
        "four_color_pads",
        "sequence_generation",
        "visual_playback_and_turn_gating",
        "correct_input_advances_round",
        "wrong_input_triggers_gameover",
        "reset_functionality",
    ]
    checks = []
    app, root, src, err = _boot_candidate(code_path)
    if err:
        return [{"name": "syntax_boot_and_silent", "passed": False, "detail": err}] + _make_skipped(remaining_names, "Skipped (failed boot)")

    # Check 1: AST silent check (zero audio imports, zero sound/bell calls, zero '\a' bell chars)
    tree = ast.parse(src)
    sound_mods = {"winsound", "playsound", "simpleaudio", "pyaudio", "sounddevice", "pygame", "ossaudiodev"}
    sound_findings = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] in sound_mods:
                    sound_findings.append(f"import {a.name}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in sound_mods:
                sound_findings.append(f"from {node.module}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr in ("bell", "Beep", "PlaySound"):
                sound_findings.append(f".{node.func.attr}()")
            elif isinstance(node.func, ast.Name) and node.func.id in ("bell", "Beep", "PlaySound"):
                sound_findings.append(f"{node.func.id}()")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and "\a" in node.value:
            sound_findings.append("ascii_bell(\\a)")

    checks.append({
        "name": "syntax_boot_and_silent",
        "passed": len(sound_findings) == 0,
        "detail": "Clean boot, zero audio/bell usage" if not sound_findings else f"Found sound usage: {sound_findings}",
    })

    _pump_timers(root, rounds=6, delay=0.012)
    buttons, canvases, _, _ = _collect_widgets(root)
    color_names = ("red", "green", "blue", "yellow")

    pad_buttons = []
    start_btn = None
    reset_btn = None
    for b in buttons:
        try:
            txt = str(b.cget("text")).strip().lower()
            bg = str(b.cget("bg")).strip().lower()
            if any(k in txt for k in ("start", "play", "begin", "new")):
                start_btn = b
                continue
            if any(k in txt for k in ("reset", "restart", "quit")):
                reset_btn = b
                continue
            if any(c in txt or c in bg for c in color_names) or len(buttons) >= 4:
                pad_buttons.append(b)
        except Exception:
            pass

    canvas = getattr(app, "canvas", canvases[0] if canvases else None)
    canvas_pads = _canvas_shapes(canvas) if canvas else []
    distinct_btn_colors = {
        (str(b.cget("text")).strip().lower(), str(b.cget("bg")).strip().lower())
        for b in pad_buttons
    }
    distinct_cv_colors = set()
    if canvas:
        for p in canvas_pads:
            try:
                distinct_cv_colors.add(str(canvas.itemcget(p["id"], "fill")).strip().lower())
            except Exception:
                pass
    pads_ok = (len(pad_buttons) >= 4 and len(distinct_btn_colors) >= 4) or (len(canvas_pads) >= 4 and len(distinct_cv_colors) >= 4)
    checks.append({
        "name": "four_color_pads",
        "passed": pads_ok,
        "detail": f"color_buttons={len(pad_buttons)} (distinct={len(distinct_btn_colors)}), canvas_pads={len(canvas_pads)} (distinct_fills={len(distinct_cv_colors)})",
    })

    def _find_sequence_attr():
        preferred = ("sequence", "pattern", "simon", "target_seq", "game_seq", "colors_seq", "moves", "order")
        best = None
        for k, v in app.__dict__.items():
            if isinstance(v, list):
                if v and isinstance(v[0], tk.Widget):
                    continue
                if k.lower() in ("buttons", "pads", "colors", "color_list", "available_colors", "user_sequence", "player_sequence", "player_input", "user_input") and len(v) == 4:
                    continue
                if any(p in k.lower() for p in ("user", "player", "input", "guess")):
                    continue
                if any(p in k.lower() for p in preferred):
                    return k
                if 1 <= len(v) <= 3 and best is None:
                    best = k
        return best

    seq_attr = _find_sequence_attr()
    if (not seq_attr or len(getattr(app, seq_attr, [])) == 0) and start_btn is not None:
        try:
            start_btn.invoke()
            _pump_timers(root, rounds=8, delay=0.012)
            seq_attr = _find_sequence_attr()
        except Exception:
            pass
    if not seq_attr or len(getattr(app, seq_attr, [])) == 0:
        for mname in ("start_game", "next_round", "add_to_sequence", "new_round", "generate_sequence", "play_sequence"):
            if hasattr(app, mname) and callable(getattr(app, mname)):
                try:
                    getattr(app, mname)()
                    _pump_timers(root, rounds=8, delay=0.012)
                    seq_attr = _find_sequence_attr()
                    if seq_attr and len(getattr(app, seq_attr, [])) > 0:
                        break
                except Exception:
                    pass

    seq_val = list(getattr(app, seq_attr, [])) if seq_attr else []
    checks.append({
        "name": "sequence_generation",
        "passed": len(seq_val) >= 1,
        "detail": f"seq_attr={seq_attr!r}, initial_len={len(seq_val)}",
    })

    # Check 4: Visual playback & turn gating without freezing UI loop
    playback_ok = False
    playback_det = ""
    try:
        non_loop_timers = [t for t in _SCHEDULED_AFTER_CALLS if t[1] != "game_loop"]
        has_visual_mechanism = (
            len(non_loop_timers) > 0
            or ("after(" in src and ("config(" in src or "itemconfig(" in src or "display_var" in src))
            or ("display_var" in src and len(seq_val) >= 1)
        )
        # Pump timers and ensure UI is not frozen and playback lock does not stay deadlocked
        _pump_timers(root, rounds=8, delay=0.012)
        locked_flags = []
        for fk, fv in app.__dict__.items():
            if isinstance(fv, bool):
                fl = fk.lower()
                if any(w in fl for w in ("showing", "playing_seq", "animating", "locked")) and fv is True:
                    locked_flags.append(fk)
                elif any(w in fl for w in ("accepting", "can_click", "user_turn", "player_turn", "input_enabled")) and fv is False:
                    locked_flags.append(fk)
        ui_responsive = len(_CALLBACK_ERRORS) == 0
        playback_ok = bool(has_visual_mechanism and ui_responsive and len(locked_flags) == 0)
        playback_det = f"timers_scheduled={len(non_loop_timers)}, stuck_locks={locked_flags}, cb_errors={len(_CALLBACK_ERRORS)}"
    except Exception as e:
        playback_det = f"Exception: {e}"
    checks.append({"name": "visual_playback_and_turn_gating", "passed": playback_ok, "detail": playback_det})

    def _trigger_simon_choice(item):
        # Allow input if guarded by a playback flag that still lingered
        for fk, fv in list(app.__dict__.items()):
            if isinstance(fv, bool):
                fl = fk.lower()
                if any(w in fl for w in ("showing", "playing_seq", "animating", "locked", "waiting")) and fv is True:
                    setattr(app, fk, False)
                elif any(w in fl for w in ("accepting", "can_click", "user_turn", "player_turn", "input_enabled")) and fv is False:
                    setattr(app, fk, True)

        if pad_buttons:
            if isinstance(item, int) and 0 <= item < len(pad_buttons):
                pad_buttons[item].invoke()
                _pump_timers(root, rounds=5, delay=0.01)
                return
            s_item = str(item).strip().lower()
            for b in pad_buttons:
                txt = str(b.cget("text")).strip().lower()
                bg = str(b.cget("bg")).strip().lower()
                if s_item and (s_item == txt or s_item in txt or s_item in bg or (txt and txt.startswith(s_item[:1]))):
                    b.invoke()
                    _pump_timers(root, rounds=5, delay=0.01)
                    return
        if hasattr(app, "on_button_click"):
            try:
                app.on_button_click(item)
                _pump_timers(root, rounds=5, delay=0.01)
                return
            except Exception:
                pass
        if canvas and canvas_pads:
            target_pad = None
            if isinstance(item, int):
                for p in canvas_pads:
                    if p["id"] == item:
                        target_pad = p
                        break
                if target_pad is None and 0 <= item < len(canvas_pads):
                    target_pad = canvas_pads[item]
            else:
                s_item = str(item).strip().lower()
                for p in canvas_pads:
                    fill = str(canvas.itemcget(p["id"], "fill")).strip().lower()
                    if s_item in fill:
                        target_pad = p
                        break
            if target_pad is not None:
                try:
                    canvas.event_generate("<Button-1>", x=int(target_pad["cx"]), y=int(target_pad["cy"]))
                    _pump_timers(root, rounds=5, delay=0.01)
                except Exception:
                    pass

    # Check 5: Correct input advances round & extends sequence
    advance_ok = False
    advance_det = ""
    if seq_attr and seq_val:
        score_before = getattr(app, "score", 0)
        len_before = len(seq_val)
        try:
            for item in seq_val:
                _trigger_simon_choice(item)
            _pump_timers(root, rounds=6, delay=0.012)
            new_seq = list(getattr(app, seq_attr, []))
            score_after = getattr(app, "score", 0)
            advance_ok = (len(new_seq) > len_before) or (score_after > score_before)
            advance_det = f"seq_len {len_before}->{len(new_seq)}, score {score_before}->{score_after}"
        except Exception as e:
            advance_det = f"Exception: {e}"
    else:
        advance_det = "No initial sequence to replay"
    checks.append({"name": "correct_input_advances_round", "passed": advance_ok, "detail": advance_det})

    # Check 6: Wrong input triggers game over / loss state
    wrong_gameover_ok = False
    wrong_det = ""
    if seq_attr:
        cur_seq = list(getattr(app, seq_attr, []))
        if cur_seq:
            expected = cur_seq[0]
            if isinstance(expected, int):
                wrong_choice = (expected + 1) % 4
            else:
                s_exp = str(expected).lower()
                wrong_choice = next((c for c in ("Red", "Green", "Blue", "Yellow") if c.lower() not in s_exp), "Yellow")
                if isinstance(expected, str) and expected.isupper():
                    wrong_choice = wrong_choice.upper() if len(expected) > 1 else wrong_choice[0].upper()
                elif isinstance(expected, str) and expected.islower():
                    wrong_choice = wrong_choice.lower() if len(expected) > 1 else wrong_choice[0].lower()
            try:
                _trigger_simon_choice(wrong_choice)
                _pump_timers(root, rounds=4, delay=0.01)
                ui_now = _all_ui_text(app, root).upper()
                seq_after = list(getattr(app, seq_attr, []))
                wrong_gameover_ok = (
                    bool(getattr(app, "game_over", False))
                    or any(w in ui_now for w in ("GAME OVER", "WRONG", "FAILED", "LOST", "TRY AGAIN", "INCORRECT"))
                    or len(seq_after) < len(cur_seq)
                )
                wrong_det = f"sent={wrong_choice!r} vs expected={expected!r}, game_over={getattr(app, 'game_over', False)}"
            except Exception as e:
                wrong_det = f"Exception: {e}"
        else:
            wrong_det = "Sequence empty before wrong-input check"
    else:
        wrong_det = "No sequence attribute found"
    checks.append({"name": "wrong_input_triggers_gameover", "passed": wrong_gameover_ok, "detail": wrong_det})

    # Check 7: Reset clears game-over and sequence state cleanly
    reset_ok = False
    reset_det = ""
    try:
        _CALLBACK_ERRORS.clear()
        if hasattr(app, "reset_game"):
            app.reset_game()
            _pump_timers(root, rounds=6, delay=0.012)
        elif reset_btn is not None:
            reset_btn.invoke()
            _pump_timers(root, rounds=6, delay=0.012)
        game_over_cleared = not bool(getattr(app, "game_over", False))
        seq_after_reset = list(getattr(app, seq_attr, [])) if seq_attr else []
        reset_ok = bool(game_over_cleared and len(_CALLBACK_ERRORS) == 0 and len(seq_after_reset) <= 1)
        reset_det = f"game_over_cleared={game_over_cleared}, seq_len={len(seq_after_reset)}, cb_errors={len(_CALLBACK_ERRORS)}"
    except Exception as e:
        reset_det = f"Exception: {e}"
    checks.append({"name": "reset_functionality", "passed": reset_ok, "detail": reset_det})
    return checks


# ---- 5. BREAKOUT EVALUATOR (7 checks) ----
def eval_breakout(code_path):
    remaining_names = [
        "paddle_ball_and_bricks_rendered",
        "paddle_controls",
        "ball_movement_and_wall_bounce",
        "brick_collision_and_scoring",
        "bottom_out_and_reset",
        "no_runtime_errors_on_loop",
    ]
    checks = []
    app, root, src, err = _boot_candidate(code_path)
    if err:
        return [{"name": "syntax_and_boot", "passed": False, "detail": err}] + _make_skipped(remaining_names, "Skipped (failed boot)")

    _, canvases, _, _ = _collect_widgets(root)
    canvas = getattr(app, "canvas", canvases[0] if canvases else None)
    cw, ch = _canvas_dims(canvas)
    shapes = _canvas_shapes(canvas) if canvas else []
    has_loop = hasattr(app, "update_game") or hasattr(app, "game_loop")
    boot_ok = canvas is not None and len(shapes) >= 7 and has_loop
    checks.append({
        "name": "syntax_and_boot",
        "passed": boot_ok,
        "detail": f"Booted with {len(shapes)} canvas shapes, loop={has_loop}",
    })
    if not canvas or len(shapes) < 3:
        return checks + _make_skipped(remaining_names, "Missing canvas or insufficient shapes")

    def _locate_breakout_entities():
        sh = _canvas_shapes(canvas)
        paddle_c = [s for s in sh if s["cy"] > ch * 0.7 and s["w"] >= 30 and s["w"] > s["h"]]
        paddle = max(paddle_c, key=lambda s: s["cy"]) if paddle_c else None
        pid = paddle["id"] if paddle else None

        ball_c = [
            s for s in sh
            if s["id"] != pid and (s["type"] == "oval" or (4 <= s["w"] <= 35 and abs(s["w"] - s["h"]) <= 10))
        ]
        ovals = [s for s in ball_c if s["type"] == "oval"]
        ball = ovals[0] if ovals else (max(ball_c, key=lambda s: s["cy"]) if ball_c else None)
        bid = ball["id"] if ball else None

        brks = [s for s in sh if s["id"] not in {pid, bid} and s["cy"] < ch * 0.68]
        return pid, bid, brks

    paddle_id, ball_id, bricks = _locate_breakout_entities()
    rendered_ok = paddle_id is not None and ball_id is not None and len(bricks) >= 5
    checks.append({
        "name": "paddle_ball_and_bricks_rendered",
        "passed": rendered_ok,
        "detail": f"paddle={paddle_id}, ball={ball_id}, bricks={len(bricks)}",
    })

    # Check 3: Paddle Left/Right controls + horizontal bounds clamping
    paddle_ok = False
    paddle_det = ""
    if paddle_id is not None:
        try:
            moved_left = False
            moved_right = False
            active_left = "Left"
            active_right = "Right"

            for ks in ("Left", "a", "A"):
                cur = list(canvas.coords(paddle_id))
                _send_key_and_step(app, root, canvas, ks, steps=2)
                nxt = list(canvas.coords(paddle_id))
                if len(cur) >= 4 and len(nxt) >= 4 and nxt[0] < cur[0] - 0.5:
                    moved_left = True
                    active_left = ks
                    break

            for ks in ("Right", "d", "D"):
                cur = list(canvas.coords(paddle_id))
                _send_key_and_step(app, root, canvas, ks, steps=2)
                nxt = list(canvas.coords(paddle_id))
                if len(cur) >= 4 and len(nxt) >= 4 and nxt[0] > cur[0] + 0.5:
                    moved_right = True
                    active_right = ks
                    break

            if not moved_left:
                for ks in ("Left", "a", "A"):
                    cur = list(canvas.coords(paddle_id))
                    _send_key_and_step(app, root, canvas, ks, steps=2)
                    nxt = list(canvas.coords(paddle_id))
                    if len(cur) >= 4 and len(nxt) >= 4 and nxt[0] < cur[0] - 0.5:
                        moved_left = True
                        active_left = ks
                        break

            clamp_left = False
            if moved_left:
                stale = 0
                for _ in range(75):
                    if getattr(app, "game_over", False):
                        app.game_over = False
                    cur = list(canvas.coords(paddle_id))
                    _send_key_and_step(app, root, canvas, active_left, steps=1)
                    nxt = list(canvas.coords(paddle_id))
                    if len(nxt) < 4 or nxt[0] < -5:
                        break
                    if abs(nxt[0] - cur[0]) < 0.05:
                        stale += 1
                        if stale >= 3:
                            break
                    else:
                        stale = 0
                lc = list(canvas.coords(paddle_id))
                clamp_left = len(lc) >= 4 and lc[0] >= -5.0

            clamp_right = False
            if moved_right:
                stale = 0
                for _ in range(95):
                    if getattr(app, "game_over", False):
                        app.game_over = False
                    cur = list(canvas.coords(paddle_id))
                    _send_key_and_step(app, root, canvas, active_right, steps=1)
                    nxt = list(canvas.coords(paddle_id))
                    if len(nxt) < 4 or nxt[2] > cw + 5:
                        break
                    if abs(nxt[2] - cur[2]) < 0.05:
                        stale += 1
                        if stale >= 3:
                            break
                    else:
                        stale = 0
                rc = list(canvas.coords(paddle_id))
                clamp_right = len(rc) >= 4 and rc[2] <= cw + 5.0

            paddle_ok = bool(moved_left and moved_right and clamp_left and clamp_right)
            paddle_det = f"left={moved_left}, right={moved_right}, clamp_L={clamp_left}, clamp_R={clamp_right}"
        except Exception as e:
            paddle_det = f"Exception: {e}"
    else:
        paddle_det = "Paddle not found"
    checks.append({"name": "paddle_controls", "passed": paddle_ok, "detail": paddle_det})

    def _safe_reset():
        if hasattr(app, "reset_game"):
            try:
                app.reset_game()
                _pump(root, 2)
            except Exception:
                pass
        return _locate_breakout_entities()

    # Check 4: Ball movement and left/right/top wall bounces
    wall_ok = False
    wall_det = ""
    try:
        paddle_id, ball_id, bricks = _safe_reset()
        if ball_id is not None and hasattr(app, "update_game"):
            c0 = list(canvas.coords(ball_id))
            bw = max(8.0, c0[2] - c0[0]) if len(c0) >= 4 else 12.0
            bh = max(8.0, c0[3] - c0[1]) if len(c0) >= 4 else 12.0
            positions = set()
            left_bounce = False
            right_bounce = False
            top_bounce = False

            # Run 30 natural frames first to check movement & any natural bounces
            for _ in range(30):
                if ball_id not in canvas.find_all():
                    break
                p = list(canvas.coords(ball_id))
                positions.add((round(p[0], 1), round(p[1], 1)))
                app.update_game()
                if ball_id not in canvas.find_all():
                    break
                c = list(canvas.coords(ball_id))
                if len(c) >= 4 and c[3] > ch - 40:
                    canvas.coords(ball_id, cw / 2.0, ch * 0.65, cw / 2.0 + bw, ch * 0.65 + bh)
            ball_moved = len(positions) >= 4

            # Measure current velocity and directly probe left, right, and top walls
            def _probe_wall(place_x, place_y, axis, expect_sign):
                if ball_id not in canvas.find_all():
                    return False
                canvas.coords(ball_id, place_x, place_y, place_x + bw, place_y + bh)
                for _ in range(6):
                    p = list(canvas.coords(ball_id))
                    app.update_game()
                    if ball_id not in canvas.find_all():
                        return False
                    c = list(canvas.coords(ball_id))
                    if len(p) >= 4 and len(c) >= 4:
                        delta = (c[0] - p[0]) if axis == "x" else (c[1] - p[1])
                        if (expect_sign > 0 and delta > 0.05) or (expect_sign < 0 and delta < -0.05):
                            return True
                return False

            # Probe top wall (ensure ball is moving upward or just touching y<=0)
            # First step to see current dy/dx
            p = list(canvas.coords(ball_id))
            app.update_game()
            c = list(canvas.coords(ball_id))
            cur_dx = (c[0] - p[0]) if (len(p) >= 4 and len(c) >= 4) else 0.0
            cur_dy = (c[1] - p[1]) if (len(p) >= 4 and len(c) >= 4) else 0.0

            # Test side walls in the order that flips dx cleanly (first wall it moves into, then opposite wall)
            if cur_dx >= 0:
                right_bounce = _probe_wall(cw - bw + 1, ch * 0.65, "x", -1)
                left_bounce = _probe_wall(-1, ch * 0.65, "x", +1)
            else:
                left_bounce = _probe_wall(-1, ch * 0.65, "x", +1)
                right_bounce = _probe_wall(cw - bw + 1, ch * 0.65, "x", -1)

            # Test top wall (if ball was moving down, bounce it off paddle first or check near y=-1)
            if cur_dy > 0 and paddle_id is not None and paddle_id in canvas.find_all():
                pc = list(canvas.coords(paddle_id))
                if len(pc) >= 4:
                    _probe_wall((pc[0] + pc[2]) / 2.0 - bw / 2.0, pc[1] - bh + 2, "y", -1)
            top_bounce = _probe_wall(cw / 2.0, -1, "y", +1)

            wall_ok = bool(ball_moved and left_bounce and right_bounce and top_bounce)
            wall_det = f"moved={ball_moved}, L={left_bounce}, R={right_bounce}, Top={top_bounce}"
        else:
            wall_det = "Missing ball or update_game"
    except Exception as e:
        wall_det = f"Exception: {e}"
    checks.append({"name": "ball_movement_and_wall_bounce", "passed": wall_ok, "detail": wall_det})

    # Check 5: Brick collision removes brick, updates score, and handles ball cleanly
    brick_hit_ok = False
    brick_det = ""
    try:
        paddle_id, ball_id, bricks = _safe_reset()
        if ball_id is not None and bricks and hasattr(app, "update_game"):
            brick_ids_before = {b["id"] for b in bricks}
            score_before = getattr(app, "score", 0)
            ui_before = _all_ui_text(app, root)
            target_b = bricks[0]
            bc = list(canvas.coords(ball_id))
            bw = max(8.0, bc[2] - bc[0]) if len(bc) >= 4 else 12.0
            bh = max(8.0, bc[3] - bc[1]) if len(bc) >= 4 else 12.0
            canvas.coords(
                ball_id,
                target_b["cx"] - bw / 2.0,
                target_b["cy"] - bh / 2.0,
                target_b["cx"] + bw / 2.0,
                target_b["cy"] + bh / 2.0,
            )
            for _ in range(4):
                app.update_game()
            _pump(root, 1)
            after_ids = set(canvas.find_all())
            brick_removed = len(brick_ids_before - after_ids) >= 1
            score_changed = (getattr(app, "score", 0) > score_before) or (_all_ui_text(app, root) != ui_before)
            ball_alive = ball_id in after_ids
            brick_hit_ok = bool(brick_removed and score_changed and ball_alive)
            brick_det = f"removed={brick_removed}, score_updated={score_changed}, ball_alive={ball_alive}"
        else:
            brick_det = "Missing ball/bricks or update_game"
    except Exception as e:
        brick_det = f"Exception: {e}"
    checks.append({"name": "brick_collision_and_scoring", "passed": brick_hit_ok, "detail": brick_det})

    # Check 6: Bottom-out handling and reset_game()
    bottom_reset_ok = False
    bottom_det = ""
    try:
        paddle_id, ball_id, bricks = _safe_reset()
        if ball_id is not None and hasattr(app, "update_game"):
            lives_before = getattr(app, "lives", None)
            bc = list(canvas.coords(ball_id))
            bw = max(8.0, bc[2] - bc[0]) if len(bc) >= 4 else 12.0
            bh = max(8.0, bc[3] - bc[1]) if len(bc) >= 4 else 12.0
            canvas.coords(ball_id, cw / 2.0, ch + 15, cw / 2.0 + bw, ch + 15 + bh)
            for _ in range(5):
                app.update_game()
            handled_out = (
                bool(getattr(app, "game_over", False))
                or (lives_before is not None and getattr(app, "lives", lives_before) < lives_before)
                or (ball_id in canvas.find_all() and list(canvas.coords(ball_id))[1] < ch)
            )
            reset_worked = False
            restored_bricks = 0
            if hasattr(app, "reset_game"):
                app.reset_game()
                _pump(root, 2)
                _, _, brks_after = _locate_breakout_entities()
                restored_bricks = len(brks_after)
                reset_worked = (not bool(getattr(app, "game_over", True))) and restored_bricks >= 5
            bottom_reset_ok = bool(handled_out and reset_worked)
            bottom_det = f"handled_out={handled_out}, reset_ok={reset_worked} (bricks={restored_bricks})"
        else:
            bottom_det = "Missing ball or update_game"
    except Exception as e:
        bottom_det = f"Exception: {e}"
    checks.append({"name": "bottom_out_and_reset", "passed": bottom_reset_ok, "detail": bottom_det})

    # Check 7: No runtime errors across update_game loop
    loop_ok = False
    loop_det = ""
    try:
        _CALLBACK_ERRORS.clear()
        paddle_id, ball_id, bricks = _safe_reset()
        if hasattr(app, "update_game"):
            for i in range(40):
                if i % 10 == 0:
                    _send_key_and_step(app, root, canvas, "Left", steps=1)
                elif i % 10 == 5:
                    _send_key_and_step(app, root, canvas, "Right", steps=1)
                app.update_game()
            _pump(root, 2)
            loop_ok = len(_CALLBACK_ERRORS) == 0
            loop_det = "40 frames + paddle input with 0 errors" if loop_ok else f"Callback errors: {_CALLBACK_ERRORS[:2]}"
        else:
            loop_det = "Missing update_game"
    except Exception as e:
        loop_det = f"Crash in loop: {type(e).__name__}: {e}"
    checks.append({"name": "no_runtime_errors_on_loop", "passed": loop_ok, "detail": loop_det})
    return checks


DISPATCH = {
    "pong": eval_pong,
    "calculator": eval_calculator,
    "hangman": eval_hangman,
    "simon": eval_simon,
    "breakout": eval_breakout,
}

if __name__ == "__main__":
    task_id = sys.argv[1]
    code_path = sys.argv[2]
    out_path = sys.argv[3]
    try:
        fn = DISPATCH[task_id]
        result_checks = fn(code_path)
    except Exception as exc:
        result_checks = [{"name": "evaluator_execution", "passed": False, "detail": f"{type(exc).__name__}: {exc}"}]
    with open(out_path, "w", encoding="utf-8") as out_f:
        json.dump(result_checks, out_f, ensure_ascii=False)
    os._exit(0)
'''


def _failed_task_checks(task_id: str, reason: str) -> List[Dict[str, Any]]:
    names = TASK_CHECK_NAMES.get(task_id, ["evaluation"])
    return [{"name": n, "passed": False, "detail": reason} for n in names]


def evaluate_task_game(task_id: str, raw_code: str) -> Dict[str, Any]:
    """Runs the task-specific functional checks in an isolated subprocess and computes % completeness."""
    expected_names = TASK_CHECK_NAMES.get(task_id, ["evaluation"])
    if not raw_code or not raw_code.strip():
        checks = _failed_task_checks(task_id, "No candidate code produced")
        return {
            "completeness_pct": 0.0,
            "passed_checks": 0,
            "total_checks": len(checks),
            "checks": checks,
        }

    aligned_code = SandboxRunner._align_entrypoint_class(raw_code)

    with tempfile.TemporaryDirectory() as temp_dir:
        cand_path = os.path.join(temp_dir, "candidate_game.py")
        eval_path = os.path.join(temp_dir, "run_eval.py")
        out_path = os.path.join(temp_dir, "eval_out.json")

        with open(cand_path, "w", encoding="utf-8") as f:
            f.write(aligned_code)
        with open(eval_path, "w", encoding="utf-8") as f:
            f.write(_EVALUATOR_HARNESS_SCRIPT)

        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{temp_dir}{os.pathsep}{existing_pp}" if existing_pp else temp_dir

        try:
            proc = subprocess.Popen(
                [sys.executable, eval_path, task_id, cand_path, out_path],
                cwd=temp_dir,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                _, stderr = proc.communicate(timeout=EVAL_SUBPROCESS_TIMEOUT)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
                checks = _failed_task_checks(task_id, f"Evaluation timed out after {EVAL_SUBPROCESS_TIMEOUT}s")
                return {
                    "completeness_pct": 0.0,
                    "passed_checks": 0,
                    "total_checks": len(checks),
                    "checks": checks,
                }

            if os.path.exists(out_path):
                with open(out_path, "r", encoding="utf-8") as f:
                    checks = json.load(f)
            else:
                err_tail = (stderr or "").strip()[-300:] or f"Process exited with code {proc.returncode}"
                checks = _failed_task_checks(task_id, err_tail)
        except Exception as e:
            checks = _failed_task_checks(task_id, str(e))

    total = len(checks) if checks else len(expected_names)
    passed = sum(1 for c in checks if c.get("passed"))
    pct = round(100.0 * passed / total, 1) if total > 0 else 0.0
    return {
        "completeness_pct": pct,
        "passed_checks": passed,
        "total_checks": total,
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# Aggregation & Baseline (= 1.0) Comparison
# ---------------------------------------------------------------------------

def summarize_suite(task_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = max(1, len(task_results))
    avg_completeness = round(
        sum(t["evaluation"]["completeness_pct"] for t in task_results) / n, 2
    )
    verified_rate = round(
        100.0 * sum(1 for t in task_results if t["trace"]["is_complete"]) / n, 2
    )
    syntax_rate = round(
        100.0 * sum(1 for t in task_results if t["trace"]["syntax_valid"]) / n, 2
    )
    sandbox_rate = round(
        100.0 * sum(1 for t in task_results if t["trace"]["execution_success"]) / n, 2
    )
    first_shot_rate = round(
        100.0 * sum(1 for t in task_results if t["trace"]["first_shot_success"]) / n, 2
    )

    total_duration = round(sum(t["trace"]["duration_sec"] for t in task_results), 3)
    total_llm_duration = round(sum(t["trace"]["llm_duration_sec"] for t in task_results), 3)
    total_tokens = sum(t["trace"]["total_tokens"] for t in task_results)
    total_llm_calls = sum(t["trace"]["llm_calls"] for t in task_results)
    total_retries_and_repairs = sum(t["trace"]["total_retries_and_repairs"] for t in task_results)
    total_token_limit_hits = sum(t["trace"]["token_limit_hits"] for t in task_results)

    merged_errors: Counter = Counter()
    for t in task_results:
        merged_errors.update(t["trace"].get("error_categories", {}))

    return {
        "task_count": len(task_results),
        "avg_game_completeness_pct": avg_completeness,
        "verified_complete_rate_pct": verified_rate,
        "syntax_pass_rate_pct": syntax_rate,
        "sandbox_pass_rate_pct": sandbox_rate,
        "first_shot_rate_pct": first_shot_rate,
        "total_duration_sec": total_duration,
        "avg_duration_sec": round(total_duration / n, 3),
        "total_llm_duration_sec": total_llm_duration,
        "total_tokens": total_tokens,
        "avg_tokens_per_task": round(total_tokens / n, 1),
        "total_llm_calls": total_llm_calls,
        "avg_llm_calls_per_task": round(total_llm_calls / n, 2),
        "total_retries_and_repairs": total_retries_and_repairs,
        "total_token_limit_hits": total_token_limit_hits,
        "error_categories": dict(merged_errors),
    }


def _safe_ratio(current: float, baseline: float) -> Optional[float]:
    if baseline == 0:
        return 1.0 if current == 0 else None
    return round(current / baseline, 3)


def compare_against_baseline(current_run: Dict[str, Any], baseline_run: Dict[str, Any], is_new_baseline: bool) -> Dict[str, Any]:
    cur_s = current_run["summary"]
    base_s = baseline_run["summary"]

    overall_metrics = {
        # Higher > 1.00x is better
        "game_completeness_ratio": _safe_ratio(cur_s["avg_game_completeness_pct"], base_s["avg_game_completeness_pct"]),
        "game_completeness_delta_pct": round(cur_s["avg_game_completeness_pct"] - base_s["avg_game_completeness_pct"], 2),
        "verified_rate_ratio": _safe_ratio(cur_s["verified_complete_rate_pct"], base_s["verified_complete_rate_pct"]),
        "verified_rate_delta_pct": round(cur_s["verified_complete_rate_pct"] - base_s["verified_complete_rate_pct"], 2),
        # Lower < 1.00x is better (faster / fewer tokens / fewer retries)
        "duration_ratio": _safe_ratio(cur_s["total_duration_sec"], base_s["total_duration_sec"]),
        "tokens_ratio": _safe_ratio(cur_s["total_tokens"], base_s["total_tokens"]),
        "llm_calls_ratio": _safe_ratio(cur_s["total_llm_calls"], base_s["total_llm_calls"]),
        "retries_and_repairs_ratio": _safe_ratio(cur_s["total_retries_and_repairs"], base_s["total_retries_and_repairs"]),
    }

    base_tasks = {t["id"]: t for t in baseline_run.get("tasks", [])}
    per_task: Dict[str, Any] = {}
    for t in current_run["tasks"]:
        tid = t["id"]
        bt = base_tasks.get(tid)
        if not bt:
            continue
        cur_pct = t["evaluation"]["completeness_pct"]
        base_pct = bt["evaluation"]["completeness_pct"]
        per_task[tid] = {
            "baseline_completeness_pct": base_pct,
            "current_completeness_pct": cur_pct,
            "completeness_delta_pct": round(cur_pct - base_pct, 1),
            "completeness_ratio": _safe_ratio(cur_pct, base_pct),
            "duration_ratio": _safe_ratio(t["trace"]["duration_sec"], bt["trace"]["duration_sec"]),
            "tokens_ratio": _safe_ratio(t["trace"]["total_tokens"], bt["trace"]["total_tokens"]),
            "retries_delta": t["trace"]["total_retries_and_repairs"] - bt["trace"]["total_retries_and_repairs"],
        }

    return {
        "is_baseline_run": is_new_baseline,
        "baseline_timestamp": baseline_run.get("timestamp", ""),
        "overall": overall_metrics,
        "per_task": per_task,
    }


# ---------------------------------------------------------------------------
# Human-Readable Report Formatter
# ---------------------------------------------------------------------------

def _fmt_ratio(ratio: Optional[float], higher_is_better: bool) -> str:
    if ratio is None:
        return "N/A (base=0)"
    if abs(ratio - 1.0) < 1e-6:
        tag = "baseline"
    elif higher_is_better:
        tag = "BETTER" if ratio > 1.0 else "WORSE"
    else:
        tag = "BETTER" if ratio < 1.0 else "WORSE"
    return f"{ratio:.3f}x ({tag})"


def format_text_report(run_data: Dict[str, Any], baseline_data: Dict[str, Any], comparison: Dict[str, Any]) -> str:
    s = run_data["summary"]
    bs = baseline_data["summary"]
    ov = comparison["overall"]
    lines: List[str] = []

    lines.append("=" * 96)
    lines.append("AUTONOMOUS GAME HARNESS - 5-TASK TRACE & GAME COMPLETENESS REPORT")
    lines.append("=" * 96)
    lines.append(f"Run Timestamp      : {run_data['timestamp']}")
    lines.append(f"Model (Outsourced) : {run_data['model']}")
    lines.append(f"Artifacts Folder   : {ARTIFACTS_DIR}")
    if comparison["is_baseline_run"]:
        lines.append("Mode               : INITIAL BASELINE ESTABLISHED (All baseline ratios = 1.000x)")
    else:
        lines.append(f"Mode               : COMPARISON vs. Baseline ({comparison['baseline_timestamp']})")
    lines.append("")

    lines.append("-" * 96)
    lines.append("1. OVERALL HARNESS SCORECARD (Baseline = 1.000x)")
    lines.append("-" * 96)
    lines.append(f"{'Metric':<34} | {'Baseline':>12} | {'Current':>12} | {'Normalized vs. 1.000x':<28}")
    lines.append("-" * 96)
    lines.append(
        f"{'Avg Game Completeness (%)':<34} | {bs['avg_game_completeness_pct']:>11.1f}% | {s['avg_game_completeness_pct']:>11.1f}% | "
        f"{_fmt_ratio(ov['game_completeness_ratio'], True)} ({ov['game_completeness_delta_pct']:+.1f}%)"
    )
    lines.append(
        f"{'Harness Verified Complete (%)':<34} | {bs['verified_complete_rate_pct']:>11.1f}% | {s['verified_complete_rate_pct']:>11.1f}% | "
        f"{_fmt_ratio(ov['verified_rate_ratio'], True)} ({ov['verified_rate_delta_pct']:+.1f}%)"
    )
    lines.append(
        f"{'Syntax Pass Rate (%)':<34} | {bs['syntax_pass_rate_pct']:>11.1f}% | {s['syntax_pass_rate_pct']:>11.1f}% | -"
    )
    lines.append(
        f"{'Sandbox Pass Rate (%)':<34} | {bs['sandbox_pass_rate_pct']:>11.1f}% | {s['sandbox_pass_rate_pct']:>11.1f}% | -"
    )
    lines.append(
        f"{'First-Shot Success Rate (%)':<34} | {bs['first_shot_rate_pct']:>11.1f}% | {s['first_shot_rate_pct']:>11.1f}% | -"
    )
    lines.append(
        f"{'Total Wall Duration (sec)':<34} | {bs['total_duration_sec']:>11.1f}s | {s['total_duration_sec']:>11.1f}s | "
        f"{_fmt_ratio(ov['duration_ratio'], False)}"
    )
    lines.append(
        f"{'Total Tokens Used':<34} | {bs['total_tokens']:>12d} | {s['total_tokens']:>12d} | "
        f"{_fmt_ratio(ov['tokens_ratio'], False)}"
    )
    lines.append(
        f"{'Total LLM Calls':<34} | {bs['total_llm_calls']:>12d} | {s['total_llm_calls']:>12d} | "
        f"{_fmt_ratio(ov['llm_calls_ratio'], False)}"
    )
    lines.append(
        f"{'Total Retries + Repairs':<34} | {bs['total_retries_and_repairs']:>12d} | {s['total_retries_and_repairs']:>12d} | "
        f"{_fmt_ratio(ov['retries_and_repairs_ratio'], False)}"
    )
    lines.append(
        f"{'Token-Limit Truncations':<34} | {bs['total_token_limit_hits']:>12d} | {s['total_token_limit_hits']:>12d} | -"
    )
    lines.append("")

    lines.append("-" * 96)
    lines.append("2. PER-TASK SUMMARY")
    lines.append("-" * 96)
    lines.append(
        f"{'Task':<22} | {'Verified':<10} | {'Game %':>7} | {'Base %':>7} | {'Delta':>7} | {'Calls':>5} | {'Retries':>7} | {'Tokens':>7} | {'Time':>7}"
    )
    lines.append("-" * 96)
    for t in run_data["tasks"]:
        tid = t["id"]
        tr = t["trace"]
        ev = t["evaluation"]
        pt = comparison["per_task"].get(tid, {})
        base_pct = pt.get("baseline_completeness_pct", ev["completeness_pct"])
        delta_pct = pt.get("completeness_delta_pct", 0.0)
        ver_str = "YES" if tr["is_complete"] else f"NO({tr['failure_stage']})"
        lines.append(
            f"{t['name']:<22} | {ver_str:<10} | {ev['completeness_pct']:>6.1f}% | {base_pct:>6.1f}% | "
            f"{delta_pct:>+6.1f}% | {tr['llm_calls']:>5d} | {tr['total_retries_and_repairs']:>7d} | "
            f"{tr['total_tokens']:>7d} | {tr['duration_sec']:>6.1f}s"
        )
    lines.append("")

    lines.append("-" * 96)
    lines.append("3. DETAILED PER-TASK CHECKS & TRACE DIAGNOSTICS")
    lines.append("-" * 96)
    for idx, t in enumerate(run_data["tasks"], start=1):
        tr = t["trace"]
        ev = t["evaluation"]
        lines.append(
            f"[{idx}/5] {t['name']}  --  Game Completeness: {ev['completeness_pct']:.1f}% ({ev['passed_checks']}/{ev['total_checks']} checks)"
        )
        lines.append(
            f"      Archetype: {tr['app_archetype'] or '?'} | Sub-tasks: {tr['subtask_count']} {tr['subtask_methods']} | "
            f"Subtask Retries: {tr['subtask_retries']} | Repairs: {tr['repair_iterations']} | "
            f"Code Lines: {tr['final_code_lines']} | Token Limit Hits: {tr['token_limit_hits']}"
        )
        if tr["error_categories"]:
            lines.append(f"      Trace Validation Errors: {tr['error_categories']}")
        if t.get("artifacts"):
            lines.append(
                f"      Artifacts: {t['artifacts'].get('code_path', '')} | {t['artifacts'].get('trace_path', '')}"
            )
        for chk in ev["checks"]:
            mark = "PASS" if chk.get("passed") else "FAIL"
            lines.append(f"        [{mark}] {chk.get('name', '?'):<36} - {chk.get('detail', '')}")
        lines.append("")

    if s["error_categories"]:
        lines.append("-" * 96)
        lines.append(f"AGGREGATE TRACE ERROR TAXONOMY: {s['error_categories']}")
    lines.append("=" * 96)
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Baseline Reset & Main Runner
# ---------------------------------------------------------------------------

def reset_existing_baseline(
    baseline_path: str = BASELINE_FILE_PATH,
    archive_path: str = BASELINE_ARCHIVE_PATH,
) -> Optional[str]:
    """Archives and removes any existing `baseline.json` so the next run establishes a fresh 1.000x baseline."""
    if os.path.exists(baseline_path):
        shutil.copy2(baseline_path, archive_path)
        os.remove(baseline_path)
        return archive_path
    return None


def run_benchmark_and_analyze(
    reset_baseline: bool = False,
    keep_history: bool = False,
) -> Dict[str, Any]:
    print("=" * 72)
    print(f"Starting 5-Task Harness Benchmark & Trace Analysis (Model: {OLLAMA_MODEL})")
    print("=" * 72)

    if reset_baseline:
        archived = reset_existing_baseline(BASELINE_FILE_PATH, BASELINE_ARCHIVE_PATH)
        if archived:
            print(f"[BASELINE RESET] Archived previous baseline to '{archived}' and cleared '{BASELINE_FILE_PATH}'.")
        else:
            print(f"[BASELINE RESET] No existing baseline found; this run will establish a fresh 1.000x baseline.")

    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    llm = OllamaClient()
    manager = ManagerAgent(llm=llm, ui_callback=None)

    task_results: List[Dict[str, Any]] = []
    total_tasks = len(BENCHMARK_TASKS)

    for idx, task in enumerate(BENCHMARK_TASKS, start=1):
        print(f"\n[{idx}/{total_tasks}] Running '{task['name']}': {task['prompt']}")
        clear_trace_file(TRACE_FILE_PATH)
        state = manager.execute_workflow(task["prompt"])

        trace_metrics = parse_trace_file(TRACE_FILE_PATH)
        artifact_paths = save_task_artifacts(task["id"], state.current_code, TRACE_FILE_PATH)
        eval_metrics = evaluate_task_game(task["id"], state.current_code)

        print(
            f"      -> Harness Complete: {trace_metrics['is_complete']} | "
            f"Game Completeness: {eval_metrics['completeness_pct']:.1f}% "
            f"({eval_metrics['passed_checks']}/{eval_metrics['total_checks']}) | "
            f"Calls: {trace_metrics['llm_calls']} | Retries+Repairs: {trace_metrics['total_retries_and_repairs']} | "
            f"Time: {trace_metrics['duration_sec']:.1f}s"
        )

        task_results.append({
            "id": task["id"],
            "name": task["name"],
            "prompt": task["prompt"],
            "trace": trace_metrics,
            "evaluation": eval_metrics,
            "artifacts": artifact_paths,
        })

    run_record = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "model": OLLAMA_MODEL,
        "summary": summarize_suite(task_results),
        "tasks": task_results,
    }

    # If baseline.json doesn't exist yet (first run or after --reset-baseline), save this run as the 1.000x baseline.
    is_new_baseline = not os.path.exists(BASELINE_FILE_PATH)
    if is_new_baseline:
        baseline_data = run_record
        with open(BASELINE_FILE_PATH, "w", encoding="utf-8") as f:
            json.dump(baseline_data, f, indent=2, ensure_ascii=False)
        print(f"\n[BASELINE] Saved 1.000x baseline parameters to '{BASELINE_FILE_PATH}'.")
    else:
        with open(BASELINE_FILE_PATH, "r", encoding="utf-8") as f:
            baseline_data = json.load(f)

    comparison = compare_against_baseline(run_record, baseline_data, is_new_baseline)
    report_text = format_text_report(run_record, baseline_data, comparison)

    # Save human-readable report
    with open(RESULTS_TXT_PATH, "w", encoding="utf-8") as f:
        f.write(report_text)

    # Load prior run history unless resetting baseline without --keep-history
    history: List[Dict[str, Any]] = []
    if not (reset_baseline and not keep_history) and os.path.exists(RESULTS_JSON_PATH):
        try:
            with open(RESULTS_JSON_PATH, "r", encoding="utf-8") as f:
                prev_json = json.load(f)
                history = prev_json.get("history", [])
        except Exception:
            history = []

    history.append({
        "timestamp": run_record["timestamp"],
        "is_baseline": is_new_baseline,
        "avg_game_completeness_pct": run_record["summary"]["avg_game_completeness_pct"],
        "verified_complete_rate_pct": run_record["summary"]["verified_complete_rate_pct"],
        "total_duration_sec": run_record["summary"]["total_duration_sec"],
        "total_tokens": run_record["summary"]["total_tokens"],
        "total_llm_calls": run_record["summary"]["total_llm_calls"],
        "total_retries_and_repairs": run_record["summary"]["total_retries_and_repairs"],
        "game_completeness_ratio": comparison["overall"]["game_completeness_ratio"],
        "duration_ratio": comparison["overall"]["duration_ratio"],
        "tokens_ratio": comparison["overall"]["tokens_ratio"],
    })

    full_json_output = {
        "latest_run": run_record,
        "comparison_vs_baseline": comparison,
        "history": history,
    }
    with open(RESULTS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(full_json_output, f, indent=2, ensure_ascii=False)

    print("\n" + report_text)
    print(
        f"Saved results to:\n"
        f"  - {RESULTS_TXT_PATH}\n"
        f"  - {RESULTS_JSON_PATH}\n"
        f"  - {ARTIFACTS_DIR} (per-task candidate_game.py & traces.jsonl)"
    )
    return full_json_output


def parse_cli_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the 5-task benchmark suite, evaluate game completeness, and analyze traces against baseline (1.000x)."
    )
    parser.add_argument(
        "--reset-baseline",
        "--reinit-baseline",
        dest="reset_baseline",
        action="store_true",
        help="Archive/remove existing baseline.json and establish this run as the fresh 1.000x baseline.",
    )
    parser.add_argument(
        "--keep-history",
        action="store_true",
        help="When used with --reset-baseline, preserve previous run entries in analysis_results.json history.",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    cli_args = parse_cli_args()
    run_benchmark_and_analyze(
        reset_baseline=cli_args.reset_baseline,
        keep_history=cli_args.keep_history,
    )
