"""
Standalone, spec-driven behavioral playability evaluator for the 10-task suite.

Design invariants:
- Strictly derived from the plain-English behavioral requirements in `eval/tasks.py`.
- Zero coupling to archived runs, scaffold class/method names, or specific widget
  layouts: prefers real Tkinter event dispatch (`bind`, `bind_all`, `tag_bind`,
  button invocation, `after` timer progression) and observable UI state deltas.
- Each candidate runs in an isolated child subprocess with a scrubbed environment
  (zero cloud API keys), an isolated temporary working directory (never mutating
  `REPO_ROOT`), cryptographic file-based IPC (immune to stdout/atexit spoofing),
  a strict timeout, and non-blocking headless Tkinter shims.

Failure taxonomy (strictly separated):
- `none`: booted, connected to observable UI/input surface, zero runtime errors,
  and passed all interactive and rule checks.
- `runtime_crash`: syntax/import/init exception, unhandled Tkinter callback error,
  adapter runtime exception, non-zero worker exit, or subprocess timeout/hang.
  Always capped at `score = 0.0`.
- `adapter_mismatch`: valid syntax/import/boot with zero crashes, but no
  recognized observable UI/input surface was found to interact with the task.
- `behavioral_failure`: booted and connected cleanly with zero crashes, but one
  or more behavioral rules, transitions, or edge cases failed.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from dataclasses import asdict, dataclass, field
import inspect
import json
import math
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import tempfile
import time
import traceback
from types import ModuleType, SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.config import (  # noqa: E402
    JUDGE_API_KEY_ENV_VARS,
    SCRATCH_ARTIFACTS_DIR,
    atomic_write_text,
    ensure_path_within_root,
    redact_secrets,
    validate_safe_task_id,
)
from eval.tasks import TASKS, TASKS_BY_ID  # noqa: E402
from eval.traces.collector import load_validated_suite_manifest  # noqa: E402

FAILURE_NONE = "none"
FAILURE_RUNTIME_CRASH = "runtime_crash"
FAILURE_ADAPTER_MISMATCH = "adapter_mismatch"
FAILURE_BEHAVIORAL_FAILURE = "behavioral_failure"

VALID_FAILURE_KINDS = {
    FAILURE_NONE,
    FAILURE_RUNTIME_CRASH,
    FAILURE_ADAPTER_MISMATCH,
    FAILURE_BEHAVIORAL_FAILURE,
}

DEFAULT_PLAYABILITY_TIMEOUT_SEC = 12.0
BOOT_WEIGHT = 0.25
INTERACTION_WEIGHT = 0.35
RULES_WEIGHT = 0.40

_RESULT_MARKER = "__PLAYABILITY_RESULT_JSON__:"
_SECRET_ENV_NAME_RX = re.compile(r"(?i)(?:API_KEY|SECRET|TOKEN|PASSWORD|CREDENTIAL|PRIVATE_KEY|AUTH)")


# ---------------------------------------------------------------------------
# Public Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class PlayabilityCheck:
    name: str
    stage: str  # "boot" | "interaction" | "rules"
    passed: bool
    detail: str
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PlayabilityReport:
    task_id: str
    rep_index: int
    score: float
    boot_score: float
    interaction_score: float
    rules_score: float
    failure_kind: str
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    duration_sec: float = 0.0
    category: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TaskPlayabilitySummary:
    task_id: str
    category: str
    run_count: int
    avg_score: float
    min_score: float
    max_score: float
    spread: float
    avg_boot_score: float
    avg_interaction_score: float
    avg_rules_score: float
    failure_counts: Dict[str, int] = field(default_factory=dict)
    runs: List[PlayabilityReport] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["runs"] = [r.to_dict() for r in self.runs]
        return data


@dataclass
class SuitePlayabilitySummary:
    overall_avg_score: float
    task_count: int
    total_runs: int
    per_task: Dict[str, TaskPlayabilitySummary] = field(default_factory=dict)
    per_category: Dict[str, float] = field(default_factory=dict)
    failure_counts: Dict[str, int] = field(default_factory=dict)
    duration_sec: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "overall_avg_score": self.overall_avg_score,
            "task_count": self.task_count,
            "total_runs": self.total_runs,
            "per_task": {k: v.to_dict() for k, v in self.per_task.items()},
            "per_category": dict(self.per_category),
            "failure_counts": dict(self.failure_counts),
            "duration_sec": self.duration_sec,
        }


# ---------------------------------------------------------------------------
# Scoring & Environment Isolation Helpers
# ---------------------------------------------------------------------------

def _finite_clamp(value: Any, lo: float = 0.0, hi: float = 100.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return lo
    val = float(value)
    if not math.isfinite(val):
        return lo
    return round(max(lo, min(hi, val)), 2)


def _stage_score(checks: Sequence[PlayabilityCheck], stage: str) -> float:
    stage_checks = [c for c in checks if c.stage == stage]
    if not stage_checks:
        return 0.0
    passed = sum(1 for c in stage_checks if c.passed)
    return round(100.0 * passed / len(stage_checks), 2)


def _compute_total_score(boot_score: float, interaction_score: float, rules_score: float) -> float:
    if not all(math.isfinite(v) for v in (boot_score, interaction_score, rules_score)):
        return 0.0
    total = BOOT_WEIGHT * boot_score + INTERACTION_WEIGHT * interaction_score + RULES_WEIGHT * rules_score
    return _finite_clamp(total, 0.0, 100.0)


def _resolve_category(task_id: str, category: Optional[str] = None, code_path: Optional[Path] = None) -> str:
    if category:
        return category
    if task_id in TASKS_BY_ID:
        return TASKS_BY_ID[task_id].category
    if code_path is not None:
        meta_path = code_path.parent / "run_metadata.json"
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(meta.get("category"), str) and meta["category"]:
                    return meta["category"]
            except Exception:
                pass
    return "uncategorized"


def _build_scrubbed_worker_env() -> Dict[str, str]:
    """
    Build a child-process environment stripped of API keys, tokens, and secrets
    so untrusted candidate code never inherits cloud judge credentials.
    """
    clean_env: Dict[str, str] = {}
    for k, v in os.environ.items():
        if k in JUDGE_API_KEY_ENV_VARS or _SECRET_ENV_NAME_RX.search(k):
            continue
        clean_env[k] = v

    existing_py_path = clean_env.get("PYTHONPATH", "")
    repo_str = str(REPO_ROOT)
    clean_env["PYTHONPATH"] = f"{repo_str}{os.pathsep}{existing_py_path}" if existing_py_path else repo_str
    clean_env["PYTHONUTF8"] = "1"
    clean_env["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    return clean_env


# ---------------------------------------------------------------------------
# Headless Tkinter Runtime Environment (runs ONLY inside worker subprocess)
# ---------------------------------------------------------------------------

class _HeadlessTkSession:
    """
    Non-blocking headless Tkinter environment capturing roots, Toplevel modals,
    scheduled `after` callbacks, `bind`/`bind_all`/`tag_bind` handlers, dialogs,
    and callback errors.
    """

    def __init__(self) -> None:
        self.roots: List[Any] = []
        self.toplevels: List[Any] = []
        self.callback_errors: List[str] = []
        self.dialogs: List[Dict[str, Any]] = []
        self.scheduled_callbacks: List[Tuple[str, int, Callable[..., Any], Tuple[Any, ...]]] = []
        self.cancelled_after_ids: set = set()
        self.widget_bindings: Dict[Tuple[int, str], List[Callable[..., Any]]] = {}
        self.global_bindings: Dict[str, List[Callable[..., Any]]] = {}
        self.canvas_tag_bindings: Dict[Tuple[int, Any, str], List[Callable[..., Any]]] = {}
        self.mainloop_called: bool = False
        self._after_seq: int = 0
        self._installed: bool = False
        self._orig: Dict[str, Any] = {}

    def install(self) -> None:
        if self._installed:
            return
        import tkinter as tk
        from tkinter import colorchooser, filedialog, messagebox, simpledialog

        session = self
        self._orig["Tk_init"] = tk.Tk.__init__
        self._orig["Toplevel_init"] = tk.Toplevel.__init__
        self._orig["Misc_after"] = tk.Misc.after
        self._orig["Misc_bind"] = tk.Misc.bind
        self._orig["Misc_bind_all"] = tk.Misc.bind_all
        self._orig["Canvas_tag_bind"] = tk.Canvas.tag_bind
        self._orig["Canvas_winfo_width"] = tk.Canvas.winfo_width
        self._orig["Canvas_winfo_height"] = tk.Canvas.winfo_height
        self._orig["Pack_pack"] = tk.Pack.pack_configure
        self._orig["Grid_grid"] = tk.Grid.grid_configure

        orig_tk_init = self._orig["Tk_init"]
        orig_toplevel_init = self._orig["Toplevel_init"]
        orig_after = self._orig["Misc_after"]
        orig_bind = self._orig["Misc_bind"]
        orig_bind_all = self._orig["Misc_bind_all"]
        orig_tag_bind = self._orig["Canvas_tag_bind"]
        orig_cw = self._orig["Canvas_winfo_width"]
        orig_ch = self._orig["Canvas_winfo_height"]
        orig_pack = self._orig["Pack_pack"]
        orig_grid = self._orig["Grid_grid"]

        def _capture_cb_err(exc_type, exc_val, exc_tb):
            formatted = "".join(traceback.format_exception(exc_type, exc_val, exc_tb))
            session.callback_errors.append(redact_secrets(formatted.strip()) or formatted.strip())

        def _patched_tk_init(root_self, *args, **kwargs):
            orig_tk_init(root_self, *args, **kwargs)
            try:
                root_self.withdraw()
            except Exception:
                pass
            root_self.report_callback_exception = _capture_cb_err
            if root_self not in session.roots:
                session.roots.append(root_self)

        def _patched_toplevel_init(top_self, *args, **kwargs):
            orig_toplevel_init(top_self, *args, **kwargs)
            try:
                top_self.withdraw()
            except Exception:
                pass
            top_self.report_callback_exception = _capture_cb_err
            if top_self not in session.toplevels:
                session.toplevels.append(top_self)

        def _noop_mainloop(self_widget, *args, **kwargs):
            session.mainloop_called = True

        def _noop_wait_window(self_widget, *args, **kwargs):
            return None

        def _tracked_after(self_widget, ms, func=None, *args):
            if func is None:
                try:
                    ms_val = float(ms)
                    if not math.isfinite(ms_val):
                        ms_val = 0.0
                except (TypeError, ValueError):
                    ms_val = 0.0
                safe_ms = 1 if ms_val > 20.0 else max(0, int(round(ms_val)))
                return orig_after(self_widget, safe_ms)
            if callable(func):
                session._after_seq += 1
                cb_id = f"headless_after_{session._after_seq}"
                try:
                    delay_ms = max(0, int(float(ms)))
                except (TypeError, ValueError, OverflowError):
                    delay_ms = 0
                session.scheduled_callbacks.append((cb_id, delay_ms, func, args))
                return cb_id
            return orig_after(self_widget, 0, func, *args)

        def _safe_after_cancel(self_widget, after_id):
            if isinstance(after_id, str) and after_id.startswith("headless_after_"):
                session.cancelled_after_ids.add(after_id)
                return
            try:
                self_widget.tk.call("after", "cancel", after_id)
            except Exception:
                pass

        def _tracked_bind(self_widget, sequence=None, func=None, add=None):
            if isinstance(sequence, str) and callable(func):
                key = (id(self_widget), sequence)
                if add == "+" or add is True:
                    session.widget_bindings.setdefault(key, []).append(func)
                else:
                    session.widget_bindings[key] = [func]
            return orig_bind(self_widget, sequence, func, add)

        def _tracked_bind_all(self_widget, sequence=None, func=None, add=None):
            if isinstance(sequence, str) and callable(func):
                if add == "+" or add is True:
                    session.global_bindings.setdefault(sequence, []).append(func)
                else:
                    session.global_bindings[sequence] = [func]
            return orig_bind_all(self_widget, sequence, func, add)

        def _tracked_tag_bind(c_self, tagOrId, sequence=None, func=None, add=None):
            if isinstance(sequence, str) and callable(func):
                key = (id(c_self), tagOrId, sequence)
                if add == "+" or add is True:
                    session.canvas_tag_bindings.setdefault(key, []).append(func)
                else:
                    session.canvas_tag_bindings[key] = [func]
            return orig_tag_bind(c_self, tagOrId, sequence, func, add)

        def _safe_winfo_width(c_self):
            w = orig_cw(c_self)
            if w <= 1:
                try:
                    return int(float(c_self.cget("width")))
                except Exception:
                    return 600
            return w

        def _safe_winfo_height(c_self):
            h = orig_ch(c_self)
            if h <= 1:
                try:
                    return int(float(c_self.cget("height")))
                except Exception:
                    return 400
            return h

        def _safe_pack(w_self, *args, **kwargs):
            try:
                return orig_pack(w_self, *args, **kwargs)
            except tk.TclError as exc:
                if "already has slaves managed by grid" in str(exc):
                    return orig_grid(w_self, sticky="nsew")
                raise

        def _safe_grid(w_self, *args, **kwargs):
            try:
                return orig_grid(w_self, *args, **kwargs)
            except tk.TclError as exc:
                if "already has slaves managed by pack" in str(exc):
                    return orig_pack(w_self, fill=tk.BOTH, expand=True)
                raise

        tk.Tk.__init__ = _patched_tk_init
        tk.Toplevel.__init__ = _patched_toplevel_init
        tk.Tk.mainloop = _noop_mainloop
        tk.Misc.mainloop = _noop_mainloop
        tk.Misc.wait_window = _noop_wait_window
        tk.Misc.wait_variable = _noop_wait_window
        tk.Misc.wait_visibility = _noop_wait_window
        tk.Misc.after = _tracked_after
        tk.Misc.after_cancel = _safe_after_cancel
        tk.Misc.bind = _tracked_bind
        tk.Misc.bind_all = _tracked_bind_all
        tk.Canvas.tag_bind = _tracked_tag_bind
        tk.Canvas.winfo_width = _safe_winfo_width
        tk.Canvas.winfo_height = _safe_winfo_height
        tk.Pack.pack = _safe_pack
        tk.Pack.pack_configure = _safe_pack
        tk.Grid.grid = _safe_grid
        tk.Grid.grid_configure = _safe_grid

        def _make_dialog_stub(kind: str, retval: Any):
            def _stub(title=None, message=None, *args, **kwargs):
                session.dialogs.append({"kind": kind, "title": str(title or ""), "message": str(message or "")})
                return retval
            return _stub

        messagebox.showinfo = _make_dialog_stub("showinfo", "ok")
        messagebox.showwarning = _make_dialog_stub("showwarning", "ok")
        messagebox.showerror = _make_dialog_stub("showerror", "ok")
        messagebox.askyesno = _make_dialog_stub("askyesno", True)
        messagebox.askokcancel = _make_dialog_stub("askokcancel", True)
        messagebox.askquestion = _make_dialog_stub("askquestion", "yes")
        messagebox.askretrycancel = _make_dialog_stub("askretrycancel", True)
        simpledialog.askstring = _make_dialog_stub("askstring", "test")
        simpledialog.askinteger = _make_dialog_stub("askinteger", 1)
        simpledialog.askfloat = _make_dialog_stub("askfloat", 1.0)
        filedialog.askopenfilename = _make_dialog_stub("askopenfilename", "")
        filedialog.asksaveasfilename = _make_dialog_stub("asksaveasfilename", "")
        filedialog.askdirectory = _make_dialog_stub("askdirectory", "")
        filedialog.askopenfilenames = _make_dialog_stub("askopenfilenames", ())
        filedialog.askopenfile = _make_dialog_stub("askopenfile", None)
        filedialog.askopenfiles = _make_dialog_stub("askopenfiles", ())
        filedialog.asksaveasfile = _make_dialog_stub("asksaveasfile", None)
        colorchooser.askcolor = _make_dialog_stub("askcolor", ((255, 255, 255), "#ffffff"))

        self._installed = True

    def teardown(self) -> None:
        self.scheduled_callbacks.clear()
        self.cancelled_after_ids.clear()
        for top in list(self.toplevels):
            try:
                top.destroy()
            except Exception:
                pass
        self.toplevels.clear()
        for root in list(self.roots):
            try:
                root.destroy()
            except Exception:
                pass
        self.roots.clear()


# ---------------------------------------------------------------------------
# Behavior-First, Layout-Agnostic App Driver
# ---------------------------------------------------------------------------

class _AppDriver:
    """
    Drives desktop Tkinter apps through real UI events (Tk bindings, button
    invocation, canvas/tag clicks, entry submission, `after` timers) and
    observes visible state deltas without relying on internal method names.
    """

    def __init__(self, session: _HeadlessTkSession, root: Optional[Any], app: Optional[Any], namespace: Dict[str, Any]):
        self.session = session
        self.root = root
        self.app = app
        self.namespace = namespace

    def _record_cb_error(self) -> None:
        tb = traceback.format_exc().strip()
        self.session.callback_errors.append(redact_secrets(tb) or tb)

    def update(self) -> None:
        if self.root is not None:
            try:
                self.root.update_idletasks()
                self.root.update()
            except Exception:
                pass

    def flush_scheduled(self, max_callbacks: int = 8) -> int:
        """Execute queued `after(...)` callbacks in FIFO order up to a safe bound."""
        ran = 0
        while self.session.scheduled_callbacks and ran < max_callbacks:
            cb_id, _, fn, args = self.session.scheduled_callbacks.pop(0)
            if cb_id in self.session.cancelled_after_ids:
                continue
            try:
                fn(*args)
            except Exception:
                self._record_cb_error()
            ran += 1
        self.update()
        return ran

    def all_widgets(self) -> List[Any]:
        if self.root is None and not self.session.toplevels:
            return []
        seen_ids = set()
        result: List[Any] = []
        queue: List[Any] = []
        if self.root is not None:
            queue.append(self.root)
        for tl in self.session.toplevels:
            if tl not in queue:
                queue.append(tl)
        while queue:
            w = queue.pop(0)
            if id(w) in seen_ids:
                continue
            seen_ids.add(id(w))
            result.append(w)
            try:
                queue.extend(w.winfo_children())
            except Exception:
                pass
        return result

    def canvases(self) -> List[Any]:
        import tkinter as tk
        return [w for w in self.all_widgets() if isinstance(w, tk.Canvas)]

    def primary_canvas(self) -> Optional[Any]:
        cs = self.canvases()
        if not cs:
            return None
        return max(cs, key=lambda c: (int(c.winfo_width() or 0) * int(c.winfo_height() or 0)))

    def buttons(self) -> List[Any]:
        import tkinter as tk
        from tkinter import ttk
        return [w for w in self.all_widgets() if isinstance(w, (tk.Button, ttk.Button))]

    def entries(self) -> List[Any]:
        import tkinter as tk
        from tkinter import ttk
        return [w for w in self.all_widgets() if isinstance(w, (tk.Entry, ttk.Entry))]

    @staticmethod
    def widget_text(widget: Any) -> str:
        import tkinter as tk
        try:
            if isinstance(widget, tk.Text):
                return widget.get("1.0", tk.END).strip()
            if isinstance(widget, tk.Listbox):
                return "\n".join(str(x) for x in widget.get(0, tk.END))
            if isinstance(widget, tk.Entry):
                return str(widget.get())
            text = widget.cget("text")
            return str(text) if text is not None else ""
        except Exception:
            return ""

    @staticmethod
    def widget_bg(widget: Any) -> str:
        try:
            return str(widget.cget("bg") or "").strip().lower()
        except Exception:
            return ""

    @staticmethod
    def widget_is_disabled(widget: Any) -> bool:
        try:
            return "disabled" in str(widget.cget("state")).lower()
        except Exception:
            return False

    def snapshot_text(self) -> str:
        """Collect observable text across all widgets, canvas text items, StringVars, and dialogs."""
        import tkinter as tk
        chunks: List[str] = []
        for w in self.all_widgets():
            if isinstance(w, tk.Canvas):
                try:
                    for item_id in w.find_all():
                        if w.type(item_id) == "text":
                            t = w.itemcget(item_id, "text")
                            if t:
                                chunks.append(str(t))
                except Exception:
                    pass
            else:
                txt = self.widget_text(w)
                if txt:
                    chunks.append(txt)

        if self.app is not None:
            for attr_name in dir(self.app):
                if attr_name.startswith("__"):
                    continue
                try:
                    val = getattr(self.app, attr_name)
                    if isinstance(val, tk.StringVar):
                        s = val.get()
                        if s:
                            chunks.append(str(s))
                except Exception:
                    pass

        for dlg in self.session.dialogs:
            msg = f"{dlg.get('title', '')} {dlg.get('message', '')}".strip()
            if msg:
                chunks.append(msg)

        return "\n".join(chunks)

    def canvas_items(self, canvas: Optional[Any] = None) -> List[Dict[str, Any]]:
        c = canvas or self.primary_canvas()
        if c is None:
            return []
        items: List[Dict[str, Any]] = []
        try:
            for item_id in c.find_all():
                itype = c.type(item_id)
                coords = list(c.coords(item_id))
                bbox = c.bbox(item_id)
                text = ""
                fill = ""
                tags: Tuple[str, ...] = ()
                try:
                    tags = tuple(str(t) for t in c.gettags(item_id))
                except Exception:
                    pass
                if itype == "text":
                    try:
                        text = str(c.itemcget(item_id, "text"))
                    except Exception:
                        pass
                else:
                    try:
                        fill = str(c.itemcget(item_id, "fill"))
                    except Exception:
                        pass
                items.append({
                    "id": int(item_id),
                    "type": itype,
                    "coords": [float(v) for v in coords],
                    "bbox": [float(v) for v in bbox] if bbox else None,
                    "text": text,
                    "fill": fill,
                    "tags": tags,
                })
        except Exception:
            pass
        return items

    def canvas_signature(self) -> List[Tuple[int, str, Tuple[float, ...], str, str]]:
        return [
            (it["id"], it["type"], tuple(round(v, 2) for v in it["coords"]), it["fill"], it["text"])
            for it in self.canvas_items()
        ]

    def find_button(self, patterns: Sequence[str], exact: bool = False, include_disabled: bool = False) -> Optional[Any]:
        for pat in patterns:
            rx = re.compile(rf"^{re.escape(pat)}$" if exact else pat, re.IGNORECASE)
            for btn in self.buttons():
                if not include_disabled and self.widget_is_disabled(btn):
                    continue
                txt = self.widget_text(btn).strip()
                if rx.search(txt):
                    return btn
        return None

    def click_button(self, btn: Any) -> bool:
        if btn is None or self.widget_is_disabled(btn):
            return False
        try:
            btn.invoke()
            self.update()
            return True
        except Exception:
            return self.click_widget(btn, button=1)

    def click_widget(self, widget: Any, x: int = 5, y: int = 5, button: int = 1) -> bool:
        if widget is None:
            return False
        seqs = [f"<Button-{button}>", f"<ButtonPress-{button}>"]
        if button == 3:
            seqs.append("<Button-2>")
        fake_event = SimpleNamespace(widget=widget, x=x, y=y, num=button, keysym="", char="")
        dispatched = False
        for seq in seqs:
            for fn in list(self.session.widget_bindings.get((id(widget), seq), [])):
                try:
                    fn(fake_event)
                    dispatched = True
                except Exception:
                    self._record_cb_error()
                    dispatched = True
        if dispatched:
            self.update()
            return True
        try:
            widget.event_generate(f"<Button-{button}>", x=x, y=y)
            self.update()
            return True
        except Exception:
            return False

    def move_pointer_canvas(self, x: float, y: float) -> bool:
        c = self.primary_canvas()
        if c is None:
            return False
        fake_event = SimpleNamespace(widget=c, x=int(x), y=int(y), num=0, keysym="", char="")
        dispatched = False
        for seq in ("<Motion>", "<B1-Motion>"):
            for fn in list(self.session.widget_bindings.get((id(c), seq), [])):
                try:
                    fn(fake_event)
                    dispatched = True
                except Exception:
                    self._record_cb_error()
                    dispatched = True
        if dispatched:
            self.update()
        return dispatched

    def click_canvas(self, x: float, y: float, button: int = 1, item_id: Optional[int] = None, tags: Sequence[str] = ()) -> bool:
        c = self.primary_canvas()
        if c is None:
            return False
        seqs = [f"<Button-{button}>", f"<ButtonPress-{button}>"]
        if button == 3:
            seqs.append("<Button-2>")
        fake_event = SimpleNamespace(widget=c, x=int(x), y=int(y), num=button, keysym="", char="")
        dispatched = False

        tag_targets: List[Any] = []
        if item_id is not None:
            tag_targets.append(item_id)
            tag_targets.append(str(item_id))
        tag_targets.extend(tags)
        for t in tag_targets:
            for seq in seqs:
                for fn in list(self.session.canvas_tag_bindings.get((id(c), t, seq), [])):
                    try:
                        fn(fake_event)
                        dispatched = True
                    except Exception:
                        self._record_cb_error()
                        dispatched = True

        if dispatched:
            self.update()
            return True
        return self.click_widget(c, x=int(x), y=int(y), button=button)

    def set_entry_and_submit(self, text: str) -> bool:
        entries = self.entries()
        if not entries:
            return False
        entry = entries[0]
        try:
            entry.delete(0, "end")
            entry.insert(0, text)
            self.update()
        except Exception:
            return False

        submit_btn = self.find_button([r"\b(submit|guess|check|enter|ok|go|try|eval|=)\b"])
        if submit_btn is not None:
            return self.click_button(submit_btn)
        return self.press_key("Return", char="\r")

    def has_specific_key_binding(self, keysyms: Sequence[str]) -> bool:
        """True if an explicit key sequence (e.g., `<KeyPress-r>`, `<Escape>`) is registered."""
        specific_seqs = set()
        for ks in keysyms:
            specific_seqs.update({f"<KeyPress-{ks}>", f"<Key-{ks}>", f"<{ks}>", ks})
        for (_, seq), fns in self.session.widget_bindings.items():
            if seq in specific_seqs and fns:
                return True
        for seq, fns in self.session.global_bindings.items():
            if seq in specific_seqs and fns:
                return True
        return False

    def _dispatch_bound_key(self, event_kind: str, keysym: str, char: str) -> bool:
        """Dispatch real Tk `bind` / `bind_all` key listeners on widgets/root."""
        if event_kind == "press":
            seqs = [f"<KeyPress-{keysym}>", f"<Key-{keysym}>", f"<{keysym}>", "<KeyPress>", "<Key>"]
            if len(char) == 1 and char.isprintable() and char not in ("<", ">"):
                seqs.insert(0, char)
        else:
            seqs = [f"<KeyRelease-{keysym}>", "<KeyRelease>"]

        fake_event = SimpleNamespace(keysym=keysym, char=char, keycode=0, x=0, y=0, widget=self.root)
        handled = False

        targets: List[Any] = []
        if self.root is not None:
            targets.append(self.root)
        targets.extend(self.entries()[:1])
        targets.extend(self.canvases()[:1])

        seen_fns = set()
        for target in targets:
            for seq in seqs:
                for fn in list(self.session.widget_bindings.get((id(target), seq), [])):
                    if id(fn) in seen_fns:
                        continue
                    seen_fns.add(id(fn))
                    try:
                        fn(fake_event)
                        handled = True
                    except Exception:
                        self._record_cb_error()
                        handled = True

        for seq in seqs:
            for fn in list(self.session.global_bindings.get(seq, [])):
                if id(fn) in seen_fns:
                    continue
                seen_fns.add(id(fn))
                try:
                    fn(fake_event)
                    handled = True
                except Exception:
                    self._record_cb_error()
                    handled = True

        return handled

    def press_key(self, keysym: str, char: Optional[str] = None) -> bool:
        if char is None:
            char = keysym if len(keysym) == 1 else ("\r" if keysym == "Return" else "")

        handled = self._dispatch_bound_key("press", keysym, char)

        if not handled and self.app is not None:
            fake_event = SimpleNamespace(keysym=keysym, char=char, keycode=0, x=0, y=0, widget=self.root)
            for meth in ("on_key_press", "key_press", "on_key"):
                fn = getattr(self.app, meth, None)
                if callable(fn):
                    try:
                        fn(fake_event)
                        handled = True
                        break
                    except Exception:
                        self._record_cb_error()
                        handled = True
                        break
            if not handled:
                if hasattr(self.app, "pressed_keys") and isinstance(self.app.pressed_keys, set):
                    self.app.pressed_keys.add(keysym)
                    handled = True
                for meth in ("handle_key", "on_key_down"):
                    fn = getattr(self.app, meth, None)
                    if callable(fn):
                        try:
                            fn(keysym)
                            handled = True
                            break
                        except Exception:
                            self._record_cb_error()
                            handled = True
                            break

        self.update()
        return handled

    def release_key(self, keysym: str) -> None:
        handled = self._dispatch_bound_key("release", keysym, "")
        if not handled and self.app is not None:
            fake_event = SimpleNamespace(keysym=keysym, char="", keycode=0, x=0, y=0, widget=self.root)
            for meth in ("on_key_release", "key_release"):
                fn = getattr(self.app, meth, None)
                if callable(fn):
                    try:
                        fn(fake_event)
                        break
                    except Exception:
                        self._record_cb_error()
                        break
            if hasattr(self.app, "pressed_keys") and isinstance(self.app.pressed_keys, set):
                self.app.pressed_keys.discard(keysym)
        self.update()

    def tick(self, frames: int = 1) -> bool:
        """
        Advance animation/timer steps. Prefers real queued `root.after(...)`
        callbacks so any Tkinter timer loop works regardless of method naming;
        falls back to step/update methods only when no timer callback is queued.
        """
        progressed = False
        for _ in range(frames):
            if self.session.scheduled_callbacks:
                ran = self.flush_scheduled(max_callbacks=1)
                progressed = progressed or (ran > 0)
            elif self.app is not None:
                stepped = False
                for meth in ("update_game", "game_loop", "step", "tick", "update_frame"):
                    fn = getattr(self.app, meth, None)
                    if callable(fn):
                        try:
                            fn()
                            progressed = True
                            stepped = True
                            break
                        except Exception:
                            self._record_cb_error()
                            return False
                if not stepped:
                    self.update()
            else:
                self.update()
        return progressed

    def hold_key_and_tick(self, keysym: str, frames: int = 8) -> None:
        self.press_key(keysym)
        self.tick(frames=frames)
        self.release_key(keysym)

    def trigger_reset(self, allow_letter_r: bool = True) -> bool:
        """
        Trigger an observable reset/new-game control without falsely crediting
        generic `<Key>` bindings that ignore `r`/`Escape` or type `'r'` into word inputs.
        """
        btn = self.find_button([
            r"\b(restart|reset|replay|retry|new game|new round|new word|new code|play again|start over|clear all|ac)\b",
            r"^c$",
        ])
        if btn is not None and self.click_button(btn):
            return True

        if allow_letter_r and self.has_specific_key_binding(("r", "R")):
            if self.press_key("r", char="r"):
                self.release_key("r")
                return True
        if self.has_specific_key_binding(("Escape",)):
            if self.press_key("Escape", char=""):
                self.release_key("Escape")
                return True

        if self.app is not None:
            for meth in ("reset_game", "new_game", "restart", "new_round", "clear", "reset"):
                fn = getattr(self.app, meth, None)
                if callable(fn):
                    try:
                        fn()
                        self.update()
                        return True
                    except Exception:
                        self._record_cb_error()
                        return False

        # Generic `<KeyPress>`/`<Key>` listener fallback ONLY if state measurably changes
        before_state = (self.snapshot_text(), self.canvas_signature())
        errs_before = len(self.session.callback_errors)
        candidate_keys: List[Tuple[str, str]] = [("Escape", "")]
        if allow_letter_r:
            candidate_keys.insert(0, ("r", "r"))
        for ks, ch in candidate_keys:
            if self.press_key(ks, char=ch):
                self.release_key(ks)
                after_state = (self.snapshot_text(), self.canvas_signature())
                if len(self.session.callback_errors) == errs_before and after_state != before_state:
                    return True
        return False

    def has_observable_ui(self) -> bool:
        """True if the candidate created real Tk UI widgets or registered Tk event handlers."""
        if self.canvases() or self.buttons() or self.entries():
            return True
        if self.session.widget_bindings or self.session.global_bindings or self.session.canvas_tag_bindings:
            return True
        if self.root is not None and len(self.all_widgets()) > 1:
            return True
        return False


# ---------------------------------------------------------------------------
# Candidate Loader (inside worker subprocess)
# ---------------------------------------------------------------------------

def _discover_app_instance(namespace: Dict[str, Any]) -> Optional[Any]:
    """Find any instantiated application object holding Tk widgets/state in the executed module."""
    import tkinter as tk

    mod_name = namespace.get("__name__")
    fallback: Optional[Any] = None
    for name, obj in namespace.items():
        if name.startswith("__") or isinstance(obj, (type, tk.Tk, ModuleType)) or callable(obj):
            continue
        if isinstance(obj, tk.Misc):
            if obj.__class__.__module__ == mod_name:
                return obj
            if fallback is None:
                fallback = obj
            continue
        if hasattr(obj, "__dict__"):
            if any(isinstance(val, tk.Misc) for val in obj.__dict__.values()):
                if obj.__class__.__module__ == mod_name:
                    return obj
                if fallback is None:
                    fallback = obj
    return fallback


_TK_UI_SYMBOL_HINTS = {
    "Tk", "Toplevel", "Frame", "Canvas", "Button", "Label", "Entry", "Text",
    "Listbox", "StringVar", "IntVar", "BooleanVar", "DoubleVar", "pack",
    "grid", "place", "bind", "bind_all", "tag_bind", "after", "title",
    "geometry", "configure", "config",
}
_APP_NAME_RX = re.compile(
    r"(app|game|window|ui|board|calc|pong|hangman|simon|breakout|mine|story|tic|toe|2048|bull|cow)",
    re.IGNORECASE,
)


def _score_candidate_app_class(cls: type, order_idx: int) -> Tuple[int, int]:
    """Rank module classes by Tk UI affinity so data/helper classes (`Ball`, `Player`) aren't picked over the main UI."""
    import tkinter as tk

    score = 0
    if issubclass(cls, tk.Misc):
        score += 100
    if _APP_NAME_RX.search(cls.__name__):
        score += 15
    for member in cls.__dict__.values():
        fn = member if inspect.isfunction(member) else None
        if fn is not None and hasattr(fn, "__code__"):
            hits = sum(1 for nm in fn.__code__.co_names if nm in _TK_UI_SYMBOL_HINTS)
            score += 5 * hits
    return (score, order_idx)


def _try_instantiate_app_class(namespace: Dict[str, Any], session: _HeadlessTkSession) -> Tuple[Optional[Any], Optional[Any]]:
    """
    If a module defined a Tk application class without instantiating it under `__main__`,
    instantiate the highest-ranked UI class cleanly via signature/bytecode inspection.
    """
    import tkinter as tk

    ranked_classes: List[Tuple[Tuple[int, int], type]] = []
    for idx, obj in enumerate(namespace.values()):
        if not isinstance(obj, type) or obj.__module__ != namespace.get("__name__"):
            continue
        if issubclass(obj, tk.Tk):
            root = obj()
            return root, root
        if issubclass(obj, tk.Misc):
            ranked_classes.append((_score_candidate_app_class(obj, idx), obj))
            continue
        try:
            sig = inspect.signature(obj.__init__)
            params = [
                p for p in list(sig.parameters.values())[1:]
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            req = [p for p in params if p.default is inspect.Parameter.empty]
            if len(req) == 1:
                ranked_classes.append((_score_candidate_app_class(obj, idx), obj))
        except (TypeError, ValueError):
            continue

    if not ranked_classes:
        return None, None

    ranked_classes.sort(key=lambda item: item[0], reverse=True)
    best_cls = ranked_classes[0][1]
    root = session.roots[-1] if session.roots else tk.Tk()
    app = best_cls(root)
    return root, app


def _load_candidate(code_path: Path, session: _HeadlessTkSession) -> Tuple[Optional[_AppDriver], Optional[str]]:
    """Safely parse and execute `candidate_game.py` inside the worker subprocess with scrubbed `sys.argv`."""
    if not code_path.exists() or not code_path.is_file():
        return None, f"Candidate file not found: {code_path}"

    source = code_path.read_text(encoding="utf-8", errors="replace")
    if not source.strip():
        return None, "Candidate file is empty."

    try:
        ast.parse(source, filename=str(code_path))
    except SyntaxError as exc:
        return None, f"SyntaxError at line {exc.lineno}: {exc.msg}"

    session.install()
    ns: Dict[str, Any] = {"__name__": "__main__", "__file__": str(code_path)}
    saved_argv = list(sys.argv)
    sys.argv = [str(code_path)]
    try:
        try:
            compiled = compile(source, str(code_path), "exec")
            exec(compiled, ns)
        except SystemExit as exc:
            if exc.code not in (None, 0):
                return None, f"Candidate exited with code {exc.code}"
        except Exception:
            return None, redact_secrets(traceback.format_exc().strip())

        root = session.roots[-1] if session.roots else None
        app = _discover_app_instance(ns)

        if root is None and app is None:
            main_fn = ns.get("main")
            if callable(main_fn):
                try:
                    main_fn()
                    root = session.roots[-1] if session.roots else None
                    app = _discover_app_instance(ns)
                except Exception:
                    return None, redact_secrets(traceback.format_exc().strip())

        if root is None and app is None:
            try:
                root, app = _try_instantiate_app_class(ns, session)
            except Exception:
                return None, redact_secrets(traceback.format_exc().strip())

        if root is None and app is not None:
            import tkinter as tk
            if isinstance(app, tk.Tk):
                root = app
            else:
                root = getattr(app, "root", None) or getattr(app, "master", None)

        driver = _AppDriver(session=session, root=root, app=app, namespace=ns)
        driver.update()
        return driver, None
    finally:
        sys.argv = saved_argv


# ---------------------------------------------------------------------------
# Spec-Driven Per-Task Behavioral Adapters (derived strictly from `eval/tasks.py`)
# ---------------------------------------------------------------------------

def _bbox_center(item: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    c = item.get("coords") or []
    if len(c) >= 4:
        return ((c[0] + c[2]) / 2.0, (c[1] + c[3]) / 2.0)
    if len(c) == 2:
        return (c[0], c[1])
    b = item.get("bbox")
    if b and len(b) >= 4:
        return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)
    return None


def _maybe_start_mode(driver: _AppDriver) -> None:
    """If an app displays a Start / Play / 2P / 1P launch button before gameplay, click it."""
    start_btn = driver.find_button([r"\b(start|play|begin|2\s*player|1\s*player|vs\s*ai|launch)\b"])
    if start_btn is not None:
        driver.click_button(start_btn)
        driver.flush_scheduled(max_callbacks=3)


def _identify_pong_entities(
    items: Sequence[Dict[str, Any]],
    width: float,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Locate `(left_paddle, right_paddle, ball)` on a Pong canvas without coupling to variable names."""
    shapes = [
        it for it in items
        if it["type"] in ("rectangle", "oval", "polygon") and len(it["coords"]) >= 4
    ]
    if len(shapes) < 3:
        return None, None, None

    ovals = [it for it in shapes if it["type"] == "oval"]
    if ovals:
        ball = min(ovals, key=lambda it: abs((it["coords"][2] - it["coords"][0]) * (it["coords"][3] - it["coords"][1])))
    else:
        # Smallest near-square interior shape
        ball = min(
            shapes,
            key=lambda it: (
                abs((it["coords"][2] - it["coords"][0]) - (it["coords"][3] - it["coords"][1])),
                (it["coords"][2] - it["coords"][0]) * (it["coords"][3] - it["coords"][1]),
            ),
        )

    non_ball = [
        it for it in shapes
        if it["id"] != ball["id"]
        # Exclude full-height thin center divider lines in the middle 20% of the arena
        and not (
            0.42 * width <= ((it["coords"][0] + it["coords"][2]) / 2.0) <= 0.58 * width
            and (it["coords"][3] - it["coords"][1]) > 0.75 * 400
        )
    ]
    if len(non_ball) < 2:
        non_ball = [it for it in shapes if it["id"] != ball["id"]]
    if len(non_ball) < 2:
        return None, None, ball

    left_paddle = min(non_ball, key=lambda it: (it["coords"][0] + it["coords"][2]) / 2.0)
    right_paddle = max(
        (it for it in non_ball if it["id"] != left_paddle["id"]),
        key=lambda it: (it["coords"][0] + it["coords"][2]) / 2.0,
    )
    return left_paddle, right_paddle, ball


def _item_coords_by_id(driver: _AppDriver, canvas: Any, item_id: Optional[int]) -> Optional[Tuple[float, ...]]:
    if item_id is None:
        return None
    for it in driver.canvas_items(canvas):
        if it["id"] == item_id:
            return tuple(round(v, 2) for v in it["coords"])
    return None


def _eval_pong(driver: _AppDriver) -> Tuple[bool, List[PlayabilityCheck], List[PlayabilityCheck], Dict[str, Any]]:
    _maybe_start_mode(driver)
    canvas = driver.primary_canvas()
    items = driver.canvas_items(canvas)
    shapes = [it for it in items if it["type"] in ("rectangle", "oval", "polygon")]
    if canvas is None or len(shapes) < 3:
        return False, [], [], {"reason": f"Expected playfield canvas with >=3 shapes (paddles + ball), found {len(shapes)}."}

    w = float(canvas.winfo_width() or 600)
    h = float(canvas.winfo_height() or 400)
    left_p, right_p, ball = _identify_pong_entities(items, w)
    left_id = left_p["id"] if left_p else None
    right_id = right_p["id"] if right_p else None
    ball_id = ball["id"] if ball else None

    interaction_checks: List[PlayabilityCheck] = []
    rules_checks: List[PlayabilityCheck] = []

    # 1. Player 1 paddle must itself move (not confounded by ball motion)
    p1_before = _item_coords_by_id(driver, canvas, left_id)
    p2_before_initial = _item_coords_by_id(driver, canvas, right_id)
    driver.hold_key_and_tick("s", frames=6)
    p1_mid = _item_coords_by_id(driver, canvas, left_id)
    driver.hold_key_and_tick("w", frames=3)
    p1_after = _item_coords_by_id(driver, canvas, left_id)
    p1_moved = (p1_before is not None) and (p1_mid != p1_before or p1_after != p1_before)
    if not p1_moved:
        # 1P mode might bind Up/Down to the player's paddle
        driver.hold_key_and_tick("Down", frames=6)
        p1_alt = _item_coords_by_id(driver, canvas, left_id)
        p2_alt = _item_coords_by_id(driver, canvas, right_id)
        p1_moved = (p1_before is not None and p1_alt != p1_before) or (p2_before_initial is not None and p2_alt != p2_before_initial)

    interaction_checks.append(PlayabilityCheck(
        name="paddle_controls_and_movement",
        stage="interaction",
        passed=p1_moved,
        detail="Player paddle coordinates updated in response to keyboard controls."
        if p1_moved
        else "Player paddle coordinates remained static on w/s and Up/Down input.",
    ))

    # 2. Second paddle must respond to Up/Down (2P) OR track the ball autonomously (1P AI)
    p2_before = _item_coords_by_id(driver, canvas, right_id)
    driver.hold_key_and_tick("Down", frames=6)
    p2_mid = _item_coords_by_id(driver, canvas, right_id)
    driver.hold_key_and_tick("Up", frames=3)
    p2_after = _item_coords_by_id(driver, canvas, right_id)
    p2_moved = (p2_before is not None) and (p2_mid != p2_before or p2_after != p2_before)
    if not p2_moved and p2_before is not None:
        # Allow additional frames for AI tracking if in 1P vs AI mode
        driver.tick(frames=18)
        p2_ai = _item_coords_by_id(driver, canvas, right_id)
        p2_moved = p2_ai != p2_before

    interaction_checks.append(PlayabilityCheck(
        name="second_paddle_or_ai_loop",
        stage="interaction",
        passed=p2_moved,
        detail="Opposing paddle moved via Up/Down controls or AI tracking."
        if p2_moved
        else "Opposing paddle remained completely static across Up/Down input and AI frames.",
    ))

    # 3. Ball motion, paddle bounds, and genuine paddle-bounce OR goal-scoring rule
    ball_before = _item_coords_by_id(driver, canvas, ball_id)
    score_text_before = driver.snapshot_text()
    paddle_reflection_seen = False
    goal_or_serve_reset_seen = False
    prev_ball_cx: Optional[float] = None
    prev_dx: Optional[float] = None

    lp_coords = _item_coords_by_id(driver, canvas, left_id)
    rp_coords = _item_coords_by_id(driver, canvas, right_id)
    left_inner_x = lp_coords[2] if lp_coords and len(lp_coords) >= 4 else 40.0
    right_inner_x = rp_coords[0] if rp_coords and len(rp_coords) >= 4 else (w - 40.0)

    for _ in range(160):
        driver.tick(frames=1)
        cur_b = _item_coords_by_id(driver, canvas, ball_id)
        if cur_b is None or len(cur_b) < 4:
            # Ball recreated on serve reset
            goal_or_serve_reset_seen = True
            _, _, new_ball = _identify_pong_entities(driver.canvas_items(canvas), w)
            ball_id = new_ball["id"] if new_ball else None
            break
        cx = (cur_b[0] + cur_b[2]) / 2.0
        if prev_ball_cx is not None:
            dx = cx - prev_ball_cx
            if abs(dx) > 0.25 * w:
                # Ball teleported back to center serve after passing goal edge
                goal_or_serve_reset_seen = True
            elif prev_dx is not None and (dx * prev_dx < 0):
                # Horizontal velocity reversed: check if it reflected off a paddle inside the arena
                # (rather than bouncing off the raw x<=0 / x>=width outer canvas border like a screensaver)
                if cur_b[0] >= 4.0 and cur_b[0] <= left_inner_x + 18.0:
                    paddle_reflection_seen = True
                elif cur_b[2] <= w - 4.0 and cur_b[2] >= right_inner_x - 18.0:
                    paddle_reflection_seen = True
            if dx != 0.0:
                prev_dx = dx
        prev_ball_cx = cx
        if driver.snapshot_text() != score_text_before:
            goal_or_serve_reset_seen = True
        if paddle_reflection_seen or goal_or_serve_reset_seen:
            break

    ball_after = _item_coords_by_id(driver, canvas, ball_id)
    ball_moved = (ball_before is not None) and (ball_after != ball_before or goal_or_serve_reset_seen)
    out_of_bounds_paddles = [
        it["id"]
        for it in driver.canvas_items(canvas)
        if it["id"] in (left_id, right_id)
        and len(it["coords"]) >= 4
        and (it["coords"][3] < -20 or it["coords"][1] > h + 20)
    ]

    rules_checks.append(PlayabilityCheck(
        name="ball_motion_and_paddle_or_goal_rules",
        stage="rules",
        passed=ball_moved and (not out_of_bounds_paddles) and (paddle_reflection_seen or goal_or_serve_reset_seen),
        detail=(
            f"Ball animated with valid Pong rules (paddle_bounce={paddle_reflection_seen}, "
            f"score_or_serve_reset={goal_or_serve_reset_seen})."
        )
        if (ball_moved and not out_of_bounds_paddles and (paddle_reflection_seen or goal_or_serve_reset_seen))
        else (
            f"Missing Pong collision/scoring rule or static/OOB entities "
            f"(ball_moved={ball_moved}, paddle_bounce={paddle_reflection_seen}, "
            f"goal_or_serve={goal_or_serve_reset_seen}, oob={out_of_bounds_paddles})."
        ),
    ))

    has_score_indicator = bool(re.search(r"\d", driver.snapshot_text()))
    rules_checks.append(PlayabilityCheck(
        name="score_display_present",
        stage="rules",
        passed=has_score_indicator,
        detail="Numeric score/status indicator detected." if has_score_indicator else "No numeric score indicator found.",
    ))

    reset_ok = driver.trigger_reset()
    driver.tick(frames=2)
    rules_checks.append(PlayabilityCheck(
        name="reset_match_state",
        stage="rules",
        passed=reset_ok and len(driver.canvas_items(canvas)) >= 3,
        detail="Reset control executed cleanly and preserved playfield entities." if reset_ok else "Reset control failed or missing.",
    ))

    return True, interaction_checks, rules_checks, {"shape_count": len(shapes)}


def _eval_calculator(driver: _AppDriver) -> Tuple[bool, List[PlayabilityCheck], List[PlayabilityCheck], Dict[str, Any]]:
    digit_btns = {d: driver.find_button([d], exact=True) for d in "0123456789"}
    found_digits = sum(1 for b in digit_btns.values() if b is not None)
    has_entry = len(driver.entries()) > 0
    has_key_bindings = bool(driver.session.widget_bindings or driver.session.global_bindings)

    if found_digits < 5 and not has_entry and not has_key_bindings:
        return False, [], [], {"reason": f"No calculator keypad ({found_digits}/10 digits), expression entry, or key bindings found."}

    def _press_token(tok: str) -> bool:
        aliases = {
            "*": ["*", "×", "x", "X"],
            "/": ["/", "÷"],
            "-": ["-", "−"],
            "=": ["=", "Enter"],
            "C": ["C", "AC", "CE", "Clear", "Reset"],
        }
        for c in aliases.get(tok, [tok]):
            btn = driver.find_button([c], exact=True)
            if btn is not None and driver.click_button(btn):
                return True
        if tok == "=":
            return driver.press_key("Return", char="\r")
        if tok == "C":
            return driver.press_key("Escape", char="")
        if has_entry:
            try:
                driver.entries()[0].insert("end", tok)
                driver.update()
                return True
            except Exception:
                pass
        return driver.press_key(tok, char=tok)

    def _eval_expr_tokens(tokens: Sequence[str]) -> str:
        _press_token("C")
        if found_digits < 5 and has_entry:
            expr = "".join(t for t in tokens if t != "=")
            driver.set_entry_and_submit(expr)
        else:
            for t in tokens:
                _press_token(t)
        return driver.snapshot_text()

    interaction_checks: List[PlayabilityCheck] = []
    rules_checks: List[PlayabilityCheck] = []

    _press_token("C")
    _press_token("1")
    _press_token("2")
    disp_12 = driver.snapshot_text()
    interaction_checks.append(PlayabilityCheck(
        name="digit_entry_updates_display",
        stage="interaction",
        passed="12" in disp_12,
        detail="Display reflects entered digits '12'." if "12" in disp_12 else f"Expected '12' in display, saw: {disp_12[:120]!r}",
    ))

    _press_token("C")
    for ch in ("1", ".", "5", ".", "2"):
        _press_token(ch)
    dec_text = driver.snapshot_text()
    dec_ok = ("1.5.2" not in dec_text) and ("1.5" in dec_text or "1.52" in dec_text)
    interaction_checks.append(PlayabilityCheck(
        name="decimal_validation",
        stage="interaction",
        passed=dec_ok,
        detail="Multiple decimal points in one operand prevented." if dec_ok else f"Unexpected decimal state: {dec_text[:120]!r}",
    ))

    add_text = _eval_expr_tokens(("7", "+", "5", "="))
    add_ok = bool(re.search(r"\b12(?:\.0+)?\b", add_text))
    rules_checks.append(PlayabilityCheck(
        name="arithmetic_addition",
        stage="rules",
        passed=add_ok,
        detail="7 + 5 evaluated to 12." if add_ok else f"Expected 12 after 7+5=, saw: {add_text[:120]!r}",
    ))

    mul_text = _eval_expr_tokens(("6", "*", "4", "="))
    mul_ok = bool(re.search(r"\b24(?:\.0+)?\b", mul_text))
    rules_checks.append(PlayabilityCheck(
        name="arithmetic_multiplication",
        stage="rules",
        passed=mul_ok,
        detail="6 * 4 evaluated to 24." if mul_ok else f"Expected 24 after 6*4=, saw: {mul_text[:120]!r}",
    ))

    errs_before = len(driver.session.callback_errors)
    div0_text = _eval_expr_tokens(("8", "/", "0", "="))
    no_crash = len(driver.session.callback_errors) == errs_before
    div0_flagged = bool(re.search(r"(err|zero|div|undef|nan|inf|cannot|invalid|∞)", div0_text, re.IGNORECASE))
    rec_text = _eval_expr_tokens(("3", "+", "2", "="))
    recovered = bool(re.search(r"\b5(?:\.0+)?\b", rec_text))
    rules_checks.append(PlayabilityCheck(
        name="division_by_zero_and_recovery",
        stage="rules",
        passed=no_crash and div0_flagged and recovered,
        detail="Division by zero showed clear error state without crashing and recovered on Clear."
        if (no_crash and div0_flagged and recovered)
        else f"no_crash={no_crash}, div0_flagged={div0_flagged}, recovered={recovered}",
    ))

    return True, interaction_checks, rules_checks, {"found_digits": found_digits, "has_entry": has_entry}


def _eval_hangman(driver: _AppDriver) -> Tuple[bool, List[PlayabilityCheck], List[PlayabilityCheck], Dict[str, Any]]:
    letter_btns = {ch: driver.find_button([ch], exact=True) for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"}
    found_letters = sum(1 for b in letter_btns.values() if b is not None)
    has_entry = len(driver.entries()) > 0
    has_key_bindings = bool(driver.session.widget_bindings or driver.session.global_bindings)
    init_text = driver.snapshot_text()

    if found_letters < 10 and not has_entry and not has_key_bindings:
        return False, [], [], {"reason": f"No Hangman letter buttons ({found_letters}/26), entry field, or key bindings found."}

    def _guess(ch: str) -> bool:
        btn = driver.find_button([ch.upper()], exact=True, include_disabled=True)
        if btn is not None:
            if driver.widget_is_disabled(btn):
                # Disabled letter button inherently prevents duplicate penalty
                return True
            return driver.click_button(btn)
        if has_entry:
            return driver.set_entry_and_submit(ch.upper())
        return driver.press_key(ch.lower(), char=ch.lower())

    def _extract_attempts_from_ui() -> Optional[Tuple[int, ...]]:
        txt = driver.snapshot_text()
        m = re.search(
            r"(?:attempts|lives|remaining|left|tries|mistakes|wrong|errors|chances)[^\d]{0,14}(\d+)(?:\s*/\s*(\d+))?",
            txt,
            re.IGNORECASE,
        )
        if m:
            return (int(m.group(1)), int(m.group(2))) if m.group(2) else (int(m.group(1)),)
        m_frac = re.search(r"\b(\d+)\s*/\s*(\d+)\b", txt)
        if m_frac:
            return (int(m_frac.group(1)), int(m_frac.group(2)))
        return None

    interaction_checks: List[PlayabilityCheck] = []
    rules_checks: List[PlayabilityCheck] = []

    has_mask = bool(re.search(r"(_|•|\*|\b-\s+-)", init_text))
    interaction_checks.append(PlayabilityCheck(
        name="masked_word_displayed",
        stage="interaction",
        passed=has_mask,
        detail="Masked word slots rendered on initial screen." if has_mask else f"No masked word slots found in: {init_text[:120]!r}",
    ))

    att_initial = _extract_attempts_from_ui()
    canvas_initial_len = len(driver.canvas_items())
    before_guess = driver.snapshot_text()
    _guess("E")
    _guess("A")

    # Find an actual miss letter among rare consonants so duplicate-miss penalty is genuinely tested
    probe_letter = "Z"
    for cand in ("Z", "Q", "X", "J", "V"):
        pre_att = _extract_attempts_from_ui()
        pre_canvas_len = len(driver.canvas_items())
        _guess(cand)
        post_att = _extract_attempts_from_ui()
        post_canvas_len = len(driver.canvas_items())
        probe_letter = cand
        if (pre_att is not None and post_att != pre_att) or (post_canvas_len > pre_canvas_len):
            break

    after_guess = driver.snapshot_text()
    interaction_checks.append(PlayabilityCheck(
        name="letter_guesses_update_state",
        stage="interaction",
        passed=(after_guess != before_guess),
        detail="Submitting letter guesses updated observable game state."
        if after_guess != before_guess
        else "No UI change after guessing letters.",
    ))

    # Non-vacuous duplicate guess check: either explicit attempt counter stays identical
    # OR (if no numeric attempt counter is rendered) canvas gallows segments & numeric tokens do not advance.
    att_before_dup = _extract_attempts_from_ui()
    canvas_before_dup = driver.canvas_signature()
    nums_before_dup = re.findall(r"\d+", driver.snapshot_text())
    _guess(probe_letter)
    att_after_dup = _extract_attempts_from_ui()
    canvas_after_dup = driver.canvas_signature()
    nums_after_dup = re.findall(r"\d+", driver.snapshot_text())

    if att_before_dup is not None:
        dup_ok = (att_after_dup == att_before_dup)
        dup_detail = f"Duplicate guess '{probe_letter}' kept attempts unchanged ({att_before_dup} -> {att_after_dup})."
    else:
        dup_ok = (after_guess != before_guess) and (canvas_after_dup == canvas_before_dup) and (nums_after_dup == nums_before_dup)
        dup_detail = f"Duplicate guess '{probe_letter}' did not advance hangman figure or numeric counters."

    rules_checks.append(PlayabilityCheck(
        name="duplicate_guess_no_double_penalty",
        stage="rules",
        passed=dup_ok,
        detail=dup_detail,
    ))

    errs_before = len(driver.session.callback_errors)
    if has_entry:
        driver.set_entry_and_submit("1")
    else:
        driver.press_key("1", char="1")
    invalid_ok = len(driver.session.callback_errors) == errs_before
    rules_checks.append(PlayabilityCheck(
        name="invalid_input_safe",
        stage="rules",
        passed=invalid_ok,
        detail="Non-alphabetic input ignored safely without errors." if invalid_ok else "Callback error on invalid input '1'.",
    ))

    # Disallow generic 'r' letter typing as a fake reset in Hangman!
    reset_ok = driver.trigger_reset(allow_letter_r=False)
    after_reset_text = driver.snapshot_text()
    att_after_reset = _extract_attempts_from_ui()
    has_mask_after = bool(re.search(r"(_|•|\*|\b-\s+-)", after_reset_text))
    attempts_restored = (
        (att_initial is None or att_after_reset == att_initial)
        and len(driver.canvas_items()) <= max(canvas_initial_len, 1) + 2
    )
    rules_checks.append(PlayabilityCheck(
        name="new_round_reset",
        stage="rules",
        passed=reset_ok and has_mask_after and attempts_restored,
        detail="New word/round reset restored masked word and initial attempts."
        if (reset_ok and has_mask_after and attempts_restored)
        else f"Reset failed or did not restore initial state (reset_ok={reset_ok}, att={att_initial}->{att_after_reset}).",
    ))

    return True, interaction_checks, rules_checks, {"found_letters": found_letters, "has_entry": has_entry}


def _eval_simon(driver: _AppDriver) -> Tuple[bool, List[PlayabilityCheck], List[PlayabilityCheck], Dict[str, Any]]:
    control_rx = re.compile(r"\b(start|play|begin|reset|restart|replay|strict|relax|pace|mode|quit|new)\b", re.IGNORECASE)
    label_rx = re.compile(r"\b(red|green|blue|yellow|pad\s*[1-4]|zone\s*[1-4]|[1-4])\b", re.IGNORECASE)
    color_bgs = {"red", "green", "blue", "yellow", "#ff0000", "#00ff00", "#0000ff", "#ffff00"}

    zone_btns: List[Any] = []
    for b in driver.buttons():
        txt = driver.widget_text(b).strip()
        if control_rx.search(txt):
            continue
        bg = driver.widget_bg(b)
        if label_rx.search(txt) or bg in color_bgs or (bg and bg not in ("systembuttonface", "#f0f0f0", "#d9d9d9", "white", "black", "gray", "grey")):
            zone_btns.append(b)

    canvas = driver.primary_canvas()
    canvas_shapes = [it for it in driver.canvas_items(canvas) if it["type"] in ("rectangle", "oval", "polygon")]

    if len(zone_btns) < 4 and len(canvas_shapes) < 4:
        return False, [], [], {"reason": f"Expected >=4 distinct Simon zones (zone_buttons={len(zone_btns)}, canvas_shapes={len(canvas_shapes)})."}

    interaction_checks: List[PlayabilityCheck] = []
    rules_checks: List[PlayabilityCheck] = []

    pre_start_scheduled = len(driver.session.scheduled_callbacks)
    start_btn = driver.find_button([r"\b(start|play|begin)\b"])
    if start_btn is not None:
        driver.click_button(start_btn)

    errs_before_pb = len(driver.session.callback_errors)
    if len(zone_btns) >= 4:
        driver.click_button(zone_btns[0])
    elif canvas_shapes:
        c0 = _bbox_center(canvas_shapes[0])
        if c0:
            driver.click_canvas(c0[0], c0[1], button=1, item_id=canvas_shapes[0]["id"], tags=canvas_shapes[0]["tags"])

    flushed = driver.flush_scheduled(max_callbacks=24)
    has_playback_timers = (pre_start_scheduled > 0) or (flushed > 0)
    interaction_checks.append(PlayabilityCheck(
        name="four_zones_and_playback",
        stage="interaction",
        passed=(len(driver.session.callback_errors) == errs_before_pb) and has_playback_timers,
        detail=(
            f"Detected {max(len(zone_btns), len(canvas_shapes))} Simon zones with scheduled sequence playback ({flushed} timer steps)."
            if has_playback_timers
            else "Simon zones found, but zero `after(...)` sequence playback timers were scheduled."
        ),
    ))

    def _extract_round_num(text: str) -> Optional[int]:
        m = re.search(r"(?:round|level|stage)[^\d]{0,8}(\d+)", text, re.IGNORECASE)
        return int(m.group(1)) if m else None

    def _press_zone(z_idx: int) -> bool:
        if len(zone_btns) >= 4:
            zb = zone_btns[z_idx % 4]
            if not driver.widget_is_disabled(zb):
                ok = driver.click_button(zb)
                driver.flush_scheduled(max_callbacks=8)
                return ok
            return False
        if len(canvas_shapes) >= 4:
            sh = canvas_shapes[z_idx % 4]
            ctr = _bbox_center(sh)
            if ctr:
                ok = driver.click_canvas(ctr[0], ctr[1], button=1, item_id=sh["id"], tags=sh["tags"])
                driver.flush_scheduled(max_callbacks=8)
                return ok
        return False

    init_round = _extract_round_num(driver.snapshot_text())
    before_click = (driver.snapshot_text(), driver.canvas_signature())
    errs_before_input = len(driver.session.callback_errors)
    clicked_any = False
    for idx in range(4):
        if _press_zone(idx):
            clicked_any = True
            if (driver.snapshot_text(), driver.canvas_signature()) != before_click:
                break
    after_click = (driver.snapshot_text(), driver.canvas_signature())

    interaction_checks.append(PlayabilityCheck(
        name="pad_input_responsive",
        stage="interaction",
        passed=clicked_any and (after_click != before_click) and (len(driver.session.callback_errors) == errs_before_input),
        detail="Zone input produced observable UI/state delta without errors."
        if (clicked_any and after_click != before_click)
        else "Zone clicks produced no observable UI/state change.",
    ))

    has_round_hud = bool(re.search(r"\b(round|score|best|level|length)\b", driver.snapshot_text(), re.IGNORECASE))
    rules_checks.append(PlayabilityCheck(
        name="round_and_score_indicators",
        stage="rules",
        passed=has_round_hud,
        detail="Explicit round/score/best indicator label present." if has_round_hud else "No round/score/best HUD label found.",
    ))

    # Verify genuine Simon sequence validation: repeatedly pressing zone 0 across several steps
    # MUST either mismatch the growing multi-color sequence (triggering Game Over / round end / pad disable)
    # OR complete a round (advancing the round counter). A stateless label-echo stub does neither.
    errs_before_seq = len(driver.session.callback_errors)
    terminal_rx = re.compile(r"\b(game\s*over|wrong|incorrect|failed|fail|lost|miss|ended|length|try\s*again)\b", re.IGNORECASE)
    rule_transition_seen = bool(terminal_rx.search(driver.snapshot_text()))
    cur_round = _extract_round_num(driver.snapshot_text())
    if init_round is not None and cur_round is not None and cur_round > init_round:
        rule_transition_seen = True

    for z in (0, 0, 1, 2, 3, 0, 1, 1):
        if rule_transition_seen:
            break
        _press_zone(z)
        snap = driver.snapshot_text()
        new_round = _extract_round_num(snap)
        all_disabled = len(zone_btns) >= 4 and all(driver.widget_is_disabled(b) for b in zone_btns[:4])
        if terminal_rx.search(snap) or all_disabled or (init_round is not None and new_round is not None and new_round > init_round):
            rule_transition_seen = True
            break

    rules_checks.append(PlayabilityCheck(
        name="input_validation_and_transitions",
        stage="rules",
        passed=(len(driver.session.callback_errors) == errs_before_seq) and rule_transition_seen,
        detail="Sequence validation triggered round advancement or wrong-press termination."
        if rule_transition_seen
        else "Pressing zone sequences neither advanced the round nor triggered wrong-input termination.",
    ))

    reset_ok = driver.trigger_reset()
    driver.flush_scheduled(max_callbacks=12)
    rules_checks.append(PlayabilityCheck(
        name="reset_or_replay_round",
        stage="rules",
        passed=reset_ok and (len(driver.session.callback_errors) == 0),
        detail="Reset/replay control executed cleanly." if reset_ok else "Reset control missing or failed.",
    ))

    return True, interaction_checks, rules_checks, {"zone_buttons": len(zone_btns), "canvas_shapes": len(canvas_shapes)}


def _eval_breakout(driver: _AppDriver) -> Tuple[bool, List[PlayabilityCheck], List[PlayabilityCheck], Dict[str, Any]]:
    _maybe_start_mode(driver)
    canvas = driver.primary_canvas()
    items = driver.canvas_items(canvas)
    shapes = [it for it in items if it["type"] in ("rectangle", "oval", "polygon") and len(it["coords"]) >= 4]
    if canvas is None or len(shapes) < 5:
        return False, [], [], {"reason": f"Expected Breakout canvas with paddle+ball+bricks (>=5 shapes), found {len(shapes)}."}

    w = float(canvas.winfo_width() or 600)
    h = float(canvas.winfo_height() or 400)
    ovals = [it for it in shapes if it["type"] == "oval"]
    ball_item = ovals[0] if ovals else min(shapes, key=lambda it: (it["coords"][2] - it["coords"][0]) * (it["coords"][3] - it["coords"][1]))
    non_ball = [it for it in shapes if it["id"] != ball_item["id"]]
    paddle_item = max(non_ball, key=lambda it: (it["coords"][1] + it["coords"][3]) / 2.0)
    paddle_id = paddle_item["id"]
    ball_id = ball_item["id"]
    initial_shape_count = len(shapes)

    interaction_checks: List[PlayabilityCheck] = []
    rules_checks: List[PlayabilityCheck] = []

    # 1. Verify bottom paddle coordinates themselves move horizontally (not confounded by ball motion)
    p_before = _item_coords_by_id(driver, canvas, paddle_id)
    driver.hold_key_and_tick("Right", frames=6)
    p_mid = _item_coords_by_id(driver, canvas, paddle_id)
    driver.hold_key_and_tick("Left", frames=3)
    p_after = _item_coords_by_id(driver, canvas, paddle_id)
    moved = (p_before is not None) and (p_mid != p_before or p_after != p_before)
    if not moved:
        driver.hold_key_and_tick("d", frames=6)
        p_d = _item_coords_by_id(driver, canvas, paddle_id)
        driver.hold_key_and_tick("a", frames=3)
        moved = (p_before is not None) and (p_d != p_before)
    if not moved:
        driver.move_pointer_canvas(min(w - 40, 440), h - 30)
        driver.tick(frames=3)
        moved = (p_before is not None) and (_item_coords_by_id(driver, canvas, paddle_id) != p_before)

    interaction_checks.append(PlayabilityCheck(
        name="paddle_horizontal_controls",
        stage="interaction",
        passed=moved,
        detail="Bottom paddle moved horizontally in response to controls."
        if moved
        else "Bottom paddle coordinates did not move on Left/Right, a/d, or pointer motion.",
    ))

    # 2. Ball motion + genuine brick collision / life-loss rule
    b_before = _item_coords_by_id(driver, canvas, ball_id)
    hud_before = driver.snapshot_text()
    driver.tick(frames=8)
    if _item_coords_by_id(driver, canvas, ball_id) == b_before:
        driver.press_key("space", char=" ")
        driver.tick(frames=12)

    b_after_launch = _item_coords_by_id(driver, canvas, ball_id)
    ball_moved = (b_before is not None) and (b_after_launch != b_before)
    interaction_checks.append(PlayabilityCheck(
        name="ball_continuous_motion",
        stage="interaction",
        passed=ball_moved,
        detail="Ball animated across game ticks." if ball_moved else "Ball remained static across game ticks.",
    ))

    brick_or_life_event = False
    for _ in range(160):
        driver.tick(frames=1)
        cur_shapes = [
            it for it in driver.canvas_items(canvas)
            if it["type"] in ("rectangle", "oval", "polygon") and len(it["coords"]) >= 4
        ]
        if len(cur_shapes) < initial_shape_count or driver.snapshot_text() != hud_before:
            brick_or_life_event = True
            break

    p_cur = _item_coords_by_id(driver, canvas, paddle_id)
    paddle_in_bounds = p_cur is not None and p_cur[2] >= -20 and p_cur[0] <= w + 20
    rules_checks.append(PlayabilityCheck(
        name="brick_collision_lives_and_bounds",
        stage="rules",
        passed=paddle_in_bounds and brick_or_life_event and (len(driver.session.callback_errors) == 0),
        detail="Brick destruction or score/life state transition verified within arena bounds."
        if (paddle_in_bounds and brick_or_life_event)
        else f"No brick removal or score/lives change across 160 frames (paddle_in_bounds={paddle_in_bounds}).",
    ))

    has_hud = bool(re.search(r"\b(score|lives|balls|bricks|wave|level)\b", driver.snapshot_text(), re.IGNORECASE))
    rules_checks.append(PlayabilityCheck(
        name="score_and_lives_hud",
        stage="rules",
        passed=has_hud,
        detail="Score/lives HUD present." if has_hud else "No score/lives HUD text found.",
    ))

    reset_ok = driver.trigger_reset()
    driver.tick(frames=2)
    restored_shapes = [
        it for it in driver.canvas_items(canvas)
        if it["type"] in ("rectangle", "oval", "polygon")
    ]
    rules_checks.append(PlayabilityCheck(
        name="reset_restores_bricks",
        stage="rules",
        passed=reset_ok and len(restored_shapes) >= initial_shape_count,
        detail="Reset restored full Breakout brick wave."
        if (reset_ok and len(restored_shapes) >= initial_shape_count)
        else f"Reset failed or did not restore bricks ({len(restored_shapes)}/{initial_shape_count}).",
    ))

    return True, interaction_checks, rules_checks, {"shape_count": len(shapes)}


def _eval_tic_tac_toe(driver: _AppDriver) -> Tuple[bool, List[PlayabilityCheck], List[PlayabilityCheck], Dict[str, Any]]:
    control_rx = re.compile(r"\b(reset|restart|new|mode|player|ai|cpu|computer|score|quit|exit|2p|1p)\b", re.IGNORECASE)
    cell_btns = [b for b in driver.buttons() if not control_rx.search(driver.widget_text(b))]
    canvas = driver.primary_canvas()

    use_buttons = len(cell_btns) >= 9
    use_canvas = (not use_buttons) and (canvas is not None) and bool(
        driver.session.widget_bindings.get((id(canvas), "<Button-1>"))
        or driver.session.canvas_tag_bindings
    )
    if not use_buttons and not use_canvas:
        return False, [], [], {"reason": f"Expected 9 Tic-Tac-Toe cell buttons or clickable 3x3 canvas, found {len(cell_btns)} buttons."}

    interaction_checks: List[PlayabilityCheck] = []
    rules_checks: List[PlayabilityCheck] = []

    if use_buttons:
        board_btns = cell_btns[:9]
        driver.click_button(board_btns[0])
        driver.flush_scheduled(max_callbacks=4)
        mark0 = driver.widget_text(board_btns[0]).strip().upper()
        placed_ok = mark0 in ("X", "O")
        interaction_checks.append(PlayabilityCheck(
            name="click_places_mark",
            stage="interaction",
            passed=placed_ok,
            detail=f"Cell 0 marked '{mark0}'." if placed_ok else f"Expected 'X' or 'O' on cell 0, got {mark0!r}.",
        ))

        driver.click_button(board_btns[0])
        driver.flush_scheduled(max_callbacks=4)
        mark0_after = driver.widget_text(board_btns[0]).strip().upper()
        rules_checks.append(PlayabilityCheck(
            name="occupied_cell_protected",
            stage="rules",
            passed=placed_ok and (mark0_after == mark0),
            detail=f"Occupied cell 0 preserved mark '{mark0_after}'." if mark0_after == mark0 else f"Cell 0 changed from '{mark0}' to '{mark0_after}'.",
        ))

        for b in board_btns[1:]:
            if not driver.widget_text(b).strip() and not driver.widget_is_disabled(b):
                driver.click_button(b)
                driver.flush_scheduled(max_callbacks=4)

        marks = [driver.widget_text(b).strip().upper() for b in board_btns]
        status_txt = driver.snapshot_text()
        interaction_checks.append(PlayabilityCheck(
            name="alternating_turns_fill_board",
            stage="interaction",
            passed=("X" in marks and "O" in marks),
            detail=f"Both X and O marks placed: {marks}",
        ))
        terminal_detected = bool(re.search(r"(win|won|draw|tie|over)", status_txt, re.IGNORECASE))
        rules_checks.append(PlayabilityCheck(
            name="win_or_draw_detection",
            stage="rules",
            passed=terminal_detected,
            detail="Win/draw terminal state announced." if terminal_detected else f"No win/draw message found in: {status_txt[:140]!r}",
        ))

        reset_ok = driver.trigger_reset()
        marks_after_reset = [driver.widget_text(b).strip() for b in board_btns]
        cleared = all(m == "" for m in marks_after_reset)
        rules_checks.append(PlayabilityCheck(
            name="new_round_clears_board",
            stage="rules",
            passed=reset_ok and cleared,
            detail="Board cleared on new round/reset." if cleared else f"Board not empty after reset: {marks_after_reset}",
        ))
        return True, interaction_checks, rules_checks, {"mode": "buttons", "cell_buttons": len(board_btns)}

    w = float(canvas.winfo_width() or 300)
    h = float(canvas.winfo_height() or 300)
    centers = [((c + 0.5) * w / 3.0, (r + 0.5) * h / 3.0) for r in range(3) for c in range(3)]
    before_sig = driver.canvas_signature()
    driver.click_canvas(*centers[0], button=1)
    driver.flush_scheduled(max_callbacks=4)
    after_first = driver.canvas_signature()
    interaction_checks.append(PlayabilityCheck(
        name="click_places_mark",
        stage="interaction",
        passed=(after_first != before_sig),
        detail="Canvas click placed mark on cell (0,0)." if after_first != before_sig else "Canvas unchanged after click.",
    ))
    driver.click_canvas(*centers[0], button=1)
    driver.flush_scheduled(max_callbacks=4)
    rules_checks.append(PlayabilityCheck(
        name="occupied_cell_protected",
        stage="rules",
        passed=(driver.canvas_signature() == after_first),
        detail="Re-clicking occupied canvas cell did not alter board.",
    ))
    for cx, cy in centers[1:]:
        driver.click_canvas(cx, cy, button=1)
        driver.flush_scheduled(max_callbacks=4)
    interaction_checks.append(PlayabilityCheck(
        name="alternating_turns_fill_board",
        stage="interaction",
        passed=(driver.canvas_signature() != after_first),
        detail="Subsequent clicks progressed canvas board state.",
    ))
    rules_checks.append(PlayabilityCheck(
        name="win_or_draw_detection",
        stage="rules",
        passed=bool(re.search(r"(win|won|draw|tie|over)", driver.snapshot_text(), re.IGNORECASE)),
        detail="Win/draw status detected on canvas Tic-Tac-Toe.",
    ))
    reset_ok = driver.trigger_reset()
    rules_checks.append(PlayabilityCheck(
        name="new_round_clears_board",
        stage="rules",
        passed=reset_ok,
        detail="Reset executed cleanly.",
    ))
    return True, interaction_checks, rules_checks, {"mode": "canvas"}


def _eval_interactive_story(driver: _AppDriver) -> Tuple[bool, List[PlayabilityCheck], List[PlayabilityCheck], Dict[str, Any]]:
    control_rx = re.compile(r"\b(restart|reset|new game|start over|undo|back|quit)\b", re.IGNORECASE)
    choice_btns = [b for b in driver.buttons() if not control_rx.search(driver.widget_text(b))]
    init_text = driver.snapshot_text()
    has_key_choices = bool(driver.session.widget_bindings or driver.session.global_bindings)

    if (len(choice_btns) < 2 and not has_key_choices) or len(init_text.strip()) < 20:
        return False, [], [], {"reason": f"Expected narrative text + >=2 choice controls, found {len(choice_btns)} buttons."}

    interaction_checks: List[PlayabilityCheck] = []
    rules_checks: List[PlayabilityCheck] = []

    has_status = bool(re.search(r"\b(health|hp|energy|power|oxygen|turn|items|inventory|status)\b", init_text, re.IGNORECASE))
    interaction_checks.append(PlayabilityCheck(
        name="scene_and_status_rendered",
        stage="interaction",
        passed=has_status and len(init_text.strip()) >= 20,
        detail=f"Rendered narrative + status indicators with {len(choice_btns)} choice controls.",
    ))

    enabled_choices = [b for b in choice_btns if not driver.widget_is_disabled(b)]
    if enabled_choices:
        clicked = driver.click_button(enabled_choices[0])
    else:
        clicked = driver.press_key("1", char="1")
    after_step1 = driver.snapshot_text()
    interaction_checks.append(PlayabilityCheck(
        name="choice_transitions_state",
        stage="interaction",
        passed=clicked and (after_step1 != init_text),
        detail="Selecting a choice updated scene/status/history." if after_step1 != init_text else "Narrative/status unchanged after choice.",
    ))

    errs_before = len(driver.session.callback_errors)
    distinct_states = {init_text, after_step1}
    for _ in range(5):
        cur_choices = [b for b in driver.buttons() if not control_rx.search(driver.widget_text(b)) and not driver.widget_is_disabled(b)]
        if cur_choices:
            driver.click_button(cur_choices[0])
        else:
            driver.press_key("1", char="1")
        distinct_states.add(driver.snapshot_text())

    rules_checks.append(PlayabilityCheck(
        name="multi_step_branching_stability",
        stage="rules",
        passed=(len(driver.session.callback_errors) == errs_before and len(distinct_states) >= 3),
        detail=f"Traversed {len(distinct_states)} distinct narrative states without errors.",
    ))

    reset_ok = driver.trigger_reset(allow_letter_r=False)
    rules_checks.append(PlayabilityCheck(
        name="restart_resets_story_state",
        stage="rules",
        passed=reset_ok and (driver.snapshot_text() == init_text or len(driver.snapshot_text().strip()) >= 20),
        detail="Restart restored playable initial scene." if reset_ok else "Restart failed.",
    ))

    return True, interaction_checks, rules_checks, {"initial_choice_count": len(choice_btns)}


def _eval_minesweeper(driver: _AppDriver) -> Tuple[bool, List[PlayabilityCheck], List[PlayabilityCheck], Dict[str, Any]]:
    control_rx = re.compile(r"\b(restart|reset|new|flag|mode|smile|face|quit)\b", re.IGNORECASE)
    cell_btns = [b for b in driver.buttons() if not control_rx.search(driver.widget_text(b))]
    canvas = driver.primary_canvas()
    use_buttons = len(cell_btns) >= 16
    use_canvas = (not use_buttons) and (canvas is not None) and bool(
        driver.session.widget_bindings.get((id(canvas), "<Button-1>")) or driver.session.canvas_tag_bindings
    )
    if not use_buttons and not use_canvas:
        return False, [], [], {"reason": f"Expected Minesweeper board of >=16 cells (buttons={len(cell_btns)})."}

    interaction_checks: List[PlayabilityCheck] = []
    rules_checks: List[PlayabilityCheck] = []

    if use_buttons:
        init_text = driver.snapshot_text()
        before_cells = [(driver.widget_text(b), driver.widget_is_disabled(b), driver.widget_bg(b)) for b in cell_btns]
        driver.click_button(cell_btns[0])
        after_cells = [(driver.widget_text(b), driver.widget_is_disabled(b), driver.widget_bg(b)) for b in cell_btns]
        after_text = driver.snapshot_text()
        changed_on_first = sum(1 for a, b in zip(before_cells, after_cells) if a != b)
        first_click_changed = (changed_on_first >= 1) or (after_text != init_text)
        lost_on_first = bool(re.search(r"\b(lost|game over|boom|exploded)\b", after_text, re.IGNORECASE))

        interaction_checks.append(PlayabilityCheck(
            name="first_reveal_updates_board",
            stage="interaction",
            passed=first_click_changed,
            detail=f"First cell reveal updated {changed_on_first} cell(s)." if first_click_changed else "Board unchanged after first reveal.",
        ))
        rules_checks.append(PlayabilityCheck(
            name="first_click_always_safe",
            stage="rules",
            passed=first_click_changed and not lost_on_first,
            detail="First reveal was safe (no move-1 loss)." if not lost_on_first else "Player lost on move 1.",
        ))

        target_flag_btn = next(
            (b for b in reversed(cell_btns) if not driver.widget_is_disabled(b) and driver.widget_text(b).strip() == ""),
            None,
        )
        flag_protected = False
        if target_flag_btn is not None:
            before_flag = (driver.widget_text(target_flag_btn).strip(), driver.widget_bg(target_flag_btn))
            driver.click_widget(target_flag_btn, button=3)
            after_flag = (driver.widget_text(target_flag_btn).strip(), driver.widget_bg(target_flag_btn))
            if after_flag == before_flag:
                flag_mode_btn = driver.find_button([r"\bflag\b"])
                if flag_mode_btn is not None:
                    driver.click_button(flag_mode_btn)
                    driver.click_button(target_flag_btn)
                    after_flag = (driver.widget_text(target_flag_btn).strip(), driver.widget_bg(target_flag_btn))
                    driver.click_button(flag_mode_btn)
            if after_flag != before_flag:
                driver.click_button(target_flag_btn)
                after_reveal_try = (driver.widget_text(target_flag_btn).strip(), driver.widget_bg(target_flag_btn))
                flag_protected = (after_reveal_try == after_flag) and (not driver.widget_is_disabled(target_flag_btn))
                # Unflag so board probing below can inspect remaining cells cleanly
                driver.click_widget(target_flag_btn, button=3)

        rules_checks.append(PlayabilityCheck(
            name="flag_toggle_and_protection",
            stage="rules",
            passed=flag_protected,
            detail="Flagging unrevealed cell protected it from accidental reveal."
            if flag_protected
            else "Flag toggle or reveal protection did not trigger.",
        ))

        # Verify real Minesweeper mechanics (flood-fill cascade, varied neighbor counts, or mine/win termination)
        flood_fill_seen = changed_on_first > 1
        terminal_seen = False
        for b in cell_btns[1:]:
            if terminal_seen:
                break
            if driver.widget_is_disabled(b) or driver.widget_text(b).strip() != "":
                continue
            snap_before = [(driver.widget_text(x), driver.widget_is_disabled(x), driver.widget_bg(x)) for x in cell_btns]
            driver.click_button(b)
            snap_after = [(driver.widget_text(x), driver.widget_is_disabled(x), driver.widget_bg(x)) for x in cell_btns]
            delta_cells = sum(1 for s1, s2 in zip(snap_before, snap_after) if s1 != s2)
            if delta_cells > 1:
                flood_fill_seen = True
            if re.search(r"\b(won|win|victory|lost|lose|game\s*over|boom|exploded|mine)\b", driver.snapshot_text(), re.IGNORECASE):
                terminal_seen = True

        distinct_labels = {
            driver.widget_text(b).strip()
            for b in cell_btns
            if driver.widget_is_disabled(b) or driver.widget_text(b).strip() != ""
        }
        genuine_board_logic = flood_fill_seen or terminal_seen or len(distinct_labels) >= 2
        rules_checks.append(PlayabilityCheck(
            name="mines_flood_fill_or_terminal_rules",
            stage="rules",
            passed=genuine_board_logic,
            detail=(
                f"Minesweeper board rules verified (flood_fill={flood_fill_seen}, "
                f"terminal={terminal_seen}, labels={sorted(distinct_labels)[:6]})."
            )
            if genuine_board_logic
            else "Board acted as uniform dummy cells (no mines, no flood-fill, no varied neighbor counts, no win/loss).",
        ))

        reset_ok = driver.trigger_reset()
        rules_checks.append(PlayabilityCheck(
            name="restart_resets_minesweeper",
            stage="rules",
            passed=reset_ok and len(driver.session.callback_errors) == 0,
            detail="Restart reset Minesweeper cleanly." if reset_ok else "Restart failed.",
        ))
        return True, interaction_checks, rules_checks, {"mode": "buttons", "cell_count": len(cell_btns)}

    before_sig = driver.canvas_signature()
    driver.click_canvas(20, 20, button=1)
    after_sig = driver.canvas_signature()
    lost_on_first = bool(re.search(r"\b(lost|game over|boom|exploded)\b", driver.snapshot_text(), re.IGNORECASE))
    interaction_checks.append(PlayabilityCheck(
        name="first_reveal_updates_board",
        stage="interaction",
        passed=(after_sig != before_sig),
        detail="Canvas primary click revealed cell(s).",
    ))
    rules_checks.append(PlayabilityCheck(
        name="first_click_always_safe",
        stage="rules",
        passed=(after_sig != before_sig) and not lost_on_first,
        detail="First canvas reveal was safe.",
    ))
    w = float(canvas.winfo_width() or 270)
    h = float(canvas.winfo_height() or 270)
    before_flag_sig = driver.canvas_signature()
    driver.click_canvas(w - 15, h - 15, button=3)
    flagged_sig = driver.canvas_signature()
    driver.click_canvas(w - 15, h - 15, button=1)
    rules_checks.append(PlayabilityCheck(
        name="flag_toggle_and_protection",
        stage="rules",
        passed=(flagged_sig != before_flag_sig) and (driver.canvas_signature() == flagged_sig),
        detail="Canvas flag toggle protected cell from primary click.",
    ))
    reset_ok = driver.trigger_reset()
    rules_checks.append(PlayabilityCheck(
        name="restart_resets_minesweeper",
        stage="rules",
        passed=reset_ok and len(driver.session.callback_errors) == 0,
        detail="Restart reset canvas Minesweeper cleanly.",
    ))
    return True, interaction_checks, rules_checks, {"mode": "canvas"}


def _eval_game_2048(driver: _AppDriver) -> Tuple[bool, List[PlayabilityCheck], List[PlayabilityCheck], Dict[str, Any]]:
    valid_pow2 = {2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192}

    def _extract_visible_tiles() -> List[int]:
        # Strictly read visible numeric tiles rendered in Tk widgets or Canvas text items
        nums: List[int] = []
        for w in driver.all_widgets():
            t = driver.widget_text(w).strip()
            if re.fullmatch(r"\d+", t) and int(t) in valid_pow2:
                nums.append(int(t))
        for it in driver.canvas_items():
            t = it.get("text", "").strip()
            if re.fullmatch(r"\d+", t) and int(t) in valid_pow2:
                nums.append(int(t))
        return nums

    init_tiles = _extract_visible_tiles()
    init_text = driver.snapshot_text()
    if not driver.has_observable_ui() or len(init_tiles) == 0:
        return False, [], [], {"reason": "No visible 2048 tile widgets or canvas tile numbers rendered."}

    interaction_checks: List[PlayabilityCheck] = []
    rules_checks: List[PlayabilityCheck] = []

    interaction_checks.append(PlayabilityCheck(
        name="initial_tiles_rendered",
        stage="interaction",
        passed=len(init_tiles) >= 2,
        detail=f"Initial visible tiles: {init_tiles}" if len(init_tiles) >= 2 else f"Expected >=2 visible starting tiles, saw {init_tiles}",
    ))

    before_state = (init_tiles, init_text, driver.canvas_signature())
    for key in ("Left", "Down", "Right", "Up", "Left", "Down"):
        driver.press_key(key)
    if (_extract_visible_tiles(), driver.snapshot_text(), driver.canvas_signature()) == before_state:
        for key in ("a", "s", "d", "w"):
            driver.press_key(key, char=key)
    after_tiles = _extract_visible_tiles()
    moved = (after_tiles, driver.snapshot_text(), driver.canvas_signature()) != before_state

    interaction_checks.append(PlayabilityCheck(
        name="directional_moves_update_board",
        stage="interaction",
        passed=moved,
        detail="Visible board updated across directional slide/merge inputs." if moved else "Board unchanged across directional moves.",
    ))

    valid_powers = len(after_tiles) >= 2 and all(v >= 2 and (v & (v - 1)) == 0 for v in after_tiles)
    rules_checks.append(PlayabilityCheck(
        name="valid_tile_merges_and_powers",
        stage="rules",
        passed=valid_powers,
        detail="All visible tiles remain valid powers of 2 after moves." if valid_powers else f"Invalid tile values: {after_tiles}",
    ))

    reset_ok = driver.trigger_reset(allow_letter_r=False)
    reset_tiles = _extract_visible_tiles()
    rules_checks.append(PlayabilityCheck(
        name="new_game_reset",
        stage="rules",
        passed=reset_ok and (1 <= len(reset_tiles) <= 4),
        detail=f"New game reset restored fresh starting tiles ({reset_tiles})."
        if (reset_ok and 1 <= len(reset_tiles) <= 4)
        else f"Reset failed or unexpected tiles after reset: {reset_tiles}",
    ))

    return True, interaction_checks, rules_checks, {"initial_tile_count": len(init_tiles)}


def _eval_bulls_and_cows(driver: _AppDriver) -> Tuple[bool, List[PlayabilityCheck], List[PlayabilityCheck], Dict[str, Any]]:
    has_entry = len(driver.entries()) > 0
    digit_btns = [driver.find_button([d], exact=True) for d in "0123456789"]
    has_keypad = sum(1 for b in digit_btns if b is not None) >= 10
    if not has_entry and not has_keypad:
        return False, [], [], {"reason": "No guess Entry field or 0-9 keypad found for Bulls and Cows."}

    def _submit_guess(guess: str) -> bool:
        if has_entry:
            return driver.set_entry_and_submit(guess)
        clear_btn = driver.find_button([r"\b(clear|back|del)\b"])
        if clear_btn is not None:
            driver.click_button(clear_btn)
        for ch in guess:
            b = driver.find_button([ch], exact=True)
            if b is not None:
                driver.click_button(b)
        sub = driver.find_button([r"\b(submit|guess|check|enter|ok|go)\b"])
        if sub is not None:
            return driver.click_button(sub)
        return driver.press_key("Return", char="\r")

    def _extract_attempts_from_ui() -> Optional[int]:
        m = re.search(
            r"(?:remaining|attempts?\s*(?:left)?|tries?\s*(?:left)?|left)[^\d]{0,12}(\d+)",
            driver.snapshot_text(),
            re.IGNORECASE,
        )
        return int(m.group(1)) if m else None

    def _count_scored_history_rows(text: str) -> int:
        return len(re.findall(r"(?:\d+\s*bulls?|\b\d+\s*b\b[^\n]{0,12}\b\d+\s*c\b)", text, re.IGNORECASE))

    interaction_checks: List[PlayabilityCheck] = []
    rules_checks: List[PlayabilityCheck] = []

    before_valid = driver.snapshot_text()
    att_initial = _extract_attempts_from_ui()
    _submit_guess("1234")
    after_valid = driver.snapshot_text()
    att_after_valid = _extract_attempts_from_ui()

    recorded = ("1234" in after_valid) and (after_valid != before_valid)
    has_bulls_cows = bool(re.search(r"(bull|cow|\b\d+\s*b\b)", after_valid, re.IGNORECASE))
    interaction_checks.append(PlayabilityCheck(
        name="valid_guess_records_feedback",
        stage="interaction",
        passed=recorded and has_bulls_cows,
        detail="Valid guess '1234' recorded with bulls/cows feedback."
        if (recorded and has_bulls_cows)
        else f"Expected bulls/cows feedback for '1234', saw: {after_valid[:140]!r}",
    ))

    # Non-vacuous invalid guess check: must not crash, must not consume attempts,
    # and must not record duplicate-digit / wrong-length / alphabetic inputs as scored guesses.
    errs_before = len(driver.session.callback_errors)
    att_before_invalid = _extract_attempts_from_ui()
    rows_before_invalid = _count_scored_history_rows(driver.snapshot_text())
    for bad in ("1123", "12", "abcd"):
        _submit_guess(bad)
    after_invalid_txt = driver.snapshot_text()
    att_after_invalid = _extract_attempts_from_ui()
    rows_after_invalid = _count_scored_history_rows(after_invalid_txt)

    no_crash = len(driver.session.callback_errors) == errs_before
    no_history_pollution = (rows_after_invalid == rows_before_invalid) and not re.search(r"1123[^\n]{0,20}(?:bull|\d\s*b)", after_invalid_txt, re.IGNORECASE)
    if att_before_invalid is not None:
        not_consumed = (att_after_invalid == att_before_invalid) and no_history_pollution
    else:
        not_consumed = (rows_before_invalid >= 1) and no_history_pollution

    rules_checks.append(PlayabilityCheck(
        name="invalid_guesses_rejected_without_penalty",
        stage="rules",
        passed=no_crash and not_consumed,
        detail=f"Invalid guesses rejected without penalty (attempts {att_before_invalid}->{att_after_invalid}, rows {rows_before_invalid}->{rows_after_invalid})."
        if (no_crash and not_consumed)
        else f"Invalid guess accepted or penalized (no_crash={no_crash}, att={att_before_invalid}->{att_after_invalid}, rows={rows_before_invalid}->{rows_after_invalid}).",
    ))

    _submit_guess("5678")
    after_second = driver.snapshot_text()
    second_ok = ("5678" in after_second) or (att_initial is not None and att_after_valid is not None and att_after_valid != att_initial)
    rules_checks.append(PlayabilityCheck(
        name="multiple_guesses_tracked",
        stage="rules",
        passed=second_ok,
        detail="Multiple valid guesses tracked in history." if second_ok else "Second valid guess '5678' not reflected.",
    ))

    reset_ok = driver.trigger_reset(allow_letter_r=False)
    rules_checks.append(PlayabilityCheck(
        name="new_code_reset",
        stage="rules",
        passed=reset_ok and len(driver.session.callback_errors) == 0,
        detail="New secret code / reset executed cleanly." if reset_ok else "Reset failed.",
    ))

    return True, interaction_checks, rules_checks, {"has_entry": has_entry, "has_keypad": has_keypad}


TASK_ADAPTERS: Dict[
    str,
    Callable[[_AppDriver], Tuple[bool, List[PlayabilityCheck], List[PlayabilityCheck], Dict[str, Any]]],
] = {
    "pong": _eval_pong,
    "calculator": _eval_calculator,
    "hangman": _eval_hangman,
    "simon": _eval_simon,
    "breakout": _eval_breakout,
    "tic_tac_toe": _eval_tic_tac_toe,
    "interactive_story": _eval_interactive_story,
    "minesweeper": _eval_minesweeper,
    "game_2048": _eval_game_2048,
    "bulls_and_cows": _eval_bulls_and_cows,
}


# ---------------------------------------------------------------------------
# Worker Execution Entrypoint (runs inside isolated subprocess)
# ---------------------------------------------------------------------------

def _run_worker_in_process(task_id: str, code_path: Path, rep_index: int, category: Optional[str] = None) -> PlayabilityReport:
    t0 = time.perf_counter()
    resolved_category = _resolve_category(task_id, category=category, code_path=code_path)
    session = _HeadlessTkSession()
    checks: List[PlayabilityCheck] = []
    diagnostics: Dict[str, Any] = {
        "code_path": str(code_path),
        "timed_out": False,
        "exit_code": 0,
        "exception": None,
        "callback_errors": [],
        "dialogs": [],
        "adapter_notes": {},
    }

    try:
        driver, crash_err = _load_candidate(code_path, session)
        if crash_err is not None or driver is None:
            safe_err = redact_secrets(crash_err)
            checks.append(PlayabilityCheck(
                name="syntax_import_and_boot",
                stage="boot",
                passed=False,
                detail="Candidate failed to parse, import, or initialize cleanly.",
                error=safe_err,
            ))
            diagnostics["exception"] = safe_err
            diagnostics["callback_errors"] = [redact_secrets(e) or e for e in session.callback_errors]
            diagnostics["checks"] = [c.to_dict() for c in checks]
            return PlayabilityReport(
                task_id=task_id,
                rep_index=rep_index,
                score=0.0,
                boot_score=0.0,
                interaction_score=0.0,
                rules_score=0.0,
                failure_kind=FAILURE_RUNTIME_CRASH,
                diagnostics=diagnostics,
                duration_sec=round(time.perf_counter() - t0, 3),
                category=resolved_category,
            )

        if session.callback_errors:
            safe_cb = redact_secrets(session.callback_errors[0]) or session.callback_errors[0]
            checks.append(PlayabilityCheck(
                name="syntax_import_and_boot",
                stage="boot",
                passed=False,
                detail="Tkinter callback exception raised during boot.",
                error=safe_cb,
            ))
            diagnostics["callback_errors"] = [redact_secrets(e) or e for e in session.callback_errors]
            diagnostics["checks"] = [c.to_dict() for c in checks]
            return PlayabilityReport(
                task_id=task_id,
                rep_index=rep_index,
                score=0.0,
                boot_score=0.0,
                interaction_score=0.0,
                rules_score=0.0,
                failure_kind=FAILURE_RUNTIME_CRASH,
                diagnostics=diagnostics,
                duration_sec=round(time.perf_counter() - t0, 3),
                category=resolved_category,
            )

        checks.append(PlayabilityCheck(
            name="syntax_import_and_boot",
            stage="boot",
            passed=True,
            detail="Candidate parsed, imported, and initialized cleanly without blocking.",
        ))

        adapter = TASK_ADAPTERS.get(task_id)
        if not driver.has_observable_ui() or adapter is None:
            reason = (
                f"No adapter registered for task_id '{task_id}'."
                if adapter is None
                else "Valid Python module booted cleanly, but no observable Tkinter UI or event bindings were found."
            )
            diagnostics["adapter_notes"] = {"reason": reason}
            diagnostics["checks"] = [c.to_dict() for c in checks]
            boot_score = _stage_score(checks, "boot")
            return PlayabilityReport(
                task_id=task_id,
                rep_index=rep_index,
                score=_compute_total_score(boot_score, 0.0, 0.0),
                boot_score=boot_score,
                interaction_score=0.0,
                rules_score=0.0,
                failure_kind=FAILURE_ADAPTER_MISMATCH,
                diagnostics=diagnostics,
                duration_sec=round(time.perf_counter() - t0, 3),
                category=resolved_category,
            )

        try:
            connected, interaction_checks, rules_checks, adapter_notes = adapter(driver)
        except Exception:
            err_tb = redact_secrets(traceback.format_exc().strip()) or "Unhandled adapter exception"
            diagnostics["exception"] = err_tb
            diagnostics["callback_errors"] = [redact_secrets(e) or e for e in session.callback_errors]
            checks.append(PlayabilityCheck(
                name="adapter_execution",
                stage="interaction",
                passed=False,
                detail="Unhandled runtime exception raised while driving candidate.",
                error=err_tb,
            ))
            diagnostics["checks"] = [c.to_dict() for c in checks]
            # Strict invariant: runtime crashes never earn positive composite playability score
            return PlayabilityReport(
                task_id=task_id,
                rep_index=rep_index,
                score=0.0,
                boot_score=0.0,
                interaction_score=0.0,
                rules_score=0.0,
                failure_kind=FAILURE_RUNTIME_CRASH,
                diagnostics=diagnostics,
                duration_sec=round(time.perf_counter() - t0, 3),
                category=resolved_category,
            )

        diagnostics["adapter_notes"] = adapter_notes
        diagnostics["callback_errors"] = [redact_secrets(e) or e for e in session.callback_errors]
        diagnostics["dialogs"] = list(session.dialogs)

        if not connected:
            if session.callback_errors:
                diagnostics["checks"] = [c.to_dict() for c in checks]
                return PlayabilityReport(
                    task_id=task_id,
                    rep_index=rep_index,
                    score=0.0,
                    boot_score=0.0,
                    interaction_score=0.0,
                    rules_score=0.0,
                    failure_kind=FAILURE_RUNTIME_CRASH,
                    diagnostics=diagnostics,
                    duration_sec=round(time.perf_counter() - t0, 3),
                    category=resolved_category,
                )
            boot_score = _stage_score(checks, "boot")
            diagnostics["checks"] = [c.to_dict() for c in checks]
            return PlayabilityReport(
                task_id=task_id,
                rep_index=rep_index,
                score=_compute_total_score(boot_score, 0.0, 0.0),
                boot_score=boot_score,
                interaction_score=0.0,
                rules_score=0.0,
                failure_kind=FAILURE_ADAPTER_MISMATCH,
                diagnostics=diagnostics,
                duration_sec=round(time.perf_counter() - t0, 3),
                category=resolved_category,
            )

        checks.extend(interaction_checks)
        checks.extend(rules_checks)

        # Strict C2 invariant: unhandled Tkinter callback/timer exceptions always fail runtime stability
        # and cap playability score at 0.0 so a crashing candidate can never score up to 100.0.
        if session.callback_errors:
            first_cb_err = diagnostics["callback_errors"][0]
            checks.append(PlayabilityCheck(
                name="runtime_callback_stability",
                stage="rules",
                passed=False,
                detail="Unhandled exception raised inside Tkinter event/timer callback.",
                error=first_cb_err,
            ))
            diagnostics["checks"] = [c.to_dict() for c in checks]
            return PlayabilityReport(
                task_id=task_id,
                rep_index=rep_index,
                score=0.0,
                boot_score=0.0,
                interaction_score=0.0,
                rules_score=0.0,
                failure_kind=FAILURE_RUNTIME_CRASH,
                diagnostics=diagnostics,
                duration_sec=round(time.perf_counter() - t0, 3),
                category=resolved_category,
            )

        diagnostics["checks"] = [c.to_dict() for c in checks]
        boot_score = _stage_score(checks, "boot")
        interaction_score = _stage_score(checks, "interaction")
        rules_score = _stage_score(checks, "rules")
        total_score = _compute_total_score(boot_score, interaction_score, rules_score)
        failure_kind = FAILURE_BEHAVIORAL_FAILURE if any(not c.passed for c in checks) else FAILURE_NONE

        return PlayabilityReport(
            task_id=task_id,
            rep_index=rep_index,
            score=total_score,
            boot_score=boot_score,
            interaction_score=interaction_score,
            rules_score=rules_score,
            failure_kind=failure_kind,
            diagnostics=diagnostics,
            duration_sec=round(time.perf_counter() - t0, 3),
            category=resolved_category,
        )
    finally:
        session.teardown()


# ---------------------------------------------------------------------------
# Isolated Subprocess Runner (Public API)
# ---------------------------------------------------------------------------

def evaluate_candidate_playability(
    task_id: str,
    code_path: Path | str,
    rep_index: int = 0,
    timeout_sec: float = DEFAULT_PLAYABILITY_TIMEOUT_SEC,
    category: Optional[str] = None,
    python_executable: Optional[str] = None,
) -> PlayabilityReport:
    """
    Evaluate a single `candidate_game.py` inside an isolated subprocess with:
    - scrubbed environment variables (zero API keys/tokens),
    - isolated temporary working directory (never mutating `REPO_ROOT`),
    - nonce-authenticated file IPC (immune to stdout/atexit/`os._exit` spoofing),
    - strict timeout and zero-score enforcement on any runtime crash.
    """
    if not math.isfinite(float(timeout_sec)) or float(timeout_sec) <= 0.0:
        raise ValueError(f"timeout_sec must be a finite positive number, got {timeout_sec!r}")

    path = Path(code_path).resolve()
    resolved_category = _resolve_category(task_id, category=category, code_path=path)
    py_exe = python_executable or sys.executable
    worker_env = _build_scrubbed_worker_env()
    ipc_nonce = secrets.token_hex(16)

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="eval_play_cwd_") as tmp_cwd, tempfile.TemporaryDirectory(prefix="eval_play_ipc_") as tmp_ipc:
        result_file = Path(tmp_ipc) / "playability_report.json"
        cmd = [
            py_exe,
            str(Path(__file__).resolve()),
            "--worker",
            "--task-id",
            task_id,
            "--code-path",
            str(path),
            "--rep-index",
            str(rep_index),
            "--result-file",
            str(result_file),
            "--nonce",
            ipc_nonce,
        ]
        if resolved_category:
            cmd.extend(["--category", resolved_category])

        try:
            proc = subprocess.run(
                cmd,
                cwd=tmp_cwd,
                env=worker_env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired as exc:
            elapsed = round(time.perf_counter() - t0, 3)
            raw_stderr = (exc.stderr or "")[-600:] if isinstance(exc.stderr, str) else ""
            return PlayabilityReport(
                task_id=task_id,
                rep_index=rep_index,
                score=0.0,
                boot_score=0.0,
                interaction_score=0.0,
                rules_score=0.0,
                failure_kind=FAILURE_RUNTIME_CRASH,
                diagnostics={
                    "code_path": str(path),
                    "timed_out": True,
                    "timeout_sec": timeout_sec,
                    "exit_code": None,
                    "exception": f"Subprocess timed out after {timeout_sec}s",
                    "stderr_tail": redact_secrets(raw_stderr) or "",
                    "checks": [
                        PlayabilityCheck(
                            name="subprocess_timeout",
                            stage="boot",
                            passed=False,
                            detail=f"Candidate hung or exceeded {timeout_sec}s timeout.",
                            error="TimeoutExpired",
                        ).to_dict()
                    ],
                },
                duration_sec=elapsed,
                category=resolved_category,
            )

        elapsed = round(time.perf_counter() - t0, 3)
        parsed_payload: Optional[Dict[str, Any]] = None
        if result_file.exists() and result_file.is_file():
            try:
                candidate_payload = json.loads(result_file.read_text(encoding="utf-8"))
                if isinstance(candidate_payload, dict) and candidate_payload.get("_ipc_nonce") == ipc_nonce:
                    parsed_payload = candidate_payload
            except Exception:
                parsed_payload = None

    safe_stderr_tail = redact_secrets((proc.stderr or "")[-1000:]) or ""
    safe_stdout_tail = redact_secrets((proc.stdout or "")[-500:]) or ""

    if parsed_payload is None:
        return PlayabilityReport(
            task_id=task_id,
            rep_index=rep_index,
            score=0.0,
            boot_score=0.0,
            interaction_score=0.0,
            rules_score=0.0,
            failure_kind=FAILURE_RUNTIME_CRASH,
            diagnostics={
                "code_path": str(path),
                "timed_out": False,
                "exit_code": proc.returncode,
                "exception": f"Worker exited with code {proc.returncode} without an authenticated report.",
                "stderr_tail": safe_stderr_tail,
                "stdout_tail": safe_stdout_tail,
                "checks": [],
            },
            duration_sec=elapsed,
            category=resolved_category,
        )

    diagnostics = dict(parsed_payload.get("diagnostics") or {})
    diagnostics["exit_code"] = proc.returncode
    if safe_stderr_tail:
        diagnostics["stderr_tail"] = safe_stderr_tail

    raw_failure_kind = str(parsed_payload.get("failure_kind", FAILURE_RUNTIME_CRASH))
    failure_kind = raw_failure_kind if raw_failure_kind in VALID_FAILURE_KINDS else FAILURE_RUNTIME_CRASH
    if proc.returncode != 0:
        failure_kind = FAILURE_RUNTIME_CRASH

    if failure_kind == FAILURE_RUNTIME_CRASH:
        score = 0.0
        boot_score = 0.0
        interaction_score = 0.0
        rules_score = 0.0
    else:
        boot_score = _finite_clamp(parsed_payload.get("boot_score", 0.0))
        interaction_score = _finite_clamp(parsed_payload.get("interaction_score", 0.0))
        rules_score = _finite_clamp(parsed_payload.get("rules_score", 0.0))
        score = _compute_total_score(boot_score, interaction_score, rules_score)

    return PlayabilityReport(
        task_id=str(parsed_payload.get("task_id", task_id)),
        rep_index=int(parsed_payload.get("rep_index", rep_index)),
        score=score,
        boot_score=boot_score,
        interaction_score=interaction_score,
        rules_score=rules_score,
        failure_kind=failure_kind,
        diagnostics=diagnostics,
        duration_sec=elapsed,
        category=parsed_payload.get("category") or resolved_category,
    )


# ---------------------------------------------------------------------------
# Sequential Suite Runner & Aggregation
# ---------------------------------------------------------------------------

def discover_suite_targets(
    artifacts_root: Path | str = SCRATCH_ARTIFACTS_DIR,
    task_ids: Optional[Sequence[str]] = None,
    run_id: Optional[str] = None,
) -> List[Tuple[str, int, Path]]:
    """
    Discover `(task_id, rep_index, code_path)` targets under `artifacts_root`.
    Strictly validates `suite_manifest.json` when present (never silently falling
    back to stale files on disk).
    """
    root = Path(artifacts_root).resolve()
    manifest_targets = load_validated_suite_manifest(
        artifacts_root=root,
        task_ids=task_ids,
        run_id=run_id,
        require_code=True,
    )
    if manifest_targets is not None:
        return [(tid, rep_idx, cp) for tid, rep_idx, _, cp in manifest_targets if cp is not None]

    if run_id is not None:
        return []

    ordered_ids = list(task_ids) if task_ids is not None else [t.task_id for t in TASKS]
    targets: List[Tuple[str, int, Path]] = []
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
                c_p = ensure_path_within_root(r_dir / "candidate_game.py", root, label="code_path")
                targets.append((tid, rep_idx, c_p))
        elif (t_dir / "candidate_game.py").is_file():
            c_p = ensure_path_within_root(t_dir / "candidate_game.py", root, label="code_path")
            targets.append((tid, 0, c_p))

    return targets


def summarize_playability_reports(
    reports: Sequence[PlayabilityReport],
    duration_sec: float = 0.0,
) -> SuitePlayabilitySummary:
    """Aggregate per-run `PlayabilityReport`s into per-task, per-category, and overall metrics."""
    grouped: Dict[str, List[PlayabilityReport]] = {}
    overall_failures: Counter = Counter()

    for rep in reports:
        grouped.setdefault(rep.task_id, []).append(rep)
        overall_failures[rep.failure_kind] += 1

    per_task: Dict[str, TaskPlayabilitySummary] = {}
    cat_scores: Dict[str, List[float]] = {}

    for tid, task_runs in grouped.items():
        scores = [_finite_clamp(r.score) for r in task_runs]
        avg_s = round(sum(scores) / len(scores), 2)
        min_s = round(min(scores), 2)
        max_s = round(max(scores), 2)
        spread = round(max_s - min_s, 2)
        category = task_runs[0].category or _resolve_category(tid)

        fail_counts = Counter(r.failure_kind for r in task_runs)
        per_task[tid] = TaskPlayabilitySummary(
            task_id=tid,
            category=category,
            run_count=len(task_runs),
            avg_score=avg_s,
            min_score=min_s,
            max_score=max_s,
            spread=spread,
            avg_boot_score=round(sum(_finite_clamp(r.boot_score) for r in task_runs) / len(task_runs), 2),
            avg_interaction_score=round(sum(_finite_clamp(r.interaction_score) for r in task_runs) / len(task_runs), 2),
            avg_rules_score=round(sum(_finite_clamp(r.rules_score) for r in task_runs) / len(task_runs), 2),
            failure_counts=dict(fail_counts),
            runs=list(task_runs),
        )
        cat_scores.setdefault(category, []).append(avg_s)

    per_category = {
        cat: round(sum(vals) / len(vals), 2)
        for cat, vals in sorted(cat_scores.items())
    }
    task_avgs = [t.avg_score for t in per_task.values()]
    overall_avg = round(sum(task_avgs) / len(task_avgs), 2) if task_avgs else 0.0

    return SuitePlayabilitySummary(
        overall_avg_score=overall_avg,
        task_count=len(per_task),
        total_runs=len(reports),
        per_task=per_task,
        per_category=per_category,
        failure_counts=dict(overall_failures),
        duration_sec=round(duration_sec, 3),
    )


def evaluate_suite_playability(
    artifacts_root: Path | str = SCRATCH_ARTIFACTS_DIR,
    targets: Optional[Sequence[Tuple[str, int, Path | str]]] = None,
    task_ids: Optional[Sequence[str]] = None,
    run_id: Optional[str] = None,
    timeout_sec: float = DEFAULT_PLAYABILITY_TIMEOUT_SEC,
    python_executable: Optional[str] = None,
) -> SuitePlayabilitySummary:
    """
    Sequentially evaluate all discovered or explicitly provided `(task_id, rep_index, code_path)`
    candidates in isolated subprocesses and return a `SuitePlayabilitySummary`.
    """
    t0 = time.perf_counter()
    resolved_targets: List[Tuple[str, int, Path]]
    if targets is not None:
        resolved_targets = [(tid, int(rep), Path(p)) for tid, rep, p in targets]
    else:
        resolved_targets = discover_suite_targets(
            artifacts_root=artifacts_root,
            task_ids=task_ids,
            run_id=run_id,
        )

    reports: List[PlayabilityReport] = []
    for tid, rep_idx, code_path in resolved_targets:
        reports.append(
            evaluate_candidate_playability(
                task_id=tid,
                code_path=code_path,
                rep_index=rep_idx,
                timeout_sec=timeout_sec,
                python_executable=python_executable,
            )
        )

    return summarize_playability_reports(reports, duration_sec=time.perf_counter() - t0)


# ---------------------------------------------------------------------------
# CLI Entrypoint (`--worker` mode or standalone suite execution)
# ---------------------------------------------------------------------------

def _main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Standalone behavioral playability evaluator.")
    parser.add_argument("--worker", action="store_true", help="Internal isolated subprocess worker mode.")
    parser.add_argument("--task-id", type=str, default=None, help="Task ID for worker mode.")
    parser.add_argument("--code-path", type=str, default=None, help="Path to candidate_game.py.")
    parser.add_argument("--rep-index", type=int, default=0, help="Repeat index.")
    parser.add_argument("--category", type=str, default=None, help="Optional category label.")
    parser.add_argument("--result-file", type=str, default=None, help="Internal authenticated IPC result file path.")
    parser.add_argument("--nonce", type=str, default=None, help="Internal IPC authentication nonce.")
    parser.add_argument("--artifacts-root", type=str, default=str(SCRATCH_ARTIFACTS_DIR), help="Artifacts root for suite mode.")
    parser.add_argument("--run-id", type=str, default=None, help="Optional suite_manifest.json run_id filter.")
    parser.add_argument("--timeout", type=float, default=DEFAULT_PLAYABILITY_TIMEOUT_SEC, help="Per-run timeout seconds.")
    args = parser.parse_args(argv)

    if args.worker:
        if not args.task_id or not args.code_path:
            parser.error("--worker requires --task-id and --code-path")
        result_file_arg = args.result_file
        nonce_arg = args.nonce
        report = _run_worker_in_process(
            task_id=args.task_id,
            code_path=Path(args.code_path),
            rep_index=args.rep_index,
            category=args.category,
        )
        payload = report.to_dict()
        if nonce_arg is not None:
            payload["_ipc_nonce"] = nonce_arg
        serialized = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        if result_file_arg:
            atomic_write_text(Path(result_file_arg), serialized + "\n")
        else:
            print(_RESULT_MARKER + serialized)
        return 0

    try:
        summary = evaluate_suite_playability(
            artifacts_root=Path(args.artifacts_root),
            run_id=args.run_id,
            timeout_sec=args.timeout,
        )
    except Exception as exc:
        print(f"[PLAYABILITY ERROR] {type(exc).__name__}: {redact_secrets(str(exc))}", file=sys.stderr)
        return 1

    if summary.total_runs == 0:
        print(
            f"[PLAYABILITY ERROR] No candidate artifacts found under '{args.artifacts_root}'.",
            file=sys.stderr,
        )
        return 1

    print(json.dumps(summary.to_dict(), indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
