import re
from typing import Dict, Optional, List
from config import CODE_MAX_TOKENS
from agents.base_agent import BaseAgent
from state import HarnessState
from tools.ast_validator import ASTMerger


class CoderAgent(BaseAgent):
    def _get_system_prompt(self, archetype: str) -> str:
        if archetype == "WIDGET_GRID":
            return (
                "You are an Expert Python Tkinter Developer implementing modular methods for `class WidgetGridApp`.\n"
                "GENERAL TKINTER ENGINEERING RULES:\n"
                "1. Output ONLY the requested `def <method_name>(...):` method(s) inside ```python ... ```. Do NOT output `class` or `__init__`.\n"
                "2. Write clean, complete, and modular code for the assigned sub-task using as many lines as genuinely needed to implement the logic properly.\n"
                "3. READ-ONLY SCAFFOLD ATTRIBUTES IN `__init__`: `self.root`, `self.display_var` (`tk.StringVar`), "
                "`self.display_label` (`tk.Label`), `self.grid_frame` (`tk.Frame`), `self.current_input`, and `self.game_over` ALREADY exist in `__init__`. "
                "NEVER overwrite or destroy `self.display_label`, `self.grid_frame`, or `self.root`!\n"
                "4. WIDGET CREATION & CALLBACK SIGNATURES: Create interactive `tk.Button` widgets inside `self.grid_frame` using `.grid(row=r, column=c, sticky='nsew', padx=2, pady=2)`. "
                "If button labels/states change dynamically during gameplay (such as board cells), store the button references in a 2D list or dict on `self` (e.g. `self.buttons[r][c] = btn`) so other methods can update `self.buttons[r][c].config(text=...)`. "
                "Always capture loop variables with default arguments in lambdas (e.g., `command=lambda v=val: self.on_button_click(v)`) and ensure the argument count passed in `command` matches the parameter signature of `on_button_click`.\n"
                "5. DISPLAY UPDATES: Update the top status/display banner via `self.display_var.set(...)`."
            )
        else:
            return (
                "You are an Expert Python 2D Game Developer implementing modular methods for `class ArcadeGame`.\n"
                "GENERAL TKINTER CANVAS ENGINEERING RULES:\n"
                "1. Output ONLY the requested `def <method_name>(...):` method(s) inside ```python ... ```. Do NOT output `class` or `__init__`.\n"
                "2. Write clean, complete, and modular code for the assigned sub-task using as many lines as genuinely needed to implement the gameplay properly.\n"
                "3. NEVER OVERWRITE SCAFFOLD WIDGET ATTRIBUTES: In `__init__`, `self.score_label = tk.Label(...)`, "
                "`self.canvas = tk.Canvas(...)` (`CANVAS_WIDTH = 600`, `CANVAS_HEIGHT = 400`), `self.pressed_keys = set()`, `self.game_over = False`, and `self.root` are ALREADY created and packed! "
                "NEVER overwrite `self.score_label`, `self.canvas`, or `self.root` with `self.canvas.create_*()` item IDs! "
                "To update the scoreboard text, always call `self.score_label.config(text=f'...')`.\n"
                "4. CANVAS ITEM HANDLES VS. NUMERIC COORDINATES: `self.canvas.create_*()` methods return integer **canvas item IDs** "
                "(`create_rectangle(x1, y1, x2, y2, ...)` and `create_oval(x1, y1, x2, y2, ...)` require 4 positional coordinates, never `width=`/`height=`). "
                "Store any visual entity that moves, updates, or collides as a canvas item ID on `self` (as declared in the Shared State Contract). "
                "NEVER pass a numeric coordinate/velocity attribute as the first argument to `self.canvas.coords(...)`, `self.canvas.move(...)`, "
                "`self.canvas.itemconfig(...)`, or `self.check_collision(...)` — their first argument MUST be a canvas item ID (or `[x1, y1, x2, y2]` bbox for `check_collision`), "
                "and NEVER call `.move()` or `.config()` directly on an item ID!\n"
                "5. `canvas.coords()` & INPUT RULES:\n"
                "   - Reading 4-coord shape bounds: `x1, y1, x2, y2 = self.canvas.coords(item_id)` (left, top, right, bottom).\n"
                "   - Updating 4-coord shape bounds: `self.canvas.coords(item_id, x1, y1, x2, y2)` (1 item ID + 4 coordinates = 5 arguments).\n"
                "   - Moving an item by delta: `self.canvas.move(item_id, dx, dy)` (1 item ID + 2 deltas = 3 arguments).\n"
                "   - Input: poll `self.pressed_keys` inside `update_game` for continuous held-key controls, and use `handle_key(self, key)` for discrete key-press actions."
            )

    @staticmethod
    def _extract_failing_line_info(code: str, error_report: str) -> str:
        if not code or not error_report:
            return ""
        matches = re.findall(r"line (\d+)", error_report)
        if not matches:
            return ""
        lines = code.splitlines()
        snippets = []
        for m in matches[-3:]:
            lineno = int(m)
            if 1 <= lineno <= len(lines):
                snippets.append(f"Line {lineno}: {lines[lineno - 1].strip()}")
        return "\n".join(snippets)

    def _build_prior_methods_context(self, state: HarnessState, current_idx: int) -> str:
        init_src = ASTMerger.extract_method_source(state.current_code, "__init__")
        parts = [init_src]
        for task in state.subtasks[: current_idx - 1]:
            m_name = task.get("target_method", "")
            if m_name:
                m_src = ASTMerger.extract_method_source(state.current_code, m_name)
                if m_src:
                    parts.append(m_src)
        return "\n\n".join(p for p in parts if p)

    def generate_microtask_candidate(
        self,
        state: HarnessState,
        idx: int,
        subtask: Dict[str, str],
        retry_error: Optional[str] = None,
        failed_candidate: Optional[str] = None
    ) -> str:
        target_method = subtask["target_method"]
        args_sig = subtask.get("args", "self")
        if retry_error is None:
            self.log(state, f"Executing {subtask['title']}...")

        sys_prompt = self._get_system_prompt(state.app_archetype)
        existing_attrs = ASTMerger.extract_self_attributes(state.current_code)
        prior_context = self._build_prior_methods_context(state, idx)
        planned_signatures = [
            f"def {t['target_method']}({t.get('args', 'self')}):  # {t['focus']}"
            for t in state.subtasks
        ]
        planned_overview = "\n".join(planned_signatures)

        if state.app_archetype == "WIDGET_GRID":
            reminders = (
                "ENGINEERING GUIDELINES:\n"
                "- Follow the `USER SPECIFICATION` and `SHARED STATE & SCAFFOLD CONTRACT` strictly: use exact `self.*` attribute names and data types, "
                "and preserve all specified controls, state transitions, and win/loss/reset rules.\n"
                "- Ensure every button `command` lambda passes the exact number of arguments expected by the callback signature.\n"
                f"- Output the complete `def {target_method}({args_sig}):` implementation inside ```python ... ```."
            )
        else:
            reminders = (
                "ENGINEERING GUIDELINES:\n"
                "- Follow the `USER SPECIFICATION` and `SHARED STATE & SCAFFOLD CONTRACT` strictly: keep canvas item ID handles distinct from numeric coordinates, "
                "and implement all specified controls (continuous `self.pressed_keys` and/or discrete `handle_key`), scoring, and win/loss/reset conditions.\n"
                "- Never overwrite `self.score_label` with `self.canvas.create_text(...)`; update `self.score_label.config(text=...)`.\n"
                "- Pass a valid canvas item ID as the 1st argument to `self.canvas.coords(item_id, ...)` and `self.canvas.move(item_id, dx, dy)` — never pass a numeric coordinate as `item_id`!\n"
                "- When iterating over a list of 2-element `(x, y)` point tuples, unpack 2 variables `for x, y in ...`.\n"
                f"- Output the complete `def {target_method}({args_sig}):` implementation inside ```python ... ```."
            )

        retry_section = ""
        if retry_error:
            base_src_for_retry = failed_candidate or state.current_code
            failed_method_src = ASTMerger.extract_method_source(base_src_for_retry, target_method)
            cross_method_note = ""
            if idx > 1 and any(
                sig in retry_error
                for sig in ("Contract Mismatch", "Undefined Attribute Error", "Undefined Method Error", "Method Signature Mismatch Error")
            ):
                setup_hook = "setup_ui" if state.app_archetype == "WIDGET_GRID" else "setup_game"
                cross_method_note = (
                    f"CROSS-METHOD CONTRACT NOTE: If resolving this contradiction cleanly requires adding or aligning a `self.*` handle/attribute "
                    f"in an earlier method (such as `def {setup_hook}(self):`) to match the Shared State Contract, you may output BOTH the updated "
                    f"earlier method and `def {target_method}({args_sig}):` inside the same ```python ... ``` block.\n"
                )
            retry_section = (
                f"\n=== PREVIOUS ATTEMPT FAILED INCREMENTAL VALIDATION ===\n"
                f"Broken `{target_method}`:\n```python\n{failed_method_src}\n```\n"
                f"Error to Fix:\n{retry_error}\n"
                f"{cross_method_note}"
                f"Fix this exact error while keeping all user-specified mechanics intact, and output the corrected `def {target_method}({args_sig}):` now!\n"
            )

        user_prompt = (
            f"Target: {state.game_name} ({state.app_archetype})\n\n"
            f"=== USER SPECIFICATION ===\n{state.user_spec}\n\n"
            f"=== SHARED STATE & SCAFFOLD CONTRACT ===\n{state.shared_state_contract}\n\n"
            f"Planned Class Methods:\n```python\n{planned_overview}\n```\n\n"
            f"Read-Only Scaffold `__init__` & Completed Sub-Tasks:\n"
            f"```python\n{prior_context}\n```\n"
            f"Available `self` attributes so far: {existing_attrs}\n\n"
            f"=== YOUR ASSIGNED SUB-TASK ===\n"
            f"{subtask['title']}\n"
            f"Responsibility: {subtask['focus']}\n"
            f"{retry_section}\n"
            f"{reminders}"
        )

        raw_resp = self.llm.chat(sys_prompt, user_prompt, temperature=0.2, max_tokens=CODE_MAX_TOKENS)
        extracted = self.llm.extract_code_block(raw_resp)
        base_for_merge = failed_candidate if (retry_error and failed_candidate) else state.current_code
        return ASTMerger.merge(
            base_for_merge,
            extracted,
            preserve_init_ui=True,
            target_method=target_method
        )

    def run_subtask(self, state: HarnessState, idx: int, subtask: Dict[str, str]):
        state.current_code = self.generate_microtask_candidate(state, idx, subtask)
        self.log(
            state,
            f"Merged {subtask['title']} into class (Total code: {len(state.current_code.splitlines())} lines).",
            "SUCCESS"
        )

    def run_repair(self, state: HarnessState):
        error_report = state.syntax_error if not state.syntax_valid else state.runtime_error
        sys_prompt = self._get_system_prompt(state.app_archetype)
        existing_attrs = ASTMerger.extract_self_attributes(state.current_code)
        failing_line_info = self._extract_failing_line_info(state.current_code, error_report or "")
        enclosing_methods = ASTMerger.find_enclosing_methods(state.current_code, error_report or "")
        contract_related = ASTMerger.find_contract_related_methods(
            state.current_code,
            error_report or "",
            archetype=state.app_archetype
        )

        planned_methods = [t["target_method"] for t in state.subtasks] or (
            ["setup_ui", "on_button_click"] if state.app_archetype == "WIDGET_GRID" else ["setup_game", "update_game"]
        )
        default_target = enclosing_methods[0] if enclosing_methods else planned_methods[-1]
        setup_m = "setup_ui" if state.app_archetype == "WIDGET_GRID" else "setup_game"

        editable_methods: List[str] = list(contract_related) if contract_related else [default_target]
        if state.iteration >= 2 and setup_m not in editable_methods:
            editable_methods.insert(0, setup_m)

        editable_desc = ", ".join(f"`{m}`" for m in editable_methods)
        origin_desc = ", ".join(f"`{m}`" for m in (enclosing_methods or [default_target]))
        self.log(
            state,
            f"Repair Iteration {state.iteration}: Fixing issue in {origin_desc} (Editable repair scope: {editable_desc})...",
            "WARNING"
        )

        target_methods_to_show: List[str] = []
        if setup_m not in target_methods_to_show:
            target_methods_to_show.append(setup_m)
        for m in editable_methods:
            if m not in target_methods_to_show:
                target_methods_to_show.append(m)

        method_snippets = []
        for m in target_methods_to_show:
            src = ASTMerger.extract_method_source(state.current_code, m)
            if src:
                method_snippets.append(src)
        methods_context = "\n\n".join(method_snippets) or state.current_code

        subtask_focus_map = {
            t["target_method"]: t["focus"]
            for t in state.subtasks
            if "target_method" in t and "focus" in t
        }
        relevant_focus_lines = [
            f"- `{m}`: {subtask_focus_map[m]}"
            for m in editable_methods
            if m in subtask_focus_map
        ]
        relevant_focus_block = (
            "\n".join(relevant_focus_lines)
            or "Preserve all mechanics required by the user specification and shared state contract."
        )

        extra_diagnostic_hint = ""
        if error_report:
            if "Contract Mismatch" in error_report:
                extra_diagnostic_hint += (
                    "\nCROSS-METHOD CONTRACT MISMATCH FIX REQUIRED:\n"
                    f"- An attribute created/owned in an earlier method does not match how it is consumed in {origin_desc} (e.g. a numeric coordinate used where a `self.canvas.create_*()` item ID handle is required).\n"
                    f"- Align BOTH the initializer method (such as `{setup_m}`) and {origin_desc} with the Shared State Contract by outputting complete, consistent `def ...` implementations for every modified method in {editable_desc} inside the same ```python ... ``` block!\n"
                )
            if "IndexError" in error_report:
                extra_diagnostic_hint += (
                    "\nINDEXERROR FIX REQUIRED:\n"
                    "- A list attribute became empty across frames! Look carefully at every `.pop(0)` or `.pop()` in the method: "
                    "whenever a branch removes an old element with `.pop(0)`, it MUST also `.append(...)` (or `.insert(...)`) the new element into that same list so the list length never drops to 0!\n"
                    "- Also add a safety guard at the top of the method before indexing `[-1]` or `[0]` (e.g. `if not self.<list_name>: return`).\n"
                )
            if "values to unpack" in error_report:
                extra_diagnostic_hint += (
                    "\nVALUEERROR UNPACK FIX REQUIRED:\n"
                    "- Look at the failing unpacking line: if a list stores 2-element `(x, y)` tuples, you MUST unpack 2 variables (`for x, y in ...` or `x, y = ...`), NOT 4 variables (`x1, y1, x2, y2`)!\n"
                    "- To draw a rectangle of size 10 from a 2-tuple `(x, y)`, unpack 2 variables and pass 4 coordinates: "
                    "`[self.canvas.create_rectangle(x, y, x + 10, y + 10, fill='green') for x, y in self.points]`.\n"
                )

        multi_method_rule = (
            f"1. Fix the bug across {editable_desc}. When the failure stems from a missing or mismatched `self.*` handle/attribute "
            f"between `{setup_m}` and {origin_desc}, output BOTH the updated `def {setup_m}(self):` and the repaired consumer method(s) "
            f"inside the same ```python ... ``` block so all `self.*` bindings match!\n"
            if len(editable_methods) > 1
            else f"1. Fix the bug in {editable_desc}. Output ONLY the repaired `def <method_name>(self, ...):` method(s) inside ```python ... ```.\n"
        )

        repair_prompt = (
            f"The code for '{state.game_name}' ({state.app_archetype}) failed verification.\n"
            f"Existing `self` attributes: {existing_attrs}\n"
            f"Error origin method(s): {origin_desc} | Editable repair scope: {editable_desc}\n\n"
            f"=== USER SPECIFICATION (AUTHORITATIVE REQUIREMENTS) ===\n{state.user_spec}\n\n"
            f"--- SHARED STATE & SCAFFOLD CONTRACT ---\n{state.shared_state_contract}\n\n"
            f"--- PLANNED RESPONSIBILITIES FOR EDITABLE METHOD(S) ---\n{relevant_focus_block}\n\n"
            f"--- CURRENT RELEVANT METHODS (DO NOT OUTPUT `class` OR `__init__`) ---\n```python\n{methods_context}\n```\n\n"
            f"--- EXACT FAILING LINE(S) ---\n{failing_line_info or 'See diagnostic below.'}\n\n"
            f"--- ERROR DIAGNOSTIC & TRACEBACK ---\n{error_report}\n"
            f"{extra_diagnostic_hint}\n"
            "REPAIR INSTRUCTIONS:\n"
            f"{multi_method_rule}"
            "2. Preserve all mechanics, input handling (continuous `self.pressed_keys` / discrete keys / button callbacks), scoring, and win/loss/reset rules from the User Specification — do NOT delete requested features just to silence errors.\n"
            "3. Do NOT output `import` statements, `class` headers, `__init__`, or unchanged scaffold methods!\n"
            "4. Ensure every `self.*` attribute read in any method is initialized in `setup_game` / `setup_ui` with the exact representation type expected by its callers (e.g. canvas item IDs from `self.canvas.create_*()` vs. numeric coordinates), and all method call argument counts match their definitions.\n"
            "5. Never pass a numeric coordinate as the first argument to `self.canvas.coords(...)` or `self.canvas.move(...)`, and never overwrite `self.score_label` with `self.canvas.create_text(...)` (update `self.score_label.config(text=...)`)."
        )

        repair_temp = min(0.6, 0.2 + 0.08 * state.iteration)
        repair_max_tokens = CODE_MAX_TOKENS + 250 if len(editable_methods) > 1 else CODE_MAX_TOKENS
        raw_resp = self.llm.chat(sys_prompt, repair_prompt, temperature=repair_temp, max_tokens=repair_max_tokens)
        extracted = self.llm.extract_code_block(raw_resp)

        state.current_code = ASTMerger.merge(
            state.current_code,
            extracted,
            preserve_init_ui=True,
            target_method=default_target
        )
        self.log(
            state,
            f"Merged targeted method repair (Total code: {len(state.current_code.splitlines())} lines).",
            "SUCCESS"
        )

    def run(self, state: HarnessState):
        if state.iteration == 0:
            for idx, subtask in enumerate(state.subtasks, start=1):
                self.run_subtask(state, idx, subtask)
        else:
            self.run_repair(state)
