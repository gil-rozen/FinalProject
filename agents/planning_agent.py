import json
import re
from typing import Dict, List, Optional, Tuple
from config import PLAN_MAX_TOKENS
from agents.base_agent import BaseAgent
from state import HarnessState

RESERVED_SCAFFOLD_METHODS = {
    "__init__", "setup_controls", "on_key_press", "on_key_release",
    "game_loop", "check_collision", "_to_bbox", "_configure_grid_weights"
}


class PlanningAgent(BaseAgent):
    def _extract_title(self, user_spec: str) -> str:
        extract_sys = (
            "Extract ONLY the concise 1-to-3 word canonical title of the game or application described in the "
            "user's specification. Output nothing else."
        )
        snippet = user_spec[:1500]
        name = self.llm.chat(extract_sys, snippet, temperature=0.1, max_tokens=20)
        first_line = name.splitlines()[0] if name else ""
        return first_line.strip("\"' \n.#*-:") or "Desktop Application"

    def _detect_archetype(self, text: str) -> str:
        classify_sys = (
            "Choose the Tkinter UI paradigm that best matches this specification:\n"
            "- Output 'CANVAS_ARCADE' if the project has continuous real-time movement, physics, or animation on a 2D Canvas "
            "(such as moving snakes, balls, paddles, ships, falling blocks, or projectiles driven by a timer loop).\n"
            "- Output 'WIDGET_GRID' if the project is click-driven or turn-based using Tkinter Buttons and Labels "
            "(such as board games, grid puzzles, word/card/memory games, or desktop utilities).\n"
            "Output ONLY the single word 'CANVAS_ARCADE' or 'WIDGET_GRID'."
        )
        ans = self.llm.chat(classify_sys, text, temperature=0.1, max_tokens=15).strip().upper()
        last_line = ans.splitlines()[-1] if ans else ""
        if "CANVAS" in last_line or "ARCADE" in last_line:
            return "CANVAS_ARCADE"
        if "WIDGET" in last_line or "GRID" in last_line:
            return "WIDGET_GRID"
        return "CANVAS_ARCADE" if "CANVAS" in ans else "WIDGET_GRID"

    @staticmethod
    def _extract_json_list(raw_text: str) -> Optional[list]:
        fence_match = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", raw_text, re.DOTALL | re.IGNORECASE)
        json_candidates = []
        if fence_match:
            json_candidates.append(fence_match.group(1))
        first_bracket = raw_text.find("[")
        last_bracket = raw_text.rfind("]")
        if first_bracket != -1 and last_bracket > first_bracket:
            json_candidates.append(raw_text[first_bracket : last_bracket + 1])

        for cand_str in json_candidates:
            try:
                candidate = json.loads(cand_str)
                if isinstance(candidate, list) and candidate:
                    return candidate
            except Exception:
                continue
        return None

    @staticmethod
    def _extract_contract_text(raw_plan: str, subtasks: List[Dict[str, str]]) -> str:
        # Remove the fenced JSON block (or raw JSON array) so we don't duplicate the subtask JSON in prompts
        cleaned = re.sub(r"```(?:json)?\s*\[.*?\]\s*```", "", raw_plan, flags=re.DOTALL | re.IGNORECASE).strip()
        if cleaned == raw_plan.strip():
            first_b = cleaned.find("[")
            last_b = cleaned.rfind("]")
            if first_b != -1 and last_b > first_b:
                cleaned = (cleaned[:first_b] + "\n" + cleaned[last_b + 1 :]).strip()

        if cleaned:
            return cleaned

        # Fallback contract summary derived from planned subtasks if the model emitted JSON only
        lines = ["Planned methods and responsibilities:"]
        for t in subtasks:
            lines.append(f"- `def {t['target_method']}({t['args']}):` {t['focus']}")
        return "\n".join(lines)

    def _plan_dynamic_subtasks(self, state: HarnessState) -> Tuple[List[Dict[str, str]], str]:
        """
        Takes the user's full plain-English specification as the single source of truth and produces
        both the ordered method sub-tasks and the Shared State Contract mapped to the chosen scaffold.
        """
        if state.app_archetype == "WIDGET_GRID":
            plan_sys = (
                "You are a Lead Software Architect creating an action plan from a user's plain-English specification "
                "for a Python Tkinter `WidgetGridApp` (standard library `tkinter`, `random`, `math` ONLY — never external libraries like pygame/PIL).\n"
                "The base scaffold ALREADY implements `__init__` (pre-defining `self.root` [480x540], `self.display_var` [`tk.StringVar`], "
                "`self.display_label`, `self.grid_frame`, `self.score = 0`, `self.current_input = ''`, `self.game_over = False`), "
                "`setup_controls`, `on_key_press` (`Return` -> `'='`, `Escape` -> `reset_game()`, printable keys -> `on_button_click`), and `reset_game`.\n"
                "The scaffold calls `self.setup_ui()` on startup/reset, and buttons/keys call `self.on_button_click(value)`.\n\n"
                "CONTRACT & DECOMPOSITION RULES:\n"
                "1. Treat the user's specification as the single source of truth and decompose all required mechanics, controls, UI elements, "
                "and win/loss/reset rules into modular method sub-tasks (2 to 6 sub-tasks based on complexity).\n"
                "2. Sub-Task 1 MUST be `setup_ui` (`args`: `\"self\"`), which initializes ALL `self.*` state attributes and widget collections "
                "declared in the Shared State Contract, sets initial `self.display_var.set(...)`, and builds the widgets inside `self.grid_frame`.\n"
                "3. Include `on_button_click` (with `\"args\": \"self, value\"` matching button `command` lambdas) and any modular helper methods.\n"
                "4. Carry concrete details from the user's specification (exact controls, rules, edge cases, win/loss/reset conditions) into each method's `focus`.\n"
                "5. In the `Shared State Contract`, explicitly declare EVERY `self.*` attribute referenced by ANY planned method — specifying its exact attribute name, "
                "data type (e.g. `tk.Button` list/dict handle vs. board value data vs. scalar counter), initial value, and which method initializes it. "
                "Keep scaffold attribute roles (`self.score`, `self.current_input`, `self.game_over`, `self.display_var`, `self.grid_frame`) completely consistent across all methods.\n\n"
                "Output:\n"
                "1. A JSON array of sub-task objects inside ```json ... ```.\n"
                "2. Followed by a `Shared State Contract` listing every `self.*` attribute (name, exact representation type, initializer, purpose) and control mapping.\n\n"
                "Example JSON Schema:\n"
                "```json\n"
                "[\n"
                "  {\"target_method\": \"setup_ui\", \"args\": \"self\", \"title\": \"Initialize State & Build Widget Grid\", \"focus\": \"...\"},\n"
                "  {\"target_method\": \"on_button_click\", \"args\": \"self, value\", \"title\": \"Handle Input & Apply Rules\", \"focus\": \"...\"},\n"
                "  {\"target_method\": \"update_display\", \"args\": \"self\", \"title\": \"Refresh UI & Check Completion Conditions\", \"focus\": \"...\"}\n"
                "]\n"
                "```"
            )
        else:
            plan_sys = (
                "You are a Lead Software Architect creating an action plan from a user's plain-English specification "
                "for a Python Tkinter 2D `ArcadeGame` (standard library `tkinter`, `random`, `math` ONLY — never external libraries like pygame/PIL).\n"
                "The base scaffold ALREADY implements `__init__` (pre-defining `self.root`, `self.score_label`, `self.canvas` [`CANVAS_WIDTH = 600`, `CANVAS_HEIGHT = 400`], "
                "`self.pressed_keys = set()`, `self.score = 0` [single-player score], `self.score1 = 0` [Player 1 / left score], `self.score2 = 0` [Player 2 / right score], "
                "`self.game_over = False`), `check_collision(self, id1, id2)` (accepts two canvas item IDs or `[x1, y1, x2, y2]` bounding boxes), "
                "`setup_controls`, `on_key_press` (adds keysym to `self.pressed_keys`, calls `self.reset_game()` on `'r'`/`'R'`, else `self.handle_key(event.keysym)`), "
                "`on_key_release` (removes keysym from `self.pressed_keys`), and `game_loop` (calls `self.update_game()` every 25ms when `not self.game_over`).\n\n"
                "CONTRACT & DECOMPOSITION RULES:\n"
                "1. Treat the user's specification as the single source of truth and decompose all required mechanics, controls, visual entities, "
                "scoring, and win/loss/reset rules into modular method sub-tasks (2 to 6 sub-tasks based on complexity).\n"
                "2. Sub-Task 1 MUST be `setup_game` (`args`: `\"self\"`), which calls `self.canvas.delete('all')`, initializes ALL `self.*` state/velocity attributes "
                "and canvas item handles declared in the Shared State Contract, creates initial canvas items on `self.canvas`, and updates `self.score_label.config(text=...)`.\n"
                "3. Map input controls faithfully to the scaffold: use `self.pressed_keys` inside `update_game` for continuous held-key movement, "
                "and include `handle_key` (`args`: `\"self, key\"`) when discrete single-press actions/turns are needed (`'r'`/`'R'` reset is already wired to `reset_game()`).\n"
                "4. The final sub-task MUST be `update_game` (`args`: `\"self\"`), running per-frame updates, collisions, scoring, and win/loss checks.\n"
                "5. CRITICAL STATE CONTRACT CONSISTENCY: In the `Shared State Contract`, explicitly declare EVERY `self.*` runtime entity, handle, and state variable "
                "referenced across ANY planned method. Explicitly state for each visual entity whether it is stored as:\n"
                "   - a **canvas item ID** (`int` handle returned by `self.canvas.create_*()`, required whenever methods call `self.canvas.coords(id, ...)`, `self.canvas.move(id, dx, dy)`, `self.canvas.itemconfig(id, ...)`, or `self.check_collision(id1, id2)`),\n"
                "   - **numeric coordinates/velocities** (`int`/`float` scalars or tuples),\n"
                "   - or **both** (using distinct attribute names such as `self.<entity>_id` for the canvas item ID vs. `self.<entity>_x`/`_y` for numeric coordinates — NEVER use a numeric coordinate attribute as a canvas item ID!).\n"
                "   Also assign unambiguous roles to scaffold attributes (`self.score` vs. `self.score1`/`self.score2`, `self.game_over`, `self.pressed_keys`, `self.score_label`).\n\n"
                "Output:\n"
                "1. A JSON array of sub-task objects inside ```json ... ```.\n"
                "2. Followed by a `Shared State Contract` listing every `self.*` attribute (exact name, representation type [Canvas Item ID / Numeric Scalar / Collection], initializer method, purpose).\n\n"
                "Example JSON Schema:\n"
                "```json\n"
                "[\n"
                "  {\"target_method\": \"setup_game\", \"args\": \"self\", \"title\": \"Initialize State & Canvas Entities\", \"focus\": \"...\"},\n"
                "  {\"target_method\": \"update_game\", \"args\": \"self\", \"title\": \"Per-Frame Input, Movement, Collisions & Win/Scoring Rules\", \"focus\": \"...\"}\n"
                "]\n"
                "```"
            )

        plan_user = (
            f"Target Application: {state.game_name} ({state.app_archetype})\n\n"
            f"=== USER SPECIFICATION (SINGLE SOURCE OF TRUTH) ===\n"
            f"{state.user_spec}"
        )

        raw_plan = self.llm.chat(plan_sys, plan_user, temperature=0.2, max_tokens=PLAN_MAX_TOKENS)
        parsed_list = self._extract_json_list(raw_plan)

        # Retry once if JSON array was truncated or malformed
        if not parsed_list:
            self.log(state, "Initial plan JSON was incomplete; retrying plan decomposition...", "WARNING")
            retry_user = (
                f"{plan_user}\n\n"
                "IMPORTANT: Ensure your response starts with a valid, complete ```json [ ... ] ``` array of sub-task objects, "
                "followed by a concise Shared State Contract."
            )
            raw_plan = self.llm.chat(plan_sys, retry_user, temperature=0.15, max_tokens=PLAN_MAX_TOKENS)
            parsed_list = self._extract_json_list(raw_plan)

        subtasks = self._parse_dynamic_subtasks(parsed_list or [], state.app_archetype)
        contract_text = self._extract_contract_text(raw_plan, subtasks)
        return subtasks, contract_text

    def _parse_dynamic_subtasks(self, parsed_list: list, archetype: str) -> List[Dict[str, str]]:
        valid_tasks: List[Dict[str, str]] = []
        seen_methods = set()

        for item in parsed_list:
            if not isinstance(item, dict):
                continue
            m_name = str(item.get("target_method", "")).strip()
            m_name = re.sub(r"^def\s+", "", m_name).split("(")[0].strip()
            if not m_name or not m_name.isidentifier() or m_name in RESERVED_SCAFFOLD_METHODS or m_name in seen_methods:
                continue

            args_str = str(item.get("args", "self")).strip()
            if not args_str.startswith("self"):
                args_str = f"self, {args_str}" if args_str else "self"
            if m_name == "on_button_click" and "," not in args_str:
                args_str = "self, value"
            elif m_name == "handle_key" and "," not in args_str:
                args_str = "self, key"

            title = str(item.get("title", f"Implement `{m_name}`")).strip()
            focus = str(item.get("focus", f"Implement `{m_name}({args_str})`.")).strip()
            valid_tasks.append({
                "target_method": m_name,
                "args": args_str,
                "title": title,
                "focus": focus
            })
            seen_methods.add(m_name)

        # Scan sub-task focus descriptions for any self.<helper>() calls mentioned in the plan
        # that were omitted from the JSON array, and register them as sub-tasks before the final hook
        non_method_attrs = {
            "canvas", "root", "master", "score_label", "display_var",
            "display_label", "grid_frame", "pressed_keys", "score",
            "score1", "score2", "game_over", "current_input"
        }
        referenced_helpers: List[str] = []
        for t in list(valid_tasks):
            for match in re.finditer(r"self\.([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", t["focus"]):
                h_name = match.group(1)
                if (
                    h_name not in seen_methods
                    and h_name not in RESERVED_SCAFFOLD_METHODS
                    and h_name != "reset_game"
                    and h_name not in non_method_attrs
                    and h_name not in referenced_helpers
                ):
                    referenced_helpers.append(h_name)

        for h_name in referenced_helpers:
            valid_tasks.append({
                "target_method": h_name,
                "args": "self",
                "title": f"Implement Helper `{h_name}`",
                "focus": f"Implement helper method `def {h_name}(self):` as referenced in the architectural plan."
            })
            seen_methods.add(h_name)

        # Ensure essential lifecycle entry hooks exist for the archetype
        if archetype == "WIDGET_GRID":
            if "setup_ui" not in seen_methods:
                valid_tasks.insert(0, {
                    "target_method": "setup_ui",
                    "args": "self",
                    "title": "Initialize State & Build Widget Grid UI",
                    "focus": "Initialize all `self.*` state variables required by the user specification, set initial `self.display_var.set(...)`, and create `tk.Button` widgets inside `self.grid_frame` wired to `command=lambda v=val: self.on_button_click(v)`."
                })
                seen_methods.add("setup_ui")
            if "on_button_click" not in seen_methods:
                valid_tasks.append({
                    "target_method": "on_button_click",
                    "args": "self, value",
                    "title": "Handle Button/Key Input & Update State",
                    "focus": "Process the clicked/pressed `value` according to the user specification, update application state, check win/loss/completion conditions, and update `self.display_var.set(...)`."
                })
                seen_methods.add("on_button_click")
        else:
            if "setup_game" not in seen_methods:
                valid_tasks.insert(0, {
                    "target_method": "setup_game",
                    "args": "self",
                    "title": "Initialize State & Canvas Entities",
                    "focus": "Call `self.canvas.delete('all')`, initialize all `self.*` state/velocity attributes required by the user specification, create initial canvas shapes on `self.canvas`, and update `self.score_label.config(text=...)`."
                })
                seen_methods.add("setup_game")
            if "update_game" not in seen_methods:
                valid_tasks.append({
                    "target_method": "update_game",
                    "args": "self",
                    "title": "Per-Frame Game Update, Collisions & Scoring",
                    "focus": "Execute per-frame movement, boundary/collision checks, win/loss/reset rules, and scoring updates on `self.score_label.config(text=...)` per the user specification."
                })
                seen_methods.add("update_game")
            else:
                # Ensure update_game runs after helper methods so helpers are defined first
                ug_tasks = [t for t in valid_tasks if t["target_method"] == "update_game"]
                other_tasks = [t for t in valid_tasks if t["target_method"] != "update_game"]
                valid_tasks = other_tasks + ug_tasks

        # Number the dynamic tasks cleanly (1/N .. N/N)
        total = len(valid_tasks)
        for idx, t in enumerate(valid_tasks, start=1):
            t["id"] = str(idx)
            sig = f"def {t['target_method']}({t['args']}):"
            if not t["title"].startswith("Sub-Task"):
                t["title"] = f"Sub-Task {idx}/{total}: {t['title']} (`{sig}`)"

        return valid_tasks

    def run(self, state: HarnessState):
        self.log(state, "Analyzing user specification and building execution plan...")

        state.game_name = self._extract_title(state.user_spec)
        combined_text = f"{state.game_name}\n{state.user_spec}"
        state.app_archetype = self._detect_archetype(combined_text)
        self.log(state, f"Selected target: '{state.game_name}' (Archetype: {state.app_archetype}).")

        state.subtasks, state.shared_state_contract = self._plan_dynamic_subtasks(state)

        task_summary = "\n".join(f"- {t['title']}:\n  {t['focus']}" for t in state.subtasks)
        state.development_plan = (
            f"=== ACTION PLAN ({len(state.subtasks)} SUB-TASKS | {state.app_archetype}) ===\n"
            f"{task_summary}\n\n"
            f"=== SHARED STATE & SCAFFOLD CONTRACT ===\n"
            f"{state.shared_state_contract}"
        )

        self.log(
            state,
            f"Action plan completed: decomposed '{state.game_name}' into {len(state.subtasks)} sub-tasks.",
            "SUCCESS"
        )
