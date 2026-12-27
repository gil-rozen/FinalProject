import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import threading
import queue
import os
from state import HarnessState
from llm_client import OllamaClient
from agents.manager_agent import ManagerAgent
from tools.sandbox import SandboxRunner
from config import OLLAMA_MODEL

DEFAULT_GAME_SPEC = (
    "Build a 2-player Pong arcade game on a dark 2D canvas.\n"
    "Visuals & Entities: Draw a left paddle, a right paddle, and a central ball in white.\n"
    "Controls: Player 1 moves the left paddle up and down with 'w' and 's'. "
    "Player 2 moves the right paddle up and down with the 'Up' and 'Down' arrow keys. "
    "Keep both paddles clamped inside the top and bottom canvas boundaries.\n"
    "Mechanics & Scoring: The ball moves continuously each frame, bounces off the top and bottom walls, "
    "and reverses horizontal velocity when colliding with either paddle. If the ball passes the left edge, "
    "Player 2 scores a point and the ball resets to the center; if it passes the right edge, Player 1 scores "
    "a point and the ball resets to the center.\n"
    "Win & Reset: Update the top score banner whenever a player scores. First player to reach 5 points wins "
    "and ends the match, displaying the winner in the score banner. Pressing 'R' resets scores and restarts."
)


class HarnessGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(f"Autonomous Multi-Agent Game Harness (Ollama: {OLLAMA_MODEL})")
        self.root.geometry("1150x750")
        self.root.configure(bg="#1e1e2e")

        self.state_queue = queue.Queue()
        self.latest_state: HarnessState = None
        self.displayed_log_count = 0

        self._setup_styles()
        self._build_layout()
        self.root.after(100, self._poll_queue)

    def _setup_styles(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background="#1e1e2e")
        style.configure("TLabel", background="#1e1e2e", foreground="#cdd6f4", font=("Segoe UI", 10, "bold"))
        style.configure("TButton", background="#89b4fa", foreground="#11111b", font=("Segoe UI", 10, "bold"), padding=6)

    def _build_layout(self):
        # Top Specification Input Bar
        top_frame = ttk.Frame(self.root, padding=10)
        top_frame.pack(fill=tk.X)

        spec_frame = ttk.Frame(top_frame)
        spec_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))

        ttk.Label(spec_frame, text="Game Specification (Plain English):").pack(anchor=tk.W, pady=(0, 4))

        self.spec_input = scrolledtext.ScrolledText(
            spec_frame,
            height=6,
            font=("Segoe UI", 10),
            bg="#313244",
            fg="#cdd6f4",
            insertbackground="#cdd6f4",
            relief=tk.FLAT,
            wrap=tk.WORD,
            undo=True
        )
        self.spec_input.pack(fill=tk.X, expand=True)
        self.spec_input.insert("1.0", DEFAULT_GAME_SPEC)
        self._attach_clipboard_support(self.spec_input, readonly=False)

        btn_frame = ttk.Frame(top_frame)
        btn_frame.pack(side=tk.LEFT, anchor=tk.S, pady=(20, 0))

        self.run_btn = ttk.Button(btn_frame, text="Run Autonomous Agents", command=self.start_pipeline)
        self.run_btn.pack(fill=tk.X, pady=(0, 6))

        self.launch_btn = ttk.Button(btn_frame, text="Launch Verified Game", command=self.launch_game, state=tk.DISABLED)
        self.launch_btn.pack(fill=tk.X)

        # Main Split Pane
        paned = tk.PanedWindow(self.root, orient=tk.HORIZONTAL, bg="#181825", sashwidth=6)
        paned.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        # Left Panel: Sub-Agent Telemetry & Logs
        left_frame = ttk.Frame(paned)
        ttk.Label(left_frame, text="Sub-Agent Activity & Telemetry Stream").pack(anchor=tk.W, pady=(0, 5))

        self.log_box = scrolledtext.ScrolledText(
            left_frame, bg="#181825", fg="#a6adc8", font=("Consolas", 10), state=tk.DISABLED, wrap=tk.WORD
        )
        self.log_box.pack(fill=tk.BOTH, expand=True)
        self.log_box.tag_config("INFO", foreground="#89b4fa")
        self.log_box.tag_config("SUCCESS", foreground="#a6e3a1")
        self.log_box.tag_config("WARNING", foreground="#f9e2af")
        self.log_box.tag_config("ERROR", foreground="#f38ba8")
        self._attach_clipboard_support(self.log_box, readonly=True)
        paned.add(left_frame, width=550)

        # Right Panel: Live Code & Rules Notebook
        right_frame = ttk.Frame(paned)
        notebook = ttk.Notebook(right_frame)
        notebook.pack(fill=tk.BOTH, expand=True)

        # Tab 1: Generated Python Code
        code_tab = ttk.Frame(notebook)
        self.code_box = scrolledtext.ScrolledText(
            code_tab, bg="#11111b", fg="#cdd6f4", font=("Consolas", 10), wrap=tk.NONE, undo=True
        )
        self.code_box.pack(fill=tk.BOTH, expand=True)
        self._attach_clipboard_support(self.code_box, readonly=False)
        notebook.add(code_tab, text="Generated Game Code")

        # Tab 2: User Specification & Action Plan
        rules_tab = ttk.Frame(notebook)
        self.rules_box = scrolledtext.ScrolledText(
            rules_tab, bg="#11111b", fg="#cdd6f4", font=("Segoe UI", 10), wrap=tk.WORD, undo=True
        )
        self.rules_box.pack(fill=tk.BOTH, expand=True)
        self._attach_clipboard_support(self.rules_box, readonly=False)
        notebook.add(rules_tab, text="Specification & Action Plan")

        paned.add(right_frame, width=580)

    @staticmethod
    def _has_selection(widget: tk.Text) -> bool:
        return bool(widget.tag_ranges(tk.SEL))

    def _copy_text(self, widget: tk.Text):
        if self._has_selection(widget):
            selected = widget.get(tk.SEL_FIRST, tk.SEL_LAST)
            self.root.clipboard_clear()
            self.root.clipboard_append(selected)
            self.root.update_idletasks()
        return "break"

    def _cut_text(self, widget: tk.Text):
        if str(widget.cget("state")) == str(tk.DISABLED):
            return "break"
        if self._has_selection(widget):
            selected = widget.get(tk.SEL_FIRST, tk.SEL_LAST)
            self.root.clipboard_clear()
            self.root.clipboard_append(selected)
            self.root.update_idletasks()
            widget.delete(tk.SEL_FIRST, tk.SEL_LAST)
        return "break"

    def _paste_text(self, widget: tk.Text):
        if str(widget.cget("state")) == str(tk.DISABLED):
            return "break"
        try:
            clip = self.root.clipboard_get()
        except tk.TclError:
            return "break"
        if self._has_selection(widget):
            insert_pos = widget.index(tk.SEL_FIRST)
            widget.delete(tk.SEL_FIRST, tk.SEL_LAST)
            widget.mark_set(tk.INSERT, insert_pos)
        widget.insert(tk.INSERT, clip)
        widget.see(tk.INSERT)
        return "break"

    @staticmethod
    def _select_all_text(widget: tk.Text):
        widget.tag_add(tk.SEL, "1.0", "end-1c")
        widget.mark_set(tk.INSERT, "1.0")
        widget.see(tk.INSERT)
        return "break"

    def _attach_clipboard_support(self, widget: tk.Text, readonly: bool = False):
        # Ensure clicking focuses even disabled read-only text widgets so keyboard shortcuts work
        widget.bind("<Button-1>", lambda e: widget.focus_set(), add="+")

        # Explicit keyboard shortcuts (English layout + Insert/Delete variants)
        widget.bind("<Control-c>", lambda e: self._copy_text(widget))
        widget.bind("<Control-C>", lambda e: self._copy_text(widget))
        widget.bind("<Control-Insert>", lambda e: self._copy_text(widget))
        widget.bind("<Control-a>", lambda e: self._select_all_text(widget))
        widget.bind("<Control-A>", lambda e: self._select_all_text(widget))

        if not readonly:
            widget.bind("<Control-v>", lambda e: self._paste_text(widget))
            widget.bind("<Control-V>", lambda e: self._paste_text(widget))
            widget.bind("<Shift-Insert>", lambda e: self._paste_text(widget))
            widget.bind("<Control-x>", lambda e: self._cut_text(widget))
            widget.bind("<Control-X>", lambda e: self._cut_text(widget))
            widget.bind("<Shift-Delete>", lambda e: self._cut_text(widget))

        # Hardware keycode fallback so Ctrl+A/C/V/X/Z also work when OS keyboard layout is non-English (e.g. Hebrew)
        def _on_ctrl_keypress(event):
            # Ignore AltGr combinations (Alt modifier bit 0x20000 on Windows)
            if event.state & 0x20000:
                return None
            kc = event.keycode
            if kc == 67:  # 'C'
                return self._copy_text(widget)
            if kc == 65:  # 'A'
                return self._select_all_text(widget)
            if not readonly:
                if kc == 86:  # 'V'
                    return self._paste_text(widget)
                if kc == 88:  # 'X'
                    return self._cut_text(widget)
                if kc == 90:  # 'Z'
                    try:
                        widget.edit_undo()
                    except tk.TclError:
                        pass
                    return "break"
            return None

        widget.bind("<Control-KeyPress>", _on_ctrl_keypress)

        # Right-click context menu
        menu = tk.Menu(
            widget,
            tearoff=0,
            bg="#313244",
            fg="#cdd6f4",
            activebackground="#89b4fa",
            activeforeground="#11111b",
            font=("Segoe UI", 9),
        )
        if not readonly:
            menu.add_command(label="Cut (Ctrl+X)", command=lambda: self._cut_text(widget))
        menu.add_command(label="Copy (Ctrl+C)", command=lambda: self._copy_text(widget))
        if not readonly:
            menu.add_command(label="Paste (Ctrl+V)", command=lambda: self._paste_text(widget))
        menu.add_separator()
        menu.add_command(label="Select All (Ctrl+A)", command=lambda: self._select_all_text(widget))

        def _show_context_menu(event):
            widget.focus_set()
            has_sel = self._has_selection(widget)
            is_disabled = readonly or (str(widget.cget("state")) == str(tk.DISABLED))
            has_clip = False
            if not is_disabled:
                try:
                    has_clip = bool(self.root.clipboard_get())
                except tk.TclError:
                    has_clip = False

            if not readonly:
                menu.entryconfig("Cut (Ctrl+X)", state=tk.NORMAL if (has_sel and not is_disabled) else tk.DISABLED)
                menu.entryconfig("Paste (Ctrl+V)", state=tk.NORMAL if (has_clip and not is_disabled) else tk.DISABLED)
            menu.entryconfig("Copy (Ctrl+C)", state=tk.NORMAL if has_sel else tk.DISABLED)
            try:
                menu.tk_popup(event.x_root, event.y_root)
            finally:
                menu.grab_release()
            return "break"

        widget.bind("<Button-3>", _show_context_menu)

    def start_pipeline(self):
        user_spec = self.spec_input.get("1.0", tk.END).strip()
        if not user_spec:
            messagebox.showwarning("Input Required", "Please enter a plain-English game specification.")
            return

        self.run_btn.config(state=tk.DISABLED)
        self.launch_btn.config(state=tk.DISABLED)
        self.displayed_log_count = 0

        self.log_box.config(state=tk.NORMAL)
        self.log_box.delete("1.0", tk.END)
        self.log_box.config(state=tk.DISABLED)
        self.code_box.delete("1.0", tk.END)
        self.rules_box.delete("1.0", tk.END)

        # Run agent workflow on a background daemon thread so Tkinter doesn't freeze
        worker = threading.Thread(target=self._agent_worker, args=(user_spec,), daemon=True)
        worker.start()

    def _agent_worker(self, user_spec: str):
        llm = OllamaClient()
        manager = ManagerAgent(llm=llm, ui_callback=self._enqueue_state)
        final_state = manager.execute_workflow(user_spec)
        if not final_state.is_complete and final_state.current_code:
            failed_path = os.path.abspath("failed_candidate.py")
            with open(failed_path, "w", encoding="utf-8") as f:
                f.write(final_state.current_code)
            last_err = final_state.syntax_error if not final_state.syntax_valid else final_state.runtime_error
            summary_msg = (
                f"Verification failed. Saved unverified candidate code to '{failed_path}' for inspection "
                f"instead of launching play_game.py.\nError Summary:\n{last_err or 'Unknown verification failure.'}"
            )
            print(summary_msg)
            final_state.add_log("Manager Agent", summary_msg, "WARNING")
        self._enqueue_state(final_state)

    def _enqueue_state(self, state: HarnessState):
        self.state_queue.put(state)

    def _poll_queue(self):
        while not self.state_queue.empty():
            state: HarnessState = self.state_queue.get_nowait()
            self.latest_state = state
            self._update_ui(state)
        self.root.after(100, self._poll_queue)

    def _update_ui(self, state: HarnessState):
        # Append new logs
        new_logs = state.logs[self.displayed_log_count:]
        if new_logs:
            self.log_box.config(state=tk.NORMAL)
            for entry in new_logs:
                header = f"[{entry.timestamp}] [{entry.agent_name}]\n"
                body = f"{entry.message}\n{'-'*50}\n"
                self.log_box.insert(tk.END, header, entry.level)
                self.log_box.insert(tk.END, body)
            self.log_box.see(tk.END)
            self.log_box.config(state=tk.DISABLED)
            self.displayed_log_count = len(state.logs)

        # Update Code Viewer
        if state.current_code:
            self.code_box.delete("1.0", tk.END)
            self.code_box.insert(tk.END, state.current_code)

        # Update Specification & Action Plan Viewer
        if state.user_spec or state.development_plan:
            self.rules_box.delete("1.0", tk.END)
            combined = (
                f"=== USER SPECIFICATION ===\n{state.user_spec}\n\n"
                f"{state.development_plan}"
            )
            self.rules_box.insert(tk.END, combined)

        # Check completion status to re-enable buttons
        if state.is_complete or state.iteration >= 5 or any(l.level == "ERROR" and "Critical" in l.message for l in state.logs):
            self.run_btn.config(state=tk.NORMAL)
            if state.is_complete and state.current_code:
                self.launch_btn.config(state=tk.NORMAL)

    def launch_game(self):
        if not self.latest_state or not self.latest_state.current_code:
            return
        if not self.latest_state.is_complete:
            failed_path = os.path.abspath("failed_candidate.py")
            with open(failed_path, "w", encoding="utf-8") as f:
                f.write(self.latest_state.current_code)
            last_err = self.latest_state.syntax_error if not self.latest_state.syntax_valid else self.latest_state.runtime_error
            print(f"Cannot launch unverified game. Candidate saved to {failed_path}.\nError:\n{last_err}")
            return
        SandboxRunner.launch_interactive(self.latest_state.current_code)

if __name__ == "__main__":
    root = tk.Tk()
    app = HarnessGUI(root)
    root.mainloop()
