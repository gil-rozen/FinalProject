"""
Hardcoded 10-task offline evaluation benchmark suite.

`TaskSpec.category` is strictly for offline reporting and filtering; it must
NEVER be passed to the agent pipeline. All `user_spec` prompts are strictly
scaffold-agnostic (no Canvas, Grid, Frame, Widget, Tkinter, scaffold,
archetype, or internal method/class names).
"""

from dataclasses import dataclass
import re
import sys
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    category: str  # Reporting/filtering only; NEVER passed to the agent
    user_spec: str


EXPECTED_TASK_COUNT = 10

# Case-insensitive forbidden scaffold/UI-leak keywords and internal harness identifiers
FORBIDDEN_SCAFFOLD_KEYWORDS: Tuple[str, ...] = (
    "canvas",
    "grid",
    "frame",
    "widget",
    "tkinter",
    "tk",
    "ttk",
    "scaffold",
    "archetype",
    "arcadegame",
    "widgetgridapp",
    "canvas_arcade",
    "widget_grid",
    "setup_game",
    "update_game",
    "handle_key",
    "reset_game",
    "setup_ui",
    "on_button_click",
    "grid_frame",
    "display_var",
    "score_label",
    "pressed_keys",
    "check_collision",
    "mainloop",
)

TASKS: Tuple[TaskSpec, ...] = (
    TaskSpec(
        task_id="pong",
        category="realtime_arcade",
        user_spec=(
            "Build a desktop Pong game for two players or a single player against an automated opponent, "
            "with the mode selectable before starting or between rounds. Display a playfield containing "
            "two opposing paddles, a moving ball, a center divider, and clear score indicators for both "
            "sides alongside a live match status message. Paddles move smoothly along their axis in "
            "response to responsive keyboard controls, and the computer opponent tracks the ball with a "
            "bounded speed so rallies remain fair and beatable. Collisions with the top and bottom "
            "boundaries reflect the ball vertically; collisions with a paddle reflect it back with slight "
            "angle variation based on impact offset and a gradual speed cap. When the ball passes a paddle "
            "past the outer edge, award a point to the opponent, briefly pause or reset the serve, and "
            "announce round or match completion once a target score is reached. Include controls to "
            "pause/resume, start a new round, and reset the match state."
        ),
    ),
    TaskSpec(
        task_id="calculator",
        category="math_ui",
        user_spec=(
            "Build a desktop calculator application supporting standard arithmetic operations (addition, "
            "subtraction, multiplication, division), decimal input, sign toggling, percentage/clear "
            "controls, and a chained calculation history readout. Display an expression/input line, a "
            "primary result display, and a compact list or panel showing recent completed calculations. "
            "Users can enter numbers and operators via clickable controls or matching keyboard keys, "
            "including decimal point validation so multiple dots cannot be entered in one operand. Handle "
            "division by zero, malformed expressions, and numeric overflow gracefully with a clear error "
            "state rather than crashing, and allow recovery via clear or backspace actions. Include a "
            "reset control that clears the active entry and optionally preserves or resets session history."
        ),
    ),
    TaskSpec(
        task_id="hangman",
        category="word_game",
        user_spec=(
            "Build a desktop Hangman word-guessing game with a curated word bank across optional "
            "categories or difficulty levels. Display the active word as masked slots showing revealed "
            "letters, a visual progression indicator representing remaining mistakes, a list of guessed "
            "letters (separated into hits and misses), remaining attempts, and a status banner. Players "
            "can guess letters via clickable letter controls or keyboard input; repeating an already "
            "guessed letter must be ignored safely with feedback rather than penalized. Each wrong guess "
            "advances the mistake counter and updates the visual indicator; revealing all letters triggers "
            "a win state, and exhausting allowed mistakes triggers a loss state revealing the target word. "
            "Include a control to start a new word/round while tracking wins, losses, and streaks across "
            "the session."
        ),
    ),
    TaskSpec(
        task_id="simon",
        category="memory_game",
        user_spec=(
            "Build a desktop Simon memory sequence game featuring four distinct colored/labeled zones and "
            "clear round/score/best-score indicators. At the start of a round, the game plays back a "
            "growing sequence of zone activations with distinct visual highlights and clear timing, while "
            "blocking player input during playback so clicks cannot corrupt the pattern. Once playback "
            "finishes, switch to input mode and require the player to reproduce the sequence step by step; "
            "each valid press confirms progress, while an incorrect press ends the round and shows the "
            "reached length. Completing the full sequence advances to the next round with one additional "
            "step after a short pause. Include controls to start/replay a round, toggle strict or relaxed "
            "pacing if desired, and reset session records."
        ),
    ),
    TaskSpec(
        task_id="breakout",
        category="realtime_arcade",
        user_spec=(
            "Build a desktop Breakout brick-breaker game with a movable bottom paddle, a bouncing ball, "
            "multiple rows of destructible targets/bricks (optionally with point tiers), lives/score "
            "counters, and a game-state banner. Keyboard or pointer input moves the paddle horizontally "
            "within the playfield bounds without leaving the arena. The ball bounces off side and top "
            "walls and reflects off the paddle with angle control based on where it hits; hitting a target "
            "removes it, adds score, and reflects the ball. Losing the ball decrements lives and either "
            "relaunches from the paddle or ends the match if no lives remain; clearing all targets "
            "advances to the next wave or triggers victory. Include controls to launch/pause, restart the "
            "current wave, and reset the entire game."
        ),
    ),
    TaskSpec(
        task_id="tic_tac_toe",
        category="board_turn_based",
        user_spec=(
            "Build a desktop Tic-Tac-Toe game for two alternating players (`X` and `O`) or a single player "
            "against a deterministic computer opponent, selectable before or during a match. Display a "
            "clear 3x3 board where each cell shows its current mark or remains empty, alongside a status "
            "banner indicating whose turn it is, current scores across rounds, and the active mode. "
            "Clicking an empty cell places the active player's mark, prevents overwriting occupied cells "
            "or playing after a round ends, and immediately checks for three-in-a-row (rows, columns, "
            "diagonals) or a full-board draw. When playing against the computer, the opponent must choose "
            "a valid legal move automatically after a brief perceptible pause. Provide a control to start "
            "a new round while keeping session scores and a control to reset the entire match."
        ),
    ),
    TaskSpec(
        task_id="interactive_story",
        category="narrative_state_machine",
        user_spec=(
            "Build a branching interactive text adventure game set in a sealed research station where the "
            "player makes choices to survive and escape. Present the current scene title, rich narrative "
            "description, and status indicators (health, energy, key items collected, and turn count). "
            "Each scene offers 2 to 4 distinct numbered or clickable choices; some choices may require a "
            "specific item or cost health/energy, and unavailable choices should be clearly marked rather "
            "than crashing. Selecting a choice updates the player state, records the decision in a compact "
            "history log, transitions to the next scene, and eventually reaches multiple distinct endings "
            "(successful escape, containment failure, or secret archive ending). Include a restart button "
            "that resets state and history cleanly, plus an optional back/undo action if the player wants "
            "to test another branch."
        ),
    ),
    TaskSpec(
        task_id="minesweeper",
        category="grid_logic",
        user_spec=(
            "Build a classic desktop Minesweeper game on a compact board (such as 9x9 with 10 mines). Show "
            "remaining mine/flag count, elapsed timer, and game state (ready, playing, won, lost). Primary "
            "interaction reveals a cell; secondary interaction toggles a flag on unrevealed cells and "
            "prevents accidental reveals on flagged cells. The first reveal must always be safe so the "
            "player cannot lose on move one. Revealing an empty cell automatically uncovers connected "
            "zero-adjacent cells; revealing a mine ends the game and reveals all mines. Winning occurs "
            "when all non-mine cells are revealed. Include a clear restart control with a distinct "
            "face/status indicator."
        ),
    ),
    TaskSpec(
        task_id="game_2048",
        category="grid_logic",
        user_spec=(
            "Build a desktop 2048 tile-sliding game on a 4x4 board with live score, best score, and "
            "game-state indicators. Directional input slides and merges matching tiles along the chosen "
            "axis, ensuring each tile merges at most once per move and spawning a new tile (2 or 4) only "
            "when the board actually changes. Track whether any legal moves remain; if no moves are "
            "possible, transition to a game-over state, and if a target tile is reached, show a "
            "celebratory prompt that allows continuing play. Include controls to undo the last move if "
            "supported and to start a new game while preserving the best score."
        ),
    ),
    TaskSpec(
        task_id="bulls_and_cows",
        category="logic_deduction",
        user_spec=(
            "Build a desktop Bulls and Cows (code-breaking) game where the player deduces a secret "
            "multi-digit code with unique digits (default length 4). Display a scrollable guess history "
            "listing each attempt, exact matches (bulls, right digit in right position), partial matches "
            "(cows, right digit in wrong position), remaining attempts, and a status banner. Players can "
            "submit guesses via input field/buttons or keyboard enter, with validation rejecting duplicate "
            "digits, wrong lengths, or non-numeric input gracefully without consuming an attempt. Winning "
            "occurs on an exact match; running out of attempts reveals the secret code and ends the round. "
            "Include controls to start a new secret code, toggle difficulty/length, and reset session "
            "statistics."
        ),
    ),
)

TASKS_BY_ID: Dict[str, TaskSpec] = {task.task_id: task for task in TASKS}


def get_task(task_id: str) -> TaskSpec:
    """Return a single `TaskSpec` by `task_id`."""
    if task_id not in TASKS_BY_ID:
        raise KeyError(f"Unknown task_id '{task_id}'. Available: {list(TASKS_BY_ID.keys())}")
    return TASKS_BY_ID[task_id]


def list_tasks(category: Optional[str] = None) -> List[TaskSpec]:
    """Return all tasks, optionally filtered by reporting `category`."""
    if category is None:
        return list(TASKS)
    return [t for t in TASKS if t.category == category]


_PLURALIZABLE_SCAFFOLD_KEYWORDS = {
    "canvas",
    "grid",
    "frame",
    "widget",
    "scaffold",
    "archetype",
}


def find_scaffold_leaks(user_spec: str) -> List[str]:
    """Return any forbidden scaffold-hint keywords (including plural forms) found in `user_spec`."""
    hits: List[str] = []
    for kw in FORBIDDEN_SCAFFOLD_KEYWORDS:
        suffix = r"(?:es|s)?" if kw in _PLURALIZABLE_SCAFFOLD_KEYWORDS else ""
        if re.search(rf"\b{re.escape(kw)}{suffix}\b", user_spec, flags=re.IGNORECASE):
            hits.append(kw)
    return hits


def validate_task_suite(tasks: Sequence[TaskSpec] = TASKS) -> List[str]:
    """Validate task count, unique IDs, non-empty specs, and scaffold-agnostic phrasing."""
    errors: List[str] = []
    if len(tasks) != EXPECTED_TASK_COUNT:
        errors.append(f"Expected {EXPECTED_TASK_COUNT} tasks, found {len(tasks)}.")

    seen_ids = set()
    for idx, task in enumerate(tasks, start=1):
        if not task.task_id or not task.task_id.strip():
            errors.append(f"Task #{idx} has an empty task_id.")
        elif task.task_id in seen_ids:
            errors.append(f"Duplicate task_id detected: '{task.task_id}'.")
        else:
            seen_ids.add(task.task_id)

        if not task.category or not task.category.strip():
            errors.append(f"Task '{task.task_id}' has an empty category.")

        if not task.user_spec or not task.user_spec.strip():
            errors.append(f"Task '{task.task_id}' has an empty user_spec.")
        else:
            leaks = find_scaffold_leaks(task.user_spec)
            if leaks:
                errors.append(
                    f"Task '{task.task_id}' contains forbidden scaffold-hint keyword(s): {leaks}"
                )

    return errors


if __name__ == "__main__":
    issues = validate_task_suite()
    if issues:
        for issue in issues:
            print(f"[FAIL] {issue}", file=sys.stderr)
        sys.exit(1)
    print(f"[OK] Validated {len(TASKS)} scaffold-agnostic tasks: {[t.task_id for t in TASKS]}")
