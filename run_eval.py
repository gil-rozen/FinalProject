r"""
Single-command Python entrypoint for the full offline/live evaluation pipeline.

Usage:
    .\.venv\Scripts\python.exe run_eval.py
    .\.venv\Scripts\python.exe run_eval.py --offline
    .\.venv\Scripts\python.exe run_eval.py --collect --repetitions 1 --tasks pong calculator

Writes overwrite-in-place outputs under `eval_results/`:
    - eval_results/summary.txt
    - eval_results/grades.jsonl
"""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.scorer import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
