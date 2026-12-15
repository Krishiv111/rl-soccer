"""Helpers shared by the experiment scripts."""
from __future__ import annotations

import subprocess
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def git_state() -> dict:
    """The commit this run used, and whether there were uncommitted changes."""

    def git(*args):
        out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
        return out.stdout.strip() if out.returncode == 0 else None

    return {"commit": git("rev-parse", "HEAD") or "no commits yet", "dirty": bool(git("status", "--porcelain"))}


def new_results_dir(name: str) -> Path:
    """results/<name>/<timestamp>/, created."""
    out = ROOT / "results" / name / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    return out
