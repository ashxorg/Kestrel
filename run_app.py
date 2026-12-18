#!/usr/bin/env python3
"""
One-file launcher for the Bank Transaction Anomaly & Control-Testing Engine.

    python run_app.py              # set up (first run only), build data if missing, open dashboard
    python run_app.py --refresh    # regenerate data and re-score before launching
    python run_app.py --test       # also run the pytest suite before launching
    python run_app.py --port 8502 --no-browser

Works on Windows, macOS and Linux using only the standard library to bootstrap:
  1. creates a local virtual environment in .venv (first run only)
  2. installs requirements.txt into it (again only when the file changes)
  3. runs the pipeline (synthetic data -> SQL rules -> ML triage) if outputs are missing
  4. launches the Streamlit dashboard and opens it in your browser
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_DIR = ROOT / ".venv"
REQUIREMENTS = ROOT / "requirements.txt"
REQ_MARKER = VENV_DIR / ".requirements.sha256"
DATA_DIR = ROOT / "data"
REQUIRED_OUTPUTS = [DATA_DIR / "scored_transactions.parquet", DATA_DIR / "metrics.json"]
IN_VENV_FLAG = "CONTROL_ENGINE_LAUNCHER_IN_VENV"


def step(msg: str) -> None:
    print(f"\n==> {msg}", flush=True)


def venv_python() -> Path:
    if os.name == "nt":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def run(cmd: list[str], **kwargs) -> None:
    """Run a command from the project root; exit with its code if it fails."""
    result = subprocess.run(cmd, cwd=ROOT, **kwargs)
    if result.returncode != 0:
        sys.exit(result.returncode)


# --------------------------------------------------------------------------- #
# Stage 1 - bootstrap (runs under whatever Python the user invoked)
# --------------------------------------------------------------------------- #
def bootstrap(argv: list[str]) -> None:
    if sys.version_info < (3, 10):
        sys.exit(f"Python 3.10+ is required (found {sys.version.split()[0]}).")

    py = venv_python()
    if not py.exists():
        step(f"Creating virtual environment in {VENV_DIR.name}/ (first run only)")
        venv.EnvBuilder(with_pip=True).create(VENV_DIR)

    # Hand over to the venv interpreter for everything else.
    env = {**os.environ, IN_VENV_FLAG: "1"}
    try:
        code = subprocess.call([str(py), str(Path(__file__).resolve()), *argv], cwd=ROOT, env=env)
    except KeyboardInterrupt:
        code = 0
    sys.exit(code)


# --------------------------------------------------------------------------- #
# Stage 2 - inside the virtual environment
# --------------------------------------------------------------------------- #
def ensure_requirements() -> None:
    digest = hashlib.sha256(REQUIREMENTS.read_bytes()).hexdigest()
    if REQ_MARKER.exists() and REQ_MARKER.read_text().strip() == digest:
        return
    step("Installing dependencies from requirements.txt (first run may take a few minutes)")
    run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "-q",
         "--upgrade", "pip"])
    run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "-q",
         "-r", str(REQUIREMENTS)])
    REQ_MARKER.write_text(digest)


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description="Set up and launch the audit dashboard.")
    parser.add_argument("--refresh", action="store_true",
                        help="Regenerate synthetic data and re-run the pipeline before launching.")
    parser.add_argument("--test", action="store_true", help="Run the pytest suite before launching.")
    parser.add_argument("--port", type=int, default=8501, help="Dashboard port (default 8501).")
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser tab.")
    args = parser.parse_args(argv)

    ensure_requirements()

    if args.refresh or not all(p.exists() for p in REQUIRED_OUTPUTS):
        step("Running pipeline: synthetic data -> DuckDB SQL controls -> Isolation Forest triage")
        run([sys.executable, "-m", "src.pipeline"])
    else:
        step("Using existing results in data/ (pass --refresh to rebuild)")

    if args.test:
        step("Running test suite")
        run([sys.executable, "-m", "pytest", "-q"])

    step(f"Launching dashboard at http://localhost:{args.port}  (press Ctrl+C to stop)")
    cmd = [sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"),
           "--server.port", str(args.port),
           "--server.headless", "true" if args.no_browser else "false"]
    try:
        subprocess.run(cmd, cwd=ROOT)
    except KeyboardInterrupt:
        pass
    print("\nDashboard stopped.")


if __name__ == "__main__":
    if os.environ.get(IN_VENV_FLAG) == "1":
        main(sys.argv[1:])
    else:
        bootstrap(sys.argv[1:])
