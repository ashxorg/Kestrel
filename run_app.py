#!/usr/bin/env python3
"""
One-file launcher for the Bank Transaction Anomaly & Control-Testing Engine.

    python run_app.py              # set up (first run only), build data if missing, open the console
    python run_app.py --refresh    # regenerate the demo data and re-score before launching
    python run_app.py --test       # also run the pytest suite before launching
    python run_app.py --skip-paysim  # do not build the PaySim run even if the CSV is present
    python run_app.py --port 8502 --no-browser

Works on Windows, macOS and Linux using only the standard library to bootstrap:
  1. creates a local virtual environment in .venv (first run only)
  2. installs requirements.txt into it (again only when the file changes)
  3. runs the demo pipeline (synthetic data -> SQL rules -> ML triage) if outputs are missing
  4. builds the PaySim medallion run (~8 min on a laptop, once) when the Kaggle CSV is in dataset/
  5. reports whether a local Ollama model is available for the AI copilot (optional, free)
  6. launches the Streamlit console and opens it in your browser
"""

from __future__ import annotations

import argparse
import contextlib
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
PAYSIM_METRICS = DATA_DIR / "paysim" / "metrics.json"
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
    # Runs under whatever interpreter the user invoked, so the floor must be checked at runtime.
    if sys.version_info < (3, 10):  # noqa: UP036
        sys.exit(f"Python 3.10+ is required (found {sys.version.split()[0]}).")

    py = venv_python()
    if not py.exists():
        step(f"Setting up a private Python space in {VENV_DIR.name}/ (first run only)")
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
    step("Installing what the app needs (the first run may take a few minutes)")
    run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "-q",
         "--upgrade", "pip"])
    run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "-q",
         "-r", str(REQUIREMENTS)])
    REQ_MARKER.write_text(digest)


def report_local_ai() -> None:
    """Say whether the free local copilot is available; the console works either way."""
    try:
        from src import llm
        status = llm.status()
    except Exception:  # the console degrades gracefully, so never block the launch
        return
    if status.available:
        print(f"    Private AI assistant: ready ({status.model}, running on this computer)")
    else:
        print("    Private AI assistant: off - simpler ready-made answers will be used. "
              "To turn it on: install the free Ollama app, then run `ollama pull qwen2.5:3b`.")


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description="Set up and launch the audit dashboard.")
    parser.add_argument("--refresh", action="store_true",
                        help="Regenerate synthetic data and re-run the pipeline before launching.")
    parser.add_argument("--test", action="store_true", help="Run the pytest suite before launching.")
    parser.add_argument("--skip-paysim", action="store_true",
                        help="Do not build the PaySim run even when its CSV is in dataset/.")
    parser.add_argument("--port", type=int, default=8501, help="Dashboard port (default 8501).")
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser tab.")
    args = parser.parse_args(argv)

    ensure_requirements()

    if args.refresh or not all(p.exists() for p in REQUIRED_OUTPUTS):
        step("Creating the sample bank data, applying the rules and working out risk scores")
        run([sys.executable, "-m", "src.pipeline"])
    else:
        step("Using the results already in data/ (add --refresh to create them again)")

    from src.paysim.pipeline import find_source  # needs the venv's packages, so imported here

    paysim_source = find_source()
    if paysim_source.exists() and not PAYSIM_METRICS.exists() and not args.skip_paysim:
        step("Preparing the PaySim data (6.36 million payments; a few minutes, the first time only)")
        run([sys.executable, "-u", "-m", "src.paysim"])
    elif not paysim_source.exists() and not PAYSIM_METRICS.exists():
        print("    No PaySim file in dataset/ - the app will show the sample bank data only.")

    report_local_ai()

    if args.test:
        step("Installing the test tools and running the automated tests")
        run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "-q",
             "-r", str(ROOT / "requirements-dev.txt")])
        run([sys.executable, "-m", "pytest", "-q"])

    step(f"Opening Fraud Check at http://localhost:{args.port}  (press Ctrl+C to stop)")
    cmd = [sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"),
           "--server.port", str(args.port),
           "--server.headless", "true" if args.no_browser else "false"]
    with contextlib.suppress(KeyboardInterrupt):
        subprocess.run(cmd, cwd=ROOT)
    print("\nFraud Check stopped.")


if __name__ == "__main__":
    if os.environ.get(IN_VENV_FLAG) == "1":
        main(sys.argv[1:])
    else:
        bootstrap(sys.argv[1:])
