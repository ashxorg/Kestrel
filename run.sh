#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# Bank Transaction Anomaly & Control-Testing Engine - one-command runner
#
#   ./run.sh          generate data -> SQL rules + ML triage -> pytest -> summary
#   ./run.sh --paysim also build the PaySim medallion run from dataset/ (~8 min)
#   ./run.sh --app    same as above, then launch the Streamlit console
# -----------------------------------------------------------------------------
set -euo pipefail

cd "$(dirname "$0")"

LAUNCH_APP=0
PAYSIM=0
for arg in "$@"; do
  case "$arg" in
    --app) LAUNCH_APP=1 ;;
    --paysim) PAYSIM=1 ;;
    -h|--help)
      sed -n '2,8p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg (use --app, --paysim or --help)" >&2
      exit 1
      ;;
  esac
done

# Resolve a Python interpreter: prefer the project virtualenv (POSIX or Windows layout).
if [[ -x ".venv/bin/python" ]]; then
  PY=".venv/bin/python"
elif [[ -x ".venv/Scripts/python.exe" ]]; then
  PY=".venv/Scripts/python.exe"
elif command -v python3 >/dev/null 2>&1; then
  PY="python3"
else
  PY="python"
fi

banner() {
  printf '\n\033[1;36m==> %s\033[0m\n' "$1"
}

banner "Using interpreter: $PY ($($PY --version 2>&1))"

banner "[1/4] Generating deterministic synthetic transactions (seed=42)"
"$PY" -m src.generate_data

banner "[2/4] Running DuckDB control rules + Isolation Forest triage pipeline"
"$PY" -m src.pipeline --skip-generate

banner "[3/4] Running pytest suite"
"$PY" -m pytest -q

banner "[4/4] Benchmark summary (data/metrics.json)"
"$PY" - <<'PYEOF'
import json
from pathlib import Path

path = Path("data/metrics.json")
if not path.exists():
    raise SystemExit("data/metrics.json was not produced - check the pipeline output above.")
m = json.loads(path.read_text())
rows = m["comparison"]
hdr = f"{'Approach':<26}{'Precision':>10}{'Recall':>9}{'F1':>8}{'Flagged':>10}"
print(hdr)
print("-" * len(hdr))
fmt = lambda v: "n/a" if v is None else f"{v:.3f}"
for r in rows:
    print(f"{r['approach']:<26}{fmt(r['precision']):>10}{fmt(r['recall']):>9}{fmt(r['f1']):>8}{r['flagged']:>10,}")
q = m["queue"]
print()
print(f"High-priority review queue : {q['static_rules_queue']:,} (rules) -> {q['triage_priority_queue']:,} (triage)")
print(f"Queue reduction            : {q['queue_reduction_pct']:.1f}%")
print(f"Est. analyst hours saved   : {q['analyst_hours_saved']:.1f} h per 30-day cycle @ {q['minutes_per_case']} min/case")
PYEOF

if [[ "$PAYSIM" -eq 1 ]]; then
  banner "PaySim medallion run: bronze -> data contract -> silver -> models -> gold -> evaluation"
  "$PY" -u -m src.paysim
fi

if [[ "$LAUNCH_APP" -eq 1 ]]; then
  banner "Launching Streamlit console (Ctrl+C to stop)"
  exec "$PY" -m streamlit run app.py
else
  printf '\nDone. Launch the console with:  streamlit run app.py   (or ./run.sh --app)\n'
fi
