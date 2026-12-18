#!/usr/bin/env sh
# Build the synthetic demo dataset on first start so the console is never empty.
# The PaySim run is built separately (docker compose run --rm paysim) because it takes minutes.
set -e
if [ ! -f data/metrics.json ] && [ "${SKIP_DEMO_BUILD:-0}" != "1" ]; then
  echo "First start: building the synthetic demo dataset..."
  python -m src.pipeline
fi
exec "$@"
