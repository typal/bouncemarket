#!/usr/bin/env bash
# Benchmark entrypoint: replays frozen recorded drops (data/fixtures.jsonl) through sim.py.
# Offline and deterministic; prints METRIC lines (primary: match_frac, higher is better).
set -euo pipefail
cd "$(dirname "$0")"
python3 -c 'import sim' # fail fast on syntax errors
python3 bench.py
