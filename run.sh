#!/usr/bin/env bash
# Convenience wrapper around orchestrator.py.
#
# Examples:
#   ./run.sh                          # run every step
#   ./run.sh --step cluster           # just one step
#   ./run.sh --from cluster           # from a step onward
#   ./run.sh --skip visualize         # skip a step
#   ./run.sh --only ingest,cluster    # explicit list
#   ./run.sh --enrich                 # full-text ingestion (slower, richer)

set -euo pipefail

cd "$(dirname "$0")"

# Auto-load .env if present (export every KEY=VAL)
if [[ -f .env ]]; then
    set -a
    # shellcheck disable=SC1091
    source .env
    set +a
fi

# Activate the conda env if available and not already active
if [[ -z "${CONDA_DEFAULT_ENV:-}" ]] && command -v conda >/dev/null 2>&1; then
    # shellcheck source=/dev/null
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate news_summary 2>/dev/null || \
        echo "note: conda env 'news_summary' not found — running with current python."
fi

python orchestrator.py "$@"
