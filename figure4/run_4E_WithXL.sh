#!/usr/bin/env bash
set -euo pipefail

src="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/src"

if [[ $# == 1 && $1 == --plot-only ]]; then
    python "$src/plot_4E_withXL.py" --plot-only
    exit
elif [[ $# != 0 ]]; then
    echo "Usage: $0 [--plot-only]" >&2
    exit 2
fi

for i in {1..100}; do
    python "$src/bbm_modeling-4E-WithXL.py" 100 1 "$i"
done
python "$src/plot_4E_withXL.py" --recompute
