#!/usr/bin/env bash
set -euo pipefail

src="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/src"

if [[ $# == 1 && $1 == --plot-only ]]; then
    python "$src/plot_4D.py" --plot-only
    exit
elif [[ $# != 0 ]]; then
    echo "Usage: $0 [--plot-only]" >&2
    exit 2
fi

python "$src/bbm_modeling-4D-mode0.py" 100 1
python "$src/bbm_modeling-4D-mode1.py" 100 1
python "$src/plot_4D.py"
