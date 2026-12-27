#!/usr/bin/env bash
set -euo pipefail

src="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/src"

if [[ $# == 1 && $1 == --plot-only ]]; then
    python "$src/PlotBBMScoreDrivenDoubleWell2D.py" --mode0-radius-x 8 --mode0-radius-y 18 --mode1-step 12
    exit
elif [[ $# != 0 ]]; then
    echo "Usage: $0 [--plot-only]" >&2
    exit 2
fi

output="$(cd -- "$src/../.." && pwd)/output/figure4"
python "$src/gridpdbgenerator_curved_mode0_mode1_paths.py"
python "$src/ScoreCurvedModePaths.py" --score --n-sample 0
python "$src/PlotBBMScoreDrivenDoubleWell2D.py" --mode0-radius-x 8 --mode0-radius-y 18 --mode1-step 12 \
    --records-csv "$output/bbm_score_qt_records_curvedpaths.csv"
