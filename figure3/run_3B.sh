#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
src="$root/figure3/src"
data="$root/data/figure3"
output="$root/output/figure3"
parameters="${BBM_PARAMETER_DIR:-$data}"

if [[ $# == 1 && $1 == --plot-only ]]; then
    for token in 50.0_1.0 50.0_5.0 1.0_5.0; do
        name="1gp2_gvmf_${token}_params"
        plot_args=(--plot-only --records-csv "$data/panels/figure3_curved_path_scores_${name}.csv")
        if [[ $token == 50.0_1.0 ]]; then
            plot_args+=(--rmsd-xlim -0.5 30 --rmsd-ylim -0.1 6)
        fi
        python "$src/Figure3_CurvedPaths_single.py" "${plot_args[@]}"
    done
    exit
elif [[ $# != 0 ]]; then
    echo "Usage: $0 [--plot-only]" >&2
    exit 2
fi

python "$src/gridpdbgenerator_curved_mode0_mode1_paths.py"

# κ = 50, σ = 1 Å
python "$src/Figure3_CurvedPaths_single.py" \
    --params-pkl "$parameters/1gp2_gvmf_50.0_1.0_params.pkl"

# κ = 50, σ = 5 Å
python "$src/Figure3_CurvedPaths_single.py" \
    --params-pkl "$parameters/1gp2_gvmf_50.0_5.0_params.pkl"

# κ = 1, σ = 5 Å
python "$src/Figure3_CurvedPaths_single.py" \
    --params-pkl "$parameters/1gp2_gvmf_1.0_5.0_params.pkl"

#Replot without rescoring
python "$src/Figure3_CurvedPaths_single.py" \
    --params-pkl "$parameters/1gp2_gvmf_50.0_1.0_params.pkl" \
    --plot-only \
    --rmsd-xlim -0.5 30 \
    --rmsd-ylim -0.1 6



# κ = 50, σ = 1 Å
python "$src/RescoreBBMSingleParameter.py" \
    --records-csv "$data/bbm_score_qt_records_curvedpaths.csv" \
    --params-pkl "$parameters/1gp2_gvmf_50.0_1.0_params.pkl" \
    --parameter 50,1 \
    --output-csv "$output/bbm_score_qt_records_k50_s1.csv"

# κ = 50, σ = 5 Å
python "$src/RescoreBBMSingleParameter.py" \
    --records-csv "$data/bbm_score_qt_records_curvedpaths.csv" \
    --params-pkl "$parameters/1gp2_gvmf_50.0_5.0_params.pkl" \
    --parameter 50,5 \
    --output-csv "$output/bbm_score_qt_records_k50_s5.csv"

# κ = 1, σ = 5 Å
python "$src/RescoreBBMSingleParameter.py" \
    --records-csv "$data/bbm_score_qt_records_curvedpaths.csv" \
    --params-pkl "$parameters/1gp2_gvmf_1.0_5.0_params.pkl" \
    --parameter 1,5 \
    --output-csv "$output/bbm_score_qt_records_k1_s5.csv"




#κ = 50; σ=1
python "$src/PlotCurvedModePathsRadialWells_ParameterSweep.py" \
    --records-csv "$output/bbm_score_qt_records_k50_s1.csv" \
    --score-column delta_score_k50_s1 \
    --score-transform none \
    --coordinate-source bbm \
    --rendering-mode direct \
    --only-mode mode0 \
    --fixed-vmin 0 \
    --fixed-vmax 3 \
    --data-xmax 15 \
    --data-ymax 120 \
    --plot-xmax 15 \
    --plot-ymax 120 \
    --boundary-score 10 \
    --skip-diagnostics \
    --grid-x 400 \
    --grid-y 500 \
    --n-bins-x 10 \
    --n-bins-y 10 \
    --levels 120 \
    --hline-y 45 \
    --hline-color red \
    --refline-width 2 \
    --gaussian-smoothing 20.0 \
    --panel-title "κ=50, σ=1 Å" \
    --output-dir "$output/BBM_single_well" \
    --output-prefix BBM_mode0_k50_s1 \
    --hide-all-text


#κ = 50; σ=5
python "$src/PlotCurvedModePathsRadialWells_ParameterSweep.py" \
    --records-csv "$output/bbm_score_qt_records_k50_s5.csv" \
    --score-column delta_score_k50_s5 \
    --score-transform none \
    --coordinate-source bbm \
    --rendering-mode direct \
    --only-mode mode0 \
    --fixed-vmin 0 \
    --fixed-vmax 3 \
    --data-xmax 15 \
    --data-ymax 120 \
    --plot-xmax 15 \
    --plot-ymax 120 \
    --boundary-score 10 \
    --skip-diagnostics \
    --grid-x 400 \
    --grid-y 500 \
    --n-bins-x 10 \
    --n-bins-y 10 \
    --levels 120 \
    --hline-y 45 \
    --vline-x 11 \
    --hline-color red \
    --vline-color green \
    --refline-width 2 \
    --gaussian-smoothing 20.0 \
    --panel-title "κ=50, σ=5 Å" \
    --output-dir "$output/BBM_single_well" \
    --output-prefix BBM_mode0_k50_s5 \
    --hide-all-text

#κ = 1; σ=5
python "$src/PlotCurvedModePathsRadialWells_ParameterSweep.py" \
    --records-csv "$output/bbm_score_qt_records_k1_s5.csv" \
    --score-column delta_score_k1_s5 \
    --score-transform none \
    --coordinate-source bbm \
    --rendering-mode direct \
    --only-mode mode0 \
    --fixed-vmin 0 \
    --fixed-vmax 3 \
    --data-xmax 15 \
    --data-ymax 120 \
    --plot-xmax 15 \
    --plot-ymax 120 \
    --boundary-score 10 \
    --skip-diagnostics \
    --grid-x 400 \
    --grid-y 500 \
    --n-bins-x 18 \
    --n-bins-y 10 \
    --levels 120 \
    --vline-x 11 \
    --vline-color green \
    --refline-width 2 \
    --gaussian-smoothing 20.0 \
    --panel-title "κ=1, σ=5 Å" \
    --output-dir "$output/BBM_single_well" \
    --output-prefix BBM_mode0_k1_s5 \
    --hide-all-text
