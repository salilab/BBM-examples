# BBM manuscript examples

The repository contains the Figure 3 and Figure 4 workflows and the CIA-PRI and CIA-DNA2 integrative modeling examples for IMP.

## Setup

1. Clone the repository.
2. Download `BBM-examples-data.zip` from the accompanying Zenodo record once. Extract the ZIP from the repository root.

   ```bash
   unzip -n ~/Downloads/BBM-examples-data.zip
   ```

   The archive creates a single `data/` tree with `figure3/`, `figure4/`, `CIA-PRI/`, and `CIA-DNA2/` subdirectories. Keep this tree alongside the four code folders. It contains input structures, fitted BBM parameters, and the saved tables and panels available for the manuscript figures.

3. Create and activate the supplied Conda environment. This export is for macOS arm64 and includes IMP 2.26, NumPy 2.3.5, TensorFlow Probability, pandas, and BioPandas.

   ```bash
   conda env create -f environment.yml
   conda activate imp26-bbm
   ```

The examples read `data/<example>/` and write `output/<example>/`. The commands below are given from the repository root. Script paths can also be called from another working directory.

## Figure 3 and Figure 4

Use `--plot-only` to regenerate the existing panels from the archive's score tables. The rendered manuscript panels are also available under `data/figure3/panels/` and `data/figure4/panels/`.

The Figure 4 plots cover panel 4C, both reference modes in 4D, and both crosslink conditions in 4E. The second rendering of the Figure 3 RMSD plots is in `data/figure3/panels/reproduced/`. The ZIP includes the plots and their score tables. Raw replica-exchange trajectories stay in the local run directories.

| Panel | Replot from the archive |
| --- | --- |
| Figure 3B | `bash figure3/run_3B.sh --plot-only` |
| Figure 4C | `bash figure4/run_4C.sh --plot-only` |
| Figure 4D | `bash figure4/run_4D.sh --plot-only` |
| Figure 4E without crosslinks | `bash figure4/run_4E_NoXL.sh --plot-only` |
| Figure 4E with crosslinks | `bash figure4/run_4E_WithXL.sh --plot-only` |

Omit `--plot-only` to rerun the computations with the archived BBM parameters. Figure 3B and 4C generate the curved-path structures and score them. Figure 4D runs two simulations and Figure 4E runs 100 replicates per condition. The Figure 4 trajectory diagnostics use the new sampling outputs under `output/figure4/`.

The optional `ParameterizeBBM` scripts write to `output/figure3/bbm_param/` or `output/figure4/bbm_param/`. Set `BBM_PARAMETER_DIR` to one of those directories when running a workflow with your own fits. For Figure 3B, that directory needs all three manuscript parameter sets. Inferred-mode fitting of 1GP2 requires an additional PDB ensemble passed with `--infer --ensemble-dir`.

## CIA-PRI and CIA-DNA2

Run sampling with the fitted parameters supplied in the archive. The positional argument sets the run number.

```bash
python CIA-PRI/src/bbm_modeling_ciapri.py 1
python CIA-DNA2/src/bbm_modeling_ciadna2.py 1
```

To refit an example and sample with the new parameters:

```bash
python CIA-PRI/src/bbm_parameterization_ciapri.py
python CIA-PRI/src/bbm_modeling_ciapri.py 2 --parameter-dir output/CIA-PRI/bbm_param

python CIA-DNA2/src/bbm_parameterization_ciadna2.py
python CIA-DNA2/src/bbm_modeling_ciadna2.py 2 --parameter-dir output/CIA-DNA2/bbm_param
```

The PDB order files in each ensemble retain the fitting reference and file order used in the local examples.
