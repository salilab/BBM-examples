"""Parameterization shared by the Figure 4 fit entry points."""

import argparse
from pathlib import Path

from IMP.bbm import parameterize

from example_paths import DATA_DIR, OUTPUT_DIR


def main(kappa, sigma, mode_count):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-i", "--infer", action="store_true",
                        help="Infer binding modes from a supplied PDB ensemble.")
    parser.add_argument("--ensemble-dir", type=Path, help="PDB ensemble for inferred binding modes.")
    args = parser.parse_args()
    out_dir = OUTPUT_DIR / "bbm_param"

    if args.infer:
        pdb_files = sorted(args.ensemble_dir.glob("*.pdb")) if args.ensemble_dir else []
        if len(pdb_files) < 5:
            parser.error("--infer needs --ensemble-dir with at least five PDB files.")
        out_dir.mkdir(parents=True, exist_ok=True)
        parameterize.params_from_inferred_binding_modes(
            pdb_files=[str(path) for path in pdb_files],
            out_prefix=str(out_dir / "1gp2_gvmf"),
            dbscan_eps=0.1, dbscan_min_samples=5, n_m_steps=10, n_steps=100,
            write_json=True,
        )
    else:
        references = DATA_DIR / "1gp2-alpha-beta_superimposed"
        out_dir.mkdir(parents=True, exist_ok=True)
        parameterize.params_from_given_binding_modes(
            pdb_files=[str(references / f"model_{i}_sup.pdb") for i in range(mode_count)],
            out_prefix=str(out_dir / f"1gp2_gvmf_{kappa}_{sigma}"),
            weights=[1.0 / mode_count] * mode_count,
            kappa=kappa, sigma=sigma, write_json=True,
        )
