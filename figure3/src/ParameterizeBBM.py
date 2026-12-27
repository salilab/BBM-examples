"""Fit a single-well BBM restraint for Figure 3."""

import argparse
from pathlib import Path

from IMP.bbm import parameterize

from example_paths import DATA_DIR, OUTPUT_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kappa", type=float, default=1.0)
    parser.add_argument("--sigma", type=float, default=1.0)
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
        reference = DATA_DIR / "1gp2-alpha-beta_superimposed" / "model_0_sup.pdb"
        token = "base" if (args.kappa, args.sigma) == (1.0, 1.0) else f"{args.kappa}_{args.sigma}"
        out_dir.mkdir(parents=True, exist_ok=True)
        parameterize.params_from_given_binding_modes(
            pdb_files=[str(reference)],
            out_prefix=str(out_dir / f"1gp2_gvmf_{token}"),
            weights=[1.0], kappa=args.kappa, sigma=args.sigma,
        )


if __name__ == "__main__":
    main()
