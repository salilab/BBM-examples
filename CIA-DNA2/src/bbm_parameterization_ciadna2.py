"""Fit BBM restraints for the five CIA-DNA2 interfaces."""

from glob import glob
from pathlib import Path

from IMP.bbm import parameterize


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "CIA-DNA2"
OUTPUT_DIR = ROOT / "output" / "CIA-DNA2" / "bbm_param"

# Interface directory, chain order, DBSCAN epsilon and minimum samples.
INTERFACES = (
    ("ciao1_cia2b", "A", "B", 0.05, 5),
    ("cia2b_mms19", "B", "C", 0.05, 5),
    ("ciao1_dna2", "A", "D", 0.2, 4),
    ("mms19_dna2", "C", "D", 0.08, 4),
    ("cia2b_dna2", "B", "D", 0.18, 6),
)


def main():
    pdb_dir = DATA_DIR / "AF3-pdbfiles" / "CIA-DNA2"
    for interface, chain1, chain2, eps, min_samples in INTERFACES:
        interface_dir = pdb_dir / interface
        order_file = interface_dir / "pdb_order.txt"
        if order_file.is_file():
            pdb_files = [str(interface_dir / name) for name in order_file.read_text().splitlines()]
        else:
            pdb_files = glob(str(interface_dir / "*.pdb"))
        if not pdb_files:
            raise FileNotFoundError(f"No PDB files found in {interface_dir}. Extract the example data first.")

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Parameterizing {interface}")
        parameterize.params_from_inferred_binding_modes(
            pdb_files=pdb_files,
            selection1=chain1,
            selection2=chain2,
            out_prefix=str(OUTPUT_DIR / interface),
            dbscan_eps=eps,
            dbscan_min_samples=min_samples,
            n_m_steps=100,
            n_steps=2000,
            weight_policy="population",
        )


if __name__ == "__main__":
    main()
