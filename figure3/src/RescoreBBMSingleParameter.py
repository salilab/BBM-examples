#!/usr/bin/env python
"""Rescore an existing curved-path CSV with ONE complete BBM parameter file.

The requested kappa and sigma are checked against the values stored in the
PKL; the actual stored parameters are passed directly to IMP.bbm.
The structures are not generated or modified. The input CSV supplies the
PDB list, path metadata and any existing RMSDs / chain-A plot coordinates.
The BBM internal poses and deviations are recomputed from the SAME PKL as
the scores, using the native PDB as the reference. The original input CSV
is not modified. Output retains the original score column (if present) and
adds score_kK_sS and delta_score_kK_sS for compatibility with the existing
plotting script. Delta scores use the minimum over the input CSV's models.
One run = one parameter pair, one PKL and one output CSV.

Example (run from the figure directory):
    python figure3/src/RescoreBBMSingleParameter.py \
        --params-pkl data/figure3/1gp2_gvmf_50.0_1.0_params.pkl --parameter 50,1
"""
import argparse
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from example_paths import CURVED_PATH_DIR, DATA_DIR, OUTPUT_DIR

DEFAULT_RECORDS_CSV = DATA_DIR / "bbm_score_qt_records_curvedpaths.csv"
DEFAULT_MODEL_DIR = CURVED_PATH_DIR / "pdbs"
DEFAULT_REFERENCE_PDB = DATA_DIR / "1gp2-alpha-beta_superimposed" / "model_0_sup.pdb"

PDB_COLUMN_CANDIDATES = (
    "pdb_file",
    "pdb_path",
    "model_file",
    "filename",
)


def parse_parameter(text):
    """Parse one command-line parameter specification: KAPPA,SIGMA."""
    fields = [x.strip() for x in text.split(",")]
    if len(fields) != 2:
        raise argparse.ArgumentTypeError(
            f"Expected KAPPA,SIGMA, got {text!r}"
        )

    try:
        kappa = float(fields[0])
        sigma = float(fields[1])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"KAPPA and SIGMA must be numeric: {text!r}"
        ) from exc

    if not np.isfinite([kappa, sigma]).all() or kappa < 0.0 or sigma <= 0.0:
        raise argparse.ArgumentTypeError("KAPPA must be nonnegative; SIGMA must be positive and both must be finite")

    return kappa, sigma


def number_token(value):
    """Convert a numeric parameter value into a compact column-name token."""
    token = f"{float(value):g}"
    return token.replace("-", "m").replace(".", "p")


def score_column_name(kappa, sigma):
    return f"score_k{number_token(kappa)}_s{number_token(sigma)}"


def infer_pdb_column(df, requested=None):
    if requested is not None:
        if requested not in df.columns:
            raise ValueError(
                f"Requested PDB column {requested!r} is not in the CSV. "
                f"Available columns: {list(df.columns)}"
            )
        return requested

    for column in PDB_COLUMN_CANDIDATES:
        if column in df.columns:
            return column

    raise ValueError(
        "Could not identify the PDB filename column. Expected one of "
        f"{PDB_COLUMN_CANDIDATES}. Use --pdb-column to specify it explicitly."
    )


def resolve_pdb_path(value, model_dir, records_csv):
    """Resolve a PDB path without modifying the path stored in the CSV."""
    raw = Path(str(value)).expanduser()

    candidates = []
    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.extend([
            raw,
            Path(model_dir).expanduser() / raw,
            Path(records_csv).expanduser().resolve().parent / raw,
        ])

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    attempted = "\n    ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"Could not resolve PDB {value!r}. Tried:\n    {attempted}"
    )



def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--records-csv", type=Path, default=Path(DEFAULT_RECORDS_CSV))
    p.add_argument("--params-pkl", type=Path, required=True)
    p.add_argument("--parameter", action="append", type=parse_parameter, required=True,
                   metavar="KAPPA,SIGMA", help="One pair; must match values stored in the PKL.")
    p.add_argument("--model-dir", type=Path, default=Path(DEFAULT_MODEL_DIR))
    p.add_argument("--reference-pdb", type=Path, default=Path(DEFAULT_REFERENCE_PDB),
                   help="Native mode0 structure for internal BBM pose deviations.")
    p.add_argument("--output-csv", type=Path,
                   help="Default: bbm_score_qt_records_kK_sS.csv")
    p.add_argument("--pdb-column", default=None)
    p.add_argument("--selection1", default="A")
    p.add_argument("--selection2", default="B")
    p.add_argument("--pdb-model", type=int, default=1)
    p.add_argument("--reference-model", type=int, default=1)
    args = p.parse_args()
    if len(args.parameter) != 1:
        p.error("Specify exactly one --parameter pair per run.")
    args.parameter = args.parameter[0]
    if args.pdb_model < 1 or args.reference_model < 1:
        p.error("MODEL positions must be positive (one-based).")
    if args.selection1 == args.selection2:
        p.error("BBM selections must differ.")
    if args.output_csv is None:
        token = score_column_name(*args.parameter)[len("score_"):]
        args.output_csv = OUTPUT_DIR / f"bbm_score_qt_records_{token}.csv"
    if args.output_csv.resolve() == args.records_csv.resolve():
        p.error("Output CSV must differ from input CSV.")
    return args


def split_pdb_models(path):
    """Read model blocks without ever merging coordinate records across MODELs.

    Return a list of (MODEL serial label, coordinate lines) and whether the
    file has explicit MODEL records. Non-coordinate headers are not needed
    for single-model BBM scoring. Reject atoms outside explicit MODEL blocks.
    A missing ENDMDL may be recovered at the next MODEL boundary.
    """
    with open(path) as handle:
        lines = handle.readlines()
    has_model = any(line[:6].strip() == "MODEL" for line in lines)
    coordinate_records = {"ATOM", "HETATM", "TER", "ANISOU"}
    if not has_model:
        return [("implicit", [line for line in lines
                              if line[:6].strip() in coordinate_records])], False

    blocks = []
    current = None
    outside = 0
    for line in lines:
        record = line[:6].strip()
        if record == "MODEL":
            serial = line[6:].strip() or "unspecified"
            current = []
            blocks.append((serial, current))
        elif record == "ENDMDL":
            current = None
        elif record in coordinate_records:
            if current is not None:
                current.append(line)
            elif record in ("ATOM", "HETATM"):
                outside += 1
    if outside:
        raise ValueError(f"{path}: {outside} ATOM/HETATM records outside explicit MODEL "
                         "blocks. Check the PDB formatting; model assignment is ambiguous.")
    return blocks, True


def model_ca_chain_counts(lines):
    counts = {}
    for line in lines:
        if line[:6].strip() == "ATOM" and line[12:16].strip() == "CA":
            chain = line[21:22]
            counts[chain] = counts.get(chain, 0) + 1
    return counts


@contextmanager
def selected_pdb_model(path, model_position, chain_ids):
    """Yield a single-model PDB path and model provenance for scoring/RMSD.

    For a standard multi-model PDB, write only the explicitly selected
    MODEL block into a temporary PDB. Require both chains in that block.
    Never join chains from separate MODELs, assume they are duplicates, or
    silently fall back to a different ordinal.
    """
    path = Path(path)
    models, explicit = split_pdb_models(path)
    if model_position < 1 or model_position > len(models):
        raise ValueError(f"{path}: requested MODEL position {model_position}, "
                         f"but found {len(models)} model(s).")
    serial, lines = models[model_position-1]
    counts = model_ca_chain_counts(lines)
    missing = [chain for chain in chain_ids if not counts.get(chain, 0)]
    if missing:
        descriptions = "; ".join(
            f"position {i}, serial {label}: CA counts {model_ca_chain_counts(block)}"
            for i, (label, block) in enumerate(models[:10], 1)
        )
        raise ValueError(f"{path}: MODEL position {model_position} is missing chain(s) "
                         f"{missing}. Model inventory: {descriptions}. "
                         "Select a MODEL containing both chains; do not merge distinct MODELs.")
    info = {"pdb_model_position": int(model_position),
            "pdb_model_count": len(models), "pdb_model_serial": str(serial)}
    if not explicit:
        yield path, info
        return
    # Keep the original basename, so scoring and diagnostics refer to the
    # same named structure. Strip MODEL/ENDMDL wrappers from the selected block.
    with tempfile.TemporaryDirectory(prefix="bbm_model_") as directory:
        selected = Path(directory) / path.name
        with selected.open("w") as handle:
            for line in lines:
                handle.write(line if line.endswith("\n") else line + "\n")
            handle.write("END\n")
        yield selected, info


def numeric_array(value, field):
    """Read numerical arrays, including iterable IMP vectors, for validation only."""
    try:
        result = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        if isinstance(value, (str, bytes)):
            raise ValueError(f"Cannot read numerical BBM field {field!r}.")
        try:
            result = np.asarray([numeric_array(v, field) for v in value], dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Cannot read numerical BBM field {field!r}.") from exc
    if not np.isfinite(result).all():
        raise ValueError(f"Nonfinite value in BBM field {field!r}.")
    return result



def load_params(path, expected):
    from IMP.bbm.restraints import GaussianVMFMixtureParameters

    params = GaussianVMFMixtureParameters.from_file(str(path))
    params.validate()
    k = numeric_array(params.kappa, "kappa").reshape(-1)
    s = numeric_array(params.sigma, "sigma").reshape(-1)
    if k.size != 1 or not np.allclose(k, expected[0], rtol=1e-7, atol=1e-9):
        raise ValueError(f"{path}: stored kappa {k.tolist()} does not match requested {expected[0]:g}.")
    if s.size not in (1, 3) or not np.allclose(s, expected[1], rtol=1e-7, atol=1e-9):
        raise ValueError(f"{path}: stored sigma {s.tolist()} does not match requested {expected[1]:g}.")
    if len(params.weights) < 1:
        raise ValueError("The PKL has no BBM mixture components.")
    return params, float(k[0]), float(s[0])


def score_and_pose(path, params, selection1, selection2, model_position):
    import IMP
    import IMP.bbm
    import IMP.bbm.interface_cluster as ifc

    # Keep the selected PDB, model, hierarchy and particles alive while scoring.
    # Check CA-chain membership for ordinary one-letter chain selections.
    chains = tuple(s for s in (selection1, selection2) if len(s) == 1)
    with selected_pdb_model(path, model_position, chains) as (selected, _):
        model, hierarchy, particles = ifc.get_particles_from_pdb(
            str(selected), selection1=selection1, selection2=selection2)
        for i in range(2):
            expected_seq = getattr(params, f"seq_{i}", None)
            if expected_seq is not None and ifc.get_residue_sequence(particles[i]) != expected_seq:
                raise ValueError(f"{path}: BBM selection {i+1} sequence differs from parameterization.")
        iface = IMP.bbm.RigidInterface(model, particles[0], particles[1])
        iface.set_reference(params.ref_coords_0, params.ref_coords_1,
                            params.ref_indices_0, params.ref_indices_1)
        restraint = IMP.bbm.GaussianVMFMixturePairRestraint(
            model, iface, params.weights, params.mu_q, params.kappa,
            params.mu_t, params.sigma, "BBM")
        score = float(restraint.evaluate(False))
        pose = iface.get_pose_transform()
        q = np.asarray(list(pose.get_rotation().get_quaternion()), dtype=float)
        t = np.asarray(list(pose.get_translation()), dtype=float)
    if (not np.isfinite(score) or q.shape != (4,) or t.shape != (3,)
            or not np.isfinite(q).all() or not np.isfinite(t).all()
            or np.linalg.norm(q) < 1e-15):
        raise ValueError(f"{path}: nonfinite BBM score or invalid internal pose.")
    q /= np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    return score, q, t


def atomic_csv(df, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", newline="", dir=output.parent, delete=False) as h:
            temp = Path(h.name)
            df.to_csv(h, index=False)
        os.replace(temp, output)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)



def rescore(args):
    for path in (args.records_csv, args.params_pkl, args.reference_pdb):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.output_csv.resolve() == args.records_csv.resolve():
        raise ValueError("Do not overwrite the input CSV.")

    df = pd.read_csv(args.records_csv)
    if df.empty:
        raise ValueError(f"No rows found in {args.records_csv}")
    pdb_column = infer_pdb_column(df, args.pdb_column)
    if df[pdb_column].isna().any():
        raise ValueError(f"Missing PDB filename in column {pdb_column}.")
    # Validate all paths before beginning expensive scoring.
    pdb_files = [resolve_pdb_path(v, args.model_dir, args.records_csv)
                 for v in df[pdb_column]]

    params, kappa, sigma = load_params(args.params_pkl, args.parameter)
    column = score_column_name(*args.parameter)
    delta_column = f"delta_{column}"
    print(f"Input CSV:       {args.records_csv.resolve()}")
    print(f"Parameter file:  {args.params_pkl.resolve()}")
    print(f"Stored values:   kappa={kappa:g}, sigma={sigma:g} Å")
    print(f"BBM components:  {len(params.weights)}")
    print(f"Native reference:{args.reference_pdb.resolve()}")
    print(f"Rows to score:   {len(df)}")

    # Recalculate the native internal pose in this PKL's reference frame.
    # The native score is not included in the minimum unless it is an input row.
    _, q_ref, t_ref = score_and_pose(args.reference_pdb, params, args.selection1,
                                    args.selection2, args.reference_model)

    rows = []
    for i, pdb in enumerate(pdb_files, 1):
        score, q, t = score_and_pose(pdb, params, args.selection1,
                                      args.selection2, args.pdb_model)
        dot = float(np.clip(abs(q @ q_ref), 0., 1.))
        rows.append({
            column: score,
            **{f"bbm_q{j}": float(value) for j, value in enumerate(q)},
            **{f"bbm_t{axis}": float(value) for axis, value in zip("xyz", t)},
            "bbm_q_dev": 1.0 - dot**2,
            "bbm_rot_angle_deg": float(np.degrees(2.0*np.arccos(dot))),
            "bbm_t_dev": float(np.linalg.norm(t - t_ref)),
            "bbm_pose_valid": True,
        })
        if i == 1 or i % 250 == 0 or i == len(pdb_files):
            print(f"Scored {i}/{len(pdb_files)} models")

    updated = pd.DataFrame(rows)
    # Leave all original non-BBM columns, including the old generic score,
    # chain-A pose and RMSD, intact. Refresh BBM pose fields for this PKL.
    for col in updated:
        df[col] = updated[col].to_numpy()
    df[delta_column] = df[column] - df[column].min()
    df["bbm_reference_source"] = f"native_pdb:{args.reference_pdb.name}"
    df["rescore_params_pkl"] = str(args.params_pkl.resolve())
    df["rescore_reference_pdb"] = str(args.reference_pdb.resolve())
    df["rescore_kappa"] = kappa
    df["rescore_sigma"] = sigma
    df["rescore_pdb_model"] = args.pdb_model
    df["rescore_reference_model"] = args.reference_model
    df["rescore_selection1"] = args.selection1
    df["rescore_selection2"] = args.selection2

    atomic_csv(df, args.output_csv)
    print(f"\n{column}: min={df[column].min():.6f}, max={df[column].max():.6f}")
    print(f"{delta_column}: min={df[delta_column].min():.6f}, max={df[delta_column].max():.6f}")
    print(f"Wrote: {args.output_csv.resolve()}")
    return df


if __name__ == "__main__":
    rescore(parse_args())
