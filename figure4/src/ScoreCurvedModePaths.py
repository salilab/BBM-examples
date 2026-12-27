#!/usr/bin/env python

"""
Score curved mode0-to-mode68 PDB paths with IMP.bbm.

This version is designed for:
    gridpdbgenerator_curved_mode0_mode68_paths.py

It records two distinct pose descriptions:

1. Plotting pose of moving chain A relative to model0 chain A
   -----------------------------------------------------------
   plot_q0..plot_q3
   plot_tx..plot_tz
   q_dev
   rot_angle_deg
   t_dev

   These reproduce the radial coordinates used in the existing landscape:
       t_dev = ||centroid_A - centroid_A,mode0||
       rot_angle_deg = geodesic orientation angle of chain A from mode0

2. Exact internal BBM pose
   -----------------------
   bbm_q0..bbm_q3
   bbm_tx..bbm_tz
   bbm_q_dev
   bbm_rot_angle_deg
   bbm_t_dev

   These are obtained directly from IMP.bbm.RigidInterface using the same
   reference coordinates and reference indices stored in the parameter file.

The BBM score is evaluated directly with the C++ restraint. This avoids
rebuilding a complete PMI topology and two rigid bodies for every PDB while
remaining mathematically equivalent to the weight=1 PMI wrapper.

For final landscapes, score all models:
    python ScoreCurvedModePaths.py --score --n-sample 0

For a quick test (a separate CSV avoids overwriting production results):
    python ScoreCurvedModePaths.py --score --n-sample 20 --records-csv test.csv

The raw CSV is saved before reference-relative post-processing. Re-finalize it:
    python ScoreCurvedModePaths.py --finalize-only

Internal BBM deviations use the native reference PDB, or a geometry-verified
native endpoint if its direct pose is invalid. Unavailable internal poses or
references are recorded as NaN; Chain-A plotting coordinates are independent.
"""

import argparse
import csv
import glob
import os
import random
import tempfile
import warnings

import numpy as np
from biopandas.pdb import PandasPdb
from scipy.spatial.transform import Rotation as Rot

from example_paths import CURVED_PATH_DIR, DATA_DIR, OUTPUT_DIR, PARAMETER_DIR


# ============================================================
# User settings
# ============================================================

AF_PDB_DIR = DATA_DIR / "1gp2-alpha-beta_superimposed"

GRID_PDB_DIR = CURVED_PATH_DIR / "pdbs"
PATH_MANIFEST_CSV = CURVED_PATH_DIR / "mode0_to_mode1_curved_paths_manifest.csv"

REF_PDBFILE = os.path.join(AF_PDB_DIR, "model_0_sup.pdb")
PARAM_FILE = str(PARAMETER_DIR / "1gp2_gvmf_10.0_1.0_params.pkl")

RECORDS_CSV = str(OUTPUT_DIR / "bbm_score_qt_records_curvedpaths.csv")

MOVING_CHAIN = "A"
FIXED_CHAIN = "B"

# Must match the order used when BBM was parameterized.
BBM_SELECTION1 = "A"
BBM_SELECTION2 = "B"

RANDOM_SEED = 42

# Numerical tolerance for sequence / rigid-fit checks.
RIGID_FIT_WARNING_RMSD_A = 0.10

# Tolerance for identifying a duplicate native endpoint after PDB rounding.
# BOTH chain A and chain B must match the native coordinates without fitting.
NATIVE_ENDPOINT_RMSD_TOLERANCE_A = 0.01


# ============================================================
# General helpers
# ============================================================

def save_records_csv(records, out_csv):
    """Write output records with the union of all field names."""
    if not records:
        raise ValueError("No records to save.")

    fieldnames = []
    for record in records:
        for key in record:
            if key not in fieldnames:
                fieldnames.append(key)

    # Atomic replacement: an interrupted write cannot truncate a previous CSV.
    out_csv = os.fspath(out_csv)
    parent = os.path.dirname(os.path.abspath(out_csv))
    os.makedirs(parent, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", newline="", dir=parent, delete=False
        ) as handle:
            temp_path = handle.name
            writer = csv.DictWriter(handle, fieldnames=fieldnames, restval="")
            writer.writeheader()
            writer.writerows(records)
        os.replace(temp_path, out_csv)
    finally:
        if temp_path is not None and os.path.exists(temp_path):
            os.unlink(temp_path)

    print(f"Saved {len(records)} records to: {out_csv}")


def load_manifest_by_pdb(manifest_csv):
    """
    Load path metadata and index it by basename of pdb_file.

    Missing manifests are allowed; scoring still proceeds.
    """
    if not manifest_csv or not os.path.exists(manifest_csv):
        print(f"Path manifest not found; continuing without it: {manifest_csv}")
        return {}

    records = {}

    with open(manifest_csv, "r", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            pdb_name = os.path.basename(row.get("pdb_file", ""))
            if pdb_name:
                records[pdb_name] = dict(row)

    print(f"Loaded metadata for {len(records)} PDB files from manifest.")
    return records


def parse_manifest_value(value):
    """Convert simple CSV strings to int/float/bool when possible."""
    if value is None:
        return ""

    text = str(value).strip()
    if text == "":
        return ""

    if text.lower() == "true":
        return True
    if text.lower() == "false":
        return False

    try:
        if all(character not in text.lower() for character in [".", "e"]):
            return int(text)
        return float(text)
    except ValueError:
        return text


def canonical_quaternion_wxyz(q):
    """Normalize and sign-canonicalize a quaternion [w,x,y,z]."""
    q = np.asarray(q, dtype=float)
    norm = np.linalg.norm(q)

    if q.shape != (4,) or not np.isfinite(q).all() or not np.isfinite(norm):
        raise ValueError("Nonfinite or malformed quaternion.")
    if norm <= 1e-15:
        raise ValueError("Zero-length quaternion.")

    q = q / norm

    if q[0] < 0.0:
        q = -q

    return q


def quaternion_geodesic_metrics(q, q_ref):
    """
    Return quaternion deviation and geodesic rotation angle.

    q_dev matches the user's existing convention:
        q_dev = 1 - |q dot q_ref|^2

    The corresponding principal orientation angle is:
        theta = 2 arccos(|q dot q_ref|)
    """
    q = canonical_quaternion_wxyz(q)
    q_ref = canonical_quaternion_wxyz(q_ref)

    dot = float(np.clip(abs(np.dot(q, q_ref)), 0.0, 1.0))
    q_dev = 1.0 - dot * dot
    angle_deg = float(np.degrees(2.0 * np.arccos(dot)))

    return q_dev, angle_deg


# ============================================================
# Chain-A plotting pose
# ============================================================

def extract_chain_ca_coordinates(pdb_file, chain_id):
    """Read consistently ordered CA coordinates for one chain."""
    ppdb = PandasPdb().read_pdb(pdb_file)
    atom_df = ppdb.df["ATOM"]

    ca = atom_df[
        (atom_df["chain_id"] == chain_id)
        & (atom_df["atom_name"] == "CA")
    ].copy()

    if ca.empty:
        raise ValueError(
            f"No CA atoms found for chain {chain_id!r} in {pdb_file}."
        )

    if "insertion" not in ca.columns:
        ca["insertion"] = ""

    ca["insertion"] = ca["insertion"].fillna("").astype(str)
    ca = ca.sort_values(
        ["residue_number", "insertion", "residue_name"]
    ).reset_index(drop=True)

    coordinates = ca[
        ["x_coord", "y_coord", "z_coord"]
    ].to_numpy(dtype=float)

    residue_keys = [
        (
            int(row["residue_number"]),
            str(row["insertion"]),
            str(row["residue_name"]),
        )
        for _, row in ca.iterrows()
    ]

    return coordinates, residue_keys


def compute_chain_pose_from_reference(
    reference_coords,
    reference_keys,
    target_pdb,
    chain_id,
):
    """
    Compute rigid chain pose mapping reference coordinates to target.

    Returns:
        q_wxyz
        centroid displacement
        raw coordinate RMSD
        rigid-fit RMSD
    """
    target_coords, target_keys = extract_chain_ca_coordinates(
        target_pdb,
        chain_id,
    )

    if reference_keys != target_keys:
        raise ValueError(
            f"Residue/CA ordering mismatch for chain {chain_id!r} in "
            f"{target_pdb}."
        )

    if reference_coords.shape != target_coords.shape:
        raise ValueError(
            f"Coordinate shape mismatch: {reference_coords.shape} versus "
            f"{target_coords.shape}."
        )

    reference_centroid = reference_coords.mean(axis=0)
    target_centroid = target_coords.mean(axis=0)

    reference_local = reference_coords - reference_centroid
    target_local = target_coords - target_centroid

    # Find R such that R.apply(reference_local) ~= target_local.
    rotation, _ = Rot.align_vectors(target_local, reference_local)

    fitted = rotation.apply(reference_local) + target_centroid

    raw_rmsd = float(
        np.sqrt(
            np.mean(
                np.sum(
                    (reference_coords - target_coords) ** 2,
                    axis=1,
                )
            )
        )
    )

    rigid_fit_rmsd = float(
        np.sqrt(
            np.mean(
                np.sum(
                    (fitted - target_coords) ** 2,
                    axis=1,
                )
            )
        )
    )

    q_xyzw = rotation.as_quat()
    q_wxyz = canonical_quaternion_wxyz(np.roll(q_xyzw, 1))

    translation = target_centroid - reference_centroid

    return q_wxyz, translation, raw_rmsd, rigid_fit_rmsd


# ============================================================
# Exact BBM pose and score
# ============================================================

def validate_selected_sequences(ps, params):
    """Validate that selected CA sequences match parameterization."""
    from IMP.bbm.interface_cluster import get_residue_sequence

    selected_seq0 = get_residue_sequence(ps[0])
    selected_seq1 = get_residue_sequence(ps[1])

    reference_seq0 = getattr(params, "seq_0", None)
    reference_seq1 = getattr(params, "seq_1", None)

    if reference_seq0 is not None and selected_seq0 != reference_seq0:
        raise ValueError(
            "BBM selection1 sequence differs from parameterization:\n"
            f"  selected: {selected_seq0}\n"
            f"  params:   {reference_seq0}"
        )

    if reference_seq1 is not None and selected_seq1 != reference_seq1:
        raise ValueError(
            "BBM selection2 sequence differs from parameterization:\n"
            f"  selected: {selected_seq1}\n"
            f"  params:   {reference_seq1}"
        )


def build_bbm_interface(pdb_file, params):
    """Read a PDB and construct the exact parameterization-frame interface."""
    import IMP
    import IMP.bbm
    from IMP.bbm.interface_cluster import get_particles_from_pdb

    model, hierarchy, ps = get_particles_from_pdb(
        pdb_file,
        selection1=BBM_SELECTION1,
        selection2=BBM_SELECTION2,
    )

    validate_selected_sequences(ps, params)

    interface = IMP.bbm.RigidInterface(
        model,
        ps[0],
        ps[1],
    )

    interface.set_reference(
        params.ref_coords_0,
        params.ref_coords_1,
        params.ref_indices_0,
        params.ref_indices_1,
    )

    return model, hierarchy, ps, interface


def _read_internal_pose(interface):
    """Extract the actual BBM pose; never substitute an external pose."""
    try:
        transformation = interface.get_pose_transform()
        q = np.asarray(list(transformation.get_rotation().get_quaternion()),
                       dtype=float)
        t = np.asarray(list(transformation.get_translation()), dtype=float)
    except Exception as exc:
        # Pose extraction is a diagnostic, separate from the scalar score.
        warnings.warn(f"BBM internal pose extraction failed: {exc}", RuntimeWarning)
        return np.full(4, np.nan), np.full(3, np.nan)

    try:
        q = canonical_quaternion_wxyz(q)
    except ValueError:
        q = np.full(4, np.nan)
    if t.shape != (3,):
        t = np.full(3, np.nan)
    return q, t


def exact_bbm_pose(pdb_file, params):
    """Return the internal BBM pose through the same path used in scoring."""
    _, q, t = exact_bbm_score_and_pose(pdb_file, params)
    return q, t


def exact_bbm_score_and_pose(pdb_file, params):
    """Evaluate the direct C++ BBM restraint and return its internal pose."""
    import IMP
    import IMP.bbm

    # Keep model, hierarchy and selected particles alive through score and
    # pose extraction; do not overwrite these references with repeated "_".
    model, hierarchy, ps, interface = build_bbm_interface(
        pdb_file,
        params,
    )

    restraint = IMP.bbm.GaussianVMFMixturePairRestraint(
        model,
        interface,
        params.weights,
        params.mu_q,
        params.kappa,
        params.mu_t,
        params.sigma,
        "bbm_alpha_beta",
    )

    # IMP Restraint.evaluate(False): evaluate without derivatives.
    score = float(restraint.evaluate(False))

    q, t = _read_internal_pose(interface)

    return score, q, t


def _bool_value(value):
    """Parse bool-like manifest values, including numeric 1.0."""
    if isinstance(value, (bool, int, float)):
        return value == 1
    return str(value).strip().lower() in {"true", "1", "1.0", "yes", "y"}


def _finite_pose(q, t):
    q = np.asarray(q, dtype=float)
    t = np.asarray(t, dtype=float)
    return (
        q.shape == (4,) and t.shape == (3,)
        and np.isfinite(q).all() and np.isfinite(t).all()
        and np.isfinite(np.linalg.norm(q)) and np.linalg.norm(q) > 1e-15
    )


def _record_pose(record):
    """Read the stored internal pose without assuming it is valid."""
    q = np.array([record.get(f"bbm_q{i}", np.nan) for i in range(4)], dtype=float)
    t = np.array([record.get(f"bbm_t{axis}", np.nan) for axis in "xyz"], dtype=float)
    return q, t


def _flagged_mode0(record):
    # Accommodate manifests whose fields already had a path_ prefix.
    return any(_bool_value(record.get(key, False)) for key in (
        "path_is_mode0_endpoint", "path_path_is_mode0_endpoint",
        "is_mode0_endpoint",
    ))


def evaluate_native_pose(params):
    """Evaluate the explicitly configured native PDB before scoring paths."""
    print(f"\nEvaluating native BBM pose: {REF_PDBFILE}")
    try:
        score, q, t = exact_bbm_score_and_pose(REF_PDBFILE, params)
    except Exception as exc:
        print(f"WARNING: Native BBM evaluation failed: {exc}")
        return None

    print(f"  Native BBM score: {score}")
    print(f"  Native BBM quaternion: {q.tolist()}")
    print(f"  Native BBM translation: {t.tolist()}")
    if not _finite_pose(q, t):
        print("WARNING: Native internal BBM pose is invalid. "
              "Will look for a geometry-matched native endpoint.")
        return None
    return q, t


def find_native_endpoint(records, grid_dir, reference_pdb):
    """Find a finite endpoint with both chains matching the native structure.

    A manifest flag alone is not sufficient. The raw coordinates must agree
    with the reference, including fixed chain B. No fitting is performed.
    """
    candidates = []
    for record in records:
        q, t = _record_pose(record)
        if _finite_pose(q, t) and float(record.get("rmsd", np.inf)) <= NATIVE_ENDPOINT_RMSD_TOLERANCE_A:
            candidates.append((record, q, t))

    if not candidates:
        return None

    # Prefer manifest-identified native endpoints if present.
    candidates.sort(key=lambda item: (not _flagged_mode0(item[0]),
                                      float(item[0]["rmsd"])))
    try:
        reference = {
            chain: extract_chain_ca_coordinates(reference_pdb, chain)
            for chain in (MOVING_CHAIN, FIXED_CHAIN)
        }
    except Exception as exc:
        print(f"WARNING: Cannot verify native endpoint geometry: {exc}")
        return None

    for record, q, t in candidates:
        pdb_name = os.path.basename(record["pdb_file"])
        pdb_file = os.path.join(grid_dir, pdb_name)
        matched = True
        for chain, (ref_coords, ref_keys) in reference.items():
            try:
                xyz, keys = extract_chain_ca_coordinates(pdb_file, chain)
            except Exception as exc:
                print(f"WARNING: Cannot verify {pdb_name}, chain {chain}: {exc}")
                matched = False
                break
            if keys != ref_keys or xyz.shape != ref_coords.shape:
                matched = False
                break
            raw = float(np.sqrt(np.mean(np.sum((xyz - ref_coords) ** 2, axis=1))))
            if not np.isfinite(raw) or raw > NATIVE_ENDPOINT_RMSD_TOLERANCE_A:
                matched = False
                break
        if matched:
            print(f"Using geometry-verified native endpoint: {pdb_name}")
            return q, t, f"native_endpoint:{pdb_name}"
    return None


def fill_bbm_reference_relative_deviations(
    records, native_pose=None, grid_dir=None, reference_pdb=None
):
    """Compute internal BBM deviations without relying on the manifest.

    Prefer the internal pose evaluated directly from the native reference.
    Fall back only to a finite internal pose from a geometry-matched endpoint.
    If neither exists, retain all scores/plot poses and mark internal
    reference-relative deviations as NaN, rather than inventing a reference.
    """
    if not records:
        return records

    flagged = [record for record in records if _flagged_mode0(record)]
    valid = sum(_finite_pose(*_record_pose(record)) for record in records)
    valid_flagged = sum(_finite_pose(*_record_pose(record)) for record in flagged)

    print("\nInternal BBM pose diagnostics:")
    print(f"  Manifest-flagged mode0 endpoints: {len(flagged)}")
    print(f"  Finite flagged endpoint poses: {valid_flagged}/{len(flagged)}")
    print(f"  Valid internal BBM poses: {valid}/{len(records)}")
    n_scores = sum(np.isfinite(float(record.get("score", np.nan))) for record in records)
    print(f"  Finite BBM scores: {n_scores}/{len(records)}")

    reference = None
    if native_pose is not None and _finite_pose(*native_pose):
        q_ref, t_ref = native_pose
        reference = (q_ref, t_ref, f"native_pdb:{os.path.basename(reference_pdb or REF_PDBFILE)}")
    elif valid:
        reference = find_native_endpoint(
            records, grid_dir or GRID_PDB_DIR, reference_pdb or REF_PDBFILE
        )

    if reference is None:
        q_ref = t_ref = None
        source = "unavailable"
        print("WARNING: No valid internal native BBM reference. "
              "All scores, Chain-A plotting poses and raw internal poses will "
              "still be saved. Internal BBM deviations will remain NaN.")
    else:
        q_ref, t_ref, source = reference
        print(f"  Internal reference source: {source}")
        print(f"  q_ref [w,x,y,z]: {np.asarray(q_ref).tolist()}")
        print(f"  t_ref: {np.asarray(t_ref).tolist()}")

    n_finite = 0
    for record in records:
        q, t = _record_pose(record)
        pose_valid = _finite_pose(q, t)
        record["bbm_pose_valid"] = pose_valid
        record["bbm_reference_source"] = source
        record["bbm_q_dev"] = np.nan
        record["bbm_rot_angle_deg"] = np.nan
        record["bbm_t_dev"] = np.nan

        if reference is None or not pose_valid:
            continue

        q_dev, angle = quaternion_geodesic_metrics(q, q_ref)
        record["bbm_q_dev"] = float(q_dev)
        record["bbm_rot_angle_deg"] = float(angle)
        record["bbm_t_dev"] = float(np.linalg.norm(t - t_ref))
        n_finite += 1

    print(f"  Finite BBM deviation rows: {n_finite}/{len(records)}")
    if n_finite != len(records):
        print("WARNING: Do not use missing internal BBM deviation values "
              "for an internal-pose landscape. Chain-A plotting columns "
              "(q_dev, rot_angle_deg, t_dev) have a separate definition.")
    return records


def raw_records_filename(records_csv):
    stem, extension = os.path.splitext(os.fspath(records_csv))
    return stem + ".raw" + (extension or ".csv")


def load_raw_records(raw_csv):
    with open(raw_csv, newline="") as handle:
        records = [
            {key: parse_manifest_value(value) for key, value in row.items()}
            for row in csv.DictReader(handle)
        ]
    if not records:
        raise ValueError(f"No raw records found in {raw_csv}.")
    return records


def finalize_records(records, records_csv, native_pose):
    records = fill_bbm_reference_relative_deviations(
        records, native_pose=native_pose,
        grid_dir=GRID_PDB_DIR, reference_pdb=REF_PDBFILE,
    )
    save_records_csv(records, records_csv)
    return records


# ============================================================
# Scoring
# ============================================================

def select_pdb_files(pdb_files, n_sample):
    """Return all files or a deterministic random subset."""
    if (
        n_sample is None
        or n_sample <= 0
        or n_sample >= len(pdb_files)
    ):
        return list(pdb_files)

    rng = random.Random(RANDOM_SEED)
    return sorted(rng.sample(pdb_files, n_sample))


def run_scoring(n_sample=0, records_csv=RECORDS_CSV):
    """
    Score selected curved-path structures and write all pose diagnostics.
    """
    import IMP.bbm.restraints

    pdb_files = sorted(
        glob.glob(os.path.join(GRID_PDB_DIR, "*.pdb"))
    )

    if not pdb_files:
        raise FileNotFoundError(
            f"No PDB files found in {GRID_PDB_DIR}"
        )

    selected_files = select_pdb_files(pdb_files, n_sample)

    print(f"Total PDB files found: {len(pdb_files)}")
    print(f"Selected PDB files:    {len(selected_files)}")

    if len(selected_files) < len(pdb_files):
        print(
            "WARNING: random subsampling can leave radial score bins empty. "
            "Use --n-sample 0 for the final landscape."
        )

    path_metadata = load_manifest_by_pdb(PATH_MANIFEST_CSV)

    reference_coords, reference_keys = extract_chain_ca_coordinates(
        REF_PDBFILE,
        MOVING_CHAIN,
    )

    params = (
        IMP.bbm.restraints.GaussianVMFMixtureParameters.from_file(
            PARAM_FILE
        )
    )

    native_pose = evaluate_native_pose(params)

    plot_q_ref = np.array([1.0, 0.0, 0.0, 0.0])
    plot_t_ref = np.zeros(3, dtype=float)

    output_records = []

    for counter, pdb_file in enumerate(selected_files, start=1):
        pdb_name = os.path.basename(pdb_file)

        print(
            f"[{counter}/{len(selected_files)}] "
            f"Scoring {pdb_name}"
        )

        # Chain-A radial plotting coordinates.
        plot_q, plot_t, raw_rmsd, rigid_fit_rmsd = (
            compute_chain_pose_from_reference(
                reference_coords,
                reference_keys,
                pdb_file,
                MOVING_CHAIN,
            )
        )

        q_dev, rot_angle_deg = quaternion_geodesic_metrics(
            plot_q,
            plot_q_ref,
        )
        t_dev = float(np.linalg.norm(plot_t - plot_t_ref))

        # Exact BBM score and internal BBM pose.
        score, bbm_q, bbm_t = exact_bbm_score_and_pose(
            pdb_file,
            params,
        )

        # Reference-relative internal BBM deviations are finalized only
        # after the raw scored records have been saved.
        bbm_q_dev = np.nan
        bbm_rot_angle_deg = np.nan
        bbm_t_dev = np.nan

        if rigid_fit_rmsd > RIGID_FIT_WARNING_RMSD_A:
            print(
                "  WARNING: chain-A rigid-fit RMSD is "
                f"{rigid_fit_rmsd:.4f} A"
            )

        record = {
            "pdb_file": pdb_name,
            "score": float(score),

            # Existing plotting-column names retained for compatibility.
            "q_dev": float(q_dev),
            "rot_angle_deg": float(rot_angle_deg),
            "t_dev": float(t_dev),
            "rmsd": float(raw_rmsd),
            "rigid_fit_rmsd": float(rigid_fit_rmsd),

            # Existing q/t column names are the chain-A plotting pose.
            "q0": float(plot_q[0]),
            "q1": float(plot_q[1]),
            "q2": float(plot_q[2]),
            "q3": float(plot_q[3]),
            "tx": float(plot_t[0]),
            "ty": float(plot_t[1]),
            "tz": float(plot_t[2]),

            # Explicit aliases clarify their interpretation.
            "plot_q0": float(plot_q[0]),
            "plot_q1": float(plot_q[1]),
            "plot_q2": float(plot_q[2]),
            "plot_q3": float(plot_q[3]),
            "plot_tx": float(plot_t[0]),
            "plot_ty": float(plot_t[1]),
            "plot_tz": float(plot_t[2]),

            # Exact pose used internally by the BBM restraint.
            "bbm_q0": float(bbm_q[0]),
            "bbm_q1": float(bbm_q[1]),
            "bbm_q2": float(bbm_q[2]),
            "bbm_q3": float(bbm_q[3]),
            "bbm_tx": float(bbm_t[0]),
            "bbm_ty": float(bbm_t[1]),
            "bbm_tz": float(bbm_t[2]),
            "bbm_q_dev": float(bbm_q_dev),
            "bbm_rot_angle_deg": float(bbm_rot_angle_deg),
            "bbm_t_dev": float(bbm_t_dev),
        }

        # Preserve path/control metadata for stratification and diagnostics.
        metadata = path_metadata.get(pdb_name, {})
        for key, value in metadata.items():
            if key == "pdb_file":
                continue
            record[f"path_{key}"] = parse_manifest_value(value)

        if "path_is_mode0_endpoint" not in record and "path_path_is_mode0_endpoint" in record:
            record["path_is_mode0_endpoint"] = record["path_path_is_mode0_endpoint"]

        output_records.append(record)

    # Save the expensive part of the calculation before any post-processing.
    raw_csv = raw_records_filename(records_csv)
    save_records_csv(output_records, raw_csv)
    return finalize_records(output_records, records_csv, native_pose)


# ============================================================
# CLI
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Score curved mode0-to-mode68 structures with BBM and "
            "record both plotting and exact internal BBM poses."
        )
    )

    parser.add_argument(
        "--score",
        action="store_true",
        help="Calculate BBM scores and write the records CSV.",
    )

    parser.add_argument(
        "--finalize-only",
        action="store_true",
        help="Recalculate internal deviations from the saved .raw.csv without rescoring PDBs.",
    )

    parser.add_argument(
        "--n-sample",
        type=int,
        default=0,
        help=(
            "Number of PDB files to score. Use 0 or a negative value "
            "to score all files. Default: 0."
        ),
    )

    parser.add_argument(
        "--records-csv",
        default=RECORDS_CSV,
        help="Output CSV path.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if args.score and args.finalize_only:
        raise SystemExit("Choose either --score or --finalize-only, not both.")

    if args.finalize_only:
        import IMP.bbm.restraints
        raw_csv = raw_records_filename(args.records_csv)
        records = load_raw_records(raw_csv)
        params = IMP.bbm.restraints.GaussianVMFMixtureParameters.from_file(PARAM_FILE)
        native_pose = evaluate_native_pose(params)
        finalize_records(records, args.records_csv, native_pose)
        return

    if not args.score:
        print(
            "Nothing requested. Run with --score. For example:\n"
            "  python ScoreCurvedModePaths.py --score --n-sample 0"
        )
        return

    run_scoring(
        n_sample=args.n_sample,
        records_csv=args.records_csv,
    )


if __name__ == "__main__":
    main()
