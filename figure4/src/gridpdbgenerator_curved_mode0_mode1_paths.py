#!/usr/bin/env python

"""
Generate many curved rigid-body trajectories between mode0 and mode68.

Rationale
---------
A single shortest-path SLERP between fixed endpoint orientations produces only
one diagonal trace in (translation deviation, rotation-angle deviation) space.
To preserve both wells while densely populating the interior, this script
generates a *bundle* of trajectories in SE(3):

    mode0  ->  control pose  ->  mode68

Each trajectory:
    - starts at the exact mode0 structure
    - ends at the exact aligned mode68 structure
    - uses piecewise quaternion SLERP for orientation
    - uses piecewise linear interpolation for the moving-chain centroid
    - has a different control translation and control orientation

This keeps the two BBM wells exact while producing many distinct interior
samples in the same q/t coordinate system that BBM uses.

Outputs
-------
OUT_DIR/
    pdbs/
        path_000000_step_000.pdb
        ...
    mode0_to_mode68_curved_paths_manifest.csv
    mode0_to_mode68_curved_paths_config.json

Manifest columns include:
    - path_id, path_step, path_fraction
    - q0,q1,q2,q3            (total orientation in mode0 frame, [w,x,y,z])
    - tx,ty,tz               (total centroid displacement from mode0)
    - rot_angle_deg          (rotation-angle deviation from mode0)
    - t_dev                  (translation deviation from mode0)
    - control pose parameters
    - clash/contact diagnostics
"""

import copy
import csv
import json
import os
import shutil

import numpy as np
from biopandas.pdb import PandasPdb
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial.transform import Slerp

from example_paths import CURVED_PATH_DIR, DATA_DIR


# ============================================================
# User settings
# ============================================================

AF_PDB_DIR = DATA_DIR / "1gp2-alpha-beta_superimposed"

MODE0_PDB = os.path.join(AF_PDB_DIR, "model_0_sup.pdb")
MODE68_PDB = os.path.join(AF_PDB_DIR, "model_1_sup.pdb")

OUT_DIR = str(CURVED_PATH_DIR)
PDB_OUT_DIR = os.path.join(OUT_DIR, "pdbs")
MANIFEST_CSV = os.path.join(
    OUT_DIR, "mode0_to_mode1_curved_paths_manifest.csv"
)
CONFIG_JSON = os.path.join(
    OUT_DIR, "mode0_to_mode1_curved_paths_config.json"
)

MOVING_CHAIN = "A"
FIXED_CHAIN = "B"

RANDOM_SEED = 11
CLEAN_OUT_DIR = True

# Number of independent trajectories and number of samples on each trajectory.
N_PATHS = 400

# Number of samples on each segment, including segment endpoints.
# Total written models per path = 2 * SAMPLES_PER_SEGMENT - 1.
SAMPLES_PER_SEGMENT = 7

# If True, use endpoint-dense spacing so more samples lie near both wells.
ENDPOINT_DENSE_SEGMENT_SPACING = True

# ------------------------------------------------------------
# Control pose generation
# ------------------------------------------------------------
# Control fraction along the direct endpoint-to-endpoint path.
CONTROL_FRACTION_RANGE = (0.15, 0.85)

# Maximum perpendicular centroid offset from the direct translation axis.
CONTROL_TRANSLATION_OFFSET_MAX_A = 18.0

# Additional control translation jitter along the endpoint axis.
CONTROL_TRANSLATION_PARALLEL_JITTER_A = 4.0

# Maximum control orientation perturbation away from the direct endpoint SLERP.
CONTROL_ROTATION_OFFSET_MAX_DEG = 35.0

# If True, draw larger offsets near the middle and smaller near the endpoints.
TAPER_CONTROL_OFFSETS_BY_ENDPOINT_DISTANCE = True

# ------------------------------------------------------------
# Diagnostics and structure quality
# ------------------------------------------------------------
CLASH_CA_DISTANCE_A = 3.5
INTERFACE_CA_CUTOFF_A = 8.0

# Keep all models so the path bundle remains complete.
WRITE_ALL_MODELS = True


# ============================================================
# Basic helpers
# ============================================================

def clean_output_directory():
    """Remove earlier output files."""
    if CLEAN_OUT_DIR and os.path.isdir(OUT_DIR):
        shutil.rmtree(OUT_DIR)

    os.makedirs(PDB_OUT_DIR, exist_ok=True)


def read_ppdb(pdb_file):
    """Read a PDB file."""
    if not os.path.exists(pdb_file):
        raise FileNotFoundError(f"Missing PDB file: {pdb_file}")
    return PandasPdb().read_pdb(pdb_file)


def write_ppdb(ppdb, out_pdbfile):
    """Write a PandasPdb object."""
    ppdb.to_pdb(
        path=out_pdbfile,
        records=["ATOM", "HETATM", "OTHERS"],
        gz=False,
        append_newline=True,
    )


def unit_vector(v):
    """Normalize a nonzero vector."""
    v = np.asarray(v, dtype=float)
    norm = np.linalg.norm(v)
    if norm <= 1e-15:
        raise ValueError("Cannot normalize a zero-length vector.")
    return v / norm


def random_unit_vector(rng):
    """Random unit vector."""
    return unit_vector(rng.normal(size=3))


def orthonormal_basis_from_axis(axis):
    """Return two unit vectors perpendicular to axis."""
    axis = unit_vector(axis)

    if abs(axis[0]) < 0.8:
        helper = np.array([1.0, 0.0, 0.0])
    else:
        helper = np.array([0.0, 1.0, 0.0])

    e1 = unit_vector(np.cross(axis, helper))
    e2 = unit_vector(np.cross(axis, e1))
    return e1, e2


def quaternion_wxyz(rotation):
    """Return quaternion in [w, x, y, z] order with canonical sign."""
    q_xyzw = rotation.as_quat()
    q_wxyz = np.roll(q_xyzw, 1)

    if q_wxyz[0] < 0.0:
        q_wxyz = -q_wxyz

    return q_wxyz


def rotation_angle_deg(rotation):
    """Return absolute rotation angle in degrees."""
    return float(np.degrees(np.linalg.norm(rotation.as_rotvec())))


def get_chain_coords_by_record(ppdb, chain_id):
    """Coordinates for a single chain grouped by ATOM/HETATM."""
    result = {}

    for record_name in ("ATOM", "HETATM"):
        df = ppdb.df.get(record_name)
        if df is None or df.empty:
            continue

        mask = df["chain_id"] == chain_id
        if not mask.any():
            continue

        result[record_name] = df.loc[
            mask, ["x_coord", "y_coord", "z_coord"]
        ].to_numpy(dtype=float)

    if not result:
        raise ValueError(f"No atoms found for chain {chain_id!r}.")
    return result


def set_chain_coords_by_record(ppdb, chain_id, coords_by_record):
    """Replace chain coordinates in a PandasPdb object."""
    for record_name, coords in coords_by_record.items():
        df = ppdb.df.get(record_name)
        if df is None or df.empty:
            continue

        mask = df["chain_id"] == chain_id
        expected = int(mask.sum())

        if expected != len(coords):
            raise ValueError(
                f"{record_name} chain {chain_id}: expected {expected} "
                f"coordinates, received {len(coords)}."
            )

        df.loc[mask, ["x_coord", "y_coord", "z_coord"]] = coords
        ppdb.df[record_name] = df

    return ppdb


def get_ca_table(ppdb, chain_id):
    """Consistently ordered CA table for one chain."""
    atom_df = ppdb.df["ATOM"]
    ca = atom_df[
        (atom_df["chain_id"] == chain_id)
        & (atom_df["atom_name"] == "CA")
    ].copy()

    if ca.empty:
        raise ValueError(f"No CA atoms found for chain {chain_id!r}.")

    if "insertion" not in ca.columns:
        ca["insertion"] = ""

    ca["insertion"] = ca["insertion"].fillna("").astype(str)
    ca = ca.sort_values(
        ["residue_number", "insertion", "residue_name"]
    ).reset_index(drop=True)

    return ca


def get_ca_coords(ppdb, chain_id):
    """Ordered CA coordinates for one chain."""
    return get_ca_table(ppdb, chain_id)[
        ["x_coord", "y_coord", "z_coord"]
    ].to_numpy(dtype=float)


def matched_ca_coordinates(ppdb_source, ppdb_target, chain_id):
    """
    Match CA atoms by residue number, insertion code, and residue name.
    """
    src = get_ca_table(ppdb_source, chain_id)
    dst = get_ca_table(ppdb_target, chain_id)

    key_cols = ["residue_number", "insertion", "residue_name"]
    merged = src.merge(
        dst,
        on=key_cols,
        suffixes=("_src", "_dst"),
        how="inner",
    )

    if len(merged) < 3:
        raise ValueError(
            f"Fewer than three matched CA atoms for chain {chain_id!r}."
        )

    source_coords = merged[
        ["x_coord_src", "y_coord_src", "z_coord_src"]
    ].to_numpy(dtype=float)

    target_coords = merged[
        ["x_coord_dst", "y_coord_dst", "z_coord_dst"]
    ].to_numpy(dtype=float)

    residue_keys = [
        (
            int(row["residue_number"]),
            str(row["insertion"]),
            str(row["residue_name"]),
        )
        for _, row in merged.iterrows()
    ]

    return source_coords, target_coords, residue_keys


def rigid_transform_source_to_target(source_coords, target_coords):
    """
    Return rotation, translation satisfying approximately:
        target = rotation.apply(source) + translation
    """
    source_coords = np.asarray(source_coords, dtype=float)
    target_coords = np.asarray(target_coords, dtype=float)

    if source_coords.shape != target_coords.shape:
        raise ValueError(
            f"Coordinate shape mismatch: {source_coords.shape} versus "
            f"{target_coords.shape}."
        )

    source_centroid = source_coords.mean(axis=0)
    target_centroid = target_coords.mean(axis=0)

    source_local = source_coords - source_centroid
    target_local = target_coords - target_centroid

    rotation, _ = Rot.align_vectors(target_local, source_local)
    translation = target_centroid - rotation.apply(source_centroid)

    fitted = rotation.apply(source_coords) + translation
    rmsd = np.sqrt(
        np.mean(np.sum((fitted - target_coords) ** 2, axis=1))
    )

    return rotation, translation, float(rmsd)


def transform_all_records(ppdb, rotation, translation):
    """Apply one rigid transform to all ATOM/HETATM records."""
    translation = np.asarray(translation, dtype=float)

    for record_name in ("ATOM", "HETATM"):
        df = ppdb.df.get(record_name)
        if df is None or df.empty:
            continue

        coords = df[
            ["x_coord", "y_coord", "z_coord"]
        ].to_numpy(dtype=float)

        transformed = rotation.apply(coords) + translation

        df.loc[:, ["x_coord", "y_coord", "z_coord"]] = transformed
        ppdb.df[record_name] = df

    return ppdb


def min_distance_and_pair(coords_a, coords_b):
    """Minimum CA distance and corresponding indices."""
    tree_b = cKDTree(coords_b)
    distances, indices_b = tree_b.query(coords_a, k=1)

    idx_a = int(np.argmin(distances))
    idx_b = int(indices_b[idx_a])

    return float(distances[idx_a]), idx_a, idx_b


def count_interface_contacts(coords_a, coords_b, cutoff):
    """Number of CA-CA contacts within cutoff."""
    tree_a = cKDTree(coords_a)
    tree_b = cKDTree(coords_b)
    neighborhoods = tree_a.query_ball_tree(tree_b, r=cutoff)
    return int(sum(len(x) for x in neighborhoods))


# ============================================================
# Endpoint preparation
# ============================================================

def prepare_endpoints():
    """
    Align mode68 chain B onto mode0 chain B and derive the exact mode68 chain-A
    pose in the mode0 frame.
    """
    ppdb0 = read_ppdb(MODE0_PDB)
    ppdb68_original = read_ppdb(MODE68_PDB)

    fixed68, fixed0, fixed_keys = matched_ca_coordinates(
        ppdb68_original, ppdb0, FIXED_CHAIN
    )

    fixed_align_rot, fixed_align_t, fixed_align_rmsd = (
        rigid_transform_source_to_target(fixed68, fixed0)
    )

    ppdb68_aligned = read_ppdb(MODE68_PDB)
    ppdb68_aligned = transform_all_records(
        ppdb68_aligned,
        fixed_align_rot,
        fixed_align_t,
    )

    moving0_matched, moving68_matched, moving_keys = matched_ca_coordinates(
        ppdb0, ppdb68_aligned, MOVING_CHAIN
    )

    endpoint_rotation, _, endpoint_fit_rmsd = (
        rigid_transform_source_to_target(
            moving0_matched,
            moving68_matched,
        )
    )

    mode0_ca_centroid = moving0_matched.mean(axis=0)
    mode68_ca_centroid = moving68_matched.mean(axis=0)
    endpoint_translation = mode68_ca_centroid - mode0_ca_centroid

    moving_records0 = get_chain_coords_by_record(ppdb0, MOVING_CHAIN)
    local_moving_records0 = {
        record_name: coords - mode0_ca_centroid
        for record_name, coords in moving_records0.items()
    }

    moving_ca0 = get_ca_coords(ppdb0, MOVING_CHAIN)
    local_moving_ca0 = moving_ca0 - mode0_ca_centroid

    fixed_ca0 = get_ca_coords(ppdb0, FIXED_CHAIN)
    moving_ca68_exact = get_ca_coords(ppdb68_aligned, MOVING_CHAIN)

    endpoint_q = quaternion_wxyz(endpoint_rotation)
    endpoint_angle = rotation_angle_deg(endpoint_rotation)
    endpoint_t_magnitude = float(np.linalg.norm(endpoint_translation))

    translation_axis = unit_vector(endpoint_translation)
    endpoint_rotvec = endpoint_rotation.as_rotvec()
    endpoint_rotation_axis = unit_vector(endpoint_rotvec)

    return {
        "ppdb0": ppdb0,
        "ppdb68_aligned": ppdb68_aligned,
        "local_moving_records0": local_moving_records0,
        "local_moving_ca0": local_moving_ca0,
        "fixed_ca0": fixed_ca0,
        "moving_ca68_exact": moving_ca68_exact,
        "mode0_ca_centroid": mode0_ca_centroid,
        "endpoint_rotation": endpoint_rotation,
        "endpoint_translation": endpoint_translation,
        "endpoint_q": endpoint_q,
        "endpoint_angle_deg": endpoint_angle,
        "endpoint_t_magnitude_A": endpoint_t_magnitude,
        "translation_axis": translation_axis,
        "endpoint_rotation_axis": endpoint_rotation_axis,
        "fixed_align_rmsd_A": fixed_align_rmsd,
        "endpoint_fit_rmsd_A": endpoint_fit_rmsd,
        "n_fixed_ca_matches": len(fixed_keys),
        "n_moving_ca_matches": len(moving_keys),
    }


# ============================================================
# Curved control poses
# ============================================================

def direct_rotation_at_fraction(endpoint_rotation, fraction):
    """Rotation on the direct endpoint path at one fraction."""
    slerp = Slerp(
        [0.0, 1.0],
        Rot.from_quat(
            np.vstack([
                Rot.identity().as_quat(),
                endpoint_rotation.as_quat(),
            ])
        ),
    )
    return slerp([float(fraction)])[0]


def sample_control_pose(endpoint, rng):
    """
    Sample one control pose for a curved trajectory.
    """
    frac_lo, frac_hi = CONTROL_FRACTION_RANGE
    control_fraction = float(rng.uniform(frac_lo, frac_hi))

    if TAPER_CONTROL_OFFSETS_BY_ENDPOINT_DISTANCE:
        taper = 4.0 * control_fraction * (1.0 - control_fraction)
        taper = float(max(taper, 0.1))
    else:
        taper = 1.0

    # Translation control point
    direct_t = control_fraction * endpoint["endpoint_translation"]
    t_axis = endpoint["translation_axis"]
    e1_t, e2_t = orthonormal_basis_from_axis(t_axis)

    rho = taper * float(rng.uniform(0.0, CONTROL_TRANSLATION_OFFSET_MAX_A))
    phi = float(rng.uniform(0.0, 2.0 * np.pi))
    lateral = rho * (np.cos(phi) * e1_t + np.sin(phi) * e2_t)

    parallel_jitter = (
        taper
        * float(rng.uniform(
            -CONTROL_TRANSLATION_PARALLEL_JITTER_A,
            CONTROL_TRANSLATION_PARALLEL_JITTER_A,
        ))
        * t_axis
    )

    control_translation = direct_t + lateral + parallel_jitter

    # Rotation control point
    direct_q = direct_rotation_at_fraction(
        endpoint["endpoint_rotation"],
        control_fraction,
    )

    if rng.random() < 0.75:
        e1_r, e2_r = orthonormal_basis_from_axis(
            endpoint["endpoint_rotation_axis"]
        )
        psi = float(rng.uniform(0.0, 2.0 * np.pi))
        control_axis = (
            np.cos(psi) * e1_r
            + np.sin(psi) * e2_r
        )
    else:
        control_axis = random_unit_vector(rng)

    control_offset_deg = taper * float(
        rng.uniform(
            -CONTROL_ROTATION_OFFSET_MAX_DEG,
            CONTROL_ROTATION_OFFSET_MAX_DEG,
        )
    )

    perturb = Rot.from_rotvec(
        np.radians(control_offset_deg) * unit_vector(control_axis)
    )
    control_rotation = perturb * direct_q

    return {
        "control_fraction": control_fraction,
        "direct_translation": direct_t,
        "control_translation": control_translation,
        "lateral_offset_magnitude_A": float(np.linalg.norm(lateral)),
        "parallel_jitter_A": float(np.dot(parallel_jitter, t_axis)),
        "control_rotation": control_rotation,
        "control_offset_deg": control_offset_deg,
        "control_axis": unit_vector(control_axis),
    }


def segment_parameter_values(n, endpoint_dense):
    """Parameter values on [0, 1] including both endpoints."""
    if n < 2:
        raise ValueError("Need at least 2 samples per segment.")

    u = np.linspace(0.0, 1.0, n)

    if endpoint_dense:
        return 0.5 * (1.0 - np.cos(np.pi * u))

    return u


def curved_path_samples(endpoint, control):
    """
    Return all samples on:
        mode0 -> control -> mode68
    """
    q0 = Rot.identity()
    q1 = endpoint["endpoint_rotation"]

    t0 = np.zeros(3)
    t1 = endpoint["endpoint_translation"]

    qc = control["control_rotation"]
    tc = control["control_translation"]

    u = segment_parameter_values(
        SAMPLES_PER_SEGMENT,
        ENDPOINT_DENSE_SEGMENT_SPACING,
    )

    slerp_0c = Slerp(
        [0.0, 1.0],
        Rot.from_quat(
            np.vstack([q0.as_quat(), qc.as_quat()])
        ),
    )
    rotations_0c = slerp_0c(u)
    translations_0c = (
        (1.0 - u[:, None]) * t0
        + u[:, None] * tc
    )

    slerp_c1 = Slerp(
        [0.0, 1.0],
        Rot.from_quat(
            np.vstack([qc.as_quat(), q1.as_quat()])
        ),
    )
    rotations_c1 = slerp_c1(u)
    translations_c1 = (
        (1.0 - u[:, None]) * tc
        + u[:, None] * t1
    )

    samples = []

    for local_index, frac in enumerate(u):
        samples.append({
            "segment": "mode0_to_control",
            "segment_fraction": float(frac),
            "rotation": rotations_0c[local_index],
            "translation": translations_0c[local_index],
            "is_mode0_endpoint": bool(local_index == 0),
            "is_control_pose": bool(local_index == len(u) - 1),
            "is_mode68_endpoint": False,
        })

    for local_index in range(1, len(u)):
        frac = u[local_index]
        samples.append({
            "segment": "control_to_mode68",
            "segment_fraction": float(frac),
            "rotation": rotations_c1[local_index],
            "translation": translations_c1[local_index],
            "is_mode0_endpoint": False,
            "is_control_pose": False,
            "is_mode68_endpoint": bool(local_index == len(u) - 1),
        })

    n_total = len(samples)
    for global_index, sample in enumerate(samples):
        sample["path_step"] = global_index
        sample["path_fraction"] = (
            float(global_index) / float(n_total - 1)
            if n_total > 1 else 0.0
        )

    return samples


# ============================================================
# Structure generation
# ============================================================

def moving_coords_for_pose(endpoint, rotation, translation):
    """Generate chain-A coordinates from the mode0 rigid template."""
    target_centroid = (
        endpoint["mode0_ca_centroid"]
        + np.asarray(translation, dtype=float)
    )

    moving_records = {
        record_name: (
            rotation.apply(local_coords) + target_centroid
        )
        for record_name, local_coords
        in endpoint["local_moving_records0"].items()
    }

    moving_ca = (
        rotation.apply(endpoint["local_moving_ca0"])
        + target_centroid
    )

    return moving_records, moving_ca


def structure_for_sample(endpoint, sample):
    """Return a PDB structure and chain-A CA coordinates for one sample."""
    if sample["is_mode0_endpoint"]:
        return (
            copy.deepcopy(endpoint["ppdb0"]),
            get_ca_coords(endpoint["ppdb0"], MOVING_CHAIN),
            "exact_mode0",
        )

    if sample["is_mode68_endpoint"]:
        return (
            copy.deepcopy(endpoint["ppdb68_aligned"]),
            endpoint["moving_ca68_exact"].copy(),
            "exact_aligned_mode68",
        )

    moving_records, moving_ca = moving_coords_for_pose(
        endpoint,
        sample["rotation"],
        sample["translation"],
    )

    ppdb = copy.deepcopy(endpoint["ppdb0"])
    ppdb = set_chain_coords_by_record(
        ppdb,
        MOVING_CHAIN,
        moving_records,
    )

    return ppdb, moving_ca, "rigid_mode0_template"


# ============================================================
# Path-bundle generation
# ============================================================

def generate_curved_path_bundle(endpoint):
    """Generate all paths and return manifest records."""
    rng = np.random.default_rng(RANDOM_SEED)

    records = []
    pdb_count = 0

    print(f"Generating {N_PATHS} curved paths")
    print(
        f"Models per path: {2 * SAMPLES_PER_SEGMENT - 1} "
        f"(SAMPLES_PER_SEGMENT={SAMPLES_PER_SEGMENT})"
    )

    for path_id in range(N_PATHS):
        control = sample_control_pose(endpoint, rng)
        samples = curved_path_samples(endpoint, control)

        control_q = quaternion_wxyz(control["control_rotation"])
        control_t = control["control_translation"]
        control_angle = rotation_angle_deg(control["control_rotation"])
        control_t_mag = float(np.linalg.norm(control_t))

        for sample in samples:
            ppdb, moving_ca, structure_source = structure_for_sample(
                endpoint,
                sample,
            )

            min_ca_distance, closest_a, closest_b = (
                min_distance_and_pair(
                    moving_ca,
                    endpoint["fixed_ca0"],
                )
            )

            n_contacts = count_interface_contacts(
                moving_ca,
                endpoint["fixed_ca0"],
                INTERFACE_CA_CUTOFF_A,
            )

            is_clashing = (
                min_ca_distance < CLASH_CA_DISTANCE_A
            )

            sample_q = quaternion_wxyz(sample["rotation"])
            sample_t = np.asarray(sample["translation"], dtype=float)

            sample_rot_angle = rotation_angle_deg(sample["rotation"])
            sample_t_dev = float(np.linalg.norm(sample_t))

            pdb_name = ""
            if WRITE_ALL_MODELS:
                pdb_name = (
                    f"path_{path_id:06d}_"
                    f"step_{sample['path_step']:03d}.pdb"
                )
                out_pdbfile = os.path.join(PDB_OUT_DIR, pdb_name)
                write_ppdb(ppdb, out_pdbfile)
                pdb_count += 1

            records.append({
                "path_id": int(path_id),
                "path_step": int(sample["path_step"]),
                "path_fraction": float(sample["path_fraction"]),
                "segment": sample["segment"],
                "segment_fraction": float(sample["segment_fraction"]),

                "is_mode0_endpoint": bool(sample["is_mode0_endpoint"]),
                "is_control_pose": bool(sample["is_control_pose"]),
                "is_mode68_endpoint": bool(sample["is_mode68_endpoint"]),

                "pdb_file": pdb_name,
                "structure_source": structure_source,

                # Total pose relative to mode0
                "q0": float(sample_q[0]),
                "q1": float(sample_q[1]),
                "q2": float(sample_q[2]),
                "q3": float(sample_q[3]),
                "tx": float(sample_t[0]),
                "ty": float(sample_t[1]),
                "tz": float(sample_t[2]),
                "rot_angle_deg": sample_rot_angle,
                "t_dev": sample_t_dev,

                # Control-pose metadata
                "control_fraction": float(control["control_fraction"]),
                "control_q0": float(control_q[0]),
                "control_q1": float(control_q[1]),
                "control_q2": float(control_q[2]),
                "control_q3": float(control_q[3]),
                "control_tx": float(control_t[0]),
                "control_ty": float(control_t[1]),
                "control_tz": float(control_t[2]),
                "control_rot_angle_deg": control_angle,
                "control_t_dev": control_t_mag,
                "control_lateral_offset_magnitude_A": float(
                    control["lateral_offset_magnitude_A"]
                ),
                "control_parallel_jitter_A": float(
                    control["parallel_jitter_A"]
                ),
                "control_offset_deg_from_direct_path": float(
                    control["control_offset_deg"]
                ),
                "control_axis_x": float(control["control_axis"][0]),
                "control_axis_y": float(control["control_axis"][1]),
                "control_axis_z": float(control["control_axis"][2]),

                # Diagnostics
                "min_ca_distance_A": min_ca_distance,
                "is_clashing": bool(is_clashing),
                "interface_contact_pairs": int(n_contacts),
                "closest_moving_ca_index": int(closest_a),
                "closest_fixed_ca_index": int(closest_b),
            })

        if (path_id + 1) % 50 == 0:
            print(
                f"Generated {path_id + 1} paths; "
                f"wrote {pdb_count} PDBs"
            )

    print(f"Finished: {N_PATHS} paths, {pdb_count} PDB files")
    return records


# ============================================================
# Metadata output
# ============================================================

def write_manifest(records):
    """Write the manifest CSV."""
    if not records:
        raise RuntimeError("No path records were generated.")

    fieldnames = []
    for record in records:
        for key in record:
            if key not in fieldnames:
                fieldnames.append(key)

    with open(MANIFEST_CSV, "w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            restval="",
        )
        writer.writeheader()
        writer.writerows(records)


def write_config(endpoint, records):
    """Write the run configuration."""
    n_paths = len({r["path_id"] for r in records})
    n_written = sum(bool(r["pdb_file"]) for r in records)
    n_clashing = sum(bool(r["is_clashing"]) for r in records)
    n_controls = sum(bool(r["is_control_pose"]) for r in records)

    config = {
        "mode0_pdb": MODE0_PDB,
        "mode68_pdb": MODE68_PDB,
        "out_dir": OUT_DIR,
        "pdb_out_dir": PDB_OUT_DIR,
        "moving_chain": MOVING_CHAIN,
        "fixed_chain": FIXED_CHAIN,

        "path_method": {
            "rotation": (
                "piecewise quaternion SLERP: "
                "mode0 -> control -> mode68"
            ),
            "translation": (
                "piecewise linear CA-centroid interpolation: "
                "mode0 -> control -> mode68"
            ),
            "control_pose_generation": {
                "control_fraction_range": list(
                    map(float, CONTROL_FRACTION_RANGE)
                ),
                "max_perpendicular_translation_offset_A": float(
                    CONTROL_TRANSLATION_OFFSET_MAX_A
                ),
                "parallel_translation_jitter_A": float(
                    CONTROL_TRANSLATION_PARALLEL_JITTER_A
                ),
                "max_rotation_offset_deg": float(
                    CONTROL_ROTATION_OFFSET_MAX_DEG
                ),
                "taper_control_offsets_by_endpoint_distance": bool(
                    TAPER_CONTROL_OFFSETS_BY_ENDPOINT_DISTANCE
                ),
            },
        },

        "n_paths": int(N_PATHS),
        "samples_per_segment": int(SAMPLES_PER_SEGMENT),
        "models_per_path": int(2 * SAMPLES_PER_SEGMENT - 1),
        "endpoint_dense_segment_spacing": bool(
            ENDPOINT_DENSE_SEGMENT_SPACING
        ),

        "random_seed": int(RANDOM_SEED),
        "write_all_models": bool(WRITE_ALL_MODELS),
        "clash_ca_distance_A": float(CLASH_CA_DISTANCE_A),
        "interface_ca_cutoff_A": float(
            INTERFACE_CA_CUTOFF_A
        ),

        "generated_counts": {
            "paths": int(n_paths),
            "controls": int(n_controls),
            "manifest_rows": int(len(records)),
            "written_pdbs": int(n_written),
            "clashing_rows": int(n_clashing),
        },

        "endpoint_diagnostics": {
            "fixed_chain_alignment_rmsd_A": float(
                endpoint["fixed_align_rmsd_A"]
            ),
            "moving_chain_rigid_fit_rmsd_A": float(
                endpoint["endpoint_fit_rmsd_A"]
            ),
            "n_fixed_chain_ca_matches": int(
                endpoint["n_fixed_ca_matches"]
            ),
            "n_moving_chain_ca_matches": int(
                endpoint["n_moving_ca_matches"]
            ),
            "mode68_q_wxyz_from_mode0": [
                float(x) for x in endpoint["endpoint_q"]
            ],
            "mode68_rotation_angle_from_mode0_deg": float(
                endpoint["endpoint_angle_deg"]
            ),
            "mode68_translation_from_mode0_A": [
                float(x)
                for x in endpoint["endpoint_translation"]
            ],
            "mode68_translation_magnitude_from_mode0_A": float(
                endpoint["endpoint_t_magnitude_A"]
            ),
            "mode68_translation_axis": [
                float(x) for x in endpoint["translation_axis"]
            ],
            "mode68_rotation_axis": [
                float(x) for x in endpoint["endpoint_rotation_axis"]
            ],
        },
    }

    with open(CONFIG_JSON, "w") as handle:
        json.dump(config, handle, indent=2)


def main():
    clean_output_directory()
    endpoint = prepare_endpoints()

    print("Endpoint diagnostics")
    print("--------------------")
    print(
        "mode68 translation magnitude from mode0: "
        f"{endpoint['endpoint_t_magnitude_A']:.3f} A"
    )
    print(
        "mode68 rotation angle from mode0: "
        f"{endpoint['endpoint_angle_deg']:.3f} degrees"
    )
    print(
        "fixed-chain alignment RMSD: "
        f"{endpoint['fixed_align_rmsd_A']:.4f} A"
    )
    print(
        "moving-chain rigid-fit RMSD: "
        f"{endpoint['endpoint_fit_rmsd_A']:.4f} A"
    )
    print()

    records = generate_curved_path_bundle(endpoint)
    write_manifest(records)
    write_config(endpoint, records)

    print("\nDone.")
    print(f"Output directory: {OUT_DIR}")
    print(f"PDB directory:    {PDB_OUT_DIR}")
    print(f"Manifest:         {MANIFEST_CSV}")
    print(f"Config:           {CONFIG_JSON}")


if __name__ == "__main__":
    main()
