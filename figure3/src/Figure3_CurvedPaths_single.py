#!/usr/bin/env python
"""Generate one Figure 3B contour and one Figure 3C RMSD scatter per run.

Run from figure3/ with one complete BBM parameter file:
    python figure3/src/Figure3_CurvedPaths_single.py --params-pkl data/figure3/1gp2_gvmf_50.0_1.0_params.pkl
Replot the corresponding CSV without IMP, PKL or PDB files:
    python figure3/src/Figure3_CurvedPaths_single.py --params-pkl data/figure3/1gp2_gvmf_50.0_1.0_params.pkl --plot-only

The PKL supplies kappa, sigma, mixture weights, means and structural references.
The same generated PDBs are used for each independent run. The native
mode0 PDB is scored explicitly. Delta scores use the global minimum across
all generated structures plus native, shared by B and C. Docking RMSD is
computed after aligning fixed chain B, then measuring moving chain A.
Multi-MODEL PDBs use the selected one-based MODEL position (default first).
Single-component PKLs use the full grid; multicomponent PKLs retain the
existing mode0 geometric partition. The displayed RMSD mean excludes
the native marker and uses only visible generated points.

Dependencies: numpy, pandas, scipy, matplotlib; IMP.bbm for scoring only.
"""
import argparse
import os
import re
import tempfile
import warnings
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation
from scipy.spatial import Delaunay
from scipy.interpolate import CloughTocher2DInterpolator, NearestNDInterpolator
from scipy.ndimage import gaussian_filter

from example_paths import CURVED_PATH_DIR, DATA_DIR, OUTPUT_DIR

VERSION = "figure3-curved-paths-single-parameter"
DEFAULT_MODEL_DIR = CURVED_PATH_DIR / "pdbs"
DEFAULT_REFERENCE = DATA_DIR / "1gp2-alpha-beta_superimposed" / "model_0_sup.pdb"
DEFAULT_OUTPUT = OUTPUT_DIR / "BBM_single_well_curvedpaths"

# Established Figure 3B presentation settings, not scoring parameters.
CONTOUR_SETTINGS = {
    (50.0, 1.0): (10, 45, None),
    (50.0, 5.0): (10, 45, 11),
    (1.0, 5.0):  (18, None, 11),
}
FONT_SIZE_AXIS_LABEL = 20
FONT_SIZE_TITLE = 20
FONT_SIZE_TICK = 20
FONT_SIZE_LEGEND = 20
FONT_SIZE_COLORBAR_LABEL = 20
FONT_SIZE_COLORBAR_TICK = 20
plt.rcParams.update({
    "font.size": 20, "axes.titlesize": 20, "axes.labelsize": 20,
    "xtick.labelsize": 20, "ytick.labelsize": 20, "legend.fontsize": 20,
})


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", type=Path, default=Path(DEFAULT_MODEL_DIR))
    p.add_argument("--reference-pdb", type=Path, default=Path(DEFAULT_REFERENCE))
    p.add_argument("--params-pkl", type=Path,
                   help="One complete BBM PKL; its stored parameters are used directly.")
    p.add_argument("--records-csv", type=Path,
                   help="Cache path (default derived from the PKL filename).")
    p.add_argument("--output-dir", type=Path, default=Path(DEFAULT_OUTPUT))
    p.add_argument("--plot-only", action="store_true", help="Reuse the final CSV; do not import IMP or read PDBs.")
    p.add_argument("--score-only", action="store_true", help="Score all PDBs and save CSV without plotting.")
    p.add_argument("--plot-type", choices=("both", "landscape", "rmsd"), default="both")
    p.add_argument("--pdb-model", type=int, default=1,
                   help="One-based MODEL position in each generated PDB (default 1, not the MODEL serial).")
    p.add_argument("--reference-model", type=int, default=1,
                   help="One-based MODEL position in the native PDB (default 1).")
    p.add_argument("--moving-chain", default="A")
    p.add_argument("--fixed-chain", default="B")
    p.add_argument("--selection1", default="A", help="BBM selection1, in parameterization order.")
    p.add_argument("--selection2", default="B", help="BBM selection2, in parameterization order.")
    p.add_argument("--mode1-step", type=int, default=None, help="Terminal path step; inferred from complete numbered paths.")
    p.add_argument("--data-xmax", type=float, default=15.0)
    p.add_argument("--data-ymax", type=float, default=120.0)
    p.add_argument("--grid-x", type=int, default=400)
    p.add_argument("--grid-y", type=int, default=500)
    p.add_argument("--gaussian-smoothing", type=float, default=20.0)
    p.add_argument("--boundary-score", type=float, default=10.0)
    p.add_argument("--fixed-vmax", type=float, default=3.0)
    p.add_argument("--show-contour-text", action="store_true", help="Include contour labels, title and colorbar (default: hidden).")
    p.add_argument("--rmsd-xlim", nargs=2, type=float, default=(-0.05, 50.0))
    p.add_argument("--rmsd-ylim", nargs=2, type=float, default=(-0.05, 6.0))
    p.add_argument("--rmsd-all-paths", action="store_true", help="For multimode files include both path neighborhoods in C. Single-component files always use all paths.")
    p.add_argument("--mean-score-max", type=float, default=None,
                   help="Optional additional delta-score cutoff for the mean of visible generated points.")
    p.add_argument("--hide-mean-rmsd", action="store_true",
                   help="Do not show the mean RMSD line or label; by default the mean is shown.")
    p.add_argument("--show-plots", action="store_true")
    a = p.parse_args()
    if not a.params_pkl and not (a.plot_only and a.records_csv):
        p.error("--params-pkl is required for scoring; for --plot-only supply it or --records-csv.")
    if a.records_csv is None:
        cache_name = f"figure3_curved_path_scores_{a.params_pkl.stem}.csv"
        a.records_csv = OUTPUT_DIR / cache_name
        if a.plot_only and not a.records_csv.is_file():
            a.records_csv = DATA_DIR / "panels" / cache_name
    if a.plot_only and a.score_only:
        p.error("--plot-only and --score-only are mutually exclusive")
    if a.pdb_model < 1 or a.reference_model < 1:
        p.error("PDB model positions must be positive, one-based integers")
    if a.moving_chain == a.fixed_chain:
        p.error("moving and fixed chains must differ")
    if a.data_xmax <= 0 or a.data_ymax <= 0 or a.fixed_vmax <= 0:
        p.error("data limits and fixed-vmax must be positive")
    if a.grid_x < 10 or a.grid_y < 10 or a.gaussian_smoothing < 0:
        p.error("invalid grid or Gaussian smoothing")
    if a.rmsd_xlim[0] >= a.rmsd_xlim[1] or a.rmsd_ylim[0] >= a.rmsd_ylim[1]:
        p.error("invalid RMSD axis limits")
    if a.mean_score_max is not None and a.mean_score_max < 0:
        p.error("--mean-score-max must be nonnegative")
    return a


# Native reference and docking RMSD ------------------------------------------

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


def read_pdb_calpha(path, chain_ids):
    """Match CA atoms by chain, residue number, insertion code and residue name.

    Prefer blank alternate location, then A. Reject ambiguous duplicate atoms
    and multi-model PDBs rather than silently mixing coordinate identities.
    Call selected_pdb_model() first if the input has multiple MODELs.
    """
    coords = {chain: {} for chain in chain_ids}
    priority = {}
    model_count = 0
    with open(path) as h:
        for line in h:
            if line.startswith("MODEL "):
                model_count += 1
                if model_count > 1:
                    raise ValueError(f"Multi-model PDB not supported: {path}")
            if not line.startswith("ATOM  ") or line[12:16].strip() != "CA":
                continue
            chain = line[21:22]
            if chain not in coords:
                continue
            alt = line[16:17]
            if alt not in (" ", "A"):
                continue
            key = (int(line[22:26]), line[26:27].strip(), line[17:20].strip())
            rank = 0 if alt == " " else 1
            identity = (chain, key)
            if identity in priority:
                if priority[identity] < rank:
                    continue
                if priority[identity] == rank:
                    raise ValueError(f"Duplicate CA atom {identity!r}: {path}")
            priority[identity] = rank
            coords[chain][key] = np.asarray([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    for chain, atoms in coords.items():
        if not atoms:
            raise ValueError(f"No CA atoms for chain {chain!r}: {path}")
        if not np.isfinite(list(atoms.values())).all():
            raise ValueError(f"Nonfinite coordinates for chain {chain!r}: {path}")
    return coords


def coordinate_array(target, ref, chain, path):
    if target[chain].keys() != ref[chain].keys():
        missing = sorted(ref[chain].keys() - target[chain].keys())[:5]
        extra = sorted(target[chain].keys() - ref[chain].keys())[:5]
        raise ValueError(f"CA identities differ in {path}, chain {chain}: missing={missing}, extra={extra}")
    keys = sorted(ref[chain])
    return (np.asarray([ref[chain][key] for key in keys]),
            np.asarray([target[chain][key] for key in keys]))


def rmsd(x, y):
    return float(np.sqrt(np.mean(np.sum((x - y) ** 2, axis=1))))


def docking_rmsd(target, ref, moving, fixed, path):
    """Fit target fixed chain to native fixed chain; never fit moving chain."""
    a_ref, a = coordinate_array(target, ref, moving, path)
    b_ref, b = coordinate_array(target, ref, fixed, path)
    center_ref, center = b_ref.mean(axis=0), b.mean(axis=0)
    if len(b) < 3 or np.linalg.matrix_rank(b - center) < 2:
        raise ValueError("Need at least three noncollinear CA atoms on the fixed chain.")
    r, _ = Rotation.align_vectors(b_ref - center_ref, b - center)
    b_aligned = r.apply(b - center) + center_ref
    a_aligned = r.apply(a - center) + center_ref
    return rmsd(a_aligned, a_ref), rmsd(b_aligned, b_ref), rmsd(a, a_ref)


def canonical_quaternion(q):
    q = np.asarray(q, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) <= 1e-15:
        raise ValueError("Invalid internal BBM quaternion.")
    q = q / np.linalg.norm(q)
    return -q if q[0] < 0 else q


def bbm_pose(interface):
    transform = interface.get_pose_transform()
    q = canonical_quaternion(list(transform.get_rotation().get_quaternion()))
    t = np.asarray(list(transform.get_translation()), dtype=float)
    if t.shape != (3,) or not np.isfinite(t).all():
        raise ValueError("Invalid internal BBM translation.")
    return q, t


def pose_deviations(q, t, ref_q, ref_t):
    dot = float(np.clip(abs(np.dot(q, ref_q)), 0.0, 1.0))
    return float(np.linalg.norm(t - ref_t)), float(np.degrees(2 * np.arccos(dot)))


# Single parameter file and direct BBM scoring ------------------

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


def load_parameter_file(path):
    """Load and use one actual parameterization; do not override kappa or sigma."""
    from IMP.bbm.restraints import GaussianVMFMixtureParameters

    if not path.is_file():
        raise FileNotFoundError(f"Missing BBM parameter file: {path}")
    params = GaussianVMFMixtureParameters.from_file(str(path))
    params.validate()
    kappa = numeric_array(params.kappa, "kappa").reshape(-1)
    sigma = numeric_array(params.sigma, "sigma").reshape(-1)
    if kappa.size != 1 or kappa[0] < 0:
        raise ValueError(f"{path}: expected a scalar nonnegative kappa, found {kappa.tolist()}.")
    if sigma.size not in (1, 3) or sigma[0] <= 0 or not np.allclose(sigma, sigma[0], rtol=1e-7, atol=0):
        raise ValueError(f"{path}: expected a positive isotropic sigma for Figure 3, found {sigma.tolist()}.")
    if len(params.weights) < 1:
        raise ValueError(f"{path}: no BBM mixture components.")
    k, sig = float(kappa[0]), float(sigma[0])
    print(f"Loaded {path}; stored kappa={k:g}, sigma={sig:g} Å, components={len(params.weights)}")
    return params, k, sig


def score_pdb(path, params, selection1, selection2):
    """Score with all fields from the supplied PKL and return its internal pose."""
    import IMP
    import IMP.bbm
    from IMP.bbm.interface_cluster import get_particles_from_pdb, get_residue_sequence

    model, hierarchy, particles = get_particles_from_pdb(
        str(path), selection1=selection1, selection2=selection2
    )
    for i in range(2):
        expected = getattr(params, f"seq_{i}", None)
        if expected is not None and get_residue_sequence(particles[i]) != expected:
            raise ValueError(f"BBM sequence mismatch in {path}; selection {i+1}.")
    interface = IMP.bbm.RigidInterface(model, particles[0], particles[1])
    interface.set_reference(params.ref_coords_0, params.ref_coords_1,
                            params.ref_indices_0, params.ref_indices_1)
    restraint = IMP.bbm.GaussianVMFMixturePairRestraint(
        model, interface, params.weights, params.mu_q, params.kappa,
        params.mu_t, params.sigma, "BBM"
    )
    score = float(restraint.evaluate(False))
    if not np.isfinite(score):
        raise ValueError(f"Nonfinite BBM score for {path}.")
    q, t = bbm_pose(interface)
    return q, t, score


def numbered_paths(model_dir, terminal_step=None):
    """Require complete numbered paths; do not guess a missing endpoint."""
    files = sorted(model_dir.glob("*.pdb"))
    if not files:
        raise FileNotFoundError(f"No PDBs in {model_dir}. Run the grid generator first.")
    parsed, steps_by_path = [], {}
    for path in files:
        m = re.fullmatch(r"path_(\d+)_step_(\d+)\.pdb", path.name, flags=re.IGNORECASE)
        if m is None:
            raise ValueError(f"Unexpected PDB filename {path.name}; expected path_<id>_step_<step>.pdb.")
        pid, step = map(int, m.groups())
        steps = steps_by_path.setdefault(pid, set())
        if step in steps:
            raise ValueError(f"Duplicate path/step: {path.name}")
        steps.add(step)
        parsed.append((path, pid, step))
    last = max(max(steps) for steps in steps_by_path.values()) if terminal_step is None else terminal_step
    if last <= 0:
        raise ValueError("Mode1 terminal step must be positive.")
    required = set(range(last + 1))
    bad = [pid for pid, steps in steps_by_path.items() if steps != required]
    if bad:
        raise ValueError(f"Incomplete or inconsistent paths (first IDs: {bad[:5]}); expected steps 0–{last}.")
    print(f"Grid: {len(parsed)} PDBs, {len(steps_by_path)} complete paths, steps 0–{last}")
    return parsed, last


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


def score_grid(a):
    if not a.reference_pdb.is_file():
        raise FileNotFoundError(a.reference_pdb)
    params, kappa, sigma = load_parameter_file(a.params_pkl)
    paths, last = numbered_paths(a.model_dir, a.mode1_step)
    n_components = len(params.weights)
    print(f"BBM mixture components: {n_components}")
    if n_components == 1:
        print("Single-component BBM: all grid configurations will be used; no second-well partition.")
    chain_ids = (a.moving_chain, a.fixed_chain)
    reference_model = getattr(a, "reference_model", 1)
    pdb_model = getattr(a, "pdb_model", 1)
    with selected_pdb_model(a.reference_pdb, reference_model, chain_ids) as (native_pdb, ref_model_info):
        ref = read_pdb_calpha(native_pdb, chain_ids)
        print(f"Native reference: {a.reference_pdb}; MODEL position "
              f"{reference_model}/{ref_model_info['pdb_model_count']}; aligning {a.fixed_chain}, measuring {a.moving_chain}.")
        ref_q, ref_t, native_score = score_pdb(native_pdb, params, a.selection1, a.selection2)
    multiple_model_files = 0

    def make_row(path, kind, pid, step, q, t, score, values, model_info):
        td, angle = pose_deviations(q, t, ref_q, ref_t)
        return {
            "kind": kind, "pdb_file": path.name, "path_id": pid, "path_step": step,
            "terminal_step": last, "n_components": n_components,
            **model_info,
            "reference_model_position": ref_model_info["pdb_model_position"],
            "reference_model_count": ref_model_info["pdb_model_count"],
            "bbm_t_dev": td, "bbm_rot_angle_deg": angle,
            "rmsd": values[0], "fixed_chain_fit_rmsd": values[1], "rmsd_raw_moving": values[2],
            **{f"bbm_q{i}": float(v) for i, v in enumerate(q)},
            **{f"bbm_t{axis}": float(v) for axis, v in zip("xyz", t)},
            "score": score,
            "moving_chain": a.moving_chain, "fixed_chain": a.fixed_chain,
            "bbm_selection1": a.selection1, "bbm_selection2": a.selection2,
            "reference_pdb": str(a.reference_pdb.resolve()),
            "params_pkl": str(a.params_pkl.resolve()),
            "kappa": kappa, "sigma": sigma,
            "model_dir": str(a.model_dir.resolve()),
            "script_version": VERSION,
        }

    rows = [make_row(a.reference_pdb, "native", -1, -1, ref_q, ref_t, native_score, (0., 0., 0.), ref_model_info)]
    # Explicitly set the native pose origin (avoids roundoff in arccos).
    rows[0]["bbm_t_dev"] = rows[0]["bbm_rot_angle_deg"] = 0.0
    partial = a.records_csv.with_name(a.records_csv.stem + ".partial.csv")
    for i, (path, pid, step) in enumerate(paths, 1):
        try:
            with selected_pdb_model(path, pdb_model, chain_ids) as (selected, model_info):
                if model_info["pdb_model_count"] > 1:
                    multiple_model_files += 1
                    if multiple_model_files == 1:
                        print(f"Multiple MODEL records in {path.name}: using position {pdb_model} "
                              f"out of {model_info['pdb_model_count']} (serial {model_info['pdb_model_serial']}). "
                              "Other MODELs are not scored.")
                coords = read_pdb_calpha(selected, chain_ids)
                values = docking_rmsd(coords, ref, a.moving_chain, a.fixed_chain, path)
                if i == 1:
                    print(f"First grid structure: docking RMSD={values[0]:.4f} Å, fixed-chain fit RMSD={values[1]:.4f} Å")
                    if step == 0 and values[0] > 0.1:
                        warnings.warn("First path start differs from native; verify the MODEL selection and reference before interpreting results.")
                q, t, score = score_pdb(selected, params, a.selection1, a.selection2)
                rows.append(make_row(path, "generated", pid, step, q, t, score, values, model_info))
        except Exception as exc:
            atomic_csv(pd.DataFrame(rows), partial)
            raise RuntimeError(f"Scoring failed for {path}; partial data saved to {partial}.") from exc
        if i == 1 or i % 250 == 0 or i == len(paths):
            print(f"Scored {i}/{len(paths)} PDBs.")
            atomic_csv(pd.DataFrame(rows), partial)
    print(f"Multi-MODEL grid PDBs: {multiple_model_files}/{len(paths)}; "
          f"selected MODEL position {pdb_model} for each grid file.")
    df = pd.DataFrame(rows)
    # Same baseline for both panels; never reset after plotting filters.
    offset = float(df["score"].min())
    df["delta_score"] = df["score"] - offset
    df["score_offset"] = offset
    print(f"Score offset={offset:.6f}; Δ range 0–{df['delta_score'].max():.6f}")
    atomic_csv(df, a.records_csv)
    partial.unlink(missing_ok=True)
    print(f"Saved {len(paths)} generated rows + 1 native row to {a.records_csv}")
    return df


# Fixed geometric selection ----------------------

def load_records(a):
    """Replot a single-parameter cache without importing IMP or reading the PKL."""
    df = pd.read_csv(a.records_csv)
    required_numeric = ["path_step", "terminal_step", "bbm_t_dev", "bbm_rot_angle_deg",
                        "rmsd", "fixed_chain_fit_rmsd", "n_components",
                        "score", "delta_score", "score_offset", "kappa", "sigma"]
    required_text = ["kind", "pdb_file", "moving_chain", "fixed_chain", "params_pkl"]
    missing = set(required_numeric + required_text) - set(df)
    if missing:
        raise ValueError(f"Missing columns in {a.records_csv}: {sorted(missing)}; generate a new single-parameter CSV.")
    if not np.isfinite(df[required_numeric].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite values found in the cached Figure 3 CSV.")
    if len(df.loc[df["kind"].eq("native")]) != 1 or not df["kind"].isin(["native", "generated"]).all():
        raise ValueError("Expected one native row and generated models in the CSV.")
    for col in ("kappa", "sigma", "params_pkl"):
        if df[col].isna().any() or df[col].nunique() != 1:
            raise ValueError(f"Expected a single consistent {col} in the CSV.")
    if df["kappa"].iloc[0] < 0 or df["sigma"].iloc[0] <= 0:
        raise ValueError("Invalid cached kappa or sigma.")
    offset = float(df["score"].min())
    if not np.allclose(df["score_offset"], offset, rtol=1e-10, atol=1e-8) or not np.allclose(
            df["delta_score"], df["score"] - offset, rtol=1e-10, atol=1e-8):
        raise ValueError("Cached delta scores do not share the global minimum baseline.")
    if a.params_pkl and Path(df["params_pkl"].iloc[0]).name != a.params_pkl.name:
        raise ValueError("Cached parameter filename differs from --params-pkl; select the correct cache.")
    print(f"Loaded {len(df)} rows from {a.records_csv}; cached parameters: {df['params_pkl'].iloc[0]}")
    return df


def mode0_partition(df, a):
    native = df.loc[df["kind"].eq("native")].iloc[0]
    generated = df.loc[df["kind"].eq("generated")].copy()
    if generated.empty:
        raise ValueError("No generated PDB records.")
    steps = generated["terminal_step"].unique()
    if len(steps) != 1:
        raise ValueError("Inconsistent final path steps in the CSV.")
    last = int(steps[0])
    if a.mode1_step is not None and last != a.mode1_step:
        raise ValueError(f"Cached terminal step {last} differs from --mode1-step {a.mode1_step}.")
    first = generated.loc[generated["path_step"].eq(0)]
    terminal = generated.loc[generated["path_step"].eq(last)]
    if first.empty or terminal.empty:
        raise ValueError("Missing start or terminal path endpoints.")
    counts = df["n_components"].unique()
    if (len(counts) != 1 or not np.isfinite(counts[0])
            or int(counts[0]) != counts[0] or counts[0] < 1):
        raise ValueError("Expected one consistent positive mixture component count in the CSV.")
    if first["rmsd"].median() > .1:
        warnings.warn("Path starts differ from the chosen native reference; check the native PDB.")
    print(f"Fixed-chain alignment RMSD: median {generated.fixed_chain_fit_rmsd.median():.4f} Å; max {generated.fixed_chain_fit_rmsd.max():.4f} Å")
    if generated.fixed_chain_fit_rmsd.max() > .1:
        warnings.warn("Some fixed chains have a shape mismatch after alignment; inspect fixed_chain_fit_rmsd.")
    if counts[0] == 1:
        # The destination of the path is a configuration, not a BBM mixture
        # center. No second-well assignment is meaningful for this potential.
        print(f"Single-component selection: all {len(generated)} generated structures.")
        return native, generated, generated.copy()

    cols = ["bbm_t_dev", "bbm_rot_angle_deg"]
    origin = native[cols].to_numpy(dtype=float)
    other = terminal[cols].median().to_numpy(dtype=float)
    spread = terminal[cols].max() - terminal[cols].min()
    if float(spread.iloc[0]) > .1 or float(spread.iloc[1]) > .1:
        warnings.warn("Terminal endpoint poses differ across paths; using their median for a fixed geometric partition.")
    scale = np.array([a.data_xmax, a.data_ymax])
    if np.linalg.norm((other - origin) / scale) < 1e-6:
        raise ValueError("Mode0 and mode1 endpoints coincide in the radial plane; cannot assign mode0.")
    xy = generated[cols].to_numpy(dtype=float)
    d0 = np.sum(((xy - origin) / scale)**2, axis=1)
    d1 = np.sum(((xy - other) / scale)**2, axis=1)
    mode0 = generated.loc[d0 <= d1].copy()
    if mode0.empty:
        raise ValueError("No generated models in mode0 neighborhood.")
    print(f"Multicomponent mode0 selection: {len(mode0)}/{len(generated)} generated structures.")
    return native, generated, mode0


# Original direct contour rendering: reused established manuscript settings -
def build_minimum_bin_table(df, data_xlim, data_ylim, n_bins_x, n_bins_y):
    """
    Build both:
        1. an occupied-bin table for bounded cubic interpolation;
        2. full minimum-score and sample-count matrices for diagnostics.
    """
    x_edges = np.linspace(data_xlim[0], data_xlim[1], n_bins_x + 1)
    y_edges = np.linspace(data_ylim[0], data_ylim[1], n_bins_y + 1)
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])

    minimum = np.full((n_bins_y, n_bins_x), np.nan, dtype=float)
    counts = np.zeros((n_bins_y, n_bins_x), dtype=int)

    x = df["plot_x"].to_numpy(dtype=float)
    y = df["plot_y"].to_numpy(dtype=float)
    score = df["score_plot"].to_numpy(dtype=float)

    in_range = (
        (x >= data_xlim[0]) & (x <= data_xlim[1]) &
        (y >= data_ylim[0]) & (y <= data_ylim[1])
    )

    x = x[in_range]
    y = y[in_range]
    score = score[in_range]

    if len(score) == 0:
        raise RuntimeError("No scored models lie inside the requested plot limits.")

    x_bin = np.searchsorted(x_edges, x, side="right") - 1
    y_bin = np.searchsorted(y_edges, y, side="right") - 1
    x_bin = np.clip(x_bin, 0, n_bins_x - 1)
    y_bin = np.clip(y_bin, 0, n_bins_y - 1)

    for ix, iy, value in zip(x_bin, y_bin, score):
        counts[iy, ix] += 1
        if np.isnan(minimum[iy, ix]) or value < minimum[iy, ix]:
            minimum[iy, ix] = value

    rows = []
    for iy, yc in enumerate(y_centers):
        for ix, xc in enumerate(x_centers):
            if not np.isfinite(minimum[iy, ix]):
                continue

            rows.append({
                "x": float(xc),
                "y": float(yc),
                "score": float(minimum[iy, ix]),
                "count": int(counts[iy, ix]),
                "source": "observed_bin",
                "source_mode": "",
            })

    table = pd.DataFrame(rows)
    if table.empty:
        raise RuntimeError("No occupied bins were found.")

    matrix_data = {
        "x_edges": x_edges,
        "y_edges": y_edges,
        "x_centers": x_centers,
        "y_centers": y_centers,
        "score_matrix": minimum,
        "count_matrix": counts,
    }

    return table, matrix_data


def endpoint_control_points(mode0, mode1):
    """Return measured endpoint scores for the currently active mode(s)."""
    rows = []
    for mode in active_mode_list(mode0, mode1):
        rows.append({
            "x": float(mode["x"]),
            "y": float(mode["y"]),
            "score": float(mode["score_plot"]),
            "count": int(mode["count"]),
            "source": "observed_endpoint",
            "source_mode": mode["label"],
        })
    return pd.DataFrame(rows)


def add_boundary_control_points(table, extended_xlim, extended_ylim, score_value, n_per_edge):
    xs = np.linspace(extended_xlim[0], extended_xlim[1], n_per_edge)
    ys = np.linspace(extended_ylim[0], extended_ylim[1], n_per_edge)

    rows = []
    for x in xs:
        rows.append({"x": float(x), "y": float(extended_ylim[0]), "score": float(score_value),
                     "count": 0, "source": "boundary_control", "source_mode": ""})
        rows.append({"x": float(x), "y": float(extended_ylim[1]), "score": float(score_value),
                     "count": 0, "source": "boundary_control", "source_mode": ""})
    for y in ys[1:-1]:
        rows.append({"x": float(extended_xlim[0]), "y": float(y), "score": float(score_value),
                     "count": 0, "source": "boundary_control", "source_mode": ""})
        rows.append({"x": float(extended_xlim[1]), "y": float(y), "score": float(score_value),
                     "count": 0, "source": "boundary_control", "source_mode": ""})

    return pd.concat([table, pd.DataFrame(rows)], ignore_index=True)


def aggregate_interpolation_points(table):
    rounded = table.copy()
    rounded["x_key"] = rounded["x"].round(6)
    rounded["y_key"] = rounded["y"].round(6)

    grouped = (
        rounded.groupby(["x_key", "y_key"], as_index=False)
        .agg(
            x=("x", "mean"),
            y=("y", "mean"),
            score=("score", "min"),
            count=("count", "sum"),
            source=("source", lambda v: "|".join(sorted(set(v)))),
            source_mode=("source_mode", lambda v: "|".join(sorted(set(val for val in v if val)))),
        )
    )
    return grouped[["x", "y", "score", "count", "source", "source_mode"]]


def fit_linear_smoothed_surface(
    interpolation_table,
    plot_xlim,
    plot_ylim,
    grid_x,
    grid_y,
    gaussian_sigma=1.2,
    fill_value=None,
):
    """
    Smooth Clough-Tocher interpolation with local range limiting.

    Clough-Tocher gives smooth contours but can overshoot strongly between
    sparse points. Here the cubic result is constrained to the minimum and
    maximum score of the Delaunay triangle containing each grid point.

    This prevents artificial minima/maxima while retaining a much smoother
    surface than piecewise-linear interpolation.
    """

    points = interpolation_table[["x", "y"]].to_numpy(dtype=float)
    values = interpolation_table["score"].to_numpy(dtype=float)

    xs = np.linspace(plot_xlim[0], plot_xlim[1], grid_x)
    ys = np.linspace(plot_ylim[0], plot_ylim[1], grid_y)
    X, Y = np.meshgrid(xs, ys)

    # ------------------------------------------------------------
    # Normalize coordinates explicitly.
    # This makes x and y comparable numerically and lets the
    # Clough-Tocher and Delaunay triangulations use the same space.
    # ------------------------------------------------------------
    xmin, xmax = np.min(points[:, 0]), np.max(points[:, 0])
    ymin, ymax = np.min(points[:, 1]), np.max(points[:, 1])

    xspan = max(xmax - xmin, 1e-12)
    yspan = max(ymax - ymin, 1e-12)

    points_scaled = points.copy()
    points_scaled[:, 0] = (points[:, 0] - xmin) / xspan
    points_scaled[:, 1] = (points[:, 1] - ymin) / yspan

    query = np.column_stack([X.ravel(), Y.ravel()])
    query_scaled = query.copy()
    query_scaled[:, 0] = (query[:, 0] - xmin) / xspan
    query_scaled[:, 1] = (query[:, 1] - ymin) / yspan

    # ------------------------------------------------------------
    # Smooth cubic interpolation.
    # ------------------------------------------------------------
    interpolator = CloughTocher2DInterpolator(
        points_scaled,
        values,
        fill_value=np.nan,
        tol=1e-6,
        maxiter=400,
        rescale=False,
    )

    Z_flat = interpolator(query_scaled)

    # ------------------------------------------------------------
    # Find the Delaunay triangle containing each query location.
    # ------------------------------------------------------------
    triangulation = Delaunay(points_scaled)
    simplex = triangulation.find_simplex(query_scaled)

    inside = simplex >= 0

    # ------------------------------------------------------------
    # Critical step:
    # constrain the cubic interpolation to the score range of the
    # three vertices of its local triangle.
    #
    # Therefore the cubic interpolation cannot invent a new minimum
    # below all surrounding observations or a new maximum above them.
    # ------------------------------------------------------------
    inside_indices = np.where(inside)[0]

    if len(inside_indices):
        triangle_vertices = triangulation.simplices[simplex[inside]]

        triangle_values = values[triangle_vertices]

        local_min = np.min(triangle_values, axis=1)
        local_max = np.max(triangle_values, axis=1)

        original_inside = Z_flat[inside].copy()

        Z_flat[inside] = np.clip(
            Z_flat[inside],
            local_min,
            local_max,
        )

        n_limited = int(
            np.sum(
                ~np.isclose(
                    original_inside,
                    Z_flat[inside],
                    rtol=1e-10,
                    atol=1e-12,
                )
            )
        )

        print(
            f"Clough-Tocher local range limiting: "
            f"{n_limited} grid points adjusted."
        )

    # ------------------------------------------------------------
    # Outside convex hull.
    # ------------------------------------------------------------
    missing = ~np.isfinite(Z_flat)

    if np.any(missing):
        if fill_value is None:
            nearest = NearestNDInterpolator(
                points_scaled,
                values,
            )
            Z_flat[missing] = nearest(query_scaled[missing])
        else:
            Z_flat[missing] = float(fill_value)

    Z = Z_flat.reshape(X.shape)

    print(
        "Bounded Clough-Tocher before Gaussian smoothing:",
        "min =", float(np.nanmin(Z)),
        "max =", float(np.nanmax(Z)),
    )

    # ------------------------------------------------------------
    # Cosmetic smoothing after the shape-preserving constraint.
    # Gaussian filtering cannot generate the huge cubic overshoot
    # that occurred above.
    # ------------------------------------------------------------
    if gaussian_sigma is not None and gaussian_sigma > 0:
        Z = gaussian_filter(
            Z,
            sigma=float(gaussian_sigma),
            mode="nearest",
        )

    print(
        "Final surface after Gaussian smoothing:",
        "min =", float(np.nanmin(Z)),
        "max =", float(np.nanmax(Z)),
    )

    return X, Y, Z


def active_mode_list(mode0=None, mode1=None):
    """Return the non-None endpoint mode dictionaries in plotting order."""
    return [mode for mode in (mode0, mode1) if mode is not None]


def save_figure(fig, output_dir, stem, show_plots=False):
    """
    Save PNG and SVG into one explicit output directory.

    Returns absolute output paths so the run log shows exactly where files went.
    """
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    png_path = output_dir / f"{stem}.png"
    svg_path = output_dir / f"{stem}.svg"

    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")

    if show_plots:
        plt.show()
    else:
        plt.close(fig)

    if not png_path.exists() or not svg_path.exists():
        raise RuntimeError(
            f"Figure save failed for {stem}: "
            f"{png_path} / {svg_path}"
        )

    print(f"Saved: {png_path}")
    print(f"Saved: {svg_path}")

    return png_path, svg_path


def draw_endpoint_markers(ax, mode0, mode1):
    """Draw markers only for endpoint modes included in the current plot."""
    for mode in active_mode_list(mode0, mode1):
        ax.scatter(
            mode["x"], mode["y"],
            marker="*",
            s=310,
            facecolor="white",
            edgecolor="black",
            linewidth=1.4,
            label=f"{mode['label']}: score={mode['score_raw']:.2f}",
            zorder=20,
        )


def plot_interior_only(
    X,
    Y,
    Z,
    mode0,
    mode1,
    xlim,
    ylim,
    score_label,
    coordinate_label,
    output_dir,
    output_stem,
    levels,
    vmax_percentile,
    cmap,
    fixed_vmin=None,
    fixed_vmax=None,
    panel_title=None,
    show_plots=False,
    hline_y=None,
    vline_x=None,
    refline_color="white",
    hline_color=None,
    vline_color=None,
    refline_width=1.2,
    refline_alpha=0.9,
    hide_all_text=False,
):
    vmin = float(np.nanmin(Z)) if fixed_vmin is None else float(fixed_vmin)
    vmax = (
        float(np.nanpercentile(Z, vmax_percentile))
        if fixed_vmax is None
        else float(fixed_vmax)
    )
    if np.isclose(vmin, vmax):
        vmax = vmin + 1.0

    # Interpolation may overshoot slightly below the physical minimum.
    # Delta scores are non-negative, so clip interpolation artifacts at vmin.
    Z_plot = np.asarray(Z, dtype=float).copy()

    nonfinite = ~np.isfinite(Z_plot)
    if np.any(nonfinite):
        print(
            f"WARNING: replacing {np.sum(nonfinite)} non-finite interpolated "
            f"grid values with vmax={vmax:.3f}"
        )
        Z_plot[nonfinite] = vmax

    n_below = int(np.sum(Z_plot < vmin))
    if n_below:
        print(
            f"Clipping {n_below} interpolated grid values below vmin={vmin:.3f} "
            "to remove interpolation undershoot."
        )

    Z_plot = np.maximum(Z_plot, vmin)
    Z_plot = np.clip(Z_plot, vmin, vmax)


    contour_levels = np.linspace(vmin, vmax, levels)

    fig, ax = plt.subplots(figsize=(8.4, 6.7))
    contour = ax.contourf(
        X, Y, Z_plot,
        levels=contour_levels,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        extend="max",
    )
    ax.contour(
        X, Y, Z_plot,
        levels=np.linspace(vmin, vmax, 10),
        colors="black",
        linewidths=0.35,
        alpha=0.25,
    )

    if not hide_all_text:
        cbar = fig.colorbar(contour, ax=ax, pad=0.03)
        cbar.set_label(
            f"Δ BBM score (smoothed minimum)",
            fontsize=FONT_SIZE_COLORBAR_LABEL,
        )
        cbar.ax.tick_params(labelsize=FONT_SIZE_COLORBAR_TICK)

    draw_endpoint_markers(ax, mode0, mode1)

    if hline_y is not None:
        ax.axhline(
            float(hline_y),
            linestyle="--",
            color=refline_color if hline_color is None else hline_color,
            linewidth=refline_width,
            alpha=refline_alpha,
            zorder=15,
        )

    if vline_x is not None:
        ax.axvline(
            float(vline_x),
            linestyle="--",
            color=refline_color if vline_color is None else vline_color,
            linewidth=refline_width,
            alpha=refline_alpha,
            zorder=15,
        )

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    if hide_all_text:
        # Preserve the contour, reference lines, endpoint markers and spines.
        ax.tick_params(axis="both", which="both", bottom=False, top=False,
                       left=False, right=False, labelbottom=False,
                       labeltop=False, labelleft=False, labelright=False)
    else:
        ax.set_xlabel("Translation deviation from mode0 (Å)", fontsize=FONT_SIZE_AXIS_LABEL)
        ax.set_ylabel("Rotation-angle deviation from mode0 (degrees)", fontsize=FONT_SIZE_AXIS_LABEL)
        if panel_title is None:
            n_modes = len(active_mode_list(mode0, mode1))
            well_text = "one endpoint well" if n_modes == 1 else "two endpoint wells"
            panel_title = (
                f"BBM score landscape with {well_text}\n"
                f"Coordinates: {coordinate_label}"
            )
        ax.set_title(panel_title, fontsize=FONT_SIZE_TITLE)
        ax.tick_params(axis="both", which="major", labelsize=FONT_SIZE_TICK)
        if active_mode_list(mode0, mode1):
            ax.legend(loc="best", frameon=True, fontsize=FONT_SIZE_LEGEND)

    fig.tight_layout()
    save_figure(
        fig,
        output_dir=output_dir,
        stem=output_stem,
        show_plots=show_plots,
    )


def plot_panel_b(a, native, mode0, token, title, bins_x, hline, vline):
    score_col = "delta_score"
    data = mode0.assign(plot_x=mode0.bbm_t_dev, plot_y=mode0.bbm_rot_angle_deg,
                        score_plot=mode0[score_col])
    xlim, ylim = (0., a.data_xmax), (0., a.data_ymax)
    observed, _ = build_minimum_bin_table(data, xlim, ylim, bins_x, 10)
    endpoint = {"label": "mode0", "x": float(native.bbm_t_dev),
                "y": float(native.bbm_rot_angle_deg), "score_plot": float(native[score_col]),
                "score_raw": float(native[score_col]), "count": 1}
    table = pd.concat([observed, endpoint_control_points(endpoint, None)], ignore_index=True)
    ex, ey = (-18., xlim[1]), (-35., max(205., ylim[1] + 1.))
    table = add_boundary_control_points(table, ex, ey, a.boundary_score, 40)
    table = aggregate_interpolation_points(table)
    X, Y, Z = fit_linear_smoothed_surface(
        table, ex, ey, max(a.grid_x + 100, 360), max(a.grid_y + 120, 420),
        gaussian_sigma=a.gaussian_smoothing, fill_value=a.boundary_score)
    mask_x = (X[0, :] >= xlim[0]) & (X[0, :] <= xlim[1])
    mask_y = (Y[:, 0] >= ylim[0]) & (Y[:, 0] <= ylim[1])
    sl = np.ix_(mask_y, mask_x)
    plot_interior_only(X[sl], Y[sl], Z[sl], endpoint, None, xlim, ylim,
                       "Δ BBM score", "BBM internal pose", a.output_dir,
                       f"BBM_mode0_{token}", 120, 97.0, "BuPu_r",
                       fixed_vmin=0., fixed_vmax=a.fixed_vmax, panel_title=title,
                       show_plots=a.show_plots, hline_y=hline, vline_x=vline,
                       hline_color="red", vline_color="green", refline_width=2,
                       hide_all_text=not a.show_contour_text)


def plot_panel_c(a, native, generated, token):
    """Actual generated RMSD vs shared delta score; no fitted funnel or sampling claim."""
    col = "delta_score"
    x, y = generated["rmsd"], generated[col]
    visible = x.between(*a.rmsd_xlim) & y.between(*a.rmsd_ylim)
    print(f"{token} scatter: {int(visible.sum())}/{len(generated)} generated models visible; "
          f"native Δ score={native[col]:.6g}")
    if not visible.any():
        warnings.warn(f"No generated models visible for {token}; adjust RMSD axes.")
    with plt.rc_context({"font.size": 24, "axes.labelsize": 24,
                         "xtick.labelsize": 24, "ytick.labelsize": 24}):
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.scatter(x, y, s=10, alpha=.5, color="C0", label="Generated models")
        ax.scatter(float(native.rmsd), float(native[col]), color="purple", s=200,
                   label="Native model", zorder=4)
        ax.set_xlim(a.rmsd_xlim)
        ax.set_ylim(a.rmsd_ylim)
        ax.set_xlabel("RMSD (Å)", fontsize=24)
        ax.set_ylabel("Δ Score", fontsize=24)
        if not a.rmsd_ylim[0] <= float(native[col]) <= a.rmsd_ylim[1]:
            warnings.warn(f"Native score for {token} is outside the displayed y limits.")
        if not a.hide_mean_rmsd:
            # The mean is calculated only from generated points within BOTH
            # displayed axis limits; the native marker is not included.
            # Repeated generated configurations retain their path weighting.
            mean_mask = visible.copy()
            if a.mean_score_max is not None:
                mean_mask &= y <= a.mean_score_max
            selected = x.loc[mean_mask]
            if selected.empty:
                warnings.warn(f"No visible generated models meet the mean RMSD selection for {token}.")
            else:
                mean = float(selected.mean())
                criterion = ("visible points" if a.mean_score_max is None
                             else f"visible points, Δ ≤ {a.mean_score_max:g}")
                print(f"{token} mean RMSD ({criterion}, n={len(selected)}): {mean:.2f} Å")
                ax.axvline(mean, color="salmon", linestyle="--", linewidth=3, zorder=3)
                label = f"Mean = {mean:.2f} Å"
                if a.mean_score_max is not None:
                    label += f"\nΔ ≤ {a.mean_score_max:g}"
                ax.text(.98, .035, label, transform=ax.transAxes,
                        ha="right", va="bottom", fontsize=18)
        ax.tick_params(axis="both", labelsize=24)
        fig.tight_layout()
        a.output_dir.mkdir(parents=True, exist_ok=True)
        stem = a.output_dir / f"rmsd_vs_score_curvedpaths_{token}"
        fig.savefig(f"{stem}.png", dpi=300)
        fig.savefig(f"{stem}.svg")
        if a.show_plots:
            plt.show()
        plt.close(fig)
        print(f"Saved {stem}.png and .svg")


def main():
    a = parse_args()
    print(VERSION)
    df = load_records(a) if a.plot_only else score_grid(a)
    if a.score_only:
        return
    native, generated, mode0 = mode0_partition(df, a)
    kappa, sigma = float(df["kappa"].iloc[0]), float(df["sigma"].iloc[0])
    token = f"k{kappa:g}_s{sigma:g}".replace(".", "p")
    bins_x, hline, vline = CONTOUR_SETTINGS.get((kappa, sigma), (10, None, None))
    print(f"\nParameter combination: κ={kappa:g}, σ={sigma:g} Å")
    if a.plot_type in ("both", "landscape"):
        plot_panel_b(a, native, mode0, token, f"κ={kappa:g}, σ={sigma:g} Å", bins_x, hline, vline)
    if a.plot_type in ("both", "rmsd"):
        plot_panel_c(a, native, generated if a.rmsd_all_paths else mode0, token)


if __name__ == "__main__":
    main()
