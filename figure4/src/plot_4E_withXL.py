#!/usr/bin/env python
"""Generate the global best-scoring BBM log posterior odds histogram.

Rank sampled production models from all independent runs by Total_Score
(lower is better), retain the best fraction, and evaluate their poses
using the actual BBM parameter file and IMP.bbm.RigidInterface.

Lambda = ln(gamma_2 / gamma_1) = log(w2*p(u|u2)) - log(w1*p(u|u1)).
Negative values prefer Mode 1; positive values prefer Mode 2.

Requires NumPy and Matplotlib. IMP (including IMP.bbm) and RMF are
needed only when computing a fresh log-odds CSV.

Outputs (in output/<DATATYPE>-images/):
    model_distribution_log_posterior_odds_global_best.csv
    model_distribution_log_posterior_odds_global_best.png

The CSV stores the selected model identities, scores and log odds.
Subsequent plotting can use it directly, without reading RMFs.
"""
import ast
import csv
import argparse
import os
import tempfile

import numpy as np
import matplotlib.pyplot as plt


# User settings
from example_paths import DATA_DIR, OUTPUT_DIR as FIGURE_OUTPUT_DIR, PARAMETER_DIR


DATATYPE = "WITHXL-k100s1"

BASE_OUTPUT_DIR = FIGURE_OUTPUT_DIR / DATATYPE
RUN_IDS = range(1, 101)
RUN_FOLDER_TEMPLATE = "REX1_Run{run_id}_k100.0_s1.0"
RUN_RMF_RELATIVE_PATH = os.path.join("rmfs", "0.rmf3")
RUN_STAT_RELATIVE_PATH = "stat.0.out"

FIRST_FRAME = 1000
LAST_FRAME = 2000  # Exclusive
FRAME_STEP = 10
FRAME_IDS = list(range(FIRST_FRAME, LAST_FRAME, FRAME_STEP))

GLOBAL_BEST_FRACTION = 0.70
TOTAL_SCORE_FIELD = "Total_Score"

# Use the exact BBM parameter file used during sampling (.pkl or .json).
BBM_PARAMETER_FILE = os.environ.get(
    "BBM_PARAMETER_FILE", str(PARAMETER_DIR / "1gp2_gvmf_100.0_1.0_params.pkl")
)

# Same selections as the original PMI BBM restraint. None infers the
# molecule name from the corresponding chain.
BBM_SELECTION1 = None
BBM_SELECTION2 = None
MOVING_CHAIN = "A"
FIXED_CHAIN = "B"

# Zero-based component indices in Mode 1, Mode 2 plotting order.
BBM_COMPONENT_ORDER = (0, 1)
# "antipodal": manuscript Eq. 6;
BBM_ROTATIONAL_DENSITY = "antipodal"

OUTPUT_DIR = FIGURE_OUTPUT_DIR / (DATATYPE + "-images")
OUTPUT_FILE = os.path.join(
    OUTPUT_DIR, "model_distribution_log_posterior_odds_global_best.png"
)

LOG_ODDS_CSV = os.path.join(
    OUTPUT_DIR, "model_distribution_log_posterior_odds_global_best.csv"
)
# True: plot directly from the saved CSV if it exists; otherwise compute it.
# False: recompute the selected ensemble and BBM log odds, then replace the CSV.
# Set False whenever input data, model selection, or BBM parameters change.
# LOG_ODDS_CSV may also point to the original responsibility CSV, which
# already contains a log_posterior_odds column.
REUSE_LOG_ODDS_CACHE = True

# If an existing frame cache was used by the original analysis, read only
# its run/frame identities to preserve the same selection pool. Set False
# if the run list or frame range has changed. No cache is written.
REUSE_FRAME_CACHE = True
FRAME_CSV = os.path.join(OUTPUT_DIR, "model_distribution_frames_bbm_pose.csv")

N_LOG_POSTERIOR_ODDS_BINS = 81
plt.rcParams.update({
    "font.size": 20,
    "axes.labelsize": 22,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
})


# RMF access and frame identities
class RMFReader:
    """Load RMF frames and infer BBM selections from the hierarchy."""

    def __init__(self, rmf_file):
        import IMP
        import IMP.rmf
        import IMP.atom
        import IMP.core
        import IMP.pmi  # Needed by some PMI hierarchies.
        import RMF

        if not os.path.isfile(rmf_file):
            raise FileNotFoundError(f"RMF file not found: {rmf_file}")

        self.IMP = IMP
        self.RMF = RMF
        self.rmf_file = rmf_file
        self.rh = RMF.open_rmf_file_read_only(rmf_file)
        self.model = IMP.Model()
        self.hier = IMP.rmf.create_hierarchies(self.rh, self.model)

    def load_frame(self, frame_id):
        self.IMP.rmf.load_frame(self.rh, self.RMF.FrameID(int(frame_id)))

    def get_molecule_names(self, chain_id):
        """Infer molecule names using the original chain/particle criteria."""
        IMP = self.IMP
        names = set()
        for state in self.hier[0].get_children():
            for prot in state.get_children():
                residues = IMP.atom.get_by_type(prot, IMP.atom.RESIDUE_TYPE)
                if not residues:
                    continue
                if IMP.atom.get_chain(residues[0]).get_id() != chain_id:
                    continue

                selection = IMP.atom.Selection(
                    prot, resolution=IMP.atom.ALL_RESOLUTIONS,
                )
                for particle in selection.get_selected_particles():
                    leaves = IMP.atom.get_leaves(particle)
                    if not leaves:
                        continue
                    parts = particle.get_name().split("-")
                    if len(parts) == 1:
                        try:
                            int(parts[0])
                        except ValueError:
                            if not IMP.atom.Residue.get_is_setup(leaves[0]):
                                continue
                    elif parts[1].endswith("_bead"):
                        try:
                            start = int(parts[0])
                            end = int(parts[1][:-5])
                        except ValueError:
                            continue
                        if end < start:
                            continue
                    else:
                        continue
                    names.add(prot.get_name())
                    break
        return sorted(names)


def collect_frame_records(reuse_cache=True):
    """Reuse cached frame identities or scan loadable frames.

    The geometric reference-mode comparisons are not needed for log odds.
    """
    if reuse_cache and REUSE_FRAME_CACHE and os.path.isfile(FRAME_CSV):
        with open(FRAME_CSV, newline="") as fh:
            records = [
                {"run_id": int(row["run_id"]), "frame_id": int(row["frame_id"])}
                for row in csv.DictReader(fh)
            ]
        print(f"Loaded {len(records)} frame identities from: {FRAME_CSV}")
        return records

    records = []
    for run_id in RUN_IDS:
        rmf_file = os.path.join(
            BASE_OUTPUT_DIR,
            RUN_FOLDER_TEMPLATE.format(run_id=run_id),
            RUN_RMF_RELATIVE_PATH,
        )
        if not os.path.isfile(rmf_file):
            print(f"WARNING: RMF missing; skipping run {run_id}: {rmf_file}")
            continue

        reader = RMFReader(rmf_file)
        for frame_id in FRAME_IDS:
            try:
                reader.load_frame(frame_id)
            except Exception as exc:
                print(f"WARNING: run {run_id}, frame {frame_id} could not be loaded: {exc}")
                continue
            records.append({"run_id": int(run_id), "frame_id": int(frame_id)})

    if not records:
        raise RuntimeError("No sampled frames were successfully loaded.")
    return records


# STAT2 score reading and global selection
def read_stat2_score_map(stat_file, score_field=TOTAL_SCORE_FIELD):
    """
    Read one IMP/PMI STAT2 file and return a mapping:

        rmf_frame_index -> score

    Only rmf_frame_index and the requested score field are extracted.
    """
    if not os.path.exists(stat_file):
        raise FileNotFoundError(f"STAT file not found: {stat_file}")

    with open(stat_file, "r") as fh:
        header_line = fh.readline().strip()

        if not header_line:
            raise RuntimeError(f"Empty STAT file: {stat_file}")

        full_header = ast.literal_eval(header_line)

        header = {
            key: value
            for key, value in full_header.items()
            if isinstance(key, int)
        }

        name_to_index = {
            name: index
            for index, name in header.items()
        }

        if "rmf_frame_index" not in name_to_index:
            raise KeyError(
                f"'rmf_frame_index' not found in STAT2 header: {stat_file}"
            )

        if score_field not in name_to_index:
            raise KeyError(
                f"{score_field!r} not found in STAT2 header: {stat_file}"
            )

        frame_idx_col = name_to_index["rmf_frame_index"]
        score_col = name_to_index[score_field]

        score_map = {}

        for line_number, line in enumerate(fh, start=2):
            line = line.strip()
            if not line:
                continue

            try:
                row = ast.literal_eval(line)
                frame_id = int(row[frame_idx_col])
                score = float(row[score_col])
            except Exception as exc:
                print(
                    f"WARNING: could not parse score at "
                    f"{stat_file}:{line_number}: {exc}"
                )
                continue

            score_map[frame_id] = score

    return score_map


def attach_total_scores(frame_records):
    """Match fresh STAT2 scores to the run/frame identities."""
    records_by_run = {}
    for rec in frame_records:
        records_by_run.setdefault(rec["run_id"], []).append(rec)

    n_matched = 0
    n_missing = 0

    for run_id, records in sorted(records_by_run.items()):
        run_folder = RUN_FOLDER_TEMPLATE.format(run_id=run_id)
        stat_file = os.path.join(
            BASE_OUTPUT_DIR,
            run_folder,
            RUN_STAT_RELATIVE_PATH,
        )

        print(f"Reading scores for run {run_id}: {stat_file}")

        if not os.path.exists(stat_file):
            print(f"WARNING: missing STAT file for run {run_id}")
            for rec in records:
                rec["total_score"] = np.nan
            n_missing += len(records)
            continue

        try:
            score_map = read_stat2_score_map(
                stat_file,
                score_field=TOTAL_SCORE_FIELD,
            )
        except Exception as exc:
            print(
                f"WARNING: could not read scores for run {run_id}: {exc}"
            )
            for rec in records:
                rec["total_score"] = np.nan
            n_missing += len(records)
            continue

        for rec in records:
            frame_id = rec["frame_id"]

            if frame_id in score_map:
                rec["total_score"] = float(score_map[frame_id])
                n_matched += 1
            else:
                rec["total_score"] = np.nan
                n_missing += 1

    print("\nScore matching")
    print("--------------")
    print(f"Matched frames: {n_matched}")
    print(f"Missing scores: {n_missing}")

    return frame_records


def select_global_best_models(
    frame_records,
    best_fraction=GLOBAL_BEST_FRACTION,
):
    """
    Select the globally best-scoring fraction of sampled production models.

    All finite-scored frames from all independent runs in the current DATATYPE
    are pooled. Lower Total_Score is better. A trapped/poor run is therefore
    not guaranteed to contribute any model.

    Parameters
    ----------
    frame_records : list of dict
        Run/frame records with an attached ``total_score`` field.

    best_fraction : float
        Fraction of globally pooled models to retain. For example 0.10 keeps
        the globally best 10%.

    Returns
    -------
    selected_records : list of dict
        Globally selected records, sorted from lowest to highest Total_Score.

    cutoff_score : float
        Worst (largest) Total_Score among retained models.
    """
    if not (0.0 < best_fraction <= 1.0):
        raise ValueError(
            "GLOBAL_BEST_FRACTION must satisfy 0 < fraction <= 1."
        )

    valid_records = [
        rec
        for rec in frame_records
        if np.isfinite(rec.get("total_score", np.nan))
    ]

    if not valid_records:
        raise RuntimeError(
            "No frame records contain finite Total_Score values."
        )

    scores = np.asarray(
        [rec["total_score"] for rec in valid_records],
        dtype=float,
    )

    n_total = len(valid_records)
    n_keep = max(
        1,
        int(np.ceil(best_fraction * n_total)),
    )

    order = np.argsort(scores)
    keep_indices = order[:n_keep]

    selected_records = [
        valid_records[i]
        for i in keep_indices
    ]

    cutoff_score = float(scores[order[n_keep - 1]])

    print(f"Available scored models: {n_total}")
    print(f"Keeping globally best: {100.0 * best_fraction:.1f}%")
    print(f"Models retained: {n_keep}")
    print(f"Total-score cutoff: {cutoff_score:.6f}")
    return selected_records, cutoff_score

def load_bbm_parameters(filename):
    """Load the actual BBM restraint parameters, not inferred defaults."""
    if not filename or not os.path.isfile(filename):
        raise FileNotFoundError(
            "Set BBM_PARAMETER_FILE to the exact *_params.pkl or "
            "*_params.json used for the sampling runs. The filename is "
            f"currently {filename!r}."
        )

    from IMP.bbm.restraints import GaussianVMFMixtureParameters

    if filename.lower().endswith(".json"):
        params = GaussianVMFMixtureParameters.from_json(filename)
    elif filename.lower().endswith((".pkl", ".pickle")):
        # Load only trusted parameter files from your own BBM workflow.
        params = GaussianVMFMixtureParameters.from_file(filename)
    else:
        raise ValueError("BBM_PARAMETER_FILE must be a .json or .pkl file.")

    params.validate()
    if len(params.weights) != 2:
        raise ValueError(
            "The log posterior odds plot requires exactly two "
            "mixture components."
        )
    if tuple(sorted(BBM_COMPONENT_ORDER)) != (0, 1):
        raise ValueError("BBM_COMPONENT_ORDER must be (0,1) or (1,0).")
    if BBM_ROTATIONAL_DENSITY not in ("antipodal", "single_vmf"):
        raise ValueError("Unknown BBM_ROTATIONAL_DENSITY.")
    print(f"BBM parameter file: {filename}")
    print(f"Rotational density: {BBM_ROTATIONAL_DENSITY}")
    print(f"Component indices (Mode 1, Mode 2): {BBM_COMPONENT_ORDER}")
    return params


def bbm_log_posterior_odds(q, t, weights, mu_q, mu_t, kappa, sigma,
                           rotational_density="antipodal"):
    """Calculate natural-log posterior odds of Mode 2 versus Mode 1.

    Shared Gaussian/vMF normalization constants cancel exactly. Compute
    directly from log component densities to avoid gamma saturation.
    q is a unit quaternion; t is translation in Angstrom.
    """
    q = np.asarray(q, dtype=float)
    t = np.asarray(t, dtype=float)
    weights = np.asarray(weights, dtype=float)
    mu_q = np.asarray(mu_q, dtype=float)
    mu_t = np.asarray(mu_t, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    kappa = float(kappa)

    if (q.ndim < 1 or t.ndim < 1 or q.shape[-1] != 4
            or t.shape[-1] != 3 or q.shape[:-1] != t.shape[:-1]
            or weights.shape != (2,) or mu_q.shape != (2, 4)
            or mu_t.shape != (2, 3) or sigma.shape != (3,)):
        raise ValueError("Unexpected pose or two-mode parameter shapes.")
    if not all(np.all(np.isfinite(x)) for x in
               (q, t, weights, mu_q, mu_t, sigma, kappa)):
        raise ValueError("Nonfinite pose or mixture parameters.")
    if (np.any(sigma <= 0) or kappa <= 0 or np.any(weights < 0)
            or not np.isclose(weights.sum(), 1.0)):
        raise ValueError("Invalid sigma, kappa or mixture weights.")
    if (not np.allclose(np.linalg.norm(q, axis=-1), 1.0, atol=1e-5)
            or not np.allclose(np.linalg.norm(mu_q, axis=-1), 1.0,
                               atol=1e-5)):
        raise ValueError("BBM poses and component means must use unit quaternions.")

    if rotational_density == "antipodal":
        # Eq. 6: log(cosh(z)) in stable form, invariant to q -> -q.
        z = kappa * (q @ mu_q.T)
        log_rotation = np.logaddexp(z, -z) - np.log(2.0)
        variance = sigma**2
    elif rotational_density == "single_vmf":
        # Reproduce the uploaded older C++ implementation's component
        # exponents, including its EPS in the Gaussian denominator.
        log_rotation = kappa * (q @ mu_q.T)
        variance = sigma**2 + 1.0e-9
    else:
        raise ValueError(f"Unknown rotational density: {rotational_density}")

    # Eq. 5: anisotropic Gaussian exponent; do not use d1/d2.
    delta_t = t[..., None, :] - mu_t
    log_translation = -0.5 * np.sum(delta_t**2 / variance, axis=-1)
    with np.errstate(divide="ignore"):
        log_terms = np.log(weights) + log_translation + log_rotation

    if not np.all(np.isfinite(np.max(log_terms, axis=-1))):
        raise ValueError("No finite positive-weight mixture component.")

    return log_terms[..., 1] - log_terms[..., 0]


def make_bbm_interface(reader, params):
    """
    Construct the SAME RigidInterface as the PMI restraint using its
    resolution-1 rigid members, sequence ordering, and reference points.
    No all-resolution bead expansion or geometric-distance approximation.
    """
    import IMP.atom
    import IMP.core
    import IMP.bbm
    from IMP.bbm.interface_cluster import (
        get_particles_from_spec, get_residue_sequence,
    )

    def selection_or_infer(spec, chain):
        if spec is not None:
            return spec
        names = reader.get_molecule_names(chain)
        if len(names) != 1:
            raise ValueError(
                f"Chain {chain} maps to {names}; explicitly set "
                "BBM_SELECTION1 and BBM_SELECTION2 to the original "
                "restraint's selection specifications."
            )
        return names[0]

    def item_fn(hier, item):
        if isinstance(item, str):
            return IMP.atom.Selection(
                hier, molecule=item, resolution=1,
            ).get_selected_particles()
        start, end, molecule = item[:3]
        copy_index = item[3] if len(item) == 4 else 0
        return IMP.atom.Selection(
            hier, molecule=molecule,
            residue_indexes=range(start, end + 1),
            copy_index=copy_index, resolution=1,
        ).get_selected_particles()

    def select(spec, chain, ref_seq, ref_coords):
        spec = selection_or_infer(spec, chain)
        raw = get_particles_from_spec(reader.hier[0], spec, item_fn)
        raw = [p for p in raw if IMP.core.RigidMember.get_is_setup(p)]
        if not raw:
            raise ValueError(f"No rigid resolution-1 particles for {spec!r}.")
        if ref_seq is None or get_residue_sequence(raw) != ref_seq:
            raise ValueError(
                f"Sequence mismatch for BBM selection {spec!r}; use "
                "the exact particle selection/order from parameterization."
            )
        if len(raw) != len(ref_coords):
            raise ValueError(
                f"BBM selection {spec!r}: {len(raw)} particles but "
                f"{len(ref_coords)} parameter reference coordinates."
            )
        # Same decorator convention as restraints.py.
        return [IMP.core.XYZR(p) for p in raw]

    ps0 = select(BBM_SELECTION1, MOVING_CHAIN, params.seq_0, params.ref_coords_0)
    ps1 = select(BBM_SELECTION2, FIXED_CHAIN, params.seq_1, params.ref_coords_1)

    iface = IMP.bbm.RigidInterface(reader.model, ps0, ps1)
    iface.set_reference(
        params.ref_coords_0, params.ref_coords_1,
        params.ref_indices_0, params.ref_indices_1,
    )
    return iface


def calculate_selected_log_odds(selected_records, params):
    """Calculate exact BBM log odds for only the globally selected RMF poses."""
    if not selected_records:
        raise ValueError("No globally selected models.")

    order = list(BBM_COMPONENT_ORDER)
    weights = np.asarray(params.weights, dtype=float)[order]
    mu_q = np.asarray([list(v) for v in params.mu_q], dtype=float)[order]
    mu_t = np.asarray([list(v) for v in params.mu_t], dtype=float)[order]
    kappa = float(params.kappa)
    sigma = np.asarray(params.sigma, dtype=float)

    by_run = {}
    for i, rec in enumerate(selected_records):
        by_run.setdefault(rec["run_id"], []).append((i, rec))

    output = np.empty(len(selected_records), dtype=float)
    for run_id, group in sorted(by_run.items()):
        rmf_file = os.path.join(
            BASE_OUTPUT_DIR,
            RUN_FOLDER_TEMPLATE.format(run_id=run_id),
            RUN_RMF_RELATIVE_PATH,
        )
        print(f"Log posterior odds: run {run_id}, {len(group)} selected frames")
        reader = RMFReader(rmf_file)
        group = sorted(group, key=lambda pair: pair[1]["frame_id"])
        reader.load_frame(group[0][1]["frame_id"])
        iface = make_bbm_interface(reader, params)

        for i, rec in group:
            reader.load_frame(rec["frame_id"])
            tr = iface.get_pose_transform()
            q = np.asarray(list(tr.get_rotation().get_quaternion()), dtype=float)
            t = np.asarray(list(tr.get_translation()), dtype=float)
            output[i] = bbm_log_posterior_odds(
                q, t, weights, mu_q, mu_t, kappa, sigma,
                rotational_density=BBM_ROTATIONAL_DENSITY,
            )

    return output


# Log-odds CSV cache

def write_log_odds_csv(filename, selected_records, log_odds):
    """Save the selected model identities, scores and exact log odds."""
    values = np.asarray(log_odds, dtype=float)
    if values.shape != (len(selected_records),) or not values.size:
        raise ValueError("Expected one log-odds value per selected model.")

    # Write a temporary file first so interrupted runs cannot leave
    # a partially written CSV that is mistaken for a complete cache.
    directory = os.path.dirname(filename) or "."
    os.makedirs(directory, exist_ok=True)
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", newline="", dir=directory, delete=False
        ) as fh:
            temp_name = fh.name
            writer = csv.writer(fh)
            writer.writerow(["run_id", "frame_id", "total_score", "log_posterior_odds"])
            for rec, value in zip(selected_records, values):
                writer.writerow([
                    rec["run_id"], rec["frame_id"],
                    float(rec["total_score"]), float(value),
                ])
        os.replace(temp_name, filename)
    finally:
        if temp_name is not None and os.path.exists(temp_name):
            os.unlink(temp_name)
    print(f"Wrote {len(values)} selected models: {filename}")


def read_log_odds_csv(filename):
    """Read exact log odds for plotting (also supports the original CSV)."""
    with open(filename, newline="") as fh:
        reader = csv.DictReader(fh)
        if "log_posterior_odds" not in (reader.fieldnames or []):
            raise ValueError(f"Missing log_posterior_odds column: {filename}")
        values = np.asarray(
            [float(row["log_posterior_odds"]) for row in reader], dtype=float
        )
    if not values.size:
        raise ValueError(f"No log posterior odds in: {filename}")
    print(f"Loaded {len(values)} cached log-odds values from: {filename}")
    return values


# Histogram


def plot_log_posterior_odds_histogram(
    values,
    output_file=OUTPUT_FILE,
):
    """
    Histogram of Lambda = ln(gamma_2/gamma_1), evaluated as
    log(w2*p(u|u2)) - log(w1*p(u|u1)), without taking the
    ratio of normalized (possibly saturated) responsibilities.
    Negative = Mode 1, positive = Mode 2, zero = equal odds.
    The full finite observed range is included with symmetric limits.
    """
    values = np.asarray(values, dtype=float)
    if not values.size:
        raise ValueError("No log posterior odds values.")
    if not np.all(np.isfinite(values)):
        # An exactly zero mixture weight produces genuine infinite odds.
        # Do not silently drop such models or invent finite values.
        print(
            "WARNING: Log posterior odds histogram not generated: "
            f"{np.sum(~np.isfinite(values))} log odds values are nonfinite. "
            "Both mixture weights must be positive and component logs "
            "finite for this histogram."
        )
        return False

    n1 = int(np.sum(values < 0.0))
    n2 = int(np.sum(values > 0.0))
    n_tie = int(np.sum(values == 0.0))

    absmax = max(float(np.max(np.abs(values))), 1.0)
    n_bins = int(N_LOG_POSTERIOR_ODDS_BINS)
    if n_bins <= 0:
        raise ValueError("N_LOG_POSTERIOR_ODDS_BINS must be positive.")
    n_bins += (n_bins % 2 == 0)
    bins = np.linspace(-absmax, absmax, n_bins + 1)

    fig, ax = plt.subplots(figsize=(6.0, 6.0))
    counts, _, _ = ax.hist(
        values, bins=bins, edgecolor="black",
        linewidth=0.5, alpha=0.85,
    )
    if int(counts.sum()) != len(values):
        plt.close(fig)
        raise RuntimeError("Log-odds histogram did not include every model.")

    ax.axvline(0.0, linestyle="--", linewidth=2.0, color="0.25",
               label="Equal posterior odds")
    ax.set_xlim(-absmax, absmax)
    ax.set_ylim(0.0, max(1.0, 1.35 * counts.max()))
    ax.set_xlabel(r"Log posterior odds, $\Lambda=\ln(\gamma_2/\gamma_1)$",
                  fontsize=19)
    ax.set_ylabel("Number of sampled models")
    ax.text(0.02, 0.97, "Mode 1-preferred", transform=ax.transAxes,
            ha="left", va="top", fontsize=14)
    ax.text(0.98, 0.97, "Mode 2-preferred", transform=ax.transAxes,
            ha="right", va="top", fontsize=14)
    ax.text(0.02, 0.91, f"{n1:,} models", transform=ax.transAxes,
            ha="left", va="top", fontsize=14)
    ax.text(0.98, 0.91, f"{n2:,} models", transform=ax.transAxes,
            ha="right", va="top", fontsize=14)
    if n_tie:
        ax.text(0.5, 0.84, f"Ties: {n_tie:,}", transform=ax.transAxes,
                ha="center", va="top", fontsize=13,
                bbox=dict(facecolor=ax.get_facecolor(), edgecolor="none",
                          pad=2.0))
    ax.grid(axis="y", alpha=0.15)
    fig.tight_layout()
    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
    fig.savefig(output_file, dpi=300, bbox_inches="tight")
    print(f"Wrote: {output_file}")
    plt.close(fig)

    print("\nLog posterior odds summary")
    print("--------------------------------")
    print(f"Number of selected models: {len(values)}")
    print(f"Mode 1-preferred: {n1}; Mode 2-preferred: {n2}; Ties: {n_tie}")
    print(f"Minimum: {values.min():.6f}")
    print(f"Median:  {np.median(values):.6f}")
    print(f"Maximum: {values.max():.6f}")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--plot-only", action="store_true", help="Use the archived manuscript log odds.")
    modes.add_argument("--recompute", action="store_true", help="Recompute log odds from local sampling runs.")
    args = parser.parse_args()

    if args.plot_only:
        archived_csv = DATA_DIR / "panels" / (DATATYPE + "-images") / os.path.basename(LOG_ODDS_CSV)
        log_odds = read_log_odds_csv(archived_csv)
    elif not args.recompute and REUSE_LOG_ODDS_CACHE and os.path.isfile(LOG_ODDS_CSV):
        # Skip all RMF, STAT2, parameter loading and score selection.
        log_odds = read_log_odds_csv(LOG_ODDS_CSV)
    else:
        params = load_bbm_parameters(BBM_PARAMETER_FILE)
        frame_records = collect_frame_records(reuse_cache=not args.recompute)
        frame_records = attach_total_scores(frame_records)
        selected_records, _ = select_global_best_models(
            frame_records, best_fraction=GLOBAL_BEST_FRACTION,
        )
        log_odds = calculate_selected_log_odds(selected_records, params)
        write_log_odds_csv(LOG_ODDS_CSV, selected_records, log_odds)

    plot_log_posterior_odds_histogram(log_odds)


if __name__ == "__main__":
    main()
