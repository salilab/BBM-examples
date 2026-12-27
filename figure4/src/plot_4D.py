#!/usr/bin/env python3
"""Plot Chain-A RMSD versus relative BBM score for the two native modes.

Run from the figure4 directory. Each mode is analyzed against its own
pre-shuffle reference. RMSDs are calculated without superposition, using
one coordinate per residue (multi-residue beads are expanded accordingly).
The CSV files store raw scores and RMSDs and can be reused without IMP/RMF.
"""

import argparse
import ast
import csv
import os
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# Analysis settings
from example_paths import DATA_DIR, OUTPUT_DIR


BASE_OUTPUT_DIR = OUTPUT_DIR
PLOT_OUTPUT_DIR = OUTPUT_DIR / "panel-4D"
OUTPUT_PREFIX = "rmsd_vs_score_k100_s1"

# (Plot label, sampled run directory, native reference directory)
MODES = (
    ("Model0", "REX1_k100.0_s1.0-MODE0-Reference",
     "REX1_k100.0_s1.0-MODE0-REference"),
    ("Model1", "REX1_k100.0_s1.0-MODE1-Reference",
     "REX1_k100.0_s1.0-MODE1-REference"),
)

CHAIN_ID = "A"
REFERENCE_FRAME = 0
FIRST_FRAME = 12000
LAST_FRAME = 20000  # Exclusive
FRAME_STEP = 2
RMSD_BATCH_SIZE = 250

SCORE_FIELD = None  # Auto-detect the BBM score; set exact name if ambiguous.
RMF_FRAME_FIELD = "rmf_frame_index"
REUSE_CSV_CACHE = False  # Set True to replot unchanged data from existing CSVs.

# Plot settings
RMSD_CUTOFF = 500  # Å
NORMALIZE_MINIMUM = True  # Subtract the minimum of native and plotted scores.
XLIM = (-0.5, 7.5)  # Automatic limits; e.g. (-1, 8) for a manuscript zoom.
YLIM = (-0.5, 8)
SAVE_SVG = True


def read_coordinates(rmf_file, frame_ids):
    """Extract a fresh residue-to-coordinate mapping for each RMF frame."""
    import IMP
    import IMP.atom
    import IMP.core
    import IMP.rmf
    import RMF

    rh = RMF.open_rmf_file_read_only(str(rmf_file))
    model = IMP.Model()
    hier = IMP.rmf.create_hierarchies(rh, model)

    for frame_id in frame_ids:
        try:
            IMP.rmf.load_frame(rh, RMF.FrameID(frame_id))
        except Exception as exc:
            print(f"WARNING: cannot load frame {frame_id} from {rmf_file}: {exc}")
            continue

        atoms = {}
        for state in hier[0].get_children():
            for prot in state.get_children():
                residues = IMP.atom.get_by_type(prot, IMP.atom.RESIDUE_TYPE)
                chain_id = IMP.atom.get_chain(residues[0]).get_id()
                if chain_id != CHAIN_ID:
                    continue

                # Preserve the original selection and per-residue weighting.
                selection = IMP.atom.Selection(
                    prot, resolution=IMP.atom.ALL_RESOLUTIONS
                )
                for particle in selection.get_selected_particles():
                    leaf = IMP.atom.get_leaves(particle)[0]
                    coord = IMP.core.XYZR(leaf).get_coordinates()
                    xyz = (coord[0], coord[1], coord[2])
                    parts = particle.get_name().split("-")

                    if len(parts) == 1:
                        assert IMP.atom.Residue.get_is_setup(leaf)
                        residue_ids = [int(parts[0])]
                    elif parts[1].endswith("_bead"):
                        assert IMP.atom.Fragment.get_is_setup(leaf)
                        start = int(parts[0])
                        end = int(parts[1][:-5])
                        residue_ids = range(start, end + 1)
                    else:
                        continue

                    for residue_id in residue_ids:
                        atoms[(prot.get_name(), residue_id)] = xyz

        yield frame_id, atoms


def calculate_rmsds(reference_rmf, sampled_rmf, frame_ids):
    """Compute raw-coordinate RMSD with matching residue identities."""
    reference = dict(read_coordinates(reference_rmf, [REFERENCE_FRAME]))
    ref_atoms = reference.get(REFERENCE_FRAME, {})
    if not ref_atoms:
        raise ValueError(f"No Chain-{CHAIN_ID} coordinates in {reference_rmf}.")

    ref_keys = list(ref_atoms)
    ref_coords = np.asarray(list(ref_atoms.values()), dtype=float)
    rmsds = {}
    print(f"Reference: {reference_rmf} (frame {REFERENCE_FRAME})")
    print(f"Reference residues in Chain {CHAIN_ID}: {len(ref_keys)}")
    print(f"Sampled trajectory: {sampled_rmf}")

    # Re-create the hierarchy in batches as in the verified working script.
    # No IMP particle decorators or coordinate objects are reused across frames.
    for start in range(0, len(frame_ids), RMSD_BATCH_SIZE):
        batch = frame_ids[start:start + RMSD_BATCH_SIZE]
        # Read each batch before calculating RMSDs, matching the legacy traversal.
        sampled = dict(read_coordinates(sampled_rmf, batch))
        for frame_id, atoms in sampled.items():
            if not atoms:
                print(f"WARNING: no Chain-{CHAIN_ID} coordinates at frame {frame_id}")
                continue
            if atoms.keys() != ref_atoms.keys():
                raise ValueError(
                    f"Sampled and reference residue identities differ at frame {frame_id}."
                )

            coords = np.asarray([atoms[key] for key in ref_keys], dtype=float)
            diff = ref_coords - coords
            rmsds[frame_id] = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))

        print(f"Processed {min(start + len(batch), len(frame_ids))}/{len(frame_ids)} frames")

    return rmsds


def read_stat_scores(filename):
    """Read the BBM score and RMF frame index by STAT2 header field names."""
    scores = {}
    with open(filename) as fh:
        header = ast.literal_eval(fh.readline())
        fields = {
            value: key for key, value in header.items()
            if isinstance(key, int) and isinstance(value, str)
        }
        field = SCORE_FIELD
        if field is None:
            candidates = [name for name in fields
                          if name.startswith("GaussianVMFMixturePairScore")]
            if len(candidates) != 1:
                raise ValueError(f"Expected one BBM score in {filename}; found "
                                 f"{candidates}. Set SCORE_FIELD explicitly.")
            field = candidates[0]

        if field not in fields or RMF_FRAME_FIELD not in fields:
            raise ValueError(f"Missing {field!r} or {RMF_FRAME_FIELD!r} in {filename}.")

        score_key = fields[field]
        frame_key = fields[RMF_FRAME_FIELD]
        print(f"STAT2 score key {score_key}: {field}")
        print(f"STAT2 frame key {frame_key}: {RMF_FRAME_FIELD}")

        for line in fh:
            if not line.strip():
                continue
            row = ast.literal_eval(line)
            if score_key in row and frame_key in row:
                frame_id = int(row[frame_key])
                score = float(row[score_key])
                if frame_id >= 0 and np.isfinite(score):
                    scores[frame_id] = score

    if not scores:
        raise ValueError(f"No valid scored frames in {filename}.")
    return scores, field


def read_reference_score(filename, score_field):
    """Read the pre-shuffle native score, checking its label when possible."""
    with open(filename) as fh:
        label, _, value = fh.readline().partition(":")
    label = label.strip()
    score = float(value)
    if not np.isfinite(score):
        raise ValueError(f"Nonfinite reference score in {filename}.")

    if label != score_field:
        if label == "Total_Score" or label.startswith(
            ("GaussianVMFMixturePairScore", "ExcludedVolume")
        ):
            raise ValueError(f"Reference score {label!r} does not match {score_field!r}.")
        print(f"Verify that reference score {label!r} corresponds to {score_field!r}.")

    print(f"Reference score [{label}]: {score:.8g}")
    return score


def write_cache(filename, reference_score, rmsds, scores):
    """Save raw data in the existing CSV format, replacing only on success."""
    if not rmsds:
        raise ValueError("No sampled RMSDs to save.")
    filename.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", newline="", dir=filename.parent, delete=False
        ) as fh:
            temp_path = Path(fh.name)
            writer = csv.writer(fh)
            writer.writerow(["kind", "frame_id", "rmsd", "score"])
            writer.writerow(["reference", REFERENCE_FRAME, 0.0, reference_score])
            for frame in sorted(rmsds):
                writer.writerow(["sample", frame, rmsds[frame], scores[frame]])
        os.replace(temp_path, filename)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    print(f"Saved {len(rmsds)} sampled models: {filename}")


def read_cache(filename):
    reference_scores = []
    rmsds, scores = {}, {}
    with open(filename, newline="") as fh:
        for row in csv.DictReader(fh):
            if row["kind"] == "reference":
                reference_scores.append(float(row["score"]))
            elif row["kind"] == "sample":
                frame = int(row["frame_id"])
                rmsds[frame] = float(row["rmsd"])
                scores[frame] = float(row["score"])
            else:
                raise ValueError(f"Unknown row kind in {filename}: {row['kind']}")
    if len(reference_scores) != 1 or not rmsds:
        raise ValueError(f"Expected one reference and sampled models in {filename}.")
    print(f"Loaded {len(rmsds)} sampled models: {filename}")
    return reference_scores[0], rmsds, scores


def plot_rmsd_scores(reference_score, frame_rmsds, frame_scores, output_file):
    """Plot sampled models in blue and the native reference in red."""
    frames = sorted(frame_rmsds.keys() & frame_scores.keys())
    rmsds = np.asarray([frame_rmsds[f] for f in frames], dtype=float)
    scores = np.asarray([frame_scores[f] for f in frames], dtype=float)
    if not np.isfinite(reference_score):
        raise ValueError("The reference score is nonfinite.")

    valid = (np.isfinite(rmsds) & np.isfinite(scores)
             & (rmsds >= 0) & (rmsds <= RMSD_CUTOFF))
    rmsds, scores = rmsds[valid], scores[valid]
    if not len(rmsds):
        raise ValueError("No valid sampled models passed the RMSD cutoff.")
    if not np.all(valid):
        print(f"Excluded {np.count_nonzero(~valid)} invalid or high-RMSD models.")

    if NORMALIZE_MINIMUM:
        minimum = min(float(scores.min()), reference_score)
        scores = scores - minimum
        reference_score -= minimum

    print(f"Plotted models: {len(rmsds)}; RMSD range: "
          f"{rmsds.min():.3f}–{rmsds.max():.3f} Å")

    plt.rcParams.update({
        "font.size": 24,
        "axes.titlesize": 24,
        "axes.labelsize": 24,
        "xtick.labelsize": 24,
        "ytick.labelsize": 24,
    })
    fig, ax = plt.subplots(figsize=(6, 8))
    ax.scatter(rmsds, scores, s=10, alpha=0.5)
    if np.all((rmsds == 0.0) & (scores == reference_score)):
        ax.scatter(0.0, reference_score, facecolors="none", edgecolors="red", s=50)
    else:
        ax.scatter(0.0, reference_score, color="red", s=20)
    ax.set(xlabel="RMSD", ylabel="Δ Score" if NORMALIZE_MINIMUM else "Score",
           title="RMSD vs Δ Score" if NORMALIZE_MINIMUM else "RMSD vs Score")

    if XLIM is not None:
        ax.set_xlim(XLIM)
    if YLIM is not None:
        ax.set_ylim(YLIM)
    xmin, xmax = sorted(ax.get_xlim())
    ymin, ymax = sorted(ax.get_ylim())
    visible = ((rmsds >= xmin) & (rmsds <= xmax)
               & (scores >= ymin) & (scores <= ymax))
    if not np.any(visible):
        plt.close(fig)
        raise ValueError("All sampled models are outside the plot limits. "
                         "Set XLIM and YLIM to None.")
    if not np.all(visible):
        print(f"WARNING: {np.count_nonzero(~visible)} models outside plot limits.")

    fig.tight_layout()
    output_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_file, dpi=300)
    if SAVE_SVG:
        fig.savefig(output_file.with_suffix(".svg"), dpi=300)
    plt.close(fig)
    print(f"Saved: {output_file}")


def analyze_mode(label, sampled_folder, reference_folder, plot_only=False):
    print(f"\nAnalyzing {label}")
    stem = PLOT_OUTPUT_DIR / f"{OUTPUT_PREFIX}-{label}"
    csv_file = stem.with_suffix(".csv")

    if plot_only:
        archived_csv = DATA_DIR / "panels" / PLOT_OUTPUT_DIR.name / csv_file.name
        reference_score, rmsds, scores = read_cache(archived_csv)
    elif REUSE_CSV_CACHE and csv_file.is_file():
        reference_score, rmsds, scores = read_cache(csv_file)
    else:
        sampled_dir = BASE_OUTPUT_DIR / sampled_folder
        reference_dir = BASE_OUTPUT_DIR / reference_folder
        # The original paths differ only in capitalization; use the matching
        # run directory if the alternate spelling is absent (e.g. on Linux).
        if (not reference_dir.is_dir()
                and reference_folder.casefold() == sampled_folder.casefold()):
            reference_dir = sampled_dir

        scores, score_field = read_stat_scores(sampled_dir / "stat.0.out")
        reference_score = read_reference_score(
            reference_dir / "pre_shuffle_score.out", score_field
        )
        frames = [f for f in range(FIRST_FRAME, LAST_FRAME, FRAME_STEP) if f in scores]
        if not frames:
            raise ValueError(f"No scored frames in the requested range for {label}; "
                             f"available frames: {min(scores)}–{max(scores)}.")

        rmsds = calculate_rmsds(reference_dir / "pre_shuffle.rmf3",
                               sampled_dir / "rmfs" / "0.rmf3", frames)
        if len(rmsds) != len(frames):
            print(f"WARNING: {len(frames) - len(rmsds)} scored frames lack RMSDs.")
        write_cache(csv_file, reference_score, rmsds, scores)

    plot_rmsd_scores(reference_score, rmsds, scores, stem.with_suffix(".png"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true",
                        help="Use the archived manuscript RMSD and score tables.")
    args = parser.parse_args()
    for mode in MODES:
        analyze_mode(*mode, plot_only=args.plot_only)


if __name__ == "__main__":
    main()
