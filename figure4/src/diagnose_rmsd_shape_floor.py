#!/usr/bin/env python
"""Check reference coordinate frames before changing RMSD definitions.

For a few frames from each sampling run, compare the original raw Chain-A
RMSD with Chain-A RMSD after fitting sampled Chain B onto reference Chain B.
Compare against BOTH pre-shuffle structures to detect binding-mode changes.
This version also measures best-fit Chain-A RMSD (A_fitA), the minimum
geometrically attainable RMSD under a rigid transformation of that chain.
Read the reference scores from pre_shuffle_score.out; read sampled scores
from stat.0.out. This diagnostic does not modify sampling files or caches.
"""
import ast
import csv
from pathlib import Path

import numpy as np

from example_paths import OUTPUT_DIR


BASE_OUTPUT_DIR = OUTPUT_DIR
MODES = (
    ("Model0", "REX1_k100.0_s1.0-MODE0-Reference",
     "REX1_k100.0_s1.0-MODE0-REference"),
    ("Model1", "REX1_k100.0_s1.0-MODE1-Reference",
     "REX1_k100.0_s1.0-MODE1-REference"),
)
MOVING_CHAIN = "A"
ANCHOR_CHAIN = "B"
REFERENCE_FRAME = 0       # Frame in pre_shuffle.rmf3, NOT sampled RMF.
FIRST_FRAME = 12000
LAST_FRAME = 20000
FRAME_STEP = 2
PLOT_CACHE_DIR = BASE_OUTPUT_DIR / "panel-4D"
PLOT_CACHE_PREFIX = "rmsd_vs_score_k100_s1_crossref"
SCORE_FIELD = None       # Auto-detect a unique GaussianVMFMixturePairScore.
RMF_FRAME_FIELD = "rmf_frame_index"

class ChainRMFReader:
    """Load one RMF and cache residue-to-coordinate decorators."""

    def __init__(self, filename, chain_id):
        import IMP
        import IMP.atom
        import IMP.core
        import IMP.pmi
        import IMP.rmf
        import RMF

        self.IMP = IMP
        self.RMF = RMF
        self.filename = filename
        self.chain_id = chain_id
        self.rh = RMF.open_rmf_file_read_only(str(filename))
        self.model = IMP.Model()
        self.hier = IMP.rmf.create_hierarchies(self.rh, self.model)
        self.particles = None

    def load_frame(self, frame_id):
        self.IMP.rmf.load_frame(self.rh, self.RMF.FrameID(int(frame_id)))

    def _cache_particles(self):
        """Match the original ALL_RESOLUTIONS residue-weighting convention."""
        IMP = self.IMP
        particles = {}
        for state in self.hier[0].get_children():
            for prot in state.get_children():
                residues = IMP.atom.get_by_type(prot, IMP.atom.RESIDUE_TYPE)
                if not residues:
                    continue
                if IMP.atom.get_chain(residues[0]).get_id() != self.chain_id:
                    continue

                name = prot.get_name()
                selected = IMP.atom.Selection(
                    prot, resolution=IMP.atom.ALL_RESOLUTIONS,
                ).get_selected_particles()
                for particle in selected:
                    leaf = IMP.atom.get_leaves(particle)[0]
                    xyzr = IMP.core.XYZR(leaf)
                    parts = particle.get_name().split("-")

                    if len(parts) == 1:
                        if not IMP.atom.Residue.get_is_setup(leaf):
                            raise ValueError("Expected a residue particle.")
                        residues = (int(parts[0]),)
                    elif parts[1].endswith("_bead"):
                        if not IMP.atom.Fragment.get_is_setup(leaf):
                            raise ValueError("Expected a fragment particle.")
                        start = int(parts[0])
                        end = int(parts[1][:-5])
                        residues = range(start, end + 1)
                    else:
                        continue

                    for residue_index in residues:
                        particles[(name, residue_index)] = xyzr

        if not particles:
            raise ValueError(
                f"No usable residues for chain {self.chain_id} in {self.filename}"
            )
        self.particles = particles

    def get_coordinates(self, keys=None):
        if self.particles is None:
            self._cache_particles()
        if keys is None:
            keys = list(self.particles)
        elif set(keys) != set(self.particles):
            raise ValueError(
                f"Chain {self.chain_id} residue identities do not match "
                f"the reference in {self.filename}."
            )
        coords = np.asarray([
            list(self.particles[key].get_coordinates()) for key in keys
        ], dtype=float)
        return keys, coords


def calculate_rmsd(reference_coords, target_coords):
    """Raw coordinate RMSD, with no alignment/superposition."""
    if reference_coords.shape != target_coords.shape:
        raise ValueError("Reference and target coordinate shapes differ.")
    difference = reference_coords - target_coords
    return float(np.sqrt(np.mean(np.sum(difference * difference, axis=1))))


def read_stat_scores(filename):
    """Resolve the BBM score and RMF frame index by STAT2 header names."""
    scores = {}
    skipped = 0
    with open(filename) as fh:
        header = ast.literal_eval(fh.readline())
        name_to_key = {
            value: key for key, value in header.items()
            if isinstance(key, int) and isinstance(value, str)
        }
        field = SCORE_FIELD
        if field is None:
            candidates = [
                name for name in name_to_key
                if name.startswith("GaussianVMFMixturePairScore")
            ]
            if len(candidates) != 1:
                raise ValueError(
                    f"Expected exactly one BBM score in {filename}; "
                    f"found {candidates}. Set SCORE_FIELD to the desired "
                    f"field. Available fields: {list(name_to_key)}"
                )
            field = candidates[0]

        if field not in name_to_key or RMF_FRAME_FIELD not in name_to_key:
            raise ValueError(
                f"Missing {field!r} or {RMF_FRAME_FIELD!r} in {filename}. "
                f"Available fields: {list(name_to_key)}"
            )
        score_key = name_to_key[field]
        frame_key = name_to_key[RMF_FRAME_FIELD]
        print(f"STAT2 score key {score_key}: {field}")
        print(f"STAT2 frame key {frame_key}: {RMF_FRAME_FIELD}")

        for line in fh:
            if not line.strip():
                continue
            data = ast.literal_eval(line)
            if score_key in data and frame_key in data:
                frame_id = int(data[frame_key])
                score = float(data[score_key])
                if frame_id < 0 or not np.isfinite(score):
                    skipped += 1
                    continue
                scores[frame_id] = score

    if not scores:
        raise ValueError(f"No nonnegative RMF frame indices with finite scores in {filename}.")
    print(f"Available scored frames: {len(scores)}; range {min(scores)}–{max(scores)}")
    if skipped:
        print(f"Skipped {skipped} negative-frame/nonfinite-score rows.")
    return scores, field


def read_reference_score(filename, score_field):
    """Read the native score; check the label where it identifies a field."""
    with open(filename) as fh:
        line = fh.readline()
    label, _, value = line.partition(":")
    score = float(value)
    if not np.isfinite(score):
        raise ValueError(f"Nonfinite reference score in {filename}.")
    label = label.strip()
    print(f"Reference score [{label}]: {score:.8g}")
    if (
        label == "Total_Score"
        or label.startswith("GaussianVMFMixturePairScore")
        or label.startswith("ExcludedVolume")
    ) and label != score_field:
        raise ValueError(
            f"Reference score field {label!r} differs from selected "
            f"trajectory score field {score_field!r}; use matching scores."
        )
    if label != score_field:
        print(
            f"Verify that {filename.name} contains the same score "
            f"({score_field}) as the sampled trajectory."
        )
    return score


def best_fit_rmsd(reference, sampled):
    """Minimum proper-rotation RMSD between corresponding residues."""
    if reference.shape != sampled.shape:
        raise ValueError("Coordinate shapes differ.")
    src = sampled - sampled.mean(axis=0)
    dst = reference - reference.mean(axis=0)
    u, _, vt = np.linalg.svd(src.T @ dst)
    correction = np.eye(3)
    correction[-1, -1] = -1.0 if np.linalg.det(u @ vt) < 0 else 1.0
    return calculate_rmsd(dst, src @ u @ correction @ vt)


def reorder_reference(coords, keys, target_keys):
    """Match exactly the same molecule/residue identities before fitting."""
    index = {key: i for i, key in enumerate(keys)}
    if set(index) != set(target_keys):
        raise ValueError("Native structures use different residue identities.")
    return coords[[index[key] for key in target_keys]]


def check_native_shape_difference(references):
    for i, ref1 in enumerate(references):
        label1, keys_a1, a1, keys_b1, b1 = ref1
        for label2, keys_a2, a2, keys_b2, b2 in references[i+1:]:
            a2 = reorder_reference(a2, keys_a2, keys_a1)
            b2 = reorder_reference(b2, keys_b2, keys_b1)
            print(f"\nNative {label1} versus native {label2}:")
            print(f"  Best-fit Chain-A RMSD (shape difference): {best_fit_rmsd(a1, a2):.6f} Å")
            print(f"  Best-fit Chain-B RMSD (shape difference): {best_fit_rmsd(b1, b2):.6f} Å")
            print("  Best-fit A RMSD is the rigid-body lower bound, not a docking RMSD.")


def nearest_cached_frame(sampled_folder, available):
    """Optionally test the smallest-RMSD frame from the corrected CSVs."""
    allowed = set(available)
    candidates = []
    for label, _, _ in MODES:
        filename = PLOT_CACHE_DIR / f"{PLOT_CACHE_PREFIX}-{label}.csv"
        if not filename.is_file():
            continue
        with open(filename, newline="") as fh:
            for row in csv.DictReader(fh):
                if (row.get("kind") != "sample"
                        or row.get("sampled_folder") != sampled_folder):
                    continue
                frame_id = int(row["frame_id"])
                rmsd = float(row["rmsd"])
                if frame_id in allowed and np.isfinite(rmsd):
                    candidates.append((rmsd, frame_id, filename))
    if not candidates:
        return None
    rmsd, frame_id, filename = min(candidates)
    print(f"Smallest cached RMSD: {rmsd:.6f} Å at frame {frame_id} ({filename.name})")
    return frame_id


def chain_b_alignment(reference_a, reference_b, sampled_a, sampled_b):
    """Fit B to reference B; apply the same proper transformation to A."""
    source_center = sampled_b.mean(axis=0)
    target_center = reference_b.mean(axis=0)
    source = sampled_b - source_center
    target = reference_b - target_center
    if min(np.linalg.matrix_rank(source), np.linalg.matrix_rank(target)) < 2:
        raise ValueError("Anchor-chain coordinates are insufficient for a 3D rigid fit.")
    u, _, vt = np.linalg.svd(source.T @ target)
    correction = np.eye(3)
    correction[-1, -1] = -1.0 if np.linalg.det(u @ vt) < 0 else 1.0
    rotation = u @ correction @ vt
    aligned_a = (sampled_a - source_center) @ rotation + target_center
    aligned_b = source @ rotation + target_center
    return (
        calculate_rmsd(reference_a, sampled_a),
        calculate_rmsd(reference_b, sampled_b),
        calculate_rmsd(reference_a, aligned_a),
        calculate_rmsd(reference_b, aligned_b),
    )


def read_reference(label, folder):
    rmf = BASE_OUTPUT_DIR / folder / "pre_shuffle.rmf3"
    print(f"Reference {label}: {rmf.resolve()} (frame {REFERENCE_FRAME})")
    ref_a = ChainRMFReader(rmf, MOVING_CHAIN)
    ref_b = ChainRMFReader(rmf, ANCHOR_CHAIN)
    ref_a.load_frame(REFERENCE_FRAME)
    ref_b.load_frame(REFERENCE_FRAME)
    keys_a, coords_a = ref_a.get_coordinates()
    keys_b, coords_b = ref_b.get_coordinates()
    print(f"  Residues: A={len(keys_a)}, B={len(keys_b)}")
    print(f"  B centroid: {coords_b.mean(axis=0)}")
    return label, keys_a, coords_a, keys_b, coords_b


def main():
    references = [read_reference(label, folder) for label, _, folder in MODES]
    check_native_shape_difference(references)
    print("\nRMSD columns (all in Å):")
    print("A_raw/B_raw = without fitting; A_fitB/B_fitB = after fitting B only.")
    print("A_fitA = best-fit Chain-A RMSD (intrinsic shape difference).")
    for label, sampled_folder, reference_folder in MODES:
        sampled_dir = BASE_OUTPUT_DIR / sampled_folder
        scores, field = read_stat_scores(sampled_dir / "stat.0.out")
        reference_score = read_reference_score(
            BASE_OUTPUT_DIR / reference_folder / "pre_shuffle_score.out", field
        )
        available = [f for f in range(FIRST_FRAME, LAST_FRAME, FRAME_STEP) if f in scores]
        if not available:
            raise ValueError(
                f"No scored frames in requested range for {label}; "
                f"available IDs span {min(scores)}–{max(scores)}."
            )
        # Frame 0 checks the actual randomized starting structure. Also
        # examine the first, middle and last selected production frames.
        frames = {0, available[0], available[len(available)//2], available[-1],
                  min(available, key=scores.get)}
        closest = nearest_cached_frame(sampled_folder, available)
        if closest is not None:
            frames.add(closest)
        frames = sorted(frames)
        rmf = sampled_dir / "rmfs" / "0.rmf3"
        sampled_a = ChainRMFReader(rmf, MOVING_CHAIN)
        sampled_b = ChainRMFReader(rmf, ANCHOR_CHAIN)
        print(f"\nSampled run {label}: {rmf.resolve()}")
        print(f"  Reference BBM score: {reference_score:.6g}")
        print(f"{'Frame':>7} {'Ref':>9} {'BBM score':>12} {'A_raw':>10} "
              f"{'B_raw':>10} {'A_fitB':>10} {'B_fitB':>10} {'A_fitA':>10}")
        for frame in frames:
            try:
                sampled_a.load_frame(frame)
                sampled_b.load_frame(frame)
            except Exception as exc:
                print(f"Skipping frame {frame}: {exc}")
                continue
            score_text = f"{scores[frame]:.6f}" if frame in scores else "N/A"
            for ref_label, keys_a, ref_a, keys_b, ref_b in references:
                _, xyz_a = sampled_a.get_coordinates(keys_a)
                _, xyz_b = sampled_b.get_coordinates(keys_b)
                a_raw, b_raw, a_fit, b_fit = chain_b_alignment(
                    ref_a, ref_b, xyz_a, xyz_b
                )
                a_fit_a = best_fit_rmsd(ref_a, xyz_a)
                print(f"{frame:7d} {ref_label:>9} {score_text:>12} "
                      f"{a_raw:10.3f} {b_raw:10.3f} {a_fit:10.3f} {b_fit:10.3f} "
                      f"{a_fit_a:10.3f}")


if __name__ == "__main__":
    main()
