#!/usr/bin/env python

"""
Replot the BBM curved-path landscape so the interior domain looks like the
score-driven mirrored contour.

Why this script exists
----------------------
The original PlotCurvedModePathsRadialWells.py uses:
    1) minimum score per bin
    2) Gaussian soft-min smoothing
    3) local endpoint well preservation

The mirrored score-driven figure instead uses:
    1) minimum score per occupied bin
    2) endpoint-centered local reflection
    3) RBF interpolation over the real + reflected bins
    4) endpoint anchoring

Those are different visualization models, so the interior appearance will
not match unless the well-preserving plot also uses the mirrored-RBF stage.

This script keeps the BBM interior domain (x in [0, 80], y in [0, 180]),
supports direct or mirrored score-driven interpolation, and can isolate either
endpoint well with --only-mode mode0 / mode1.
Thus the image inside the original domain is designed to resemble
BBM_score_driven_double_well_contour.png much more closely.

Optional trajectory RMSD panels
-------------------------------
Use --plot-type rmsd or --plot-type both to plot Chain-B RMSDs from each
REX1 simulation run. The curved-path score CSV is NOT used for these RMSDs.
The native reference is the run's pre_shuffle.rmf3 (frame 0) and the
reference score is its pre_shuffle_score.out. Existing RMSD CSV caches
are reused; IMP/RMF are imported only for uncached frames.

To reproduce the three manuscript parameter combinations with one command:
    python src/PlotCurvedModePathsRadialWells_ParameterSweep.py \
        --manuscript-panels --plot-type both \
        --records-csv bbm_score_qt_records_parameter_sweep.csv \
        --output-dir BBM_single_well

Without --manuscript-panels, the original landscape CLI remains unchanged.

Landscape outputs
-----------------
    BBM_curved_paths_bbm_well_preserving_rbf_matched.png/.svg
    BBM_curved_paths_bbm_raw_minimum.png/.svg
    BBM_curved_paths_bbm_sampling_counts.png/.svg
"""

import argparse
import ast
import csv
import tempfile
import os
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import RBFInterpolator
from scipy.spatial import Delaunay

# ============================================================
# Plot font sizes
# ============================================================
FONT_SIZE_BASE = 20
FONT_SIZE_TITLE = 20
FONT_SIZE_AXIS_LABEL = 20
FONT_SIZE_TICK = 20
FONT_SIZE_LEGEND = 20
FONT_SIZE_COLORBAR_LABEL = 20
FONT_SIZE_COLORBAR_TICK = 20

plt.rcParams.update({
    "font.size": FONT_SIZE_BASE,
    "axes.titlesize": FONT_SIZE_TITLE,
    "axes.labelsize": FONT_SIZE_AXIS_LABEL,
    "xtick.labelsize": FONT_SIZE_TICK,
    "ytick.labelsize": FONT_SIZE_TICK,
    "legend.fontsize": FONT_SIZE_LEGEND,
})

from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.interpolate import (
    LinearNDInterpolator,
    NearestNDInterpolator,
    CloughTocher2DInterpolator,
)

from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree


from example_paths import DATA_DIR, OUTPUT_DIR


DEFAULT_RECORDS_CSV = str(DATA_DIR / "bbm_score_qt_records_curvedpaths.csv")
DEFAULT_COORDINATE_SOURCE = "bbm"
DEFAULT_SCORE_TRANSFORM = "none"
DEFAULT_SCORE_COLUMN = "score"

DEFAULT_DATA_XLIM = (0.0, 80.0)
DEFAULT_DATA_YLIM = (0.0, 180.0)
DEFAULT_PLOT_XLIM = (0.0, 80.0)
DEFAULT_PLOT_YLIM = (0.0, 180.0)

DEFAULT_N_BINS_X = 33
DEFAULT_N_BINS_Y = 37

DEFAULT_MODE0_RADIUS_X_A = 16.0
DEFAULT_MODE0_RADIUS_Y_DEG = 38.0
DEFAULT_mode1_RADIUS_X_A = 15.0
DEFAULT_mode1_RADIUS_Y_DEG = 32.0

DEFAULT_RBF_KERNEL = "thin_plate_spline"
DEFAULT_RBF_SMOOTHING = 0.20
DEFAULT_RBF_NEIGHBORS = 100

DEFAULT_GRID_X = 300
DEFAULT_GRID_Y = 420

DEFAULT_ANCHOR_SIGMA_X_A = 4.0
DEFAULT_ANCHOR_SIGMA_Y_DEG = 10.0

DEFAULT_BOUNDARY_SCORE_PERCENTILE = 92.0
DEFAULT_BOUNDARY_POINTS_PER_EDGE = 40

DEFAULT_CONTOUR_LEVELS = 90
DEFAULT_VMAX_PERCENTILE = 97.0
#DEFAULT_COLORMAP = "magma"
#DEFAULT_COLORMAP = "RdPu_r"
DEFAULT_COLORMAP = "BuPu_r"

SCRIPT_VERSION = "parameter-sweep-v5-landscape-and-rmsd"


def parse_bool_series(series):
    if series.dtype == bool:
        return series.copy()
    text = series.astype(str).str.strip().str.lower()
    return text.isin({"true", "1", "1.0", "yes", "y"})


def load_score_records(records_csv, coordinate_source, score_transform, score_column):
    if not os.path.exists(records_csv):
        raise FileNotFoundError(f"Could not find score CSV: {records_csv}")

    df = pd.read_csv(records_csv)

    if coordinate_source == "bbm":
        x_column = "bbm_t_dev"
        y_column = "bbm_rot_angle_deg"
        coordinate_label = "BBM internal pose"
    elif coordinate_source == "plot":
        x_column = "t_dev"
        y_column = "rot_angle_deg"
        coordinate_label = "chain-A pose from mode0"
    else:
        raise ValueError("coordinate_source must be 'bbm' or 'plot'")

    required = [score_column, x_column, y_column]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=required).copy()

    if df.empty:
        raise RuntimeError("No valid scored models remain after filtering.")

    # Downstream plotting code historically expects a column named ``score``.
    # Alias the user-selected score column to that internal name so the rest of
    # the well-building workflow remains unchanged.
    selected_score = df[score_column].to_numpy(dtype=float)
    df["score"] = selected_score

    if score_transform == "log":
        if np.any(selected_score <= 0.0):
            raise ValueError(
                f"Nonpositive values in {score_column!r} cannot be log-transformed."
            )
        df["score_plot"] = np.log(selected_score)
        score_label = f"log({score_column})"
    elif score_transform == "none":
        df["score_plot"] = selected_score
        score_label = score_column
    else:
        raise ValueError("score_transform must be 'log' or 'none'")

    df["plot_x"] = df[x_column].to_numpy(dtype=float)
    df["plot_y"] = df[y_column].to_numpy(dtype=float)

    return df, x_column, y_column, coordinate_label, score_label


class EndpointUnavailable(RuntimeError):
    """Requested native endpoint was not present in the scored records."""


def endpoint_subset(df, mode):
    """Accept endpoint flag aliases, including the older mode68 name."""
    names = ("mode0",) if mode == "mode0" else ("mode1", "mode68")
    mask = pd.Series(False, index=df.index)
    for name in names:
        for prefix in ("path_", "path_path_", ""):
            column = f"{prefix}is_{name}_endpoint"
            if column in df.columns:
                mask |= parse_bool_series(df[column])
    return df.loc[mask].copy()


def numbered_path_steps(df):
    """Parse PDB names such as path_000399_step_012.pdb."""
    for column in ("pdb_file", "pdb_path", "model_file", "filename"):
        if column not in df.columns:
            continue
        names = df[column].astype(str).map(
            lambda value: value.replace(chr(92), "/").rsplit("/", 1)[-1]
        )
        parsed = names.str.extract(
            r"^path_(?P<path_id>\d+)_step_(?P<step>\d+)\.pdb$",
            flags=re.IGNORECASE,
        )
        if parsed["step"].notna().any():
            return pd.to_numeric(parsed["step"], errors="coerce")
    return None


def identify_endpoint(df, mode, terminal_step=12):
    """Use actual native endpoint rows, independent of the chosen score column."""
    step = 0 if mode == "mode0" else terminal_step
    flagged = endpoint_subset(df, mode)
    steps = numbered_path_steps(df)
    subset = flagged
    source = "manifest"

    if steps is not None:
        if mode == "mode1" and steps.max() > terminal_step:
            raise ValueError(
                f"The CSV contains step {int(steps.max())}, above --mode1-step "
                f"{terminal_step}. Specify the actual final path step."
            )
        # Contradictory numbered flags are an input error, not a missing endpoint.
        if not flagged.empty:
            flagged_steps = steps.loc[flagged.index].dropna()
            if not flagged_steps.eq(step).all():
                raise ValueError(
                    f"Manifest {mode} flags contradict path step {step:03d}. "
                    "Verify the manifest or --mode1-step."
                )
        numbered = df.loc[steps.eq(step)].copy()
        if not numbered.empty:
            subset = numbered
            source = f"filename step {step:03d}"

    if subset.empty:
        # For non-numbered mode0-only inputs, allow the existing near-origin
        # fallback only when the radial coordinates are genuinely near zero.
        if mode == "mode0" and steps is None:
            near_origin = df.loc[
                (df["plot_x"].abs() <= 0.01) & (df["plot_y"].abs() <= 0.01)
            ]
            if not near_origin.empty:
                radial = np.hypot(near_origin["plot_x"], near_origin["plot_y"])
                subset = near_origin.loc[radial <= radial.min() + 1e-6].copy()
                source = "near-origin radial pose"
        if subset.empty:
            raise EndpointUnavailable(
                f"Could not identify {mode}: no manifest endpoint or "
                f"filename step {step:03d}. Check the CSV and --mode1-step."
            )

    best = subset.loc[subset["score_plot"].idxmin()]
    x = float(np.median(subset["plot_x"]))
    y = float(np.median(subset["plot_y"]))
    x_span = float(subset["plot_x"].max() - subset["plot_x"].min())
    y_span = float(subset["plot_y"].max() - subset["plot_y"].min())
    if x_span > 0.1 or y_span > 0.1:
        warnings.warn(
            f"{mode} endpoint coordinates are not identical "
            f"(spans: {x_span:.3g} Å, {y_span:.3g} deg); using the actual "
            "lowest-scoring endpoint coordinates rather than a median pose."
        )
        x, y = float(best["plot_x"]), float(best["plot_y"])

    result = {
        "label": mode,
        "x": x,
        "y": y,
        "score_plot": float(best["score_plot"]),
        "score_raw": float(best["score"]),
        "count": int(len(subset)),
        "source": source,
    }
    print(f"Identified {mode}: {len(subset)} records ({source}); "
          f"x={x:.6f}, y={y:.6f}, score={result['score_raw']:.6f}")
    if mode == "mode0" and (abs(x) > 0.1 or abs(y) > 0.1):
        warnings.warn("Mode0 is not close to the radial origin; check the reference.")
    return result


def identify_mode0(df):
    return identify_endpoint(df, "mode0")


def identify_mode1(df, terminal_step=12):
    return identify_endpoint(df, "mode1", terminal_step)


def filter_records_for_mode(df, only_mode, mode0, mode1, data_xlim, data_ylim,
                            mode_filter="auto"):
    """
    Restrict the scored records to one endpoint neighborhood.

    The function first tries explicit record metadata (``mode_label``,
    ``sample_class``, or ``pdb_file``). If those columns do not separate the
    records -- which is common for curved-path datasets -- it falls back to a
    normalized nearest-endpoint partition in the displayed (x, y) coordinates.

    This isolates one visual well from an already-scored multimode landscape;
    it does not change the underlying BBM mixture score.
    """
    if only_mode == "all":
        return df.copy(), "all records"

    if mode_filter == "crop":
        mask = (
            df["plot_x"].between(*data_xlim)
            & df["plot_y"].between(*data_ylim)
        )
        out = df.loc[mask].copy()
        if out.empty:
            raise RuntimeError("No scored records within the requested crop.")
        print("WARNING: crop-only selection does not classify models by binding mode.")
        return out, "crop only; no nearest-endpoint partition"

    target = only_mode.lower()
    n_total = len(df)

    def _usable(mask, method):
        mask = pd.Series(mask, index=df.index).fillna(False).astype(bool)
        n_keep = int(mask.sum())
        if 0 < n_keep < n_total:
            return df.loc[mask].copy(), method
        return None

    if "mode_label" in df.columns:
        result = _usable(
            df["mode_label"].astype(str).str.strip().str.lower().eq(target),
            "mode_label",
        )
        if result is not None:
            return result

    if "sample_class" in df.columns:
        result = _usable(
            df["sample_class"].astype(str).str.lower().str.contains(target, na=False),
            "sample_class",
        )
        if result is not None:
            return result

    if "pdb_file" in df.columns:
        result = _usable(
            df["pdb_file"].astype(str).str.lower().str.contains(target, na=False),
            "pdb_file",
        )
        if result is not None:
            return result

    if mode0 is None or mode1 is None:
        raise EndpointUnavailable(
            "Nearest-endpoint partition requires both native endpoints, and "
            "no usable per-record mode labels were found. Specify the correct "
            "--mode1-step or explicitly use --mode-filter crop to display "
            "all scored models in the requested limits without mode assignment."
        )
    if np.isclose(mode0["x"], mode1["x"], atol=1e-6, rtol=0) and np.isclose(
        mode0["y"], mode1["y"], atol=1e-6, rtol=0
    ):
        raise RuntimeError("The native endpoints coincide in the radial plane; "
                           "nearest-endpoint partition is undefined.")

    # Curved-path CSVs often contain no per-record mode label. In that case,
    # assign every displayed point to its closest endpoint after scaling x and
    # y by their plotting ranges, so translation and rotation contribute on
    # comparable numerical scales to the partition.
    x_scale = max(float(data_xlim[1] - data_xlim[0]), 1e-12)
    y_scale = max(float(data_ylim[1] - data_ylim[0]), 1e-12)

    x = df["plot_x"].to_numpy(dtype=float)
    y = df["plot_y"].to_numpy(dtype=float)

    d0 = ((x - mode0["x"]) / x_scale) ** 2 + ((y - mode0["y"]) / y_scale) ** 2
    d1 = ((x - mode1["x"]) / x_scale) ** 2 + ((y - mode1["y"]) / y_scale) ** 2

    mask = d0 <= d1 if target == "mode0" else d1 < d0
    out = df.loc[mask].copy()
    if out.empty:
        raise RuntimeError(f"No records remain after isolating {only_mode}.")

    return out, "normalized nearest-endpoint partition"

def reflect_across_zero_axes(table):
    """
    Reflect interpolation control points across x=0 and y=0.

    Translation deviation and rotation-angle deviation are non-negative
    radial coordinates. Reflection provides smooth interpolation support
    around the mode at (0, 0) without imposing an artificial high-energy
    boundary on the negative sides.
    """
    frames = [table.copy()]

    tx = table.copy()
    tx["x"] = -tx["x"]
    tx["source"] = "axis_reflection_x"
    frames.append(tx)

    ty = table.copy()
    ty["y"] = -ty["y"]
    ty["source"] = "axis_reflection_y"
    frames.append(ty)

    txy = table.copy()
    txy["x"] = -txy["x"]
    txy["y"] = -txy["y"]
    txy["source"] = "axis_reflection_xy"
    frames.append(txy)

    return pd.concat(frames, ignore_index=True)


def add_positive_boundary_control_points(
    table,
    xmax,
    ymax,
    score_value,
    n_per_edge,
):
    """
    Add high-energy controls only at the far positive-x and positive-y
    boundaries.

    Do not constrain x<0 or y<0 since mode0 lies at the physical
    t=0, theta=0 boundary.
    """
    xs = np.linspace(0.0, xmax, n_per_edge)
    ys = np.linspace(0.0, ymax, n_per_edge)

    rows = []

    # Far-right boundary: x = xmax
    for y in ys:
        rows.append({
            "x": float(xmax),
            "y": float(y),
            "score": float(score_value),
            "count": 0,
            "source": "boundary_control_right",
            "source_mode": "",
        })

    # Far-top boundary: y = ymax
    for x in xs[:-1]:
        rows.append({
            "x": float(x),
            "y": float(ymax),
            "score": float(score_value),
            "count": 0,
            "source": "boundary_control_top",
            "source_mode": "",
        })

    return pd.concat(
        [table, pd.DataFrame(rows)],
        ignore_index=True,
    )

def build_minimum_bin_table(df, data_xlim, data_ylim, n_bins_x, n_bins_y):
    """
    Build both:
        1. an occupied-bin table for mirrored RBF interpolation;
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


def elliptical_local_subset(table, mode, radius_x, radius_y):
    radius2 = (((table["x"] - mode["x"]) / radius_x) ** 2 +
               ((table["y"] - mode["y"]) / radius_y) ** 2)
    return table.loc[radius2 <= 1.0].copy()


def mirror_local_points(observed_table, mode, radius_x, radius_y):
    local = elliptical_local_subset(observed_table, mode, radius_x, radius_y)
    if local.empty:
        warnings.warn(f"No occupied bins found near {mode['label']}.")
        return pd.DataFrame(columns=["x", "y", "score", "count", "source", "source_mode"])

    reflected = []
    for _, row in local.iterrows():
        dx = abs(float(row["x"]) - mode["x"])
        dy = abs(float(row["y"]) - mode["y"])
        for sign_x in (-1.0, 1.0):
            for sign_y in (-1.0, 1.0):
                reflected.append({
                    "x": float(mode["x"] + sign_x * dx),
                    "y": float(mode["y"] + sign_y * dy),
                    "score": float(row["score"]),
                    "count": int(row["count"]),
                    "source": "mirrored_local_score",
                    "source_mode": mode["label"],
                })

    reflected.append({
        "x": float(mode["x"]),
        "y": float(mode["y"]),
        "score": float(mode["score_plot"]),
        "count": int(mode["count"]),
        "source": "observed_endpoint",
        "source_mode": mode["label"],
    })
    return pd.DataFrame(reflected)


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

def mask_unsupported_regions(
    X,
    Y,
    Z,
    observed_table,
    xlim,
    ylim,
    max_distance=0.10,
    fill_value=10.0,
):
    """
    Replace interpolated grid points that are too far from an actual
    occupied score bin.

    Distances are calculated after scaling x and y to [0, 1].
    """

    xspan = float(xlim[1] - xlim[0])
    yspan = float(ylim[1] - ylim[0])

    observed_xy = observed_table[["x", "y"]].to_numpy(dtype=float).copy()
    observed_xy[:, 0] = (observed_xy[:, 0] - xlim[0]) / xspan
    observed_xy[:, 1] = (observed_xy[:, 1] - ylim[0]) / yspan

    grid_xy = np.column_stack([
        ((X.ravel() - xlim[0]) / xspan),
        ((Y.ravel() - ylim[0]) / yspan),
    ])

    tree = cKDTree(observed_xy)
    distances, _ = tree.query(grid_xy, k=1)

    unsupported = distances.reshape(X.shape) > max_distance

    result = Z.copy()
    result[unsupported] = float(fill_value)

    return result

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
    
def fit_rbf_surface(interpolation_table, plot_xlim, plot_ylim, grid_x, grid_y, kernel, smoothing, neighbors):
    points = interpolation_table[["x", "y"]].to_numpy(dtype=float)
    values = interpolation_table["score"].to_numpy(dtype=float)

    neighbor_count = None
    if neighbors is not None and neighbors > 0:
        neighbor_count = min(int(neighbors), len(points))

    interpolator = RBFInterpolator(
        points, values,
        kernel=kernel,
        smoothing=float(smoothing),
        neighbors=neighbor_count,
    )

    xs = np.linspace(plot_xlim[0], plot_xlim[1], grid_x)
    ys = np.linspace(plot_ylim[0], plot_ylim[1], grid_y)
    X, Y = np.meshgrid(xs, ys)
    query = np.column_stack([X.ravel(), Y.ravel()])
    Z = interpolator(query).reshape(X.shape)
    return X, Y, Z


def gaussian_2d(X, Y, x0, y0, sigma_x, sigma_y):
    return np.exp(-0.5 * (((X - x0) / sigma_x) ** 2 + ((Y - y0) / sigma_y) ** 2))


def nearest_grid_value(X, Y, Z, x, y):
    ix = int(np.argmin(np.abs(X[0, :] - x)))
    iy = int(np.argmin(np.abs(Y[:, 0] - y)))
    return float(Z[iy, ix])


def active_mode_list(mode0=None, mode1=None):
    """Return the non-None endpoint mode dictionaries in plotting order."""
    return [mode for mode in (mode0, mode1) if mode is not None]


def anchor_endpoint_depths(X, Y, Z, mode0, mode1, sigma_x, sigma_y):
    """Anchor only the endpoint wells that are active in the current plot."""
    result = Z.copy()
    for mode in active_mode_list(mode0, mode1):
        current = nearest_grid_value(X, Y, result, mode["x"], mode["y"])
        correction = mode["score_plot"] - current
        anchor = gaussian_2d(X, Y, mode["x"], mode["y"], sigma_x, sigma_y)
        result = result + correction * anchor
    return result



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


def plot_raw_minimum(
    matrix_data,
    mode0,
    mode1,
    xlim,
    ylim,
    score_label,
    coordinate_label,
    output_dir,
    output_stem,
    cmap,
    show_plots=False,
):
    """Plot the unsmoothed minimum score in every occupied radial bin."""
    fig, ax = plt.subplots(figsize=(8.4, 6.7))

    image = ax.imshow(
        matrix_data["score_matrix"],
        origin="lower",
        aspect="auto",
        extent=[
            xlim[0], xlim[1],
            ylim[0], ylim[1],
        ],
        cmap=cmap,
        interpolation="nearest",
    )

    colorbar = fig.colorbar(image, ax=ax, pad=0.03)
    colorbar.set_label(f"Minimum {score_label}", fontsize=FONT_SIZE_COLORBAR_LABEL)
    colorbar.ax.tick_params(labelsize=FONT_SIZE_COLORBAR_TICK)

    draw_endpoint_markers(ax, mode0, mode1)

    ax.set_xlabel("Translation deviation from mode0 (Å)", fontsize=FONT_SIZE_AXIS_LABEL)
    ax.set_ylabel("Rotation-angle deviation from mode0 (degrees)", fontsize=FONT_SIZE_AXIS_LABEL)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_title(
        "Minimum BBM score matrix\n"
        f"Coordinates: {coordinate_label}",
        fontsize=FONT_SIZE_TITLE,
    )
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


def plot_sampling_counts(
    matrix_data,
    mode0,
    mode1,
    xlim,
    ylim,
    coordinate_label,
    output_dir,
    output_stem,
    show_plots=False,
):
    """Plot log(1 + number of scored models) in every radial bin."""
    fig, ax = plt.subplots(figsize=(8.4, 6.7))

    image = ax.imshow(
        np.log1p(matrix_data["count_matrix"]),
        origin="lower",
        aspect="auto",
        extent=[
            xlim[0], xlim[1],
            ylim[0], ylim[1],
        ],
        cmap="magma",
        interpolation="nearest",
    )

    colorbar = fig.colorbar(image, ax=ax, pad=0.03)
    colorbar.set_label("log(1 + number of scored models)", fontsize=FONT_SIZE_COLORBAR_LABEL)
    colorbar.ax.tick_params(labelsize=FONT_SIZE_COLORBAR_TICK)

    draw_endpoint_markers(ax, mode0, mode1)

    ax.set_xlabel("Translation deviation from mode0 (Å)", fontsize=FONT_SIZE_AXIS_LABEL)
    ax.set_ylabel("Rotation-angle deviation from mode0 (degrees)", fontsize=FONT_SIZE_AXIS_LABEL)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_title(
        "Sampling density of curved paths\n"
        f"Coordinates: {coordinate_label}",
        fontsize=FONT_SIZE_TITLE,
    )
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

    # RBF interpolation may overshoot slightly below the physical minimum.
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
            f"Clipping {n_below} RBF grid values below vmin={vmin:.3f} "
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
            f"Well-preserving smoothed minimum {score_label}",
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



# ============================================================
# Trajectory RMSD panels (separate from the curved-path landscape)
# ============================================================

def read_rmsd_coordinates(rmf_file, frame_ids, chain_id):
    """Read fresh residue coordinates per RMF frame; expand multi-residue beads."""
    import IMP
    import IMP.atom
    import IMP.core
    import IMP.rmf
    import RMF

    handle = RMF.open_rmf_file_read_only(str(rmf_file))
    model = IMP.Model()
    hier = IMP.rmf.create_hierarchies(handle, model)
    for frame_id in frame_ids:
        try:
            IMP.rmf.load_frame(handle, RMF.FrameID(frame_id))
        except Exception as exc:
            print(f"WARNING: cannot load frame {frame_id}: {exc}")
            continue

        atoms = {}
        for state in hier[0].get_children():
            for prot in state.get_children():
                residues = IMP.atom.get_by_type(prot, IMP.atom.RESIDUE_TYPE)
                if not residues or IMP.atom.get_chain(residues[0]).get_id() != chain_id:
                    continue

                selection = IMP.atom.Selection(prot, resolution=IMP.atom.ALL_RESOLUTIONS)
                for particle in selection.get_selected_particles():
                    leaf = IMP.atom.get_leaves(particle)[0]
                    coords = IMP.core.XYZR(leaf).get_coordinates()
                    xyz = (coords[0], coords[1], coords[2])
                    parts = particle.get_name().split("-")
                    if len(parts) == 1:
                        assert IMP.atom.Residue.get_is_setup(leaf)
                        residue_ids = [int(parts[0])]
                    elif parts[1].endswith("_bead"):
                        assert IMP.atom.Fragment.get_is_setup(leaf)
                        residue_ids = range(int(parts[0]), int(parts[1][:-5]) + 1)
                    else:
                        continue
                    for residue_id in residue_ids:
                        atoms[(prot.get_name(), residue_id)] = xyz
        yield frame_id, atoms


def calculate_trajectory_rmsds(reference_rmf, sampled_rmf, frame_ids, chain_id):
    """Raw-coordinate RMSD against the pre-shuffle model (no superposition)."""
    ref = dict(read_rmsd_coordinates(reference_rmf, [0], chain_id)).get(0, {})
    if not ref:
        raise ValueError(f"No Chain-{chain_id} reference coordinates: {reference_rmf}")
    keys = list(ref)
    reference = np.asarray([ref[key] for key in keys], dtype=float)
    results = {}
    print(f"Reference: {reference_rmf} (frame 0, Chain {chain_id}, {len(keys)} residues)")
    print(f"Trajectory: {sampled_rmf}")
    batch_size = 250
    for start in range(0, len(frame_ids), batch_size):
        batch = frame_ids[start:start + batch_size]
        for frame_id, atoms in read_rmsd_coordinates(sampled_rmf, batch, chain_id):
            if not atoms:
                print(f"WARNING: no Chain-{chain_id} coordinates at frame {frame_id}")
                continue
            if atoms.keys() != ref.keys():
                raise ValueError(f"Sampled/reference residue identities differ at frame {frame_id}.")
            diff = reference - np.asarray([atoms[key] for key in keys], dtype=float)
            rmsd = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
            if np.isfinite(rmsd):
                results[frame_id] = rmsd
        print(f"Processed {min(start + len(batch), len(frame_ids))}/{len(frame_ids)} RMSD frames.")
    return results


def read_trajectory_scores(path, requested_field=None):
    """Find the actual BBM score and RMF frame index in the STAT2 header."""
    with open(path) as handle:
        header = ast.literal_eval(handle.readline())
        fields = {
            value: key for key, value in header.items()
            if isinstance(key, int) and isinstance(value, str)
        }
        field = requested_field
        if field is None:
            candidates = [name for name in fields if name.startswith("GaussianVMFMixturePairScore")]
            if len(candidates) != 1:
                raise ValueError(f"Expected a unique BBM score in {path}; found {candidates}. "
                                 "Use --rmsd-score-field with the exact STAT2 field name.")
            field = candidates[0]
        if field not in fields or "rmf_frame_index" not in fields:
            raise ValueError(f"Missing {field!r} or rmf_frame_index in {path}.")
        score_key, frame_key = fields[field], fields["rmf_frame_index"]
        print(f"STAT2 score key {score_key}: {field}; RMF frame key {frame_key}")
        if (score_key, frame_key) != (1, 12):
            print("NOTE: detected STAT2 keys differ from legacy keys 1/12; using named fields.")
        scores = {}
        for line in handle:
            if not line.strip():
                continue
            row = ast.literal_eval(line)
            if score_key in row and frame_key in row:
                frame = int(row[frame_key])
                score = float(row[score_key])
                if frame >= 0 and np.isfinite(score):
                    scores[frame] = score
    if not scores:
        raise ValueError(f"No finite scored frames in {path}.")
    return scores, field


def read_trajectory_reference_score(path, score_field):
    with open(path) as handle:
        label, separator, value = handle.readline().partition(":")
    if not separator:
        raise ValueError(f"Malformed native score file: {path}")
    label = label.strip()
    score = float(value)
    if not np.isfinite(score):
        raise ValueError(f"Nonfinite native score: {path}")
    if label != score_field:
        if label == "Total_Score" or label.startswith(("GaussianVMFMixturePairScore", "ExcludedVolume")):
            raise ValueError(f"Native score {label!r} differs from trajectory field {score_field!r}.")
        print(f"Verify native score label {label!r} corresponds to {score_field!r}.")
    print(f"Native score [{label}]: {score:.8g}")
    return score


def load_legacy_rmsd_cache(path):
    """Read the original frame_id,rmsd CSV format, ignoring invalid entries."""
    if not path.is_file():
        return {}
    with open(path, newline="") as handle:
        values = {}
        for row in csv.DictReader(handle):
            frame, rmsd = int(row["frame_id"]), float(row["rmsd"])
            if frame >= 0 and np.isfinite(rmsd) and rmsd >= 0:
                values[frame] = rmsd
    print(f"Loaded {len(values)} RMSDs from {path}")
    return values


def write_legacy_rmsd_cache(path, results):
    """Preserve compatibility with the original per-run RMSD cache."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", newline="", dir=path.parent, delete=False) as handle:
            temp = Path(handle.name)
            writer = csv.writer(handle)
            writer.writerow(["frame_id", "rmsd"])
            writer.writerows((frame, f"{results[frame]:.10f}") for frame in sorted(results))
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    print(f"Saved {len(results)} cached RMSDs: {path}")


def trajectory_run_directories(args):
    """Resolve the simulation directory from a parameter-sweep column or explicit path."""
    if args.rmsd_run_dir:
        run_dir = Path(args.rmsd_run_dir)
    else:
        match = re.fullmatch(r"(?:delta_)?score_k([0-9pm.]+)_s([0-9pm.]+)", args.score_column)
        if match is None:
            raise ValueError("For RMSD plots, specify a parameterized --score-column, "
                             "such as delta_score_k50_s1, or --rmsd-run-dir.")
        kappa, sigma = [float(token.replace("p", ".").replace("m", "-")) for token in match.groups()]
        run_dir = Path(args.rmsd_root) / f"REX1_k{kappa}_s{sigma}"
    reference_dir = Path(args.rmsd_reference_dir) if args.rmsd_reference_dir else run_dir
    return run_dir, reference_dir


def collect_rmsd_plot_records(args, run_dir, reference_dir):
    scores, score_field = read_trajectory_scores(run_dir / "stat.0.out", args.rmsd_score_field)
    native_score = read_trajectory_reference_score(reference_dir / "pre_shuffle_score.out", score_field)
    frames = [
        f for f in range(args.rmsd_first_frame, args.rmsd_last_frame, args.rmsd_frame_step)
        if f in scores
    ]
    if not frames:
        raise ValueError(f"No scores in requested frame range; available: {min(scores)}–{max(scores)}.")

    cache_path = run_dir / f"rmsd_cache_vs_{reference_dir.name}_chain{args.rmsd_chain}.csv"
    cache = {} if args.rmsd_recalculate else load_legacy_rmsd_cache(cache_path)
    missing = [f for f in frames if f not in cache]
    if missing:
        print(f"Calculating {len(missing)} missing RMSDs out of {len(frames)} scored frames.")
        cache.update(calculate_trajectory_rmsds(
            reference_dir / "pre_shuffle.rmf3", run_dir / "rmfs" / "0.rmf3",
            missing, args.rmsd_chain,
        ))
        if cache:
            write_legacy_rmsd_cache(cache_path, cache)
    else:
        print("All requested RMSDs found in the existing cache; IMP/RMF not needed.")

    rows = [{"kind": "reference", "frame_id": 0, "rmsd": 0.0, "score": native_score}]
    rows.extend({"kind": "sample", "frame_id": f, "rmsd": cache[f], "score": scores[f]}
                for f in frames if f in cache)
    if len(rows) == 1:
        raise ValueError(f"No matched sampled RMSDs and scores for {run_dir}.")
    if len(rows) - 1 < len(frames):
        print(f"WARNING: {len(frames) - (len(rows) - 1)} scored frames lack RMSDs.")
    records = pd.DataFrame(rows)
    records["sampled_run"] = str(run_dir.resolve())
    records["native_reference"] = str(reference_dir.resolve())
    records["chain"] = args.rmsd_chain
    records["score_field"] = score_field
    return records


def plot_trajectory_rmsd(args, records, output_stem, write_csv=True):
    """Preserve the legacy scatter, score baseline and mean RMSD definition."""
    native = records.loc[records["kind"].eq("reference")].copy()
    sampled = records.loc[records["kind"].eq("sample")].copy()
    if len(native) != 1:
        raise ValueError("Expected exactly one native reference in RMSD records.")

    sampled = sampled.loc[
        np.isfinite(sampled["rmsd"]) & np.isfinite(sampled["score"])
        & sampled["rmsd"].between(0.0, args.rmsd_cutoff)
    ].sort_values("frame_id").copy()
    if sampled.empty:
        raise ValueError("No sampled RMSDs remain after the RMSD cutoff.")
    reference = native.iloc[0]
    if not np.isfinite(reference["score"]):
        raise ValueError("Nonfinite native score.")
    offset = min(float(sampled["score"].min()), float(reference["score"]))
    sampled["delta_score"] = sampled["score"] - offset
    native["delta_score"] = native["score"] - offset
    mean = float(sampled["rmsd"].mean())
    xlim, ylim = args.rmsd_xlim, args.rmsd_ylim
    print(f"Score minimum: {offset:.6f}; Mean RMSD (all {len(sampled)} cutoff-passing models): {mean:.2f} Å")
    visible = sampled["rmsd"].between(*xlim) & sampled["delta_score"].between(*ylim)
    print(f"Visible sampled points: {int(visible.sum())}/{len(sampled)}")
    if not visible.any():
        raise ValueError("No sampled points within the RMSD plot limits; adjust --rmsd-xlim/--rmsd-ylim.")

    # Scope the legacy scatter's font settings so the landscape plots retain
    # their original 20-pt settings in batch mode.
    with plt.rc_context({
        "font.size": 24, "axes.titlesize": 24, "axes.labelsize": 24,
        "xtick.labelsize": 24, "ytick.labelsize": 24,
    }):
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.scatter(sampled["rmsd"], sampled["delta_score"], s=10, alpha=0.5, color="C0")
        ax.scatter(float(reference["rmsd"]), float(native["delta_score"].iloc[0]),
                   color="purple", s=200)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.text(mean + 8, ylim[1] * 0.05, f"Mean = {mean:.2f}",
                color="black", fontsize=18, ha="center", va="top")
        ax.axvline(mean, color="salmon", linestyle="--", linewidth=3)
        ax.set_xlabel("RMSD", fontsize=24)
        ax.set_ylabel("Δ Score", fontsize=24)
        ax.tick_params(axis="both", labelsize=24)
        fig.tight_layout()
        # The scatter uses the original figure geometry, not the cropped
        # bbox_inches="tight" used by the landscape plots.
        fig.savefig(str(output_stem) + ".png", dpi=300)
        fig.savefig(str(output_stem) + ".svg", dpi=300)
        if args.show_plots:
            plt.show()
        plt.close(fig)

    # Keep the raw scores of all matched frames, even those excluded from the
    # selected RMSD cutoff. Mark which rows contributed to the plotted mean.
    # The baseline and normalized values for excluded rows are not used.
    if not write_csv:
        print(f"Saved: {output_stem}.png, .svg (source CSV unchanged)")
        return
    export = records.copy()
    export["included"] = export["kind"].eq("reference") | (
        export["kind"].eq("sample") & export["frame_id"].isin(sampled["frame_id"])
    )
    export["delta_score"] = np.where(export["included"], export["score"] - offset, np.nan)
    export["score_offset"] = offset
    export.to_csv(str(output_stem) + ".csv", index=False)
    print(f"Saved: {output_stem}.png, .svg, .csv")


def run_rmsd(args):
    if not (0 <= args.rmsd_first_frame < args.rmsd_last_frame and args.rmsd_frame_step > 0):
        raise ValueError("Invalid RMSD frame range or step.")
    if args.rmsd_cutoff < 0 or args.rmsd_xlim[0] >= args.rmsd_xlim[1] or args.rmsd_ylim[0] >= args.rmsd_ylim[1]:
        raise ValueError("Invalid RMSD cutoff or axis limits.")

    run_dir, reference_dir = trajectory_run_directories(args)
    output_dir = Path(args.rmsd_output_dir or args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    name = f"rmsd_vs_score_{run_dir.name}"
    if reference_dir.resolve() != run_dir.resolve():
        name += f"_vs_{reference_dir.name}"
    if args.rmsd_chain != "B":
        name += f"_chain{args.rmsd_chain}"
    stem = output_dir / name

    if args.rmsd_replot_csv:
        records = pd.read_csv(str(stem) + ".csv")
        if not records["chain"].eq(args.rmsd_chain).all():
            raise ValueError("Cached plotting CSV was calculated for a different chain.")
        if args.rmsd_score_field and not records["score_field"].eq(args.rmsd_score_field).all():
            raise ValueError("Cached plotting CSV contains a different score field.")
        # Explicit CSV-only replot: the file supplies the previously matched
        # frames. No RMF or STAT2 files are opened.
        sampled = records["kind"].eq("sample")
        frames = records["frame_id"]
        keep = ~sampled | ((frames >= args.rmsd_first_frame)
                           & (frames < args.rmsd_last_frame)
                           & ((frames - args.rmsd_first_frame) % args.rmsd_frame_step == 0))
        records = records.loc[keep].copy()
        print(f"Replotting {int(records['kind'].eq('sample').sum())} saved RMSD records: {stem}.csv")
    else:
        records = collect_rmsd_plot_records(args, run_dir, reference_dir)
    plot_trajectory_rmsd(args, records, stem, write_csv=not args.rmsd_replot_csv)


# The exact three user-specified landscape settings; trajectory settings are
# shared and taken from the original plot_scores_rmsd_single.py.
MANUSCRIPT_PANELS = (
    ("k50_s1", "κ=50, σ=1 Å", 10, 45, None),
    ("k50_s5", "κ=50, σ=5 Å", 10, 45, 11),
    ("k1_s5", "κ=1, σ=5 Å", 18, None, 11),
)


def manuscript_panel_args(args):
    if args.rmsd_run_dir or args.rmsd_reference_dir:
        raise ValueError("Use --rmsd-root for the three-panel batch; explicit run/reference directories are per-panel only.")
    for token, title, bins_x, hline, vline in MANUSCRIPT_PANELS:
        panel = argparse.Namespace(**vars(args))
        panel.score_column = f"delta_score_{token}"
        panel.score_transform = "none"
        panel.coordinate_source = "bbm"
        panel.rendering_mode = "direct"
        panel.only_mode = "mode0"
        panel.mode_filter = "auto"
        panel.fixed_vmin, panel.fixed_vmax = 0, 3
        panel.data_xmax = panel.plot_xmax = 15
        panel.data_ymax = panel.plot_ymax = 120
        panel.boundary_score = 10
        panel.skip_diagnostics = True
        panel.grid_x, panel.grid_y = 400, 500
        panel.n_bins_x, panel.n_bins_y = bins_x, 10
        panel.levels = 120
        panel.hline_y, panel.vline_x = hline, vline
        panel.hline_color, panel.vline_color = "red", "green"
        panel.refline_width = 2
        panel.gaussian_smoothing = 20.0
        panel.panel_title = title
        panel.output_prefix = f"BBM_mode0_{token}"
        panel.hide_all_text = True
        if panel.records_csv == DEFAULT_RECORDS_CSV:
            panel.records_csv = str(DATA_DIR / "bbm_score_qt_records_parameter_sweep.csv")
        if panel.output_dir == str(OUTPUT_DIR / "landscapes"):
            panel.output_dir = str(OUTPUT_DIR / "BBM_single_well")
        yield panel


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot BBM curved-path score landscapes, trajectory RMSD scatter plots, or both."
    )

    parser.add_argument("--plot-type", choices=["landscape", "rmsd", "both"],
                        default="landscape",
                        help="Choose curved-path landscape, trajectory RMSD, or both.")
    parser.add_argument("--manuscript-panels", action="store_true",
                        help="Use the three manuscript panel presets: k50_s1, k50_s5, k1_s5.")
    parser.add_argument("--rmsd-root", default=str(OUTPUT_DIR),
                        help="Parent directory containing REX1_k*.0_s*.0 runs.")
    parser.add_argument("--rmsd-run-dir", default=None,
                        help="Explicit trajectory directory for one parameter combination.")
    parser.add_argument("--rmsd-reference-dir", default=None,
                        help="Native pre-shuffle directory (default: same as sampled run).")
    parser.add_argument("--rmsd-output-dir", default=None,
                        help="RMSD figure/CSV directory (default: --output-dir).")
    parser.add_argument("--rmsd-chain", default="B",
                        help="Chain for raw-coordinate RMSD (legacy parameter-sweep default: B).")
    parser.add_argument("--rmsd-first-frame", type=int, default=0)
    parser.add_argument("--rmsd-last-frame", type=int, default=20000,
                        help="Exclusive final frame.")
    parser.add_argument("--rmsd-frame-step", type=int, default=2)
    parser.add_argument("--rmsd-cutoff", type=float, default=500)
    parser.add_argument("--rmsd-xlim", type=float, nargs=2, default=(-0.05, 50))
    parser.add_argument("--rmsd-ylim", type=float, nargs=2, default=(-0.05, 6))
    parser.add_argument("--rmsd-score-field", default=None,
                        help="Exact STAT2 score field; default auto-detects a unique BBM score.")
    parser.add_argument("--rmsd-recalculate", action="store_true",
                        help="Ignore old per-run RMSD caches if inputs/reference coordinates changed.")
    parser.add_argument("--rmsd-replot-csv", action="store_true",
                        help="Read an existing RMSD plot CSV from the output directory instead of simulation files.")

    parser.add_argument("--records-csv", default=DEFAULT_RECORDS_CSV)
    parser.add_argument("--coordinate-source", choices=["bbm", "plot"], default=DEFAULT_COORDINATE_SOURCE)
    parser.add_argument("--score-transform", choices=["log", "none"], default=DEFAULT_SCORE_TRANSFORM)
    parser.add_argument(
        "--score-column",
        default=DEFAULT_SCORE_COLUMN,
        help="CSV column to use as the energy/score surface.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(OUTPUT_DIR / "landscapes"),
        help="Directory for all PNG/SVG outputs.",
    )
    parser.add_argument(
        "--output-prefix",
        default="BBM_curved_paths_bbm_well_preserving_rbf_matched",
        help="Filename stem for the mirrored-RBF well-preserving plot.",
    )
    parser.add_argument(
        "--diagnostic-prefix",
        default=None,
        help=(
            "Base filename stem for raw minimum and sampling-count plots. "
            "Default: BBM_curved_paths_<coordinate-source>."
        ),
    )
    parser.add_argument(
        "--show-plots",
        action="store_true",
        help=(
            "Display each figure interactively after saving. "
            "By default figures are saved and closed without blocking."
        ),
    )

    parser.add_argument("--data-xmax", type=float, default=DEFAULT_DATA_XLIM[1])
    parser.add_argument("--data-ymax", type=float, default=DEFAULT_DATA_YLIM[1])
    parser.add_argument("--plot-xmax", type=float, default=DEFAULT_PLOT_XLIM[1])
    parser.add_argument("--plot-ymax", type=float, default=DEFAULT_PLOT_YLIM[1])
    parser.add_argument("--n-bins-x", type=int, default=DEFAULT_N_BINS_X)
    parser.add_argument("--n-bins-y", type=int, default=DEFAULT_N_BINS_Y)

    parser.add_argument("--mode0-radius-x", type=float, default=DEFAULT_MODE0_RADIUS_X_A)
    parser.add_argument("--mode0-radius-y", type=float, default=DEFAULT_MODE0_RADIUS_Y_DEG)
    parser.add_argument("--mode1-radius-x", type=float, default=DEFAULT_mode1_RADIUS_X_A)
    parser.add_argument("--mode1-radius-y", type=float, default=DEFAULT_mode1_RADIUS_Y_DEG)

    parser.add_argument("--rbf-kernel", default=DEFAULT_RBF_KERNEL)
    parser.add_argument("--rbf-smoothing", type=float, default=DEFAULT_RBF_SMOOTHING)
    parser.add_argument("--rbf-neighbors", type=int, default=DEFAULT_RBF_NEIGHBORS)

    parser.add_argument("--grid-x", type=int, default=DEFAULT_GRID_X)
    parser.add_argument("--grid-y", type=int, default=DEFAULT_GRID_Y)

    parser.add_argument("--anchor-sigma-x", type=float, default=DEFAULT_ANCHOR_SIGMA_X_A)
    parser.add_argument("--anchor-sigma-y", type=float, default=DEFAULT_ANCHOR_SIGMA_Y_DEG)

    parser.add_argument("--boundary-score-percentile", type=float, default=DEFAULT_BOUNDARY_SCORE_PERCENTILE)
    parser.add_argument("--boundary-points-per-edge", type=int, default=DEFAULT_BOUNDARY_POINTS_PER_EDGE)

    parser.add_argument("--levels", type=int, default=DEFAULT_CONTOUR_LEVELS)
    parser.add_argument("--vmax-percentile", type=float, default=DEFAULT_VMAX_PERCENTILE)
    parser.add_argument(
        "--fixed-vmin",
        type=float,
        default=None,
        help="Optional fixed lower color limit; useful for parameter-sweep panels.",
    )
    parser.add_argument(
        "--fixed-vmax",
        type=float,
        default=None,
        help="Optional fixed upper color limit; use the same value for every panel.",
    )
    parser.add_argument(
        "--panel-title",
        default=None,
        help="Optional plot title, e.g. 'kappa=10, sigma=1 A'.",
    )
    parser.add_argument(
        "--hide-all-text", "--no-text",
        dest="hide_all_text",
        action="store_true",
        help=("Hide all text on the main landscape plot, including title, "
              "axis labels and ticks, and remove legend and colorbar."),
    )
    parser.add_argument(
        "--skip-diagnostics",
        action="store_true",
        help="Skip raw-minimum and sampling-count figures and save only the landscape.",
    )
    parser.add_argument(
        "--rendering-mode",
        choices=["direct", "mirrored"],
        default="direct",
        help=(
            "direct: interpolate the observed minimum-score bins plus the two "
            "measured endpoints, without fixed-size mirrored wells or Gaussian "
            "endpoint anchoring. This is the recommended mode for comparing "
            "kappa/sigma. mirrored: reproduce the legacy well-preserving rendering."
        ),
    )
    parser.add_argument(
        "--boundary-score",
        type=float,
        default=None,
        help=(
            "Optional explicit score assigned to far boundary control points. "
            "For parameter sweeps, use the same value as --fixed-vmax to avoid "
            "panel-specific percentile boundary values."
        ),
    )
    parser.add_argument(
        "--only-mode",
        choices=["all", "mode0", "mode1"],
        default="all",
        help=(
            "Plot both endpoint wells (all; default) or isolate one visual well. "
            "For single-well plots the script uses explicit mode metadata when "
            "available, otherwise it partitions records by normalized distance "
            "to mode0/mode1 in the plotted coordinate plane."
        ),
    )
    parser.add_argument(
        "--mode1-step",
        type=int,
        default=12,
        help="Final numbered step for the native mode1 endpoint (default: 12 "
             "for the 13-step curved paths).",
    )
    parser.add_argument(
        "--mode-filter",
        choices=["auto", "crop"],
        default="auto",
        help="auto: existing mode-label/nearest-endpoint partition. "
             "crop: include all records inside the requested limits, without "
             "assigning modes; only the selected endpoint is needed.",
    )
    parser.add_argument(
        "--gaussian-smoothing",
        type=float,
        default=1.2,
        help="Gaussian smoothing sigma applied after linear interpolation.",
    )

    parser.add_argument(
        "--hline-y",
        type=float,
        default=None,
        help="Optional horizontal dashed reference line at this y value.",
    )
    parser.add_argument(
        "--vline-x",
        type=float,
        default=None,
        help="Optional vertical dashed reference line at this x value.",
    )
    parser.add_argument(
        "--refline-color",
        default="gray",
        help="Default color for both dashed reference lines (unless overridden).",
    )
    parser.add_argument(
        "--hline-color",
        default=None,
        help="Horizontal reference line color; overrides --refline-color.",
    )
    parser.add_argument(
        "--vline-color",
        default=None,
        help="Vertical reference line color; overrides --refline-color.",
    )
    parser.add_argument(
        "--refline-width",
        type=float,
        default=2,
        help="Line width for optional dashed reference lines.",
    )
    parser.add_argument(
        "--refline-alpha",
        type=float,
        default=0.9,
        help="Alpha for optional dashed reference lines.",
    )
    parser.add_argument("--cmap", default=DEFAULT_COLORMAP)
    return parser.parse_args()


def run_landscape(args):
    output_dir = Path(args.output_dir).expanduser().resolve()
    print(f"Script version: {SCRIPT_VERSION}")
    print(f"Running file:   {Path(__file__).resolve()}")
    print(f"Output folder:  {output_dir}")

    df, x_column, y_column, coordinate_label, score_label = load_score_records(
        args.records_csv, args.coordinate_source, args.score_transform,
        args.score_column
    )
    # Identify the requested endpoints from the complete scored dataset.
    # The opposite endpoint is useful for automatic mode partitioning, not
    # a mandatory prerequisite for a metadata-selected or crop-only panel.
    if args.mode1_step <= 0:
        raise ValueError("--mode1-step must be positive.")
    full_mode0 = full_mode1 = None
    if args.only_mode in ("all", "mode0") or args.mode_filter == "auto":
        try:
            full_mode0 = identify_mode0(df)
        except EndpointUnavailable as exc:
            if args.only_mode in ("all", "mode0"):
                raise
            print(f"WARNING: {exc}")
    if args.only_mode in ("all", "mode1") or args.mode_filter == "auto":
        try:
            full_mode1 = identify_mode1(df, args.mode1_step)
        except EndpointUnavailable as exc:
            if args.only_mode in ("all", "mode1"):
                raise
            print(f"WARNING: {exc}")

    data_xlim = (0.0, float(args.data_xmax))
    data_ylim = (0.0, float(args.data_ymax))
    plot_xlim = (0.0, float(args.plot_xmax))
    plot_ylim = (0.0, float(args.plot_ymax))

    df, mode_filter_method = filter_records_for_mode(
        df, args.only_mode, full_mode0, full_mode1, data_xlim, data_ylim,
        mode_filter=args.mode_filter,
    )

    mode0 = full_mode0 if args.only_mode in ("all", "mode0") else None
    mode1 = full_mode1 if args.only_mode in ("all", "mode1") else None

    print("\nEndpoints included in plot:")
    for mode in active_mode_list(mode0, mode1):
        print(
            f"  {mode['label']}: x={mode['x']:.6f}, y={mode['y']:.6f}, "
            f"raw score={mode['score_raw']:.6f}, plotted score={mode['score_plot']:.6f}"
        )
    print(f"  only-mode:           {args.only_mode}")
    print(f"  mode filter:         {mode_filter_method}")
    print(f"  rows after filter:   {len(df)}")

    observed, matrix_data = build_minimum_bin_table(
        df, data_xlim, data_ylim,
        args.n_bins_x, args.n_bins_y
    )

    diagnostic_prefix = args.diagnostic_prefix
    if diagnostic_prefix is None:
        diagnostic_prefix = f"BBM_curved_paths_{args.coordinate_source}"

    if not args.skip_diagnostics:
        plot_raw_minimum(
            matrix_data=matrix_data,
            mode0=mode0,
            mode1=mode1,
            xlim=data_xlim,
            ylim=data_ylim,
            score_label=score_label,
            coordinate_label=coordinate_label,
            output_dir=args.output_dir,
            output_stem=diagnostic_prefix + "_raw_minimum",
            cmap=args.cmap,
            show_plots=args.show_plots,
        )

        plot_sampling_counts(
            matrix_data=matrix_data,
            mode0=mode0,
            mode1=mode1,
            xlim=data_xlim,
            ylim=data_ylim,
            coordinate_label=coordinate_label,
            output_dir=args.output_dir,
            output_stem=diagnostic_prefix + "_sampling_counts",
            show_plots=args.show_plots,
        )

    if args.rendering_mode == "direct":
        # Parameter-sensitivity rendering: score values alone determine the
        # well width. Do not inject fixed-size mirrored neighborhoods or a
        # fixed-width Gaussian endpoint correction, since either can visually
        # mask the effect of kappa.
        endpoints = endpoint_control_points(mode0, mode1)
        interpolation_table = pd.concat([observed, endpoints], ignore_index=True)
    else:
        # Legacy visualization used to make endpoint wells look symmetric.
        mirrored_tables = [observed]
        if mode0 is not None:
            mirrored_tables.append(
                mirror_local_points(
                    observed, mode0, args.mode0_radius_x, args.mode0_radius_y
                )
            )
        if mode1 is not None:
            mirrored_tables.append(
                mirror_local_points(
                    observed, mode1, args.mode1_radius_x, args.mode1_radius_y
                )
            )
        interpolation_table = pd.concat(mirrored_tables, ignore_index=True)

    extended_xlim = (-18.0, data_xlim[1])
    extended_ylim = (-35.0, 205.0)

    if args.boundary_score is not None:
        boundary_score = float(args.boundary_score)
    elif args.fixed_vmax is not None:
        # With a common fixed vmax this gives every sweep panel the same
        # far-field control value.
        boundary_score = float(args.fixed_vmax)
    else:
        boundary_score = float(
            np.nanpercentile(
                observed["score"].to_numpy(dtype=float),
                args.boundary_score_percentile,
            )
        )

    # interpolation_table = add_boundary_control_points(
    #     interpolation_table,
    #     extended_xlim, extended_ylim,
    #     boundary_score,
    #     args.boundary_points_per_edge,
    # )

    interpolation_table = add_boundary_control_points(
        interpolation_table,
        extended_xlim,
        extended_ylim,
        boundary_score,
        args.boundary_points_per_edge,
    )

    interpolation_table = aggregate_interpolation_points(interpolation_table)


    # X_ext, Y_ext, Z_ext = fit_rbf_surface(
    #     interpolation_table,
    #     extended_xlim, extended_ylim,
    #     max(args.grid_x + 100, 360),
    #     max(args.grid_y + 120, 420),
    #     args.rbf_kernel,
    #     args.rbf_smoothing,
    #     args.rbf_neighbors,
    # )

    X_ext, Y_ext, Z_ext = fit_linear_smoothed_surface(
        interpolation_table,
        extended_xlim,
        extended_ylim,
        max(args.grid_x + 100, 360),
        max(args.grid_y + 120, 420),
        gaussian_sigma=args.gaussian_smoothing,
        fill_value=boundary_score,
    )
    print(
        "Interpolated Z before clipping:",
        "min =", np.nanmin(Z_ext),
        "max =", np.nanmax(Z_ext),
    )

    iy, ix = np.unravel_index(np.nanargmin(Z_ext), Z_ext.shape)

    print(
        "Minimum location:",
        "x =", X_ext[iy, ix],
        "y =", Y_ext[iy, ix],
        "Z =", Z_ext[iy, ix],
    )

    if args.rendering_mode == "mirrored":
        Z_ext = anchor_endpoint_depths(
            X_ext, Y_ext, Z_ext,
            mode0, mode1,
            args.anchor_sigma_x, args.anchor_sigma_y
        )

    mask_x = (X_ext[0, :] >= data_xlim[0]) & (X_ext[0, :] <= data_xlim[1])
    mask_y = (Y_ext[:, 0] >= data_ylim[0]) & (Y_ext[:, 0] <= data_ylim[1])

    X = X_ext[np.ix_(mask_y, mask_x)]
    Y = Y_ext[np.ix_(mask_y, mask_x)]
    Z = Z_ext[np.ix_(mask_y, mask_x)]

    # Z = mask_unsupported_regions(
    #     X,
    #     Y,
    #     Z,
    #     observed_table=observed,
    #     xlim=data_xlim,
    #     ylim=data_ylim,
    #     max_distance=0.10,
    #     fill_value=boundary_score,
    # )

    print("\nPlot configuration:")
    print(f"  score CSV:          {args.records_csv}")
    print(f"  coordinate source:  {args.coordinate_source}")
    print(f"  x column:           {x_column}")
    print(f"  y column:           {y_column}")
    print(f"  score column:       {args.score_column}")
    print(f"  score transform:    {args.score_transform}")
    print(f"  plot limits:        x={data_xlim}, y={data_ylim}")
    print(f"  diagnostic prefix:  {diagnostic_prefix}")
    print(f"  output directory:   {Path(args.output_dir).expanduser().resolve()}")
    print(f"  rendering mode:     {args.rendering_mode}")
    print(f"  only mode:          {args.only_mode}")
    print(f"  mode filter:        {mode_filter_method}")
    if args.rendering_mode == "direct":
        print("  rendering model:    observed minimum bins + endpoints + bounded cubic interpolation; no well-shaping anchor")
    else:
        print("  rendering model:    legacy mirrored local bins + endpoint anchor + bounded cubic interpolation")
    print(f"  boundary score:     {boundary_score:.6f}")

    plot_interior_only(
        X=X,
        Y=Y,
        Z=Z,
        mode0=mode0,
        mode1=mode1,
        #xlim=data_xlim,
        #ylim=data_ylim,
        xlim=plot_xlim,
        ylim=plot_ylim,
        score_label=score_label,
        coordinate_label=coordinate_label,
        output_dir=args.output_dir,
        output_stem=args.output_prefix,
        levels=args.levels,
        vmax_percentile=args.vmax_percentile,
        cmap=args.cmap,
        fixed_vmin=args.fixed_vmin,
        fixed_vmax=args.fixed_vmax,
        panel_title=args.panel_title,
        show_plots=args.show_plots,
        hline_y=args.hline_y,
        vline_x=args.vline_x,
        refline_color=args.refline_color,
        hline_color=args.hline_color,
        vline_color=args.vline_color,
        refline_width=args.refline_width,
        refline_alpha=args.refline_alpha,
        hide_all_text=args.hide_all_text,
    )

    expected_stems = [args.output_prefix]
    if not args.skip_diagnostics:
        expected_stems = [
            diagnostic_prefix + "_raw_minimum",
            diagnostic_prefix + "_sampling_counts",
            args.output_prefix,
        ]

    print("\nVerified output files:")
    for stem in expected_stems:
        for suffix in (".png", ".svg"):
            path = output_dir / f"{stem}{suffix}"
            status = "OK" if path.exists() else "MISSING"
            size = path.stat().st_size if path.exists() else 0
            print(f"  [{status}] {path} ({size} bytes)")


def main():
    args = parse_args()
    if args.rmsd_recalculate and args.rmsd_replot_csv:
        raise ValueError("Choose --rmsd-recalculate or --rmsd-replot-csv, not both.")
    panels = manuscript_panel_args(args) if args.manuscript_panels else (args,)
    for panel in panels:
        print(f"\nParameter panel: {panel.score_column}")
        if panel.plot_type in ("landscape", "both"):
            run_landscape(panel)
        if panel.plot_type in ("rmsd", "both"):
            run_rmsd(panel)


if __name__ == "__main__":
    main()
