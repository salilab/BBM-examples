#!/usr/bin/env python

"""Generate the 2D BBM score-driven double-well contour from scored models.

The contour uses the minimum observed BBM score per radial bin, mirrored
local neighborhoods around the two native endpoints, and RBF interpolation.
By default, scores are displayed as log(1 + Delta BBM score), with the lower
native endpoint score as the reference.

Negative translation or rotation coordinates and angles above 180 degrees
are mirrored visualization extensions, not measured BBM radial poses.
The original nonnegative BBM domain is outlined on the contour.

Run from the figure4 directory:
    python src/PlotBBMScoreDrivenDoubleWell2D_cleaned.py \
        --mode0-radius-x 8 --mode0-radius-y 18 --mode1-step 12

Input:
    bbm_score_qt_records_curvedpaths.csv

Outputs (default: output/panel-4C/):
    BBM_score_driven_double_well_contour.png
    BBM_score_driven_double_well_contour.svg
    BBM_score_driven_double_well_grid.csv
    BBM_score_driven_double_well_interpolation_points.csv

The grid contains interpolated scores before visualization-only clipping.
The interpolation-point table documents the observed, mirrored and boundary
control points used to construct the contour.
"""

import argparse
import os
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# Plot font sizes
# ============================================================
FONT_SIZE_BASE = 18
FONT_SIZE_TITLE = 22
FONT_SIZE_AXIS_LABEL = 20
FONT_SIZE_TICK = 18
FONT_SIZE_LEGEND = 16
FONT_SIZE_COLORBAR_LABEL = 18
FONT_SIZE_COLORBAR_TICK = 16

plt.rcParams.update({
    "font.size": FONT_SIZE_BASE,
    "axes.titlesize": FONT_SIZE_TITLE,
    "axes.labelsize": FONT_SIZE_AXIS_LABEL,
    "xtick.labelsize": FONT_SIZE_TICK,
    "ytick.labelsize": FONT_SIZE_TICK,
    "legend.fontsize": FONT_SIZE_LEGEND,
})

from scipy.interpolate import RBFInterpolator


# ============================================================
# Defaults
# ============================================================

from example_paths import DATA_DIR, OUTPUT_DIR


DEFAULT_RECORDS_CSV = str(DATA_DIR / "bbm_score_qt_records_curvedpaths.csv")
DEFAULT_COORDINATE_SOURCE = "bbm"
# "log" now means log(1 + Delta BBM score), not log(raw BBM score).
# "none" means Delta BBM score without compression.
DEFAULT_SCORE_TRANSFORM = "log"

DEFAULT_OUTPUT_PREFIX = str(OUTPUT_DIR / "panel-4C" / "BBM_score_driven_double_well")

# Original BBM radial domain.
DEFAULT_DATA_XLIM = (0.0, 80.0)
DEFAULT_DATA_YLIM = (0.0, 180.0)

# Extended visualization domain.
DEFAULT_PLOT_XLIM = (-18.0, 80.0)
DEFAULT_PLOT_YLIM = (-35.0, 205.0)

# Binning of the actual scored models.
DEFAULT_N_BINS_X = 33
DEFAULT_N_BINS_Y = 37

# Local neighborhoods copied around the mode centers.
DEFAULT_MODE0_RADIUS_X_A = 16.0
DEFAULT_MODE0_RADIUS_Y_DEG = 38.0

DEFAULT_MODE1_RADIUS_X_A = 15.0
DEFAULT_MODE1_RADIUS_Y_DEG = 32.0

# Smooth scattered-data interpolation.
DEFAULT_RBF_KERNEL = "thin_plate_spline"
DEFAULT_RBF_SMOOTHING = 0.20
DEFAULT_RBF_NEIGHBORS = 100

# Fine output grid.
DEFAULT_GRID_X = 360
DEFAULT_GRID_Y = 420

# Local anchor corrections preserve the exact endpoint depths.
DEFAULT_ANCHOR_SIGMA_X_A = 4.0
DEFAULT_ANCHOR_SIGMA_Y_DEG = 10.0

# Boundary control prevents uncontrolled low-score extrapolation at corners.
DEFAULT_BOUNDARY_SCORE_PERCENTILE = 92.0
DEFAULT_BOUNDARY_POINTS_PER_EDGE = 40

DEFAULT_CONTOUR_LEVELS = 90

DEFAULT_COLORMAP = "magma"


# ============================================================
# Input helpers
# ============================================================

def parse_bool_series(series):
    """Convert common CSV representations to booleans."""
    if series.dtype == bool:
        return series.copy()

    text = series.astype(str).str.strip().str.lower()
    return text.isin({"true", "1", "1.0", "yes", "y"})


def load_score_records(
    records_csv,
    coordinate_source,
    score_transform,
):
    """Load and validate score records."""
    if not os.path.exists(records_csv):
        raise FileNotFoundError(
            f"Could not find score CSV: {records_csv}"
        )

    df = pd.read_csv(records_csv)
    print(f"Loaded {len(df)} rows from {records_csv}")

    if coordinate_source == "bbm":
        x_column = "bbm_t_dev"
        y_column = "bbm_rot_angle_deg"
        coordinate_label = "BBM internal radial pose"
    elif coordinate_source == "plot":
        x_column = "t_dev"
        y_column = "rot_angle_deg"
        coordinate_label = "chain-A radial pose"
    else:
        raise ValueError(
            f"Unsupported coordinate source: {coordinate_source}"
        )

    required = ["score", x_column, y_column]
    missing = [column for column in required if column not in df.columns]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    for column in required:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.replace([np.inf, -np.inf], np.nan)
    n_before = len(df)
    df = df.dropna(subset=required).copy()
    if len(df) != n_before:
        print(f"WARNING: excluded {n_before - len(df)} records with nonfinite score or pose.")

    if df.empty:
        raise RuntimeError(
            "No finite scored records remain. If bbm_t_dev is NaN, use the "
            "fixed scorer or fixed radial plotter to reconstruct it."
        )

    # Keep raw BBM scores at load time. Endpoint modes are identified first,
    # then all scores are referenced to the endpoint minimum in
    # apply_relative_score_transform().
    df["score_plot"] = df["score"].to_numpy(dtype=float)

    df["plot_x"] = df[x_column].to_numpy(dtype=float)
    df["plot_y"] = df[y_column].to_numpy(dtype=float)

    return (
        df,
        x_column,
        y_column,
        coordinate_label,
    )


# ============================================================
# Endpoint identification
# ============================================================

def endpoint_subset(df, mode):
    """Return manifest endpoint rows, accepting both mode1 and mode68 names."""
    names = ("mode0",) if mode == "mode0" else ("mode1", "mode68")
    mask = pd.Series(False, index=df.index)
    for name in names:
        for prefix in ("path_", "path_path_", ""):
            column = f"{prefix}is_{name}_endpoint"
            if column in df.columns:
                mask |= parse_bool_series(df[column])
    return df.loc[mask].copy()


def filename_endpoint_subsets(df, mode1_step=None):
    """Identify endpoints from path_<id>_step_<step>.pdb.

    Infer the terminal step only if every numbered path is complete and has
    the same step range starting at zero. With an explicit terminal step,
    missing rows are reported and only paths with both endpoints are used.
    """
    if "pdb_file" not in df.columns:
        return None

    filenames = df["pdb_file"].astype(str).map(
        lambda value: value.replace(chr(92), "/").rsplit("/", 1)[-1]
    )
    parsed = filenames.str.extract(
        r"^path_(?P<path_id>\d+)_step_(?P<step>\d+)\.pdb$",
        flags=re.IGNORECASE,
    )
    matched = parsed.notna().all(axis=1)
    if not matched.any():
        return None
    if not matched.all():
        raise RuntimeError(
            f"Only {matched.sum()}/{len(df)} PDB filenames follow the curved-path "
            "naming convention. Check the input CSV before identifying endpoints."
        )

    parsed = parsed.astype(int)
    if parsed.duplicated().any():
        raise RuntimeError("Duplicate path/step records in the score CSV.")

    steps_by_path = parsed.groupby("path_id")["step"].apply(set)
    maximum = int(parsed["step"].max())
    if mode1_step is None:
        expected = set(range(maximum + 1))
        complete = steps_by_path.map(lambda values: values == expected)
        if maximum <= 0 or not complete.all():
            raise RuntimeError(
                "Cannot safely infer the final step from incomplete paths. "
                "Specify the known terminal step with --mode1-step (12 for "
                "the 13-step curved paths)."
            )
        terminal_step = maximum
    else:
        terminal_step = int(mode1_step)
        if terminal_step <= 0 or terminal_step < maximum:
            raise ValueError(
                f"Invalid terminal step {terminal_step}; the CSV contains step {maximum}. "
                "Use the actual final step of the generator."
            )

    complete_endpoints = steps_by_path.map(lambda steps: 0 in steps and terminal_step in steps)
    paired_ids = complete_endpoints.index[complete_endpoints]
    if len(paired_ids) == 0:
        raise RuntimeError(
            f"No paths contain both step 0 and step {terminal_step}. "
            "Check the PDB names, CSV and --mode1-step."
        )
    if len(paired_ids) < len(steps_by_path):
        warnings.warn(
            f"Only {len(paired_ids)}/{len(steps_by_path)} paths have both endpoints. "
            "Using those paths to identify the modes; all finite scores remain "
            "available for plotting."
        )

    paired = parsed["path_id"].isin(paired_ids)
    start = df.loc[paired & (parsed["step"] == 0)].copy()
    end = df.loc[paired & (parsed["step"] == terminal_step)].copy()

    print(f"Numbered paths: {len(steps_by_path)}")
    print(f"Endpoint steps: mode0=000, mode1={terminal_step:03d}")
    print(f"Paths with both endpoint records: {len(paired_ids)}")
    return start, end, terminal_step


def make_mode(subset, label, source):
    """Summarize the actual scored endpoint records."""
    if subset.empty:
        raise RuntimeError(f"No endpoint records for {label}.")
    best = subset.loc[subset["score"].idxmin()]
    x = float(np.median(subset["plot_x"]))
    y = float(np.median(subset["plot_y"]))
    x_span = float(subset["plot_x"].max() - subset["plot_x"].min())
    y_span = float(subset["plot_y"].max() - subset["plot_y"].min())
    score_span = float(subset["score"].max() - subset["score"].min())

    if x_span > 0.1 or y_span > 0.1:
        warnings.warn(
            f"{label} endpoints differ by up to {x_span:.3f} Å and "
            f"{y_span:.3f} degrees in radial coordinates. "
            "Using the coordinates of the lowest-scoring actual endpoint "
            "rather than combining a median pose with a different score."
        )
        x, y = float(best["plot_x"]), float(best["plot_y"])

    return {
        "label": label,
        "x": x,
        "y": y,
        "score_plot": float(best["score"]),
        "score_raw": float(best["score"]),
        "count": int(len(subset)),
        "source": source,
        "pdb_file": str(best.get("pdb_file", "(unavailable)")),
        "x_span": x_span,
        "y_span": y_span,
        "score_span": score_span,
    }


def identify_modes(df, mode1_step=None):
    """Use known path endpoints, not a low-score heuristic, for both wells."""
    flagged0 = endpoint_subset(df, "mode0")
    flagged1 = endpoint_subset(df, "mode1")
    print(f"Manifest endpoint flags: mode0={len(flagged0)}, mode1={len(flagged1)}")

    numbered = filename_endpoint_subsets(df, mode1_step)
    if numbered is not None:
        subset0, subset1, terminal_step = numbered
        # Reject contradictory manifest flags instead of silently swapping modes.
        # Check flags against step numbers, not the smaller paired subset, so
        # a missing counterpart does not make a correctly flagged row invalid.
        for flagged, step, label in (
            (flagged0, 0, "mode0"), (flagged1, terminal_step, "mode1"),
        ):
            if not flagged.empty:
                names = flagged["pdb_file"].astype(str)
                correct = names.str.contains(
                    rf"_step_0*{step}\.pdb$", regex=True, case=False
                )
                if not correct.all():
                    raise RuntimeError(
                        f"Manifest {label} flags contradict the filename endpoint step {step}. "
                        "Verify the generator or manifest before plotting."
                    )
        mode0 = make_mode(subset0, "mode0", "filename step 000")
        mode1 = make_mode(subset1, "mode1", f"filename step {terminal_step:03d}")
    else:
        if flagged0.empty or flagged1.empty:
            raise RuntimeError(
                "Cannot identify both native endpoints: no numbered path PDB "
                "filenames and missing manifest flags. Supply the correct CSV "
                "or manifest; do not infer native modes from low scores."
            )
        if mode1_step is not None:
            warnings.warn("--mode1-step ignored: using explicit manifest flags.")
        if not flagged0.index.intersection(flagged1.index).empty:
            raise RuntimeError("The same record is marked as both native endpoints.")
        mode0 = make_mode(flagged0, "mode0", "manifest")
        mode1 = make_mode(flagged1, "mode1", "manifest")

    print("\nObserved endpoint wells:")
    for mode in (mode0, mode1):
        print(
            f"  {mode['label']}: x={mode['x']:.6f}, "
            f"y={mode['y']:.6f}, raw score={mode['score_raw']:.6f}, "
            f"records={mode['count']}, source={mode['source']}"
        )
        print(
            f"    endpoint spread: x={mode['x_span']:.6g} Å, "
            f"y={mode['y_span']:.6g} deg, score={mode['score_span']:.6g}; "
            f"best record={mode['pdb_file']}"
        )
    if abs(mode0["x"]) > 0.1 or abs(mode0["y"]) > 0.1:
        warnings.warn(
            "Mode0 is not close to the radial origin. Verify the native "
            "reference and endpoint geometry before interpreting the plot."
        )
    if np.isclose(mode0["x"], mode1["x"], rtol=0, atol=1e-6) and np.isclose(
        mode0["y"], mode1["y"], rtol=0, atol=1e-6
    ):
        raise RuntimeError("The native endpoints coincide in the selected radial coordinates; "
                           "a separated two-well plot cannot be justified.")
    return mode0, mode1


def apply_relative_score_transform(
    df,
    mode0,
    mode1,
    score_transform,
    negative_tolerance=1e-6,
    score_reference="endpoint-min",
):
    """
    Convert raw BBM scores to a reference-relative energy.

    The reference is the lower of the two observed endpoint-mode scores:

        Delta S_BBM = S_BBM - S_reference

    For visualization:
        score_transform == "none":
            score_plot = Delta S_BBM

        score_transform == "log":
            score_plot = log(1 + Delta S_BBM)

    This preserves a zero baseline at the preferred endpoint mode while
    compressing the large dynamic range of the raw BBM score landscape.
    Alternatively, with score_reference="global-min", use the lowest
    recorded score and retain nonzero endpoint depths when appropriate.
    """
    raw_scores = df["score"].to_numpy(dtype=float)
    endpoint_minimum = float(min(mode0["score_raw"], mode1["score_raw"]))
    if score_reference == "endpoint-min":
        reference_score = endpoint_minimum
    elif score_reference == "global-min":
        reference_score = float(raw_scores.min())
    else:
        raise ValueError(f"Unknown score reference: {score_reference}")
    delta_scores = raw_scores - reference_score

    min_delta = float(np.nanmin(delta_scores))
    if min_delta < -negative_tolerance:
        n_below = int(np.sum(delta_scores < -negative_tolerance))
        raise ValueError(
            f"{n_below} scored models lie below the endpoint reference score "
            f"{reference_score:.6f}. Minimum Delta BBM score is "
            f"{min_delta:.6f}. Inspect the scores before forcing the endpoint "
            "modes to zero. If those lower-scoring models are valid, rerun "
            "with --score-reference global-min to preserve the actual score "
            "differences without clipping negative measured values."
        )

    # Remove only tiny floating-point negatives.
    delta_scores = np.maximum(delta_scores, 0.0)
    df = df.copy()
    df["score_delta"] = delta_scores

    if score_transform == "log":
        df["score_plot"] = np.log1p(delta_scores)
        score_label = r"$\log(1+\Delta S_{\mathrm{BBM}})$"
    elif score_transform == "none":
        df["score_plot"] = delta_scores
        score_label = r"$\Delta S_{\mathrm{BBM}}$"
    else:
        raise ValueError(
            "score_transform must be 'log' or 'none'."
        )

    for mode in (mode0, mode1):
        mode_delta = max(float(mode["score_raw"]) - reference_score, 0.0)
        mode["score_delta"] = mode_delta
        mode["score_plot"] = (
            float(np.log1p(mode_delta))
            if score_transform == "log"
            else mode_delta
        )

    print("\nRelative BBM score transformation:")
    print(f"  reference score ({score_reference}): {reference_score:.6f}")
    print(
        f"  Delta BBM score range:    "
        f"{df['score_delta'].min():.6f} to {df['score_delta'].max():.6f}"
    )
    print(
        f"  displayed score range:    "
        f"{df['score_plot'].min():.6f} to {df['score_plot'].max():.6f}"
    )
    for mode in (mode0, mode1):
        print(
            f"  {mode['label']}: raw={mode['score_raw']:.6f}, "
            f"Delta={mode['score_delta']:.6f}, "
            f"displayed={mode['score_plot']:.6f}"
        )

    return df, mode0, mode1, score_label, reference_score


# ============================================================
# Minimum score binning
# ============================================================

def build_minimum_bin_table(
    df,
    data_xlim,
    data_ylim,
    n_bins_x,
    n_bins_y,
):
    """Keep the minimum score in each occupied actual-data bin."""
    x_edges = np.linspace(
        data_xlim[0], data_xlim[1], n_bins_x + 1
    )
    y_edges = np.linspace(
        data_ylim[0], data_ylim[1], n_bins_y + 1
    )

    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])

    minimum = np.full(
        (n_bins_y, n_bins_x),
        np.nan,
        dtype=float,
    )
    counts = np.zeros(
        (n_bins_y, n_bins_x),
        dtype=int,
    )

    x = df["plot_x"].to_numpy(dtype=float)
    y = df["plot_y"].to_numpy(dtype=float)
    score = df["score_plot"].to_numpy(dtype=float)

    in_range = (
        (x >= data_xlim[0])
        & (x <= data_xlim[1])
        & (y >= data_ylim[0])
        & (y <= data_ylim[1])
    )

    x = x[in_range]
    y = y[in_range]
    score = score[in_range]

    x_bin = np.searchsorted(
        x_edges, x, side="right"
    ) - 1
    y_bin = np.searchsorted(
        y_edges, y, side="right"
    ) - 1

    x_bin = np.clip(x_bin, 0, n_bins_x - 1)
    y_bin = np.clip(y_bin, 0, n_bins_y - 1)

    for ix, iy, value in zip(x_bin, y_bin, score):
        counts[iy, ix] += 1

        if np.isnan(minimum[iy, ix]) or value < minimum[iy, ix]:
            minimum[iy, ix] = value

    rows = []

    for iy, y_center in enumerate(y_centers):
        for ix, x_center in enumerate(x_centers):
            if not np.isfinite(minimum[iy, ix]):
                continue

            rows.append({
                "x": float(x_center),
                "y": float(y_center),
                "score": float(minimum[iy, ix]),
                "count": int(counts[iy, ix]),
                "source": "observed_bin",
                "source_mode": "",
            })

    table = pd.DataFrame(rows)

    if table.empty:
        raise RuntimeError("No occupied score bins were found.")

    print(
        f"\nObserved minimum-score bins: {len(table)} "
        f"of {n_bins_x * n_bins_y}"
    )

    return table


# ============================================================
# Mirrored visualization points
# ============================================================

def elliptical_local_subset(
    table,
    mode,
    radius_x,
    radius_y,
):
    """Return observed bins inside one local elliptical neighborhood."""
    radius2 = (
        ((table["x"] - mode["x"]) / radius_x) ** 2
        + ((table["y"] - mode["y"]) / radius_y) ** 2
    )
    return table.loc[radius2 <= 1.0].copy()


def mirror_local_points(
    observed_table,
    mode,
    radius_x,
    radius_y,
):
    """
    Reflect actual local BBM minimum scores into all four local quadrants.

    The reflected scores are visualization points, not independently scored
    structures.
    """
    local = elliptical_local_subset(
        observed_table,
        mode,
        radius_x,
        radius_y,
    )

    if local.empty:
        warnings.warn(
            f"No occupied bins found near {mode['label']}."
        )
        return pd.DataFrame(
            columns=["x", "y", "score", "count", "source", "source_mode"]
        )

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

    result = pd.DataFrame(reflected)

    print(
        f"  {mode['label']}: mirrored {len(local)} local observed bins "
        f"into {len(result)} interpolation points"
    )

    return result


def add_boundary_control_points(
    table,
    plot_xlim,
    plot_ylim,
    score_value,
    n_per_edge,
):
    """
    Add high-score boundary controls to stabilize RBF extrapolation.
    """
    x_values = np.linspace(
        plot_xlim[0], plot_xlim[1], n_per_edge
    )
    y_values = np.linspace(
        plot_ylim[0], plot_ylim[1], n_per_edge
    )

    rows = []

    for x in x_values:
        rows.append({
            "x": float(x),
            "y": float(plot_ylim[0]),
            "score": float(score_value),
            "count": 0,
            "source": "boundary_control",
            "source_mode": "",
        })
        rows.append({
            "x": float(x),
            "y": float(plot_ylim[1]),
            "score": float(score_value),
            "count": 0,
            "source": "boundary_control",
            "source_mode": "",
        })

    for y in y_values[1:-1]:
        rows.append({
            "x": float(plot_xlim[0]),
            "y": float(y),
            "score": float(score_value),
            "count": 0,
            "source": "boundary_control",
            "source_mode": "",
        })
        rows.append({
            "x": float(plot_xlim[1]),
            "y": float(y),
            "score": float(score_value),
            "count": 0,
            "source": "boundary_control",
            "source_mode": "",
        })

    return pd.concat(
        [table, pd.DataFrame(rows)],
        ignore_index=True,
    )


def aggregate_interpolation_points(table):
    """
    Resolve duplicate x/y locations by retaining the minimum score.
    """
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
            source=("source", lambda values: "|".join(sorted(set(values)))),
            source_mode=(
                "source_mode",
                lambda values: "|".join(
                    sorted(set(value for value in values if value))
                ),
            ),
        )
    )

    return grouped[
        ["x", "y", "score", "count", "source", "source_mode"]
    ]


# ============================================================
# Interpolation
# ============================================================

def fit_rbf_surface(
    interpolation_table,
    plot_xlim,
    plot_ylim,
    grid_x,
    grid_y,
    kernel,
    smoothing,
    neighbors,
):
    """Fit and evaluate the smooth score surface."""
    points = interpolation_table[
        ["x", "y"]
    ].to_numpy(dtype=float)
    values = interpolation_table[
        "score"
    ].to_numpy(dtype=float)

    if len(points) < 10:
        raise RuntimeError(
            "Too few interpolation points."
        )

    neighbor_count = None
    if neighbors is not None and neighbors > 0:
        neighbor_count = min(int(neighbors), len(points))

    interpolator = RBFInterpolator(
        points,
        values,
        kernel=kernel,
        smoothing=float(smoothing),
        neighbors=neighbor_count,
    )

    x = np.linspace(
        plot_xlim[0], plot_xlim[1], grid_x
    )
    y = np.linspace(
        plot_ylim[0], plot_ylim[1], grid_y
    )

    X, Y = np.meshgrid(x, y)
    query = np.column_stack(
        [X.ravel(), Y.ravel()]
    )

    Z = interpolator(query).reshape(X.shape)

    return X, Y, Z


def gaussian_2d(X, Y, x0, y0, sigma_x, sigma_y):
    """Local Gaussian anchor function."""
    return np.exp(
        -0.5 * (
            ((X - x0) / sigma_x) ** 2
            + ((Y - y0) / sigma_y) ** 2
        )
    )


def nearest_grid_value(X, Y, Z, x, y):
    """Return nearest grid value at a specified coordinate."""
    ix = int(np.argmin(np.abs(X[0, :] - x)))
    iy = int(np.argmin(np.abs(Y[:, 0] - y)))
    return float(Z[iy, ix])


def anchor_endpoint_depths(
    X,
    Y,
    Z,
    mode0,
    mode1,
    sigma_x,
    sigma_y,
):
    """
    Correct the interpolated surface locally so exact endpoint depths match
    their observed scores.
    """
    result = Z.copy()

    for mode in (mode0, mode1):
        current = nearest_grid_value(
            X, Y, result, mode["x"], mode["y"]
        )
        correction = mode["score_plot"] - current

        anchor = gaussian_2d(
            X,
            Y,
            mode["x"],
            mode["y"],
            sigma_x,
            sigma_y,
        )

        result = result + correction * anchor

    return result


# ============================================================
# Outputs
# ============================================================

def save_grid_csv(X, Y, Z, out_csv):
    """Save the interpolated surface grid."""
    pd.DataFrame({
        "translation_coordinate_A": X.ravel(),
        "rotation_coordinate_deg": Y.ravel(),
        "interpolated_score": Z.ravel(),
    }).to_csv(out_csv, index=False)

    print(f"Saved {out_csv}")


def draw_modes_2d(ax, mode0, mode1):
    """Draw observed endpoint positions."""
    for mode in (mode0, mode1):
        ax.scatter(
            mode["x"],
            mode["y"],
            marker="*",
            s=330,
            facecolor="white",
            edgecolor="black",
            linewidth=1.5,
            label=(
                f"{mode['label']}: "
                f"Delta BBM score={mode['score_delta']:.2f}"
            ),
            zorder=20,
        )


def prepare_surface_for_plot(Z, label="interpolated surface"):
    """
    Enforce the physical zero floor only for visualization.

    RBF interpolation can undershoot slightly below zero even when all input
    Delta scores are nonnegative. Small negative values are clipped to zero.
    Large undershoot is reported explicitly because it may indicate an
    interpolation artifact that should be inspected.
    """
    Z_plot = np.asarray(Z, dtype=float).copy()

    zmin = float(np.nanmin(Z_plot))
    zmax = float(np.nanmax(Z_plot))
    n_negative = int(np.sum(Z_plot < 0.0))

    print(
        f"\n{label}: min={zmin:.6f}, max={zmax:.6f}, "
        f"negative grid cells={n_negative}"
    )

    if zmin < -0.05:
        warnings.warn(
            f"{label} undershot below zero to {zmin:.6f}. "
            "The displayed surface will be clipped at zero, but inspect the "
            "interpolation if a new dark basin appears away from either mode."
        )

    Z_plot = np.maximum(Z_plot, 0.0)
    return Z_plot


def plot_contour(
    X,
    Y,
    Z,
    mode0,
    mode1,
    data_xlim,
    data_ylim,
    score_label,
    coordinate_label,
    output_prefix,
    contour_levels,
    cmap,
):
    """Plot the data-driven mirrored 2D surface."""
    fig, ax = plt.subplots(figsize=(9.2, 7.4))

    Z_plot = prepare_surface_for_plot(
        Z,
        label="Contour interpolation surface",
    )

    vmax = float(np.nanpercentile(Z_plot, 98.0))
    if vmax <= 0.0:
        vmax = 1.0

    levels = np.linspace(
        0.0,
        vmax,
        contour_levels,
    )

    contour = ax.contourf(
        X,
        Y,
        Z_plot,
        levels=levels,
        cmap=cmap,
        vmin=0.0,
        vmax=vmax,
        extend="max",
    )

    ax.contour(
        X,
        Y,
        Z_plot,
        levels=np.linspace(levels[0], levels[-1], 12),
        colors="black",
        linewidths=0.35,
        alpha=0.25,
    )

    colorbar = fig.colorbar(
        contour,
        ax=ax,
        pad=0.03,
    )
    colorbar.set_label(
        f"Minimum {score_label} per radial bin",
        fontsize=FONT_SIZE_COLORBAR_LABEL,
    )
    colorbar.ax.tick_params(labelsize=FONT_SIZE_COLORBAR_TICK)

    draw_modes_2d(ax, mode0, mode1)

    # Outline the literal, nonnegative BBM radial domain.
    rectangle_x = [
        data_xlim[0], data_xlim[1],
        data_xlim[1], data_xlim[0],
        data_xlim[0],
    ]
    rectangle_y = [
        data_ylim[0], data_ylim[0],
        data_ylim[1], data_ylim[1],
        data_ylim[0],
    ]
    ax.plot(
        rectangle_x,
        rectangle_y,
        linestyle="--",
        linewidth=1.3,
        color="black",
        alpha=0.75,
        label="Original BBM radial domain",
    )

    ax.set_xlabel(
        "Translation coordinate relative to mode0 (Å)",
        fontsize=FONT_SIZE_AXIS_LABEL,
    )
    ax.set_ylabel(
        "Rotation-angle coordinate relative to mode0 (degrees)",
        fontsize=FONT_SIZE_AXIS_LABEL,
    )
    ax.set_title(
        "Data-driven mirrored extension of the BBM score landscape\n"
        f"Coordinates: {coordinate_label}",
        fontsize=FONT_SIZE_TITLE,
    )
    ax.tick_params(
        axis="both",
        which="major",
        labelsize=FONT_SIZE_TICK,
    )
    ax.legend(
        loc="lower right",
        frameon=True,
        fontsize=FONT_SIZE_LEGEND,
    )

    fig.tight_layout()
    fig.savefig(output_prefix + "_contour.png", dpi=300)
    fig.savefig(output_prefix + "_contour.svg")
    plt.show()
    plt.close(fig)

    print(f"Saved {output_prefix}_contour.png")
    print(f"Saved {output_prefix}_contour.svg")


# ============================================================
# CLI
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Create rounded 2D two-well visualizations using actual "
            "BBM scores plus explicitly mirrored local endpoint data."
        )
    )

    parser.add_argument(
        "--records-csv",
        default=DEFAULT_RECORDS_CSV,
    )
    parser.add_argument(
        "--coordinate-source",
        choices=["bbm", "plot"],
        default=DEFAULT_COORDINATE_SOURCE,
    )
    parser.add_argument(
        "--score-transform",
        choices=["log", "none"],
        default=DEFAULT_SCORE_TRANSFORM,
        help=(
            "Score shown in the landscape. 'log' plots "
            "log(1 + Delta BBM score); 'none' plots Delta BBM score directly."
        ),
    )
    parser.add_argument(
        "--mode1-step",
        type=int,
        default=None,
        help="Known final numbered path step (12 for 13-step paths); inferred "
             "for complete uniform paths if omitted.",
    )
    parser.add_argument(
        "--score-reference",
        choices=["endpoint-min", "global-min"],
        default="endpoint-min",
        help="Default: lower native endpoint score. Use global-min if a valid "
             "sampled model scores below both endpoints.",
    )
    parser.add_argument(
        "--output-prefix",
        default=DEFAULT_OUTPUT_PREFIX,
    )

    parser.add_argument(
        "--data-xmax",
        type=float,
        default=DEFAULT_DATA_XLIM[1],
    )
    parser.add_argument(
        "--data-ymax",
        type=float,
        default=DEFAULT_DATA_YLIM[1],
    )

    parser.add_argument(
        "--xmin",
        type=float,
        default=DEFAULT_PLOT_XLIM[0],
    )
    parser.add_argument(
        "--xmax",
        type=float,
        default=DEFAULT_PLOT_XLIM[1],
    )
    parser.add_argument(
        "--ymin",
        type=float,
        default=DEFAULT_PLOT_YLIM[0],
    )
    parser.add_argument(
        "--ymax",
        type=float,
        default=DEFAULT_PLOT_YLIM[1],
    )

    parser.add_argument(
        "--n-bins-x",
        type=int,
        default=DEFAULT_N_BINS_X,
    )
    parser.add_argument(
        "--n-bins-y",
        type=int,
        default=DEFAULT_N_BINS_Y,
    )

    parser.add_argument(
        "--mode0-radius-x",
        type=float,
        default=DEFAULT_MODE0_RADIUS_X_A,
    )
    parser.add_argument(
        "--mode0-radius-y",
        type=float,
        default=DEFAULT_MODE0_RADIUS_Y_DEG,
    )
    parser.add_argument(
        "--mode1-radius-x",
        type=float,
        default=DEFAULT_MODE1_RADIUS_X_A,
    )
    parser.add_argument(
        "--mode1-radius-y",
        type=float,
        default=DEFAULT_MODE1_RADIUS_Y_DEG,
    )

    parser.add_argument(
        "--rbf-kernel",
        default=DEFAULT_RBF_KERNEL,
    )
    parser.add_argument(
        "--rbf-smoothing",
        type=float,
        default=DEFAULT_RBF_SMOOTHING,
    )
    parser.add_argument(
        "--rbf-neighbors",
        type=int,
        default=DEFAULT_RBF_NEIGHBORS,
    )

    parser.add_argument(
        "--grid-x",
        type=int,
        default=DEFAULT_GRID_X,
    )
    parser.add_argument(
        "--grid-y",
        type=int,
        default=DEFAULT_GRID_Y,
    )

    parser.add_argument(
        "--anchor-sigma-x",
        type=float,
        default=DEFAULT_ANCHOR_SIGMA_X_A,
    )
    parser.add_argument(
        "--anchor-sigma-y",
        type=float,
        default=DEFAULT_ANCHOR_SIGMA_Y_DEG,
    )

    parser.add_argument(
        "--boundary-score-percentile",
        type=float,
        default=DEFAULT_BOUNDARY_SCORE_PERCENTILE,
    )
    parser.add_argument(
        "--boundary-points-per-edge",
        type=int,
        default=DEFAULT_BOUNDARY_POINTS_PER_EDGE,
    )

    parser.add_argument(
        "--contour-levels",
        type=int,
        default=DEFAULT_CONTOUR_LEVELS,
    )
    parser.add_argument(
        "--cmap",
        default=DEFAULT_COLORMAP,
    )

    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.output_prefix)), exist_ok=True)

    data_xlim = (0.0, float(args.data_xmax))
    data_ylim = (0.0, float(args.data_ymax))

    plot_xlim = (float(args.xmin), float(args.xmax))
    plot_ylim = (float(args.ymin), float(args.ymax))

    (
        df,
        x_column,
        y_column,
        coordinate_label,
    ) = load_score_records(
        args.records_csv,
        args.coordinate_source,
        args.score_transform,
    )

    # Identify the two endpoint modes from the raw BBM score records first.
    mode0, mode1 = identify_modes(df, args.mode1_step)

    # Then convert all scores to the same reference-relative quantity used
    # conceptually in the RMSD funnel panel.
    (
        df,
        mode0,
        mode1,
        score_label,
        reference_score,
    ) = apply_relative_score_transform(
        df,
        mode0,
        mode1,
        args.score_transform,
        score_reference=args.score_reference,
    )

    observed = build_minimum_bin_table(
        df,
        data_xlim,
        data_ylim,
        args.n_bins_x,
        args.n_bins_y,
    )

    print("\nConstructing mirrored local score neighborhoods:")

    mirror0 = mirror_local_points(
        observed,
        mode0,
        args.mode0_radius_x,
        args.mode0_radius_y,
    )

    mirror1 = mirror_local_points(
        observed,
        mode1,
        args.mode1_radius_x,
        args.mode1_radius_y,
    )

    interpolation_table = pd.concat(
        [observed, mirror0, mirror1],
        ignore_index=True,
    )

    boundary_score = float(
        np.nanpercentile(
            observed["score"].to_numpy(dtype=float),
            args.boundary_score_percentile,
        )
    )

    interpolation_table = add_boundary_control_points(
        interpolation_table,
        plot_xlim,
        plot_ylim,
        boundary_score,
        args.boundary_points_per_edge,
    )

    interpolation_table = aggregate_interpolation_points(
        interpolation_table
    )

    interpolation_points_csv = (
        args.output_prefix
        + "_interpolation_points.csv"
    )
    interpolation_table.to_csv(
        interpolation_points_csv,
        index=False,
    )
    print(f"Saved {interpolation_points_csv}")
    print(
        f"Total unique interpolation points: "
        f"{len(interpolation_table)}"
    )

    X, Y, Z = fit_rbf_surface(
        interpolation_table,
        plot_xlim,
        plot_ylim,
        args.grid_x,
        args.grid_y,
        args.rbf_kernel,
        args.rbf_smoothing,
        args.rbf_neighbors,
    )

    Z = anchor_endpoint_depths(
        X,
        Y,
        Z,
        mode0,
        mode1,
        args.anchor_sigma_x,
        args.anchor_sigma_y,
    )

    grid_csv = args.output_prefix + "_grid.csv"
    save_grid_csv(X, Y, Z, grid_csv)

    print("\nPlot information:")
    print(f"  score input:        {args.records_csv}")
    print(f"  score transform:    {args.score_transform}")
    print(f"  reference score:    {reference_score:.6f}")
    print(f"  coordinate columns: {x_column}, {y_column}")
    print(f"  original domain:    x={data_xlim}, y={data_ylim}")
    print(f"  extended domain:    x={plot_xlim}, y={plot_ylim}")
    print(
        "  interpretation: reflected values outside the original domain "
        "are visualization extrapolations"
    )

    plot_contour(
        X,
        Y,
        Z,
        mode0,
        mode1,
        data_xlim,
        data_ylim,
        score_label,
        coordinate_label,
        args.output_prefix,
        args.contour_levels,
        args.cmap,
    )


if __name__ == "__main__":
    main()
