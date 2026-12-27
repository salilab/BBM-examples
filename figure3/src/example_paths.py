"""Default input and output locations for Figure 3."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "figure3"
OUTPUT_DIR = ROOT / "output" / "figure3"
CURVED_PATH_DIR = OUTPUT_DIR / "1gp2_mode0_to_mode1_curved_paths"
