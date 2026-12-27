"""Default input and output locations for Figure 4."""

import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "figure4"
OUTPUT_DIR = ROOT / "output" / "figure4"
CURVED_PATH_DIR = OUTPUT_DIR / "1gp2_mode0_to_mode1_curved_paths"
PARAMETER_DIR = Path(os.environ.get("BBM_PARAMETER_DIR", DATA_DIR))
