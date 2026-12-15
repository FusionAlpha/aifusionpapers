"""Paths shared by the paper examples. Set MGK0D_DATA to a working copy for recomputation."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("MGK0D_DATA", ROOT / "data")).resolve()
