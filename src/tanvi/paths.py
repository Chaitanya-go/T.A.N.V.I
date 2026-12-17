"""Single source of truth for filesystem anchors. Never derive paths from os.getcwd()."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # src/tanvi/paths.py -> project root
DATA_DIR = PROJECT_ROOT / "data"
CONFIG_DIR = PROJECT_ROOT / "config"
