# -*- coding: utf-8 -*-
"""Run external/alignment alignment system from project root."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ALIGN_DIR = ROOT / "external" / "alignment"

if not ALIGN_DIR.exists():
    raise FileNotFoundError(f"alignment folder not found: {ALIGN_DIR}")

os.chdir(ALIGN_DIR)
sys.path.insert(0, str(ALIGN_DIR))

from alignment_core import main

if __name__ == "__main__":
    main()
