# -*- coding: utf-8 -*-
"""Run alignment system inside external/alignment."""

import os
import sys
from pathlib import Path

ALIGN_DIR = Path(__file__).resolve().parent

os.chdir(ALIGN_DIR)
sys.path.insert(0, str(ALIGN_DIR))

from alignment_core import main

if __name__ == "__main__":
    main()
