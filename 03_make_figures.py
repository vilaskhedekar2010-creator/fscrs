"""Figures, tables and statistics from a results folder.

Kept so the commands used for the Paper 1 results still work. It is the same as
    fscrs figures [options]
Example:  python 03_make_figures.py --help
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from fscrs.cli import main  # noqa: E402

sys.exit(main(["figures"] + sys.argv[1:]))
