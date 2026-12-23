"""Exhaustive check of every attribute subset.

Kept so the commands used for the Paper 1 results still work. It is the same as
    fscrs exhaustive [options]
Example:  python 04_exhaustive_check.py --help
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from fscrs.cli import main  # noqa: E402

sys.exit(main(["exhaustive"] + sys.argv[1:]))
