"""Full benchmark (all methods, seeded runs).

Kept so the commands used for the Paper 1 results still work. It is the same as
    fscrs run [options]
Example:  python 02_run_experiments.py --help
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from fscrs.cli import main  # noqa: E402

sys.exit(main(["run"] + sys.argv[1:]))
