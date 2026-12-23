"""Allows `python -m fscrs ...` as well as `fscrs ...`."""
import sys

from fscrs.cli import main

sys.exit(main())
