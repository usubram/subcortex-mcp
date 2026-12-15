"""Module entrypoint for `python -m subcortex`."""

from __future__ import annotations

import sys

from subcortex.cli import main

if __name__ == "__main__":
    sys.exit(main())
