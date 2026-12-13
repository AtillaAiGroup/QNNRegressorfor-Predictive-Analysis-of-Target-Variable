"""Entry point for ``python -m qnn_regressor``."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
