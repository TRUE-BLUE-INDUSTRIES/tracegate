"""Entry point for ``python -m tracegate``."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
