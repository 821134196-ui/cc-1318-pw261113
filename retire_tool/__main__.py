"""Allow ``python -m retire_tool``."""
from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
