#!/usr/bin/env python3
"""Root convenience entry point: ``python main.py plan --fleet ...``."""
from retire_tool.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
