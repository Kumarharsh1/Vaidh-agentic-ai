#!/usr/bin/env python3
"""Baseline CLI adapter: single tool-using agent. Accepts one case JSON path as final argument."""
import sys

from vaidh.common_agent import main

if __name__ == "__main__":
    sys.exit(main("baseline"))
