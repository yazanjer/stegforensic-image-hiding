"""Fidelity and recovery of a StegForensic run on the paper-1 test groups (COCO val2017, DIV2K),
with exactly the paper-1 protocol (transxfuse.evaluate), final checkpoint only.

Usage: python -m stegforensic.evaluate_sf configs/e2_sf_full.yaml seed=0
"""
from __future__ import annotations

import sys

import transxfuse.evaluate as e1eval

from .model import build_model


def main(argv=None) -> int:
    e1eval.build_model = build_model  # StegForensic factory (falls back to the paper-1 models)
    return e1eval.main(argv)


if __name__ == "__main__":
    sys.exit(main())
