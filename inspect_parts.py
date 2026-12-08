"""CLI entry point for the VizExperts CAD-to-Real part presence inspection pipeline."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from src.config import PipelineConfig
from src.pipeline import run_batch_inspection


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CAD-to-Real Part Presence Inspection Pipeline (VizExperts Dataset)"
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
        help="Root directory containing FG_00.png, Mask_00_00.bmp, 0000.json, and subdirectories.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs",
        help="Directory where side-by-side PNGs and JSON audit reports will be written.",
    )
    parser.add_argument(
        "--set",
        dest="only_set",
        type=str,
        default=None,
        help="Optional dataset subset name (e.g., 'root' or 'TestCase2').",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    cfg = PipelineConfig(data_root=args.data_root, output_dir=args.output_dir)
    summary = run_batch_inspection(cfg, only_set=args.only_set)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
