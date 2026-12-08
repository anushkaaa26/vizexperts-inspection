"""End-to-end inspection pipeline orchestration and JSON audit export."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import cv2

from .alignment import AlignmentResult, align_real_to_cad
from .config import PipelineConfig
from .io_utils import (
    InspectionSample,
    discover_dataset_samples,
    load_bgr_image,
    load_part_specs,
    load_stencil_mask,
)
from .scoring import score_all_parts
from .visualizer import render_inspection_report, render_overview_grid

logger = logging.getLogger(__name__)


def run_sample_inspection(
    sample: InspectionSample,
    cfg: PipelineConfig,
    baseline_cache: Optional[Dict[Path, AlignmentResult]] = None,
) -> Dict[str, object]:
    """Run full CAD-to-Real alignment, scoring, visualization, and JSON export for one sample."""
    cad_bgr = load_bgr_image(sample.cad_path)
    cad_mask = load_stencil_mask(sample.mask_path)
    parts = load_part_specs(sample.metadata_path)
    real_bgr = load_bgr_image(sample.test_image_path)

    alignment = align_real_to_cad(cad_bgr, real_bgr, cad_mask, cfg.alignment)
    logger.info(
        "[%s] alignment=%s (%s), conf=%.3f, inliers=%d/%d, ecc=%.3f",
        sample.sample_id,
        alignment.method,
        alignment.status,
        alignment.confidence,
        alignment.inliers,
        alignment.total_matches,
        alignment.ecc_correlation,
    )

    aligned_baseline_bgr = None
    baseline_alignment_info = None
    if sample.baseline_image_path is not None:
        if baseline_cache is not None and sample.baseline_image_path in baseline_cache:
            base_aln = baseline_cache[sample.baseline_image_path]
        else:
            base_bgr = load_bgr_image(sample.baseline_image_path)
            base_aln = align_real_to_cad(cad_bgr, base_bgr, cad_mask, cfg.alignment)
            if baseline_cache is not None:
                baseline_cache[sample.baseline_image_path] = base_aln
        aligned_baseline_bgr = base_aln.aligned_bgr
        baseline_alignment_info = base_aln.to_dict()

    part_results, clean_masks = score_all_parts(
        parts=parts,
        cad_mask=cad_mask,
        cad_bgr=cad_bgr,
        aligned_real_bgr=alignment.aligned_bgr,
        cfg=cfg.scoring,
        aligned_baseline_bgr=aligned_baseline_bgr,
    )

    present_parts = [r for r in part_results if r.status == "PRESENT"]
    absent_parts = [r for r in part_results if r.status == "ABSENT"]
    occluded_parts = [r for r in part_results if r.status == "OCCLUDED"]

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    png_path = cfg.output_dir / f"{sample.sample_id}_inspection.png"
    json_path = cfg.output_dir / f"{sample.sample_id}_report.json"

    visual = render_inspection_report(
        cad_bgr=cad_bgr,
        alignment=alignment,
        results=part_results,
        clean_masks=clean_masks,
        sample_id=sample.sample_id,
        set_name=sample.set_name,
        has_baseline=sample.baseline_image_path is not None,
        cfg=cfg.viz,
    )
    cv2.imwrite(str(png_path), visual)

    report: Dict[str, object] = {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sample_id": sample.sample_id,
        "set_name": sample.set_name,
        "inputs": {
            "cad_path": str(sample.cad_path),
            "mask_path": str(sample.mask_path),
            "metadata_path": str(sample.metadata_path),
            "test_image_path": str(sample.test_image_path),
            "baseline_image_path": str(sample.baseline_image_path) if sample.baseline_image_path else None,
        },
        "outputs": {
            "visualization_png": str(png_path),
            "audit_json": str(json_path),
        },
        "alignment": alignment.to_dict(),
        "baseline_alignment": baseline_alignment_info,
        "summary": {
            "total_parts_in_metadata": len(part_results),
            "visible_parts_inspected": len(present_parts) + len(absent_parts),
            "present_count": len(present_parts),
            "absent_count": len(absent_parts),
            "occluded_or_subpixel_count": len(occluded_parts),
            "absent_parts": [
                {
                    "stencil_value": r.stencil_value,
                    "name": r.name,
                    "confidence": r.confidence,
                    "presence_score": r.presence_score,
                    "reason": r.reason,
                }
                for r in absent_parts
            ],
        },
        "parts": [r.to_dict() for r in part_results],
    }

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


def run_batch_inspection(
    cfg: PipelineConfig,
    only_set: Optional[str] = None,
) -> Dict[str, object]:
    """Discover and inspect all samples under cfg.data_root."""
    samples = discover_dataset_samples(cfg.data_root)
    if only_set is not None:
        samples = [s for s in samples if s.set_name == only_set]

    if not samples:
        raise RuntimeError(f"No valid inspection samples found in {cfg.data_root}")

    baseline_cache: Dict[Path, AlignmentResult] = {}
    reports: List[Dict[str, object]] = []
    for sample in samples:
        reports.append(run_sample_inspection(sample, cfg, baseline_cache=baseline_cache))

    batch_results = [
        {
            "sample_id": r["sample_id"],
            "alignment_method": r["alignment"]["method"],
            "alignment_status": r["alignment"]["status"],
            "alignment_confidence": r["alignment"]["confidence"],
            "present_count": r["summary"]["present_count"],
            "absent_count": r["summary"]["absent_count"],
            "absent_parts": r["summary"]["absent_parts"],
            "visualization_png": r["outputs"]["visualization_png"],
            "audit_json": r["outputs"]["audit_json"],
        }
        for r in reports
    ]

    # Build a 2x2 overview grid prioritizing the primary test cases (TestImage* + TestCase2).
    overview_png_path: Optional[Path] = None
    if only_set is None and len(batch_results) >= 4:
        preferred = [r for r in batch_results if "TestImage" in r["sample_id"] or "TestCase2" in r["sample_id"]]
        tiles = preferred[:4] if len(preferred) >= 4 else batch_results[:4]
        tile_entries = [
            (item["sample_id"], Path(item["visualization_png"]), item) for item in tiles
        ]
        overview_png_path = render_overview_grid(tile_entries, cfg.output_dir / "overview_grid.png")

    batch_summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_root": str(cfg.data_root),
        "samples_processed": len(reports),
        "overview_grid_png": str(overview_png_path) if overview_png_path else None,
        "results": batch_results,
    }
    summary_path = cfg.output_dir / "batch_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(batch_summary, f, indent=2)

    return batch_summary
