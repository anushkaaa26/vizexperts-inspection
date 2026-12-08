"""Unit and integration tests for alignment sanity checks, scoring, and end-to-end pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from src.alignment import align_real_to_cad, validate_homography
from src.config import AlignmentConfig, PipelineConfig, ScoringConfig
from src.io_utils import PartSpec, discover_dataset_samples, load_stencil_mask
from src.pipeline import run_batch_inspection
from src.scoring import score_all_parts


def test_homography_sanity_rejects_reflection_and_bowtie() -> None:
    cfg = AlignmentConfig()
    cad_shape = (600, 800)
    real_shape = (600, 800)
    fg_bbox = (100, 100, 700, 500)
    src = np.random.uniform(100, 500, size=(30, 1, 2)).astype(np.float32)
    dst = src.copy()
    inl = np.ones((30, 1), dtype=np.uint8)

    # Reflection matrix (negative determinant)
    H_reflect = np.array([[-1.0, 0.0, 800.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    ok, reasons, _, _ = validate_homography(
        H_reflect, cad_shape, real_shape, fg_bbox, src, dst, inl, cfg
    )
    assert not ok
    assert any("negative_or_zero_det" in r for r in reasons)

    # Collapsed scale / extreme shear matrix
    H_collapse = np.array([[0.05, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    ok2, reasons2, _, _ = validate_homography(
        H_collapse, cad_shape, real_shape, fg_bbox, src, dst, inl, cfg
    )
    assert not ok2
    assert any("anisotropic_shear" in r or "det_out_of_bounds" in r for r in reasons2)

    # Clustered inliers inside a tiny 10x10 patch
    clustered = np.full((30, 1, 2), 200.0, dtype=np.float32)
    H_id = np.eye(3, dtype=np.float64)
    ok3, reasons3, _, _ = validate_homography(
        H_id, cad_shape, real_shape, fg_bbox, clustered, clustered, inl, cfg
    )
    assert not ok3
    assert any("clustered_inliers" in r for r in reasons3)


def test_alignment_fallback_on_unmatchable_noise() -> None:
    rng = np.random.default_rng(42)
    cad = np.zeros((300, 400, 3), dtype=np.uint8)
    cv2.rectangle(cad, (80, 60), (320, 240), (140, 140, 140), -1)
    mask = np.zeros((300, 400), dtype=np.int32)
    mask[60:240, 80:320] = 1
    noise = rng.integers(0, 255, size=(300, 400, 3), dtype=np.uint8)

    res = align_real_to_cad(cad, noise, mask, AlignmentConfig())
    assert res.status == "FALLBACK_IDENTITY"
    assert res.confidence < 0.3
    assert res.aligned_bgr.shape == cad.shape
    assert len(res.rejection_reasons) >= 1


def test_lighting_invariance_and_removal_detection_with_baseline() -> None:
    cad = np.zeros((320, 400, 3), dtype=np.uint8)
    cv2.rectangle(cad, (40, 40), (360, 280), (80, 110, 130), -1)
    cv2.circle(cad, (200, 160), 34, (190, 190, 190), -1)
    cv2.circle(cad, (200, 160), 18, (90, 90, 90), -1)

    mask = np.zeros((320, 400), dtype=np.int32)
    mask[40:280, 40:360] = 1
    cv2.circle(mask, (200, 160), 34, 2, -1)

    # Realistic textured metallic baseline image with clear panel-to-background contrast
    rng = np.random.default_rng(7)
    base = np.full((320, 400, 3), 50, dtype=np.uint8)
    cv2.rectangle(base, (40, 40), (360, 280), (145, 145, 145), -1)
    cv2.circle(base, (200, 160), 34, (195, 195, 195), -1)
    cv2.circle(base, (200, 160), 18, (85, 85, 85), -1)
    noise = rng.integers(-6, 7, size=(320, 400, 1), dtype=np.int16)
    base = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Strong lighting change (darker + shifted brightness): part must remain PRESENT!
    dark_lit = np.clip(base.astype(np.float32) * 0.55 + 15.0, 0, 255).astype(np.uint8)
    parts = [PartSpec(name="panel", stencil_value=1), PartSpec(name="bolt", stencil_value=2)]
    res_lit, _ = score_all_parts(parts, mask, cad, dark_lit, ScoringConfig(), aligned_baseline_bgr=base)
    by_sv_lit = {r.stencil_value: r for r in res_lit}
    assert by_sv_lit[1].status == "PRESENT"
    assert by_sv_lit[2].status == "PRESENT"

    # Genuinely removed bolt (painted flat panel color): must be ABSENT!
    removed = base.copy()
    cv2.circle(removed, (200, 160), 40, (145, 145, 145), -1)
    res_rem, _ = score_all_parts(parts, mask, cad, removed, ScoringConfig(), aligned_baseline_bgr=base)
    by_sv_rem = {r.stencil_value: r for r in res_rem}
    assert by_sv_rem[1].status == "PRESENT"
    assert by_sv_rem[2].status == "ABSENT"


def test_load_stencil_mask_extracts_red_channel(tmp_path: Path) -> None:
    bmp = np.zeros((32, 32, 3), dtype=np.uint8)
    bmp[4:20, 4:20, 2] = 17  # Red channel in BGR
    p = tmp_path / "Mask_00_00.bmp"
    cv2.imwrite(str(p), bmp)
    loaded = load_stencil_mask(p)
    assert loaded.ndim == 2
    assert int(loaded[10, 10]) == 17


def test_end_to_end_vizexperts_dataset(tmp_path: Path) -> None:
    data_root = Path(__file__).resolve().parent.parent / "data"
    samples = discover_dataset_samples(data_root)
    assert len(samples) == 5

    cfg = PipelineConfig(data_root=data_root, output_dir=tmp_path)
    summary = run_batch_inspection(cfg)
    assert summary["samples_processed"] == 5
    assert summary["overview_grid_png"] is not None
    assert Path(summary["overview_grid_png"]).exists()

    by_id = {r["sample_id"]: r for r in summary["results"]}

    # Verify expected detections on all 5 VizExperts samples (including CAD-only root BG_00)
    assert by_id["root__BG_00"]["absent_count"] == 0
    assert by_id["root__BG_00"]["present_count"] == 14

    assert by_id["root__BG_00_TestImage"]["absent_count"] == 2
    assert {p["stencil_value"] for p in by_id["root__BG_00_TestImage"]["absent_parts"]} == {10, 24}

    assert by_id["root__BG_00_TestImage2"]["absent_count"] == 0

    assert by_id["root__BG_00_TestImage3"]["absent_count"] == 1
    assert {p["stencil_value"] for p in by_id["root__BG_00_TestImage3"]["absent_parts"]} == {25}

    assert by_id["TestCase2__BG_00"]["absent_count"] == 2
    assert {p["stencil_value"] for p in by_id["TestCase2__BG_00"]["absent_parts"]} == {30, 31}

    # Verify output artifacts exist and JSON schema is valid
    for item in summary["results"]:
        png_p = Path(item["visualization_png"])
        json_p = Path(item["audit_json"])
        assert png_p.exists() and png_p.stat().st_size > 10_000
        assert json_p.exists()
        with json_p.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        assert "alignment" in payload and "parts" in payload and "summary" in payload
