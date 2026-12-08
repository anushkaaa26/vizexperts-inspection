"""Multi-signal CAD-to-Real and Baseline-to-Real part presence scoring."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import ScoringConfig
from .io_utils import PartSpec


@dataclass
class PartInspectionResult:
    """Detailed inspection metrics and decision for a single CAD stencil part."""

    stencil_value: int
    name: str
    status: str  # PRESENT | ABSENT | OCCLUDED
    confidence: float
    presence_score: float
    raw_mask_pixels: int
    clean_mask_pixels: int
    centroid_xy: Optional[Tuple[float, float]]
    bbox_xyxy: Optional[Tuple[int, int, int, int]]
    is_large_panel: bool
    metrics: Dict[str, float]
    reason: str

    def to_dict(self) -> Dict[str, object]:
        """Serialize to JSON-compatible dictionary."""
        return asdict(self)


@dataclass
class ImageFeatureMaps:
    """Precomputed edge, gradient, and intensity maps for an image in CAD frame."""

    gray: np.ndarray
    clahe: np.ndarray
    gx: np.ndarray
    gy: np.ndarray
    grad_mag: np.ndarray
    edges: np.ndarray
    edges_dilated: np.ndarray


def build_feature_maps(bgr: np.ndarray, edge_tol_px: int, is_cad: bool = False) -> ImageFeatureMaps:
    """Compute grayscale, CLAHE, Sobel gradients, and Canny edges once per frame."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    low_t, high_t = (30, 100) if is_cad else (25, 90)
    edges = cv2.Canny(blur, low_t, high_t)
    k_sz = max(3, 2 * edge_tol_px + 1)
    edges_dil = cv2.dilate(edges, np.ones((k_sz, k_sz), np.uint8))

    blur_f = cv2.GaussianBlur(clahe.astype(np.float32), (5, 5), 0)
    gx = cv2.Sobel(blur_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur_f, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy)

    return ImageFeatureMaps(
        gray=gray.astype(np.float32),
        clahe=clahe.astype(np.float32),
        gx=gx,
        gy=gy,
        grad_mag=grad_mag,
        edges=edges,
        edges_dilated=edges_dil,
    )


def extract_clean_part_mask(
    cad_mask: np.ndarray,
    stencil_value: int,
    min_visible_pixels: int,
) -> Tuple[np.ndarray, int, int]:
    """Remove 1-px anti-aliased seam speckles via 3x3 opening + CC filtering."""
    raw = (cad_mask == stencil_value).astype(np.uint8)
    raw_px = int(raw.sum())
    if raw_px == 0:
        return raw, 0, 0

    opened = cv2.morphologyEx(raw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if int(opened.sum()) == 0:
        return opened, raw_px, 0

    num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(opened)
    clean = np.zeros_like(opened)
    for cc_id in range(1, num_cc):
        if int(stats[cc_id, cv2.CC_STAT_AREA]) >= 16:
            clean[labels == cc_id] = 1

    clean_px = int(clean.sum())
    if clean_px < min_visible_pixels:
        return np.zeros_like(opened), raw_px, 0
    return clean, raw_px, clean_px


def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    """Clamped Pearson correlation in [0.0, 1.0]."""
    if a.size < 8:
        return 0.0
    sa = float(a.std())
    sb = float(b.std())
    if sa < 1e-4 or sb < 1e-4:
        return 0.0
    corr = float(np.corrcoef(a, b)[0, 1])
    if not np.isfinite(corr):
        return 0.0
    return float(np.clip(corr, 0.0, 1.0))


def _shift_tolerant_ncc(
    test_map: np.ndarray,
    base_map: np.ndarray,
    bbox_xyxy: Tuple[int, int, int, int],
    roi_mask: np.ndarray,
    search_pad: int = 16,
) -> float:
    """Compute lighting-invariant NCC with small-shift tolerance."""
    h, w = test_map.shape
    x0, y0, x1, y1 = bbox_xyxy
    area = (x1 - x0 + 1) * (y1 - y0 + 1)
    if area > 220_000 or (x1 - x0) < 6 or (y1 - y0) < 6:
        return _safe_pearson(test_map[roi_mask], base_map[roi_mask])

    sx0 = max(0, x0 - search_pad)
    sy0 = max(0, y0 - search_pad)
    sx1 = min(w, x1 + 1 + search_pad)
    sy1 = min(h, y1 + 1 + search_pad)

    tmpl = test_map[y0 : y1 + 1, x0 : x1 + 1]
    search = base_map[sy0:sy1, sx0:sx1]
    if tmpl.std() < 1e-3 or search.std() < 1e-3:
        return 0.0
    if search.shape[0] < tmpl.shape[0] or search.shape[1] < tmpl.shape[1]:
        return _safe_pearson(test_map[roi_mask], base_map[roi_mask])

    res = cv2.matchTemplate(search, tmpl, cv2.TM_CCOEFF_NORMED)
    val = float(np.max(res))
    return float(np.clip(val, 0.0, 1.0)) if np.isfinite(val) else 0.0


def score_all_parts(
    parts: List[PartSpec],
    cad_mask: np.ndarray,
    cad_bgr: np.ndarray,
    aligned_real_bgr: np.ndarray,
    cfg: ScoringConfig,
    aligned_baseline_bgr: Optional[np.ndarray] = None,
) -> Tuple[List[PartInspectionResult], Dict[int, np.ndarray]]:
    """Score presence for every part in 0000.json and return clean part masks."""
    h, w = cad_mask.shape[:2]
    # Scale edge tolerance proportionally in CAD-only mode; keep tight tolerance when BG_00 is available.
    if aligned_baseline_bgr is None:
        edge_tol = max(3, int(round(0.0032 * max(h, w))))
        if max(h, w) < 600:
            edge_tol = min(edge_tol, cfg.edge_distance_tolerance_px)
    else:
        edge_tol = cfg.edge_distance_tolerance_px

    cad_feats = build_feature_maps(cad_bgr, edge_tol, is_cad=True)
    real_feats = build_feature_maps(aligned_real_bgr, edge_tol, is_cad=False)
    base_feats = (
        build_feature_maps(aligned_baseline_bgr, edge_tol, is_cad=False)
        if aligned_baseline_bgr is not None
        else None
    )

    # Smooth gradient magnitudes for shift-tolerant structural layout correlation.
    blur_k = max(5, (int(round(0.005 * max(h, w))) | 1))
    cad_grad_smooth = cv2.GaussianBlur(cad_feats.grad_mag, (blur_k, blur_k), 0)
    real_grad_smooth = cv2.GaussianBlur(real_feats.grad_mag, (blur_k, blur_k), 0)

    dil_k = max(5, 2 * max(cfg.roi_dilation_px, edge_tol) + 1)
    k_dil = np.ones((dil_k, dil_k), np.uint8)
    k_erode = np.ones((7, 7), np.uint8)

    results: List[PartInspectionResult] = []
    clean_masks: Dict[int, np.ndarray] = {}

    for part in parts:
        clean_u8, raw_px, clean_px = extract_clean_part_mask(
            cad_mask, part.stencil_value, cfg.min_visible_pixels
        )

        if clean_px == 0:
            results.append(
                PartInspectionResult(
                    stencil_value=part.stencil_value,
                    name=part.name,
                    status="OCCLUDED",
                    confidence=1.0,
                    presence_score=0.0,
                    raw_mask_pixels=raw_px,
                    clean_mask_pixels=0,
                    centroid_xy=None,
                    bbox_xyxy=None,
                    is_large_panel=False,
                    metrics={},
                    reason="occluded_or_subpixel_seam",
                )
            )
            continue

        clean_masks[part.stencil_value] = clean_u8
        m_bool = clean_u8 > 0
        ys, xs = np.where(m_bool)
        bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
        centroid = (float(xs.mean()), float(ys.mean()))
        is_large_panel = clean_px >= int(0.04 * h * w)

        m_dil = cv2.dilate(clean_u8, k_dil) > 0
        m_core = cv2.erode(clean_u8, k_erode) > 0
        if int(m_core.sum()) < 20:
            m_core = m_bool

        # Boundary contour mask for structural edge recall along part perimeter.
        cnts, _ = cv2.findContours(clean_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        bnd_u8 = np.zeros_like(clean_u8)
        cv2.drawContours(bnd_u8, cnts, -1, 1, 2)
        bnd_bool = bnd_u8 > 0

        # 1. Structural edge recall against CAD & boundary contour.
        cad_edge_pts = (cad_feats.edges > 0) & m_dil
        cad_edge_recall = (
            float((real_feats.edges_dilated[cad_edge_pts] > 0).mean())
            if int(cad_edge_pts.sum()) > 0
            else 0.0
        )
        boundary_edge_recall = (
            float((real_feats.edges_dilated[bnd_bool] > 0).mean())
            if int(bnd_bool.sum()) > 0
            else 0.0
        )
        structural_edge_score = max(cad_edge_recall, 0.55 * cad_edge_recall + 0.45 * boundary_edge_recall)

        # 2. CAD vs Real smoothed gradient-magnitude structural correlation (color-invariant).
        cad_grad_corr = _safe_pearson(cad_grad_smooth[m_dil], real_grad_smooth[m_dil])

        # 3. Core interior relief, contrast, and flat-paint / scribble detector.
        core_vals = real_feats.gray[m_core]
        core_std = float(core_vals.std())
        p5, p50, p95 = np.percentile(core_vals, [5, 50, 95])
        core_dyn_range = float(p95 - p5)
        core_grad_mean = float(real_feats.grad_mag[m_core].mean())
        flat_mode_frac = float((np.abs(core_vals - p50) <= 3.0).mean())

        std_norm = float(np.clip((core_std - 6.0) / 18.0, 0.0, 1.0))
        grad_norm = float(np.clip((core_grad_mean - 4.0) / 22.0, 0.0, 1.0))
        dyn_norm = float(np.clip((core_dyn_range - 16.0) / 55.0, 0.0, 1.0))
        anti_flat = float(np.clip((0.60 - flat_mode_frac) / 0.35, 0.0, 1.0))
        core_contrast_score = (
            0.35 * std_norm + 0.30 * grad_norm + 0.20 * dyn_norm + 0.15 * anti_flat
        )
        if anti_flat < 0.15 and core_std < 18.0:
            # Flat uniform brush / scribble fill detected inside part core.
            core_contrast_score *= 0.35

        metrics: Dict[str, float] = {
            "cad_edge_recall": round(cad_edge_recall, 4),
            "boundary_edge_recall": round(boundary_edge_recall, 4),
            "structural_edge_score": round(structural_edge_score, 4),
            "cad_grad_corr": round(cad_grad_corr, 4),
            "core_std": round(core_std, 2),
            "core_dyn_range": round(core_dyn_range, 2),
            "core_grad_mean": round(core_grad_mean, 2),
            "flat_mode_frac": round(flat_mode_frac, 4),
            "core_contrast_score": round(core_contrast_score, 4),
        }

        # 4. Compare against Baseline Real Image (BG_00.png) when available.
        if base_feats is not None:
            bg_edge_pts = (base_feats.edges > 0) & m_dil
            bg_edge_recall = (
                float((real_feats.edges_dilated[bg_edge_pts] > 0).mean())
                if int(bg_edge_pts.sum()) > 0
                else cad_edge_recall
            )
            bg_shift_ncc = _shift_tolerant_ncc(
                real_feats.clahe, base_feats.clahe, bbox, m_dil, search_pad=16
            )
            bg_grad_mean = float(base_feats.grad_mag[m_core].mean()) + 1e-5
            bg_std = float(base_feats.gray[m_core].std()) + 1e-5
            bg_grad_retention = float(np.clip(core_grad_mean / bg_grad_mean, 0.0, 1.0))
            bg_std_retention = float(np.clip(core_std / bg_std, 0.0, 1.0))
            bg_edge_count = int(((base_feats.edges > 0) & m_dil).sum())
            real_edge_count = int(((real_feats.edges > 0) & m_dil).sum())
            bg_edge_density_retention = (
                float(np.clip(real_edge_count / max(bg_edge_count, 1), 0.0, 1.0))
                if bg_edge_count > 0
                else 1.0
            )

            # Shift-resilient appearance retention: either baseline NCC matches (lighting-invariant)
            # OR structural edge + relief retention holds (e.g., slight part shift/rotation).
            relief_retention = 0.55 * bg_grad_retention + 0.45 * bg_std_retention
            if is_large_panel:
                presence_score = (
                    0.35 * bg_edge_recall
                    + 0.35 * bg_shift_ncc
                    + 0.20 * structural_edge_score
                    + 0.10 * relief_retention
                )
            else:
                # Consensus across baseline similarity, edge recall/density, CAD edges, and core relief.
                edge_retention = max(bg_edge_recall, 0.85 * bg_edge_density_retention * anti_flat)
                appearance_signal = max(bg_shift_ncc, 0.85 * relief_retention * core_contrast_score)
                presence_score = (
                    0.26 * edge_retention
                    + 0.27 * appearance_signal
                    + 0.22 * structural_edge_score
                    + 0.25 * (core_contrast_score * relief_retention)
                )

            metrics.update(
                {
                    "bg_edge_recall": round(bg_edge_recall, 4),
                    "bg_edge_density_retention": round(bg_edge_density_retention, 4),
                    "bg_shift_ncc": round(bg_shift_ncc, 4),
                    "bg_grad_retention": round(bg_grad_retention, 4),
                    "bg_std_retention": round(bg_std_retention, 4),
                    "relief_retention": round(relief_retention, 4),
                }
            )
        else:
            # CAD-only mode (e.g., TestCase2 or baseline BG_00 self-check).
            if is_large_panel:
                # Large smooth panels rely primarily on perimeter/CAD edge geometry and gradient alignment.
                presence_score = (
                    0.50 * structural_edge_score
                    + 0.30 * boundary_edge_recall
                    + 0.20 * cad_grad_corr
                )
            else:
                presence_score = (
                    0.48 * structural_edge_score
                    + 0.42 * core_contrast_score
                    + 0.10 * cad_grad_corr
                )

        presence_score = float(np.clip(presence_score, 0.0, 1.0))
        is_present = presence_score >= cfg.presence_threshold
        status = "PRESENT" if is_present else "ABSENT"

        # Calibrate decision confidence [0.50, 1.0] from margin relative to threshold.
        margin = abs(presence_score - cfg.presence_threshold)
        denom = (1.0 - cfg.presence_threshold) if is_present else cfg.presence_threshold
        confidence = float(np.clip(0.55 + 0.45 * (margin / max(denom, 1e-4)), 0.50, 0.999))

        reason = "verified_present"
        if not is_present:
            if flat_mode_frac > 0.50:
                reason = "flat_paint_or_scribble_occlusion"
            elif structural_edge_score < 0.25 and core_contrast_score < 0.40:
                reason = "missing_edges_and_relief"
            elif base_feats is not None and metrics.get("bg_shift_ncc", 1.0) < 0.35:
                reason = "baseline_appearance_and_edge_loss"
            else:
                reason = "low_structural_presence_score"

        results.append(
            PartInspectionResult(
                stencil_value=part.stencil_value,
                name=part.name,
                status=status,
                confidence=round(confidence, 4),
                presence_score=round(presence_score, 4),
                raw_mask_pixels=raw_px,
                clean_mask_pixels=clean_px,
                centroid_xy=(round(centroid[0], 1), round(centroid[1], 1)),
                bbox_xyxy=bbox,
                is_large_panel=is_large_panel,
                metrics=metrics,
                reason=reason,
            )
        )

    return results, clean_masks
