"""Configuration dataclasses and thresholds for the CAD-to-Real inspection pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple


@dataclass(frozen=True)
class AlignmentConfig:
    """Parameters and sanity thresholds for CAD-to-Real geometric alignment."""

    max_sift_features: int = 6000
    max_orb_features: int = 6000
    lowe_ratio: float = 0.75
    ransac_reproj_thresh: float = 5.0
    min_homography_inliers: int = 18
    min_homography_inlier_ratio: float = 0.22
    min_inlier_spread_ratio: float = 0.20

    # Strict homography sanity bounds (relative to resolution-normalized scale)
    min_det: float = 0.25
    max_det: float = 4.0
    max_singular_ratio: float = 3.5
    min_area_ratio: float = 0.25
    max_area_ratio: float = 4.0
    max_perspective_norm: float = 1.5e-3

    # Affine fallback bounds
    min_affine_inliers: int = 10
    min_affine_inlier_ratio: float = 0.18
    min_affine_scale: float = 0.45
    max_affine_scale: float = 2.2

    # Gradient ECC local/affine refinement & fallback
    enable_ecc_refinement: bool = True
    ecc_max_iters: int = 150
    ecc_eps: float = 1e-5
    min_ecc_correlation: float = 0.20


@dataclass(frozen=True)
class ScoringConfig:
    """Parameters and weights for multi-signal part presence scoring."""

    min_visible_pixels: int = 25
    roi_dilation_px: int = 9
    context_ring_px: int = 16
    edge_distance_tolerance_px: int = 7

    # Weights when no baseline real image (BG_00.png) is available (CAD-only mode)
    w_cad_edge_recall: float = 0.45
    w_cad_grad_corr: float = 0.25
    w_real_contrast: float = 0.30

    # Weights when baseline real image (BG_00.png) IS available for the same set
    w_base_edge_recall: float = 0.30
    w_base_ncc: float = 0.30
    w_base_ssim_luma: float = 0.20
    w_base_cad_edge: float = 0.20

    # Decision threshold on final presence score [0.0, 1.0]
    presence_threshold: float = 0.52


@dataclass(frozen=True)
class VisualizationConfig:
    """Styling parameters for the submission-grade side-by-side + dashboard output."""

    panel_width: int = 960
    dashboard_width: int = 620
    header_height: int = 72
    footer_height: int = 36
    present_color_bgr: Tuple[int, int, int] = (72, 210, 96)
    absent_color_bgr: Tuple[int, int, int] = (48, 48, 245)
    occluded_color_bgr: Tuple[int, int, int] = (180, 180, 180)
    overlay_alpha_present: float = 0.28
    overlay_alpha_absent: float = 0.42
    bg_dark_bgr: Tuple[int, int, int] = (24, 27, 34)
    card_bg_bgr: Tuple[int, int, int] = (34, 39, 49)
    border_bgr: Tuple[int, int, int] = (62, 70, 86)


@dataclass
class PipelineConfig:
    """Top-level pipeline configuration."""

    data_root: Path
    output_dir: Path
    alignment: AlignmentConfig = field(default_factory=AlignmentConfig)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)
    viz: VisualizationConfig = field(default_factory=VisualizationConfig)
