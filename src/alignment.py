"""CAD-to-Real geometric alignment with strict homography sanity checks and fallbacks."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import AlignmentConfig


@dataclass
class AlignmentResult:
    """Result of aligning a real image into the CAD coordinate frame."""

    aligned_bgr: np.ndarray
    method: str  # HOMOGRAPHY_SIFT | HOMOGRAPHY_ORB | AFFINE_FEATURE | AFFINE_ECC | IDENTITY_FALLBACK
    status: str  # OK | FALLBACK_AFFINE | FALLBACK_ECC | FALLBACK_IDENTITY
    confidence: float
    inliers: int
    total_matches: int
    inlier_ratio: float
    ecc_correlation: float
    warp_matrix: List[List[float]]
    rejection_reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        """Serialize alignment metadata (excluding image array) for JSON audit reports."""
        d = asdict(self)
        d.pop("aligned_bgr", None)
        return d


def _is_convex_quad(pts: np.ndarray) -> bool:
    """Return True if 4 ordered 2D points form a strictly convex non-self-intersecting quad."""
    if pts.shape != (4, 2) or not np.isfinite(pts).all():
        return False
    signs = []
    for i in range(4):
        p0 = pts[i]
        p1 = pts[(i + 1) % 4]
        p2 = pts[(i + 2) % 4]
        cross = (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0])
        if abs(cross) < 1e-3:
            return False
        signs.append(cross > 0)
    return all(signs) or not any(signs)


def _polygon_area(pts: np.ndarray) -> float:
    """Shoelace area of a 2D polygon."""
    x = pts[:, 0]
    y = pts[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def validate_homography(
    H: Optional[np.ndarray],
    cad_shape: Tuple[int, int],
    real_shape: Tuple[int, int],
    fg_bbox: Tuple[int, int, int, int],
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    inlier_mask: Optional[np.ndarray],
    cfg: AlignmentConfig,
) -> Tuple[bool, List[str], int, float]:
    """Run strict geometric and statistical sanity checks on a homography H (real -> cad)."""
    reasons: List[str] = []
    if H is None or H.shape != (3, 3) or not np.isfinite(H).all():
        return False, ["non_finite_or_missing_matrix"], 0, 0.0
    if abs(H[2, 2]) < 1e-7:
        return False, ["degenerate_H22"], 0, 0.0

    H = H / H[2, 2]
    n_matches = len(src_pts)
    n_inliers = int(inlier_mask.ravel().astype(bool).sum()) if inlier_mask is not None else 0
    inlier_ratio = n_inliers / max(n_matches, 1)

    if n_inliers < cfg.min_homography_inliers:
        reasons.append(f"low_inliers({n_inliers}<{cfg.min_homography_inliers})")
    if inlier_ratio < cfg.min_homography_inlier_ratio:
        reasons.append(f"low_inlier_ratio({inlier_ratio:.2f}<{cfg.min_homography_inlier_ratio:.2f})")

    h_cad, w_cad = cad_shape
    h_real, w_real = real_shape
    nominal_scale = float(np.sqrt((h_cad * w_cad) / max(h_real * w_real, 1)))

    # Normalize H by nominal resolution ratio so determinant/singular checks are scale-fair.
    H_rel = np.diag([1.0 / nominal_scale, 1.0 / nominal_scale, 1.0]) @ H
    A = H_rel[:2, :2]
    det = float(np.linalg.det(A))
    if det <= 0:
        reasons.append(f"negative_or_zero_det({det:.3f})")
    elif not (cfg.min_det <= det <= cfg.max_det):
        reasons.append(f"det_out_of_bounds({det:.3f})")

    sv = np.linalg.svd(A, compute_uv=False)
    if sv[1] < 1e-6 or (sv[0] / sv[1]) > cfg.max_singular_ratio:
        ratio = sv[0] / max(sv[1], 1e-6)
        reasons.append(f"anisotropic_shear({ratio:.2f}>{cfg.max_singular_ratio:.2f})")

    persp_mag = float(np.hypot(H_rel[2, 0], H_rel[2, 1]) * max(w_real, h_real))
    if persp_mag > 0.65 or float(np.hypot(H[2, 0], H[2, 1])) > cfg.max_perspective_norm:
        reasons.append(f"excessive_perspective({persp_mag:.3f})")

    # Corner polygon convexity and area check on CAD foreground bounding box mapped via H^-1.
    x0, y0, x1, y1 = fg_bbox
    cad_quad = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
    try:
        H_inv = np.linalg.inv(H)
        projected = cv2.perspectiveTransform(cad_quad.reshape(1, -1, 2), H_inv).reshape(4, 2)
    except np.linalg.LinAlgError:
        reasons.append("singular_homography")
        projected = None

    if projected is not None:
        if not _is_convex_quad(projected):
            reasons.append("non_convex_projected_quad")
        else:
            cad_area = max(_polygon_area(cad_quad), 1.0)
            proj_area = _polygon_area(projected) / max(nominal_scale**2, 1e-6)
            # Expected real area in nominal units is ~cad_area / nominal_scale^2 -> ratio ~ proj_area / cad_area
            area_ratio = (proj_area * (nominal_scale**2)) / cad_area
            # Note: proj_area already divided by nominal_scale^2? Wait:
            # projected is in real coords; cad_quad is in cad coords.
            # If real == cad/nominal_scale, then area(projected) * nominal_scale^2 == cad_area.
            area_ratio = (_polygon_area(projected) * (nominal_scale**2)) / cad_area
            if not (cfg.min_area_ratio <= area_ratio <= cfg.max_area_ratio):
                reasons.append(f"area_ratio_out_of_bounds({area_ratio:.2f})")

    # Spatial spread of inliers in CAD foreground so matches aren't collapsed to one corner.
    if n_inliers >= 4 and inlier_mask is not None:
        inl_pts = dst_pts.reshape(-1, 2)[inlier_mask.ravel().astype(bool)]
        span_x = float(inl_pts[:, 0].max() - inl_pts[:, 0].min()) / max(x1 - x0, 1)
        span_y = float(inl_pts[:, 1].max() - inl_pts[:, 1].min()) / max(y1 - y0, 1)
        if min(span_x, span_y) < cfg.min_inlier_spread_ratio:
            reasons.append(f"clustered_inliers(span={span_x:.2f}x{span_y:.2f})")

    return len(reasons) == 0, reasons, n_inliers, inlier_ratio


def validate_affine(
    M: Optional[np.ndarray],
    cad_shape: Tuple[int, int],
    real_shape: Tuple[int, int],
    cfg: AlignmentConfig,
    require_inliers: bool = True,
    n_inliers: int = 0,
    n_matches: int = 0,
) -> Tuple[bool, List[str]]:
    """Validate a 2x3 affine warp matrix mapping real -> cad."""
    reasons: List[str] = []
    if M is None or M.shape != (2, 3) or not np.isfinite(M).all():
        return False, ["non_finite_affine"]

    h_cad, w_cad = cad_shape
    h_real, w_real = real_shape
    nominal_scale = float(np.sqrt((h_cad * w_cad) / max(h_real * w_real, 1)))
    A = M[:, :2] / nominal_scale
    det = float(np.linalg.det(A))
    sv = np.linalg.svd(A, compute_uv=False)

    if det <= 0:
        reasons.append(f"affine_negative_det({det:.3f})")
    else:
        scale_est = float(np.sqrt(det))
        if not (cfg.min_affine_scale <= scale_est <= cfg.max_affine_scale):
            reasons.append(f"affine_scale_out_of_bounds({scale_est:.3f})")
    if sv[1] < 1e-6 or (sv[0] / sv[1]) > cfg.max_singular_ratio:
        reasons.append(f"affine_shear({sv[0] / max(sv[1], 1e-6):.2f})")

    if require_inliers:
        ratio = n_inliers / max(n_matches, 1)
        if n_inliers < cfg.min_affine_inliers:
            reasons.append(f"affine_low_inliers({n_inliers})")
        if ratio < cfg.min_affine_inlier_ratio:
            reasons.append(f"affine_low_ratio({ratio:.2f})")

    return len(reasons) == 0, reasons


def _match_features(
    cad_gray: np.ndarray,
    real_gray: np.ndarray,
    cad_roi_mask: np.ndarray,
    detector_type: str,
    cfg: AlignmentConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """Detect and ratio-filter keypoints between masked CAD and real image."""
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    cad_eq = clahe.apply(cad_gray)
    real_eq = clahe.apply(real_gray)

    if detector_type == "SIFT":
        det = cv2.SIFT_create(nfeatures=cfg.max_sift_features)
        norm = cv2.NORM_L2
    else:
        det = cv2.ORB_create(nfeatures=cfg.max_orb_features)
        norm = cv2.NORM_HAMMING

    kp_cad, des_cad = det.detectAndCompute(cad_eq, cad_roi_mask)
    kp_real, des_real = det.detectAndCompute(real_eq, None)

    if des_cad is None or des_real is None or len(kp_cad) < 6 or len(kp_real) < 6:
        return np.empty((0, 1, 2), dtype=np.float32), np.empty((0, 1, 2), dtype=np.float32)

    matcher = cv2.BFMatcher(norm)
    knn = matcher.knnMatch(des_cad, des_real, k=2)
    good = []
    for pair in knn:
        if len(pair) == 2 and pair[0].distance < cfg.lowe_ratio * pair[1].distance:
            good.append(pair[0])

    if not good:
        return np.empty((0, 1, 2), dtype=np.float32), np.empty((0, 1, 2), dtype=np.float32)

    src_pts = np.float32([kp_real[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_cad[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    return src_pts, dst_pts


def _gradient_magnitude_norm(bgr: np.ndarray, ksize: int = 5) -> np.ndarray:
    """Normalized Sobel gradient magnitude invariant to flat CAD vs real color differences."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    blur = cv2.GaussianBlur(gray, (ksize, ksize), 0)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    p99 = float(np.percentile(mag, 99.5)) + 1e-6
    return np.clip(mag / p99, 0.0, 1.0)


def _align_gradient_ecc(
    cad_bgr: np.ndarray,
    real_bgr: np.ndarray,
    cad_fg_mask: np.ndarray,
    cfg: AlignmentConfig,
) -> Tuple[bool, Optional[np.ndarray], float, List[str]]:
    """Multi-scale gradient-magnitude ECC affine fallback/refinement."""
    h_cad, w_cad = cad_bgr.shape[:2]
    h_real, w_real = real_bgr.shape[:2]

    # Rescale real to CAD dimensions first if camera resolutions differ.
    sx = w_cad / float(w_real)
    sy = h_cad / float(h_real)
    if (w_real, h_real) != (w_cad, h_cad):
        real_resized = cv2.resize(real_bgr, (w_cad, h_cad), interpolation=cv2.INTER_AREA)
    else:
        real_resized = real_bgr

    work_w = 720
    work_scale = work_w / float(w_cad)
    work_h = max(64, int(round(h_cad * work_scale)))

    cad_s = cv2.resize(cad_bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)
    real_s = cv2.resize(real_resized, (work_w, work_h), interpolation=cv2.INTER_AREA)
    mask_s = cv2.resize(
        (cad_fg_mask > 0).astype(np.uint8) * 255, (work_w, work_h), interpolation=cv2.INTER_NEAREST
    )
    roi_s = cv2.dilate(mask_s, np.ones((25, 25), np.uint8))

    g_cad = _gradient_magnitude_norm(cad_s, ksize=5)
    g_real = _gradient_magnitude_norm(real_s, ksize=5)

    warp_inv = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, cfg.ecc_max_iters, cfg.ecc_eps)
    try:
        cc, warp_inv = cv2.findTransformECC(
            g_cad, g_real, warp_inv, cv2.MOTION_AFFINE, criteria, roi_s, 5
        )
    except cv2.error as exc:
        return False, None, 0.0, [f"ecc_error:{exc}"]

    if not np.isfinite(cc) or cc < cfg.min_ecc_correlation:
        return False, None, float(cc) if np.isfinite(cc) else 0.0, [f"low_ecc_corr({cc:.3f})"]

    # warp_inv maps cad_s -> real_s (used with WARP_INVERSE_MAP). Invert to get real -> cad.
    warp_full_inv = warp_inv.astype(np.float64)
    warp_full_inv[0, 2] /= work_scale
    warp_full_inv[1, 2] /= work_scale

    M_inv_3x3 = np.vstack([warp_full_inv, [0.0, 0.0, 1.0]])
    try:
        M_resized_to_cad = np.linalg.inv(M_inv_3x3)[:2, :]
    except np.linalg.LinAlgError:
        return False, None, float(cc), ["singular_ecc_warp"]

    # Compose with initial resolution scaling (real_orig -> real_resized -> cad).
    S_res = np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    M_real_to_cad = (np.vstack([M_resized_to_cad, [0.0, 0.0, 1.0]]) @ S_res)[:2, :]

    ok, reasons = validate_affine(
        M_real_to_cad, (h_cad, w_cad), (h_real, w_real), cfg, require_inliers=False
    )
    if not ok:
        return False, None, float(cc), reasons

    return True, M_real_to_cad, float(cc), []


def align_real_to_cad(
    cad_bgr: np.ndarray,
    real_bgr: np.ndarray,
    cad_mask: np.ndarray,
    cfg: AlignmentConfig,
) -> AlignmentResult:
    """Align a real inspection image into the CAD reference frame with strict verification."""
    h_cad, w_cad = cad_bgr.shape[:2]
    h_real, w_real = real_bgr.shape[:2]

    fg_binary = (cad_mask > 0).astype(np.uint8) * 255
    if fg_binary.sum() == 0:
        # Fallback to non-black CAD pixels if stencil mask is empty.
        fg_binary = (cv2.cvtColor(cad_bgr, cv2.COLOR_BGR2GRAY) > 8).astype(np.uint8) * 255
    roi_mask = cv2.dilate(fg_binary, np.ones((25, 25), np.uint8))

    ys, xs = np.where(fg_binary > 0)
    if len(xs) > 0:
        fg_bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
    else:
        fg_bbox = (0, 0, w_cad - 1, h_cad - 1)

    cad_gray = cv2.cvtColor(cad_bgr, cv2.COLOR_BGR2GRAY)
    real_gray = cv2.cvtColor(real_bgr, cv2.COLOR_BGR2GRAY)
    rejection_reasons: List[str] = []

    best_src = np.empty((0, 1, 2), dtype=np.float32)
    best_dst = np.empty((0, 1, 2), dtype=np.float32)

    # 1. Primary & Secondary Feature Homography (SIFT -> ORB) with USAC_MAGSAC + strict checks.
    for detector in ("SIFT", "ORB"):
        src_pts, dst_pts = _match_features(cad_gray, real_gray, roi_mask, detector, cfg)
        if len(src_pts) > len(best_src):
            best_src, best_dst = src_pts, dst_pts

        if len(src_pts) >= 4:
            H, inl_mask = cv2.findHomography(
                src_pts,
                dst_pts,
                method=cv2.USAC_MAGSAC,
                ransacReprojThreshold=cfg.ransac_reproj_thresh,
                confidence=0.999,
                maxIters=3000,
            )
            ok, reasons, n_inl, inl_ratio = validate_homography(
                H, (h_cad, w_cad), (h_real, w_real), fg_bbox, src_pts, dst_pts, inl_mask, cfg
            )
            if ok and H is not None:
                H = H / H[2, 2]
                aligned = cv2.warpPerspective(
                    real_bgr, H, (w_cad, h_cad), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
                )
                conf = float(np.clip(0.55 + 0.45 * min(inl_ratio / 0.6, 1.0), 0.0, 0.99))
                return AlignmentResult(
                    aligned_bgr=aligned,
                    method=f"HOMOGRAPHY_{detector}",
                    status="OK",
                    confidence=conf,
                    inliers=n_inl,
                    total_matches=len(src_pts),
                    inlier_ratio=float(inl_ratio),
                    ecc_correlation=0.0,
                    warp_matrix=H.tolist(),
                    rejection_reasons=[],
                )
            rejection_reasons.append(f"{detector}_H_rejected:[{','.join(reasons)}]")
        else:
            rejection_reasons.append(f"{detector}_insufficient_matches({len(src_pts)})")

    # 2. Fallback 1: Feature-based Affine2D (more constrained DoF, immune to perspective blowup).
    if len(best_src) >= 3:
        M_aff, inl_aff = cv2.estimateAffine2D(
            best_src,
            best_dst,
            method=cv2.USAC_MAGSAC,
            ransacReprojThreshold=cfg.ransac_reproj_thresh,
            maxIters=3000,
            confidence=0.995,
        )
        n_inl_aff = int(inl_aff.ravel().astype(bool).sum()) if inl_aff is not None else 0
        ok_aff, aff_reasons = validate_affine(
            M_aff,
            (h_cad, w_cad),
            (h_real, w_real),
            cfg,
            require_inliers=True,
            n_inliers=n_inl_aff,
            n_matches=len(best_src),
        )
        if ok_aff and M_aff is not None:
            aligned = cv2.warpAffine(
                real_bgr, M_aff, (w_cad, h_cad), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            ratio = n_inl_aff / max(len(best_src), 1)
            conf = float(np.clip(0.45 + 0.40 * min(ratio / 0.5, 1.0), 0.0, 0.90))
            return AlignmentResult(
                aligned_bgr=aligned,
                method="AFFINE_FEATURE",
                status="FALLBACK_AFFINE",
                confidence=conf,
                inliers=n_inl_aff,
                total_matches=len(best_src),
                inlier_ratio=float(ratio),
                ecc_correlation=0.0,
                warp_matrix=np.vstack([M_aff, [0.0, 0.0, 1.0]]).tolist(),
                rejection_reasons=rejection_reasons,
            )
        rejection_reasons.append(f"AFFINE_FEATURE_rejected:[{','.join(aff_reasons)}]")

    # 3. Fallback 2: Multi-scale Gradient-Magnitude ECC Affine (robust across CAD-to-Real domain gap).
    if cfg.enable_ecc_refinement:
        ok_ecc, M_ecc, ecc_cc, ecc_reasons = _align_gradient_ecc(cad_bgr, real_bgr, fg_binary, cfg)
        if ok_ecc and M_ecc is not None:
            aligned = cv2.warpAffine(
                real_bgr, M_ecc, (w_cad, h_cad), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            conf = float(np.clip(0.35 + 0.65 * ecc_cc, 0.0, 0.96))
            return AlignmentResult(
                aligned_bgr=aligned,
                method="AFFINE_ECC",
                status="FALLBACK_ECC",
                confidence=conf,
                inliers=0,
                total_matches=len(best_src),
                inlier_ratio=0.0,
                ecc_correlation=float(ecc_cc),
                warp_matrix=np.vstack([M_ecc, [0.0, 0.0, 1.0]]).tolist(),
                rejection_reasons=rejection_reasons,
            )
        rejection_reasons.append(f"AFFINE_ECC_rejected:[{','.join(ecc_reasons)}]")

    # 4. Safe Final Fallback: Do NOT apply an unstable warp; return aspect-matched unwarped frame.
    if (w_real, h_real) != (w_cad, h_cad):
        unwarped = cv2.resize(real_bgr, (w_cad, h_cad), interpolation=cv2.INTER_AREA)
    else:
        unwarped = real_bgr.copy()

    return AlignmentResult(
        aligned_bgr=unwarped,
        method="IDENTITY_FALLBACK",
        status="FALLBACK_IDENTITY",
        confidence=0.15,
        inliers=0,
        total_matches=len(best_src),
        inlier_ratio=0.0,
        ecc_correlation=0.0,
        warp_matrix=np.eye(3, dtype=np.float64).tolist(),
        rejection_reasons=rejection_reasons,
    )
