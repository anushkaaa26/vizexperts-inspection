"""Submission-grade side-by-side + dashboard + 2x2 overview visual renderer."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .alignment import AlignmentResult
from .config import VisualizationConfig
from .scoring import PartInspectionResult

_FONT_CANDIDATES = (
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/SFNS.ttf",
    "/Library/Fonts/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)
_MONO_CANDIDATES = (
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Courier.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
)


def _load_font(size: int, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = _MONO_CANDIDATES if mono else _FONT_CANDIDATES
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _bgr_to_rgb(color_bgr: Tuple[int, int, int]) -> Tuple[int, int, int]:
    return (color_bgr[2], color_bgr[1], color_bgr[0])


def _resize_to_width(img: np.ndarray, target_w: int) -> Tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    scale = target_w / float(w)
    target_h = int(round(h * scale))
    resized = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def _truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def _boxes_overlap(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int], pad: int = 8) -> bool:
    return not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or a[3] + pad <= b[1] or b[3] + pad <= a[1])


def _draw_part_overlays(
    base_bgr: np.ndarray,
    results: List[PartInspectionResult],
    clean_masks: Dict[int, np.ndarray],
    cfg: VisualizationConfig,
    draw_absent_badges: bool = True,
) -> np.ndarray:
    """Apply translucent Green/Red part overlays, crisp contours, and non-overlapping absent rings."""
    overlay = base_bgr.copy()

    ordered = sorted(
        [r for r in results if r.status != "OCCLUDED" and r.stencil_value in clean_masks],
        key=lambda r: (0 if r.is_large_panel else 1, -r.clean_mask_pixels),
    )

    for res in ordered:
        mask = clean_masks[res.stencil_value] > 0
        if res.status == "PRESENT":
            alpha = 0.08 if res.is_large_panel else cfg.overlay_alpha_present
            color = cfg.present_color_bgr
        else:
            alpha = cfg.overlay_alpha_absent
            color = cfg.absent_color_bgr

        overlay[mask] = (
            (1.0 - alpha) * overlay[mask].astype(np.float32) + alpha * np.array(color, dtype=np.float32)
        ).astype(np.uint8)

    canvas = overlay

    # Draw crisp contours for PRESENT parts (no text labels on small parts -> zero clutter).
    for res in ordered:
        if res.status != "PRESENT":
            continue
        mask_u8 = clean_masks[res.stencil_value]
        cnts, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        thickness = 3 if res.is_large_panel else 4
        cv2.drawContours(canvas, cnts, -1, cfg.present_color_bgr, thickness, lineType=cv2.LINE_AA)

    absent_list = [r for r in ordered if r.status == "ABSENT"]
    ring_zones: List[Tuple[int, int, int, int]] = []
    badge_specs: List[Tuple[str, Tuple[int, int], int]] = []
    h, w = canvas.shape[:2]

    # First pass: draw contours + concentric marker rings and reserve ring bounding boxes.
    for res in absent_list:
        mask_u8 = clean_masks[res.stencil_value]
        cnts, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, cnts, -1, (255, 255, 255), 7, lineType=cv2.LINE_AA)
        cv2.drawContours(canvas, cnts, -1, cfg.absent_color_bgr, 4, lineType=cv2.LINE_AA)

        if res.centroid_xy is not None and res.bbox_xyxy is not None:
            cx, cy = int(round(res.centroid_xy[0])), int(round(res.centroid_xy[1]))
            x0, y0, x1, y1 = res.bbox_xyxy
            radius = max(56, int(0.65 * max(x1 - x0, y1 - y0)))
            outer_r = radius + 28
            cv2.circle(canvas, (cx, cy), radius + 12, (255, 255, 255), 5, lineType=cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), radius + 12, cfg.absent_color_bgr, 3, lineType=cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), outer_r, (0, 215, 255), 3, lineType=cv2.LINE_AA)
            ring_zones.append((cx - outer_r, cy - outer_r, cx + outer_r, cy + outer_r))
            badge_specs.append((f"#{res.stencil_value}", (cx, cy), outer_r))

    # Second pass: place clean anti-aliased #ID pill badges strictly outside all rings & badges.
    if draw_absent_badges and badge_specs:
        pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)
        badge_font = _load_font(max(36, int(round(w * 0.016))))
        placed_boxes: List[Tuple[int, int, int, int]] = []
        red_rgb = _bgr_to_rgb(cfg.absent_color_bgr)

        angles_deg = [-90, -45, -135, 180, 0, 45, 135, 90]

        for tag, (cx, cy), outer_r in badge_specs:
            tb = draw.textbbox((0, 0), tag, font=badge_font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            pw, ph = tw + 28, th + 22

            chosen_box: Optional[Tuple[int, int, int, int]] = None
            chosen_anchor: Tuple[int, int] = (cx, cy - outer_r)

            for dist_mult in (1.30, 1.80, 2.35):
                dist = int(outer_r * dist_mult) + ph // 2
                for ang in angles_deg:
                    rad = np.deg2rad(ang)
                    bx_c = int(round(cx + dist * np.cos(rad)))
                    by_c = int(round(cy + dist * np.sin(rad)))
                    bx0 = int(np.clip(bx_c - pw // 2, 16, w - pw - 16))
                    by0 = int(np.clip(by_c - ph // 2, 16, h - ph - 16))
                    cand = (bx0, by0, bx0 + pw, by0 + ph)

                    if any(_boxes_overlap(cand, pb, pad=12) for pb in placed_boxes):
                        continue
                    if any(_boxes_overlap(cand, rz, pad=8) for rz in ring_zones):
                        continue
                    chosen_box = cand
                    ang_to_badge = np.arctan2((by0 + ph / 2) - cy, (bx0 + pw / 2) - cx)
                    chosen_anchor = (
                        int(round(cx + outer_r * np.cos(ang_to_badge))),
                        int(round(cy + outer_r * np.sin(ang_to_badge))),
                    )
                    break
                if chosen_box is not None:
                    break

            if chosen_box is None:
                bx0 = int(np.clip(cx - pw // 2, 16, w - pw - 16))
                by0 = int(np.clip(cy - outer_r - ph - 18, 16, h - ph - 16))
                chosen_box = (bx0, by0, bx0 + pw, by0 + ph)

            placed_boxes.append(chosen_box)
            bx0, by0, bx1, by1 = chosen_box
            bc = ((bx0 + bx1) // 2, (by0 + by1) // 2)
            draw.line([chosen_anchor, bc], fill=(255, 215, 0), width=4)
            draw.rounded_rectangle(chosen_box, radius=10, fill=(20, 22, 30), outline=red_rgb, width=4)
            draw.text((bx0 + 14, by0 + 7), tag, font=badge_font, fill=(255, 255, 255))

        canvas = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)

    return canvas


def _render_dashboard_panel(
    panel_h: int,
    sample_id: str,
    set_name: str,
    has_baseline: bool,
    alignment: AlignmentResult,
    results: List[PartInspectionResult],
    cfg: VisualizationConfig,
) -> np.ndarray:
    """Render crisp anti-aliased right-hand audit dashboard using Pillow."""
    dw = cfg.dashboard_width
    bg_rgb = _bgr_to_rgb(cfg.bg_dark_bgr)
    card_rgb = _bgr_to_rgb(cfg.card_bg_bgr)
    border_rgb = _bgr_to_rgb(cfg.border_bgr)
    present_rgb = _bgr_to_rgb(cfg.present_color_bgr)
    absent_rgb = _bgr_to_rgb(cfg.absent_color_bgr)

    img = Image.new("RGB", (dw, panel_h), bg_rgb)
    draw = ImageDraw.Draw(img)

    f_title = _load_font(23)
    f_sub = _load_font(15)
    f_sec = _load_font(15)
    f_body = _load_font(15)
    f_small = _load_font(13)
    f_kpi = _load_font(32)
    f_mono = _load_font(13, mono=True)

    present = [r for r in results if r.status == "PRESENT"]
    absent = [r for r in results if r.status == "ABSENT"]
    occluded = [r for r in results if r.status == "OCCLUDED"]

    pad = 24
    y = 22

    draw.text((pad, y), "INSPECTION DASHBOARD", font=f_title, fill=(240, 244, 250))
    y += 32
    draw.text((pad, y), f"Sample: {_truncate_text(sample_id, 42)}", font=f_sub, fill=(176, 188, 208))
    y += 22
    mode_lbl = "Mode: CAD + Real Baseline (BG_00)" if has_baseline else "Mode: CAD Reference Only"
    draw.text((pad, y), f"Set: {set_name}  |  {mode_lbl}", font=f_small, fill=(142, 156, 180))
    y += 24
    draw.line([(pad, y), (dw - pad, y)], fill=border_rgb, width=1)
    y += 16

    # Alignment status card
    card_h = 104
    draw.rounded_rectangle([(pad, y), (dw - pad, y + card_h)], radius=8, fill=card_rgb, outline=border_rgb, width=1)
    aln_rgb = (86, 224, 122) if alignment.status != "FALLBACK_IDENTITY" else (245, 110, 80)
    draw.text((pad + 14, y + 10), "ALIGNMENT", font=f_small, fill=(154, 168, 190))
    draw.text((pad + 14, y + 30), f"{alignment.status} ({alignment.method})", font=f_body, fill=aln_rgb)
    if alignment.inliers > 0:
        stat_str = f"Inliers: {alignment.inliers}/{alignment.total_matches} ({alignment.inlier_ratio:.0%})  |  Conf: {alignment.confidence:.2f}"
    else:
        stat_str = f"ECC Corr: {alignment.ecc_correlation:.3f}  |  Confidence: {alignment.confidence:.2f}"
    draw.text((pad + 14, y + 54), stat_str, font=f_small, fill=(214, 222, 236))

    bar_x0, bar_x1, bar_y = pad + 14, dw - pad - 14, y + 80
    draw.rounded_rectangle([(bar_x0, bar_y), (bar_x1, bar_y + 10)], radius=4, fill=(48, 54, 68))
    fill_x = int(bar_x0 + (bar_x1 - bar_x0) * float(np.clip(alignment.confidence, 0.0, 1.0)))
    draw.rounded_rectangle([(bar_x0, bar_y), (max(bar_x0 + 6, fill_x), bar_y + 10)], radius=4, fill=aln_rgb)
    y += card_h + 16

    # KPI Summary Cards
    gap = 12
    box_w = (dw - 2 * pad - 2 * gap) // 3
    box_h = 80
    kpis = [
        ("PRESENT", str(len(present)), present_rgb, present_rgb),
        ("ABSENT", str(len(absent)), absent_rgb if absent else (120, 210, 145), absent_rgb if absent else border_rgb),
        ("OCCLUDED", str(len(occluded)), (160, 170, 188), border_rgb),
    ]
    for idx, (lbl, val, val_col, out_col) in enumerate(kpis):
        bx0 = pad + idx * (box_w + gap)
        draw.rounded_rectangle([(bx0, y), (bx0 + box_w, y + box_h)], radius=8, fill=card_rgb, outline=out_col, width=1)
        draw.text((bx0 + 14, y + 10), lbl, font=f_small, fill=(166, 178, 198))
        draw.text((bx0 + 14, y + 32), val, font=f_kpi, fill=val_col)
    y += box_h + 20

    # Absent Parts Section
    draw.text((pad, y), "ABSENT PARTS (DETECTED MISSING)", font=f_sec, fill=(240, 244, 250))
    y += 24
    draw.line([(pad, y), (dw - pad, y)], fill=border_rgb, width=1)
    y += 12

    if not absent:
        draw.rounded_rectangle([(pad, y), (dw - pad, y + 50)], radius=8, fill=(28, 52, 38), outline=present_rgb, width=1)
        draw.text((pad + 14, y + 16), "All visible CAD parts verified PRESENT.", font=f_body, fill=(186, 246, 200))
        y += 66
    else:
        for res in sorted(absent, key=lambda r: -r.confidence):
            if y + 66 > panel_h - 32:
                draw.text((pad, y + 8), "... (see JSON report for full list)", font=f_small, fill=(180, 186, 198))
                y += 28
                break
            draw.rounded_rectangle([(pad, y), (dw - pad, y + 58)], radius=8, fill=(48, 28, 34), outline=absent_rgb, width=1)
            title = f"#{res.stencil_value}  {_truncate_text(res.name, 34)}"
            conf_txt = f"Conf: {res.confidence:.2f}"
            draw.text((pad + 12, y + 9), title, font=f_body, fill=(255, 238, 238))
            cb = draw.textbbox((0, 0), conf_txt, font=f_body)
            draw.text((dw - pad - 12 - (cb[2] - cb[0]), y + 9), conf_txt, font=f_body, fill=(255, 130, 130))
            sub = f"Presence Score: {res.presence_score:.2f}  |  {res.reason.replace('_', ' ')}"
            draw.text((pad + 12, y + 33), _truncate_text(sub, 58), font=f_small, fill=(205, 188, 194))
            y += 66

    # Lowest-Margin Present Parts Summary
    if present and y + 76 < panel_h - 16:
        y += 6
        draw.text((pad, y), "LOWEST-MARGIN PRESENT PARTS", font=f_sec, fill=(182, 194, 214))
        y += 22
        draw.line([(pad, y), (dw - pad, y)], fill=border_rgb, width=1)
        y += 10
        for res in sorted(present, key=lambda r: r.presence_score)[:7]:
            if y + 24 > panel_h - 16:
                break
            line = f"#{res.stencil_value:<2d} {_truncate_text(res.name, 30):<30s}  score={res.presence_score:.2f}  conf={res.confidence:.2f}"
            draw.text((pad + 2, y), line, font=f_mono, fill=(166, 222, 182))
            y += 22

    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def render_inspection_report(
    cad_bgr: np.ndarray,
    alignment: AlignmentResult,
    results: List[PartInspectionResult],
    clean_masks: Dict[int, np.ndarray],
    sample_id: str,
    set_name: str,
    has_baseline: bool,
    cfg: VisualizationConfig,
) -> np.ndarray:
    """Compose side-by-side CAD + Aligned Real + Dashboard PNG."""
    cad_annotated = _draw_part_overlays(cad_bgr, results, clean_masks, cfg, draw_absent_badges=False)
    real_annotated = _draw_part_overlays(
        alignment.aligned_bgr, results, clean_masks, cfg, draw_absent_badges=True
    )

    cad_panel, _ = _resize_to_width(cad_annotated, cfg.panel_width)
    real_panel, _ = _resize_to_width(real_annotated, cfg.panel_width)
    panel_h = cad_panel.shape[0]
    total_w = 2 * cfg.panel_width + cfg.dashboard_width + 24

    # Crisp header via Pillow
    header_img = Image.new("RGB", (total_w, cfg.header_height), (18, 20, 26))
    hdraw = ImageDraw.Draw(header_img)
    hfont = _load_font(22)
    hdraw.text((24, 23), "CAD REFERENCE (FG_00 + STENCIL MASK)", font=hfont, fill=(224, 232, 246))
    hdraw.text(
        (cfg.panel_width + 36, 23),
        "ALIGNED REAL IMAGE (GREEN = PRESENT, RED = ABSENT)",
        font=hfont,
        fill=(224, 232, 246),
    )
    header = cv2.cvtColor(np.asarray(header_img), cv2.COLOR_RGB2BGR)

    dashboard = _render_dashboard_panel(
        panel_h, sample_id, set_name, has_baseline, alignment, results, cfg
    )

    sep = np.full((panel_h, 12, 3), cfg.bg_dark_bgr, dtype=np.uint8)
    body = np.hstack([cad_panel, sep, real_panel, sep, dashboard])
    return np.vstack([header, body])


def render_overview_grid(
    tile_entries: Sequence[Tuple[str, Path, Dict[str, object]]],
    output_path: Path,
) -> Path:
    """Create a 2x2 overview grid image summarizing the main test cases side by side."""
    if not tile_entries:
        raise ValueError("No tile entries provided for overview grid.")

    selected = list(tile_entries)[:4]
    tile_w, tile_h = 1280, 440
    pad = 18
    banner_h = 72
    grid_w = 2 * tile_w + 3 * pad
    grid_h = banner_h + 2 * tile_h + 3 * pad

    canvas = Image.new("RGB", (grid_w, grid_h), (16, 18, 24))
    draw = ImageDraw.Draw(canvas)

    f_banner = _load_font(28)
    f_sub = _load_font(15)
    f_tile = _load_font(18)
    f_meta = _load_font(14)

    draw.text(
        (pad, 14),
        "VizExperts CAD-to-Real Part Presence Inspection — Overview Grid",
        font=f_banner,
        fill=(240, 244, 250),
    )
    draw.text(
        (pad, 48),
        "Side-by-side visual review across root test images (CAD + BG_00 baseline) and TestCase2 (CAD-only)",
        font=f_sub,
        fill=(152, 166, 190),
    )

    for idx, (label, png_path, summary) in enumerate(selected):
        row = idx // 2
        col = idx % 2
        tx0 = pad + col * (tile_w + pad)
        ty0 = banner_h + pad + row * (tile_h + pad)

        draw.rounded_rectangle(
            [(tx0, ty0), (tx0 + tile_w, ty0 + tile_h)],
            radius=10,
            fill=(26, 30, 38),
            outline=(62, 70, 88),
            width=2,
        )

        present_cnt = summary["present_count"]
        absent_cnt = summary["absent_count"]
        absent_parts = summary.get("absent_parts", [])
        aln_status = summary["alignment_status"]
        aln_conf = summary["alignment_confidence"]

        status_col = (245, 86, 86) if absent_cnt > 0 else (82, 218, 114)
        missing_txt = (
            ", ".join(
                f"#{p['stencil_value']} {_truncate_text(p['name'], 22)} ({p['confidence']:.2f})"
                for p in absent_parts
            )
            if absent_parts
            else "None (all visible parts verified present)"
        )
        draw.text((tx0 + 16, ty0 + 10), label, font=f_tile, fill=(238, 242, 248))
        badge_txt = f"PRESENT: {present_cnt}  |  ABSENT: {absent_cnt}  |  {aln_status} ({aln_conf:.2f})"
        bb = draw.textbbox((0, 0), badge_txt, font=f_meta)
        draw.text((tx0 + tile_w - 16 - (bb[2] - bb[0]), ty0 + 12), badge_txt, font=f_meta, fill=status_col)
        draw.text(
            (tx0 + 16, ty0 + 36),
            f"Missing: {_truncate_text(missing_txt, 122)}",
            font=f_meta,
            fill=(182, 192, 210),
        )

        tile_img = Image.open(png_path).convert("RGB")
        avail_w = tile_w - 16
        avail_h = tile_h - 68
        scale = min(avail_w / tile_img.width, avail_h / tile_img.height)
        nw, nh = int(round(tile_img.width * scale)), int(round(tile_img.height * scale))
        resized = tile_img.resize((nw, nh), Image.Resampling.LANCZOS)
        ox = tx0 + (tile_w - nw) // 2
        oy = ty0 + 60 + (avail_h - nh) // 2
        canvas.paste(resized, (ox, oy))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG")
    return output_path
