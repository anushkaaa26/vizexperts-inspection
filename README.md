<div align="center">

# CAD-to-Real Part Presence Inspection & Metric Metrology

**Zero-Shot Cross-Domain Computer Vision Pipeline for Automated Industrial Assembly Verification**

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV 4.13](https://img.shields.io/badge/OpenCV-4.13-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![Pytest](https://img.shields.io/badge/Tests-5%2F5%20Passing-2EA44F?style=for-the-badge&logo=pytest&logoColor=white)](tests/test_pipeline.py)
[![Zero-Shot CV](https://img.shields.io/badge/Mode-Zero--Shot%20CAD--to--Real-F97316?style=for-the-badge)](#architecture)
[![Metrology Ready](https://img.shields.io/badge/PS2-6--DoF%20GD%26T%20Architecture-0EA5E9?style=for-the-badge)](ARCHITECTURE_PS2.md)

<p>
  <a href="#-benchmark-results">Benchmark Results</a> •
  <a href="#-what-makes-this-engineering-different">Engineering Highlights</a> •
  <a href="#-pipeline-architecture">Architecture</a> •
  <a href="#-interactive-visual-gallery">Visual Gallery</a> •
  <a href="#-problem-statement-2-6-dof-metric-metrology">Problem Statement 2</a> •
  <a href="#-quick-start">Quick Start</a>
</p>

![VizExperts CAD-to-Real Inspection Overview Grid](outputs/overview_grid.png)

</div>

---

## 🎯 Executive Summary

Industrial visual inspection rarely looks like clean lab benchmarks. Synthetic CAD renders (`FG_00.png`) have **flat material colors on pure black backgrounds**, while shop-floor photographs (`BG_00*.png`) show **painted matte-grey assemblies over busy real-world backgrounds** under shifting viewpoints and lighting.

This project implements a **deterministic, zero-shot, production-ready computer vision pipeline** that aligns real inspection photographs into CAD stencil coordinates (`Mask_00_00.bmp` + `0000.json`), isolates genuine visible surfaces from stencil anti-aliasing artifacts, scores per-part physical presence across **multiple orthogonal geometric & appearance signals**, and exports submission-grade **side-by-side visual dashboards** and **structured JSON audit reports**.

> **Zero training labels required.** Works both in **CAD-Only mode** (no baseline photo available, as in `TestCase2/`) and **CAD + Baseline (`BG_00.png`) mode** (lighting-invariant, shift-tolerant comparison across `BG_00_TestImage*.png`).

---

## 📊 Benchmark Results

Verified across all **5 inspection cases** (`59` visible part inspections, `0` false positives, `0` missed removals):

| Sample | Inspection Mode | Alignment Stage | Present | Absent | Detected Missing Parts (`Stencil ID`, `Confidence`) | Audit |
| :--- | :--- | :--- | :---: | :---: | :--- | :---: |
| **`root__BG_00`** | CAD-Only | `FALLBACK_ECC` (`0.72`) | `14` | `0` | *None — all 14 visible CAD parts verified present* | [JSON](outputs/root__BG_00_report.json) |
| **`root__BG_00_TestImage`** | CAD + `BG_00` | `FALLBACK_ECC` (`0.72`) | `12` | `2` | `#10 large_washer_1` (`1.00`), `#24 hex nut ...1.021` (`0.98`) | [JSON](outputs/root__BG_00_TestImage_report.json) |
| **`root__BG_00_TestImage2`** | CAD + `BG_00` | `FALLBACK_ECC` (`0.72`) | `14` | `0` | *None — shifted/rotated top-right bolt & washer verified present* | [JSON](outputs/root__BG_00_TestImage2_report.json) |
| **`root__BG_00_TestImage3`** | CAD + `BG_00` | `FALLBACK_ECC` (`0.72`) | `13` | `1` | `#25 hex nut ...1.017` (`0.65`), while washer `#7` stays `PRESENT` | [JSON](outputs/root__BG_00_TestImage3_report.json) |
| **`TestCase2__BG_00`** | CAD-Only | `FALLBACK_ECC` (`0.82`) | `6` | `2` | `#30 Bolts_M8_2` (`0.63`), `#31 Bolts_M8_1` (`0.65`) | [JSON](outputs/TestCase2__BG_00_report.json) |

---

## 💡 What Makes This Engineering Different

Instead of wrapping naive `cv2.findHomography` + pixel differencing, this pipeline diagnoses and solves **three real-world failure modes** discovered directly in the VizExperts dataset:

1. **Catching Catastrophic Feature-Matching Warps (`SIFT` / `ORB` Domain Gap)**
   - *Failure Mode:* Real photos contain 3,900+ keypoints on patterned backgrounds (bedsheet, cushion, wall outlets) vs. 236–433 keypoints on synthetic CAD renders—causing `USAC_MAGSAC` homographies to collapse (`det < 0`, `shear > 15x`, bowtie quads) on only 3–6 spurious inliers.
   - *Solution:* [`validate_homography`](src/alignment.py) enforces strict bounds on determinant, singular-value anisotropy, perspective horizon, projected corner-quad convexity & area ratio, inlier ratio, and spatial spread—automatically rejecting unstable warps and falling back to **multi-scale Gradient-Magnitude ECC (`AFFINE_ECC`)**, achieving `0.56–0.73` gradient correlation invariant to CAD vs. real color differences.

2. **Eliminating Stencil-Buffer Anti-Aliasing Artifacts (`Mask_00_00.bmp`)**
   - *Failure Mode:* `Mask_00_00.bmp` encodes part IDs in the **Red BGR channel** and contains 1-pixel anti-aliasing interpolation seams between adjacent parts (e.g., `(Box=32 + Cover=2)/2 = 17`), creating hundreds of phantom speckles for occluded internal nuts/washers.
   - *Solution:* [`extract_clean_part_mask`](src/scoring.py) applies `3x3` morphological opening + connected-component filtering (`area >= 16 px`, `clean_px >= 25`), separating genuine visible parts (`3,107–2,672,128 px`) from occluded sub-pixel seams (`OCCLUDED`) with 100% precision.

3. **Distinguishing Pose Shifts from Paint-Over / Scribble Tampering**
   - *Failure Mode:* In `TestImage2`, the top-right bolt & washer are slightly rotated/shifted (`bg_ncc` drops), whereas in `TestImage3`, the top-left bolt head (`#25`) is scribbled over with flat grey strokes (creating false Canny edges) while its underlying washer (`#7`) remains intact.
   - *Solution:* Combines resolution-scaled CAD & boundary contour edge recall, smoothed Sobel gradient correlation, eroded-core contrast/relief & flat-mode scribble detection (`flat_mode_frac`), and shift-tolerant `TM_CCOEFF_NORMED` against `BG_00.png`—never sacrificing `TestImage2` while reliably catching `TestImage`, `TestImage3`, and `TestCase2`.

---

## 🏗 Pipeline Architecture

```mermaid
flowchart LR
    A["CAD Render (FG_00.png)<br/>+ Stencil Mask (Mask_00_00.bmp)"] --> B["Foreground Masking<br/>& 3x3 Morph Opening"]
    C["Real Test Image<br/>(BG_00*.png)"] --> D["SIFT / ORB + USAC_MAGSAC<br/>Homography"]
    D --> E{"validate_homography<br/>det, shear, quad, inliers"}
    E -- "PASS" --> G["Aligned Real Frame"]
    E -- "REJECT (logged)" --> F["Fallback Cascade:<br/>Affine2D -> Gradient ECC -> Identity"]
    F --> G
    B --> H["Multi-Signal Scorer<br/>Edges + Relief + Shift-NCC"]
    G --> H
    I["Optional Baseline<br/>(BG_00.png)"] -.-> H
    H --> J["Side-by-Side Dashboard PNG<br/>+ JSON Audit + 2x2 Grid"]
```

---

## 🖼 Interactive Visual Gallery

<details>
<summary><b>Click to expand all 5 individual inspection dashboards (CAD + Aligned Real + Audit Panel)</b></summary>

#### 1. `root__BG_00_TestImage` — Top-Right Washer (`#10`) & Hex Bolt (`#24`) Painted Out (`12 Present, 2 Absent`)
![root__BG_00_TestImage](outputs/root__BG_00_TestImage_inspection.png)

#### 2. `root__BG_00_TestImage2` — Shifted/Rotated Top-Right Fastener Verified Present (`14 Present, 0 Absent`)
![root__BG_00_TestImage2](outputs/root__BG_00_TestImage2_inspection.png)

#### 3. `root__BG_00_TestImage3` — Top-Left Hex Bolt (`#25`) Scribbled Out While Washer (`#7`) Remains Intact (`13 Present, 1 Absent`)
![root__BG_00_TestImage3](outputs/root__BG_00_TestImage3_inspection.png)

#### 4. `TestCase2__BG_00` — CAD-Only Inspection Catching Both Missing Top Bolts (`#30`, `#31`) (`6 Present, 2 Absent`)
![TestCase2__BG_00](outputs/TestCase2__BG_00_inspection.png)

#### 5. `root__BG_00` — Baseline Self-Verification in CAD-Only Mode (`14 Present, 0 Absent`)
![root__BG_00](outputs/root__BG_00_inspection.png)

</details>

<details>
<summary><b>Click to inspect scoring signals, confidence calibration, and sample JSON audit schema</b></summary>

### Multi-Signal Scoring Signals (`src/scoring.py`)
- **Structural Edge Recall (`cad_edge_recall`, `boundary_edge_recall`)**: Recall of CAD and part-perimeter Canny edges inside a dilated ROI.
- **Gradient Layout Correlation (`cad_grad_corr`)**: Gaussian-smoothed Sobel gradient-magnitude Pearson correlation (invariant to synthetic CAD vs. real metal colors).
- **Eroded-Core Relief & Anti-Flatness (`core_contrast_score`, `flat_mode_frac`)**: Interior intensity standard deviation, `p95 - p5` dynamic range, Sobel energy, and mode-flatness ratio inside an eroded core mask (catching scribbled/painted-over bolts without leaking neighboring edges).
- **Baseline Consensus (when `BG_00.png` exists)**: Lighting-invariant shift-tolerant `cv2.matchTemplate(..., TM_CCOEFF_NORMED)` (`bg_shift_ncc`), baseline edge recall (`bg_edge_recall`), and core gradient/std retention (`relief_retention`).

### Sample JSON Audit Output (`outputs/root__BG_00_TestImage_report.json`)
```json
{
  "schema_version": "1.0.0",
  "sample_id": "root__BG_00_TestImage",
  "alignment": {
    "method": "AFFINE_ECC",
    "status": "FALLBACK_ECC",
    "confidence": 0.7156,
    "ecc_correlation": 0.5624,
    "rejection_reasons": [
      "SIFT_H_rejected:[low_inliers(5<18),low_inlier_ratio(0.19<0.22),anisotropic_shear(16.12>3.50),...]",
      "ORB_H_rejected:[low_inliers(5<18),det_out_of_bounds(0.113),anisotropic_shear(26.12>3.50),...]",
      "AFFINE_FEATURE_rejected:[affine_negative_det(-0.189),affine_shear(45.20),...]"
    ]
  },
  "summary": {
    "visible_parts_inspected": 14,
    "present_count": 12,
    "absent_count": 2,
    "occluded_or_subpixel_count": 18
  }
}
```

</details>

---

## 📐 Problem Statement 2: 6-DoF Metric Metrology

Full technical specification: **[ARCHITECTURE_PS2.md](ARCHITECTURE_PS2.md)**

<details>
<summary><b>Click to expand how Problem 1 scales to calibrated mm/px location & GD&T tolerance grading</b></summary>

1. **Camera Calibration & Depth-Aware `mm/px` Scale**: Offline ChArUco calibration $(K, \mathbf{d})$ eliminates lens distortion; ray-casting undistorted pixels onto each part's CAD tangent plane $(\mathbf{n}_i, d_i)$ computes true local `mm/px` scale at every surface depth and slant angle.
2. **Coarse-to-Fine 6-DoF CAD Pose Alignment**: PnP / FoundationPose initialization refined via Huber-weighted 2D-3D edge-chamfer + point-to-plane depth ICP to yield exact camera-frame CAD projections.
3. **CAD-Prompted / Synthetic-Trained Instance Segmentation**: Prompt SAM2 with aligned CAD centroids/boxes (or run PBR-fine-tuned Mask2Former + Steger sub-pixel edge snapping) so physical boundaries are measured *independently* of CAD stencil masks.
4. **Location Error & Fitted Dimensions**: Back-projected contours compute centroid error ($\Delta x, \Delta y$ in mm/px), symmetry-aware orientation error ($\Delta\theta^\circ$), oriented bounding-box $(W, L)$, Taubin/RANSAC circle diameter ($D$), and Jacobian-corrected area ($A$).
5. **ISO 14253-1 Tolerance Grading**: Grades each metric against CAD GD&T tolerances with propagated calibration/pose/edge uncertainty $u_m$ into **`PASS`**, **`WARN`** (guardband), or **`FAIL`**.

</details>

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run inspection across root and TestCase2 (outputs PNGs, JSONs, and overview_grid.png)
python3 inspect_parts.py --data-root ./data --output-dir ./outputs

# 3. Inspect a single dataset subset
python3 inspect_parts.py --data-root ./data --output-dir ./outputs --set TestCase2

# 4. Run unit + end-to-end integration test suite
python3 -m pytest -v
```

<details>
<summary><b>Repository Structure</b></summary>

```text
vizexperts-inspection/
├── inspect_parts.py          # CLI entry point for single-set or full batch inspection
├── ARCHITECTURE_PS2.md       # Problem Statement 2: 6-DoF localization & GD&T metrology architecture
├── requirements.txt          # Minimal runtime & test dependencies (OpenCV, NumPy, Pillow, Pytest)
├── src/
│   ├── config.py             # Typed dataclasses for alignment, scoring, and visualization thresholds
│   ├── io_utils.py           # Dataset discovery, JSON normalization, Red-channel BMP mask loader
│   ├── alignment.py          # SIFT/ORB + USAC_MAGSAC + strict sanity checks + Affine/Gradient-ECC fallbacks
│   ├── scoring.py            # Morphological mask cleaning + multi-signal CAD & baseline presence scoring
│   ├── visualizer.py         # Side-by-side overlays, Pillow dashboard panel, and 2x2 overview_grid.png
│   └── pipeline.py           # End-to-end orchestration and JSON audit report serialization
├── tests/
│   └── test_pipeline.py      # Homography rejection, noise fallback, lighting invariance, & E2E tests
└── outputs/
    ├── overview_grid.png     # 2x2 visual review grid across main test cases
    ├── batch_summary.json    # Aggregated run summary across all inspected samples
    └── *_inspection.png / *_report.json
```

</details>

---

## 🛠 Keywords & Technical Stack

`Computer Vision` · `CAD-to-Real Registration` · `Visual Quality Inspection` · `SIFT / ORB` · `USAC_MAGSAC` · `Homography Verification` · `Gradient-Magnitude ECC` · `Normalized Cross-Correlation (NCC)` · `Morphological Stencil Filtering` · `Zero-Shot Defect Detection` · `6-DoF Pose Estimation` · `Camera Calibration (mm/px)` · `Instance Segmentation (SAM2 / Mask2Former)` · `GD&T Tolerance Metrology` · `Python` · `OpenCV` · `NumPy` · `Pillow` · `Pytest`
