# Problem Statement 2: Metric Part Localization & Dimensional Metrology Architecture

This document defines how Problem Statement 1's **2D CAD-to-Real alignment and stencil-mask part presence pipeline** extends cleanly into **calibrated metric localization** (centroid & orientation error in mm/px and degrees) and **dimensional tolerance inspection** (width, length, diameter, and area vs. CAD GD&T tolerances).

---

## 1. Bridging Problem Statement 1 → Problem Statement 2

| Capability | Problem 1 (Implemented Now) | Problem 2 (Metric Metrology Extension) |
| :--- | :--- | :--- |
| **Alignment** | 2D SIFT/ORB + USAC_MAGSAC homography with strict sanity checks & Gradient-ECC affine fallback (`src/alignment.py`) | Camera intrinsic calibration $(K, \mathbf{d})$ + **coarse-to-fine 6-DoF CAD pose** $\hat{T}_{\text{cam}\leftarrow\text{cad}} \in SE(3)$ |
| **Part Regions** | Sanitized 2D CAD stencil masks (`Mask_00_00.bmp` + `0000.json`) defining *expected* part ROIs | **CAD-prompted / synthetic-trained instance segmentation** extracting *actual* physical part contours |
| **Scale** | Pixel-space alignment & resolution-normalized tolerances | Depth-aware local tangent-plane back-projection yielding true **mm/px** per part surface |
| **Decision** | `PRESENT` / `ABSENT` / `OCCLUDED` + confidence `[0, 1]` (`src/scoring.py`) | Centroid $(\Delta x, \Delta y)$ in mm/px, orientation $\Delta\theta^\circ$, fitted $(W, L, D, A)$ vs. CAD tolerances → **PASS / WARN / FAIL** |

---

## 2. End-to-End Architecture

```
Camera Frame + Intrinsics (K, d)
        │
        ▼
[1] Lens Undistortion & Local Metric Scale Calibration (mm/px via ChArUco + Plane Ray-Casting)
        │
        ▼
[2] Coarse-to-Fine 6-DoF CAD Pose Alignment (PnP / FoundationPose ──► Edge/Depth ICP Refinement)
        │
        ├──► Expected CAD Part Projections, Local Tangent Planes (n_i, d_i), & CAD Reference Geometry
        │
        ▼
[3] CAD-Prompted / Synthetic-Trained Instance Segmentation (SAM2 + Domain-Randomized Mask2Former)
        │
        ▼
[4] Sub-Pixel Geometry Fitting & Location Error (Centroid mm/px, Orientation deg, OBB & Circle/Ellipse)
        │
        ▼
[5] Uncertainty-Aware GD&T Tolerance Grading (PASS / WARN / FAIL + Audit JSON)
```

---

## 3. Stage-by-Stage Technical Design

### Stage 1: Camera Calibration & Physical Scale (`mm/px`)
* **Intrinsic Calibration:** Offline ChArUco / Zhang calibration solves camera intrinsics $K \in \mathbb{R}^{3\times 3}$ and Brown-Conrady distortion $\mathbf{d} = (k_1, k_2, p_1, p_2, k_3)$. Every test image is undistorted first so straight metal edges remain linear and radial magnification bias near frame edges is eliminated.
* **Depth-Aware Local `mm/px` Scale:** Instead of a single global pixel-to-millimeter scalar (which breaks under perspective tilt or multi-depth assemblies such as inner nuts vs. front plates), each CAD part $i$ lies on a known CAD surface plane $(\mathbf{n}_i, d_i)$ transformed into camera space by $\hat{T}_{\text{cam}\leftarrow\text{cad}}$. Undistorted pixel $\tilde{\mathbf{u}} = (u, v, 1)^T$ ray-casts onto part $i$'s plane:
  $$\mathbf{X}_i(u,v) = \frac{-d_i}{\mathbf{n}_i^T K^{-1} \tilde{\mathbf{u}}} \, K^{-1} \tilde{\mathbf{u}} \quad [\text{mm}]$$
  The local metric scale Jacobian $\|\partial \mathbf{X}_i / \partial u\|$ gives exact `mm/px` at every part's true 3D depth and slant angle.

### Stage 2: Coarse-to-Fine 6-DoF CAD Pose Alignment
* **Coarse Initialization:** Initialize $T_{\text{cam}\leftarrow\text{cad}} \in SE(3)$ using Problem 1's foreground-masked alignment + PnP-RANSAC on 2D-3D CAD keypoints (or a render-and-compare pose estimator such as MegaPose / FoundationPose when viewpoints vary strongly).
* **Fine Refinement:** Optimize $T_{\text{cam}\leftarrow\text{cad}}$ with Gauss-Newton / Levenberg-Marquardt over Huber-weighted residuals combining:
  1. **2D-3D Edge/Silhouette Chamfer Distance:** Align projected CAD crease and boundary edges against real Sobel/Canny edges (directly generalizing Problem 1's gradient ECC fallback to full $SE(3)$).
  2. **Point-to-Plane ICP (when RGB-D/stereo depth is available):** Minimize point-to-plane error on the assembly surface.
* **Outputs:** Refined 6-DoF pose, reprojection RMSE (px), occlusion-aware CAD visibility masks, expected CAD centroids $\mathbf{c}_i^{\text{CAD}}$, principal axes $\theta_i^{\text{CAD}}$, and nominal dimensions $(W_i^{\text{CAD}}, L_i^{\text{CAD}}, D_i^{\text{CAD}}, A_i^{\text{CAD}})$.

### Stage 3: CAD-Prompted & Synthetic-Trained Instance Segmentation
* **Decoupling Physical Boundaries from CAD Masks:** Problem 1's CAD mask (`Mask_00_00.bmp`) specifies where a part *ought* to sit. To measure true physical location and size when a fastener is shifted, rotated, or wrong-spec, we must segment the *actual* physical part in the real image:
  1. **CAD-Prompted Segmentation (Zero-Shot Tier):** Feed each `PRESENT` part's projected CAD centroid and dilated bounding box as positive prompts—and neighboring part centroids as negative prompts—into SAM2 to isolate its true real-world mask $M_i^{\text{real}}$.
  2. **Synthetic-Trained Segmenter (Production Tier):** Render 10k+ domain-randomized PBR CAD scenes (varying metallic paint roughness, harsh directional lighting, background clutter, part offsets) to fine-tune Mask2Former / YOLOv11-seg, followed by Steger/Zernike-moment sub-pixel edge snapping along contour normals ($\pm 0.1\text{–}0.2\text{ px}$ precision).

### Stage 4: Location Error & Physical Dimension Extraction
For each segmented part contour $\mathcal{C}_i^{\text{real}}$ back-projected onto its local CAD tangent plane $(\mathbf{n}_i, d_i)$:
* **Location Error:**
  * **Centroid Error:** $\Delta \mathbf{c}_i^{\text{px}} = \|\mathbf{c}_i^{\text{real,px}} - \mathbf{c}_i^{\text{CAD,px}}\|_2$ (px) and $\Delta \mathbf{c}_i^{\text{mm}} = \|\mathbf{c}_i^{\text{real,mm}} - \mathbf{c}_i^{\text{CAD,mm}}\|_2$ (mm), decomposed into $(\Delta x, \Delta y)$.
  * **Orientation Error:** $\Delta \theta_i = \operatorname{wrap}_{\text{sym}}(\theta_i^{\text{real}} - \theta_i^{\text{CAD}})$ (degrees) from PCA / minimum-area bounding box, folded by part rotational symmetry ($60^\circ$ for hex bolts/nuts, $180^\circ$ for symmetric plates, N/A for circular washers).
* **Dimensional Metrology (px & mm):**
  * **Width & Length:** Minimum-area oriented bounding box $(W_i, L_i)$ in mm and px.
  * **Diameter & Circularity:** Taubin / RANSAC circle or ellipse fit on outer contour giving $D_i^{\text{mm}}$ and radial fit RMSE.
  * **Area:** Green's theorem polygon area $A_i^{\text{mm}^2}$ weighted by local metric Jacobian $|\det J|$.

### Stage 5: Tolerance Grading (`PASS` / `WARN` / `FAIL`)
Every metric $m_i$ is graded against CAD GD&T tolerances $[m_i^{\text{CAD}} - \tau_-, \, m_i^{\text{CAD}} + \tau_+]$ using combined measurement uncertainty $u_m = \sqrt{u_{\text{calib}}^2 + u_{\text{pose}}^2 + u_{\text{edge}}^2}$ (ISO 14253-1 guardbanding, $k=2$):
* **`PASS`:** $|m_i^{\text{meas}} - m_i^{\text{CAD}}| \le \tau - k u_m$ — confirmed within specification.
* **`WARN`:** $\tau - k u_m < |m_i^{\text{meas}} - m_i^{\text{CAD}}| \le \tau + k u_m$ — within measurement uncertainty guardband; flagged for operator review.
* **`FAIL`:** $|m_i^{\text{meas}} - m_i^{\text{CAD}}| > \tau + k u_m$ — confirmed dimensional or placement non-conformance (e.g., shifted bracket, wrong bolt size M8 vs. M10, mis-oriented plate).
