"""Dataset discovery, image loading, and stencil mask parsing utilities."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np


@dataclass(frozen=True)
class PartSpec:
    """Metadata entry mapping a part name to its stencil value."""

    name: str
    stencil_value: int
    node_id: int = 0


@dataclass(frozen=True)
class InspectionSample:
    """A single test image and its associated CAD/mask/baseline references."""

    sample_id: str
    set_name: str
    cad_path: Path
    mask_path: Path
    metadata_path: Path
    test_image_path: Path
    baseline_image_path: Optional[Path]


def load_bgr_image(path: Path) -> np.ndarray:
    """Load an image as 3-channel uint8 BGR, compositing over black if RGBA."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Failed to load image: {path}")
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        bgr = img[:, :, :3].astype(np.float32)
        return np.clip(bgr * alpha, 0, 255).astype(np.uint8)
    return img[:, :, :3]


def load_stencil_mask(mask_path: Path) -> np.ndarray:
    """Load the 2D integer stencil mask from BMP/PNG.

    In the VizExperts dataset, Mask_00_00.bmp is stored as 3-channel BGR where the
    stencil IDs are encoded in the Red channel (index 2 in OpenCV BGR). If multiple
    channels are non-zero, select the channel containing the stencil IDs.
    """
    raw = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"Failed to load stencil mask: {mask_path}")
    if raw.ndim == 2:
        return raw.astype(np.int32)

    # Check which channel(s) carry non-zero stencil values.
    best_ch = 2 if raw.shape[2] >= 3 else 0
    max_unique = -1
    for ch in range(min(3, raw.shape[2])):
        uniq_count = int(np.unique(raw[:, :, ch]).size)
        if uniq_count > max_unique:
            max_unique = uniq_count
            best_ch = ch
    return raw[:, :, best_ch].astype(np.int32)


def load_part_specs(metadata_path: Path) -> List[PartSpec]:
    """Parse 0000.json into an ordered list of PartSpec entries."""
    with metadata_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        # Root uses key "Mask_00_00.bmp" while TestCase2 uses "0000_00.bmp".
        entries = None
        for val in data.values():
            if isinstance(val, list):
                entries = val
                break
        if entries is None:
            raise ValueError(f"No part list found in metadata JSON: {metadata_path}")
    elif isinstance(data, list):
        entries = data
    else:
        raise ValueError(f"Unsupported JSON structure in {metadata_path}")

    specs: List[PartSpec] = []
    for item in entries:
        specs.append(
            PartSpec(
                name=str(item["Name"]),
                stencil_value=int(item["StencilValue"]),
                node_id=int(item.get("NodeId", 0)),
            )
        )
    return specs


def discover_dataset_samples(data_root: Path) -> List[InspectionSample]:
    """Discover inspection samples across root and subdirectories (e.g., TestCase2).

    Rules:
    - Each directory containing FG_00.png, Mask_00_00.bmp, and 0000.json is a dataset set.
    - If BG_00_TestImage*.png files exist in the set, BG_00.png acts as the real baseline
      reference and each BG_00_TestImage*.png is evaluated as a test sample.
    - If no BG_00_TestImage*.png exists (e.g., TestCase2), BG_00.png itself is evaluated
      against the CAD reference (baseline_image_path=None).
    """
    if not data_root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {data_root}")

    candidate_dirs = [data_root] + sorted(
        p for p in data_root.iterdir() if p.is_dir() and not p.name.startswith(".")
    )

    samples: List[InspectionSample] = []
    for folder in candidate_dirs:
        cad_path = folder / "FG_00.png"
        mask_path = folder / "Mask_00_00.bmp"
        meta_path = folder / "0000.json"
        bg_path = folder / "BG_00.png"

        if not (cad_path.exists() and mask_path.exists() and meta_path.exists()):
            continue

        set_name = "root" if folder == data_root else folder.name
        test_images = sorted(folder.glob("BG_00_TestImage*.png"))

        if test_images:
            if bg_path.exists():
                samples.append(
                    InspectionSample(
                        sample_id=f"{set_name}__{bg_path.stem}",
                        set_name=set_name,
                        cad_path=cad_path,
                        mask_path=mask_path,
                        metadata_path=meta_path,
                        test_image_path=bg_path,
                        baseline_image_path=None,
                    )
                )
            baseline = bg_path if bg_path.exists() else None
            for test_img in test_images:
                samples.append(
                    InspectionSample(
                        sample_id=f"{set_name}__{test_img.stem}",
                        set_name=set_name,
                        cad_path=cad_path,
                        mask_path=mask_path,
                        metadata_path=meta_path,
                        test_image_path=test_img,
                        baseline_image_path=baseline,
                    )
                )
        elif bg_path.exists():
            samples.append(
                InspectionSample(
                    sample_id=f"{set_name}__{bg_path.stem}",
                    set_name=set_name,
                    cad_path=cad_path,
                    mask_path=mask_path,
                    metadata_path=meta_path,
                    test_image_path=bg_path,
                    baseline_image_path=None,
                )
            )

    return samples
