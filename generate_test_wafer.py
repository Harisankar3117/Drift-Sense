"""
generate_test_wafer.py — Upgraded Synthetic Periodic Wafer Image Generator
===========================================================================

Produces realistic periodic wafer-like search images and matching reference
crops for testing/training the Drift-Sense Navigation-Error Recovery algorithm.

Features (v2):
  1. NOISE MODEL        — additive Gaussian, speckle (SEM-accurate), or mixed.
  2. DRIFT INJECTION    — configurable Gaussian-magnitude / uniform-angle drift
                          with ground-truth (nominal_xy, drift_xy) labelled.
  3. NEAR-DUPLICATE     — per-cell RNG seed so tiles are similar but not
     DECOYS               pixel-identical; intensity jitter, CD variation,
                          random single-cell defects.
  4. ANISOTROPIC        — independent period_x / period_y, optional lattice
     PERIODICITY          rotation, optional nested sub-periodicity.
  5. DIFFICULTY TIERS   — "edge", "landmark", "periodic" labelled per sample.
  6. STRUCTURED OUTPUT  — folder-per-sample (search.png, reference.png,
                          meta.json) + top-level index.csv.

Public API (backward-compatible):
  generate_test_case(...)  →  WaferSample   (supersedes old TestCase)
  TestCase                 →  alias for WaferSample (legacy compat)
  generate_wafer_image(...)  →  (ndarray, anomaly_centers)  [unchanged]
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class WaferSample:
    """A single synthetic wafer test case with full ground-truth metadata."""
    # Images
    search_img: np.ndarray            # Grayscale uint8 search image (H×W)
    reference_img: np.ndarray         # Grayscale uint8 reference at hi-res (10× scale)

    # Ground truth
    ground_truth_xy: Tuple[float, float]   # True (x, y) center in search_img coords
    nominal_xy: Tuple[int, int]            # Expected position before drift
    drift_xy: Tuple[float, float]          # (dx, dy) injected drift (px)
    drift_magnitude_px: float             # Euclidean magnitude of drift

    # Labelling
    difficulty_tier: str                   # "edge" | "landmark" | "periodic"
    noise_type: str                        # "additive" | "speckle" | "mixed"

    # Lattice geometry
    cell_size: int                         # Legacy field = min(period_x, period_y)
    period_x: int                          # Column period (px in search space)
    period_y: int                          # Row period (px in search space)
    rotation_deg: float                    # Lattice rotation applied

    # Free-form extras
    metadata: Dict = field(default_factory=dict)


# Backward-compat alias so existing code using TestCase still works
TestCase = WaferSample


# ---------------------------------------------------------------------------
# Noise models
# ---------------------------------------------------------------------------

def _apply_noise(
    canvas: np.ndarray,
    sigma: float,
    mode: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Apply noise to a uint8 grayscale canvas.

    Parameters
    ----------
    sigma : float
        Noise strength (σ).  For speckle this is the multiplicative σ so
        pixel_out = pixel_in × (1 + N(0, σ)).  For additive it is the
        standard-deviation in intensity units (0–255).
    mode : "additive" | "speckle" | "mixed"
        "additive"  — physically models read/thermal noise.
        "speckle"   — physically accurate for coherent SEM/optical tools.
        "mixed"     — speckle first then additive (shot + read noise).
    """
    if sigma <= 0.0:
        return canvas

    f = canvas.astype(np.float32)

    if mode in ("speckle", "mixed"):
        speckle = rng.normal(0.0, sigma, f.shape).astype(np.float32)
        f = f * (1.0 + speckle)

    if mode in ("additive", "mixed"):
        additive = rng.normal(0.0, sigma, f.shape).astype(np.float32)
        f = f + additive

    return np.clip(f, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Primitive pattern renderers (v2 — accept cd_jitter parameter)
# ---------------------------------------------------------------------------

def _draw_gate_array(
    canvas: np.ndarray,
    ox: int, oy: int,
    cell_w: int, cell_h: int,
    rng: np.random.Generator,
    cd_jitter: float = 0.0,
    intensity_scale: float = 1.0,
):
    """Horizontal 'gate' bars — mimics FinFET gate lines."""
    n_bars = rng.integers(4, 8)
    bar_h_nom = max(1, cell_h // (n_bars * 2))
    for i in range(n_bars):
        # CD variation: bar height jitters by ±cd_jitter fraction
        bar_h = max(1, int(bar_h_nom * (1.0 + rng.uniform(-cd_jitter, cd_jitter))))
        y = oy + int(cell_h * (i + 1) / (n_bars + 1)) - bar_h // 2
        raw_intensity = rng.integers(160, 240)
        intensity = int(np.clip(raw_intensity * intensity_scale, 0, 255))
        cv2.rectangle(canvas,
                      (ox + cell_w // 8, y),
                      (ox + cell_w * 7 // 8, y + bar_h),
                      intensity, -1)


def _draw_via_array(
    canvas: np.ndarray,
    ox: int, oy: int,
    cell_w: int, cell_h: int,
    rng: np.random.Generator,
    cd_jitter: float = 0.0,
    intensity_scale: float = 1.0,
):
    """Grid of small dots — mimics contact/via layers."""
    cols = rng.integers(3, 6)
    rows = rng.integers(3, 6)
    radius_nom = max(1, min(cell_w, cell_h) // (max(cols, rows) * 4))
    for r in range(rows):
        for c in range(cols):
            cx = ox + int(cell_w * (c + 1) / (cols + 1))
            cy = oy + int(cell_h * (r + 1) / (rows + 1))
            radius = max(1, int(radius_nom * (1.0 + rng.uniform(-cd_jitter, cd_jitter))))
            raw_intensity = rng.integers(170, 250)
            intensity = int(np.clip(raw_intensity * intensity_scale, 0, 255))
            cv2.circle(canvas, (cx, cy), radius, intensity, -1)


def _draw_dram_caps(
    canvas: np.ndarray,
    ox: int, oy: int,
    cell_w: int, cell_h: int,
    rng: np.random.Generator,
    cd_jitter: float = 0.0,
    intensity_scale: float = 1.0,
):
    """Dense small rectangles — mimics DRAM capacitor array."""
    cols = rng.integers(4, 8)
    rows = rng.integers(4, 8)
    rw_nom = max(1, cell_w // (cols * 3))
    rh_nom = max(1, cell_h // (rows * 3))
    for r in range(rows):
        for c in range(cols):
            rw = max(1, int(rw_nom * (1.0 + rng.uniform(-cd_jitter, cd_jitter))))
            rh = max(1, int(rh_nom * (1.0 + rng.uniform(-cd_jitter, cd_jitter))))
            cx = ox + int(cell_w * (c + 0.5) / cols) - rw // 2
            cy = oy + int(cell_h * (r + 0.5) / rows) - rh // 2
            raw_intensity = rng.integers(140, 220)
            intensity = int(np.clip(raw_intensity * intensity_scale, 0, 255))
            cv2.rectangle(canvas, (cx, cy), (cx + rw, cy + rh), intensity, -1)


# Nested sub-pattern (bit-cell within block)
def _draw_nested(
    canvas: np.ndarray,
    ox: int, oy: int,
    cell_w: int, cell_h: int,
    rng: np.random.Generator,
    nested_fraction: float = 0.25,
    cd_jitter: float = 0.0,
    intensity_scale: float = 1.0,
):
    """Render outer block + smaller inner sub-pattern."""
    _draw_dram_caps(canvas, ox, oy, cell_w, cell_h, rng, cd_jitter, intensity_scale)
    # Inner sub-block centered in the outer cell
    sub_w = max(4, int(cell_w * nested_fraction))
    sub_h = max(4, int(cell_h * nested_fraction))
    sub_ox = ox + (cell_w - sub_w) // 2
    sub_oy = oy + (cell_h - sub_h) // 2
    _draw_via_array(canvas, sub_ox, sub_oy, sub_w, sub_h, rng, cd_jitter, intensity_scale * 0.85)


_PATTERN_RENDERERS = [_draw_gate_array, _draw_via_array, _draw_dram_caps]


# ---------------------------------------------------------------------------
# Anomaly / landmark injection
# ---------------------------------------------------------------------------

def _inject_anomaly(
    canvas: np.ndarray,
    cx: int, cy: int,
    radius: int,
    rng: np.random.Generator,
):
    """
    Place a unique local anomaly (bright cross, circle, or rectangle) at (cx, cy).
    These serve as tie-breakers for context-aware matchers and as landmarks.
    """
    kind = rng.integers(0, 3)
    intensity = int(rng.integers(200, 255))
    r = max(2, radius)
    if kind == 0:  # bright cross
        cv2.line(canvas, (cx - r, cy), (cx + r, cy), intensity, max(1, r // 3))
        cv2.line(canvas, (cx, cy - r), (cx, cy + r), intensity, max(1, r // 3))
    elif kind == 1:  # filled circle
        cv2.circle(canvas, (cx, cy), r, intensity, -1)
    else:  # rotated rectangle
        pts = np.array([
            [cx - r, cy - r // 2],
            [cx + r, cy - r // 2],
            [cx + r, cy + r // 2],
            [cx - r, cy + r // 2],
        ], dtype=np.int32)
        cv2.fillPoly(canvas, [pts], intensity)


def _inject_cell_defect(
    canvas: np.ndarray,
    ox: int, oy: int,
    cell_w: int, cell_h: int,
    rng: np.random.Generator,
):
    """Single-pixel bright or dark spot — random position within cell."""
    px = ox + int(rng.integers(2, cell_w - 2))
    py = oy + int(rng.integers(2, cell_h - 2))
    val = int(rng.choice([10, 245]))
    canvas[py, px] = val


# ---------------------------------------------------------------------------
# Core wafer image generator (v2)
# ---------------------------------------------------------------------------

def generate_wafer_image(
    width: int = 800,
    height: int = 800,
    cell_size: int = 80,          # legacy; sets period_x = period_y = cell_size
    noise_sigma: float = 8.0,
    noise_mode: str = "additive",
    n_anomalies: int = 2,
    period_x: Optional[int] = None,
    period_y: Optional[int] = None,
    rotation_deg: float = 0.0,
    nested_period_fraction: float = 0.0,
    cell_intensity_jitter: float = 0.08,
    cd_jitter_fraction: float = 0.12,
    p_defect: float = 0.03,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """
    Generate a periodic wafer-like grayscale image.

    Parameters
    ----------
    period_x, period_y : int
        Independent column/row cell periods.  If None, both default to
        `cell_size` (backward compatible).
    rotation_deg : float
        Rotate the entire lattice by this many degrees.  Uses warp-then-crop
        so output is always (height, width).
    nested_period_fraction : float
        If > 0, a second inner sub-pattern is rendered inside each cell at
        ``period_x * nested_period_fraction`` width/height.
    cell_intensity_jitter : float
        Each cell's rendered intensity is multiplied by U(1-j, 1+j).
    cd_jitter_fraction : float
        Critical-dimension (line-width/radius) jitter fraction per feature.
    p_defect : float
        Per-cell probability of injecting a single-pixel bright/dark defect.

    Returns
    -------
    image : ndarray (H, W) uint8
    anomaly_centers : list of (x, y)
    """
    px = period_x if period_x is not None else cell_size
    py = period_y if period_y is not None else cell_size

    rng = np.random.default_rng(seed)

    # When rotated, render a larger canvas so the corners are filled after rotation
    if abs(rotation_deg) > 0.1:
        diag = int(math.ceil(math.sqrt(width ** 2 + height ** 2)))
        render_w, render_h = diag, diag
    else:
        render_w, render_h = width, height

    canvas = np.full((render_h, render_w), 30, dtype=np.uint8)

    cols = render_w // px
    rows = render_h // py

    # One pattern style per image (realistic: single die layout)
    if nested_period_fraction > 0.0:
        renderer_fn = None   # use nested renderer
    else:
        renderer_idx = int(rng.integers(0, len(_PATTERN_RENDERERS)))
        renderer_fn = _PATTERN_RENDERERS[renderer_idx]

    # Base seed shared across cells — cells will share structure but diverge slightly
    base_seed = int(rng.integers(0, 2**31))

    for r in range(rows):
        for c in range(cols):
            ox = c * px
            oy = r * py

            # Per-cell diverging seed (XOR trick)
            cell_seed = (base_seed ^ (r * 1009 + c * 2003)) & 0xFFFFFFFF
            cell_rng = np.random.default_rng(cell_seed)

            # Per-cell intensity scale jitter
            i_scale = float(cell_rng.uniform(
                1.0 - cell_intensity_jitter, 1.0 + cell_intensity_jitter
            ))

            if renderer_fn is not None:
                renderer_fn(canvas, ox, oy, px, py, cell_rng,
                            cd_jitter=cd_jitter_fraction,
                            intensity_scale=i_scale)
            else:
                _draw_nested(canvas, ox, oy, px, py, cell_rng,
                             nested_fraction=nested_period_fraction,
                             cd_jitter=cd_jitter_fraction,
                             intensity_scale=i_scale)

            # Random single-cell defect
            if p_defect > 0.0 and cell_rng.random() < p_defect:
                _inject_cell_defect(canvas, ox, oy, px, py, cell_rng)

    # Apply noise
    canvas = _apply_noise(canvas, noise_sigma, noise_mode, rng)

    # Rotate if requested
    if abs(rotation_deg) > 0.1:
        center = (render_w // 2, render_h // 2)
        M = cv2.getRotationMatrix2D(center, rotation_deg, 1.0)
        rotated = cv2.warpAffine(canvas, M, (render_w, render_h),
                                 flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REFLECT_101)
        # Crop to requested size from center
        x0 = (render_w - width) // 2
        y0 = (render_h - height) // 2
        canvas = rotated[y0:y0 + height, x0:x0 + width]

    # Inject landmark anomalies at random cell centers
    anomaly_centers: List[Tuple[int, int]] = []
    available_cells = [(c, r) for r in range(height // py) for c in range(width // px)]
    rng.shuffle(available_cells)
    for i in range(min(n_anomalies, len(available_cells))):
        c, r = available_cells[i]
        cx = c * px + px // 2
        cy = r * py + py // 2
        if 0 <= cx < canvas.shape[1] and 0 <= cy < canvas.shape[0]:
            _inject_anomaly(canvas, cx, cy, min(px, py) // 6, rng)
            anomaly_centers.append((cx, cy))

    return canvas, anomaly_centers


# ---------------------------------------------------------------------------
# Difficulty-tier selection helpers
# ---------------------------------------------------------------------------

def _pick_edge_cell(
    cols: int, rows: int, rng: np.random.Generator
) -> Tuple[int, int]:
    """Pick a cell within 1 cell of the image boundary."""
    edge_cells = []
    for r in range(rows):
        for c in range(cols):
            if r == 0 or r == rows - 1 or c == 0 or c == cols - 1:
                edge_cells.append((c, r))
    if not edge_cells:
        return int(rng.integers(0, cols)), int(rng.integers(0, rows))
    idx = int(rng.integers(0, len(edge_cells)))
    return edge_cells[idx]


def _pick_landmark_cell(
    cols: int, rows: int,
    anomaly_centers: List[Tuple[int, int]],
    period_x: int, period_y: int,
    rng: np.random.Generator,
) -> Tuple[int, int]:
    """Pick a cell adjacent to a known anomaly/landmark."""
    if not anomaly_centers:
        return int(rng.integers(1, max(2, cols - 1))), int(rng.integers(1, max(2, rows - 1)))
    ax, ay = anomaly_centers[int(rng.integers(0, len(anomaly_centers)))]
    ac = ax // period_x
    ar = ay // period_y
    # Choose adjacent cell (one step away)
    candidates = []
    for dc, dr in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nc, nr = ac + dc, ar + dr
        if 0 <= nc < cols and 0 <= nr < rows:
            candidates.append((nc, nr))
    if not candidates:
        candidates = [(ac, ar)]
    idx = int(rng.integers(0, len(candidates)))
    return candidates[idx]


def _pick_periodic_cell(
    cols: int, rows: int, rng: np.random.Generator
) -> Tuple[int, int]:
    """Pick a cell >= 2 cells from every edge (hard: deep periodic region)."""
    margin = 2
    c_min, c_max = margin, cols - margin
    r_min, r_max = margin, rows - margin
    if c_max <= c_min or r_max <= r_min:
        # Image too small to have a deep-periodic region; fall back
        return int(rng.integers(0, cols)), int(rng.integers(0, rows))
    return (int(rng.integers(c_min, c_max)),
            int(rng.integers(r_min, r_max)))


# ---------------------------------------------------------------------------
# Drift sampler
# ---------------------------------------------------------------------------

def _sample_drift(
    drift_sigma_px: float,
    max_drift_px: float,
    rng: np.random.Generator,
) -> Tuple[float, float]:
    """
    Sample (dx, dy) from Gaussian magnitude × uniform angle.

    Returns (0, 0) when drift_sigma_px <= 0.
    Magnitude is clipped to max_drift_px.
    """
    if drift_sigma_px <= 0.0:
        return 0.0, 0.0
    magnitude = abs(float(rng.normal(0.0, drift_sigma_px)))
    magnitude = min(magnitude, max_drift_px)
    angle = float(rng.uniform(0.0, 2 * math.pi))
    dx = magnitude * math.cos(angle)
    dy = magnitude * math.sin(angle)
    return dx, dy


# ---------------------------------------------------------------------------
# Main test-case generator (v2 — backward-compatible API)
# ---------------------------------------------------------------------------

def generate_test_case(
    # --- Legacy / basic params ---
    search_width: int = 800,
    search_height: int = 800,
    cell_size: int = 80,
    reference_scale: int = 10,
    noise_sigma: float = 8.0,
    n_anomalies: int = 2,
    target_near_center: bool = True,   # kept for compat; overridden by difficulty
    seed: Optional[int] = None,

    # --- New: Noise model ---
    noise_mode: str = "additive",      # "additive" | "speckle" | "mixed"

    # --- New: Drift injection ---
    drift_sigma_px: float = 0.0,
    max_drift_px: float = 40.0,

    # --- New: Near-duplicate decoys ---
    cell_intensity_jitter: float = 0.08,
    cd_jitter_fraction: float = 0.12,
    p_defect: float = 0.03,

    # --- New: Anisotropic periodicity ---
    period_x: Optional[int] = None,
    period_y: Optional[int] = None,
    rotation_deg: float = 0.0,
    nested_period_fraction: float = 0.0,

    # --- New: Difficulty ---
    difficulty: Optional[str] = None,  # "edge" | "landmark" | "periodic" | None=auto
) -> WaferSample:
    """
    Generate a complete test case: search image + reference image + full metadata.

    The reference image is rendered at ``reference_scale`` × resolution (hi-res)
    so the matcher can downscale it before template matching.

    Parameters
    ----------
    difficulty : str or None
        Force a specific difficulty tier. None samples randomly:
        50% "periodic", 30% "landmark", 20% "edge".
    drift_sigma_px : float
        Standard deviation of drift magnitude (Gaussian).  Set 0 for no drift.
    noise_mode : str
        One of "additive", "speckle", "mixed".
    period_x, period_y : int or None
        Independent column/row cell periods.  Default = cell_size for both.
    nested_period_fraction : float
        If > 0, renders a nested sub-pattern inside each cell.
    """
    rng = np.random.default_rng(seed)

    px = period_x if period_x is not None else cell_size
    py = period_y if period_y is not None else cell_size

    # -------------------------------------------------------------------------
    # Step 1 — Render hi-res image (reference_scale × search dimensions)
    # -------------------------------------------------------------------------
    hi_res_w = search_width * reference_scale
    hi_res_h = search_height * reference_scale
    hi_px = px * reference_scale
    hi_py = py * reference_scale

    hi_res_img, anomaly_centers_hi = generate_wafer_image(
        width=hi_res_w,
        height=hi_res_h,
        cell_size=hi_px,          # legacy compat (sets both periods)
        period_x=hi_px,
        period_y=hi_py,
        noise_sigma=noise_sigma * reference_scale * 0.3,
        noise_mode=noise_mode,
        n_anomalies=n_anomalies,
        rotation_deg=rotation_deg,
        nested_period_fraction=nested_period_fraction,
        cell_intensity_jitter=cell_intensity_jitter,
        cd_jitter_fraction=cd_jitter_fraction,
        p_defect=p_defect,
        seed=int(rng.integers(0, 2**31)),
    )

    # -------------------------------------------------------------------------
    # Step 2 — Downscale hi-res → search image
    # -------------------------------------------------------------------------
    search_img = cv2.resize(hi_res_img, (search_width, search_height),
                            interpolation=cv2.INTER_AREA)

    # Add search-domain noise (independent of hi-res noise)
    search_img = _apply_noise(search_img, noise_sigma, noise_mode, rng)

    # -------------------------------------------------------------------------
    # Step 3 — Pick difficulty tier and target cell
    # -------------------------------------------------------------------------
    cols = search_width // px
    rows = search_height // py

    if difficulty is None:
        r_val = rng.random()
        if r_val < 0.20:
            tier = "edge"
        elif r_val < 0.50:
            tier = "landmark"
        else:
            tier = "periodic"
    else:
        assert difficulty in ("edge", "landmark", "periodic"), \
            f"difficulty must be 'edge', 'landmark', or 'periodic', got {difficulty!r}"
        tier = difficulty

    # Scale down anomaly centers from hi-res to search space
    anomaly_centers_search = [
        (int(ax / reference_scale), int(ay / reference_scale))
        for ax, ay in anomaly_centers_hi
    ]

    if tier == "edge":
        tc, tr = _pick_edge_cell(cols, rows, rng)
    elif tier == "landmark":
        tc, tr = _pick_landmark_cell(cols, rows, anomaly_centers_search, px, py, rng)
    else:  # "periodic"
        tc, tr = _pick_periodic_cell(cols, rows, rng)

    # -------------------------------------------------------------------------
    # Step 4 — Nominal position + drift injection
    # -------------------------------------------------------------------------
    nominal_x = tc * px + px // 2
    nominal_y = tr * py + py // 2

    dx, dy = _sample_drift(drift_sigma_px, max_drift_px, rng)

    # True ground truth (may be sub-pixel due to drift)
    gt_x = float(nominal_x) + dx
    gt_y = float(nominal_y) + dy

    # Clamp to image interior (at least half-cell from edge)
    margin_x = px // 2
    margin_y = py // 2
    gt_x = float(np.clip(gt_x, margin_x, search_width - margin_x - 1))
    gt_y = float(np.clip(gt_y, margin_y, search_height - margin_y - 1))

    drift_magnitude = math.sqrt((gt_x - nominal_x) ** 2 + (gt_y - nominal_y) ** 2)

    # -------------------------------------------------------------------------
    # Step 5 — Crop reference from hi-res at TRUE ground-truth location
    # -------------------------------------------------------------------------
    # True GT in hi-res coordinates
    gt_hi_x = int(round(gt_x * reference_scale))
    gt_hi_y = int(round(gt_y * reference_scale))

    # One full hi-res cell plus 20% padding
    pad = hi_px // 5
    ref_x0 = max(0, gt_hi_x - hi_px // 2 - pad)
    ref_y0 = max(0, gt_hi_y - hi_py // 2 - pad)
    ref_x1 = min(hi_res_w, gt_hi_x + hi_px // 2 + pad)
    ref_y1 = min(hi_res_h, gt_hi_y + hi_py // 2 + pad)

    reference_img = hi_res_img[ref_y0:ref_y1, ref_x0:ref_x1].copy()

    # -------------------------------------------------------------------------
    # Step 6 — Assemble WaferSample
    # -------------------------------------------------------------------------
    return WaferSample(
        search_img=search_img,
        reference_img=reference_img,
        ground_truth_xy=(gt_x, gt_y),
        nominal_xy=(nominal_x, nominal_y),
        drift_xy=(float(gt_x - nominal_x), float(gt_y - nominal_y)),
        drift_magnitude_px=drift_magnitude,
        difficulty_tier=tier,
        noise_type=noise_mode,
        cell_size=min(px, py),
        period_x=px,
        period_y=py,
        rotation_deg=rotation_deg,
        metadata={
            "reference_scale": reference_scale,
            "search_size": (search_width, search_height),
            "target_cell": (tc, tr),
            "n_anomalies": n_anomalies,
            "seed": seed,
            "nested_period_fraction": nested_period_fraction,
            "cell_intensity_jitter": cell_intensity_jitter,
            "cd_jitter_fraction": cd_jitter_fraction,
            "p_defect": p_defect,
        },
    )


# ---------------------------------------------------------------------------
# Dataset serialisation helpers
# ---------------------------------------------------------------------------

def save_sample(sample: WaferSample, out_dir: str, sample_id: int) -> Dict:
    """
    Persist one WaferSample to ``out_dir/sample_NNNN/``.

    Returns the metadata dict (suitable for adding to an index CSV).
    """
    folder = os.path.join(out_dir, f"sample_{sample_id:04d}")
    os.makedirs(folder, exist_ok=True)

    cv2.imwrite(os.path.join(folder, "search.png"), sample.search_img)
    cv2.imwrite(os.path.join(folder, "reference.png"), sample.reference_img)

    gt_x, gt_y = sample.ground_truth_xy
    nom_x, nom_y = sample.nominal_xy
    dx, dy = sample.drift_xy

    meta = {
        "sample_id": sample_id,
        "gt_x": gt_x,
        "gt_y": gt_y,
        "nominal_x": nom_x,
        "nominal_y": nom_y,
        "drift_dx": dx,
        "drift_dy": dy,
        "drift_magnitude_px": sample.drift_magnitude_px,
        "difficulty_tier": sample.difficulty_tier,
        "noise_type": sample.noise_type,
        "cell_size": sample.cell_size,
        "period_x": sample.period_x,
        "period_y": sample.period_y,
        "rotation_deg": sample.rotation_deg,
        **{k: v for k, v in sample.metadata.items()
           if not isinstance(v, (np.ndarray, list)) or k == "search_size"},
    }

    with open(os.path.join(folder, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    return meta


# ---------------------------------------------------------------------------
# CLI — generate a single test case for quick inspection
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate a single synthetic wafer test case (v2)"
    )
    parser.add_argument("--cell-size",   type=int,   default=80)
    parser.add_argument("--period-x",    type=int,   default=None)
    parser.add_argument("--period-y",    type=int,   default=None)
    parser.add_argument("--width",       type=int,   default=800)
    parser.add_argument("--height",      type=int,   default=800)
    parser.add_argument("--seed",        type=int,   default=42)
    parser.add_argument("--noise-mode",  type=str,   default="additive",
                        choices=["additive", "speckle", "mixed"])
    parser.add_argument("--noise-sigma", type=float, default=8.0)
    parser.add_argument("--drift-sigma", type=float, default=15.0)
    parser.add_argument("--max-drift",   type=float, default=40.0)
    parser.add_argument("--difficulty",  type=str,   default=None,
                        choices=["edge", "landmark", "periodic"])
    parser.add_argument("--rotation",    type=float, default=0.0)
    parser.add_argument("--p-defect",    type=float, default=0.03)
    parser.add_argument("--nested",      type=float, default=0.0)
    parser.add_argument("--out-dir",     type=str,   default="sample_output")
    args = parser.parse_args()

    sample = generate_test_case(
        search_width=args.width,
        search_height=args.height,
        cell_size=args.cell_size,
        period_x=args.period_x,
        period_y=args.period_y,
        seed=args.seed,
        noise_mode=args.noise_mode,
        noise_sigma=args.noise_sigma,
        drift_sigma_px=args.drift_sigma,
        max_drift_px=args.max_drift,
        difficulty=args.difficulty,
        rotation_deg=args.rotation,
        p_defect=args.p_defect,
        nested_period_fraction=args.nested,
    )

    meta = save_sample(sample, args.out_dir, 0)

    print("=" * 60)
    print(f"  Search image : {sample.search_img.shape}")
    print(f"  Reference img: {sample.reference_img.shape}")
    print(f"  Ground truth : ({meta['gt_x']:.2f}, {meta['gt_y']:.2f})")
    print(f"  Nominal pos  : ({meta['nominal_x']}, {meta['nominal_y']})")
    print(f"  Drift (dx,dy): ({meta['drift_dx']:.2f}, {meta['drift_dy']:.2f})")
    print(f"  Drift mag    : {meta['drift_magnitude_px']:.2f} px")
    print(f"  Difficulty   : {meta['difficulty_tier']}")
    print(f"  Noise type   : {meta['noise_type']}")
    print(f"  Saved to     : {args.out_dir}/sample_0000/")
    print("=" * 60)
