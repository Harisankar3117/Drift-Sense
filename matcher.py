"""
matcher.py — Drift-Sense Multi-Cue Ensemble Matcher
====================================================

Core library implementing a prior-weighted, context-anchored, multi-cue
ensemble matcher for wafer-inspection navigation-error recovery.

Why not just cv2.matchTemplate?
  On periodic wafer images every die repeats the same layout, so NCC alone
  produces many peaks with nearly identical scores. Drift-Sense fuses three
  complementary cues (NCC, phase correlation, keypoint geometry), applies a
  spatial prior from the last known stage position, and flags ambiguous cases
  honestly — exactly the workflow a fab operator needs.

Pipeline overview:
  1. Downscale reference → build scale pyramid
  2. NCC score map (template matching)
  3. Phase-correlation score map (translation + sub-pixel)
  4. Keypoint structural check (ORB + ratio test)
  5. Weighted fusion → NMS → candidate list
  6. Drift-prior re-ranking
  7. Sub-pixel refinement
  8. Confidence / ambiguity assessment
"""

import numpy as np
import cv2
from scipy.ndimage import maximum_filter
from dataclasses import dataclass, field
from typing import Optional, Tuple, List, Dict


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class Candidate:
    """A single match candidate."""
    x: float
    y: float
    score: float                  # Fused score after all cues
    ncc_score: float = 0.0
    phase_score: float = 0.0
    keypoint_score: float = 0.0
    distance_to_prior: float = 0.0
    reranked_score: float = 0.0


@dataclass
class MatchResult:
    """Full output of the matching pipeline."""
    x: float                          # Best-match center x (sub-pixel)
    y: float                          # Best-match center y (sub-pixel)
    confidence: float                 # 0–1; high = unambiguous strong match
    ambiguous: bool                   # True if top-2 gap < threshold
    candidates: List[Candidate]       # All candidates, sorted by reranked score
    scale_used: float                 # Which pyramid scale won
    fused_heatmap: Optional[np.ndarray] = None  # For visualization


# ---------------------------------------------------------------------------
# 1. Preprocessing — downscale & scale pyramid
# ---------------------------------------------------------------------------

def downscale_reference(ref_img: np.ndarray, scale: float = 10.0) -> np.ndarray:
    """
    Downscale the reference image by `scale`x to match search-image resolution.
    Uses INTER_AREA (best for shrinking — avoids aliasing on periodic patterns).
    """
    h, w = ref_img.shape[:2]
    new_w = max(1, int(round(w / scale)))
    new_h = max(1, int(round(h / scale)))
    return cv2.resize(ref_img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def build_scale_pyramid(
    template: np.ndarray,
    scales: Optional[List[float]] = None,
) -> List[Tuple[float, np.ndarray]]:
    """
    Build a small Gaussian scale pyramid around the nominal scale.

    Why?  Small magnification / calibration errors between visits cause the
    reference to be slightly larger or smaller than expected. Trying ±5–10%
    absorbs this without needing explicit calibration metadata.

    Returns list of (scale_factor, scaled_template).
    """
    if scales is None:
        scales = [0.90, 0.95, 1.0, 1.05, 1.10]
    result = []
    h, w = template.shape[:2]
    for s in scales:
        new_w = max(3, int(round(w * s)))
        new_h = max(3, int(round(h * s)))
        resized = cv2.resize(template, (new_w, new_h), interpolation=cv2.INTER_AREA)
        result.append((s, resized))
    return result


# ---------------------------------------------------------------------------
# 2. NCC score map
# ---------------------------------------------------------------------------

def ncc_score_map(
    search: np.ndarray,
    template: np.ndarray,
) -> np.ndarray:
    """
    Normalized cross-correlation via cv2.matchTemplate.

    Why NCC?  It is the gold-standard for rigid template matching — invariant
    to linear brightness changes.  Its weakness on periodic images (many equal
    peaks) is exactly what the other cues compensate for.

    Returns a score map in [0, 1] (rescaled from [-1, 1]).
    """
    result = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    # Rescale from [-1, 1] to [0, 1]
    return (result + 1.0) / 2.0


# ---------------------------------------------------------------------------
# 3. Phase-correlation score map
# ---------------------------------------------------------------------------

def phase_correlation_score_map(
    search: np.ndarray,
    template: np.ndarray,
    step: int = 4,
) -> Tuple[np.ndarray, dict]:
    """
    Compute a phase-correlation-based score map.

    Why phase correlation?  It estimates translation in the frequency domain
    and naturally provides sub-pixel precision. On periodic images it responds
    to *phase* differences that NCC may miss, and its sharp peak helps
    disambiguate closely-scored candidates.

    We slide a template-sized window across the search image (at `step`-pixel
    increments for speed) and compute cv2.phaseCorrelate for each position.

    Returns
    -------
    score_map : ndarray, same shape as NCC map, values in [0, 1]
    subpixel_shifts : dict mapping (ix, iy) -> (dx, dy) sub-pixel shift
    """
    th, tw = template.shape[:2]
    sh, sw = search.shape[:2]
    map_h = sh - th + 1
    map_w = sw - tw + 1

    if map_h <= 0 or map_w <= 0:
        return np.zeros((max(1, map_h), max(1, map_w)), dtype=np.float32), {}

    score_map = np.zeros((map_h, map_w), dtype=np.float32)
    subpixel_shifts = {}

    template_f = template.astype(np.float64)

    # Pad template to power-of-2 for efficient FFT
    opt_h = cv2.getOptimalDFTSize(th)
    opt_w = cv2.getOptimalDFTSize(tw)

    for iy in range(0, map_h, step):
        for ix in range(0, map_w, step):
            window = search[iy:iy + th, ix:ix + tw].astype(np.float64)

            # Ensure both are the same size for phaseCorrelate
            if window.shape != template_f.shape:
                continue

            try:
                (dx, dy), response = cv2.phaseCorrelate(window, template_f)
                # response is the peak value; higher = better alignment
                score_map[iy, ix] = max(0.0, response)
                subpixel_shifts[(ix, iy)] = (dx, dy)
            except cv2.error:
                pass

    # Fill gaps via interpolation (since we used step > 1)
    if step > 1:
        # Use nearest-neighbor upsampling for the sparse score map
        mask = np.zeros_like(score_map, dtype=np.uint8)
        for iy in range(0, map_h, step):
            for ix in range(0, map_w, step):
                mask[iy, ix] = 255
        # Dilate the mask to fill step-sized blocks
        if np.any(mask):
            score_map = cv2.resize(
                score_map[::step, ::step],
                (map_w, map_h),
                interpolation=cv2.INTER_LINEAR,
            )

    # Normalize to [0, 1]
    smax = score_map.max()
    if smax > 1e-6:
        score_map = score_map / smax

    return score_map, subpixel_shifts


# ---------------------------------------------------------------------------
# 4. Keypoint matching score
# ---------------------------------------------------------------------------

def keypoint_match_score(
    search: np.ndarray,
    template: np.ndarray,
    candidates: List[Tuple[int, int]],
    top_k: int = 500,
) -> Dict[Tuple[int, int], float]:
    """
    Structural consistency check using ORB keypoints + ratio test.

    Why keypoints?  NCC and phase correlation treat the image as a dense
    signal — they don't "understand" structure.  Keypoint matching verifies
    that *specific features* (corners, blobs) in the template have
    geometrically consistent counterparts at each candidate location. This
    catches cases where the dense score is high but the structural arrangement
    is wrong (e.g. a half-cell offset in a periodic grid).

    Parameters
    ----------
    candidates : list of (x, y) in score-map coordinates (top-left of template)
    top_k : max keypoints to detect

    Returns
    -------
    scores : dict mapping (x, y) -> keypoint_score in [0, 1]
    """
    # Positional arg for cross-version compat (OpenCV 4.x vs 5.x)
    orb = cv2.ORB_create(top_k)
    kp_t, des_t = orb.detectAndCompute(template, None)

    if des_t is None or len(kp_t) < 4:
        # Not enough keypoints in template — can't score
        return {c: 0.5 for c in candidates}

    th, tw = template.shape[:2]
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    scores = {}

    for (cx, cy) in candidates:
        # Extract the candidate region from search image
        x0 = max(0, cx)
        y0 = max(0, cy)
        x1 = min(search.shape[1], cx + tw)
        y1 = min(search.shape[0], cy + th)
        region = search[y0:y1, x0:x1]

        if region.shape[0] < 8 or region.shape[1] < 8:
            scores[(cx, cy)] = 0.0
            continue

        kp_r, des_r = orb.detectAndCompute(region, None)

        if des_r is None or len(kp_r) < 4:
            scores[(cx, cy)] = 0.0
            continue

        # KNN match with ratio test (Lowe's)
        try:
            matches = bf.knnMatch(des_t, des_r, k=2)
        except cv2.error:
            scores[(cx, cy)] = 0.0
            continue

        good = []
        for m_pair in matches:
            if len(m_pair) == 2:
                m, n = m_pair
                if m.distance < 0.75 * n.distance:
                    good.append(m)

        # Compute homography inlier ratio for geometric consistency
        if len(good) >= 4:
            src_pts = np.float32([kp_t[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp_r[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            try:
                _, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
                if mask is not None:
                    inliers = mask.ravel().sum()
                    scores[(cx, cy)] = inliers / max(len(good), 1)
                else:
                    scores[(cx, cy)] = len(good) / max(len(kp_t), 1)
            except cv2.error:
                scores[(cx, cy)] = len(good) / max(len(kp_t), 1)
        else:
            scores[(cx, cy)] = len(good) / max(len(kp_t), 1)

    # Normalize to [0, 1]
    if scores:
        max_s = max(scores.values())
        if max_s > 0:
            scores = {k: v / max_s for k, v in scores.items()}

    return scores


# ---------------------------------------------------------------------------
# 5. Fusion & candidate extraction
# ---------------------------------------------------------------------------

def fuse_score_maps(
    ncc_map: np.ndarray,
    phase_map: np.ndarray,
    weights: Tuple[float, float] = (0.6, 0.4),
) -> np.ndarray:
    """
    Weighted fusion of NCC and phase-correlation score maps.

    Why fuse?  Each cue has different failure modes on periodic images:
      - NCC: many equal peaks on perfectly periodic regions
      - Phase correlation: noisy on low-contrast areas but sharp peaks on
        well-textured matches
    Combining them produces a more discriminative score surface.
    """
    w_ncc, w_phase = weights
    # Ensure same shape (phase map may differ slightly due to rounding)
    if ncc_map.shape != phase_map.shape:
        phase_map = cv2.resize(phase_map, (ncc_map.shape[1], ncc_map.shape[0]),
                               interpolation=cv2.INTER_LINEAR)
    fused = w_ncc * ncc_map + w_phase * phase_map

    # Re-normalize to [0, 1]
    fmax = fused.max()
    if fmax > 1e-6:
        fused = fused / fmax
    return fused


def extract_candidates(
    score_map: np.ndarray,
    nms_radius: int = 20,
    threshold: float = 0.3,
    max_candidates: int = 50,
) -> List[Tuple[int, int, float]]:
    """
    Non-max suppression to extract candidate peaks from the fused score map.

    Why NMS instead of just argmax?  On periodic images the global max is
    meaningless — there are many near-equal maxima. We need *all* strong
    candidates so the drift prior can pick the right one.

    Returns list of (x, y, score), sorted by score descending.
    """
    # Local maximum detection
    local_max = maximum_filter(score_map, size=2 * nms_radius + 1)
    peaks = (score_map == local_max) & (score_map >= threshold)

    ys, xs = np.where(peaks)
    scores = score_map[ys, xs]

    # Sort by score descending
    order = np.argsort(-scores)
    xs = xs[order][:max_candidates]
    ys = ys[order][:max_candidates]
    scores = scores[order][:max_candidates]

    return [(int(x), int(y), float(s)) for x, y, s in zip(xs, ys, scores)]


# ---------------------------------------------------------------------------
# 6. Drift-prior disambiguation
# ---------------------------------------------------------------------------

def apply_drift_prior(
    candidates: List[Candidate],
    prior_xy: Tuple[float, float],
    lambda_: float,
    search_shape: Tuple[int, int],
) -> List[Candidate]:
    """
    Re-rank candidates using spatial proximity to the expected location.

    Why a drift prior?  In real wafer inspection the stage's last-known
    position is a strong hint — drift is usually small (< 10 µm). Even when
    no prior is given, the spec says "pick closest to center," so the center
    of the search image acts as the default prior.

    Re-ranking formula:
        reranked_score = fused_score − λ × normalized_distance

    normalized_distance = euclidean_distance / max_possible_distance
    """
    h, w = search_shape
    max_dist = np.sqrt(w ** 2 + h ** 2) / 2.0  # half-diagonal

    for c in candidates:
        dist = np.sqrt((c.x - prior_xy[0]) ** 2 + (c.y - prior_xy[1]) ** 2)
        c.distance_to_prior = dist
        norm_dist = dist / max_dist if max_dist > 0 else 0.0
        c.reranked_score = c.score - lambda_ * norm_dist

    candidates.sort(key=lambda c: c.reranked_score, reverse=True)
    return candidates


# ---------------------------------------------------------------------------
# 7. Sub-pixel refinement
# ---------------------------------------------------------------------------

def subpixel_refine(
    score_map: np.ndarray,
    peak_xy: Tuple[int, int],
) -> Tuple[float, float]:
    """
    2D parabolic (quadratic) interpolation around the peak for sub-pixel
    accuracy.

    Why sub-pixel?  Stage positioning errors are continuous, not quantized to
    pixels. Parabolic fit on the 3×3 neighborhood around the peak typically
    gives ≤ 0.3 px accuracy, which is well within fab alignment budgets.
    """
    x, y = peak_xy
    h, w = score_map.shape

    # Need at least a 3×3 neighborhood
    if x < 1 or x >= w - 1 or y < 1 or y >= h - 1:
        return float(x), float(y)

    # X-direction parabolic fit:  δ = (f_{-1} - f_{+1}) / (2·(f_{-1} - 2·f₀ + f_{+1}))
    sx_m1 = float(score_map[y, x - 1])
    sx_0 = float(score_map[y, x])
    sx_p1 = float(score_map[y, x + 1])
    denom_x = 2.0 * (sx_m1 - 2 * sx_0 + sx_p1)
    dx = (sx_m1 - sx_p1) / denom_x if abs(denom_x) > 1e-10 else 0.0

    # Y-direction parabolic fit
    sy_m1 = float(score_map[y - 1, x])
    sy_0 = float(score_map[y, x])
    sy_p1 = float(score_map[y + 1, x])
    denom_y = 2.0 * (sy_m1 - 2 * sy_0 + sy_p1)
    dy = (sy_m1 - sy_p1) / denom_y if abs(denom_y) > 1e-10 else 0.0

    # Clamp to ±0.5 px
    dx = np.clip(dx, -0.5, 0.5)
    dy = np.clip(dy, -0.5, 0.5)

    return float(x) + dx, float(y) + dy


# ---------------------------------------------------------------------------
# 8. Confidence & ambiguity
# ---------------------------------------------------------------------------

def compute_confidence(
    candidates: List[Candidate],
    gap_threshold: float = 0.05,
) -> Tuple[float, bool]:
    """
    Assess match confidence and flag ambiguity.

    Why flag ambiguity instead of just returning top-1?  In semiconductor
    QA, a false-positive match (inspecting the wrong die) is far worse than
    flagging uncertainty and asking a human to verify. This is an intentional
    UX choice: close calls are *honestly* reported as ambiguous.

    Returns (confidence, ambiguous).
    """
    if len(candidates) == 0:
        return 0.0, True

    if len(candidates) == 1:
        return float(candidates[0].reranked_score), False

    top1 = candidates[0].reranked_score
    top2 = candidates[1].reranked_score
    gap = top1 - top2

    # Confidence is based on the score gap: large gap = high confidence
    confidence = min(1.0, max(0.0, top1 * (1.0 + gap)))
    ambiguous = gap < gap_threshold

    return confidence, ambiguous


# ---------------------------------------------------------------------------
# 9. Top-level orchestrator
# ---------------------------------------------------------------------------

def match(
    search_img: np.ndarray,
    reference_img: np.ndarray,
    scale: float = 10.0,
    prior_xy: Optional[Tuple[float, float]] = None,
    drift_radius: Optional[float] = None,
    weights: Optional[Tuple[float, float, float]] = None,
    lambda_: float = 0.3,
    nms_radius: int = 20,
    threshold: float = 0.3,
    gap_threshold: float = 0.05,
    pyramid_scales: Optional[List[float]] = None,
) -> MatchResult:
    """
    Full Drift-Sense matching pipeline.

    Parameters
    ----------
    search_img : ndarray
        Grayscale search image (large field of view).
    reference_img : ndarray
        Reference image at `scale`x resolution (will be downscaled).
    scale : float
        Factor by which the reference exceeds search resolution.
    prior_xy : (x, y) or None
        Expected match location (last known stage position).
        If None, defaults to the center of the search image.
    drift_radius : float or None
        Maximum expected drift in pixels. Candidates outside this radius
        from the prior are penalized more heavily. (Currently informational;
        lambda_ handles the soft penalty.)
    weights : (w_ncc, w_phase, w_keypoint) or None
        Ensemble weights for the three cues. Default: (0.5, 0.3, 0.2).
    lambda_ : float
        Drift-prior weight for re-ranking. Higher = stronger center bias.
    nms_radius : int
        Non-max suppression radius in pixels.
    threshold : float
        Minimum fused score to consider a candidate.
    gap_threshold : float
        Score gap below which the match is flagged ambiguous.
    pyramid_scales : list of float or None
        Scale factors for the pyramid. Default: [0.90, 0.95, 1.0, 1.05, 1.10].

    Returns
    -------
    MatchResult
    """
    # --- Defaults ---
    if weights is None:
        weights = (0.5, 0.3, 0.2)
    w_ncc, w_phase, w_kp = weights

    sh, sw = search_img.shape[:2]
    if prior_xy is None:
        prior_xy = (sw / 2.0, sh / 2.0)

    # --- Ensure grayscale ---
    if len(search_img.shape) == 3:
        search_img = cv2.cvtColor(search_img, cv2.COLOR_BGR2GRAY)
    if len(reference_img.shape) == 3:
        reference_img = cv2.cvtColor(reference_img, cv2.COLOR_BGR2GRAY)

    # --- Step 1: Downscale & build pyramid ---
    template_base = downscale_reference(reference_img, scale)
    pyramid = build_scale_pyramid(template_base, pyramid_scales)

    # --- Step 2–5: Run pipeline for each scale, keep best ---
    best_fused_map = None
    best_candidates_raw = []
    best_scale = 1.0
    best_score = -1.0

    for pyr_scale, template in pyramid:
        th, tw = template.shape[:2]
        if th > sh or tw > sw:
            continue  # template larger than search — skip

        # NCC
        ncc = ncc_score_map(search_img, template)

        # Phase correlation
        phase, subpixel_info = phase_correlation_score_map(
            search_img, template, step=max(2, min(tw, th) // 4)
        )

        # Fuse NCC + phase (keypoints added per-candidate later)
        ncc_phase_weights = (
            w_ncc / (w_ncc + w_phase) if (w_ncc + w_phase) > 0 else 0.5,
            w_phase / (w_ncc + w_phase) if (w_ncc + w_phase) > 0 else 0.5,
        )
        fused = fuse_score_maps(ncc, phase, ncc_phase_weights)

        # Extract candidates via NMS
        raw_candidates = extract_candidates(fused, nms_radius, threshold)

        # Track best scale by the top candidate score
        if raw_candidates and raw_candidates[0][2] > best_score:
            best_score = raw_candidates[0][2]
            best_fused_map = fused
            best_candidates_raw = raw_candidates
            best_scale = pyr_scale
            best_ncc = ncc
            best_phase = phase
            best_template = template

    if not best_candidates_raw:
        # No candidates found — return a zero-confidence result at center
        return MatchResult(
            x=prior_xy[0], y=prior_xy[1],
            confidence=0.0, ambiguous=True,
            candidates=[], scale_used=1.0,
            fused_heatmap=best_fused_map,
        )

    # --- Step 4 (deferred): Keypoint scoring on candidates ---
    candidate_positions = [(x, y) for x, y, _ in best_candidates_raw]
    kp_scores = keypoint_match_score(search_img, best_template, candidate_positions)

    # Build Candidate objects with all cue scores
    th, tw = best_template.shape[:2]
    candidates = []
    for (x, y, fused_s) in best_candidates_raw:
        ncc_s = float(best_ncc[y, x]) if 0 <= y < best_ncc.shape[0] and 0 <= x < best_ncc.shape[1] else 0.0
        phase_s = float(best_phase[y, x]) if 0 <= y < best_phase.shape[0] and 0 <= x < best_phase.shape[1] else 0.0
        kp_s = kp_scores.get((x, y), 0.0)

        # Final fused score including keypoint cue
        final_score = (w_ncc * ncc_s + w_phase * phase_s + w_kp * kp_s)
        # Normalize
        total_w = w_ncc + w_phase + w_kp
        if total_w > 0:
            final_score /= total_w

        # Candidate center = top-left + half template size
        cx = x + tw / 2.0
        cy = y + th / 2.0

        candidates.append(Candidate(
            x=cx, y=cy, score=final_score,
            ncc_score=ncc_s, phase_score=phase_s, keypoint_score=kp_s,
        ))

    # --- Step 6: Drift-prior re-ranking ---
    candidates = apply_drift_prior(candidates, prior_xy, lambda_, (sh, sw))

    # --- Step 7: Sub-pixel refinement on winner ---
    winner = candidates[0]
    # Refine in score-map coordinates (top-left), then convert back to center
    peak_x_tl = int(round(winner.x - tw / 2.0))
    peak_y_tl = int(round(winner.y - th / 2.0))
    peak_x_tl = np.clip(peak_x_tl, 0, best_fused_map.shape[1] - 1)
    peak_y_tl = np.clip(peak_y_tl, 0, best_fused_map.shape[0] - 1)
    subpix_x, subpix_y = subpixel_refine(best_fused_map, (peak_x_tl, peak_y_tl))
    final_x = subpix_x + tw / 2.0
    final_y = subpix_y + th / 2.0

    # --- Step 8: Confidence ---
    confidence, ambiguous = compute_confidence(candidates, gap_threshold)

    return MatchResult(
        x=final_x,
        y=final_y,
        confidence=confidence,
        ambiguous=ambiguous,
        candidates=candidates,
        scale_used=best_scale,
        fused_heatmap=best_fused_map,
    )


# ---------------------------------------------------------------------------
# Plain baseline for comparison
# ---------------------------------------------------------------------------

def baseline_template_match(
    search_img: np.ndarray,
    reference_img: np.ndarray,
    scale: float = 10.0,
) -> Tuple[float, float, float]:
    """
    Plain cv2.matchTemplate baseline — just NCC, take the global max.

    This is the "dumb" approach that Drift-Sense is designed to beat. On
    periodic images it will often pick the wrong die because all peaks
    have similar NCC scores and it has no way to prefer the correct one.

    Returns (x_center, y_center, score).
    """
    if len(search_img.shape) == 3:
        search_img = cv2.cvtColor(search_img, cv2.COLOR_BGR2GRAY)
    if len(reference_img.shape) == 3:
        reference_img = cv2.cvtColor(reference_img, cv2.COLOR_BGR2GRAY)

    template = downscale_reference(reference_img, scale)
    th, tw = template.shape[:2]

    result = cv2.matchTemplate(search_img, template, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(result)

    cx = max_loc[0] + tw / 2.0
    cy = max_loc[1] + th / 2.0

    return cx, cy, float(max_val)
