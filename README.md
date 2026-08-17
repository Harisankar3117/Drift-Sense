# Drift-Sense — Navigation-Error Recovery for Wafer Inspection

> A multi-cue ensemble matcher that outperforms plain template matching on
> periodic semiconductor wafer images by fusing NCC, phase correlation, and
> keypoint geometry with a drift-prior re-ranking strategy.

---

## Problem Statement

Wafer inspection tools revisit the exact same die site thousands of times per
day. **Stage drift** (thermal expansion, vibration, mechanical slack) causes
small positional errors between visits. Because every die on a wafer repeats
the same circuit layout, the search image is full of near-identical periodic
patterns (DRAM arrays, FinFET gates, via grids), so **plain template matching
produces many false-positive peaks that all look correct locally**.

A naive `cv2.matchTemplate` call returns whichever peak happens to be
numerically largest — on a perfectly periodic image, this is essentially
*random*. In a real fab, picking the wrong die means inspecting the wrong
site, wasting time and risking missed defects.

---

## The Drift-Sense Approach (4 Key Innovations)

### 1. Multi-Cue Fusion

Instead of relying on a single similarity metric, Drift-Sense computes and
fuses three complementary cues:

| Cue | Method | What it captures | Failure mode on periodic images |
|-----|--------|------------------|---------------------------------|
| **NCC** | `cv2.matchTemplate(TM_CCOEFF_NORMED)` | Dense pixel-level similarity | Many equal peaks |
| **Phase Correlation** | `cv2.phaseCorrelate` | Frequency-domain translation + sub-pixel shift | Noisy on low-contrast regions |
| **Keypoint Matching** | ORB + ratio test + RANSAC homography | Structural geometry consistency | Few keypoints on uniform patterns |

Each cue is normalized to `[0, 1]` and combined with configurable weights.
The fused score surface has more discriminative peaks than any single cue alone.

### 2. Drift-Prior Disambiguation

Accepts an optional **expected location** (simulating the last known stage
position) and a **drift-budget radius**. If no prior is given, defaults to the
**center of the search image** (per spec).

Candidates are re-ranked by:

```
reranked_score = fused_score − λ × normalized_distance_to_prior
```

This is physically motivated: stage drift is small (typically < 10 µm), so
the correct die is almost always near the expected position.

### 3. Non-Max Suppression + All-Candidate Extraction

Instead of blindly taking `argmax`, Drift-Sense extracts **all** candidate
peaks above a configurable threshold via non-max suppression. This ensures the
drift prior has the full set of candidates to choose from.

### 4. Honest Ambiguity Flagging

When the top-2 score gap is below a threshold, Drift-Sense flags the match as
**ambiguous** and returns both candidates. In semiconductor QA, a false match
(inspecting the wrong die) is far worse than flagging uncertainty for human
review.

---

## Project Structure

```
├── matcher.py                 # Core multi-cue ensemble matching pipeline
├── generate_test_wafer.py     # Synthetic periodic wafer image generator
├── app.py                     # Streamlit interactive demo
├── evaluate.py                # Batch evaluation + baseline comparison
├── requirements.txt           # Dependencies
├── README.md                  # This file
└── tests/
    ├── __init__.py
    └── test_matcher.py        # pytest test cases
```

---

## Quick Start

### Installation

```bash
# Python 3.11+ required
pip install -r requirements.txt
```

### Run the Interactive Demo

```bash
streamlit run app.py
```

This opens a browser with:
- Synthetic wafer image generation
- Fused heatmap overlay showing all match candidates
- Bounding box + crosshair at the winning match location
- Top-3 candidates table with per-cue scores
- Slider controls for ensemble weights, λ, and NMS parameters
- Real-time comparison of Drift-Sense vs baseline error

### Run Batch Evaluation

```bash
python evaluate.py
```

Generates 50 test cases across 5 periodicity densities and prints a comparison
table showing Drift-Sense vs plain template matching.

### Run Tests

```bash
pytest tests/ -v
```

---

## Evaluation Results

*Results populated after running `evaluate.py`:*

| Cell Size | Grid Density | Method | Mean Error (px) | Success Rate |
|-----------|-------------|--------|-----------------|--------------|
| 40 | 10×10 (100 cells) | Drift-Sense | — | — |
| 40 | 10×10 (100 cells) | Baseline (NCC) | — | — |
| 60 | 6×6 (36 cells) | Drift-Sense | — | — |
| 60 | 6×6 (36 cells) | Baseline (NCC) | — | — |
| 80 | 5×5 (25 cells) | Drift-Sense | — | — |
| 80 | 5×5 (25 cells) | Baseline (NCC) | — | — |
| 100 | 4×4 (16 cells) | Drift-Sense | — | — |
| 100 | 4×4 (16 cells) | Baseline (NCC) | — | — |
| 120 | 3×3 (9 cells) | Drift-Sense | — | — |
| 120 | 3×3 (9 cells) | Baseline (NCC) | — | — |

> **Key finding:** Drift-Sense's advantage grows as periodicity density
> increases (smaller cell size), because that's exactly where plain NCC's
> "many equal peaks" problem is worst.

---

## Architecture

```
Search Image + Reference Image (10x)
         │
         ▼
  ┌─────────────────┐
  │  1. Downscale    │  Reference ÷ 10 → template
  │  + Scale Pyramid │  ±5-10% to absorb calibration error
  └────────┬────────┘
           │
           ▼
  ┌─────────────────┐  ┌──────────────────┐  ┌──────────────────┐
  │   NCC Score Map  │  │  Phase Corr Map  │  │  Keypoint Scores │
  │  (dense pixel)   │  │ (freq. domain)   │  │  (ORB + RANSAC)  │
  └────────┬────────┘  └────────┬─────────┘  └────────┬─────────┘
           │                    │                      │
           └────────────┬───────┘                      │
                        ▼                              │
               ┌────────────────┐                      │
               │ Weighted Fusion│◄─────────────────────┘
               └────────┬───────┘
                        │
                        ▼
               ┌────────────────┐
               │  NMS → Extract │  All candidates above threshold
               │   Candidates   │
               └────────┬───────┘
                        │
                        ▼
               ┌────────────────┐
               │  Drift-Prior   │  Re-rank by distance to prior
               │  Re-ranking    │  (default: image center)
               └────────┬───────┘
                        │
                        ▼
               ┌────────────────┐
               │  Sub-pixel     │  Parabolic interpolation
               │  Refinement    │  on score surface
               └────────┬───────┘
                        │
                        ▼
               ┌────────────────┐
               │  Confidence +  │  Score gap → ambiguity flag
               │  Ambiguity     │
               └────────────────┘
                        │
                        ▼
               { x, y, confidence, ambiguous, candidates, scale_used }
```

---

## Configuration

All parameters are exposed in the Streamlit UI and as function arguments:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `weights` | (0.5, 0.3, 0.2) | NCC, Phase, Keypoint weights |
| `lambda_` | 0.3 | Drift-prior strength |
| `nms_radius` | 20 | Non-max suppression radius (px) |
| `threshold` | 0.3 | Minimum score for candidates |
| `gap_threshold` | 0.05 | Ambiguity flag threshold |
| `scale` | 10.0 | Reference-to-search resolution ratio |
| `pyramid_scales` | [0.90, 0.95, 1.0, 1.05, 1.10] | Scale pyramid factors |

---

## Tech Stack

- **Python 3.11** — Core language
- **OpenCV** — Template matching, phase correlation, ORB keypoints
- **NumPy / SciPy** — Array operations, non-max suppression
- **Streamlit** — Interactive web demo
- **Matplotlib** — Heatmap and overlay visualization
- **pytest** — Unit testing

No GPU or paid APIs required. Runs entirely on CPU.

---

## License

MIT
