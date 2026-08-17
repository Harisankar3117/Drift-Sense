"""
generate_dataset.py — Batch Synthetic Dataset Generator
========================================================

Generates a structured dataset of WaferSamples for training and evaluating
the Drift-Sense Navigation-Error Recovery algorithm.

Output layout
-------------
<out_dir>/
  sample_0000/
    search.png          # Search image (grayscale uint8)
    reference.png       # Reference at 10× hi-res (grayscale uint8)
    meta.json           # All scalar metadata for this sample
  sample_0001/
    ...
  index.csv             # One row per sample (all metadata, no images)
  config.json           # Generator config that produced this dataset

Usage
-----
  python generate_dataset.py --n-samples 200 --out-dir dataset/
  python generate_dataset.py --n-samples 50  --noise speckle --drift-sigma 20 --out-dir speckle_ds/
  python generate_dataset.py --help
"""

import argparse
import csv
import json
import os
import sys
import time

from generate_test_wafer import generate_test_case, save_sample


# ---------------------------------------------------------------------------
# Tier distribution sampler
# ---------------------------------------------------------------------------
_TIER_CYCLE = (
    ["edge"] * 20
    + ["landmark"] * 30
    + ["periodic"] * 50
)  # length 100 → exact proportions


def _tier_for_index(i: int) -> str:
    return _TIER_CYCLE[i % 100]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def generate_dataset(
    n_samples: int,
    out_dir: str,
    # Geometry
    search_width: int = 800,
    search_height: int = 800,
    cell_size: int = 80,
    period_x: int = None,
    period_y: int = None,
    rotation_max_deg: float = 0.0,
    nested_period_fraction: float = 0.0,
    # Noise
    noise_mode: str = "additive",
    noise_sigma: float = 8.0,
    # Drift
    drift_sigma_px: float = 15.0,
    max_drift_px: float = 40.0,
    # Decoys
    cell_intensity_jitter: float = 0.08,
    cd_jitter_fraction: float = 0.12,
    p_defect: float = 0.03,
    # Misc
    n_anomalies: int = 2,
    reference_scale: int = 10,
    base_seed: int = 0,
    verbose: bool = True,
) -> str:
    """
    Generate `n_samples` WaferSamples and write them to `out_dir`.

    Returns the path to the written index.csv.
    """
    os.makedirs(out_dir, exist_ok=True)

    # --- Save generator config ---
    config = {
        "n_samples": n_samples,
        "search_width": search_width,
        "search_height": search_height,
        "cell_size": cell_size,
        "period_x": period_x or cell_size,
        "period_y": period_y or cell_size,
        "rotation_max_deg": rotation_max_deg,
        "nested_period_fraction": nested_period_fraction,
        "noise_mode": noise_mode,
        "noise_sigma": noise_sigma,
        "drift_sigma_px": drift_sigma_px,
        "max_drift_px": max_drift_px,
        "cell_intensity_jitter": cell_intensity_jitter,
        "cd_jitter_fraction": cd_jitter_fraction,
        "p_defect": p_defect,
        "n_anomalies": n_anomalies,
        "reference_scale": reference_scale,
        "base_seed": base_seed,
    }
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    # --- CSV header ---
    csv_path = os.path.join(out_dir, "index.csv")
    csv_fields = [
        "sample_id", "gt_x", "gt_y", "nominal_x", "nominal_y",
        "drift_dx", "drift_dy", "drift_magnitude_px",
        "difficulty_tier", "noise_type",
        "cell_size", "period_x", "period_y", "rotation_deg",
        "reference_scale", "search_size", "target_cell",
        "n_anomalies", "seed",
        "nested_period_fraction", "cell_intensity_jitter",
        "cd_jitter_fraction", "p_defect",
    ]

    t_start = time.time()
    rows = []

    for i in range(n_samples):
        seed = base_seed + i
        tier = _tier_for_index(i)

        # Rotation sampled uniformly from [-rotation_max, +rotation_max]
        import numpy as _np
        rng_rot = _np.random.default_rng(seed + 999999)
        rot_deg = float(rng_rot.uniform(-rotation_max_deg, rotation_max_deg)) \
            if rotation_max_deg > 0 else 0.0

        sample = generate_test_case(
            search_width=search_width,
            search_height=search_height,
            cell_size=cell_size,
            reference_scale=reference_scale,
            noise_sigma=noise_sigma,
            n_anomalies=n_anomalies,
            seed=seed,
            noise_mode=noise_mode,
            drift_sigma_px=drift_sigma_px,
            max_drift_px=max_drift_px,
            cell_intensity_jitter=cell_intensity_jitter,
            cd_jitter_fraction=cd_jitter_fraction,
            p_defect=p_defect,
            period_x=period_x,
            period_y=period_y,
            rotation_deg=rot_deg,
            nested_period_fraction=nested_period_fraction,
            difficulty=tier,
        )

        meta = save_sample(sample, out_dir, i)
        rows.append({k: meta.get(k, "") for k in csv_fields})

        if verbose:
            elapsed = time.time() - t_start
            rate = (i + 1) / elapsed
            eta = (n_samples - i - 1) / rate if rate > 0 else 0
            print(
                f"  [{i+1:4d}/{n_samples}] tier={tier:<9s}  "
                f"drift={sample.drift_magnitude_px:5.1f}px  "
                f"noise={noise_mode:<8s}  "
                f"ETA={eta:5.1f}s",
                flush=True,
            )

    # Write CSV
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(rows)

    elapsed = time.time() - t_start
    if verbose:
        print(f"\n  Done. {n_samples} samples in {elapsed:.1f}s "
              f"({elapsed / n_samples:.2f}s/sample)")
        print(f"  Dataset  : {out_dir}/")
        print(f"  Index CSV: {csv_path}")

    return csv_path


# ---------------------------------------------------------------------------
# Quick-summary statistics after generation
# ---------------------------------------------------------------------------

def print_dataset_summary(csv_path: str):
    """Read index.csv and print tier + noise breakdown."""
    import collections
    tier_counts: dict = collections.Counter()
    noise_counts: dict = collections.Counter()
    drift_vals = []
    n = 0

    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            tier_counts[row["difficulty_tier"]] += 1
            noise_counts[row["noise_type"]] += 1
            try:
                drift_vals.append(float(row["drift_magnitude_px"]))
            except ValueError:
                pass
            n += 1

    import statistics
    print("\n" + "=" * 55)
    print(f"  DATASET SUMMARY  ({n} samples)")
    print("=" * 55)
    print("  Difficulty tiers:")
    for t, c in sorted(tier_counts.items()):
        print(f"    {t:<12s}: {c:4d}  ({100*c/n:.0f}%)")
    print("  Noise types:")
    for t, c in sorted(noise_counts.items()):
        print(f"    {t:<12s}: {c:4d}  ({100*c/n:.0f}%)")
    if drift_vals:
        print(f"  Drift magnitude: "
              f"mean={statistics.mean(drift_vals):.1f}px  "
              f"max={max(drift_vals):.1f}px")
    print("=" * 55)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _parse_args():
    p = argparse.ArgumentParser(
        description="Generate a structured WaferSample benchmark dataset",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--n-samples",    type=int,   default=100)
    p.add_argument("--out-dir",      type=str,   default="dataset")
    p.add_argument("--width",        type=int,   default=400)
    p.add_argument("--height",       type=int,   default=400)
    p.add_argument("--cell-size",    type=int,   default=80)
    p.add_argument("--period-x",     type=int,   default=None,
                   help="Column period (default: cell-size)")
    p.add_argument("--period-y",     type=int,   default=None,
                   help="Row period (default: cell-size)")
    p.add_argument("--rotation-max", type=float, default=0.0,
                   help="Max lattice rotation in degrees (uniform ±range)")
    p.add_argument("--nested",       type=float, default=0.0,
                   help="Nested sub-period fraction (0=none, e.g. 0.25)")
    p.add_argument("--noise",        type=str,   default="additive",
                   choices=["additive", "speckle", "mixed"])
    p.add_argument("--noise-sigma",  type=float, default=8.0)
    p.add_argument("--drift-sigma",  type=float, default=15.0)
    p.add_argument("--max-drift",    type=float, default=40.0)
    p.add_argument("--jitter",       type=float, default=0.08,
                   help="Per-cell intensity jitter fraction")
    p.add_argument("--cd-jitter",    type=float, default=0.12,
                   help="Critical-dimension jitter fraction")
    p.add_argument("--p-defect",     type=float, default=0.03,
                   help="Per-cell defect probability")
    p.add_argument("--n-anomalies",  type=int,   default=2)
    p.add_argument("--ref-scale",    type=int,   default=10)
    p.add_argument("--seed",         type=int,   default=0)
    p.add_argument("--quiet",        action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    print(f"\nGenerating {args.n_samples} samples -> {args.out_dir}/\n")

    csv_path = generate_dataset(
        n_samples=args.n_samples,
        out_dir=args.out_dir,
        search_width=args.width,
        search_height=args.height,
        cell_size=args.cell_size,
        period_x=args.period_x,
        period_y=args.period_y,
        rotation_max_deg=args.rotation_max,
        nested_period_fraction=args.nested,
        noise_mode=args.noise,
        noise_sigma=args.noise_sigma,
        drift_sigma_px=args.drift_sigma,
        max_drift_px=args.max_drift,
        cell_intensity_jitter=args.jitter,
        cd_jitter_fraction=args.cd_jitter,
        p_defect=args.p_defect,
        n_anomalies=args.n_anomalies,
        reference_scale=args.ref_scale,
        base_seed=args.seed,
        verbose=not args.quiet,
    )
    print_dataset_summary(csv_path)
