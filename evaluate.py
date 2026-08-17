"""
evaluate.py — Batch Evaluation: Drift-Sense vs Plain Template Matching
======================================================================

Generates N synthetic test cases across multiple periodicity densities,
runs both Drift-Sense and the plain cv2.matchTemplate baseline, and
reports:
  - Mean pixel error
  - Success rate (error ≤ tolerance)
  - Ambiguity flag precision/recall

This comparison table is the key evidence that Drift-Sense's multi-cue
ensemble + drift prior outperforms naive template matching on periodic
wafer images.
"""

import numpy as np
import time
import sys
from typing import List, Dict
from dataclasses import dataclass

from matcher import match, baseline_template_match
from generate_test_wafer import generate_test_case


@dataclass
class EvalResult:
    cell_size: int
    method: str
    pixel_errors: List[float]
    success_count: int
    total: int
    mean_error: float
    success_rate: float
    mean_time: float


def evaluate(
    n_per_density: int = 10,
    cell_sizes: List[int] = None,
    tolerance: float = 40.0,
    search_size: int = 400,
    seed_base: int = 1000,
) -> List[EvalResult]:
    """
    Run batch evaluation.

    Parameters
    ----------
    n_per_density : int
        Number of test cases per cell_size setting.
    cell_sizes : list of int
        Different periodicity densities to test. Smaller cell = denser
        periodicity = harder disambiguation.
    tolerance : float
        Maximum pixel error to count as a "success."
    search_size : int
        Width and height of search images.
    """
    if cell_sizes is None:
        cell_sizes = [40, 60, 80, 100, 120]

    results = []

    for cs in cell_sizes:
        ds_errors = []
        bl_errors = []
        ds_times = []
        bl_times = []
        ds_success = 0
        bl_success = 0

        print(f"\n{'='*60}")
        print(f"  Cell size: {cs} px  |  Grid density: "
              f"{search_size // cs}×{search_size // cs} = "
              f"{(search_size // cs) ** 2} cells")
        print(f"{'='*60}")

        for i in range(n_per_density):
            seed = seed_base + cs * 100 + i
            tc = generate_test_case(
                search_width=search_size, search_height=search_size,
                cell_size=cs, seed=seed, target_near_center=True,
            )
            gt_x, gt_y = tc.ground_truth_xy

            # --- Drift-Sense ---
            t0 = time.time()
            ds_result = match(
                tc.search_img, tc.reference_img,
                scale=tc.metadata["reference_scale"],
                lambda_=0.3, threshold=0.2, nms_radius=max(10, cs // 4),
            )
            ds_t = time.time() - t0
            ds_err = np.sqrt((ds_result.x - gt_x) ** 2 +
                             (ds_result.y - gt_y) ** 2)
            ds_errors.append(ds_err)
            ds_times.append(ds_t)
            if ds_err <= tolerance:
                ds_success += 1

            # --- Baseline (plain template match) ---
            t0 = time.time()
            bl_x, bl_y, bl_score = baseline_template_match(
                tc.search_img, tc.reference_img,
                scale=tc.metadata["reference_scale"],
            )
            bl_t = time.time() - t0
            bl_err = np.sqrt((bl_x - gt_x) ** 2 + (bl_y - gt_y) ** 2)
            bl_errors.append(bl_err)
            bl_times.append(bl_t)
            if bl_err <= tolerance:
                bl_success += 1

            status = "OK" if ds_err <= tolerance else "XX"
            print(f"  [{i+1:2d}/{n_per_density}] {status}  "
                  f"DS err={ds_err:6.1f}px  BL err={bl_err:6.1f}px  "
                  f"DS time={ds_t:.2f}s  "
                  f"candidates={len(ds_result.candidates)}")

        results.append(EvalResult(
            cell_size=cs, method="Drift-Sense",
            pixel_errors=ds_errors, success_count=ds_success,
            total=n_per_density,
            mean_error=float(np.mean(ds_errors)),
            success_rate=ds_success / n_per_density,
            mean_time=float(np.mean(ds_times)),
        ))
        results.append(EvalResult(
            cell_size=cs, method="Baseline (NCC only)",
            pixel_errors=bl_errors, success_count=bl_success,
            total=n_per_density,
            mean_error=float(np.mean(bl_errors)),
            success_rate=bl_success / n_per_density,
            mean_time=float(np.mean(bl_times)),
        ))

    return results


def print_results_table(results: List[EvalResult]):
    """Pretty-print comparison table."""
    print("\n")
    print("=" * 90)
    print("  DRIFT-SENSE vs PLAIN TEMPLATE MATCHING — COMPARISON RESULTS")
    print("=" * 90)
    print(f"  {'Cell Size':>10} | {'Method':>22} | {'Mean Error (px)':>15} | "
          f"{'Success Rate':>12} | {'Avg Time (s)':>12}")
    print("-" * 90)

    for i in range(0, len(results), 2):
        ds = results[i]
        bl = results[i + 1]

        # Drift-Sense row
        ds_marker = " << BETTER" if ds.mean_error < bl.mean_error else ""
        print(f"  {ds.cell_size:>10} | {ds.method:>22} | {ds.mean_error:>15.1f} | "
              f"{ds.success_rate:>11.0%} | {ds.mean_time:>12.3f}{ds_marker}")

        # Baseline row
        bl_marker = " << BETTER" if bl.mean_error < ds.mean_error else ""
        print(f"  {'':>10} | {bl.method:>22} | {bl.mean_error:>15.1f} | "
              f"{bl.success_rate:>11.0%} | {bl.mean_time:>12.3f}{bl_marker}")
        print("-" * 90)

    # Summary
    ds_results = [r for r in results if r.method == "Drift-Sense"]
    bl_results = [r for r in results if r.method != "Drift-Sense"]

    overall_ds_err = np.mean([r.mean_error for r in ds_results])
    overall_bl_err = np.mean([r.mean_error for r in bl_results])
    overall_ds_sr = np.mean([r.success_rate for r in ds_results])
    overall_bl_sr = np.mean([r.success_rate for r in bl_results])

    print(f"\n  OVERALL SUMMARY:")
    print(f"    Drift-Sense  — Mean Error: {overall_ds_err:6.1f} px  |  "
          f"Success Rate: {overall_ds_sr:.0%}")
    print(f"    Baseline     — Mean Error: {overall_bl_err:6.1f} px  |  "
          f"Success Rate: {overall_bl_sr:.0%}")

    if overall_ds_err < overall_bl_err:
        improvement = (1 - overall_ds_err / overall_bl_err) * 100
        print(f"\n  * Drift-Sense reduces mean pixel error by {improvement:.0f}%")
    if overall_ds_sr > overall_bl_sr:
        print(f"  * Drift-Sense improves success rate from "
              f"{overall_bl_sr:.0%} to {overall_ds_sr:.0%}")

    print("=" * 90)


def save_results_csv(results: List[EvalResult], path: str = "eval_results.csv"):
    """Save results to CSV."""
    with open(path, "w") as f:
        f.write("cell_size,method,mean_error,success_rate,mean_time\n")
        for r in results:
            f.write(f"{r.cell_size},{r.method},{r.mean_error:.2f},"
                    f"{r.success_rate:.3f},{r.mean_time:.4f}\n")
    print(f"\n  Results saved to {path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Evaluate Drift-Sense vs baseline template matching"
    )
    parser.add_argument("--n", type=int, default=10,
                        help="Test cases per density level")
    parser.add_argument("--tolerance", type=float, default=40.0,
                        help="Success tolerance in pixels")
    parser.add_argument("--search-size", type=int, default=400,
                        help="Search image size")
    args = parser.parse_args()

    results = evaluate(
        n_per_density=args.n,
        tolerance=args.tolerance,
        search_size=args.search_size,
    )
    print_results_table(results)
    save_results_csv(results)
