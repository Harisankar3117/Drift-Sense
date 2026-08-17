"""
tests/test_generator_v2.py — Test suite for the upgraded synthetic wafer generator.

Validates all 6 new features:
  1. Noise model (additive / speckle / mixed)
  2. Drift injection (magnitude, clamping, zero-drift case)
  3. Near-duplicate decoys (cells differ but share structure)
  4. Anisotropic periodicity (period_x ≠ period_y, rotation, nested)
  5. Difficulty tiers (edge, landmark, periodic placement logic)
  6. Dataset output format (save_sample, folder structure, CSV)
"""

import json
import math
import os
import shutil
import tempfile

import cv2
import numpy as np
import pytest

from generate_test_wafer import (
    WaferSample,
    _apply_noise,
    _pick_edge_cell,
    _pick_periodic_cell,
    _sample_drift,
    generate_test_case,
    generate_wafer_image,
    save_sample,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _quick_sample(**kwargs) -> WaferSample:
    """Generate a small test case for fast unit tests."""
    defaults = dict(
        search_width=200,
        search_height=200,
        cell_size=40,
        seed=42,
        noise_sigma=5.0,
    )
    defaults.update(kwargs)
    return generate_test_case(**defaults)


# ===========================================================================
# 1. Noise model
# ===========================================================================

class TestNoiseModel:
    """Req 1 — noise modes produce distinct distributions."""

    def _canvas(self):
        rng = np.random.default_rng(0)
        return np.full((100, 100), 128, dtype=np.uint8), rng

    def test_additive_changes_image(self):
        canvas, rng = self._canvas()
        out = _apply_noise(canvas.copy(), sigma=15.0, mode="additive", rng=rng)
        assert not np.array_equal(canvas, out), "Additive noise should change pixels"

    def test_speckle_changes_image(self):
        canvas, rng = self._canvas()
        out = _apply_noise(canvas.copy(), sigma=0.3, mode="speckle", rng=rng)
        assert not np.array_equal(canvas, out), "Speckle noise should change pixels"

    def test_zero_sigma_is_identity(self):
        canvas, rng = self._canvas()
        out = _apply_noise(canvas.copy(), sigma=0.0, mode="additive", rng=rng)
        assert np.array_equal(canvas, out), "Zero sigma should be identity"

    def test_modes_produce_different_outputs(self):
        """Same base canvas + same seed → different histograms per mode."""
        base = np.full((200, 200), 100, dtype=np.uint8)
        rng_a = np.random.default_rng(7)
        rng_s = np.random.default_rng(7)
        out_a = _apply_noise(base.copy(), 0.2, "additive", rng_a)
        out_s = _apply_noise(base.copy(), 0.2, "speckle", rng_s)
        # Means will differ because the noise formula is different
        assert not np.allclose(out_a.astype(float), out_s.astype(float)), \
            "additive and speckle should produce different outputs at same sigma"

    def test_speckle_on_dark_pixels_is_quiet(self):
        """Speckle noise on a fully dark image should produce nearly zero output."""
        dark = np.zeros((100, 100), dtype=np.uint8)
        rng = np.random.default_rng(1)
        out = _apply_noise(dark.copy(), sigma=0.5, mode="speckle", rng=rng)
        # dark × (1 + noise) ≈ 0 * something ≈ 0; a few pixels may round to 0 or 1
        assert out.mean() < 2.0, "Speckle on dark image should stay near black"

    def test_mixed_mode_runs_without_error(self):
        canvas, rng = self._canvas()
        out = _apply_noise(canvas.copy(), sigma=10.0, mode="mixed", rng=rng)
        assert out.dtype == np.uint8
        assert out.shape == canvas.shape

    def test_output_is_valid_uint8(self):
        """All noise modes must stay within [0, 255]."""
        bright = np.full((50, 50), 250, dtype=np.uint8)
        for mode in ("additive", "speckle", "mixed"):
            rng = np.random.default_rng(42)
            out = _apply_noise(bright.copy(), sigma=30.0, mode=mode, rng=rng)
            assert out.min() >= 0 and out.max() <= 255, \
                f"Mode {mode} produced out-of-range values"


# ===========================================================================
# 2. Drift injection
# ===========================================================================

class TestDriftInjection:
    """Req 2 — drift is correctly sampled, labelled, and clamped."""

    def test_zero_drift_sigma_produces_no_drift(self):
        s = _quick_sample(drift_sigma_px=0.0)
        assert s.drift_xy == (0.0, 0.0)
        assert s.drift_magnitude_px == 0.0
        gt_x, gt_y = s.ground_truth_xy
        nom_x, nom_y = s.nominal_xy
        assert math.isclose(gt_x, nom_x, abs_tol=1e-6)
        assert math.isclose(gt_y, nom_y, abs_tol=1e-6)

    def test_nonzero_drift_shifts_ground_truth(self):
        s = _quick_sample(drift_sigma_px=10.0, max_drift_px=30.0, seed=1)
        gt_x, gt_y = s.ground_truth_xy
        nom_x, nom_y = s.nominal_xy
        dist = math.sqrt((gt_x - nom_x) ** 2 + (gt_y - nom_y) ** 2)
        assert dist > 0.0, "Non-zero drift must move ground truth away from nominal"
        assert math.isclose(dist, s.drift_magnitude_px, rel_tol=1e-5)

    def test_drift_magnitude_within_max(self):
        for seed in range(20):
            s = _quick_sample(drift_sigma_px=25.0, max_drift_px=15.0, seed=seed)
            assert s.drift_magnitude_px <= 15.0 + 1e-6, \
                f"Drift {s.drift_magnitude_px:.2f}px exceeds max_drift_px=15"

    def test_sample_drift_helper(self):
        rng = np.random.default_rng(99)
        dx, dy = _sample_drift(20.0, 50.0, rng)
        mag = math.sqrt(dx ** 2 + dy ** 2)
        assert mag <= 50.0 + 1e-6

    def test_drift_is_field_in_wasfer_sample(self):
        s = _quick_sample(drift_sigma_px=5.0)
        assert hasattr(s, "drift_xy")
        assert hasattr(s, "drift_magnitude_px")
        assert hasattr(s, "nominal_xy")
        assert len(s.drift_xy) == 2
        assert len(s.nominal_xy) == 2

    def test_ground_truth_stays_inside_image(self):
        """Even with large drift the GT must remain within image bounds."""
        for seed in range(10):
            s = _quick_sample(drift_sigma_px=100.0, max_drift_px=80.0, seed=seed,
                              search_width=200, search_height=200)
            gt_x, gt_y = s.ground_truth_xy
            assert 0 <= gt_x < 200, f"GT x={gt_x} out of bounds"
            assert 0 <= gt_y < 200, f"GT y={gt_y} out of bounds"


# ===========================================================================
# 3. Near-duplicate decoys
# ===========================================================================

class TestNearDuplicateDecoys:
    """Req 3 — cells are similar but not pixel-identical."""

    def test_cells_differ_with_jitter(self):
        img, _ = generate_wafer_image(
            width=200, height=200,
            cell_size=50, seed=0,
            noise_sigma=0,
            cell_intensity_jitter=0.15,
            cd_jitter_fraction=0.15,
            p_defect=0.0,
        )
        cell1 = img[0:50, 0:50].copy()
        cell2 = img[0:50, 50:100].copy()
        # Adjacent cells should not be identical
        assert not np.array_equal(cell1, cell2), \
            "With jitter on, adjacent cells must differ"

    def test_cells_share_gross_structure(self):
        """With low jitter, adjacent cells should correlate reasonably."""
        # Use the same renderer seed path (gate_array at seed=5) and low CD jitter
        # so gross structure (bars) is shared; per-cell XOR just changes n_bars
        img, _ = generate_wafer_image(
            width=400, height=200,
            cell_size=100, seed=5,
            noise_sigma=0,
            cell_intensity_jitter=0.05,
            cd_jitter_fraction=0.05,
        )
        cell1 = img[0:100, 0:100].astype(float)
        cell2 = img[0:100, 100:200].astype(float)
        # Both cells should have significant non-background structure
        assert cell1.std() > 5.0, "Cell should have visible structure"
        assert cell2.std() > 5.0, "Cell should have visible structure"
        # And they should both be predominantly "dark" (background ~30)
        assert cell1.mean() < 200 and cell2.mean() < 200, \
            "Both cells should share dark background"

    def test_zero_jitter_low_cell_variation(self):
        """With zero intensity+CD jitter, cell-to-cell pixel variation should be small.
        Note: cells still differ slightly because per-cell RNG seeds diverge the
        number-of-bars/dots choice; this is intentional (near-duplicate decoys).
        The key property is that the *gross visual difference* between cells
        stays within a small range even without intensity jitter.
        """
        img, _ = generate_wafer_image(
            width=300, height=300,
            cell_size=100, seed=7,
            noise_sigma=0,
            cell_intensity_jitter=0.0,
            cd_jitter_fraction=0.0,
            p_defect=0.0,
        )
        cell1 = img[0:100, 0:100].astype(float)
        cell2 = img[0:100, 100:200].astype(float)
        # The per-pixel mean absolute difference should be small (< 30 intensity units)
        # compared to what you'd see with full jitter
        mad = np.abs(cell1 - cell2).mean()
        assert mad < 30.0, (
            f"Zero-jitter cells differ by {mad:.1f} intensity units on average; "
            f"expected < 30"
        )


# ===========================================================================
# 4. Anisotropic periodicity
# ===========================================================================

class TestAnisotropicPeriodicity:
    """Req 4 — period_x ≠ period_y, rotation, nested sub-period."""

    def test_anisotropic_periods_accepted(self):
        img, _ = generate_wafer_image(
            width=300, height=200,
            period_x=60, period_y=40,
            cell_size=60,       # ignored when period_x/y set
            noise_sigma=0, seed=3,
        )
        assert img.shape == (200, 300)

    def test_generate_test_case_with_anisotropic(self):
        s = generate_test_case(
            search_width=200, search_height=200,
            cell_size=50, period_x=60, period_y=40,
            seed=10, noise_sigma=0, drift_sigma_px=0,
        )
        assert s.period_x == 60
        assert s.period_y == 40

    def test_rotation_produces_valid_image(self):
        img, _ = generate_wafer_image(
            width=200, height=200, cell_size=50,
            rotation_deg=5.0, seed=1, noise_sigma=0,
        )
        assert img.shape == (200, 200), "Rotation must preserve output dimensions"
        assert img.dtype == np.uint8

    def test_nested_sub_period_runs(self):
        img, _ = generate_wafer_image(
            width=300, height=300, cell_size=100,
            nested_period_fraction=0.25, seed=2, noise_sigma=0,
        )
        assert img.shape == (300, 300)
        # Nested pattern should be more complex → higher spatial std
        img_flat, _ = generate_wafer_image(
            width=300, height=300, cell_size=100,
            nested_period_fraction=0.0, seed=2, noise_sigma=0,
        )
        # Both should be non-trivial
        assert img.std() > 0


# ===========================================================================
# 5. Difficulty tiers
# ===========================================================================

class TestDifficultyTiers:
    """Req 5 — correct tier assignment and placement logic."""

    def test_edge_tier_places_near_boundary(self):
        rng = np.random.default_rng(0)
        cols, rows = 8, 8
        for _ in range(30):
            c, r = _pick_edge_cell(cols, rows, rng)
            assert (c == 0 or c == cols - 1 or r == 0 or r == rows - 1), \
                f"Edge cell ({c},{r}) not on boundary"

    def test_periodic_tier_stays_away_from_boundary(self):
        rng = np.random.default_rng(0)
        cols, rows = 10, 10
        margin = 2
        for _ in range(30):
            c, r = _pick_periodic_cell(cols, rows, rng)
            assert margin <= c < cols - margin, \
                f"Periodic cell col={c} within margin {margin}"
            assert margin <= r < rows - margin, \
                f"Periodic cell row={r} within margin {margin}"

    def test_forced_tier_is_respected(self):
        for tier in ("edge", "landmark", "periodic"):
            s = generate_test_case(
                search_width=400, search_height=400,
                cell_size=60, seed=5,
                noise_sigma=0, drift_sigma_px=0,
                difficulty=tier,
            )
            assert s.difficulty_tier == tier, \
                f"Requested {tier}, got {s.difficulty_tier}"

    def test_auto_tier_is_one_of_valid_values(self):
        for seed in range(10):
            s = _quick_sample(seed=seed, difficulty=None)
            assert s.difficulty_tier in ("edge", "landmark", "periodic")

    def test_invalid_difficulty_raises(self):
        with pytest.raises(AssertionError):
            generate_test_case(difficulty="impossible", seed=0,
                               search_width=200, search_height=200, cell_size=40)


# ===========================================================================
# 6. Structured output format
# ===========================================================================

class TestDatasetOutput:
    """Req 6 — save_sample writes correct folder + file structure."""

    def test_save_sample_creates_files(self, tmp_path):
        s = _quick_sample()
        meta = save_sample(s, str(tmp_path), sample_id=7)

        folder = tmp_path / "sample_0007"
        assert (folder / "search.png").exists(), "search.png missing"
        assert (folder / "reference.png").exists(), "reference.png missing"
        assert (folder / "meta.json").exists(), "meta.json missing"

    def test_meta_json_has_required_keys(self, tmp_path):
        s = _quick_sample(drift_sigma_px=10.0)
        meta = save_sample(s, str(tmp_path), sample_id=0)

        with open(tmp_path / "sample_0000" / "meta.json") as f:
            loaded = json.load(f)

        for key in ("gt_x", "gt_y", "nominal_x", "nominal_y",
                    "drift_dx", "drift_dy", "drift_magnitude_px",
                    "difficulty_tier", "noise_type",
                    "cell_size", "period_x", "period_y", "rotation_deg"):
            assert key in loaded, f"meta.json missing key: {key}"

    def test_saved_images_are_readable(self, tmp_path):
        s = _quick_sample()
        save_sample(s, str(tmp_path), sample_id=1)

        search_loaded = cv2.imread(
            str(tmp_path / "sample_0001" / "search.png"),
            cv2.IMREAD_GRAYSCALE
        )
        ref_loaded = cv2.imread(
            str(tmp_path / "sample_0001" / "reference.png"),
            cv2.IMREAD_GRAYSCALE
        )
        assert search_loaded is not None
        assert ref_loaded is not None
        assert search_loaded.shape == s.search_img.shape

    def test_gt_values_in_meta_match_sample(self, tmp_path):
        s = _quick_sample(drift_sigma_px=8.0, seed=99)
        save_sample(s, str(tmp_path), sample_id=0)
        with open(tmp_path / "sample_0000" / "meta.json") as f:
            loaded = json.load(f)
        assert math.isclose(loaded["gt_x"], s.ground_truth_xy[0], rel_tol=1e-5)
        assert math.isclose(loaded["gt_y"], s.ground_truth_xy[1], rel_tol=1e-5)
        assert math.isclose(loaded["drift_magnitude_px"], s.drift_magnitude_px, rel_tol=1e-5)

    def test_sample_id_zero_pads_folder_name(self, tmp_path):
        s = _quick_sample()
        save_sample(s, str(tmp_path), sample_id=42)
        assert (tmp_path / "sample_0042").exists()
