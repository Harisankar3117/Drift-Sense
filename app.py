"""
app.py — Drift-Sense Streamlit Demo
====================================

Interactive demonstration of the multi-cue ensemble matcher for wafer
inspection navigation-error recovery.

Features:
  - Generate or upload Search + Reference images
  - Fused heatmap overlay on search image
  - Bounding box + crosshair at matched location
  - Top-3 candidates table with scores and distances
  - Ambiguity flag and confidence display
  - Slider controls for all configurable parameters
"""

import streamlit as st
import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap
import io
import time

from matcher import match, baseline_template_match, downscale_reference
from generate_test_wafer import generate_test_case


# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Drift-Sense — Wafer Inspection Matcher",
    page_icon="🔬",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #00d4ff;
        text-align: center;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.0rem;
        color: #888;
        text-align: center;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid #0f3460;
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #aaa;
    }
    .success { color: #00ff88; }
    .warning { color: #ffaa00; }
    .danger { color: #ff4444; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown('<div class="main-header">🔬 Drift-Sense</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Navigation-Error Recovery for Wafer Inspection — '
    'Multi-Cue Ensemble Matcher Demo</div>',
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar — Controls
# ---------------------------------------------------------------------------
st.sidebar.header("⚙️ Configuration")

st.sidebar.subheader("📐 Ensemble Weights")
w_ncc = st.sidebar.slider("NCC weight", 0.0, 1.0, 0.5, 0.05,
                           help="Weight for normalized cross-correlation score")
w_phase = st.sidebar.slider("Phase correlation weight", 0.0, 1.0, 0.3, 0.05,
                             help="Weight for phase-correlation score")
w_kp = st.sidebar.slider("Keypoint weight", 0.0, 1.0, 0.2, 0.05,
                          help="Weight for ORB keypoint matching score")

st.sidebar.subheader("🎯 Drift Prior")
lambda_ = st.sidebar.slider("λ (drift-prior strength)", 0.0, 1.0, 0.3, 0.05,
                             help="Higher = stronger preference for center/prior location")

st.sidebar.subheader("🔧 Detection")
nms_radius = st.sidebar.slider("NMS radius (px)", 5, 50, 20, 1,
                                help="Non-max suppression radius for candidate extraction")
threshold = st.sidebar.slider("Score threshold", 0.05, 0.8, 0.2, 0.05,
                               help="Minimum fused score to consider a candidate")
gap_threshold = st.sidebar.slider("Ambiguity gap threshold", 0.01, 0.2, 0.05, 0.01,
                                   help="Score gap below which match is flagged ambiguous")

st.sidebar.subheader("🏭 Synthetic Data — Geometry")
cell_size = st.sidebar.slider("Cell size / period", 30, 150, 80, 10,
                               help="Base period of repeating die cell in pixels")
period_x = st.sidebar.slider("Column period (px)", 20, 200, 80, 5,
                              help="Independent X-axis period (overrides cell size)")
period_y = st.sidebar.slider("Row period (px)", 20, 200, 80, 5,
                              help="Independent Y-axis period (overrides cell size)")
rotation_deg = st.sidebar.slider("Lattice rotation (°)", -10.0, 10.0, 0.0, 0.5,
                                  help="Rotate the entire repeating lattice")
nested_fraction = st.sidebar.slider("Nested sub-period fraction", 0.0, 0.5, 0.0, 0.05,
                                     help="0 = none; 0.25 mimics bit-cell inside DRAM block")
search_size = st.sidebar.slider("Search image size", 200, 800, 400, 50)
seed = st.sidebar.number_input("Random seed", 0, 99999, 42)

st.sidebar.subheader("🔊 Noise Model")
noise_mode = st.sidebar.radio("Noise type",
                               ["additive", "speckle", "mixed"],
                               help="additive=thermal/read; speckle=SEM/coherent; mixed=both")
noise_sigma = st.sidebar.slider("Noise σ", 0.0, 30.0, 8.0, 1.0)

st.sidebar.subheader("📍 Drift Injection")
drift_sigma = st.sidebar.slider("Drift σ (px)", 0.0, 50.0, 15.0, 1.0,
                                 help="Std-dev of drift magnitude (Gaussian; 0 = no drift)")
max_drift = st.sidebar.slider("Max drift (px)", 0.0, 80.0, 40.0, 5.0,
                               help="Hard cap on injected drift magnitude")

st.sidebar.subheader("🧬 Near-Duplicate Decoys")
int_jitter = st.sidebar.slider("Intensity jitter", 0.0, 0.3, 0.08, 0.01,
                                help="Per-cell intensity scale U(1±j)")
cd_jitter = st.sidebar.slider("CD jitter fraction", 0.0, 0.3, 0.12, 0.01,
                               help="Line-width / radius variation per feature")
p_defect = st.sidebar.slider("Defect probability", 0.0, 0.2, 0.03, 0.005,
                              help="Per-cell chance of single-pixel defect")

st.sidebar.subheader("🎚️ Difficulty")
difficulty_choice = st.sidebar.radio(
    "Difficulty tier",
    ["auto", "edge", "landmark", "periodic"],
    help="auto=random mix; edge=near boundary; landmark=near unique feature; periodic=hard uniform region"
)

# ---------------------------------------------------------------------------
# Image source selection
# ---------------------------------------------------------------------------
st.sidebar.subheader("📷 Image Source")
source = st.sidebar.radio("Choose source:", ["Generate synthetic", "Upload images", "Carinthia Dataset"])

search_img = None
reference_img = None
gt_x, gt_y = None, None

if source == "Generate synthetic":
    if st.sidebar.button("🔄 Generate New Test Case", use_container_width=True):
        st.session_state["regenerate"] = True

    # Generate or use cached — include all new params in key
    cache_key = (
        f"tc_{cell_size}_{period_x}_{period_y}_{search_size}_{seed}"
        f"_{noise_sigma}_{noise_mode}_{drift_sigma}_{max_drift}"
        f"_{int_jitter}_{cd_jitter}_{p_defect}_{rotation_deg}"
        f"_{nested_fraction}_{difficulty_choice}"
    )
    if cache_key not in st.session_state or st.session_state.get("regenerate"):
        with st.spinner("Generating synthetic wafer image..."):
            tc = generate_test_case(
                search_width=search_size, search_height=search_size,
                cell_size=cell_size, seed=seed,
                noise_sigma=noise_sigma, noise_mode=noise_mode,
                drift_sigma_px=drift_sigma, max_drift_px=max_drift,
                period_x=period_x, period_y=period_y,
                rotation_deg=rotation_deg,
                nested_period_fraction=nested_fraction,
                cell_intensity_jitter=int_jitter,
                cd_jitter_fraction=cd_jitter,
                p_defect=p_defect,
                difficulty=None if difficulty_choice == "auto" else difficulty_choice,
            )
            st.session_state[cache_key] = tc
            st.session_state["regenerate"] = False

    tc = st.session_state[cache_key]
    search_img = tc.search_img
    reference_img = tc.reference_img
    gt_x, gt_y = tc.ground_truth_xy

elif source == "Upload images":
    col_up1, col_up2 = st.columns(2)
    with col_up1:
        search_file = st.file_uploader("Search Image", type=["png", "jpg", "bmp", "tif"])
        if search_file:
            data = np.frombuffer(search_file.read(), np.uint8)
            search_img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    with col_up2:
        ref_file = st.file_uploader("Reference Image (10x scale)", type=["png", "jpg", "bmp", "tif"])
        if ref_file:
            data = np.frombuffer(ref_file.read(), np.uint8)
            reference_img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)

elif source == "Carinthia Dataset":
    import os
    import glob
    data_dir = r"d:\Semicon\data\data\images"
    if os.path.exists(data_dir):
        images = glob.glob(os.path.join(data_dir, "*.jpg"))
        if images:
            selected_img_path = st.sidebar.selectbox("Select Image", [os.path.basename(p) for p in images])
            
            if selected_img_path:
                full_path = os.path.join(data_dir, selected_img_path)
                search_img = cv2.imread(full_path, cv2.IMREAD_GRAYSCALE)
                
                # Crop a patch to use as reference (e.g. center)
                h, w = search_img.shape
                cw, ch = w // 2, h // 2
                crop_size = min(cell_size, w//4, h//4)
                
                # We'll pick a slightly off-center ground truth
                gt_x, gt_y = cw + 30, ch - 20
                
                x1 = int(gt_x - crop_size//2)
                y1 = int(gt_y - crop_size//2)
                x2 = x1 + crop_size
                y2 = y1 + crop_size
                
                ref_crop = search_img[y1:y2, x1:x2].copy()
                
                # Drift-Sense expects reference to be 10x scale
                reference_img = cv2.resize(ref_crop, (crop_size * 10, crop_size * 10), interpolation=cv2.INTER_CUBIC)
                
                st.sidebar.success(f"Loaded {selected_img_path}")
                st.sidebar.text(f"Search: {w}x{h}\nReference generated from patch at ({gt_x}, {gt_y})")
        else:
            st.sidebar.error("No images found in dataset folder.")
    else:
        st.sidebar.error(f"Dataset directory not found: {data_dir}")

# ---------------------------------------------------------------------------
# Run matcher
# ---------------------------------------------------------------------------
if search_img is not None and reference_img is not None:
    st.markdown("---")

    with st.spinner("Running Drift-Sense matcher..."):
        t0 = time.time()
        result = match(
            search_img, reference_img,
            scale=10.0,
            weights=(w_ncc, w_phase, w_kp),
            lambda_=lambda_,
            nms_radius=nms_radius,
            threshold=threshold,
            gap_threshold=gap_threshold,
        )
        match_time = time.time() - t0

    # Also run baseline for comparison
    bl_x, bl_y, bl_score = baseline_template_match(search_img, reference_img, scale=10.0)

    # --- Metrics row ---
    met_cols = st.columns(5)

    with met_cols[0]:
        conf_class = "success" if result.confidence > 0.7 else ("warning" if result.confidence > 0.4 else "danger")
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value {conf_class}">{result.confidence:.2f}</div>
            <div class="metric-label">Confidence</div>
        </div>""", unsafe_allow_html=True)

    with met_cols[1]:
        amb_text = "⚠️ YES" if result.ambiguous else "✅ NO"
        amb_class = "warning" if result.ambiguous else "success"
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value {amb_class}">{amb_text}</div>
            <div class="metric-label">Ambiguous?</div>
        </div>""", unsafe_allow_html=True)

    with met_cols[2]:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value" style="color: #00d4ff;">({result.x:.1f}, {result.y:.1f})</div>
            <div class="metric-label">Match Location (x, y)</div>
        </div>""", unsafe_allow_html=True)

    with met_cols[3]:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value" style="color: #bb86fc;">{result.scale_used:.2f}×</div>
            <div class="metric-label">Scale Used</div>
        </div>""", unsafe_allow_html=True)

    with met_cols[4]:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value" style="color: #03dac6;">{match_time:.2f}s</div>
            <div class="metric-label">Match Time</div>
        </div>""", unsafe_allow_html=True)

    # --- Ground truth comparison (if available) ---
    if gt_x is not None:
        st.markdown("### 📏 Ground Truth Comparison")
        gt_cols = st.columns(5)

        ds_err = np.sqrt((result.x - gt_x) ** 2 + (result.y - gt_y) ** 2)
        bl_err = np.sqrt((bl_x - gt_x) ** 2 + (bl_y - gt_y) ** 2)

        with gt_cols[0]:
            err_class = "success" if ds_err < cell_size / 2 else "danger"
            st.markdown(f"""<div class="metric-card">
                <div class="metric-value {err_class}">{ds_err:.1f} px</div>
                <div class="metric-label">Drift-Sense Error</div>
            </div>""", unsafe_allow_html=True)

        with gt_cols[1]:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-value" style="color: #ff6b6b;">{bl_err:.1f} px</div>
                <div class="metric-label">Baseline Error (NCC only)</div>
            </div>""", unsafe_allow_html=True)

        with gt_cols[2]:
            winner = "Drift-Sense ★" if ds_err <= bl_err else "Baseline"
            w_color = "success" if ds_err <= bl_err else "danger"
            st.markdown(f"""<div class="metric-card">
                <div class="metric-value {w_color}">{winner}</div>
                <div class="metric-label">Winner</div>
            </div>""", unsafe_allow_html=True)

        # Drift + difficulty info from the generated sample
        if source == "Generate synthetic" and hasattr(tc, 'drift_magnitude_px'):
            with gt_cols[3]:
                drift_mag = getattr(tc, 'drift_magnitude_px', 0.0)
                st.markdown(f"""<div class="metric-card">
                    <div class="metric-value" style="color: #ffcc44;">{drift_mag:.1f} px</div>
                    <div class="metric-label">Injected Drift</div>
                </div>""", unsafe_allow_html=True)

            with gt_cols[4]:
                tier = getattr(tc, 'difficulty_tier', 'unknown')
                tier_color = {"edge": "#44aaff", "landmark": "#ff8844",
                              "periodic": "#ff4444"}.get(tier, "#aaa")
                st.markdown(f"""<div class="metric-card">
                    <div class="metric-value" style="color: {tier_color};">{tier.upper()}</div>
                    <div class="metric-label">Difficulty Tier</div>
                </div>""", unsafe_allow_html=True)

    # --- Visualization ---
    st.markdown("### 🖼️ Match Visualization")
    viz_col1, viz_col2 = st.columns(2)

    template = downscale_reference(reference_img, 10.0)
    th, tw = template.shape[:2]

    with viz_col1:
        st.markdown("**Search Image + Match Location**")
        fig, ax = plt.subplots(1, 1, figsize=(8, 8))
        ax.imshow(search_img, cmap='gray', vmin=0, vmax=255)

        # Draw bounding box for top match
        rect_x = result.x - tw / 2
        rect_y = result.y - th / 2
        rect = patches.Rectangle(
            (rect_x, rect_y), tw, th,
            linewidth=2, edgecolor='#00ff88', facecolor='none',
            label='Drift-Sense match',
        )
        ax.add_patch(rect)

        # Crosshair
        ax.axhline(y=result.y, color='#00ff88', linewidth=0.5, alpha=0.5)
        ax.axvline(x=result.x, color='#00ff88', linewidth=0.5, alpha=0.5)
        ax.plot(result.x, result.y, '+', color='#00ff88', markersize=15, markeredgewidth=2)

        # Show baseline match
        ax.plot(bl_x, bl_y, 'x', color='#ff4444', markersize=12, markeredgewidth=2,
                label='Baseline (NCC only)')

        # Show ground truth if available
        if gt_x is not None:
            ax.plot(gt_x, gt_y, 'o', color='#ffaa00', markersize=10,
                    markeredgewidth=2, fillstyle='none', label='Ground truth')

        # Show other candidates as small markers
        for i, cand in enumerate(result.candidates[1:6]):
            ax.plot(cand.x, cand.y, 's', color='#00d4ff', markersize=6,
                    alpha=0.6, markeredgewidth=1)

        ax.legend(loc='upper right', fontsize=8, framealpha=0.8)
        ax.set_title("Match Result", fontsize=12)
        ax.axis('off')
        st.pyplot(fig)
        plt.close(fig)

    with viz_col2:
        st.markdown("**Fused Heatmap Overlay**")
        if result.fused_heatmap is not None:
            fig, ax = plt.subplots(1, 1, figsize=(8, 8))
            ax.imshow(search_img, cmap='gray', vmin=0, vmax=255)

            # Create custom colormap for overlay
            colors = [(0, 0, 0, 0), (0, 0.5, 1, 0.3), (0, 1, 0.5, 0.5),
                      (1, 1, 0, 0.7), (1, 0, 0, 0.9)]
            cmap = LinearSegmentedColormap.from_list("heatmap", colors)

            # Pad heatmap to match search image size for overlay
            hm = result.fused_heatmap
            padded = np.zeros_like(search_img, dtype=np.float32)
            padded[:hm.shape[0], :hm.shape[1]] = hm

            im = ax.imshow(padded, cmap=cmap, alpha=0.6, vmin=0, vmax=1)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Fused Score")

            # Mark top candidates
            for i, cand in enumerate(result.candidates[:5]):
                color = '#00ff88' if i == 0 else '#00d4ff'
                ax.plot(cand.x - tw / 2, cand.y - th / 2, 'v', color=color,
                        markersize=8, markeredgewidth=1.5)

            ax.set_title("Fused Score Heatmap", fontsize=12)
            ax.axis('off')
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("No heatmap available")

    # --- Reference image preview ---
    st.markdown("### 🔍 Reference Image")
    ref_cols = st.columns([1, 2, 1])
    with ref_cols[1]:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].imshow(reference_img, cmap='gray')
        axes[0].set_title(f"Reference (original: {reference_img.shape[1]}×{reference_img.shape[0]})")
        axes[0].axis('off')

        axes[1].imshow(template, cmap='gray')
        axes[1].set_title(f"Downscaled 10× ({tw}×{th})")
        axes[1].axis('off')

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # --- Candidates table ---
    st.markdown("### 📊 Top Candidates")
    if result.candidates:
        table_data = []
        for i, cand in enumerate(result.candidates[:10]):
            table_data.append({
                "Rank": i + 1,
                "X": f"{cand.x:.1f}",
                "Y": f"{cand.y:.1f}",
                "Fused Score": f"{cand.score:.4f}",
                "NCC": f"{cand.ncc_score:.4f}",
                "Phase": f"{cand.phase_score:.4f}",
                "Keypoint": f"{cand.keypoint_score:.4f}",
                "Dist to Prior": f"{cand.distance_to_prior:.1f}",
                "Re-ranked": f"{cand.reranked_score:.4f}",
            })
        st.dataframe(table_data, use_container_width=True)
    else:
        st.warning("No candidates found. Try lowering the score threshold.")

    # --- Why this works section ---
    with st.expander("📖 Why Drift-Sense beats plain template matching"):
        st.markdown("""
        **The problem:** On periodic wafer images, *every* die cell looks identical to
        plain NCC template matching. The global NCC maximum can land on *any* of these
        identical cells — it's essentially random which one is picked.

        **How Drift-Sense solves this:**

        1. **Multi-cue fusion:** By combining NCC (dense similarity), phase correlation
           (frequency-domain translation), and keypoint matching (structural geometry),
           we get a richer score surface where subtle differences between candidates
           become measurable.

        2. **Drift prior:** The "closest to center" rule (or explicit prior from the
           last stage position) penalizes candidates that are far from where the die
           *should* be. This is physically motivated: stage drift is small.

        3. **Non-max suppression:** Instead of blindly taking the argmax, we extract
           *all* strong candidates and let the prior pick the right one.

        4. **Honest ambiguity flagging:** When two candidates are truly indistinguishable,
           we say so. In fab QA, a false match is far worse than asking a human to verify.

        **Try it yourself:** Increase periodicity (lower cell size) and watch the baseline
        error grow while Drift-Sense stays accurate. Adjust λ to see how the drift prior
        affects candidate selection.
        """)

else:
    st.info("👆 Generate a synthetic test case or upload images to begin.")
    st.markdown("""
    ### How to use this demo

    1. **Generate synthetic data** using the sidebar controls, or **upload** your own
       Search + Reference image pair
    2. Adjust the **ensemble weights** (NCC, Phase, Keypoint) to see how each cue
       contributes to the match
    3. Tune **λ** to control how strongly the matcher prefers locations near the
       image center (or expected position)
    4. Watch the **candidates table** to see how drift-prior re-ranking changes
       the winner
    5. Compare **Drift-Sense error** vs **Baseline error** to see the improvement
    """)
