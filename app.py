"""Colorful, interactive Streamlit web app for U-Net Brain Tumor MRI Segmentation."""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import matplotlib
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageDraw

st.set_page_config(
    page_title="Brain Tumor MRI Lab | U-Net",
    page_icon="🧠",
    layout="wide",
)

# Custom vibrant styling
st.markdown(
    """
    <style>
    .hero-banner {
        background: linear-gradient(135deg, #1e1b4b 0%, #4338ca 45%, #06b6d4 100%);
        padding: 1.6rem 2rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.2rem;
        box-shadow: 0 10px 25px rgba(67, 56, 202, 0.25);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 2.1rem;
        font-weight: 800;
        letter-spacing: -0.02em;
    }
    .hero-banner p {
        margin: 0.5rem 0 0 0;
        font-size: 1.02rem;
        opacity: 0.94;
    }
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-top: 0.9rem;
    }
    .pill {
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.28);
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

IMG_SIZE = (128, 128)
MODEL_CANDIDATES = [
    Path("models/unet_brain_tumor.keras"),
    Path("models/unet_brain_tumor.h5"),
]
SAMPLE_DIR = Path("sample_images")
ASSETS_DIR = Path("assets")

HIGHLIGHT_COLORS = {
    "Neon Coral": (255, 75, 110),
    "Electric Cyan": (0, 229, 255),
    "Laser Lime": (57, 255, 20),
    "Solar Gold": (255, 196, 0),
    "Ultraviolet": (192, 132, 252),
}


def _get_model_url() -> str | None:
    url = os.environ.get("MODEL_URL")
    if url:
        return url
    try:
        return st.secrets.get("MODEL_URL")
    except Exception:
        return None


@st.cache_resource(show_spinner="Waking up U-Net neural network...")
def load_segmentation_model() -> tuple[tf.keras.Model | None, str]:
    for path in MODEL_CANDIDATES:
        if path.exists():
            return tf.keras.models.load_model(path, compile=False), str(path)

    model_url = _get_model_url()
    if model_url:
        ext = ".h5" if model_url.lower().endswith(".h5") else ".keras"
        target = Path("models") / f"unet_brain_tumor{ext}"
        target.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(model_url, target)
        return tf.keras.models.load_model(target, compile=False), str(target)

    return None, ""


def preprocess_mri(pil_img: Image.Image) -> np.ndarray:
    rgb = pil_img.convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def create_mask_overlay(
    pil_img: Image.Image,
    binary_mask: np.ndarray,
    rgb_color: tuple[int, int, int],
    alpha: float = 0.5,
) -> Image.Image:
    base = np.asarray(
        pil_img.convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    overlay = base.copy()
    color_arr = np.array(rgb_color, dtype=np.float32)
    mask_bool = binary_mask > 0
    overlay[mask_bool] = (1.0 - alpha) * base[mask_bool] + alpha * color_arr
    return Image.fromarray(np.uint8(np.clip(overlay, 0, 255)))


def create_contour_box_view(
    pil_img: Image.Image,
    binary_mask: np.ndarray,
    rgb_color: tuple[int, int, int],
) -> Image.Image:
    base = pil_img.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
    mask_big = np.asarray(
        Image.fromarray(binary_mask * 255).resize((256, 256), Image.Resampling.NEAREST)
    ) > 127

    arr = np.asarray(base, dtype=np.uint8).copy()
    # Find boundary pixels (4-neighborhood edge)
    padded = np.pad(mask_big, 1, mode="constant", constant_values=False)
    interior = (
        padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
    )
    edge = mask_big & (~interior)
    arr[edge] = np.array(rgb_color, dtype=np.uint8)
    out_img = Image.fromarray(arr)

    ys, xs = np.where(mask_big)
    if len(xs) > 0:
        draw = ImageDraw.Draw(out_img)
        draw.rectangle(
            [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            outline=rgb_color,
            width=2,
        )
    return out_img


def create_probability_heatmap(
    pil_img: Image.Image,
    prob_map: np.ndarray,
    cmap_name: str = "inferno",
    alpha: float = 0.55,
) -> Image.Image:
    base = pil_img.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
    cmap = matplotlib.colormaps[cmap_name]
    colored = cmap(prob_map)[:, :, :3]
    heat = Image.fromarray(np.uint8(colored * 255)).resize(
        (256, 256), Image.Resampling.BILINEAR
    )
    return Image.blend(base, heat, alpha=alpha)


# Hero Banner
st.markdown(
    """
    <div class="hero-banner">
        <h1>🧠 NeuroScan AI — Brain Tumor MRI Segmentation</h1>
        <p>Interactive pixel-level tumor localization powered by a 4-stage <b>U-Net</b> &amp; <b>BCE + Dice Loss</b> — built by <b>Prithika M</b>.</p>
        <div class="pill-row">
            <span class="pill">🎯 Pixel-Level Masking</span>
            <span class="pill">🔬 Patient-Level Split</span>
            <span class="pill">🎨 Live Colormap &amp; Contour Lab</span>
            <span class="pill">⚡ Instant Browser Inference</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.info(
    "**Research Prototype:** Built for biomedical engineering education & portfolio demonstration — not for clinical diagnosis.",
    icon="ℹ️",
)

# Sidebar Controls
with st.sidebar:
    st.header("🎨 Visual Studio")
    highlight_choice = st.selectbox(
        "Tumor Highlight Color",
        options=list(HIGHLIGHT_COLORS.keys()),
        index=0,
    )
    heatmap_style = st.selectbox(
        "Probability Heatmap Palette",
        options=["inferno", "plasma", "turbo", "viridis"],
        index=0,
    )
    threshold = st.slider(
        "Detection Sensitivity Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Lower = catches fainter regions; Higher = stricter tumor boundary.",
    )
    overlay_alpha = st.slider(
        "Overlay Glow Opacity",
        min_value=0.15,
        max_value=0.85,
        value=0.50,
        step=0.05,
    )

    st.divider()
    challenge_mode = st.toggle(
        "🕵️ Radiologist Challenge Mode",
        value=False,
        help="Hide AI results first so you can try spotting the tumor yourself before revealing!",
    )

    st.divider()
    st.subheader("Model Card")
    st.markdown(
        "- **Architecture:** 4-Stage U-Net (~1.9M params)\n"
        "- **Input:** 128 × 128 × 3 FLAIR MRI\n"
        "- **Loss:** Binary Cross-Entropy + Dice"
    )

model, model_source = load_segmentation_model()

if model is None:
    st.error(
        "Model file not found yet! Upload `unet_brain_tumor.keras` to `models/` on GitHub."
    )
else:
    st.toast("U-Net model ready!", icon="🧠")

# Sample Quick-Pick Buttons + Uploader
sample_files = sorted(
    [p for p in SAMPLE_DIR.glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}]
)

if "active_sample" not in st.session_state:
    st.session_state.active_sample = sample_files[0].name if sample_files else None
if "revealed" not in st.session_state:
    st.session_state.revealed = False

st.subheader("1. Pick a Sample MRI or Upload Your Own")
up_col, btn_col = st.columns([1.3, 1.7])

with up_col:
    uploaded = st.file_uploader(
        "Upload Brain MRI Slice (PNG / JPG / TIF)",
        type=["png", "jpg", "jpeg", "tif", "tiff"],
    )

with btn_col:
    if sample_files:
        st.caption("⚡ 1-Click Sample Scans:")
        b_cols = st.columns(min(len(sample_files), 3))
        for idx, sp in enumerate(sample_files[:3]):
            label = sp.stem.replace("_", " ").title()
            emoji = "✅" if "no" in sp.stem.lower() else "🧪"
            if b_cols[idx].button(f"{emoji} {label}", use_container_width=True):
                st.session_state.active_sample = sp.name
                st.session_state.revealed = False
    else:
        st.info("Add sample MRIs into `sample_images/` for 1-click buttons here.")

selected_image: Image.Image | None = None
image_caption = ""

if uploaded is not None:
    selected_image = Image.open(uploaded)
    image_caption = f"Uploaded: {uploaded.name}"
elif st.session_state.active_sample and (SAMPLE_DIR / st.session_state.active_sample).exists():
    selected_image = Image.open(SAMPLE_DIR / st.session_state.active_sample)
    image_caption = f"Sample: {st.session_state.active_sample}"

# Run Inference & Interactive Display
if selected_image is not None and model is not None:
    mri_batch = preprocess_mri(selected_image)
    prob_map = model.predict(mri_batch, verbose=0)[0, :, :, 0]
    binary_mask = (prob_map > threshold).astype(np.uint8)

    tumor_pixels = int(binary_mask.sum())
    total_pixels = int(binary_mask.size)
    tumor_pct = (tumor_pixels / total_pixels) * 100.0
    max_conf = float(prob_map.max())
    tumor_found = tumor_pixels > 15

    rgb_color = HIGHLIGHT_COLORS[highlight_choice]

    st.divider()
    if challenge_mode and not st.session_state.revealed:
        st.subheader("🕵️ Challenge Mode: Can You Spot the Tumor?")
        ch1, ch2 = st.columns([1, 1])
        ch1.image(
            selected_image.convert("RGB").resize((280, 280)),
            caption=image_caption,
            use_container_width=True,
        )
        with ch2:
            st.markdown(
                "Inspect the FLAIR MRI slice on the left. Do you see an abnormal hyperintense region?"
            )
            guess = st.radio("Your guess:", ["Tumor Present", "No Tumor / Healthy"])
            if st.button("✨ Reveal U-Net Prediction", type="primary"):
                st.session_state.revealed = True
                correct = (guess == "Tumor Present" and tumor_found) or (
                    guess == "No Tumor / Healthy" and not tumor_found
                )
                if correct:
                    st.balloons()
                    st.toast("Spot on! You matched the U-Net!", icon="🎉")
                st.rerun()
    else:
        st.subheader("2. Segmentation Results")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Detection", "🔴 Tumor Found" if tumor_found else "🟢 Clear / Minimal")
        m2.metric("Tumor Area", f"{tumor_pct:.2f}%")
        m3.metric("Segmented Pixels", f"{tumor_pixels:,} / {total_pixels:,}")
        m4.metric("Peak Confidence", f"{max_conf:.1%}")

        tab1, tab2, tab3 = st.tabs(
            ["🎨 4-Panel Visual Lab", "🎯 Contour & Bounding Box", "📊 Confidence Profile"]
        )

        with tab1:
            p1, p2, p3, p4 = st.columns(4)
            p1.image(
                selected_image.convert("RGB").resize((256, 256)),
                caption=image_caption,
                use_container_width=True,
            )
            p2.image(
                Image.fromarray(binary_mask * 255).resize((256, 256), Image.Resampling.NEAREST),
                caption="Binary Mask",
                use_container_width=True,
            )
            p3.image(
                create_mask_overlay(selected_image, binary_mask, rgb_color, alpha=overlay_alpha).resize((256, 256)),
                caption=f"Overlay ({highlight_choice})",
                use_container_width=True,
            )
            p4.image(
                create_probability_heatmap(selected_image, prob_map, cmap_name=heatmap_style, alpha=overlay_alpha),
                caption=f"Probability ({heatmap_style})",
                use_container_width=True,
            )

        with tab2:
            c_left, c_right = st.columns([1, 1])
            c_left.image(
                create_contour_box_view(selected_image, binary_mask, rgb_color),
                caption="Tumor Boundary Contour + Bounding Box",
                use_container_width=True,
            )
            with c_right:
                st.markdown("#### What this view shows")
                st.markdown(
                    f"- **Boundary outline:** Exact perimeter of pixels exceeding `{threshold:.2f}` probability.\n"
                    f"- **Bounding box:** Tight localization region around the detected lesion.\n"
                    f"- **Tip:** Try dragging the **Detection Sensitivity Threshold** slider in the sidebar to see the boundary expand or tighten in real time."
                )

        with tab3:
            # Show pixel confidence histogram
            hist, bin_edges = np.histogram(prob_map.ravel(), bins=10, range=(0.0, 1.0))
            st.caption("Distribution of pixel-level tumor probabilities across the 16,384 pixels in this MRI slice:")
            st.bar_chart(
                {"Pixel Count": hist},
                height=240,
            )

with st.expander("📈 View Training Curves & Test-Set Evaluation"):
    tc = ASSETS_DIR / "training_curves.png"
    sp = ASSETS_DIR / "sample_predictions.png"
    cols = st.columns(2)
    if tc.exists():
        cols[0].image(str(tc), caption="Training & Validation Dice / Loss", use_container_width=True)
    if sp.exists():
        cols[1].image(str(sp), caption="Test-Set Predictions vs. Ground Truth", use_container_width=True)
    if not tc.exists() and not sp.exists():
        st.caption("Add `training_curves.png` and `sample_predictions.png` into `assets/` to display them here.")
