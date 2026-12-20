"""Streamlit app: crack segmentation (U-Net / ResNet34) + crack width in mm.

Run from the repo root:
    streamlit run src/app.py
"""
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import streamlit as st
import torch
from PIL import Image
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize

# Weights are not stored in git. Download best_crack_model.pth from the
# GitHub Release and put it in the weights/ folder at the repo root.
MODEL_PATH = Path(__file__).resolve().parent.parent / "weights" / "best_crack_model.pth"
IMG_SIZE = 256

st.set_page_config(page_title="Crack Width Detector", layout="centered")
st.title("Crack Detection & Width Measurement")
st.write("Upload a crack image to detect and measure crack width in mm.")


@st.cache_resource
def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=1,
        activation=None,
    )
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()
    return model, device


def measure_crack_width(mask, pixels_per_mm):
    """Width = 2 x distance-to-edge at each skeleton pixel, converted to mm."""
    mask = mask.astype(np.uint8)
    if mask.sum() == 0:
        return None

    skeleton = skeletonize(mask.astype(bool))
    dist_transform = distance_transform_edt(mask)
    skeleton_coords = np.column_stack(np.where(skeleton))
    if len(skeleton_coords) == 0:
        return None

    widths_mm = [2 * dist_transform[y, x] / pixels_per_mm for y, x in skeleton_coords]
    return {
        "max_width_mm": round(float(max(widths_mm)), 3),
        "mean_width_mm": round(float(np.mean(widths_mm)), 3),
        "min_width_mm": round(float(min(widths_mm)), 3),
        "crack_length_mm": round(len(skeleton_coords) / pixels_per_mm, 2),
    }


if not MODEL_PATH.exists():
    st.error(
        f"Model weights not found at `{MODEL_PATH.relative_to(MODEL_PATH.parent.parent)}`. "
        "Download `best_crack_model.pth` from the repo's Releases page and put it in `weights/`."
    )
    st.stop()

model, device = load_model()

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
pixels_per_mm = st.number_input(
    "Pixels per mm (calibration)", value=4.0, step=0.1, min_value=0.1,
    help="How many image pixels equal 1 mm on the real surface. Widths in mm depend on this value.",
)

if uploaded_file is not None:
    orig = np.array(Image.open(uploaded_file).convert("RGB"))
    h, w = orig.shape[:2]

    resized = cv2.resize(orig, (IMG_SIZE, IMG_SIZE))
    tensor_img = torch.from_numpy(resized / 255.0).permute(2, 0, 1).unsqueeze(0).float().to(device)

    with torch.no_grad():
        pred = torch.sigmoid(model(tensor_img))
        mask_small = (pred > 0.5).float().cpu().numpy()[0, 0]

    mask_full = cv2.resize(mask_small, (w, h), interpolation=cv2.INTER_NEAREST)
    result = measure_crack_width(mask_full, pixels_per_mm)

    col1, col2 = st.columns(2)
    with col1:
        st.image(orig, caption="Original", use_container_width=True)
    with col2:
        st.image(mask_full, caption="Predicted Crack Mask", use_container_width=True, clamp=True)

    st.subheader("Measurement Results")
    if result:
        st.metric("Maximum Crack Width", f"{result['max_width_mm']} mm")
        st.metric("Mean Crack Width", f"{result['mean_width_mm']} mm")
        st.metric("Minimum Crack Width", f"{result['min_width_mm']} mm")
        st.metric("Crack Length", f"{result['crack_length_mm']} mm")
    else:
        st.warning("No crack detected in this image.")
