"""Streamlit frontend: draw a digit, send it to the FastAPI backend, show prediction.

Run:  streamlit run frontend.py
The backend must be running (default http://localhost:8000).
"""
import io
import os

import numpy as np
import requests
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas

BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000")

st.set_page_config(page_title="MNIST Digit Predictor", page_icon="✏️")
st.title("✏️ MNIST Digit Predictor")
st.write("Draw a digit (0-9) in the box below, then click **Predict**.")

col1, col2 = st.columns([1, 1])

with col1:
    # White stroke on black background = same convention as MNIST.
    canvas = st_canvas(
        fill_color="rgba(0,0,0,0)",
        stroke_width=18,
        stroke_color="#FFFFFF",
        background_color="#000000",
        height=280,
        width=280,
        drawing_mode="freedraw",
        key="canvas",
    )
    predict_clicked = st.button("Predict", type="primary", use_container_width=True)

with col2:
    if predict_clicked:
        if canvas.image_data is None or canvas.image_data[:, :, :3].sum() == 0:
            st.warning("Please draw a digit first.")
        else:
            # Canvas gives RGBA; convert to grayscale PNG bytes for the API.
            rgba = canvas.image_data.astype(np.uint8)
            img = Image.fromarray(rgba).convert("L")
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            buf.seek(0)
            try:
                resp = requests.post(
                    f"{BACKEND_URL}/predict",
                    files={"file": ("digit.png", buf, "image/png")},
                    timeout=10,
                )
                resp.raise_for_status()
                result = resp.json()
            except Exception as e:  # noqa: BLE001
                st.error(f"Backend request failed: {e}")
            else:
                if "error" in result:
                    st.error(result["error"])
                else:
                    st.metric("Prediction", result["prediction"],
                              f"{result['confidence'] * 100:.1f}% confident")
                    st.bar_chart({"probability": result["probabilities"]})

with st.sidebar:
    st.header("Status")
    try:
        h = requests.get(f"{BACKEND_URL}/health", timeout=3).json()
        st.success(f"Backend online · model_loaded={h.get('model_loaded')}")
    except Exception:  # noqa: BLE001
        st.error(f"Backend offline at {BACKEND_URL}")
    st.caption(f"Backend: {BACKEND_URL}")
