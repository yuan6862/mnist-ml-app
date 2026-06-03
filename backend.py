"""FastAPI backend: loads the trained CNN and serves digit predictions.

Run:  uvicorn backend:app --reload --port 8000

The /predict endpoint reproduces the classic MNIST preprocessing so that a raw
canvas drawing looks like a training sample:
  crop to the digit -> scale into a 20x20 box -> center by center-of-mass in
  28x28 -> light blur -> normalize. This matters a lot: without it, an off-center
  or small drawing gets squished and mispredicted.
"""
import io
import os

import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, UploadFile
from PIL import Image, ImageFilter

from model_def import MNISTNet

MODEL_PATH = os.path.join(os.path.dirname(__file__), "mnist_cnn.pt")
MEAN, STD = 0.1307, 0.3081  # must match train.py

app = FastAPI(title="MNIST Digit Predictor")
device = torch.device("cpu")
model = MNISTNet().to(device)
_model_loaded = False

if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    _model_loaded = True


def preprocess(raw: bytes) -> torch.Tensor:
    """Bytes (PNG/JPG, white digit on black) -> normalized 1x1x28x28 tensor."""
    img = Image.open(io.BytesIO(raw)).convert("L")
    arr = np.asarray(img, dtype=np.float32)

    # 1. Bounding box of the inked pixels.
    mask = arr > 20
    if not mask.any():
        return torch.zeros(1, 1, 28, 28)
    ys, xs = np.where(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    digit = Image.fromarray(arr[y0:y1, x0:x1].astype(np.uint8))

    # 2. Scale the longer side to 20px, keeping aspect ratio.
    h, w = digit.height, digit.width
    scale = 20.0 / max(h, w)
    new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
    digit = digit.resize(new_size, Image.LANCZOS)

    # 3. Paste into a 28x28 black canvas, then recenter on the center of mass.
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(digit, ((28 - new_size[0]) // 2, (28 - new_size[1]) // 2))
    c = np.asarray(canvas, dtype=np.float32)
    total = c.sum()
    if total > 0:
        cy = (c.sum(axis=1) @ np.arange(28)) / total
        cx = (c.sum(axis=0) @ np.arange(28)) / total
        c = np.roll(c, int(round(14 - cy)), axis=0)
        c = np.roll(c, int(round(14 - cx)), axis=1)

    # 4. Light blur to mimic MNIST anti-aliasing, then normalize.
    c = np.asarray(Image.fromarray(c.astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(0.5)), dtype=np.float32) / 255.0
    c = (c - MEAN) / STD
    return torch.from_numpy(c).unsqueeze(0).unsqueeze(0).to(device)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _model_loaded}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not _model_loaded:
        return {"error": "model not loaded — run train.py to create mnist_cnn.pt"}
    raw = await file.read()
    x = preprocess(raw)
    with torch.no_grad():
        probs = F.softmax(model(x), dim=1).squeeze(0).tolist()
    pred = int(np.argmax(probs))
    return {"prediction": pred, "confidence": probs[pred], "probabilities": probs}
