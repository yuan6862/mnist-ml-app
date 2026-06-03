# MNIST Digit Predictor — Local FastAPI + Streamlit

A local ML web app: draw a digit on a Streamlit canvas, a FastAPI backend runs a
PyTorch CNN and returns the predicted digit.

## 🚀 Quick Start

The trained model (`mnist_cnn.pt`, 99.66% test accuracy) is included, so no
training is needed — just install and run.

```bash
git clone https://github.com/yuan6862/mnist-ml-app
cd mnist-ml-app
pip install -r requirements.txt
```

Open two terminals:

```bash
# Terminal 1 — backend
uvicorn backend:app --port 8000

# Terminal 2 — frontend
streamlit run frontend.py
```

Then open **http://localhost:8501**, draw a digit (0–9), and click **Predict**.
(On Linux/WSL you can instead run `bash run.sh` to start both at once.)

Full details below.

```
mnist-ml-app/
├── model_def.py     # CNN architecture (shared by training + backend)
├── train.py         # trains on MNIST CSV -> mnist_cnn.pt
├── backend.py       # FastAPI service (loads mnist_cnn.pt, POST /predict)
├── frontend.py      # Streamlit drawable-canvas UI
├── mnist_cnn.pt     # trained weights (created by train.py)
└── requirements.txt
```

## 1. Install deps

```bash
pip install -r requirements.txt
```

> On this machine the system Python is "externally managed" (PEP 668) and
> `python3-venv` isn't available, so deps were installed with:
> ```bash
> python3 -m pip install --user --break-system-packages \
>   --index-url https://download.pytorch.org/whl/cpu torch torchvision
> python3 -m pip install --user --break-system-packages \
>   fastapi "uvicorn[standard]" streamlit streamlit-drawable-canvas python-multipart requests
> ```
> (CPU-only torch wheel keeps the download small.)

## 2. Train the model

Trains on the **full 60k MNIST** set (auto-downloaded by torchvision to `./data`)
with augmentation (rotation / translation / scale / shear) so the model handles
messy hand-drawn canvas digits, not just clean MNIST:

```bash
python train.py                 # 12 epochs, saves best model to mnist_cnn.pt
python train.py --epochs 20     # train longer for a bit more accuracy
```

Reaches ~99.3% MNIST test accuracy. Writes `mnist_cnn.pt` (keeps the best epoch).

## 3. Run the backend (terminal 1)

```bash
uvicorn backend:app --reload --port 8000
```

Check it: http://localhost:8000/health · docs at http://localhost:8000/docs

## 4. Run the frontend (terminal 2)

```bash
streamlit run frontend.py
```

Opens http://localhost:8501 — draw a digit, click **Predict**.

## API

`POST /predict` — multipart form, field `file` = PNG/JPG image.
Returns `{prediction, confidence, probabilities[10]}`.

## Notes
- Canvas uses **white stroke on black background**, matching MNIST, so no color
  inversion is needed.
- The backend reproduces classic MNIST preprocessing before inference: crop to
  the digit's bounding box → scale into a 20×20 box → center by center-of-mass in
  28×28 → light blur → normalize (mean 0.1307, std 0.3081). This must stay in sync
  with `train.py`. It's the main reason off-center / small drawings now predict
  correctly.
- Set `BACKEND_URL` env var for the frontend if the backend is on another host
  (used later for the cloud-deployment task).

## Accuracy: what changed vs the first version
1. Full 60k MNIST instead of the 6k CSV subset.
2. Training-time augmentation to mimic canvas-drawing variation.
3. Deeper BatchNorm CNN + cosine LR schedule.
4. MNIST-style preprocessing in the backend (the big win for live drawings).
