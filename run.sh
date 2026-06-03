#!/usr/bin/env bash
# One-click launcher for the MNIST app (WSL / Linux).
# Starts the FastAPI backend and the Streamlit frontend, then waits.
# Press Ctrl+C to stop both.
set -e
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH"

if [ ! -f mnist_cnn.pt ]; then
  echo "mnist_cnn.pt not found — training first..."
  python3 train.py
fi

echo "Starting backend on http://localhost:8000 ..."
python3 -m uvicorn backend:app --port 8000 &
BACK_PID=$!

echo "Starting frontend on http://localhost:8501 ..."
streamlit run frontend.py --server.port 8501 &
FRONT_PID=$!

# Stop both when this script is interrupted.
trap "echo; echo 'Stopping...'; kill $BACK_PID $FRONT_PID 2>/dev/null" INT TERM

echo
echo "  Backend : http://localhost:8000  (docs: /docs)"
echo "  Frontend: http://localhost:8501  <-- open this in your browser"
echo "  Press Ctrl+C to stop both."
wait
