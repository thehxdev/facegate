#!/usr/bin/env bash
set -euo pipefail

echo "=================================================="
echo "          FaceGate Initialization Script          "
echo "=================================================="

# Check for uv
if ! command -v uv &> /dev/null; then
    echo "[ERROR] 'uv' package manager not found."
    echo "Install uv via: curl -LsSf https://astral.sh/uv/install.sh | sh"
    exit 1
fi

echo "[1/4] Syncing virtual environment and dependencies with uv..."
uv sync

echo "[2/4] Verifying and warming up face recognition models..."
uv run python -c "
import insightface
from insightface.app import FaceAnalysis

print('Loading InsightFace buffalo_l (ResNet-50 ArcFace + SCRFD 10G)...')
app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'], allowed_modules=['detection', 'recognition'])
app.prepare(ctx_id=0, det_size=(640, 640))
print('[+] InsightFace buffalo_l models verified successfully.')
"

echo "[3/4] Running automated test suite..."
uv run pytest -v

echo "[4/4] Setup complete!"
echo "=================================================="
echo "Ready to use FaceGate. Quick start:"
echo "  1. Enroll user:      uv run facegate register --name \"<NAME>\""
echo "  2. Recognize stream: uv run facegate recognize"
echo "  3. List identities:  uv run facegate list"
echo "=================================================="
