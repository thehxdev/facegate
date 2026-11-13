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

echo "[2/4] Verifying and warming up face recognition models (CPU & GPU)..."
uv run python -c "
from facegate.cuda_utils import resolve_execution_providers, get_active_device_name
from facegate.engine import FaceEngine

providers_auto = resolve_execution_providers('auto')
device_desc = get_active_device_name(providers_auto)
print(f'Detected hardware execution provider: {device_desc}')

print(f'Initializing FaceEngine default model ({FaceEngine.DEFAULT_MODEL_NAME})...')
engine = FaceEngine(device='auto')
print(f'[+] FaceGate engine initialized successfully with {engine.model_name} on: {engine.active_device}')
"

echo "[3/4] Running automated test suite..."
uv run pytest -v

echo "[4/4] Setup complete!"
echo "=================================================="
echo "Ready to use FaceGate. Quick start:"
echo "  1. Enroll user (GPU):   uv run facegate register --name \"<NAME>\" --device gpu"
echo "  2. Enroll user (CPU):   uv run facegate register --name \"<NAME>\" --device cpu"
echo "  3. Recognize stream:    uv run facegate recognize --device auto"
echo "  4. List identities:     uv run facegate list"
echo "=================================================="
