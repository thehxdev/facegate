# FaceGate

A high-accuracy, multi-region facial recognition system in Python powered by scaled deep convolutional networks (InsightFace `buffalo_l` ResNet-50 ArcFace + SCRFD 10G) with SQLite persistence.

## Architecture & Upgrades

The system is organized into modular layers designed for high throughput, minimal heap overhead in hot loops, and strict false-positive suppression:

### 1. High-Capacity Scaled Model Architecture
- **Detector**: `SCRFD 10GF` deep ResNet feature pyramid detector capable of detecting faces across large pose variations and scales with high localization accuracy.
- **Recognizer**: `ResNet-50 ArcFace` (`w600k_r50.onnx`, 174 MB) generating 512-dimensional hypersphere embeddings trained on massive face datasets (WebFace600K/Glint360k).
- **Fallback**: OpenCV `YuNet` + `SFace` (128-d) remains available via `--backend opencv`.

### 2. Multi-Crop & Multi-Region Scanning
To eliminate false positives caused by expression changes, partial occlusions, hairstyles, or asymmetric lighting, feature extraction executes multi-region scanning:
1. **Canonical Aligned Face (112x112)**: Standard landmark-normalized geometry.
2. **Horizontal Mirror Flip (112x112)**: Mitigates side-pose and directional illumination bias.
3. **Periocular / Upper Face (112x112)**: Focuses on eyes, brows, and nasal bridge—the most invariant biometric identifiers.
4. **Core / Central Face (112x112)**: Tight crop isolating internal facial geometry and removing peripheral hair/ear/background noise.
5. **Lower Facial Region (112x112)**: Secondary structure isolating mouth, philtrum, and jawline.

All 5 regions are processed in a single batched ONNX forward evaluation and fused into an L2-normalized 512-dimensional composite embedding:
$$\mathbf{e}_{\text{fused}} = \frac{\sum w_i \mathbf{\hat{e}}_i}{\|\sum w_i \mathbf{\hat{e}}_i\|}$$

### 3. False Positive Suppression
- SFace 128-d models with loose 0.363 thresholds often generate false matches in multi-identity databases.
- The upgraded ResNet-50 ArcFace model increases embedding capacity from 128-d to 512-d.
- Multi-region ensemble weighting suppresses peripheral distractions.
- Default cosine similarity threshold is calibrated to **0.45** (where inter-identity similarities are consistently < 0.25).

---

## Requirements & Setup

### Prerequisites
- Python 3.11+
- [`uv`](https://docs.astral.sh/uv/) package manager
- Webcam accessible at `/dev/video*` (Linux) or index 0 (macOS/Windows)

### Installation

Sync dependencies with `uv`:

```bash
uv sync
```

Dependencies:
- `insightface>=2.1`: ResNet-50 ArcFace and SCRFD 10G models
- `onnxruntime>=1.20`: High-performance ONNX inference runtime
- `opencv-python>=5.0`: Computer vision utilities and video capture
- `numpy>=2.4`: Vectorized array and matrix arithmetic
- `pytest>=9.2` (dev): Comprehensive test suite

---

## CLI Usage

### 1. Enrollment Mode (`register`)

Captures video from the webcam, detects a single face, scans multiple regions, averages samples, and stores a 512-d record in SQLite:

```bash
# Enroll using the upgraded ResNet-50 ArcFace model with multi-crop scanning
uv run facegate register --name "Hossein"

# Custom camera index or sample count
uv run facegate register --name "Hossein" --camera 0 --samples 5

# Headless mode (no GUI preview)
uv run facegate register --name "Hossein" --headless
```

### 2. Recognition Mode (`recognize`)

Streams frames in real-time, extracts multi-crop embeddings, and performs vectorized matrix multiplication against database records:

```bash
# Real-time recognition (default: high-accuracy buffalo_l ResNet-50, threshold: 0.45)
uv run facegate recognize

# Single-match mode (exits upon first match)
uv run facegate recognize --once

# Adjust cosine similarity threshold
uv run facegate recognize --threshold 0.50

# Run with legacy OpenCV SFace 128-d backend
uv run facegate recognize --backend opencv
```

Output format upon match:
```text
--------------------------------------------------
  [MATCH FOUND]
  Name:       Hossein
  ID:         f83d813d-0f2d-401f-be5b-70bafadca070
  Similarity: 0.7814 (threshold: 0.450)
  Enrolled:   2026-11-13T13:00:09+00:00
--------------------------------------------------
```

### 3. Database Management

```bash
# List all registered identities
uv run facegate list

# Delete an identity by ID
uv run facegate delete --id <UUID>
```

---

## Running Tests

Run the full automated test suite:

```bash
uv run pytest -v
```
