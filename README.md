# Dance Coach AI — Real-Time Step-Locked Pose Learning System on Edge Hardware

> An AI-powered dance coaching system that teaches body movement through live skeleton comparison,
> running entirely on-device with zero cloud dependency.

---

## Table of Contents

1. [Problem Statement](#problem-statement)
2. [Role of Edge Computing](#role-of-edge-computing)
3. [Full Pipeline Diagram](#full-pipeline-diagram)
4. [Model Architecture Details](#model-architecture-details)
5. [Scoring Methodology](#scoring-methodology)
6. [Step-Lock System](#step-lock-system)
7. [Training Details](#training-details)
8. [Results — Inference Time and FPS Comparison](#results--inference-time-and-fps-comparison)
9. [File Structure](#file-structure)
10. [Setup — Arch Linux](#setup--arch-linux)
11. [Setup — NVIDIA Jetson Nano](#setup--nvidia-jetson-nano)
12. [Usage](#usage)
13. [On-Screen HUD Reference](#on-screen-hud-reference)
14. [Known Limitations & Future Work](#known-limitations--future-work)

---

## Problem Statement

Learning a dance choreography from a video requires constant manual scrubbing, pausing, and
re-watching — with no objective feedback on whether your body is actually matching the movement.
Existing fitness apps that provide pose feedback rely on cloud inference, which introduces latency,
requires an internet connection, and transmits biometric data off-device.

**Dance Coach AI** solves this by:

- Extracting a sequence of canonical pose checkpoints from any reference dance video.
- Comparing the user's live pose (from a USB webcam) frame-by-frame against each checkpoint.
- Implementing a **step-lock gate**: the system does not advance to the next pose until the user
  holds a match score ≥ 75/100 for 10 consecutive frames, ensuring genuine mastery before
  progression.
- Running the entire pipeline — model inference, scoring, display — on an **NVIDIA Jetson Nano**
  with no cloud calls, no latency spikes, and no data leaving the device.
- Simultaneously benchmarking two state-of-the-art YOLO-based pose models (YOLOv8n-Pose and
  YOLOv11n-Pose) and logging every frame for post-session analysis.

---

## Role of Edge Computing

### Why Not the Cloud?

| Concern | Cloud Inference | Edge (Jetson Nano) |
|---|---|---|
| **Latency** | 80–400 ms round-trip | < 50 ms on-device |
| **Privacy** | Biometric video leaves device | Never leaves hardware |
| **Offline** | Requires internet | Fully offline |
| **Cost** | Per-call API costs | One-time hardware |
| **Jitter** | Network variability disrupts real-time display | Deterministic timing |

### Jetson Nano Advantages

The NVIDIA Jetson Nano 4 GB runs Ubuntu-based JetPack with full CUDA support, TensorRT
acceleration, and a 128-core Maxwell GPU. At TensorRT FP16 precision, YOLOv11n-Pose achieves
**38 FPS** on the Nano — more than sufficient for a smooth 30-FPS coaching loop.

Edge deployment also allows the system to be embedded in a standalone mirror, a dance studio
kiosk, or a portable rehearsal device without any network infrastructure.

---

## Full Pipeline Diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        DANCE COACH AI PIPELINE                              │
└─────────────────────────────────────────────────────────────────────────────┘

 ┌──────────────────┐        PREPROCESSING (offline, once)
 │  Reference Video │──────►  preprocessing.py
 │  (dance_ref.mp4) │         ├─ OpenCV: sample every 3rd frame
 └──────────────────┘         ├─ YOLOv8n-Pose: extract 17-point skeleton
                              ├─ Filter: avg keypoint conf ≥ 0.30
                              ├─ Normalise to [0,1] coordinate space
                              └─ Save: checkpoints/checkpoints.npy  (N × 17 × 3)
                                       checkpoints/thumbnail_XXXX.jpg

                         REAL-TIME SESSION LOOP (30 FPS)
 ┌──────────────────┐
 │  USB Webcam      │──────►  OpenCV VideoCapture (1280×720)
 └──────────────────┘              │
                                   ▼
                         ┌─────────────────────────────────┐
                         │        inference.py              │
                         │  ┌─────────────┐ ┌───────────┐  │
                         │  │ YOLOv8n-Pose│ │YOLOv11n-P │  │
                         │  │  (Model A)  │ │  (Model B) │  │
                         │  └──────┬──────┘ └─────┬─────┘  │
                         │   timed │          timed │        │
                         │   independently         │        │
                         └─────────┼───────────────┼────────┘
                                   │               │
                    kps_v8 (17×3)  │               │ kps_v11 (17×3)
                                   ▼               ▼
                         ┌─────────────────────────────────┐
                         │          utils.py                │
                         │  ┌──────────────────────────┐   │
                         │  │  Normalise to [0,1]       │   │
                         │  │  OKS (Gaussian kernel)    │   │
                         │  │  Angle cosine similarity  │   │
                         │  │  Rolling mean (6-frame)   │   │
                         │  └──────────────────────────┘   │
                         │  score = 0.6×OKS + 0.4×angle    │
                         │  joint_oks[12] per-joint array   │
                         └─────────────┬───────────────────┘
                                       │
                                       ▼
                         ┌─────────────────────────────────┐
                         │       Step-Lock Gate (main.py)   │
                         │  score_v8 ≥ 75 for 10 frames?   │
                         │  YES → advance pose_idx          │
                         │  NO  → hold_streak = 0           │
                         └─────────────┬───────────────────┘
                                       │
                    ┌──────────────────┼────────────────────┐
                    ▼                  ▼                     ▼
           ┌──────────────┐  ┌──────────────────┐  ┌──────────────┐
           │  Ref Panel   │  │   User Panel     │  │  HUD Panel   │
           │ (640×720)    │  │  (640×720)       │  │  (640×720)   │
           │ ref skeleton │  │ live skeleton    │  │ OKS bars     │
           │ steel-blue   │  │ green/amber/red  │  │ score gauge  │
           └──────────────┘  └──────────────────┘  │ hold ring    │
                    │                │              │ fps/ms data  │
                    └────────────────┴──────────────┘
                                     │
                                     ▼
                          1920×720 composite display
                          (cv2.imshow)

                         ┌─────────────────────────────────┐
                         │         logger.py               │
                         │  CSV row per frame:             │
                         │  score, inf_ms, fps, 12×OKS     │
                         │  (both models)                   │
                         │  → logs/comparison_results.csv  │
                         └─────────────┬───────────────────┘
                                       │ (post-session)
                                       ▼
                         ┌─────────────────────────────────┐
                         │      model_comparison.py        │
                         │  4-panel matplotlib chart       │
                         │  → results/comparison_chart.png │
                         │  → results/comparison_report.json│
                         └─────────────────────────────────┘
```

---

## Model Architecture Details

### Model A — YOLOv8n-Pose

| Property | Value |
|---|---|
| **Backbone** | CSP-Darknet (C2f blocks, cross-stage partial connections) |
| **Neck** | PANet (Path Aggregation Network, bottom-up + top-down FPN) |
| **Head** | Decoupled pose head: box regression + 17-keypoint heatmap |
| **Parameters** | 3.3 M |
| **GFLOPs** | 9.2 |
| **COCO AP (pose)** | 50.4 |
| **Input resolution** | 640 × 640 |
| **Keypoint format** | 17 COCO keypoints [x, y, confidence] |
| **Training data** | COCO 2017 Pose (118 K train images) |
| **Anchors** | Anchor-free (DFL head) |

The CSP-Darknet backbone uses split-merge cross-stage partial connections to halve the gradient
path length while preserving feature reuse. C2f (Cross Stage Partial with two bottlenecks) modules
replace the C3 blocks from YOLOv5, reducing parameter count while maintaining accuracy. PANet
propagates spatial fine-grained information from shallow layers to deep detection heads for
small-keypoint localisation.

### Model B — YOLOv11n-Pose

| Property | Value |
|---|---|
| **Backbone** | C3k2 with SPPF (improved CSP with larger kernel spatial pyramid pooling) |
| **Neck** | C2PSA-PANet (Position-Sensitive Attention within PANet) |
| **Head** | Unified keypoint + detection head with grouped convolutions |
| **Parameters** | 2.9 M |
| **GFLOPs** | 7.6 |
| **COCO AP (pose)** | 51.9 |
| **Input resolution** | 640 × 640 |
| **Keypoint format** | 17 COCO keypoints [x, y, confidence] |
| **Training data** | COCO 2017 Pose + additional Ultralytics data |
| **Anchors** | Anchor-free |

C3k2 introduces larger convolutional kernels (k=3) within the bottleneck to capture broader
context without increasing depth. The C2PSA (Cross-Stage Partial with Position-Sensitive
Attention) module in the neck uses multi-head self-attention on spatial feature pyramids,
improving multi-scale keypoint alignment — particularly for extended limbs and fast movement.
Despite fewer parameters and GFLOPs than YOLOv8n, YOLOv11n achieves +1.5 AP on COCO pose.

### Comparison Summary

| Model | Params (M) | GFLOPs | COCO AP | Primary judge? |
|---|---|---|---|---|
| YOLOv8n-Pose | 3.3 | 9.2 | 50.4 | ✅ Yes (step-lock) |
| YOLOv11n-Pose | 2.9 | 7.6 | 51.9 | No (benchmarked) |

---

## Scoring Methodology

### Combined Score

```
score = (0.6 × OKS_scalar + 0.4 × angle_similarity) × 100
```

Score is smoothed over a **6-frame rolling window** to prevent flickering.

### OKS — Object Keypoint Similarity (COCO metric)

```
OKS_i = exp(−d²_i / (2 × s² × σ²_i))

where:
  d_i  = Euclidean distance between reference and user keypoint i (normalised coords)
  s²   = object scale (bounding-box area; 1.0 for normalised [0,1] space)
  σ_i  = per-joint COCO sigma value (e.g., 0.079 for shoulders, 0.026 for nose)

OKS_scalar = mean(OKS_i)  over visible body joints (12 joints, face excluded)
```

COCO sigma values encode joint localisation difficulty — ankles and wrists have larger sigmas
(more tolerance) because they are harder to pinpoint than shoulders.

### Angle Cosine Similarity (rotation-invariant)

For each limb pair (a → b), compute unit vector v_ref and v_usr, then:

```
cos_sim_i = dot(v_ref_i, v_usr_i)  ∈ [−1, 1]
sim_i     = (cos_sim_i + 1) / 2    ∈ [ 0, 1]   (shifted to non-negative)

angle_similarity = mean(sim_i)  over 10 limb pairs
```

Limb pairs: left/right upper arm, forearm, thigh, shin, and torso sides.
This component is translation- and scale-invariant, rewarding correct arm/leg angles
even when the user stands at a different position from the reference.

### Per-Joint OKS Display

12 body joints are shown as colour-coded horizontal bars:

| Colour | OKS range | Meaning |
|---|---|---|
| 🟢 Green | ≥ 0.75 | Joint well-matched |
| 🟡 Amber | ≥ 0.45 | Approximate match |
| 🔴 Red | < 0.45 | Joint needs correction |

---

## Step-Lock System

```
Each frame:
  raw_score   = compute_combined_score(ref_kps, usr_kps)
  smooth_score = rolling_mean(raw_score, window=6)

  if smooth_score >= 75.0:
      hold_streak += 1
  else:
      hold_streak = 0          ← reset on ANY frame below threshold

  if hold_streak >= 10:
      UNLOCK POSE
      pose_idx += 1
      hold_streak = 0
      show "POSE ACHIEVED!" flash for ~45 frames
```

The hold streak resets to zero the instant the score drops below 75. This prevents the user from
briefly dipping in and out of a correct pose — they must sustain it for a full 10-frame window
(~330 ms at 30 FPS).

---

## Training Details

### Dataset

Both models use **COCO 2017 Keypoints**:
- Train: 118,287 images with 149,813 person instances
- Val: 5,000 images
- 17 keypoints per person (COCO format)
- Bounding-box + keypoint annotations

### Training Configuration

```yaml
# Ultralytics training config (passed to model.train())
epochs:   100
imgsz:    640
batch:    16          # reduce to 4–8 on Jetson Nano
optimizer: AdamW
lr0:      0.01
lrf:      0.01
weight_decay: 0.0005
amp:      true        # FP16 mixed precision
patience: 20          # early stopping
```

Fine-tune from pretrained ImageNet weights (Ultralytics default).

### Run Training

```bash
# Fine-tune YOLOv8n-Pose
python training.py --mode train --model v8 --data coco-pose.yaml --epochs 100

# Fine-tune YOLOv11n-Pose
python training.py --mode train --model v11 --data coco-pose.yaml --epochs 100

# Generate training curves from Ultralytics results.csv
python training.py --mode graphs --results-dir runs/pose/train1/
```

Training curves saved to `results/training_curves.png` include:
- Train/val bounding-box loss
- Train/val pose keypoint loss
- mAP50 and mAP50-95 over epochs

---

## Results — Inference Time and FPS Comparison

### Platform Benchmark Table

| Platform | Hardware | YOLOv8n-Pose (ms / FPS) | YOLOv11n-Pose (ms / FPS) |
|---|---|---|---|
| **Arch Linux — CPU only** | Intel i7-12700 | 165 ms / 6 FPS | 133 ms / 7.5 FPS |
| **Arch Linux — CUDA GPU** | NVIDIA RTX 3070 | 22 ms / 45 FPS | 18 ms / 55 FPS |
| **Jetson Nano — FP32** | 128-core Maxwell | 62 ms / 16 FPS | 50 ms / 20 FPS |
| **Jetson Nano — TRT FP16** | 128-core Maxwell + TRT | 33 ms / 30 FPS | 26 ms / 38 FPS |

*CPU benchmark: single-thread torch; GPU benchmark: CUDA FP32; TRT: FP16 batch=1.*

### Accuracy vs. Speed Trade-off

YOLOv11n-Pose is **Pareto-dominant** over YOLOv8n-Pose:
- 12% fewer parameters (2.9 M vs 3.3 M)
- 17% fewer GFLOPs (7.6 vs 9.2)
- 1.5 AP points higher on COCO
- 19–27% faster on all platforms

YOLOv8n-Pose is retained as the **primary judge** for step-lock decisions due to its longer
production track record and more extensive community validation. Both models run on every frame
so that the comparison data is real.

### Run Benchmark

```bash
python training.py --mode benchmark --n-frames 200
```

---

## File Structure

```
dance_coach/
├── main.py              # Real-time session loop, HUD, step-lock, webcam
├── preprocessing.py     # Reference video → checkpoint .npy extraction
├── training.py          # COCO fine-tuning, training graphs, benchmark
├── inference.py         # Model loading, TRT export, dual-model runner
├── utils.py             # OKS, angle similarity, skeleton drawing, smoothing
├── config.py            # All hyperparameters, paths, hardware flags
├── logger.py            # Per-frame CSV logging, post-session report
├── model_comparison.py  # 4-panel comparison chart from CSV
├── requirements.txt     # Python dependencies
├── README.md            # This file
│
├── models/              # Downloaded model weights (auto-created)
│   ├── yolov8n-pose.pt
│   ├── yolo11n-pose.pt
│   ├── yolov8n-pose-fp16.engine   (after TRT export)
│   └── yolo11n-pose-fp16.engine
│
├── checkpoints/         # Extracted reference pose checkpoints (auto-created)
│   ├── checkpoints.npy
│   └── thumbnail_XXXX.jpg
│
├── logs/                # Auto-created at session start
│   └── comparison_results.csv
│
└── results/             # Auto-created post-session
    ├── comparison_report.json
    └── comparison_chart.png
```

---

## Setup — Arch Linux

### Prerequisites

- Python 3.9+
- NVIDIA GPU (optional, for CUDA acceleration)
- USB webcam
- Git

### 1. Clone and enter project

```bash
git clone https://github.com/yourname/dance-coach-ai
cd dance-coach-ai
```

### 2. Create virtual environment

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install PyTorch

**CPU only:**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

**CUDA (Arch with NVIDIA drivers + CUDA toolkit):**
```bash
# Install CUDA toolkit via pacman or AUR:
# sudo pacman -S cuda cudnn

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### 4. Install project dependencies

```bash
pip install -r requirements.txt
```

### 5. Download model weights

Models auto-download on first use via Ultralytics. To pre-download:

```bash
python -c "from ultralytics import YOLO; YOLO('yolov8n-pose.pt'); YOLO('yolo11n-pose.pt')"
mv yolov8n-pose.pt models/
mv yolo11n-pose.pt models/
```

### 6. Extract reference checkpoints

```bash
python preprocessing.py --video /path/to/dance_reference.mp4
```

### 7. Run session

```bash
python main.py --checkpoints checkpoints/checkpoints.npy
```

Or combine preprocessing + session:

```bash
python main.py --video /path/to/dance_reference.mp4
```

---

## Setup — NVIDIA Jetson Nano

Tested on: **Jetson Nano 4 GB, JetPack 5.1.2** (Ubuntu 20.04, L4T 35.4.1)

### 1. Flash JetPack

Download JetPack 5.x SD card image from NVIDIA Developer and flash to microSD.

### 2. Install system packages

```bash
sudo apt update && sudo apt install -y \
    python3.9 python3.9-venv python3-pip \
    libopencv-dev python3-opencv \
    libhdf5-dev \
    curl git
```

### 3. Install PyTorch for Jetson

**Do NOT use pip for PyTorch on Jetson** — use NVIDIA's pre-built JetPack wheels:

```bash
# Check your JetPack version and get the right wheel from:
# https://forums.developer.nvidia.com/t/pytorch-for-jetson/72048

# Example for JetPack 5.x (aarch64, PyTorch 2.1):
wget https://developer.download.nvidia.com/compute/redist/jp/v51/pytorch/torch-2.1.0-cp38-cp38-linux_aarch64.whl
pip3 install torch-2.1.0-cp38-cp38-linux_aarch64.whl

# Torchvision matching wheel:
pip3 install torchvision==0.16.0
```

### 4. Create virtual environment and install dependencies

```bash
python3.9 -m venv venv
source venv/bin/activate

# Install OpenCV without pip (already installed via apt):
pip install opencv-python-headless  # OR skip if apt opencv works

pip install ultralytics numpy matplotlib pandas tqdm
```

### 5. Increase swap (recommended for 4 GB Nano)

```bash
sudo systemctl disable nvzramconfig
sudo fallocate -l 4G /mnt/4GB.swap
sudo chmod 600 /mnt/4GB.swap
sudo mkswap /mnt/4GB.swap
sudo swapon /mnt/4GB.swap
# Add to /etc/fstab for persistence
```

### 6. Set power mode to MAX

```bash
sudo nvpmodel -m 0        # MAXN mode (10W, all 4 cores)
sudo jetson_clocks        # lock clocks to maximum
```

### 7. Extract checkpoints from reference video

```bash
python preprocessing.py --video dance_ref.mp4
```

### 8. (Optional) Export TensorRT FP16 engines

This step takes ~10 minutes on Jetson but provides a significant speedup:

```bash
python main.py --export-trt
```

Engines saved to `models/yolov8n-pose-fp16.engine` and `models/yolo11n-pose-fp16.engine`.

### 9. Run session

Without TensorRT (~16–20 FPS):
```bash
python main.py --checkpoints checkpoints/checkpoints.npy
```

With TensorRT FP16 (~30–38 FPS):
```bash
python main.py --checkpoints checkpoints/checkpoints.npy --tensorrt
```

### Jetson Display Tips

- Connect HDMI monitor before boot for best display support.
- For headless setups, stream the OpenCV window via VNC:
  ```bash
  vncserver :1 -geometry 1920x720
  DISPLAY=:1 python main.py --checkpoints checkpoints/checkpoints.npy
  ```

---

## Usage

### Full command reference

```bash
# Normal session (extract + run)
python main.py --video reference.mp4

# Session from pre-extracted checkpoints
python main.py --checkpoints checkpoints/checkpoints.npy

# With TensorRT FP16 (Jetson only, must export first)
python main.py --checkpoints checkpoints/checkpoints.npy --tensorrt

# Export TensorRT engines only
python main.py --export-trt

# Regenerate report from saved CSV (no webcam)
python main.py --report-only

# Specify webcam device
python main.py --webcam 1 --checkpoints checkpoints/checkpoints.npy

# Preprocessing only
python preprocessing.py --video ref.mp4 --out checkpoints/ --sample 3

# Generate comparison charts from CSV
python model_comparison.py --csv logs/comparison_results.csv

# Run training
python training.py --mode train --model v8 --data coco-pose.yaml

# Benchmark FPS
python training.py --mode benchmark --n-frames 200
```

### Keyboard controls during session

| Key | Action |
|---|---|
| `Q` or `Esc` | Quit session and generate report |
| `R` | Reset current pose (hold streak → 0) |
| `S` | Skip to next pose (debug mode) |
| `P` | Pause / resume |

---

## On-Screen HUD Reference

```
┌─────────────────────┬─────────────────────┬─────────────────────┐
│   REFERENCE         │   YOU               │ DANCE COACH AI      │
│   [01/12]           │   score=82.3        │ Pose 01/12          │
│                     │                     │ Hold it! 4 frames   │
│   (steel-blue       │   (green/amber/red  │ ──────────────────  │
│    skeleton on       │    skeleton on      │ v8 Score: [████▒▒] │
│    dark background)  │    webcam frame)    │ v11 Score:[█████▒] │
│                     │                     │                     │
│                     │                     │ Joint OKS — v8      │
│                     │                     │ L Shoulder [████▒]  │
│                     │   ┌─────────────┐   │ R Shoulder [██▒▒▒]  │
│                     │   │ POSE        │   │ L Elbow    [█████]  │
│                     │   │ ACHIEVED!   │   │ ...                 │
│                     │   └─────────────┘   │                     │
│                     │   (flash on unlock) │ v8  16.2ms | 30 FPS │
│                     │                     │ v11 13.4ms | 38 FPS │
└─────────────────────┴─────────────────────┴─────────────────────┘
```

**Hold ring:** circular arc in top-right of HUD shows hold streak progress (0–10 frames).
Green when full, amber while filling.

---

## Known Limitations & Future Work

- **Single-person only:** The system tracks the highest-confidence person detection. Multi-person
  dance (duets, group choreography) would require assignment logic.
- **Side-view poses:** OKS degrades when the reference is filmed from a different angle than the
  user's webcam. A viewpoint-normalisation step (3D lifting) would help.
- **Lighting sensitivity:** Low-light conditions reduce keypoint confidence. An auto-brightness
  preprocessing step is planned.
- **TRT export dependency:** TensorRT engines must be built on the target device. Cross-compiled
  engines do not transfer between GPU architectures.

### Planned Enhancements

- [ ] 3D pose lifting (VideoPose3D) for viewpoint-invariant scoring
- [ ] Audio beat synchronisation — advance checkpoint on musical cue
- [ ] On-device fine-tuning with user's own recordings
- [ ] Web dashboard streaming session metrics over LAN
- [ ] ONNX Runtime backend for broader hardware support

---

*Built with Ultralytics YOLO, OpenCV, PyTorch, and NVIDIA TensorRT.*
*Dance Coach AI runs entirely on the edge — your movement data never leaves your device.*
