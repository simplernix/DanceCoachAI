"""
inference.py — Model loading, TensorRT export, and dual-model inference.

Supports
--------
* YOLOv8n-Pose  (Ultralytics)
* YOLOv11n-Pose (Ultralytics YOLO11)
* TensorRT FP16 via Ultralytics built-in export
* CPU fallback

Each run_inference() call returns a dict:
    {
        "keypoints"  : np.ndarray (17,3) [x,y,conf] in PIXEL coords,
        "bbox"       : (x1,y1,x2,y2) of the best-confidence person,
        "inf_ms"     : float  wall-clock inference time in ms,
        "fps"        : float  1000 / inf_ms,
        "person_conf": float  detection confidence,
    }
    If no person detected, keypoints is None and person_conf is 0.
"""

import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch

import config

# Optional: suppress Ultralytics verbose output
import os
os.environ["YOLO_VERBOSE"] = "False"


# ─── Model loader ─────────────────────────────────────────────────────────────

def load_model(model_cfg: dict, use_trt: bool = False):
    """
    Load YOLO pose model.

    Parameters
    ----------
    model_cfg : one of config.MODEL_A / MODEL_B
    use_trt   : if True, load TensorRT engine (must exist); else load .pt

    Returns
    -------
    Ultralytics YOLO model object
    """
    from ultralytics import YOLO

    if use_trt and Path(model_cfg["trt_weights"]).exists():
        weights = model_cfg["trt_weights"]
        print(f"[Inference] Loading TensorRT engine: {weights}")
    else:
        weights = model_cfg["weights"]
        if not Path(weights).exists():
            # Auto-download via Ultralytics if not present
            print(f"[Inference] Weights not found locally — "
                  f"will auto-download: {weights}")
        else:
            print(f"[Inference] Loading: {weights}")

    model = YOLO(weights)

    # Move to correct device
    device = _resolve_device()
    model.to(device)

    print(f"[Inference] {model_cfg['name']} ready on {device}")
    return model


def _resolve_device() -> str:
    if config.DEVICE == "cuda" and torch.cuda.is_available():
        return "cuda"
    if config.DEVICE == "cuda":
        print("[Inference] CUDA requested but not available — falling back to CPU.")
    return "cpu"


# ─── TensorRT export ──────────────────────────────────────────────────────────

def export_tensorrt(model_cfg: dict) -> str:
    """
    Export a .pt model to TensorRT FP16 engine.
    Returns path to the generated .engine file.
    """
    from ultralytics import YOLO

    weights  = model_cfg["weights"]
    out_path = model_cfg["trt_weights"]

    if Path(out_path).exists():
        print(f"[Inference] TRT engine already exists: {out_path}")
        return out_path

    print(f"[Inference] Exporting {model_cfg['name']} → TensorRT FP16 ...")
    model = YOLO(weights)
    model.export(
        format  = "engine",
        device  = 0,
        half    = True,
        imgsz   = config.IMG_SIZE,
        workspace = 4,   # GB — safe for Jetson 4GB
        verbose = False,
    )
    print(f"[Inference] Export complete → {out_path}")
    return out_path


# ─── Single-frame inference ───────────────────────────────────────────────────

def run_inference(model, frame: np.ndarray, model_cfg: dict) -> dict:
    """
    Run pose estimation on one BGR frame.

    Returns dict with keys: keypoints, bbox, inf_ms, fps, person_conf
    """
    t0 = time.perf_counter()

    results = model(
        frame,
        imgsz   = config.IMG_SIZE,
        verbose = False,
        conf    = 0.25,
        iou     = 0.45,
    )

    t1 = time.perf_counter()
    inf_ms = (t1 - t0) * 1000.0
    fps    = 1000.0 / max(inf_ms, 1e-6)

    kps_px, bbox, conf = _parse_results(results, frame.shape)

    return {
        "keypoints"  : kps_px,
        "bbox"       : bbox,
        "inf_ms"     : inf_ms,
        "fps"        : fps,
        "person_conf": conf,
    }


def _parse_results(
    results,
    frame_shape: Tuple[int, int, int],
) -> Tuple[Optional[np.ndarray], Optional[Tuple], float]:
    """
    Extract keypoints from Ultralytics Results object.

    Returns (kps_px, bbox, conf)
        kps_px : (17,3) float32 [x_px, y_px, conf] or None
        bbox   : (x1,y1,x2,y2) or None
        conf   : float
    """
    if not results or results[0].keypoints is None:
        return None, None, 0.0

    r = results[0]

    # keypoints tensor: (N_persons, 17, 3)  where 3 = [x, y, conf]
    kps_tensor = r.keypoints.data   # torch.Tensor or np.ndarray
    boxes      = r.boxes

    if kps_tensor is None or len(kps_tensor) == 0:
        return None, None, 0.0

    # Convert to numpy
    if hasattr(kps_tensor, "cpu"):
        kps_np = kps_tensor.cpu().numpy()
    else:
        kps_np = np.array(kps_tensor)

    # Pick person with highest detection confidence
    if boxes is not None and len(boxes) > 0:
        confs_np = (boxes.conf.cpu().numpy()
                    if hasattr(boxes.conf, "cpu") else np.array(boxes.conf))
        best_idx = int(np.argmax(confs_np))
        best_conf = float(confs_np[best_idx])
        xyxy = boxes.xyxy[best_idx]
        if hasattr(xyxy, "cpu"):
            xyxy = xyxy.cpu().numpy()
        else:
            xyxy = np.array(xyxy)
        bbox = tuple(xyxy.astype(int))
    else:
        best_idx  = 0
        best_conf = 0.0
        bbox      = None

    if best_idx >= len(kps_np):
        return None, None, 0.0

    kps_px = kps_np[best_idx].astype(np.float32)  # (17,3)

    # Clamp to frame bounds
    h, w = frame_shape[:2]
    kps_px[:, 0] = np.clip(kps_px[:, 0], 0, w - 1)
    kps_px[:, 1] = np.clip(kps_px[:, 1], 0, h - 1)

    return kps_px, bbox, best_conf


# ─── Dual-model runner ────────────────────────────────────────────────────────

class DualModelRunner:
    """
    Holds both YOLO models and runs them on every frame.
    """

    def __init__(self, use_trt: bool = config.USE_TENSORRT):
        print("[DualModelRunner] Loading Model A (YOLOv8n-Pose) ...")
        self.model_a = load_model(config.MODEL_A, use_trt=use_trt)
        print("[DualModelRunner] Loading Model B (YOLOv11n-Pose) ...")
        self.model_b = load_model(config.MODEL_B, use_trt=use_trt)

    def run(self, frame: np.ndarray) -> Tuple[dict, dict]:
        """
        Run both models on the same frame independently.

        Returns (result_a, result_b) — same dict format as run_inference()
        """
        res_a = run_inference(self.model_a, frame, config.MODEL_A)
        res_b = run_inference(self.model_b, frame, config.MODEL_B)
        return res_a, res_b
