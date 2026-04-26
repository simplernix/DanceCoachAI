"""
preprocessing.py — Reference video → keypoint checkpoint sequence.

Pipeline
--------
1. Open reference video with OpenCV.
2. Run YOLOv8n-Pose frame-by-frame (every SAMPLE_EVERY_N frames).
3. Keep frames where a person is detected with high confidence.
4. Save keypoints as a NumPy array: checkpoints.npy  (N × 17 × 3)
5. Optionally save annotated reference frames as thumbnails for the HUD.

Usage (CLI)
-----------
    python preprocessing.py --video dance_ref.mp4 --out checkpoints/
"""

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

import config
from inference import load_model, run_inference

# ─── Constants ────────────────────────────────────────────────────────────────
SAMPLE_EVERY_N   = 3     # sample every Nth frame from reference video
MIN_KPS_CONF     = 0.3   # minimum average keypoint confidence to accept frame
THUMBNAIL_WIDTH  = 320
THUMBNAIL_HEIGHT = 240


# ─── Core extraction ──────────────────────────────────────────────────────────

def extract_checkpoints(
    video_path: str,
    out_dir: str = str(config.CHECKPOINT_DIR),
    sample_every: int = SAMPLE_EVERY_N,
    min_conf: float = MIN_KPS_CONF,
    save_thumbnails: bool = True,
    verbose: bool = True,
) -> np.ndarray:
    """
    Extract pose checkpoints from a reference dance video.

    Returns
    -------
    checkpoints : np.ndarray shape (N, 17, 3) — normalised [0,1] keypoints
    Also saves: <out_dir>/checkpoints.npy
                <out_dir>/thumbnail_XXXX.jpg  (if save_thumbnails)
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_src      = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if verbose:
        print(f"[Preprocessing] Source: {video_path}")
        print(f"  Frames: {total_frames}  FPS: {fps_src:.1f}  "
              f"Res: {frame_w}×{frame_h}")

    # Load the primary model (YOLOv8n-Pose) for reference extraction
    model_cfg = config.MODEL_A
    model     = load_model(model_cfg, use_trt=False)  # always FP32 for preprocessing

    checkpoints:  List[np.ndarray]  = []   # each (17,3)
    thumbnails:   List[Tuple[int, np.ndarray]] = []
    frame_idx     = 0
    accepted      = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % sample_every == 0:
            result = run_inference(model, frame, model_cfg)
            kps_px = result.get("keypoints")   # (17,3) pixel coords or None

            if kps_px is not None:
                avg_conf = kps_px[:, 2].mean()
                if avg_conf >= min_conf:
                    # Normalise to [0,1]
                    kps_norm = kps_px.copy().astype(np.float32)
                    kps_norm[:, 0] /= max(frame_w, 1)
                    kps_norm[:, 1] /= max(frame_h, 1)
                    checkpoints.append(kps_norm)

                    if save_thumbnails:
                        thumb = cv2.resize(frame, (THUMBNAIL_WIDTH, THUMBNAIL_HEIGHT))
                        thumbnails.append((accepted, thumb))
                    accepted += 1

                    if verbose and accepted % 10 == 0:
                        print(f"  [frame {frame_idx:5d}] accepted {accepted} "
                              f"checkpoints (avg_conf={avg_conf:.2f})")

        frame_idx += 1

    cap.release()

    if not checkpoints:
        raise RuntimeError(
            "No valid pose checkpoints extracted — "
            "check video content or lower min_conf."
        )

    arr = np.stack(checkpoints, axis=0)   # (N, 17, 3)
    npy_path = out_path / "checkpoints.npy"
    np.save(str(npy_path), arr)

    if save_thumbnails:
        for idx, thumb in thumbnails:
            cv2.imwrite(str(out_path / f"thumbnail_{idx:04d}.jpg"), thumb)

    if verbose:
        print(f"\n[Preprocessing] Done — {accepted} checkpoints saved → {npy_path}")

    return arr


def load_checkpoints(path: str = str(config.CHECKPOINT_DIR / "checkpoints.npy")) -> np.ndarray:
    """Load previously extracted checkpoints. Shape: (N, 17, 3)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"Checkpoints not found at {p}.\n"
            "Run: python preprocessing.py --video <ref_video>"
        )
    arr = np.load(str(p))
    if arr.ndim != 3 or arr.shape[1:] != (17, 3):
        raise ValueError(f"Unexpected checkpoint shape: {arr.shape}")
    print(f"[Preprocessing] Loaded {len(arr)} checkpoints from {p}")
    return arr


def load_thumbnail(
    checkpoint_idx: int,
    thumb_dir: str = str(config.CHECKPOINT_DIR),
) -> Optional[np.ndarray]:
    """Load a saved reference thumbnail if available."""
    p = Path(thumb_dir) / f"thumbnail_{checkpoint_idx:04d}.jpg"
    if p.exists():
        return cv2.imread(str(p))
    return None


# ─── CLI entry point ──────────────────────────────────────────────────────────

def _parse_args():
    parser = argparse.ArgumentParser(
        description="Extract pose checkpoints from a reference dance video."
    )
    parser.add_argument("--video",  required=True, help="Path to reference video")
    parser.add_argument("--out",    default=str(config.CHECKPOINT_DIR),
                        help="Output directory for checkpoints & thumbnails")
    parser.add_argument("--sample", type=int, default=SAMPLE_EVERY_N,
                        help="Sample every Nth frame (default 3)")
    parser.add_argument("--min-conf", type=float, default=MIN_KPS_CONF,
                        help="Minimum average keypoint confidence (default 0.3)")
    parser.add_argument("--no-thumbs", action="store_true",
                        help="Disable thumbnail saving")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    try:
        arr = extract_checkpoints(
            video_path    = args.video,
            out_dir       = args.out,
            sample_every  = args.sample,
            min_conf      = args.min_conf,
            save_thumbnails = not args.no_thumbs,
            verbose       = True,
        )
        print(f"Checkpoint array shape: {arr.shape}")
    except Exception as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        sys.exit(1)
