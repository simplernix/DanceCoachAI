"""
utils.py — Scoring utilities, skeleton drawing, rolling smoothing.

Scoring pipeline
----------------
combined = 0.6 × OKS_score + 0.4 × angle_score   (both in [0, 1])
final    = combined × 100

OKS (Object Keypoint Similarity)
    Gaussian kernel per keypoint with COCO sigma values.
    Returns scalar OKS ∈ [0,1] and per-joint OKS array (12 body joints).

Angle cosine similarity
    Compute unit vectors for each LIMB_PAIR, then cosine similarity.
    Mean across all limbs, clamped to [0,1].

Rolling smoother
    Circular buffer of length SMOOTHING_WINDOW, returns running mean.
"""

from collections import deque
from typing import List, Optional, Tuple

import cv2
import numpy as np

import config


# ─── OKS ─────────────────────────────────────────────────────────────────────

def compute_oks(
    ref_kps: np.ndarray,
    usr_kps: np.ndarray,
    scale: float = 1.0,
) -> Tuple[float, np.ndarray]:
    """
    Parameters
    ----------
    ref_kps : (17, 3) array  [x, y, conf]
    usr_kps : (17, 3) array  [x, y, conf]
    scale   : bounding-box area normaliser (default 1.0 → normalised coords)

    Returns
    -------
    scalar_oks  : float in [0, 1]  — mean over visible joints
    joint_oks   : (12,) array      — OKS per body joint (BODY_JOINT_INDICES)
    """
    sigmas  = config.OKS_SIGMAS
    vars_   = (2 * sigmas) ** 2  # variance per joint

    # visibility mask — both ref and user keypoint must be detected (conf > 0)
    vis_ref  = ref_kps[:, 2] > 0.1
    vis_usr  = usr_kps[:, 2] > 0.1
    vis_both = vis_ref & vis_usr   # (17,)

    dx = ref_kps[:, 0] - usr_kps[:, 0]
    dy = ref_kps[:, 1] - usr_kps[:, 1]
    d2 = dx**2 + dy**2  # squared Euclidean

    # s² = object scale squared; when using normalised [0,1] coords, s²=1
    s2 = max(scale, 1e-6)

    e   = d2 / (2 * s2 * vars_ + 1e-6)
    oks = np.exp(-e)  # (17,)
    oks[~vis_both] = 0.0

    # Body-joint subset (12)
    body_oks = oks[config.BODY_JOINT_INDICES]  # (12,)

    # scalar: mean over visible body joints
    vis_body = vis_both[config.BODY_JOINT_INDICES]
    n_vis = vis_body.sum()
    if n_vis == 0:
        return 0.0, np.zeros(config.NUM_BODY_JOINTS)

    scalar_oks = body_oks[vis_body].mean()
    return float(scalar_oks), body_oks


# ─── Angle cosine similarity ──────────────────────────────────────────────────

def _limb_vector(kps: np.ndarray, a: int, b: int) -> Optional[np.ndarray]:
    """Unit vector from keypoint a → b; None if either invisible."""
    if kps[a, 2] < 0.1 or kps[b, 2] < 0.1:
        return None
    v = kps[b, :2] - kps[a, :2]
    norm = np.linalg.norm(v)
    if norm < 1e-6:
        return None
    return v / norm


def compute_angle_similarity(
    ref_kps: np.ndarray,
    usr_kps: np.ndarray,
) -> float:
    """
    Mean cosine similarity across LIMB_PAIRS ∈ [0, 1].
    (cosine is in [-1,1], shifted to [0,1] via (cos+1)/2)
    """
    sims = []
    for a, b in config.LIMB_PAIRS:
        rv = _limb_vector(ref_kps, a, b)
        uv = _limb_vector(usr_kps, a, b)
        if rv is None or uv is None:
            continue
        cos = float(np.dot(rv, uv))
        sims.append((cos + 1.0) / 2.0)

    if not sims:
        return 0.0
    return float(np.mean(sims))


# ─── Combined score ───────────────────────────────────────────────────────────

def compute_combined_score(
    ref_kps: np.ndarray,
    usr_kps: np.ndarray,
    scale: float = 1.0,
) -> Tuple[float, np.ndarray]:
    """
    Returns (score_0_100, joint_oks_12)
    """
    oks_scalar, joint_oks = compute_oks(ref_kps, usr_kps, scale)
    angle_sim              = compute_angle_similarity(ref_kps, usr_kps)
    combined = (config.SCORE_OKS_WEIGHT * oks_scalar
                + config.SCORE_ANGLE_WEIGHT * angle_sim)
    return float(combined * 100.0), joint_oks


# ─── Rolling smoother ─────────────────────────────────────────────────────────

class RollingMean:
    def __init__(self, window: int = config.SMOOTHING_WINDOW):
        self._buf = deque(maxlen=window)

    def update(self, value: float) -> float:
        self._buf.append(value)
        return float(np.mean(self._buf))

    def reset(self):
        self._buf.clear()


# ─── Keypoint normalisation ───────────────────────────────────────────────────

def normalise_keypoints(kps: np.ndarray, frame_w: int, frame_h: int) -> np.ndarray:
    """
    Convert pixel coordinates → [0,1] range.
    kps: (17, 3) [x_px, y_px, conf]
    """
    out = kps.copy().astype(np.float32)
    out[:, 0] /= max(frame_w, 1)
    out[:, 1] /= max(frame_h, 1)
    return out


def denormalise_keypoints(kps: np.ndarray, frame_w: int, frame_h: int) -> np.ndarray:
    """[0,1] → pixel coordinates."""
    out = kps.copy().astype(np.float32)
    out[:, 0] *= frame_w
    out[:, 1] *= frame_h
    return out


def align_to_torso(kps: np.ndarray) -> np.ndarray:
    """
    Translate keypoints so the mid-hip is at origin (scale-invariant comparison).
    Works on normalised or pixel coords.
    """
    out = kps.copy()
    l_hip_idx, r_hip_idx = 11, 12
    if kps[l_hip_idx, 2] > 0.1 and kps[r_hip_idx, 2] > 0.1:
        cx = (kps[l_hip_idx, 0] + kps[r_hip_idx, 0]) / 2.0
        cy = (kps[l_hip_idx, 1] + kps[r_hip_idx, 1]) / 2.0
        out[:, 0] -= cx
        out[:, 1] -= cy
    return out


# ─── Skeleton drawing ─────────────────────────────────────────────────────────

def _oks_colour(oks_val: float) -> Tuple[int, int, int]:
    if oks_val >= config.OKS_GREEN_THRESH:
        return config.COL_GREEN
    elif oks_val >= config.OKS_AMBER_THRESH:
        return config.COL_AMBER
    return config.COL_RED


def draw_skeleton(
    frame: np.ndarray,
    kps_px: np.ndarray,             # (17,3) pixel coords
    joint_oks: Optional[np.ndarray] = None,  # (12,) if None, uniform colour
    skeleton_colour: Tuple = config.USER_SKELETON_COL,
    radius: int = 6,
    thickness: int = 2,
) -> np.ndarray:
    """Draw skeleton on frame in-place, returns frame."""
    h, w = frame.shape[:2]

    def pt(idx):
        x = int(np.clip(kps_px[idx, 0], 0, w - 1))
        y = int(np.clip(kps_px[idx, 1], 0, h - 1))
        return (x, y), kps_px[idx, 2] > 0.1

    # Draw limb lines first
    for a, b in config.SKELETON_PAIRS:
        pa, va = pt(a)
        pb, vb = pt(b)
        if va and vb:
            cv2.line(frame, pa, pb, skeleton_colour, thickness, cv2.LINE_AA)

    # Draw keypoint circles
    for coco_idx in config.BODY_JOINT_INDICES:
        p, v = pt(coco_idx)
        if not v:
            continue
        # OKS colour for this joint
        if joint_oks is not None:
            body_pos = config.BODY_JOINT_INDICES.index(coco_idx)
            col = _oks_colour(joint_oks[body_pos])
        else:
            col = skeleton_colour
        cv2.circle(frame, p, radius, col, -1, cv2.LINE_AA)
        cv2.circle(frame, p, radius + 1, (0, 0, 0), 1, cv2.LINE_AA)

    return frame


# ─── HUD utilities ────────────────────────────────────────────────────────────

def draw_oks_bars(
    frame: np.ndarray,
    joint_oks: np.ndarray,
    x0: int, y0: int,
    bar_w: int = 90, bar_h: int = 10,
    gap: int = 14,
):
    """Render 12 horizontal OKS bars with joint labels."""
    for i, name in enumerate(config.BODY_JOINT_NAMES):
        val  = float(np.clip(joint_oks[i], 0.0, 1.0))
        col  = _oks_colour(joint_oks[i])
        y    = y0 + i * gap
        # background
        cv2.rectangle(frame, (x0, y), (x0 + bar_w, y + bar_h),
                      (40, 40, 50), -1)
        # filled portion
        fill = int(bar_w * val)
        if fill > 0:
            cv2.rectangle(frame, (x0, y), (x0 + fill, y + bar_h), col, -1)
        # label
        cv2.putText(frame, name, (x0 - 78, y + bar_h - 1),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, config.COL_WHITE, 1,
                    cv2.LINE_AA)
    return frame


def draw_hold_ring(
    frame: np.ndarray,
    cx: int, cy: int,
    streak: int, target: int = config.LOCK_HOLD_FRAMES,
    radius: int = 30,
):
    """Circular progress ring for hold streak."""
    frac  = min(streak / max(target, 1), 1.0)
    angle = int(360 * frac)
    col   = config.COL_GREEN if frac >= 1.0 else config.COL_AMBER
    # background ring
    cv2.ellipse(frame, (cx, cy), (radius, radius), -90, 0, 360,
                (60, 60, 70), 4, cv2.LINE_AA)
    # progress arc
    if angle > 0:
        cv2.ellipse(frame, (cx, cy), (radius, radius), -90, 0, angle,
                    col, 4, cv2.LINE_AA)
    # streak text
    cv2.putText(frame, f"{streak}/{target}", (cx - 14, cy + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, config.COL_WHITE, 1,
                cv2.LINE_AA)


def draw_score_gauge(
    frame: np.ndarray,
    score: float,
    x: int, y: int, w: int = 200, h: int = 22,
    label: str = "Score",
):
    """Horizontal score bar with numeric label."""
    cv2.rectangle(frame, (x, y), (x + w, y + h), (40, 40, 50), -1)
    frac  = np.clip(score / 100.0, 0, 1)
    fill  = int(w * frac)
    if frac >= config.LOCK_SCORE_THRESHOLD / 100.0:
        col = config.COL_GREEN
    elif frac >= 0.5:
        col = config.COL_AMBER
    else:
        col = config.COL_RED
    if fill > 0:
        cv2.rectangle(frame, (x, y), (x + fill, y + h), col, -1)
    cv2.rectangle(frame, (x, y), (x + w, y + h), (80, 80, 90), 1)
    cv2.putText(frame, f"{label}: {score:.1f}",
                (x + 4, y + h - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, config.COL_WHITE, 1,
                cv2.LINE_AA)
