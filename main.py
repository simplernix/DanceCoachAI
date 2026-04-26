"""
main.py — Dance Coach AI: Real-Time Step-Locked Pose Learning System
=====================================================================

Entry points
------------
Normal session (webcam + reference video):
    python main.py --video dance_ref.mp4

Skip preprocessing (checkpoints already extracted):
    python main.py --checkpoints checkpoints/checkpoints.npy

Use TensorRT engines (Jetson, must be exported first):
    python main.py --video dance_ref.mp4 --tensorrt

Export TensorRT engines only:
    python main.py --export-trt

Replay from existing CSV (no webcam):
    python main.py --report-only

Keyboard controls (during session)
-----------------------------------
  Q / Esc  — quit
  R        — reset current pose
  S        — skip to next pose (debug)
  P        — pause / resume

Display layout (1920 × 720)
----------------------------
  [LEFT 640px]      [CENTRE 640px]     [RIGHT 640px]
  Reference skeleton  User skeleton    HUD panel
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import config
from config import (
    LOCK_SCORE_THRESHOLD, LOCK_HOLD_FRAMES,
    COL_GREEN, COL_AMBER, COL_RED, COL_WHITE,
    COL_BG, COL_GOLD, COL_GREY, COL_CYAN,
    REF_SKELETON_COL, USER_SKELETON_COL,
)
from inference import DualModelRunner
from logger import FrameLogger
from preprocessing import extract_checkpoints, load_checkpoints, load_thumbnail
from utils import (
    compute_combined_score,
    RollingMean,
    normalise_keypoints,
    denormalise_keypoints,
    align_to_torso,
    draw_skeleton,
    draw_oks_bars,
    draw_hold_ring,
    draw_score_gauge,
)


# ─── Constants ────────────────────────────────────────────────────────────────
PANEL_W  = config.PANEL_WIDTH      # 640
PANEL_H  = config.WEBCAM_HEIGHT    # 720
HUD_W    = config.DISPLAY_WIDTH - 2 * PANEL_W  # 640
CANVAS_W = config.DISPLAY_WIDTH    # 1920
CANVAS_H = PANEL_H                 # 720

FONT     = cv2.FONT_HERSHEY_SIMPLEX
FONT_SM  = 0.38
FONT_MD  = 0.52
FONT_LG  = 0.72
FONT_XL  = 1.10


# ─── Session state ────────────────────────────────────────────────────────────

class SessionState:
    def __init__(self, n_poses: int):
        self.n_poses      = n_poses
        self.pose_idx     = 0          # current checkpoint index
        self.hold_streak  = 0          # consecutive frames above threshold
        self.locked       = False      # True during unlock flash
        self.paused       = False
        self.completed    = False
        self.flash_frames = 0          # remaining frames for pose-achieved flash
        self.smoother_v8  = RollingMean(config.SMOOTHING_WINDOW)
        self.smoother_v11 = RollingMean(config.SMOOTHING_WINDOW)

    @property
    def ref_kps(self) -> np.ndarray:
        """Placeholder; actual kps passed in."""
        pass

    def update_streak(self, score_v8: float) -> bool:
        """
        Update hold streak with the primary (v8) score.
        Returns True if pose just unlocked this frame.
        """
        if score_v8 >= LOCK_SCORE_THRESHOLD:
            self.hold_streak += 1
        else:
            self.hold_streak = 0

        if self.hold_streak >= LOCK_HOLD_FRAMES and not self.locked:
            self.locked = True
            self.flash_frames = 45   # ~1.5 s at 30 fps
            self.pose_idx = min(self.pose_idx + 1, self.n_poses - 1)
            self.hold_streak = 0
            if self.pose_idx == self.n_poses - 1:
                self.completed = True
            return True
        return False

    def tick_flash(self):
        if self.flash_frames > 0:
            self.flash_frames -= 1
            if self.flash_frames == 0:
                self.locked = False

    def reset_pose(self):
        self.hold_streak = 0
        self.locked      = False
        self.flash_frames= 0
        self.smoother_v8.reset()
        self.smoother_v11.reset()


# ─── HUD renderer ─────────────────────────────────────────────────────────────

class HUDRenderer:
    """Renders the right-hand info panel (640 × 720)."""

    def __init__(self):
        self._panel = np.zeros((PANEL_H, HUD_W, 3), dtype=np.uint8)

    def render(
        self,
        state: SessionState,
        score_v8: float,
        score_v11: float,
        joint_oks_v8: np.ndarray,
        joint_oks_v11: np.ndarray,
        inf_ms_v8: float,
        inf_ms_v11: float,
        fps_v8: float,
        fps_v11: float,
        status_text: str,
    ) -> np.ndarray:
        panel = self._panel
        panel[:] = (18, 18, 24)

        x0 = 12    # left margin
        y  = 18    # running vertical cursor

        # ── Title bar
        cv2.rectangle(panel, (0, 0), (HUD_W, 40), (28, 28, 40), -1)
        cv2.putText(panel, "DANCE COACH AI", (x0, 28),
                    FONT, FONT_MD, COL_GOLD, 2, cv2.LINE_AA)

        y = 60
        # ── Pose counter
        pose_str = f"Pose  {state.pose_idx + 1:02d} / {state.n_poses:02d}"
        cv2.putText(panel, pose_str, (x0, y), FONT, FONT_SM, COL_WHITE, 1, cv2.LINE_AA)
        y += 22

        # ── Status instruction
        _wrap_text(panel, status_text, x0, y, HUD_W - x0 - 8,
                   FONT, FONT_SM, COL_CYAN, line_height=18)
        y += 42

        # ── Hold ring + score bars
        ring_cx = HUD_W - 55
        ring_cy = y + 28
        draw_hold_ring(panel, ring_cx, ring_cy,
                       state.hold_streak, LOCK_HOLD_FRAMES, radius=28)

        draw_score_gauge(panel, score_v8,  x0, y,     w=200, h=20, label="v8  Score")
        y += 26
        draw_score_gauge(panel, score_v11, x0, y,     w=200, h=20, label="v11 Score")
        y += 42

        # ── OKS bars (v8)
        cv2.putText(panel, "Joint OKS — YOLOv8n", (x0, y),
                    FONT, FONT_SM, COL_WHITE, 1, cv2.LINE_AA)
        y += 14
        draw_oks_bars(panel, joint_oks_v8, x0 + 80, y,
                      bar_w=HUD_W - x0 - 100, bar_h=9, gap=13)
        y += config.NUM_BODY_JOINTS * 13 + 10

        # ── OKS bars (v11)
        cv2.putText(panel, "Joint OKS — YOLOv11n", (x0, y),
                    FONT, FONT_SM, COL_WHITE, 1, cv2.LINE_AA)
        y += 14
        draw_oks_bars(panel, joint_oks_v11, x0 + 80, y,
                      bar_w=HUD_W - x0 - 100, bar_h=9, gap=13)
        y += config.NUM_BODY_JOINTS * 13 + 10

        # ── Model timing
        _divider(panel, y); y += 12
        cv2.putText(panel, "Model Timing", (x0, y),
                    FONT, FONT_SM, COL_GREY, 1, cv2.LINE_AA)
        y += 16
        _kv(panel, x0, y, "YOLOv8n  inf",   f"{inf_ms_v8:.1f} ms  |  {fps_v8:.1f} FPS")
        y += 15
        _kv(panel, x0, y, "YOLOv11n inf",   f"{inf_ms_v11:.1f} ms  |  {fps_v11:.1f} FPS")
        y += 18

        # ── Legend
        _divider(panel, y); y += 12
        for col, label in [(COL_GREEN, "≥ 0.75 (Good)"),
                           (COL_AMBER, "≥ 0.45 (Fair)"),
                           (COL_RED,   "< 0.45 (Poor)")]:
            cv2.circle(panel, (x0 + 5, y + 4), 5, col, -1)
            cv2.putText(panel, label, (x0 + 14, y + 8),
                        FONT, FONT_SM, COL_WHITE, 1, cv2.LINE_AA)
            y += 14

        # ── Pose-achieved flash overlay
        if state.flash_frames > 0:
            alpha = min(state.flash_frames / 45.0, 1.0)
            overlay = panel.copy()
            cv2.rectangle(overlay, (0, 0), (HUD_W, PANEL_H), (30, 200, 80), -1)
            cv2.addWeighted(overlay, alpha * 0.35, panel,
                            1 - alpha * 0.35, 0, panel)
            cv2.putText(panel, "POSE ACHIEVED!", (x0, PANEL_H // 2),
                        FONT, FONT_LG, COL_WHITE, 2, cv2.LINE_AA)

        # ── Controls footer
        cv2.rectangle(panel, (0, PANEL_H - 24), (HUD_W, PANEL_H),
                      (10, 10, 18), -1)
        cv2.putText(panel, "Q=Quit  R=Reset  S=Skip  P=Pause",
                    (x0, PANEL_H - 8), FONT, 0.30, COL_GREY, 1, cv2.LINE_AA)

        return panel


# ─── Helper drawing functions ─────────────────────────────────────────────────

def _kv(img, x, y, key, val):
    cv2.putText(img, f"{key}:", (x, y), FONT, FONT_SM, COL_GREY, 1, cv2.LINE_AA)
    cv2.putText(img, val, (x + 100, y), FONT, FONT_SM, COL_WHITE, 1, cv2.LINE_AA)


def _divider(img, y):
    cv2.line(img, (8, y), (img.shape[1] - 8, y), (50, 50, 60), 1)


def _wrap_text(img, text, x, y, max_w, font, scale, col, line_height=18):
    words = text.split()
    line  = ""
    for w in words:
        test = (line + " " + w).strip()
        (tw, _), _ = cv2.getTextSize(test, font, scale, 1)
        if tw > max_w and line:
            cv2.putText(img, line, (x, y), font, scale, col, 1, cv2.LINE_AA)
            y   += line_height
            line = w
        else:
            line = test
    if line:
        cv2.putText(img, line, (x, y), font, scale, col, 1, cv2.LINE_AA)


def _status_text(state: SessionState, score: float) -> str:
    if state.completed:
        return "All poses complete! Great job!"
    if state.paused:
        return "PAUSED — press P to resume."
    if state.flash_frames > 0:
        return f"Pose {state.pose_idx} unlocked! Moving to next..."
    if score >= LOCK_SCORE_THRESHOLD:
        left = LOCK_HOLD_FRAMES - state.hold_streak
        return f"Hold it! {left} more frame(s) to unlock."
    diff = LOCK_SCORE_THRESHOLD - score
    return (f"Match the reference pose. "
            f"Need +{diff:.0f} points to lock ({LOCK_SCORE_THRESHOLD:.0f} threshold).")


# ─── Skeleton panel ───────────────────────────────────────────────────────────

def _make_skeleton_panel(
    source_frame: np.ndarray,
    kps_px: np.ndarray,
    joint_oks: np.ndarray,
    label: str,
    skeleton_col: tuple,
    flash: bool = False,
) -> np.ndarray:
    """Resize frame to PANEL_W×PANEL_H, draw skeleton, add label."""
    panel = cv2.resize(source_frame, (PANEL_W, PANEL_H))
    if kps_px is not None:
        draw_skeleton(panel, kps_px, joint_oks, skeleton_col)

    # Label bar
    cv2.rectangle(panel, (0, 0), (PANEL_W, 30), (0, 0, 0), -1)
    cv2.putText(panel, label, (8, 22), FONT, FONT_MD, COL_WHITE, 1, cv2.LINE_AA)

    if flash:
        cv2.rectangle(panel, (0, 0), (PANEL_W, PANEL_H), COL_GREEN, 6)

    return panel


# ─── Webcam setup ─────────────────────────────────────────────────────────────

def open_webcam() -> cv2.VideoCapture:
    cap = cv2.VideoCapture(config.WEBCAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  config.WEBCAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.WEBCAM_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS,          config.WEBCAM_FPS)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open webcam {config.WEBCAM_INDEX}")
    return cap


# ─── Main session loop ────────────────────────────────────────────────────────

def run_session(
    checkpoints: np.ndarray,
    runner: DualModelRunner,
    logger: FrameLogger,
    hud: HUDRenderer,
):
    n_poses = len(checkpoints)
    state   = SessionState(n_poses)
    cap     = open_webcam()

    print(f"[Main] Session started — {n_poses} poses, "
          f"threshold={LOCK_SCORE_THRESHOLD}, hold={LOCK_HOLD_FRAMES} frames")
    print("[Main] Press Q/Esc to quit.")

    # Reference blank frame (dark background for reference skeleton)
    ref_bg = np.full((PANEL_H, PANEL_W, 3), (18, 18, 28), dtype=np.uint8)

    # Null OKS array for reference panel (no comparison needed)
    null_oks = np.zeros(config.NUM_BODY_JOINTS, dtype=np.float32)

    frame_n = 0

    while True:
        if not state.paused:
            ret, frame = cap.read()
            if not ret:
                print("[Main] Webcam read failed — exiting.")
                break

            # ── Run both models
            res_a, res_b = runner.run(frame)

            # ── Extract results
            usr_kps_px_v8  = res_a.get("keypoints")   # (17,3) pixel or None
            usr_kps_px_v11 = res_b.get("keypoints")

            inf_ms_v8  = res_a["inf_ms"]
            inf_ms_v11 = res_b["inf_ms"]
            fps_v8     = res_a["fps"]
            fps_v11    = res_b["fps"]

            # ── Current reference checkpoint (normalised)
            ref_kps_norm = checkpoints[state.pose_idx]  # (17,3)

            # ── Score computation (normalised space)
            score_v8  = 0.0
            score_v11 = 0.0
            joint_oks_v8  = null_oks.copy()
            joint_oks_v11 = null_oks.copy()

            if usr_kps_px_v8 is not None:
                h, w = frame.shape[:2]
                usr_norm_v8 = normalise_keypoints(usr_kps_px_v8, w, h)
                raw_v8, joint_oks_v8 = compute_combined_score(
                    ref_kps_norm, usr_norm_v8)
                score_v8 = state.smoother_v8.update(raw_v8)

            if usr_kps_px_v11 is not None:
                h, w = frame.shape[:2]
                usr_norm_v11 = normalise_keypoints(usr_kps_px_v11, w, h)
                raw_v11, joint_oks_v11 = compute_combined_score(
                    ref_kps_norm, usr_norm_v11)
                score_v11 = state.smoother_v11.update(raw_v11)

            # ── Step-lock logic (primary judge = v8)
            just_unlocked = state.update_streak(score_v8)
            state.tick_flash()

            # ── Log frame
            if frame_n % config.LOG_EVERY_N_FRAMES == 0:
                logger.log(
                    pose_idx   = state.pose_idx,
                    v8  = {"score": score_v8,  "inf_ms": inf_ms_v8,
                           "fps": fps_v8,  "joint_oks": joint_oks_v8},
                    v11 = {"score": score_v11, "inf_ms": inf_ms_v11,
                           "fps": fps_v11, "joint_oks": joint_oks_v11},
                    hold_streak = state.hold_streak,
                    locked      = state.flash_frames > 0,
                )

            # ── Build display panels
            # Reference panel: draw ref skeleton on dark background
            ref_kps_px = denormalise_keypoints(ref_kps_norm, PANEL_W, PANEL_H)
            ref_panel  = _make_skeleton_panel(
                ref_bg.copy(), ref_kps_px, null_oks,
                f"REFERENCE  [{state.pose_idx + 1}/{n_poses}]",
                REF_SKELETON_COL,
            )

            # User panel: draw user skeleton (v8 primary)
            usr_panel = _make_skeleton_panel(
                frame, usr_kps_px_v8, joint_oks_v8,
                f"YOU  score={score_v8:.1f}",
                USER_SKELETON_COL,
                flash = state.flash_frames > 0,
            )

            # HUD panel
            status = _status_text(state, score_v8)
            hud_panel = hud.render(
                state, score_v8, score_v11,
                joint_oks_v8, joint_oks_v11,
                inf_ms_v8, inf_ms_v11,
                fps_v8, fps_v11,
                status,
            )

            # ── Composite canvas
            canvas = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)
            canvas[:, :PANEL_W]              = ref_panel
            canvas[:, PANEL_W:PANEL_W*2]     = usr_panel
            canvas[:, PANEL_W*2:]            = hud_panel

            cv2.imshow("Dance Coach AI", canvas)

        # ── Keyboard
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):   # Q or Esc
            break
        elif key == ord("r"):
            state.reset_pose()
        elif key == ord("s"):       # skip (debug)
            state.pose_idx = min(state.pose_idx + 1, n_poses - 1)
            state.reset_pose()
        elif key == ord("p"):
            state.paused = not state.paused

        frame_n += 1

        if state.completed and state.flash_frames == 0:
            print("[Main] All poses completed! Session ending in 3 s ...")
            cv2.waitKey(3000)
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[Main] Session ended.")


# ─── Argument parsing ─────────────────────────────────────────────────────────

def _parse_args():
    p = argparse.ArgumentParser(description="Dance Coach AI — main entry point")
    p.add_argument("--video",       help="Reference dance video path")
    p.add_argument("--checkpoints", help="Pre-extracted checkpoints .npy path")
    p.add_argument("--tensorrt",    action="store_true",
                   help="Load TensorRT FP16 engines (Jetson)")
    p.add_argument("--export-trt",  action="store_true",
                   help="Export TRT engines then exit")
    p.add_argument("--report-only", action="store_true",
                   help="Regenerate report from existing CSV (no webcam)")
    p.add_argument("--webcam",      type=int, default=config.WEBCAM_INDEX,
                   help="Webcam device index (default 0)")
    return p.parse_args()


# ─── Entry point ──────────────────────────────────────────────────────────────

def main():
    args = _parse_args()
    config.WEBCAM_INDEX = args.webcam

    # ── Report-only mode
    if args.report_only:
        from model_comparison import generate_report_from_csv
        generate_report_from_csv()
        return

    # ── TensorRT export mode
    if args.export_trt:
        from inference import export_tensorrt
        export_tensorrt(config.MODEL_A)
        export_tensorrt(config.MODEL_B)
        return

    # ── Load / extract checkpoints
    if args.checkpoints:
        checkpoints = load_checkpoints(args.checkpoints)
    elif args.video:
        print(f"[Main] Extracting checkpoints from: {args.video}")
        checkpoints = extract_checkpoints(args.video)
    else:
        # Try default location
        try:
            checkpoints = load_checkpoints()
        except FileNotFoundError:
            print("[Main] ERROR: Provide --video or --checkpoints argument.")
            sys.exit(1)

    # ── Load models
    runner = DualModelRunner(use_trt=args.tensorrt)

    # ── Logger & HUD
    logger = FrameLogger()
    hud    = HUDRenderer()

    # ── Run session
    try:
        run_session(checkpoints, runner, logger, hud)
    finally:
        logger.close()
        print("[Main] Generating post-session report ...")
        try:
            logger.generate_report()
        except Exception as e:
            print(f"[Main] Report generation failed: {e}")


if __name__ == "__main__":
    main()
