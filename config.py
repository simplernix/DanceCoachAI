"""
config.py — Central configuration for Dance Coach AI
All tuneable hyperparameters, paths, and hardware flags live here.
"""

from pathlib import Path

# ─── Project Paths ────────────────────────────────────────────────────────────
ROOT          = Path(__file__).parent
LOG_DIR       = ROOT / "logs"
RESULT_DIR    = ROOT / "results"
MODEL_DIR     = ROOT / "models"
CHECKPOINT_DIR= ROOT / "checkpoints"

LOG_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

CSV_LOG_PATH      = LOG_DIR / "comparison_results.csv"
REPORT_JSON_PATH  = RESULT_DIR / "comparison_report.json"
REPORT_CHART_PATH = RESULT_DIR / "comparison_chart.png"

# ─── Model Configuration ──────────────────────────────────────────────────────
MODEL_A = {
    "name"      : "YOLOv8n-Pose",
    "key"       : "v8",
    "weights"   : str(MODEL_DIR / "yolov8n-pose.pt"),
    "trt_weights": str(MODEL_DIR / "yolov8n-pose-fp16.engine"),
    "params_M"  : 3.3,
    "gflops"    : 9.2,
    "coco_ap"   : 50.4,
    "fps_jetson_fp32" : 16,
    "fps_jetson_trt"  : 30,
}

MODEL_B = {
    "name"      : "YOLOv11n-Pose",
    "key"       : "v11",
    "weights"   : str(MODEL_DIR / "yolo11n-pose.pt"),
    "trt_weights": str(MODEL_DIR / "yolo11n-pose-fp16.engine"),
    "params_M"  : 2.9,
    "gflops"    : 7.6,
    "coco_ap"   : 51.9,
    "fps_jetson_fp32" : 20,
    "fps_jetson_trt"  : 38,
}

# ─── Inference Hardware ───────────────────────────────────────────────────────
# Options: "cuda", "cpu", "tensorrt"
DEVICE = "cuda"          # overridden at runtime if CUDA not available
USE_TENSORRT = False     # set True on Jetson after exporting engines
IMG_SIZE = 640           # YOLO input resolution

# ─── Camera ───────────────────────────────────────────────────────────────────
WEBCAM_INDEX  = 0
WEBCAM_WIDTH  = 1280
WEBCAM_HEIGHT = 720
WEBCAM_FPS    = 30

# ─── Pose Keypoints (COCO 17-point, we use 12 body joints, skip face) ────────
# COCO indices: 0=nose,1=l_eye,2=r_eye,3=l_ear,4=r_ear,
#               5=l_shoulder,6=r_shoulder,7=l_elbow,8=r_elbow,
#               9=l_wrist,10=r_wrist,11=l_hip,12=r_hip,
#               13=l_knee,14=r_knee,15=l_ankle,16=r_ankle
BODY_JOINT_INDICES = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
BODY_JOINT_NAMES   = [
    "L Shoulder","R Shoulder",
    "L Elbow",   "R Elbow",
    "L Wrist",   "R Wrist",
    "L Hip",     "R Hip",
    "L Knee",    "R Knee",
    "L Ankle",   "R Ankle",
]
NUM_KEYPOINTS = 17   # total COCO keypoints per person
NUM_BODY_JOINTS = len(BODY_JOINT_INDICES)  # 12 displayed joints

# Skeleton connectivity (pairs of COCO indices)
SKELETON_PAIRS = [
    (5, 6),   # shoulder bar
    (5, 7),   # l upper arm
    (7, 9),   # l lower arm
    (6, 8),   # r upper arm
    (8, 10),  # r lower arm
    (5, 11),  # l torso
    (6, 12),  # r torso
    (11, 12), # hip bar
    (11, 13), # l upper leg
    (13, 15), # l lower leg
    (12, 14), # r upper leg
    (14, 16), # r lower leg
]

# ─── OKS Sigmas (COCO standard, per keypoint) ────────────────────────────────
import numpy as np
OKS_SIGMAS = np.array([
    .026, .025, .025, .035, .035,   # nose, eyes, ears
    .079, .079,                      # shoulders
    .072, .072,                      # elbows
    .062, .062,                      # wrists
    .107, .107,                      # hips
    .087, .087,                      # knees
    .089, .089,                      # ankles
])

# ─── Scoring ──────────────────────────────────────────────────────────────────
SCORE_OKS_WEIGHT   = 0.6   # weight of OKS component
SCORE_ANGLE_WEIGHT = 0.4   # weight of angle cosine similarity
SMOOTHING_WINDOW   = 6     # rolling average frames

# Step-lock thresholds
LOCK_SCORE_THRESHOLD  = 75.0   # minimum score to count as "held"
LOCK_HOLD_FRAMES      = 10     # consecutive frames needed

# ─── Display ──────────────────────────────────────────────────────────────────
DISPLAY_WIDTH  = 1920
DISPLAY_HEIGHT = 720
PANEL_WIDTH    = 640   # each skeleton panel

# Colour palette (BGR for OpenCV)
COL_GREEN  = (50, 220, 80)
COL_AMBER  = (30, 165, 255)
COL_RED    = (50, 50, 230)
COL_WHITE  = (240, 240, 240)
COL_GREY   = (120, 120, 120)
COL_CYAN   = (220, 220, 50)
COL_PURPLE = (220, 80, 220)
COL_BG     = (18, 18, 24)
COL_GOLD   = (30, 200, 220)
COL_BLUE   = (220, 140, 50)

OKS_GREEN_THRESH = 0.75
OKS_AMBER_THRESH = 0.45

# Reference skeleton colour
REF_SKELETON_COL = (200, 100, 50)   # steel blue-ish
USER_SKELETON_COL= (50, 210, 80)    # green

# ─── Logging ──────────────────────────────────────────────────────────────────
LOG_EVERY_N_FRAMES = 1   # log every frame (set higher to reduce I/O)

# ─── Limb angle pairs for cosine similarity ───────────────────────────────────
# Each tuple: (proximal_idx, distal_idx) in COCO keypoint space
LIMB_PAIRS = [
    (5,  7),   # l upper arm
    (7,  9),   # l forearm
    (6,  8),   # r upper arm
    (8,  10),  # r forearm
    (11, 13),  # l thigh
    (13, 15),  # l shin
    (12, 14),  # r thigh
    (14, 16),  # r shin
    (5,  11),  # l torso side
    (6,  12),  # r torso side
]
