"""
logger.py — Per-frame CSV logging and post-session report generation.
"""

import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

import config


class FrameLogger:
    """
    Writes one CSV row per logged frame containing:
        timestamp, frame_idx, pose_idx,
        v8_score, v8_inf_ms, v8_fps, v8_oks_joints (12 cols),
        v11_score, v11_inf_ms, v11_fps, v11_oks_joints (12 cols),
        hold_streak, locked
    """

    HEADER = (
        ["timestamp", "frame_idx", "pose_idx",
         "v8_score", "v8_inf_ms", "v8_fps"]
        + [f"v8_oks_{j}" for j in config.BODY_JOINT_NAMES]
        + ["v11_score", "v11_inf_ms", "v11_fps"]
        + [f"v11_oks_{j}" for j in config.BODY_JOINT_NAMES]
        + ["hold_streak", "locked"]
    )

    def __init__(self, path: Path = config.CSV_LOG_PATH):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.path, "w", newline="")
        self._writer = csv.writer(self._file)
        self._writer.writerow(self.HEADER)
        self._frame_idx = 0
        self._rows: List[dict] = []

    def log(
        self,
        pose_idx: int,
        v8: dict,
        v11: dict,
        hold_streak: int,
        locked: bool,
    ) -> None:
        """
        v8 / v11 dicts expected keys:
            score (float 0-100), inf_ms (float), fps (float),
            joint_oks (np.ndarray len 12)
        """
        ts = time.time()
        v8_oks  = v8.get("joint_oks",  np.zeros(config.NUM_BODY_JOINTS))
        v11_oks = v11.get("joint_oks", np.zeros(config.NUM_BODY_JOINTS))

        row = (
            [f"{ts:.4f}", self._frame_idx, pose_idx,
             f"{v8.get('score',0):.2f}",
             f"{v8.get('inf_ms',0):.2f}",
             f"{v8.get('fps',0):.1f}"]
            + [f"{x:.4f}" for x in v8_oks]
            + [f"{v11.get('score',0):.2f}",
               f"{v11.get('inf_ms',0):.2f}",
               f"{v11.get('fps',0):.1f}"]
            + [f"{x:.4f}" for x in v11_oks]
            + [hold_streak, int(locked)]
        )
        self._writer.writerow(row)
        self._rows.append({
            "ts": ts, "frame": self._frame_idx, "pose": pose_idx,
            "v8_score": v8.get("score", 0), "v8_inf_ms": v8.get("inf_ms", 0),
            "v8_fps": v8.get("fps", 0),
            "v11_score": v11.get("score", 0), "v11_inf_ms": v11.get("inf_ms", 0),
            "v11_fps": v11.get("fps", 0),
        })
        self._frame_idx += 1

    def close(self):
        self._file.flush()
        self._file.close()

    # ── Post-session summary ──────────────────────────────────────────────────
    def generate_report(self) -> dict:
        """Build comparison_report.json and the 4-panel matplotlib chart."""
        if not self._rows:
            return {}

        v8_scores   = [r["v8_score"]   for r in self._rows]
        v11_scores  = [r["v11_score"]  for r in self._rows]
        v8_inf      = [r["v8_inf_ms"]  for r in self._rows]
        v11_inf     = [r["v11_inf_ms"] for r in self._rows]
        v8_fps      = [r["v8_fps"]     for r in self._rows]
        v11_fps     = [r["v11_fps"]    for r in self._rows]

        report = {
            "session_frames": len(self._rows),
            "YOLOv8n-Pose": {
                "mean_score"  : float(np.mean(v8_scores)),
                "std_score"   : float(np.std(v8_scores)),
                "mean_inf_ms" : float(np.mean(v8_inf)),
                "mean_fps"    : float(np.mean(v8_fps)),
                "model_params_M": config.MODEL_A["params_M"],
                "model_gflops"  : config.MODEL_A["gflops"],
                "coco_ap"       : config.MODEL_A["coco_ap"],
            },
            "YOLOv11n-Pose": {
                "mean_score"  : float(np.mean(v11_scores)),
                "std_score"   : float(np.std(v11_scores)),
                "mean_inf_ms" : float(np.mean(v11_inf)),
                "mean_fps"    : float(np.mean(v11_fps)),
                "model_params_M": config.MODEL_B["params_M"],
                "model_gflops"  : config.MODEL_B["gflops"],
                "coco_ap"       : config.MODEL_B["coco_ap"],
            },
        }

        config.REPORT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(config.REPORT_JSON_PATH, "w") as f:
            json.dump(report, f, indent=2)
        print(f"[Logger] Report saved → {config.REPORT_JSON_PATH}")

        self._plot_chart(v8_scores, v11_scores, v8_inf, v11_inf)
        return report

    # ── 4-panel chart ─────────────────────────────────────────────────────────
    def _plot_chart(
        self,
        v8_scores, v11_scores,
        v8_inf, v11_inf,
    ):
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("[Logger] matplotlib not available — skipping chart.")
            return

        fig, axes = plt.subplots(2, 2, figsize=(14, 8))
        fig.patch.set_facecolor("#0e0e14")
        for ax in axes.flat:
            ax.set_facecolor("#1a1a24")
            ax.tick_params(colors="#aaaaaa")
            ax.xaxis.label.set_color("#aaaaaa")
            ax.yaxis.label.set_color("#aaaaaa")
            ax.title.set_color("#eeeeee")
            for spine in ax.spines.values():
                spine.set_edgecolor("#333344")

        frames = range(len(v8_scores))

        # Panel 1 — Score timeline
        ax = axes[0, 0]
        ax.plot(frames, v8_scores,  color="#32d4a0", lw=1.2, label="YOLOv8n")
        ax.plot(frames, v11_scores, color="#ff7b54", lw=1.2, label="YOLOv11n")
        ax.axhline(config.LOCK_SCORE_THRESHOLD, color="#ffdd57",
                   lw=0.8, ls="--", label=f"Lock threshold ({config.LOCK_SCORE_THRESHOLD})")
        ax.set_title("Match Score Timeline")
        ax.set_xlabel("Frame")
        ax.set_ylabel("Score (0–100)")
        ax.legend(facecolor="#252535", labelcolor="#cccccc", fontsize=8)
        ax.set_ylim(0, 105)

        # Panel 2 — Inference time timeline
        ax = axes[0, 1]
        ax.plot(frames, v8_inf,  color="#32d4a0", lw=1.2, label="YOLOv8n")
        ax.plot(frames, v11_inf, color="#ff7b54", lw=1.2, label="YOLOv11n")
        ax.set_title("Inference Time Timeline")
        ax.set_xlabel("Frame")
        ax.set_ylabel("Time (ms)")
        ax.legend(facecolor="#252535", labelcolor="#cccccc", fontsize=8)

        # Panel 3 — Score distribution histogram
        ax = axes[1, 0]
        ax.hist(v8_scores,  bins=30, color="#32d4a0", alpha=0.7,
                label="YOLOv8n", edgecolor="#12a480")
        ax.hist(v11_scores, bins=30, color="#ff7b54", alpha=0.7,
                label="YOLOv11n", edgecolor="#cc5533")
        ax.set_title("Score Distribution")
        ax.set_xlabel("Score")
        ax.set_ylabel("Frames")
        ax.legend(facecolor="#252535", labelcolor="#cccccc", fontsize=8)

        # Panel 4 — Summary bar chart
        ax = axes[1, 1]
        categories = ["Mean Score", "Mean FPS", "Mean Inf (ms)"]
        v8_vals  = [
            float(np.mean(v8_scores)),
            float(np.mean([r["v8_fps"]  for r in self._rows])),
            float(np.mean(v8_inf)),
        ]
        v11_vals = [
            float(np.mean(v11_scores)),
            float(np.mean([r["v11_fps"] for r in self._rows])),
            float(np.mean(v11_inf)),
        ]
        x = np.arange(len(categories))
        w = 0.35
        ax.bar(x - w/2, v8_vals,  w, color="#32d4a0", label="YOLOv8n")
        ax.bar(x + w/2, v11_vals, w, color="#ff7b54", label="YOLOv11n")
        ax.set_xticks(x)
        ax.set_xticklabels(categories, fontsize=8)
        ax.set_title("Summary Comparison")
        ax.legend(facecolor="#252535", labelcolor="#cccccc", fontsize=8)

        plt.suptitle("Dance Coach AI — Model Comparison Report",
                     color="#ffffff", fontsize=14, y=1.01)
        plt.tight_layout()
        plt.savefig(config.REPORT_CHART_PATH, dpi=150,
                    bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close()
        print(f"[Logger] Chart saved → {config.REPORT_CHART_PATH}")
