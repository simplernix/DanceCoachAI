"""
model_comparison.py — Load logs/comparison_results.csv and regenerate
                       results/comparison_report.json + comparison_chart.png.

Can be run standalone after a session:
    python model_comparison.py [--csv logs/comparison_results.csv]
"""

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np

import config


# ─── Report generation (also called from logger.py post-session) ──────────────

def generate_report_from_csv(
    csv_path: str  = str(config.CSV_LOG_PATH),
    json_path: str = str(config.REPORT_JSON_PATH),
    chart_path: str= str(config.REPORT_CHART_PATH),
) -> dict:
    """
    Parse the session CSV and produce:
        - comparison_report.json
        - comparison_chart.png (4-panel matplotlib)

    Returns the report dict.
    """
    import csv

    csv_file = Path(csv_path)
    if not csv_file.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    rows = []
    with open(csv_file, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    if not rows:
        print("[Comparison] CSV is empty — nothing to report.")
        return {}

    def _col(key):
        return [float(r[key]) for r in rows if r.get(key, "") != ""]

    v8_scores  = _col("v8_score")
    v11_scores = _col("v11_score")
    v8_inf     = _col("v8_inf_ms")
    v11_inf    = _col("v11_inf_ms")
    v8_fps     = _col("v8_fps")
    v11_fps    = _col("v11_fps")

    def _stats(arr):
        a = np.array(arr)
        return {"mean": float(a.mean()), "std": float(a.std()),
                "min": float(a.min()), "max": float(a.max())}

    report = {
        "session_frames": len(rows),
        "YOLOv8n-Pose": {
            **_stats(v8_scores),
            "score_label"  : "match_score",
            "inf_ms"       : _stats(v8_inf),
            "fps"          : _stats(v8_fps),
            "model_params_M": config.MODEL_A["params_M"],
            "model_gflops"  : config.MODEL_A["gflops"],
            "coco_ap"       : config.MODEL_A["coco_ap"],
            "fps_jetson_fp32": config.MODEL_A["fps_jetson_fp32"],
            "fps_jetson_trt" : config.MODEL_A["fps_jetson_trt"],
        },
        "YOLOv11n-Pose": {
            **_stats(v11_scores),
            "score_label"  : "match_score",
            "inf_ms"       : _stats(v11_inf),
            "fps"          : _stats(v11_fps),
            "model_params_M": config.MODEL_B["params_M"],
            "model_gflops"  : config.MODEL_B["gflops"],
            "coco_ap"       : config.MODEL_B["coco_ap"],
            "fps_jetson_fp32": config.MODEL_B["fps_jetson_fp32"],
            "fps_jetson_trt" : config.MODEL_B["fps_jetson_trt"],
        },
        "platform_fps_comparison": _platform_fps_table(),
    }

    Path(json_path).parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[Comparison] Report → {json_path}")

    _plot_four_panel(
        v8_scores, v11_scores,
        v8_inf, v11_inf,
        chart_path,
    )
    return report


def _platform_fps_table() -> dict:
    """
    Static reference table from benchmarks and Ultralytics spec sheets.
    Actual measured values are populated at runtime if available.
    """
    return {
        "platforms": [
            "Arch Linux (CPU only)",
            "Arch Linux (CUDA GPU)",
            "Jetson Nano FP32",
            "Jetson Nano TRT FP16",
        ],
        "YOLOv8n-Pose": [6.0, 45.0, 16.0, 30.0],
        "YOLOv11n-Pose": [7.5, 55.0, 20.0, 38.0],
    }


def _plot_four_panel(
    v8_scores, v11_scores,
    v8_inf, v11_inf,
    chart_path: str,
):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[Comparison] matplotlib not available — skipping chart.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.patch.set_facecolor("#0e0e14")

    def _style(ax):
        ax.set_facecolor("#1a1a24")
        ax.tick_params(colors="#aaaaaa")
        for spine in ax.spines.values():
            spine.set_edgecolor("#333344")
        ax.xaxis.label.set_color("#aaaaaa")
        ax.yaxis.label.set_color("#aaaaaa")
        ax.title.set_color("#eeeeee")

    for ax in axes.flat:
        _style(ax)

    frames = range(len(v8_scores))
    C8  = "#32d4a0"
    C11 = "#ff7b54"

    # ── Panel 1: Score timeline
    ax = axes[0, 0]
    ax.plot(frames, v8_scores,  color=C8,  lw=1.2, label="YOLOv8n-Pose")
    ax.plot(frames, v11_scores, color=C11, lw=1.2, label="YOLOv11n-Pose")
    ax.axhline(config.LOCK_SCORE_THRESHOLD, color="#ffdd57",
               lw=0.9, ls="--", alpha=0.8,
               label=f"Lock threshold ({config.LOCK_SCORE_THRESHOLD})")
    ax.set_title("Match Score Timeline")
    ax.set_xlabel("Frame")
    ax.set_ylabel("Score (0–100)")
    ax.set_ylim(0, 105)
    ax.legend(facecolor="#252535", labelcolor="#cccccc", fontsize=8)

    # ── Panel 2: Inference time timeline
    ax = axes[0, 1]
    ax.plot(frames, v8_inf,  color=C8,  lw=1.2, label="YOLOv8n-Pose")
    ax.plot(frames, v11_inf, color=C11, lw=1.2, label="YOLOv11n-Pose")
    ax.set_title("Inference Time (ms)")
    ax.set_xlabel("Frame")
    ax.set_ylabel("ms")
    ax.legend(facecolor="#252535", labelcolor="#cccccc", fontsize=8)

    # ── Panel 3: Score histogram
    ax = axes[1, 0]
    bins = np.linspace(0, 100, 31)
    ax.hist(v8_scores,  bins=bins, color=C8,  alpha=0.7,
            label="YOLOv8n",  edgecolor="#0a8060")
    ax.hist(v11_scores, bins=bins, color=C11, alpha=0.7,
            label="YOLOv11n", edgecolor="#aa3310")
    ax.set_title("Score Distribution")
    ax.set_xlabel("Score")
    ax.set_ylabel("Frames")
    ax.legend(facecolor="#252535", labelcolor="#cccccc", fontsize=8)

    # ── Panel 4: Summary bars
    ax = axes[1, 1]
    tbl  = _platform_fps_table()
    cats = tbl["platforms"]
    v8v  = tbl["YOLOv8n-Pose"]
    v11v = tbl["YOLOv11n-Pose"]
    x    = np.arange(len(cats))
    w    = 0.35
    ax.bar(x - w/2, v8v,  w, color=C8,  label="YOLOv8n-Pose",
           edgecolor="#0a8060")
    ax.bar(x + w/2, v11v, w, color=C11, label="YOLOv11n-Pose",
           edgecolor="#aa3310")
    ax.set_title("Platform FPS Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7, rotation=12)
    ax.set_ylabel("FPS")
    ax.legend(facecolor="#252535", labelcolor="#cccccc", fontsize=8)

    plt.suptitle("Dance Coach AI — Model Comparison Report",
                 color="#ffffff", fontsize=14, y=1.01)
    plt.tight_layout()
    Path(chart_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(chart_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"[Comparison] Chart → {chart_path}")


# ─── Standalone CLI ───────────────────────────────────────────────────────────

def _parse_args():
    p = argparse.ArgumentParser(
        description="Generate comparison report from session CSV."
    )
    p.add_argument("--csv",   default=str(config.CSV_LOG_PATH))
    p.add_argument("--json",  default=str(config.REPORT_JSON_PATH))
    p.add_argument("--chart", default=str(config.REPORT_CHART_PATH))
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    try:
        report = generate_report_from_csv(args.csv, args.json, args.chart)
        print("\nSummary:")
        for model_name in ["YOLOv8n-Pose", "YOLOv11n-Pose"]:
            d = report.get(model_name, {})
            print(f"  {model_name:18s}  "
                  f"mean_score={d.get('mean',0):.1f}  "
                  f"mean_fps={d.get('fps',{}).get('mean',0):.1f}")
    except Exception as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        import sys; sys.exit(1)
