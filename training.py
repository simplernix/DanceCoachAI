"""
training.py — Fine-tuning / training utilities for COCO pose data.

This module provides:
1. A full training script wrapper around Ultralytics .train() for both models.
2. A standalone function to generate COCO training graphs from results CSVs
   produced by Ultralytics (typically saved in runs/pose/trainN/).
3. Platform benchmark runner that measures real FPS across devices.

Usage
-----
Fine-tune (requires COCO dataset prepared):
    python training.py --mode train --model v8 --epochs 50 --data coco-pose.yaml

Generate training graphs from existing results:
    python training.py --mode graphs --results-dir runs/pose/train1/

Benchmark inference across devices:
    python training.py --mode benchmark
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

import config

# ─── Training ─────────────────────────────────────────────────────────────────

def train_model(
    model_key: str = "v8",
    data_yaml: str = "coco-pose.yaml",
    epochs: int    = 100,
    imgsz: int     = config.IMG_SIZE,
    batch: int     = 8,
    device: str    = "cuda",
    project: str   = "runs/pose",
    name: str      = "train",
):
    """
    Fine-tune a YOLO pose model on a COCO-format dataset.

    Parameters
    ----------
    model_key  : "v8" or "v11"
    data_yaml  : path to COCO-format dataset YAML
    epochs     : training epochs
    imgsz      : input image resolution
    batch      : batch size (reduce to 4 on Jetson)
    device     : "cuda" / "cpu" / "0"
    """
    from ultralytics import YOLO

    cfg = config.MODEL_A if model_key == "v8" else config.MODEL_B
    weights = cfg["weights"]
    print(f"[Training] Fine-tuning {cfg['name']} on {data_yaml} ...")
    print(f"  Epochs={epochs}  imgsz={imgsz}  batch={batch}  device={device}")

    model = YOLO(weights)
    results = model.train(
        data    = data_yaml,
        epochs  = epochs,
        imgsz   = imgsz,
        batch   = batch,
        device  = device,
        project = project,
        name    = name,
        verbose = True,
        amp     = True,        # FP16 mixed precision
        save    = True,
        plots   = True,
        val     = True,
        patience= 20,
    )
    print(f"[Training] Finished. Best weights: {results.save_dir}/weights/best.pt")
    return results


# ─── Training graph generation ────────────────────────────────────────────────

def generate_training_graphs(results_dir: str, out_dir: Optional[str] = None):
    """
    Parse Ultralytics results.csv and produce publication-quality training plots:
        - train/val box loss
        - train/val pose loss
        - mAP50 and mAP50-95 curves
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import pandas as pd
    except ImportError as e:
        print(f"[Training] Cannot generate graphs: {e}")
        return

    results_csv = Path(results_dir) / "results.csv"
    if not results_csv.exists():
        print(f"[Training] results.csv not found at {results_dir}")
        return

    df  = pd.read_csv(results_csv)
    df.columns = df.columns.str.strip()

    out = Path(out_dir or results_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Dark theme
    plt.style.use("dark_background")

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.patch.set_facecolor("#0e0e14")
    epochs = df.index + 1

    colour_train = "#32d4a0"
    colour_val   = "#ff7b54"

    def _plot(ax, train_col, val_col, title, ylabel):
        if train_col in df.columns:
            ax.plot(epochs, df[train_col], color=colour_train,
                    lw=1.5, label="Train")
        if val_col in df.columns:
            ax.plot(epochs, df[val_col], color=colour_val,
                    lw=1.5, label="Val")
        ax.set_title(title, color="#eeeeee")
        ax.set_xlabel("Epoch", color="#aaaaaa")
        ax.set_ylabel(ylabel, color="#aaaaaa")
        ax.legend(facecolor="#252535", labelcolor="#cccccc", fontsize=8)
        ax.set_facecolor("#1a1a24")
        for spine in ax.spines.values():
            spine.set_edgecolor("#333344")

    # Possible column names Ultralytics uses (strip spaces)
    _plot(axes[0, 0],
          "train/box_loss", "val/box_loss",
          "Bounding Box Loss", "Loss")
    _plot(axes[0, 1],
          "train/pose_loss", "val/pose_loss",
          "Pose Keypoint Loss", "Loss")
    _plot(axes[1, 0],
          "metrics/mAP50(B)", "metrics/mAP50(B)",
          "mAP50 (Box)", "mAP")
    _plot(axes[1, 1],
          "metrics/mAP50-95(B)", "metrics/mAP50-95(B)",
          "mAP50-95 (Box)", "mAP")

    plt.suptitle("COCO Pose Training Curves", color="#ffffff", fontsize=14)
    plt.tight_layout()
    save_path = out / "training_curves.png"
    plt.savefig(str(save_path), dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"[Training] Saved training curves → {save_path}")


# ─── Platform benchmark ───────────────────────────────────────────────────────

def run_benchmark(n_frames: int = 100) -> dict:
    """
    Measure real inference FPS for both models on the current hardware.
    Creates a dummy black frame of WEBCAM resolution.
    """
    import torch
    from inference import load_model, run_inference

    dummy = np.zeros(
        (config.WEBCAM_HEIGHT, config.WEBCAM_WIDTH, 3), dtype=np.uint8
    )

    results = {}
    for cfg in [config.MODEL_A, config.MODEL_B]:
        print(f"\n[Benchmark] {cfg['name']} — {n_frames} frames ...")
        model = load_model(cfg, use_trt=False)

        # Warmup
        for _ in range(5):
            run_inference(model, dummy, cfg)

        times = []
        for i in range(n_frames):
            r = run_inference(model, dummy, cfg)
            times.append(r["inf_ms"])
            if (i + 1) % 20 == 0:
                print(f"  [{i+1}/{n_frames}] "
                      f"avg={np.mean(times[-20:]):.1f} ms")

        mean_ms = float(np.mean(times))
        std_ms  = float(np.std(times))
        mean_fps = 1000.0 / max(mean_ms, 1e-6)

        device = "GPU" if torch.cuda.is_available() else "CPU"
        print(f"  {cfg['name']}: {mean_ms:.1f} ± {std_ms:.1f} ms "
              f"→ {mean_fps:.1f} FPS  [{device}]")

        results[cfg["name"]] = {
            "mean_ms" : mean_ms,
            "std_ms"  : std_ms,
            "mean_fps": mean_fps,
            "device"  : device,
        }

    return results


# ─── CLI ──────────────────────────────────────────────────────────────────────

def _parse_args():
    p = argparse.ArgumentParser(description="Dance Coach AI — Training utilities")
    p.add_argument("--mode", choices=["train", "graphs", "benchmark"],
                   required=True)
    p.add_argument("--model",   choices=["v8", "v11"], default="v8")
    p.add_argument("--epochs",  type=int,  default=100)
    p.add_argument("--batch",   type=int,  default=8)
    p.add_argument("--data",    default="coco-pose.yaml")
    p.add_argument("--device",  default="cuda")
    p.add_argument("--results-dir", default="runs/pose/train1")
    p.add_argument("--n-frames", type=int, default=100,
                   help="Benchmark frames (default 100)")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    if args.mode == "train":
        train_model(
            model_key = args.model,
            data_yaml = args.data,
            epochs    = args.epochs,
            batch     = args.batch,
            device    = args.device,
        )
    elif args.mode == "graphs":
        generate_training_graphs(args.results_dir)
    elif args.mode == "benchmark":
        run_benchmark(n_frames=args.n_frames)
