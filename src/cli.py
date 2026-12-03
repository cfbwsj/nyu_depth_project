"""Validated command interfaces; behavior lives in engine/model/data modules."""

import argparse
import math
from pathlib import Path
import torch
from . import engine

ROOT = Path(__file__).resolve().parents[1]


def main(command):
    parser = argparse.ArgumentParser(description=f"Pretrained indoor metric depth: {command}")
    parser.add_argument("--model-dir", default=str(ROOT / "checkpoints/dav2-indoor-large"))
    parser.add_argument("--checkpoint", help="Optional best.pt/last.pt from a v2 fine-tune")
    parser.add_argument(
        "--input-size",
        type=int,
        default=518,
        help="Pretrained processor short-side target, multiple of 14",
    )
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument(
        "--precision",
        choices=["auto", "none", "bf16", "fp16"],
        default="auto" if command in ("train", "benchmark") else "none",
    )
    parser.add_argument(
        "--out", required=True, help="New output directory; nonempty directories are rejected"
    )
    if command != "predict":
        parser.add_argument("--data", default=str(ROOT / "data/raw_nyu/nyu-depth-png"))
    if command in ("train", "evaluate"):
        parser.add_argument("--batch-size", type=int, default=2)
        parser.add_argument("--workers", type=int, default=2)
    if command == "train":
        parser.add_argument("--epochs", type=int, default=20)
        parser.add_argument("--train-mode", choices=["head", "full"], default="head")
        parser.add_argument("--head-lr", type=float, default=1e-5)
        parser.add_argument("--backbone-lr", type=float, default=1e-6)
        parser.add_argument("--weight-decay", type=float, default=1e-4)
        parser.add_argument("--accumulation", type=int, default=4)
        parser.add_argument("--patience", type=int, default=5)
        parser.add_argument("--min-delta", type=float, default=1e-4)
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument(
            "--resume", help="last.pt from the same --out; --epochs is total target"
        )
    elif command == "evaluate":
        parser.add_argument(
            "--split",
            choices=["val", "test"],
            default="val",
            help="Use val for decisions; test only for the selected final model",
        )
        parser.add_argument("--max-samples", type=int, default=6)
    elif command == "predict":
        parser.add_argument("--image", required=True)
    elif command == "benchmark":
        parser.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4])
        parser.add_argument("--steps", type=int, default=5)
        parser.add_argument(
            "--train-step",
            action="store_true",
            help="Verify one optimizer update in RAM, never save modified weights",
        )
        parser.add_argument("--train-mode", choices=["head", "full"], default="head")
    args = parser.parse_args()
    for key in ("head_lr", "backbone_lr", "weight_decay", "min_delta"):
        if hasattr(args, key) and not math.isfinite(getattr(args, key)):
            parser.error(f"{key} must be finite")
    for key in ("epochs", "batch_size", "accumulation", "patience", "steps", "input_size"):
        if hasattr(args, key) and getattr(args, key) < 1:
            parser.error(f"{key} must be positive")
    for key in ("workers", "max_samples", "weight_decay", "min_delta"):
        if hasattr(args, key) and getattr(args, key) < 0:
            parser.error(f"{key} must be nonnegative")
    for key in ("head_lr", "backbone_lr"):
        if hasattr(args, key) and getattr(args, key) <= 0:
            parser.error(f"{key} must be positive")
    if hasattr(args, "batches") and any(n < 1 for n in args.batches):
        parser.error("batches must be positive")
    if hasattr(args, "data"):
        args.data = str(Path(args.data).expanduser().resolve())
    torch.set_num_threads(4)
    getattr(engine, command)(args)
