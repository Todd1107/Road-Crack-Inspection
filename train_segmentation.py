"""Fine-tune the published segmentation weights on a user-supplied outdoor dataset."""

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="User's single-class segmentation YAML")
    parser.add_argument("--epochs", default=40, type=int)
    parser.add_argument("--batch", default=8, type=int)
    parser.add_argument("--imgsz", default=640, type=int)
    parser.add_argument("--weights", type=Path, default=ROOT / "models/primary-seg.pt")
    args = parser.parse_args()
    if not args.data.is_file() or not args.weights.is_file():
        parser.error("An existing dataset YAML and checkpoint are required.")
    if args.epochs < 1 or args.batch < 1 or args.imgsz < 32:
        parser.error("Use positive epoch and batch counts and an image size of at least 32.")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for fine-tuning.")
    YOLO(args.weights).train(data=str(args.data.resolve()), epochs=args.epochs, batch=args.batch,
                            imgsz=args.imgsz, project=str(ROOT/"workflow_results/training"),
                            device=0, seed=20, task="segment")


if __name__ == "__main__":
    main()
