"""Export a trusted YOLO segmentation checkpoint with inference metadata only."""

import argparse
from copy import deepcopy
from pathlib import Path

import torch
from ultralytics.nn.tasks import SegmentationModel


def export(source, output):
    if output.exists():
        raise FileExistsError(output)
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    original = checkpoint.get("ema") or checkpoint["model"]
    if not isinstance(original, SegmentationModel):
        raise ValueError("Expected an Ultralytics segmentation model.")
    config = deepcopy(original.yaml)
    config.pop("yaml_file", None)
    public_model = SegmentationModel(config, nc=original.nc, verbose=False)
    dtype = next(original.parameters()).dtype
    public_model.to(dtype=dtype)
    state = original.state_dict()
    public_model.load_state_dict(state, strict=True)
    public_model.names = {0: "crack"} if original.nc == 1 else dict(original.names)
    public_model.eval()
    for key, value in public_model.state_dict().items():
        if not torch.equal(value, state[key]):
            raise ValueError(f"Parameter differs after export: {key}")
    original_settings = checkpoint.get("train_args", {})
    settings = {key: original_settings[key] for key in ("imgsz", "single_cls") if key in original_settings}
    settings["task"] = "segment"
    torch.save({"model": public_model, "train_args": settings}, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Checkpoint from a trusted local source")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.source, args.output)


if __name__ == "__main__":
    main()
