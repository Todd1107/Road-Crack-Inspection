"""Create a synthetic crop and reference for testing the interface and reports."""

import argparse
import json
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from panorama_crop.road_crop import write_binary, write_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    height, width = 768, 640
    rng = np.random.default_rng(16)
    gray = np.clip(rng.normal(136, 13, (height,width)), 0, 255).astype(np.uint8)
    crack = np.zeros((height,width), np.uint8)
    cv.polylines(crack, [np.array([(175,105),(203,189),(199,268),(244,378),(236,535),(278,630)]),
                         np.array([(244,378),(325,400),(363,451)])], False, 255, 4, cv.LINE_8)
    gray[crack > 0] //= 2
    image = cv.cvtColor(gray, cv.COLOR_GRAY2BGRA)
    write_image(args.output / "cropped_panorama.png", image)
    write_binary(args.output / "reference_mask.png", crack > 0)
    write_binary(args.output / "usable_road_mask.png", image[:,:,3] > 0)
    info = dict(session="synthetic-demo", mode="rectangle", registration_status="synthetic",
                crop_size_px=[width,height], canvas_size_px=[width,height], crop_origin_xy_px=[0,0],
                usable_px=width*height)
    (args.output / "crop.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
