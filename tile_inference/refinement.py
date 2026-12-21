"""Refine a Guard mask on the original crop grid with the archived CNN."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn
from distress_analysis.measure import skeleton_graph, skeletonize
from panorama_crop.road_crop import read_binary, read_image, write_binary
from .road_evidence import fit_rim


def encode(image, mask):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype(np.float32)
    mean = cv.blur(gray, (21, 21))
    deviation = np.sqrt(np.maximum(cv.blur(gray * gray, (21, 21)) - mean * mean, 0))
    return np.stack(((mean - gray) / (deviation + 5), (mean - gray) / 40,
                     deviation / 40, mask)).astype(np.float32)


def load_model(config_path):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for mask refinement.")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    weights = config_path.parent / config["weight"]
    if hashlib.sha256(weights.read_bytes()).hexdigest() != config["sha256"]:
        raise ValueError(f"Checkpoint hash mismatch: {weights}")
    layers = []
    channels = 4
    for dilation in (1, 1, 2, 4, 8, 4, 2, 1):
        layers.extend((nn.Conv2d(channels, 16, 3, padding=dilation, dilation=dilation, bias=False),
                       nn.BatchNorm2d(16), nn.SiLU()))
        channels = 16
    model = nn.Sequential(*layers, nn.Conv2d(16, 1, 1)).to(
        device="cuda:0", memory_format=torch.channels_last)
    state = torch.load(weights, map_location="cuda:0", weights_only=True)
    if state["step"] != config["step"]:
        raise ValueError(f"Checkpoint step mismatch: {weights}")
    model.load_state_dict(state["weights"])
    return model.eval(), config


@torch.inference_mode()
def refine(model, config, image, guard):
    height, width = guard.shape
    if image.shape != (height, width, 4):
        raise ValueError("The BGRA crop and Guard mask must share the same pixel grid.")
    side = 2 * config["radius"] + 1
    search_zone = cv.dilate(guard.astype(np.uint8), np.ones((side, side), np.uint8)) > 0
    search_zone &= image[:, :, 3] > 0
    result = np.zeros_like(guard)
    size = config["tile"]
    with torch.backends.cudnn.flags(allow_tf32=False):
        for y in range(0, height, size):
            for x in range(0, width, size):
                tile = np.s_[y:y + size, x:x + size]
                if not search_zone[tile].any():
                    continue
                top, left = max(0, y - 48), max(0, x - 48)
                context = np.s_[top:y + size + 48, left:x + size + 48]
                features = torch.from_numpy(encode(image[context][:, :, :3], guard[context]))
                features = features.unsqueeze(0).to("cuda:0", memory_format=torch.channels_last)
                scores = model(features).sigmoid()[0, 0]
                core = scores[y - top:y - top + size, x - left:x - left + size]
                result[tile] = (core >= config["threshold"]).cpu().numpy()
    return result & search_zone


def protect_elongated_mask(guard, max_half_width=5.0):
    """Keep the Guard backbone, narrow arms, and junction neighborhoods."""
    _, labels, stats, _ = cv.connectedComponentsWithStats(guard.astype(np.uint8))
    protected = np.zeros_like(guard)
    for label, (x, y, width, height, area) in enumerate(stats[1:], 1):
        if area < 16 or max(width, height) < 14:
            continue
        region = np.s_[y:y + height, x:x + width]
        component = labels[region] == label
        skeleton = skeletonize(component)
        _, degree = skeleton_graph(skeleton)
        if skeleton.sum() < 12:
            continue
        stroke = cv.distanceTransform(np.pad(component, 1).astype(np.uint8), cv.DIST_L2, 5)[1:-1, 1:-1]
        narrow = (skeleton & (stroke <= max_half_width)).astype(np.uint8)
        diameter = 2 * round(max_half_width) + 1
        thin_arms = cv.dilate(narrow, cv.getStructuringElement(
            cv.MORPH_ELLIPSE, (diameter, diameter))) > 0
        junctions = cv.dilate((degree >= 3).astype(np.uint8),
                              cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7))) > 0
        protected[region] |= component & (skeleton | thin_arms | junctions)
    return protected


def protect_refinement(guard, proposal, excluded, max_half_width=5.0):
    """Keep topology from Guard and limit new pixels outside known exclusions."""
    if guard.shape != proposal.shape or guard.shape != excluded.shape:
        raise ValueError("Refinement masks must share the same crop grid.")
    keep = protect_elongated_mask(guard, max_half_width)
    blocked = proposal & excluded & ~guard
    return (proposal & ~blocked) | keep, keep & ~proposal, blocked


def cover_growth_exclusion(removed_rim, candidates, frames, circles):
    """Block new pixels on previously removed rims and detected cover rails."""
    exclusion = cv.dilate(removed_rim.astype(np.uint8),
                          cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5)))
    for frame in frames:
        cv.polylines(exclusion, [np.asarray(frame, np.int32)], True, 1, 15)
    for x, y, radius in circles:
        # Detected round rims can be visibly elongated by the panorama projection.
        margin = radius + 36
        if (x < margin or y < margin or x + margin >= candidates.shape[1]
                or y + margin >= candidates.shape[0]):
            continue
        region = np.s_[y-margin:y+margin+1, x-margin:x+margin+1]
        dy, dx = np.ogrid[-margin:margin+1, -margin:margin+1]
        distance = fit_rim(candidates[region], dx, dy, radius)
        exclusion[region] |= (distance <= 28).astype(np.uint8)
    return exclusion > 0


def write_outputs(destination, result, guard):
    destination.mkdir(parents=True, exist_ok=False)
    for name, mask in (("candidate_mask", result), ("added", result & ~guard),
                       ("removed", guard & ~result)):
        write_binary(destination / f"{name}.png", mask)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("guard", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    image = read_image(args.image)
    guard = read_binary(args.guard)
    model, config = load_model(args.config)
    write_outputs(args.output, refine(model, config, image, guard), guard)


if __name__ == "__main__":
    main()
