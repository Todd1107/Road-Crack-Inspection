"""Scan native-scale outdoor panoramas on CUDA and merge tile masks."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
import torch
from torch.nn.functional import conv2d

from panorama_crop.road_crop import (PROJECT, read_binary, read_cropped_panorama,
                                     read_panorama, write_binary, write_image)
from .fusion import supplement_panorama

from ultralytics import YOLO

# Existing training and provenance scripts use this public name.
write_mask = write_binary

# Training owns the validated deployment profile and checkpoint hashes.
PROFILE = PROJECT / "models/balanced.json"
CONFIDENCE = 0.25
IMAGE_SIZE = 640
AGREEMENT_RADIUS = 3


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def predict_mask(model, image, region, valid, confidence=CONFIDENCE):
    result = model.predict(
        image, conf=confidence, imgsz=IMAGE_SIZE, iou=0.7, retina_masks=True, device=0, verbose=False
    )[0]
    if not result.boxes.data.is_cuda:
        raise RuntimeError("Model predictions did not come from CUDA.")
    if result.masks is None:
        return torch.zeros_like(valid)
    masks = result.masks.data
    if not masks.is_cuda or tuple(masks.shape[1:]) != image.shape[:2]:
        raise RuntimeError("Expected native-size masks on CUDA.")
    return masks.bool().any(dim=0)[region] & valid


def fuse(masks, kernel):
    # Count support from distinct models at each pixel. A nearby mask contributes
    # a vote without painting additional pixels into the accepted crack.
    votes = masks.int().sum(dim=0)
    nearby = conv2d(masks[:, None].float(), kernel, padding=AGREEMENT_RADIUS)[:, 0] > 0
    union = votes > 0
    consensus = union & (nearby.int().sum(dim=0) >= 2)
    return union, consensus


def select_mask(mode, members, masks, kernel):
    if len(members) == 1:
        return masks[members[0]]
    stack = torch.stack([masks[name] for name in members])
    if mode == "union":
        return stack.any(dim=0)
    return fuse(stack, kernel)[1]


def get_kernel():
    size = 2 * AGREEMENT_RADIUS + 1
    shape = cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size))
    return torch.as_tensor(shape, dtype=torch.float32, device="cuda:0")[None, None]


def window_starts(length, stride=512):
    end = max(0, length - IMAGE_SIZE)
    starts = list(range(0, end + 1, stride))
    if starts[-1] != end:
        starts.append(end)
    return starts


def scan_panorama(image, valid, profile):
    h, w = valid.shape
    stride = profile["stride_px"]
    if profile.get("device") != "cuda:0":
        raise ValueError("This detector requires a cuda:0 profile.")
    if profile["fusion"] not in {"union", "agreement"}:
        raise ValueError("Each window scan requires union or agreement fusion.")
    if profile["imgsz"] != IMAGE_SIZE or not isinstance(stride, int) or not 1 <= stride <= IMAGE_SIZE:
        raise ValueError("Profile requires native 640 px windows and a stride in [1, 640].")
    members = list(profile["models"])
    thresholds = {name: profile["models"][name].get("confidence", profile["confidence"]) for name in members}
    if not members or any(not 0 < value < 1 for value in thresholds.values()):
        raise ValueError("Profile requires models with valid confidence thresholds.")
    kernel = get_kernel() if len(members) > 1 else None
    paths = {name: PROJECT / details["path"] for name, details in profile["models"].items()}
    for name, path in paths.items():
        if digest(path) != profile["models"][name]["sha256"]:
            raise ValueError(f"Weight changed; re-evaluate the active profile: {path}")
    models = {name: YOLO(path) for name, path in paths.items()}
    result = np.zeros((h, w), dtype=bool)
    supported = np.zeros_like(result)
    windows = 0
    started = perf_counter()
    for y in window_starts(h, stride):
        for x in window_starts(w, stride):
            piece = np.s_[y:y+IMAGE_SIZE, x:x+IMAGE_SIZE]
            coverage = valid[piece]
            if not coverage.any():
                continue
            ph, pw = coverage.shape
            rectangle = np.s_[:ph, :pw]
            window = np.full((IMAGE_SIZE, IMAGE_SIZE, 3), 114, dtype=np.uint8)
            window[rectangle][coverage] = image[piece][coverage, :3]
            region_valid = torch.from_numpy(coverage.copy()).to("cuda:0")
            predictions = {name: predict_mask(model, window, rectangle, region_valid, thresholds[name])
                           for name, model in models.items()}
            selected = select_mask(profile["fusion"], members, predictions, kernel)
            result[piece] |= selected.cpu().numpy()
            if len(members) > 1:
                agreed = fuse(torch.stack(list(predictions.values())), kernel)[1]
                supported[piece] |= agreed.cpu().numpy()
            windows += 1

    return result, supported, windows, round(perf_counter() - started, 3)


def run_session(session, destination, profile_path=PROFILE, road_mask_path=None, crop_dir=None, experimental=False, branch_checkpoint=None):
    if branch_checkpoint is not None and experimental!="v3":
        raise ValueError("A branch checkpoint requires --experimental-v3.")
    if destination.exists():
        raise FileExistsError(f"Output directory already exists: {destination}")
    if crop_dir is None:
        image, meta = read_panorama(session)
    else:
        if road_mask_path is not None:
            raise ValueError("A cropped image already defines its usable coverage.")
        image, meta = read_cropped_panorama(crop_dir)
        if session is not None and session != meta["session"]:
            raise ValueError("Requested session differs from the crop sidecar.")
        session = meta["session"]
    source_valid = image[:, :, 3] > 0
    valid = source_valid
    if road_mask_path is not None:
        valid = source_valid & read_binary(road_mask_path, source_valid.shape)
        if not valid.any():
            raise ValueError("The road crop retains no covered pixels.")
    profile = json.loads(profile_path.read_text(encoding="utf8"))
    if experimental and (crop_dir is None or profile.get("name") != "attached_narrow_16"):
        raise ValueError("The trial requires a crop and the balanced outdoor profile.")
    if profile.get("device") != "cuda:0":
        raise ValueError("This detector requires a cuda:0 profile.")
    started = perf_counter()
    overlay = image.copy()
    if road_mask_path is not None:
        overlay[~valid] = 0
    output_masks = {}
    scans = {}
    if profile["fusion"] == "bounded_supplement":
        radius = profile["supplement_radius_px"]
        open_radius = profile["legacy_open_radius_px"]
        if type(radius) is not int or radius < 1 or type(open_radius) is not int or open_radius < 1:
            raise ValueError("Mask fusion requires positive integer radii.")
        primary, _, primary_windows, primary_seconds = scan_panorama(image, valid, profile["primary"])
        legacy, _, legacy_windows, legacy_seconds = scan_panorama(image, valid, profile["legacy"])
        primary_cuda = torch.from_numpy(primary).to("cuda:0")
        legacy_cuda = torch.from_numpy(legacy).to("cuda:0")
        supplement_cuda = supplement_panorama(primary_cuda, legacy_cuda, radius, open_radius)
        result = (primary_cuda | supplement_cuda).cpu().numpy()
        supplement = supplement_cuda.cpu().numpy()
        overlay[primary] = [25, 170, 45, 255]
        overlay[supplement] = [180, 35, 240, 255]
        output_masks = {"primary_mask.png": primary, "supplement_mask.png": supplement}
        scans = {
            "primary": {"windows": primary_windows, "elapsed_seconds": primary_seconds,
                        "candidate_px": int(primary.sum())},
            "legacy": {"windows": legacy_windows, "elapsed_seconds": legacy_seconds,
                       "candidate_px": int(legacy.sum())},
        }
        windows = primary_windows + legacy_windows
        counts = {"primary_px": int(primary.sum()), "supplemented_px": int(supplement.sum())}
    else:
        result, supported, windows, _ = scan_panorama(image, valid, profile)
        overlay[result] = [0, 125, 255, 255]
        overlay[supported] = [30, 150, 28, 255]
        if len(profile["models"]) > 1:
            output_masks["multi_model_support.png"] = supported
        counts = {"supported_px": int(supported.sum())}

    if experimental:
        from .cover_refine import WEIGHTS, WEIGHTS_V2, load_model, refine
        from .repeated_joints import repeated_cuts

        checksums = json.loads((PROJECT / "models/checksums.json").read_text(encoding="utf-8"))
        extra_profile = dict(profile["primary"], name="joint_cover_v2", models={"joint_cover_v2": {
            "path":"models/joint-cover-seg.pt",
            "sha256":checksums["joint-cover-seg.pt"],
            "confidence":.25}})
        extra_profile.pop("evidence", None)
        if branch_checkpoint is not None:
            checkpoint=Path(branch_checkpoint).resolve()
            extra_profile.update(name="dec14",models={"dec14":{
                "path":checkpoint.relative_to(PROJECT.resolve()).as_posix(),
                "sha256":digest(checkpoint),"confidence":.25}})
        fine, _, fine_windows, fine_time = scan_panorama(image, valid, extra_profile)
        windows += fine_windows
        scans[extra_profile["name"]] = dict(windows=fine_windows,elapsed_seconds=fine_time,candidate_px=int(fine.sum()))
        fine_gpu = torch.from_numpy(fine).cuda()
        fine |= supplement_panorama(fine_gpu,legacy_cuda,radius,open_radius).cpu().numpy()
        cuts, audit = repeated_cuts(result,valid,image)
        fine_cuts,_ = repeated_cuts(fine,valid,image)
        retained = result & ~cuts
        narrow = supplement_panorama(torch.from_numpy(retained).cuda(),
                                     torch.from_numpy(fine & ~fine_cuts).cuda(),radius,open_radius)
        addition = narrow.cpu().numpy() & ~cuts
        combined = retained | addition
        enhanced = experimental in ("v2","v3","v4","v4_precise")
        weight_dir = WEIGHTS_V2 if enhanced else WEIGHTS
        rim, recovered, frames, circles = refine(image,combined,load_model(weight_dir),enhanced)
        recovered &= ~cuts
        output_masks.update({"balanced_mask.png":result,"removed_joint_mask.png":cuts,
                             "removed_rim_mask.png":rim,"narrow_addition.png":addition,
                             "cover_addition.png":recovered})
        result = (combined & ~rim) | recovered
        overlay[addition] = [10,210,246,255]
        overlay[recovered] = [245,200,15,255]
        overlay[cuts | rim] = image[cuts | rim]
        counts["trial"] = dict(name="cover_filament_v2" if enhanced else "cover_filament_v1",auxiliary=extra_profile,
            filament_sha256=digest(weight_dir/"filament.pt"),frames_crop_xy=frames,
            circles_crop_xyr=circles,joints=audit,removed_joint_px=int(cuts.sum()),removed_rim_px=int(rim.sum()),
            added_cover_px=int(recovered.sum()),added_narrow_px=int(addition.sum()))
        if enhanced:
            from .road_evidence import shadow_stripes
            shadow = shadow_stripes(image,result)
            output_masks["removed_shadow_mask.png"] = shadow
            result &= ~shadow
            overlay[shadow] = image[shadow]
            counts["trial"]["removed_shadow_px"] = int(shadow.sum())
            if experimental in ("v3","v4","v4_precise"):
                from .branch import recover
                branch_model = load_model(weight_dir)
                branches,tiles = recover(image,result,cuts|rim|shadow,frames,circles,branch_model)
                output_masks.update({"v2_mask.png":result,"branch_addition.png":branches})
                result = result | branches
                overlay[branches] = [0,105,255,255]
                counts["trial"].update(name="branch_v3",branch_tiles=tiles,branch_px=int(branches.sum()))
                if branch_checkpoint is not None:
                    counts["trial"]["name"]="branch_dec14"
                    output_masks["before_branch.png"]=output_masks.pop("v2_mask.png")
                if experimental in ("v4","v4_precise"):
                    from .engineering import finish_v4
                    result, layers = finish_v4(image, result, output_masks, counts["trial"],
                                               branch_model, PROJECT, digest, precise=experimental=="v4_precise")
                    output_masks.update(layers)
                    overlay = image.copy()
                    overlay[result] = overlay[result] * .45 + np.array([40,190,45,255]) * .55
                    new = layers["branch_extension.png"] | layers["refinement_added.png"]
                    overlay[new] = overlay[new] * .40 + np.array([25,135,245,255]) * .60
    if np.any(result & ~valid):
        raise ValueError(f"Candidate mask exceeds the panorama coverage: {session}")
    destination.mkdir(parents=True, exist_ok=False)
    write_binary(destination / "candidate_mask.png", result)
    for filename, mask in output_masks.items():
        write_binary(destination / filename, mask)
    write_image(destination / "review.png", overlay)
    details = dict(session=session, profile=profile, device=torch.cuda.get_device_name(0),
                   coverage_px=int(valid.sum()), candidate_px=int(result.sum()), windows=windows,
                   elapsed_seconds=round(perf_counter() - started, 3),
                   source_registration_status=meta.get("registration_status")) | counts
    if road_mask_path is not None:
        details["road_mask"] = str(road_mask_path.resolve())
        details["source_coverage_px"] = int(source_valid.sum())
    if crop_dir is not None:
        details["input_image"] = str((crop_dir/"cropped_panorama.png").resolve())
        details["crop_origin_xy_px"] = meta["crop_origin_xy_px"]
        details["crop_size_px"] = meta["crop_size_px"]
        details["canvas_size_px"] = meta["canvas_size_px"]
        details["mask_coordinates"] = "crop_local"
    if scans:
        details["scans"] = scans
    (destination / "run.json").write_text(json.dumps(details, indent=2), encoding="utf8")
    print(json.dumps(details, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--session")
    operation.add_argument("--crop-dir", type=Path, help="Read cropped_panorama.png and crop.json from an export")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--road-mask", type=Path, help="Full-resolution usable_road_mask.png from road_crop.py")
    parser.add_argument("--profile", type=Path, help="Alternate profile for an outdoor session")
    trials = parser.add_mutually_exclusive_group()
    trials.add_argument("--experimental", action="store_true", help="Original cover recovery and repeated joint filtering")
    trials.add_argument("--experimental-v2", dest="experimental", action="store_const", const="v2",
                        help="Fine-tuned cover model, fitted rims and shadow filtering")
    trials.add_argument("--experimental-v3", dest="experimental", action="store_const", const="v3",
                        help="V2 plus local filament tracing on ordinary road surfaces")
    trials.add_argument("--engineering-v4", dest="experimental", action="store_const", const="v4",
                        help="Guard, branch extensions, and protected refinement on an outdoor crop")
    trials.add_argument("--engineering-v4-precise", dest="experimental", action="store_const",
                        const="v4_precise", help="V4 with support checks for restoration and mask growth")
    parser.add_argument("--branch-checkpoint",type=Path,help="Optional auxiliary segmentation weight inside this repository")
    args = parser.parse_args()
    if args.crop_dir is not None and args.road_mask is not None:
        parser.error("--road-mask applies to the full panorama, not a cropped image.")
    if not torch.cuda.is_available():
        parser.error("CUDA is required. This entry point does not fall back to CPU inference.")
    cv.setNumThreads(2)
    torch.set_num_threads(2)
    if args.output is None:
        parser.error("Inference requires a new --output directory.")
    run_session(args.session, args.output, args.profile or PROFILE, args.road_mask, args.crop_dir, args.experimental, args.branch_checkpoint)


if __name__ == "__main__":
    main()
