"""Guard screening and protected refinement for the engineering candidate."""

import json

import cv2 as cv
import numpy as np
import torch

from .branch_extensions import extend
from .proposal_guard import screen
from .proposal_net import field, network
from .refinement import cover_growth_exclusion, load_model, protect_refinement, refine
from .repeated_joints import remove_joint_fringe

PRECISION_REVISION = "joint-fringe-1"


def keep_guard_links(retained, rejected_guard):
    """Recover short Guard strips joining two substantial retained fragments."""
    shape = retained.shape
    links = np.zeros(shape, dtype=bool)
    if not rejected_guard.any():
        return links
    _, remaining, stats, _ = cv.connectedComponentsWithStats(retained.astype(np.uint8), connectivity=8)
    substantial = stats[:, cv.CC_STAT_AREA] >= 64
    substantial[0] = False
    _, removed, pieces, _ = cv.connectedComponentsWithStats(rejected_guard.astype(np.uint8), connectivity=8)
    for label, (x, y, width, height, area) in enumerate(pieces[1:], 1):
        if not 4 <= area <= 160 or max(width, height) > 48:
            continue
        roi = np.s_[max(0,y-1):min(shape[0],y+height+1), max(0,x-1):min(shape[1],x+width+1)]
        piece = removed[roi] == label
        adjacent = cv.dilate(piece.astype(np.uint8), np.ones((3,3),np.uint8)) > 0
        touched = np.unique(remaining[roi][adjacent])
        if substantial[touched].sum() >= 2:
            links[roi] |= piece
    return links


def trim_unsupported_growth(result, guard, restored, extension, added, protected):
    """Keep narrow growth and restore Guard borders near supported crack segments."""
    core = result & ~restored
    from_core = cv.distanceTransform((~core).astype(np.uint8), cv.DIST_L2, 5)
    kernel = (61, 61)
    supported = cv.boxFilter((core & guard).astype(np.float32), -1, kernel, normalize=False)
    guard_area = cv.boxFilter(guard.astype(np.float32), -1, kernel, normalize=False)
    recovery = protected | (from_core <= 1) | ((from_core <= 8) & (supported >= .28 * guard_area))
    from_seed = cv.distanceTransform((~(guard | extension)).astype(np.uint8), cv.DIST_L2, 5)
    removed = (restored & ~recovery) | (added & (from_seed > 4.25))
    retained = result & ~removed
    links = keep_guard_links(retained, removed & restored)
    return retained | links, removed & ~links, links


def finish_v4(image, v3, evidence, trial, filament, project, digest, precise=False):
    """Apply the previously evaluated Guard and protected refinement workflow."""
    models = project / "models"
    weights = models / "guard"
    training = json.loads((weights / "weights.json").read_text(encoding="utf-8"))
    checkpoint = weights / "best.pt"
    if digest(checkpoint) != training["sha256"]:
        raise ValueError(f"Guard checkpoint hash mismatch: {checkpoint}")
    classifier = network().to("cuda:0")
    classifier.load_state_dict(torch.load(checkpoint, map_location="cuda:0", weights_only=True))
    classifier.eval()
    protection = evidence["branch_addition.png"] | evidence["cover_addition.png"]
    joints = evidence["removed_joint_mask.png"]
    rim = evidence["removed_rim_mask.png"]
    shadow = evidence["removed_shadow_mask.png"]
    scores, count = field(classifier, image, v3)
    _, reject, _, _ = screen(image, v3, scores, count, protection)
    guard = v3 & ~reject

    # Use the original branch search buffer before applying the final cover geometry.
    rim_buffer = cv.dilate(rim.astype(np.uint8), cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))) > 0
    frames, circles = trial["frames_crop_xy"], trial["circles_crop_xyr"]
    extension, windows = extend(image, v3, rim_buffer | joints | shadow | reject, frames, circles, filament)
    extension &= ~v3
    if extension.any():
        extended = v3 | extension
        scores, count = field(classifier, image, extended)
        _, rejected_extension, _, _ = screen(image, extended, scores, count, protection)
        extension &= ~rejected_extension
    pre_cover = (evidence["balanced_mask.png"] | evidence["narrow_addition.png"]) & ~joints
    cover = cover_growth_exclusion(rim, pre_cover, frames, circles)
    blocked = cover | joints | reject
    extension &= ~blocked
    refiner, settings = load_model(models / "refinement/best.json")
    proposal = refine(refiner, settings, image, guard | extension) | extension
    result, restored, blocked_addition = protect_refinement(guard, proposal, blocked)
    if np.any(result & blocked & ~guard):
        raise RuntimeError("Refinement added pixels inside a protected exclusion.")
    layers = {
        "v3_mask.png": v3,
        "guard_mask.png": guard,
        "guard_removed_mask.png": reject,
        "branch_extension.png": extension,
        "protected_guard_mask.png": restored,
        "cover_exclusion.png": cover,
        "blocked_addition.png": blocked_addition,
        "refinement_added.png": result & ~guard & ~extension,
        "refinement_removed.png": guard & ~result,
    }
    if precise:
        layers["v4_mask.png"] = result
        result, dropped, links = trim_unsupported_growth(result, guard, restored, extension,
                                                         layers["refinement_added.png"], protection)
        fringe = remove_joint_fringe(result, joints, protection | extension | links)
        result &= ~fringe
        dropped |= fringe
        layers["precision_removed.png"] = dropped
        layers["precision_joint_fringe.png"] = fringe
        layers["precision_kept_links.png"] = links
        layers["protected_guard_mask.png"] &= result
        layers["refinement_added.png"] &= result
        layers["refinement_removed.png"] = guard & ~result
        trial.update(precision_revision=PRECISION_REVISION,
                     precision_removed_px=int(dropped.sum()), precision_link_px=int(links.sum()),
                     precision_joint_fringe_px=int(fringe.sum()))
    trial.update(name="engineering_v4_precise" if precise else "engineering_v4", guard_sha256=training["sha256"],
                 refinement_sha256=settings["sha256"], extension_windows=windows,
                 guard_px=int(guard.sum()), protected_guard_px=int(layers["protected_guard_mask.png"].sum()),
                 extension_px=int(extension.sum()), blocked_addition_px=int(blocked_addition.sum()))
    return result, layers
