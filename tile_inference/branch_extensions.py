"""Extend supported thin V3 branches using native-scale filament responses."""

import cv2 as cv
import numpy as np

from .branch import link_fragments, response


def extend(image, seed, excluded, frames, circles, model):
    gray = cv.cvtColor(image, cv.COLOR_BGRA2GRAY)
    scores, windows = response(gray, seed, model)
    valid = cv.erode(image[:, :, 3], np.ones((17, 17), np.uint8),
                     borderType=cv.BORDER_CONSTANT, borderValue=0) > 0
    forbidden = excluded.astype(np.uint8)
    for frame in frames:
        cv.fillPoly(forbidden, [np.asarray(frame, np.int32)], 1)
        cv.polylines(forbidden, [np.asarray(frame, np.int32)], True, 1, 34)
    for x, y, radius in circles:
        cv.circle(forbidden, (x, y), radius + 17, 1, -1)
    relief = cv.morphologyEx(cv.GaussianBlur(gray, (5, 5), 1.2), cv.MORPH_GRADIENT,
                             np.ones((15, 15), np.uint8))
    allowed = valid & (forbidden == 0) & (cv.blur(relief, (21, 21)) <= 77)
    anchor = cv.dilate(seed.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
    local = cv.dilate(seed.astype(np.uint8), np.ones((85, 85), np.uint8)) > 0
    weak = (scores >= 60) & allowed & local
    broad = cv.morphologyEx((scores >= 38).astype(np.uint8), cv.MORPH_OPEN,
                            cv.getStructuringElement(cv.MORPH_ELLIPSE, (11, 11)))
    weak &= broad == 0
    # Group tiny breaks for evidence checks. Keep only evaluated source pixels.
    groups = cv.dilate(weak.astype(np.uint8), np.ones((5, 5), np.uint8))
    _, labels, stats, _ = cv.connectedComponentsWithStats(groups)
    additions = np.zeros_like(seed)
    for label, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if max(w, h) < 20 or area < 55:
            continue
        region = np.s_[y:y + h, x:x + w]
        member = (labels[region] == label) & weak[region]
        new = member & ~seed[region]
        core = new & (scores[region] >= 145)
        if new.sum() < 14 or core.sum() < 10 or (member & anchor[region]).sum() < 4:
            continue
        additions[region] |= new
    # Link gaps only if the existing path test finds a narrow dark ridge or CNN support.
    links = link_fragments(gray, seed, additions, allowed, scores) if additions.any() else additions
    return additions | links, windows
