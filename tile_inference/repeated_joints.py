"""Identify repeated transverse joint candidates in native road coordinates."""
import itertools

import cv2 as cv
import numpy as np


def transverse_components(mask, valid, gray):
    """Require a shallow transverse line with a dark valley between similar sides."""
    _, labels, stats, centers = cv.connectedComponentsWithStats(mask.astype(np.uint8),8)
    examples = []
    for label,(x,y,w,h,_) in enumerate(stats[1:],1):
        center_y = int(round(centers[label,1]))
        road_width = int(np.median(np.count_nonzero(valid[max(0,center_y-16):center_y+17],axis=1)))
        if w<max(410,.63*road_width) or h>.12*w or y<32 or y+h+32>=len(gray):
            continue
        piece = labels[y:y+h,x:x+w]==label
        columns = np.flatnonzero(piece.any(axis=0))
        if len(columns)<.8*w:
            continue
        sample = columns[::max(1,len(columns)//150)]
        band = np.arange(-8,9)
        near_y = np.array([np.median(np.flatnonzero(piece[:,col])) for col in sample]).astype(int)
        near_y += y
        sample_x = sample+x
        dark = gray[near_y[:,None]+band,sample_x[:,None]]
        center = near_y+band[dark.argmin(axis=1)]
        upper = gray[center[:,None]-np.arange(14,24),sample_x[:,None]]
        lower = gray[center[:,None]+np.arange(14,24),sample_x[:,None]]
        a,b = np.median(upper,axis=1),np.median(lower,axis=1)
        contrast = np.minimum(a,b)-dark.min(axis=1)
        near_valid = valid[center-23,sample_x] & valid[center+23,sample_x]
        fraction = float(((contrast>=10) & (np.abs(a-b)<=22) & near_valid).sum()/len(sample))
        if fraction<.57:
            continue
        # Limit removal to the fitted line. Thick or branching portions remain visible.
        coeff = np.polynomial.polynomial.polyfit(sample/w,center-y,deg=2)
        line = np.polynomial.polynomial.polyval(np.arange(w)/w,coeff)
        if np.percentile(np.abs(center-y-line[sample]),90)>7:
            continue
        flat = np.abs(np.arange(h)[:,None]-line[None,:])<=10
        if int((piece & flat).sum())<.78*int(piece.sum()):
            continue
        examples.append((center_y, road_width, (x,y,w,h), piece & flat, fraction))
    return sorted(examples, key=lambda example:example[0])


def repeated_cuts(candidate, valid, image):
    gray = cv.GaussianBlur(cv.cvtColor(image[:,:,:3],cv.COLOR_BGR2GRAY),(3,3),.55)
    examples = transverse_components(candidate,valid,gray)
    removed = np.zeros_like(candidate)
    selected = set()
    for sequence in itertools.combinations(range(len(examples)),4):
        positions = [examples[i][0] for i in sequence]
        gaps = np.diff(positions)
        typical = float(np.median(gaps))
        if typical < .8*np.median([examples[i][1] for i in sequence]):
            continue
        if np.max(np.abs(gaps-typical))<=.12*typical:
            selected.update(sequence)
    audit = []
    for i,(center,width,(x,y,w,h),piece,fraction) in enumerate(examples):
        item = dict(y_crop_px=center,road_width_px=width,dark_valley_fraction=round(fraction,3),
                    removed_px=int(piece.sum()) if i in selected else 0)
        audit.append(item)
        if i in selected:
            removed[y:y+h,x:x+w] |= piece
    return removed,audit


def remove_joint_fringe(candidate, verified_joints, protected):
    """Mark residual edge pixels beside joints already verified as a regular series."""
    if not verified_joints.any():
        return np.zeros_like(candidate)
    fringe = cv.dilate(verified_joints.astype(np.uint8),
                       cv.getStructuringElement(cv.MORPH_ELLIPSE, (13, 13))) > 0
    return candidate & fringe & ~protected
