"""Experimental square-cover detection and native-scale exterior crack recovery."""
from itertools import groupby
import hashlib
import json

import cv2 as cv
import numpy as np
import torch

from .filament import make_model, features
from panorama_crop.road_crop import PROJECT

WEIGHTS = PROJECT / "models/filament-v1"
WEIGHTS_V2 = PROJECT / "models/filament-v2"


def square_frames(gray, valid):
    """Match two parallel rails and a third perpendicular side in the road image."""
    detector = cv.createLineSegmentDetector()
    candidates = []
    for top in range(0,len(gray),1050):
        lines = detector.detect(gray[top:top+1450])[0]
        if lines is None:
            continue
        lines = lines.reshape(-1,2,2)
        lines[:,:,1] += top
        vectors = lines[:,1]-lines[:,0]
        lengths = np.linalg.norm(vectors,axis=1)
        keep = (lengths>=70) & (lengths<=340)
        centers = lines[keep].mean(axis=1)
        lengths = lengths[keep]
        units = vectors[keep]/lengths[:,None]
        for i,(center,axis,length) in enumerate(zip(centers,units,lengths)):
            if length < 110:
                continue
            normal = np.array([-axis[1],axis[0]])
            delta = centers-center
            across, along = delta@normal, delta@axis
            cosine = np.abs(units@axis)
            pairs = ((cosine>.992) & (np.abs(across)>.83*length) &
                     (np.abs(across)<1.22*length) & (np.abs(along)<.30*length) &
                     (lengths>length*.53) & (lengths<=length))
            for j in np.flatnonzero(pairs):
                width = abs(across[j])
                side = ((cosine<.13) & (np.abs(across-across[j]/2)<width*.22) &
                        (np.abs(np.abs(along)-width/2)<width*.10) &
                        (lengths>.55*width) & (lengths<1.18*width))
                if not side.any():
                    continue
                middle = center+normal*across[j]/2
                vertices = middle + width/2*np.array([axis+normal,axis-normal,-axis-normal,-axis+normal])
                vertices = np.rint(vertices).astype(np.int32)
                x,y,w,h = cv.boundingRect(vertices)
                if x<1 or y<1 or x+w>=gray.shape[1] or y+h>=len(gray):
                    continue
                if not valid[y:y+h,x:x+w].all():
                    continue
                # Cover interiors have repeated relief edges, unlike plain panels.
                interior = gray[y+h//5:y+4*h//5,x+w//5:x+4*w//5]
                if np.mean(cv.Canny(interior,42,88)>0)<.045:
                    continue
                score = length+lengths[j]+lengths[side].max()-abs(length-width)
                candidates.append((score,vertices))
    selected = []
    for _,vertices in sorted(candidates,key=lambda pair:pair[0],reverse=True):
        if all(np.linalg.norm(vertices.mean(0)-old.mean(0))>80 for old in selected):
            selected.append(vertices)
    return selected


def load_model(directory=WEIGHTS):
    weights = directory/"filament.pt"
    info = json.loads((directory/"weights.json").read_text(encoding="utf8"))
    if hashlib.sha256(weights.read_bytes()).hexdigest() != info["sha256"]:
        raise ValueError("Auxiliary model hash differs from its training record.")
    net = make_model()
    net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
    return net.cuda().eval()


def circular_rims(candidates, gray, valid, enhanced=False):
    """Only suppress a long supported arc, preserving radial extensions at the rim."""
    seed = cv.GaussianBlur(candidates.astype(np.uint8)*255,(7,7),2)
    circles = cv.HoughCircles(seed,cv.HOUGH_GRADIENT,1.5,120,param1=80,param2=32,
                             minRadius=55,maxRadius=135)
    removed = np.zeros_like(candidates)
    accepted = []
    if circles is None:
        return removed,accepted
    angles = np.arange(180)*np.pi/90
    for x,y,r in np.rint(circles.reshape(-1,3)).astype(int):
        if min(x,y,len(gray)-y,gray.shape[1]-x)<=r+30:
            continue
        radii = r+np.arange(-30,31)
        xx = x+np.rint(radii*np.cos(angles[:,None])).astype(int)
        yy = y+np.rint(radii*np.sin(angles[:,None])).astype(int)
        on_arc = candidates[yy,xx]
        support = on_arc[:,16:45].any(axis=1)
        # Over 200 continuous degrees of evidence and limited interior clutter.
        longest = max((sum(group) for hit,group in groupby(np.tile(support,2)) if hit),default=0)
        if longest<100 or on_arc[:,:10].mean()>.2 or valid[yy,xx].mean()<.93:
            continue
        profiles = gray[yy,xx].astype(float)
        sides = np.minimum(profiles[:,:10].mean(axis=1),profiles[:,-10:].mean(axis=1))
        if np.median(sides-profiles[:,16:45].min(axis=1))<10:
            continue
        margin = r+28
        region = np.s_[y-margin:y+margin+1,x-margin:x+margin+1]
        dy,dx = np.ogrid[-margin:margin+1,-margin:margin+1]
        if enhanced:
            from .road_evidence import fit_rim
            distance = fit_rim(candidates[region],dx,dy,r)
        else:
            distance = np.abs(np.hypot(dx,dy)-r)
        extension = candidates[region] & (distance>16)
        preserve = cv.dilate(extension.astype(np.uint8),cv.getStructuringElement(cv.MORPH_ELLIPSE,(35,35)))
        removed[region] |= candidates[region] & (distance<=12) & (preserve==0)
        accepted.append([int(x),int(y),int(r)])
    return removed,accepted


@torch.inference_mode()
def refine(image, candidates, net, enhanced=False):
    gray = cv.cvtColor(image[:,:,:3],cv.COLOR_BGR2GRAY)
    valid = image[:,:,3]>0
    frames = square_frames(gray, valid)
    if enhanced:
        from .road_evidence import align_rails
        frames = [align_rails(gray,v) for v in frames]
    rim,circles = circular_rims(candidates,gray,valid,enhanced)
    recovery = np.zeros_like(candidates)
    for vertices in frames:
        x,y,w,h = cv.boundingRect(vertices)
        x0,y0 = max(0,x-75),max(0,y-75)
        region = np.s_[y0:y+h+75,x0:x+w+75]
        original = gray[region]
        frame = np.zeros(original.shape,np.uint8)
        cv.fillPoly(frame,[vertices-[np.int32(x0),np.int32(y0)]],1)
        distance = cv.distanceTransform(1-frame,cv.DIST_L2,5)
        inside = cv.distanceTransform(frame,cv.DIST_L2,5)
        rim[region] |= (distance<=6) & (inside<=9)
        exterior = (distance>7) & (distance<=48) & valid[region]
        input_tile = torch.as_tensor(original.copy(),device="cuda",dtype=torch.float32)[None,None]
        prob = net(features(input_tile)).sigmoid()[0,0].cpu().numpy()
        core = (prob>.40) & exterior
        neighborhood = cv.dilate(core.astype(np.uint8),np.ones((5,5),np.uint8))
        count,labels,stats,_ = cv.connectedComponentsWithStats(neighborhood,8)
        for label in range(1,count):
            if max(stats[label,2:4])<(30 if enhanced else 22):
                continue
            selected = (labels==label) & core
            if enhanced and np.count_nonzero(selected & (prob>.70))<24:
                continue
            if np.count_nonzero(selected)>=18 and prob[selected].max()>(.95 if enhanced else .68):
                recovery[region] |= selected
    return candidates & rim, recovery & ~candidates & ~rim, [v.tolist() for v in frames],circles
