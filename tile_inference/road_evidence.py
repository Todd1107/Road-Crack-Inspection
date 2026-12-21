"""Optional filters using local crop geometry and colour. No session metadata."""
import cv2 as cv
import numpy as np


def align_rails(gray, vertices):
    """Adjust the four detected sides to strong dark seams within a few pixels."""
    sides = []
    offsets = np.arange(-9,10)
    for a,b in zip(vertices,np.roll(vertices,-1,axis=0)):
        vec = b-a
        normal = np.array([-vec[1],vec[0]])/np.linalg.norm(vec)
        samples = a+vec*np.linspace(.14,.86,84)[:,None]
        coords = (samples[:,None]+offsets[:,None]*normal).astype(np.float32)
        strip = cv.remap(gray,coords,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
        dark = np.median(strip,axis=0)
        idx = 2+np.argmin(dark[2:-2])
        delta = offsets[idx] if min(dark[idx-2],dark[idx+2])-dark[idx]>12 else 0
        sides.append((normal,float(a@normal+delta)))
    corners = []
    for i in range(4):
        matrix,values = zip(sides[i-1],sides[i])
        corners.append(np.linalg.solve(matrix,values))
    refined = np.rint(corners).astype(np.int32)
    if (refined<0).any() or (refined>=gray.shape[::-1]).any():
        return vertices
    return refined


def fit_rim(mask, dx, dy, radius):
    """Fit a mild ellipse to a distorted rim, allowing one vote per angle."""
    distance = np.abs(np.hypot(dx,dy)-radius)
    ys,xs = np.nonzero(mask & (distance<=19))
    mid = mask.shape[0]//2
    angles = (np.arctan2(ys-mid,xs-mid)*90/np.pi).round().astype(int)
    pts = np.stack((xs,ys),axis=1)
    med = np.array([np.median(pts[angles==a],axis=0) for a in np.unique(angles)],np.float32)
    if len(med)<100:
        return distance
    for _ in range(3):
        (cx,cy),(w,h),angle = cv.fitEllipseDirect(med)
        if (not np.isfinite([cx,cy,w,h,angle]).all() or np.hypot(cx-mid,cy-mid)>radius*.26
                or min(w,h)<radius*1.50 or max(w,h)>radius*2.65 or max(w,h)>1.42*min(w,h)):
            return distance
        c,s = np.cos(np.radians(angle)),np.sin(np.radians(angle))
        def residual(x,y):
            u,v = x-cx,y-cy
            return abs(np.hypot((u*c+v*s)*2/w,(v*c-u*s)*2/h)-1)*radius
        keep = residual(*med.T)<8
        if keep.sum()<95:
            return distance
        med = med[keep]
    return residual(dx+mid,dy+mid)


def shadow_stripes(image, mask):
    """Require a sustained blue shift and two brighter, similarly coloured sides."""
    result = np.zeros_like(mask)
    # Tile with context so even large panoramas need only a small working set.
    for y in range(0,len(mask),768):
        for x in range(0,mask.shape[1],768):
            region = np.s_[max(0,y-160):y+928,max(0,x-160):x+928]
            tile = mask[region]
            if tile.sum()<300:
                continue
            patch = image[region]
            keep = cv.erode((patch[:,:,3]>0).astype(np.uint8),np.ones((49,49),np.uint8),
                            borderType=cv.BORDER_CONSTANT,borderValue=0)
            iy,ix = np.where(tile & (keep>0))
            if len(iy)<300:
                continue
            b,g,r = cv.split(cv.blur(patch[:,:,:3],(5,5)).astype(np.int16))
            lum = (r+2*g+b)//4
            color = b-r
            matched = np.zeros(len(iy),bool)
            for theta in np.arange(8)*np.pi/8:
                dy,dx = np.rint([20*np.sin(theta),20*np.cos(theta)]).astype(int)
                left,right = (iy-dy,ix-dx),(iy+dy,ix+dx)
                light = np.minimum(lum[left],lum[right])
                shift = color[iy,ix]-np.maximum(color[left],color[right])
                matched |= ((shift>=22) & (color[iy,ix]>=0) & (light-lum[iy,ix]>=36) &
                            (np.abs(lum[left]-lum[right])<28) & (lum[iy,ix]>.32*light))
            evidence = np.zeros_like(tile,np.uint8)
            evidence[iy[matched],ix[matched]] = 1
            groups = cv.dilate(evidence,np.ones((7,7),np.uint8))
            n,labels,stats,_ = cv.connectedComponentsWithStats(groups)
            for i in range(1,n):
                if max(stats[i,2:4])<110:
                    continue
                sy,sx = np.where((labels==i)&(evidence>0))
                if len(sy)<350:
                    continue
                (_, _),(w,h),_ = cv.minAreaRect(np.stack((sx,sy),axis=1).astype(np.float32))
                short,long = sorted((w,h))
                if short>32 or long<6*short or len(sy)<3*long:
                    continue
                # Protect crossings when the same trace continues on both sides.
                vx,vy,cx,cy = cv.fitLine(np.stack((sx,sy),axis=1).astype(np.float32),
                                         cv.DIST_L2,0,.01,.01).ravel()
                py,px = np.where(tile)
                along = np.rint((px-cx)*vx+(py-cy)*vy).astype(int)
                across = (py-cy)*vx-(px-cx)*vy
                span = 2*(sum(tile.shape)+1)
                bins = along+span//2
                crossing = np.ones(span,bool)
                for sign in (-1,1):
                    outside = (sign*across>16) & (sign*across<36)
                    votes = np.bincount(bins[outside],minlength=span)
                    crossing &= np.convolve(votes,np.ones(21),mode="same")>=10
                protect = np.zeros_like(tile)
                protect[py,px] = crossing[bins]
                near = cv.dilate(((labels==i)&(evidence>0)).astype(np.uint8),np.ones((7,7),np.uint8))
                result[region] |= tile & ~protect & (near>0) & (color>=np.median(color[sy,sx])-16) & (
                    lum>=np.median(lum[sy,sx])*.74)
    return result
