"""Trace narrow branches near existing candidates using the trained outdoor filament CNN."""
import cv2 as cv
import torch
import numpy as np
from .filament import features


@torch.inference_mode()
def response(gray, seed, net):
    h,w=gray.shape
    prob=np.zeros_like(gray,np.uint8)
    windows=0
    for y in range(0,h,512):
        for x in range(0,w,512):
            a,b=max(0,y-32),max(0,x-32)
            if not seed[max(0,y-96):y+608,max(0,x-96):x+608].any():
                continue
            chip=gray[a:y+544,b:x+544]
            g=torch.as_tensor(chip.copy(),device="cuda",dtype=torch.float32)[None,None]
            # Two views, one with stronger local contrast and orthogonal texture.
            f=features(g)
            alt=f.clone()
            alt[:,0]*=1.4
            p=net(f).sigmoid()
            q=net(alt.transpose(2,3)).sigmoid().transpose(2,3)
            score=(.5*(p+q))[0,0,y-a:y-a+512,x-b:x-b+512]
            prob[y:y+512,x:x+512]=(score*255).round().byte().cpu().numpy()
            windows+=1
    return prob,windows


def recover(image,seed,blocked,frames,circles,net):
    gray=cv.cvtColor(image,cv.COLOR_BGRA2GRAY)
    prob,windows=response(gray,seed,net)
    forbidden=blocked.astype(np.uint8)
    # High-contrast relief and wide slots on gratings, speed bumps and debris
    # often touch a segmentation. Limit the auxiliary pass to thin responses.
    smoothed=cv.GaussianBlur(gray,(5,5),1.2)
    contrast=cv.morphologyEx(smoothed,cv.MORPH_GRADIENT,np.ones((15,15),np.uint8))
    wide=cv.morphologyEx((prob>=38).astype(np.uint8),cv.MORPH_OPEN,
                         cv.getStructuringElement(cv.MORPH_ELLIPSE,(11,11)))
    forbidden |= wide
    forbidden |= cv.dilate((cv.blur(contrast,(21,21))>77).astype(np.uint8),np.ones((25,25),np.uint8))
    for frame in frames:
        cv.fillPoly(forbidden,[np.asarray(frame,np.int32)],1)
    for x,y,r in circles:
        cv.circle(forbidden,(x,y),r+40,1,-1)
    for frame in frames:
        cv.polylines(forbidden,[np.asarray(frame,np.int32)],True,1,110)
    allowed=(cv.dilate(forbidden,np.ones((17,17),np.uint8))==0)
    allowed &= cv.erode(image[:,:,3],np.ones((35,35),np.uint8),borderType=cv.BORDER_CONSTANT,borderValue=0)>0
    near=cv.dilate(seed.astype(np.uint8),np.ones((193,193),np.uint8))
    allowed &= near>0
    weak=(prob>=38)&allowed
    support=(prob>=145)&allowed
    anchor=cv.dilate(seed.astype(np.uint8),np.ones((13,13),np.uint8))>0
    # Small gaps group evidence for scoring only. Never paint the grouping dilation.
    groups=cv.dilate(weak.astype(np.uint8),np.ones((7,7),np.uint8))
    n,labels,stats,_=cv.connectedComponentsWithStats(groups)
    added=np.zeros_like(seed)
    for i,(x,y,w,h,size) in enumerate(stats[1:],1):
        if max(w,h)<36 or size<150:
            continue
        sl=np.s_[y:y+h,x:x+w]
        core=(labels[sl]==i)&support[sl]
        if core.sum()<40 or (core&anchor[sl]).sum()<8:
            continue
        # Avoid widening the original segmentation or adding isolated surface specks.
        keep=(labels[sl]==i)&weak[sl]
        yy,xx=np.where(core)
        if len(xx)>10:
            _,(a,b),_=cv.minAreaRect(np.stack([xx,yy],1).astype(np.float32))
            if min(a,b)<6 and max(a,b)>90:
                continue
        extension=keep&~seed[sl]
        if (extension&~anchor[sl]).sum()<18:
            continue
        added[sl]|=extension
    # Remove very small islands before attempting to join endpoints.
    n,lab,stats,_=cv.connectedComponentsWithStats(added.astype(np.uint8))
    valid=stats[:,4]>=10
    valid[0]=False
    added=valid[lab]
    del groups,labels,lab
    links=link_fragments(gray,seed,added,allowed,prob)
    return added|links,windows


def link_fragments(gray,seed,added,allowed,prob):
    """Connect distinct fragments only along a dark, narrow, supported path."""
    from scipy.spatial import cKDTree
    base=seed|added
    links=np.zeros_like(seed)
    n,lab,stats,_=cv.connectedComponentsWithStats(base.astype(np.uint8))
    pairs=set()
    for i in np.unique(lab[added]):
        x,y,w,h,area=stats[i]
        if area<24:
            continue
        y0,x0=max(0,y-62),max(0,x-62)
        sl=np.s_[y0:y+h+62,x0:x+w+62]
        local=lab[sl]
        src=np.argwhere((local==i)&added[sl])
        dst=np.argwhere((local!=i)&(local!=0))
        if not len(dst):
            continue
        d,k=cKDTree(dst).query(src,distance_upper_bound=60)
        for j in np.argsort(d):
            if not np.isfinite(d[j]):
                break
            other=local[tuple(dst[k[j]])]
            pair=tuple(sorted((i,other)))
            if stats[other,4]<24 or pair in pairs:
                continue
            pairs.add(pair)
            start=src[j]+[y0,x0]
            end=dst[k[j]]+[y0,x0]
            path=trace(gray,prob,allowed,start,end)
            if path is not None:
                links[tuple(path.T)]=True
    return links&~seed


def trace(gray,prob,allowed,start,end):
    length=int(np.ceil(np.linalg.norm(end-start)))
    axis=(end-start)/np.linalg.norm(end-start)
    normal=np.array([-axis[1],axis[0]])
    center=np.linspace(start,end,length+1)
    offsets=np.arange(-14,15)
    points=np.rint(center[:,None,:]+offsets[None,:,None]*normal).astype(int)
    if (points<0).any() or (points>=gray.shape).any():
        return None
    strip=gray[tuple(points.transpose(2,0,1))].astype(np.float32)
    smooth=cv.GaussianBlur(strip,(3,3),.8)
    ridge=np.minimum(smooth[:,:-12],smooth[:,12:])-smooth[:,6:-6]
    samples=points[:,6:-6]
    index=tuple(samples.transpose(2,0,1))
    strong=prob[index]/255
    cost=np.clip(1-ridge/18,0,2)-.6*strong+.035*np.abs(offsets[6:-6])
    cost[~allowed[index]]=np.inf
    best=np.full(17,np.inf)
    best[8]=cost[0,8]
    history=[]
    for row in cost[1:]:
        padded=np.pad(best,1,constant_values=np.inf)
        steps=np.stack((padded[:-2]+.32,best,padded[2:]+.32))
        history.append(steps.argmin(0)-1)
        best=row+steps.min(0)
    if not np.isfinite(best[8]):
        return None
    cols=[8]
    for direction in reversed(history):
        cols.append(cols[-1]+direction[cols[-1]])
    idx=np.arange(len(samples)),cols[::-1]
    evidence=(ridge[idx]>5)|(strong[idx]>.2)
    if evidence.mean()<.64 or (length>8 and np.convolve(evidence,np.ones(8),'valid').min()==0):
        return None
    path=samples[idx]
    # Diagonal rounding can skip one pixel. Require valid support there too.
    mids=(path[1:]+path[:-1])//2
    path=np.vstack([path,mids[np.max(np.abs(np.diff(path,axis=0)),axis=1)>1]])
    return path if allowed[tuple(path.T)].all() else None
