"""Independent image evidence for screening V3 proposals."""
import cv2 as cv
import numpy as np

def straight(gray,mask):
    out=np.zeros_like(gray)
    g=cv.GaussianBlur(gray,(5,5),1)
    for y in range(0,len(gray),768):
        tile=mask[y:y+1152].astype(np.uint8)
        if tile.sum()<300:continue
        lines=cv.HoughLinesP(tile,1,np.pi/360,110,minLineLength=190,maxLineGap=10)
        if lines is None:continue
        for a,b,c,d in lines.reshape(-1,4):
            v=np.array([c-a,d-b],float)
            length=np.linalg.norm(v)
            t=v/length
            normal=np.array([-t[1],t[0]])
            pts=np.linspace([a,y+b],[c,y+d],int(length/3))
            grid=np.rint(pts[:,None]+np.arange(-14,15)[:,None]*normal).astype(int)
            xx,yy=grid.transpose(2,0,1)
            if min(xx.min(),yy.min())<0 or xx.max()>=g.shape[1] or yy.max()>=len(g):continue
            prof=g[yy,xx].astype(float)
            lo=prof[:,6:23].argmin(1)+6
            contrast=np.minimum(prof[:,:5].mean(1),prof[:,-5:].mean(1))-prof[np.arange(len(lo)),lo]
            strong=contrast>=12
            if strong.mean()<.82:continue
            s=np.linspace(0,1,len(lo))
            fit=np.polyfit(s[strong],lo[strong]-14,1)
            diff=lo-14-np.polyval(fit,s)
            if (strong&(abs(diff)<=2.0)).mean()<.78:continue
            p,q=np.rint(pts[[0,-1]]+np.polyval(fit,[0,1])[:,None]*normal+[t*8,-t*8]).astype(int)
            cv.line(out,tuple(p),tuple(q),1,16)
    return out>0

def screen(img,mask,p,n,protected):
    gray=cv.cvtColor(img,cv.COLOR_BGRA2GRAY)
    line=straight(gray,mask)
    b,g,r=cv.split(cv.blur(img[:,:,:3],(9,9)))
    yellow=((r.astype(np.int16)-b>30)&(g.astype(np.int16)-b>12)&(r>178)&(g>150))
    yellow=cv.morphologyEx(yellow.astype(np.uint8),cv.MORPH_OPEN,np.ones((9,9),np.uint8))
    # Faded yellow must still form a sustained bright band, not isolated leaves.
    bands=cv.morphologyEx(yellow,cv.MORPH_CLOSE,np.ones((15,15),np.uint8))
    _,ids,stats,_=cv.connectedComponentsWithStats(bands)
    ok=(stats[:,4]>1800)&(stats[:,2:4].max(1)>110)
    ok[0]=False
    # A yellow road surface is not a painted stripe. Require nearby neutral
    # pavement as well as an actual luminance step across the colour edge.
    neutral=((np.abs(r.astype(np.int16)-b)<18)&(r<165)&(img[:,:,3]>0))
    adjacent=cv.dilate(neutral.astype(np.uint8),np.ones((39,39),np.uint8))>0
    paint=cv.dilate((ok[ids]&adjacent).astype(np.uint8),np.ones((27,27),np.uint8))>0
    # Low confidence or conflicting votes always go to manual review.
    safe=cv.dilate(protected.astype(np.uint8),np.ones((21,21),np.uint8))>0
    direct=np.zeros_like(mask)
    direct[mask]=(n>=2)&(p[:,0]<.20)&(p[:,1:].max(1)>.50)
    reject=np.zeros_like(mask)
    reject[mask]=(n>=2)&(p[:,0]<.25)&((line[mask]&(p[:,1]>.35))|paint[mask])
    # Only prune tiny remnants surrounded by a screened boundary.
    reject &= ~safe
    _,ids,stats,_=cv.connectedComponentsWithStats((mask&~reject).astype(np.uint8))
    small=stats[:,4]<32
    small[0]=False
    reject |= small[ids]&line&(cv.dilate(reject.astype(np.uint8),np.ones((15,15),np.uint8))>0)
    return direct,reject&~safe,line,paint
