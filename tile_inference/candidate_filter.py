"""Four-way local classifier. Only model proposals are queried at inference."""
import torch
from torch import nn
import numpy as np
import cv2 as cv

NAMES=['crack','joint','patch','other']
def model():
    blocks=[]
    channels=4
    for width in [16,24,40,64]:
        blocks += [nn.Conv2d(channels,width,3,2,1,bias=False),nn.BatchNorm2d(width),nn.SiLU(),
                   nn.Conv2d(width,width,3,1,1,bias=False),nn.BatchNorm2d(width),nn.SiLU()]
        channels=width
    return nn.Sequential(*blocks,nn.AdaptiveAvgPool2d(2),nn.Flatten(),nn.Dropout(.2),nn.Linear(256,4))

def features(t):
    gray=t.mean(1,keepdim=True)
    local=nn.functional.avg_pool2d(gray,11,1,5,count_include_pad=False)
    return torch.cat(((t-128)/65,(local-gray)/18),1)

@torch.inference_mode()
def classify(net,image,mask):
    # One centre on the proposal per occupied cell. Average neighbouring votes.
    h,w=mask.shape
    y,x=np.where(mask)
    ids=(y//12)*((w+11)//12)+x//12
    _,first,n=np.unique(ids,return_index=True,return_counts=True)
    order=np.argsort(ids,kind='stable')
    idx=order[np.cumsum(n)-1-n//2]
    centers=np.stack((y[idx],x[idx]),1)
    valid=cv.erode(image[:,:,3],np.ones((97,97),np.uint8),borderType=cv.BORDER_CONSTANT,borderValue=0)
    centers=centers[valid[tuple(centers.T)]>0]
    votes=np.zeros((h,w,4),np.float32)
    count=np.zeros((h,w),np.uint8)
    for start in range(0,len(centers),128):
        pts=centers[start:start+128]
        chips=np.stack([image[a-48:a+48,b-48:b+48,:3] for a,b in pts])
        t=features(torch.as_tensor(chips,device='cuda').permute(0,3,1,2).float())
        pred=(net(t).softmax(1)+net(t.transpose(2,3)).softmax(1))*.5
        for (a,b),p in zip(pts,pred.cpu().numpy()):
            votes[a-15:a+16,b-15:b+16]+=p
            count[a-15:a+16,b-15:b+16]+=1
    scores=votes[y,x]/np.maximum(count[y,x,None],1)
    return y,x,scores,count[y,x]

def decisions(mask,values,protected):
    y,x,scores,count=values
    label=np.zeros(mask.shape,np.uint8)
    label[y,x]=np.where(count>0,1+scores.argmax(1),0)
    reject=np.zeros_like(mask)
    reject[y,x]=(count>=2)&(scores[:,0]<.10)&(scores[:,1:].max(1)>.80)
    # Protect accepted cover fissures and transitions to high-confidence cracks.
    safe=protected.copy()
    safe[y,x]|=scores[:,0]>.6
    reject &= cv.dilate(safe.astype(np.uint8),np.ones((25,25),np.uint8))==0
    return reject,label


def straight_boundaries(image,mask,proposed):
    """Require a long physical edge and strong overlap with the rejected line."""
    gray=cv.cvtColor(image,cv.COLOR_BGRA2GRAY)
    output=np.zeros(mask.shape,np.uint8)
    detector=cv.createLineSegmentDetector()
    for y in range(0,len(gray),768):
        tile=gray[y:y+1024]
        if not proposed[y:y+1024].any():continue
        segments=detector.detect(tile)[0]
        if segments is None:continue
        for start,end in segments.reshape(-1,2,2):
            length=np.linalg.norm(end-start)
            if length<120:continue
            tangent=(end-start)/length
            normal=np.array([-tangent[1],tangent[0]])
            steps=np.linspace(start,end,int(length//3))
            grid=np.rint(steps[:,None]+np.arange(-7,8)[:,None]*normal).astype(int)
            xx,yy=grid.transpose(2,0,1)
            if min(xx.min(),yy.min())<0 or xx.max()>=tile.shape[1] or yy.max()>=len(tile):continue
            if proposed[yy+y,xx].any(1).mean()<.60:continue
            # Keep the ends where neighbouring cracks can meet a seam.
            a,b=np.rint([start+6*tangent,end-6*tangent]).astype(int)
            cv.line(output[y:y+1024],tuple(a),tuple(b),1,16)
    return mask & proposed & (output>0)
