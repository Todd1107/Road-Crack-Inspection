"""Local V3 proposal scoring in native coordinates."""
import torch
from torch import nn
from torch.nn import functional as F
import cv2 as cv
import numpy as np

def network():
    parts=[]
    channels=5
    for w in [16,24,32,48]:
        parts.extend([nn.Conv2d(channels,w,3,2,1,bias=False),nn.BatchNorm2d(w),nn.SiLU(),
                      nn.Conv2d(w,w,3,1,1,bias=False),nn.BatchNorm2d(w),nn.SiLU()])
        channels=w
    return nn.Sequential(*parts,nn.AdaptiveAvgPool2d(3),nn.Flatten(),nn.Dropout(.30),nn.Linear(432,4))

def inputs(t):
    color=t[:,:3].float()
    gray=color.mean(1,keepdim=True)
    local=F.avg_pool2d(gray,13,1,6,count_include_pad=False)
    return torch.cat([(color-128)/65,(local-gray)/20,t[:,3:4].float()/255],1)

@torch.inference_mode()
def score(net,t):
    x=inputs(t)
    return torch.stack([net(x.rot90(i,(2,3))).softmax(1) for i in range(4)]).mean(0)

@torch.inference_mode()
def field(net,img,mask):
    y,x=np.where(mask)
    uid=(y//10)*((mask.shape[1]+9)//10)+x//10
    _,counts=np.unique(uid,return_counts=True)
    ix=np.argsort(uid,kind='stable')[np.cumsum(counts)-1-counts//2]
    valid=cv.erode(img[:,:,3],np.ones((129,129),np.uint8),borderType=cv.BORDER_CONSTANT,borderValue=0)
    ix=ix[valid[y[ix],x[ix]]>0]
    points=np.stack((y[ix],x[ix]),1)
    votes=np.zeros((*mask.shape,4),np.float32)
    count=np.zeros_like(mask,np.uint8)
    for b in range(0,len(points),96):
        subset=points[b:b+96]
        crops=[]
        for a,c in subset:
            sl=np.s_[a-64:a+64,c-64:c+64]
            crops.append(np.dstack((img[sl][:,:,:3],mask[sl].astype(np.uint8)*255)))
        probs=score(net,torch.as_tensor(np.stack(crops),device='cuda').permute(0,3,1,2)).cpu().numpy()
        for (a,c),p in zip(subset,probs):
            votes[a-12:a+13,c-12:c+13]+=p
            count[a-12:a+13,c-12:c+13]+=1
    return votes[y,x]/np.maximum(count[y,x,None],1),count[y,x]
