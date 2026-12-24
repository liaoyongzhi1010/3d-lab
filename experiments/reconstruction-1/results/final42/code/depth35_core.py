# Replay subset from depth35_core.py
from pathlib import Path
import torch,numpy as np,sys,time,math,json,hashlib
from PIL import Image
from pipeline import LAB,cameras,encode,ANGLES,seed_all
from gsplat import rasterization
def ft(a):return torch.as_tensor(a,dtype=torch.float32,device='cuda')
def raster(params,e,k,w):
    xyz,q,s,o=params
    z,a,_=rasterization(xyz.contiguous(),q.contiguous(),s.contiguous(),o.flatten().contiguous(),torch.zeros_like(xyz),e.contiguous(),k.contiguous(),w,w,render_mode='ED',near_plane=.05,far_plane=10.)
    return z[...,0],a[...,0]
def ref_cam(w):
    return ft([[[0,1,0,0],[0,0,-1,0],[-1,0,0,2],[0,0,0,1]]]),ft(cameras(size=w)[1][:1])
