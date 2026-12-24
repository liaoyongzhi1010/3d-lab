# Replay subset from mv41_base.py
import os,sys,json,csv,hashlib,shutil,time
from pathlib import Path
from PIL import Image
import numpy as np
LAB=Path(os.environ['LAB'])
R=LAB/'results/pilot-v1'
D=Path(os.environ.get('MV41',R/'report/mv41'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def dump(p,v):
    t=p.with_suffix('.tmpjson')
    t.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
    t.replace(p)
def grid(img):return np.array(Image.open(img).convert('RGB')).reshape(3,320,2,320,3).transpose(0,2,1,3,4).reshape(6,320,320,3)
def pack(x):return Image.fromarray(np.asarray(x).reshape(3,2,320,320,3).transpose(0,2,1,3,4).reshape(960,640,3))
