"""Materialize links for the offline gallery from verified archived sources."""
from assess83 import *
import shutil
for r in read(base/'plan.json'):
    k=r['id']+'-'+str(r['seed']); dest=root/'compare'/k
    dest.mkdir(exist_ok=True,parents=True)
    for arm in ('F','A','GT','input'):
        p=archive/r[arm][0] if arm in ('F','A') else archive/'inspect65/bases'/r['id']/(arm+'.png')
        if arm in ('F','A'):assert sha(p)==r[arm][1]
        shutil.copyfile(p,dest/(arm+'.png'))
