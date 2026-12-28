"""Additional real scans plus the original diagnostic trio. GT is staged in a separate process."""
from common import *
from ch42_stage import stage as stage_archive
import csv
def metadata(b):
    ref=read(b/'source.json')
    assert sha(b/'input.png')==ref['input_sha'] and sha(b/'reference.png')==ref['reference_sha']
def prepare():
    for i,n in items('scans'):
        if n==42:
            stage_archive(i);b=base(i)
            metadata(b)
            r=read(b/'source.json');dump(b/'source.json',dict(r,collection='GSO'))
            index=root.parent/'check01/pool/inventory.csv'
            for row in csv.DictReader(index.open()):
                if (row['object'],row['split'])!=(r['object'],r['split']):continue
                k=int(row['seed'])
                if (i,k) not in items('scans') or k==42:continue
                if row['steps']!='36' or row['reference']!=r['reference_sha'] or row['source']!=r['input_sha']:continue
                src=root.parent.parent/r['split']/r['object']/'A'/str(k)/'views.png'
                if not src.is_file() or sha(src)!=row['sha']:continue
                copy(src,b/f'A{k}.png')
                dump(b/f'A{k}.json',dict(arm='A',seed=k,steps=36,reference=row['reference'],rgb=row['sha'],archive=row['ID']))
    for i,n in items('counts'):
        b=base(i);b.mkdir(exist_ok=True,parents=True)
        old=pre/i
        if n==42:
            for f in ['input.png','reference.png','raw.png']:copy(old/f,b/f)
            metadata_old=read(old/'source.json')
            dump(b/'source.json',dict(metadata_old,collection='synthetic'))
            metadata(b)
            p=root.parent/'inspect57'/'gen'/i/'confidence.npz'
            assert sha(p)==read(p.with_name('record.json'))['result']
            with np.load(p) as z:np.savez_compressed(b/'raw.npz',depth=z['tgs'])
            dump(b/'depth.json',dict(archive=sha(b/'raw.npz'),sha=sha(b/'raw.png'),original=sha(p)))
        d=stage(i,n)
        previous=root.parent/'inspect58'
        files={'A':old,'F':old,'K':previous/'confirm'/i} if n==42 else {'A':previous/'extra'/d.name,'F':previous/'extra'/d.name,'K':previous/'repeatK'/d.name}
        for arm,src in files.items():
            if not (src/(arm+'.json')).exists():
                assert i=='X106' and n!=42
                continue
            for ext in ['png','json']:copy(src/(arm+'.'+ext),d/(arm+'.'+ext))
            rec=read(d/(arm+'.json'))
            assert rec['rgb']==sha(d/(arm+'.png')) and rec['seed']==n
            assert rec['reference']==sha(d/'reference.png') and rec['steps']==36
            if arm!='A':assert rec['depth']==sha(d/'raw.png')
            if arm=='K':copy(src/'strength.npy',d/'prior.npy')
def depth():
    import torch
    from real37_geometry import predict,project,ft,model_tgs
    assert 'A6000' in torch.cuda.get_device_name()
    torch.cuda.set_per_process_memory_fraction(.255)
    net=model_tgs()
    for i,n in items('scans'):
        if n!=42:continue
        b=base(i)
        if (b/'depth.json').exists():continue
        im=Image.open(b/'input.png').convert('RGBA')
        p=predict(net,im);mask=ft(np.asarray(im.getchannel('A'),dtype='f')/255)
        project(b,'raw',p,mask)
        dump(b/'depth.json',dict(archive=sha(b/'raw.npz'),sha=sha(b/'raw.png'),input=sha(b/'input.png'),device=torch.cuda.get_device_name()))
def truth():
    from mv41_gt import target
    for i,n in items('scans')+items('counts'):
        if n!=42:continue
        t=root/'truth'/i;t.mkdir(exist_ok=True,parents=True)
        if i in ('X112','X215','X124','X230'):
            for f in ['source.json','input.png']:copy(base(i)/f,t/f)
            import mv41_gt
            mv41_gt.D=root/'truth'
            target(i)
        else:copy(pre/i/'GT.png',t/'GT.png')
        print('checked GT',i,flush=True)
if __name__=='__main__':{'prepare':prepare,'depth':depth,'truth':truth}[sys.argv[1]]()
