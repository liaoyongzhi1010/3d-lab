"""Source scores, image-level audit and timing summaries on server; no optimization."""
from key20_final import *
from region500_metrics import read,tensor,structural_similarity,lpips,avg
from PIL import Image
@torch.no_grad()
def extra():
    torch.set_num_threads(3)
    net=lpips.LPIPS(net='alex',version='0.1',verbose=False).cpu().eval()
    data=[]
    for r in cf.sel():
        folder=base/r['scene']
        gt=read(folder/'sweep/source.png')
        for g in controls+list(methods()):
            im=read(folder/(g+'_0.png'))
            s=structural_similarity(gt,im,channel_axis=-1,data_range=255,gaussian_weights=True,sigma=1.5,use_sample_covariance=False)
            data.append(dict(scene=r['scene'],view='source',group=g,region='full',psnr=10*np.log10(255**2/np.square(im.astype(float)-gt).mean()),ssim=s,lpips=net(tensor(im),tensor(gt)).item()))
    dump(base/'structure_source.csv',data)
    dump(base/'structure_source_macro.csv',[dict(**key,scenes=len(rs),**avg(rs)) for key,rs in cuts(data,['view','region','group'])])
def costs():
    cost=[row for title in ['dev','review','structure'] for row in table(base/(title+'_timing.csv'))]
    arrays=[]
    assert len(cost)==19*(3+len(sw.groups)+len(methods()))
    for key,rs in cuts(cost,['group']):
        values=[float(r['seconds']) for r in rs]
        shared=[float(r['shared_seconds'] or 0) for r in rs]
        counts=[int(r['added'] or 0) for r in rs]
        arrays.append(dict(**key,n=len(rs),min_s=min(values),max_s=max(values),median_s=np.median(values),median_shared_s=np.median(shared),
                      peak_alloc_MiB=max(float(r['peak_alloc_MiB']) for r in rs),min_added=min(counts),max_added=max(counts)))
    dump(base/'time_summary.csv',arrays)
def verifyall():
    get()
    for key in ['training','review','structure','check18']:
        n=dict(training=4,review=9,structure=6,check18=6)[key]
        for r in table(base/(key+'_macro.csv')):
            assert all(np.isfinite(float(r[m])) for m in ('psnr','ssim','lpips'))
            if r['view']=='outer' and r['region']=='unseen':assert int(r['scenes'])==n
        data=table(base/(key+'_views.csv'))
        for _,rs in cuts(data,['scene','view','region','frame']):
            assert set(r['group'] for r in rs)==set(controls+list(methods()))
            assert len({r['pixels'] for r in rs})==1
    for split in ['dev','review','structure']:
        assert (base/(split+'_complete')).read_text()==digestfile(lock)
        for r in track(split):
            folder=base/r['scene']
            if split=='dev':assert digestfile(folder/'Short.png')==digestfile(folder/'Ours.png')
            assert r['frame']>0
            assert finished(r)
    for g in ['Key','Ours']:
        n=0
        for part in ['dev','fresh','extra','test']:
            for row in table(base/f'album_{part}_{g}.csv'):
                name=row['name']
                folder=base/row['scene']
                if part=='extra':folder=folder/'second'
                assert digestfile(folder/(g+'.png'))==row['render_sha']
                assert digestfile(folder/'W.png')==row['baseline_sha']
                for suf in ['','_strip','_sm','_strip_sm']:Image.open(base/'plates'/(name+suf+'.jpg')).verify()
                n+=1
        assert n==25
    print('verified 19 unique scenes; 25 paired views; 14 groups; 2 sets of 25 plates; matched masks and camera identity checked.')
if __name__=='__main__':
    extra()
    costs()
    verifyall()

