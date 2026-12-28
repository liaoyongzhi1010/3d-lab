from common import *
for i in read('pool.json'):
    g=i.startswith('g')
    src=root.parent/('real38' if g else 'real37')/i
    b=base(i);b.mkdir(parents=True,exist_ok=True)
    meta=read(src/'source.json')
    assert meta['sha_input']==sha(src/'input.png')==read(src/'calibration.json')['input']
    for f in ['input.png','raw.png','raw.npz','calibration.json']+([] if g else ['photo.jpg']):copy(src/f,b/f)
    copy(src/'input.png',b/'reference.png')
    with np.load(b/'raw.npz') as ar:
        assert ar['depth'].shape==(6,320,320)
        assert np.array_equal(ar['depth']>0,grid(np.array(Image.open(b/'raw.png').convert('RGBA'))[...,3])>127)
    dump(b/'depth.json',dict(archive=sha(b/'raw.npz'),sha=sha(b/'raw.png'),from_archive=src.parent.name))
    dump(b/'source.json',dict(meta,id=i,object=meta.get('source',meta.get('archive')),input_sha=sha(b/'input.png'),reference_sha=sha(b/'reference.png'),collection='GSO' if g else 'YCB'))
    for n in [42,123,777]:
        a=src/f'A{n}.json'
        if a.exists():
            row=read(a)
            assert row['arm']=='A' and row['steps']==36 and row['seed']==n and row['reference']==sha(b/'input.png') and row['rgb']==sha(a.with_suffix('.png'))
            for f in [a,a.with_suffix('.png')]:copy(f,b/f.name)
    print('ready',i,flush=True)
for batch in read('plan.json'):
    for i,n in items(batch):stage(i,n)
