"""New GSO screening pool. Only seed 42 is used to select the tasks."""
from suite import DATA, ROOT, record, jobs, synth
import sys
from PIL import Image
from pathlib import Path

SPLIT='repairpool'
OUT=ROOT/'report/repair-v1'
OUT.mkdir(parents=True,exist_ok=True)
NEW=['GARDEN_SWING','HELICOPTER','BUILD_A_ROBOT','3D_Dollhouse_Swing','CAR_CARRIER_TRAIN',
     'Great_Dinos_Triceratops_Toy','DRAGON_W','BUNNY_RACER','DANCING_ALLIGATOR_zoWBjc0jbTs',
     '3D_Dollhouse_Lamp','DOLL_FAMILY','BUNNY_RATTLE']


def get_assets():
    from concurrent.futures import ThreadPoolExecutor,as_completed
    from gso import fetch
    from render_gso import prepare
    import json
    with ThreadPoolExecutor(3) as ex:
        tasks={ex.submit(fetch,(SPLIT,n)):n for n in NEW}
        for task in as_completed(tasks):
            n=tasks[task]
            try:
                h=task.result()
                row=dict(split=SPLIT,object_id=n,obj_sha256=h['model.obj'],texture_sha256=h['texture.png'])
                prepare(row)
                image=Image.open(DATA/SPLIT/n/'input.png')
                fg=image.crop(image.getchannel('A').getbbox())
                k=round(max(fg.size)/.65)
                ref=Image.new('RGBA',(k,k))
                ref.paste(fg,((k-fg.width)//2,(k-fg.height)//2))
                folder=ROOT/SPLIT/n
                folder.mkdir(exist_ok=True,parents=True)
                ref.save(folder/'reference.png')
                (folder/'ready.json').write_text(json.dumps(row))
            except Exception as err:
                print(n,str(err),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='assets':
        get_assets()
    if sys.argv[1]=='baseline':
        import time
        for _ in range(80):
            for a in jobs(SPLIT,['A']):
                if a.seed==42 and (a.out/'ready.json').exists():
                    record(a,'generate',synth)
            if len(list((ROOT/SPLIT).glob('*/A/42/generate.json')))==len(NEW):
                break
            time.sleep(3)
