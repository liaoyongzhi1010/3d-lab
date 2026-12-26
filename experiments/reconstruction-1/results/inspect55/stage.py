"""Copy only the inputs for the locked evaluation. No target data."""
from mv41_base import *
root=LAB/'datasets/pilot-v1'
for i,row in read(Path('test.json')).items():
    d=Path('data')/i;d.mkdir(exist_ok=True,parents=True)
    if i[0]=='G':src=root/row['path']
    elif i[0]=='H':src=Path(os.environ['PREV'])/i
    else:src=R/'report/check01/new'/i
    p=src/'input.png'
    if i[0]=='H':assert read(src/'source.json')['input_sha']==sha(p)
    if i[0]=='N':assert read(src/'record.json')['source']==sha(p)
    assert Image.open(p).size==(640,640) and Image.open(p).mode=='RGBA',i
    shutil.copyfile(p,d/'input.png')
    dump(d/'origin.json',dict(id=i,path=str(p.relative_to(LAB)),input=sha(p)))
print('ready:',len(read(Path('test.json'))))
