"""Independent CPU-only recomputation of the J and K controls from the baseline preview."""
from common import *
from variants import prep
import tempfile
for z in ('first','repeat','scans','counts'):
    for i,n in items(z):
        src=trial(i,n)
        with tempfile.TemporaryDirectory(dir=root) as td:
            d=Path(td)
            for name in ('raw.png','A.png','A.json'):copy(src/name,d/name)
            for tag in ('','J-'):
                prep(i,n,d,tag=='')
                assert sha(d/(tag+'strength.npy'))==sha(src/(tag+'strength.npy'))==read(src/(tag+'mask.json'))['strength']
                assert read(d/(tag+'mask.json'))['gaps']==read(src/(tag+'mask.json'))['gaps']
            print(src.name,'verified')
