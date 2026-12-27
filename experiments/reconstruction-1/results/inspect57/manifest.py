"""Hash the portable archive. Full-precision array digests are tracked separately."""
import hashlib,sys
from pathlib import Path
files=[]
for p in sorted(Path('.').rglob('*')):
    if not p.is_file() or p.name in ['manifest.sha256','.DS_Store'] or p.suffix in ['.npz','.log','.pyc']:continue
    if '--initial' in sys.argv and p.name in ['score_D.json','D.json','D.png','before-direct.sha256']:continue
    files.append(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p))
Path('manifest.sha256').write_text('\n'.join(files)+'\n')
print(len(files),'portable files + manifest')
