"""Rebuild the six-view archive and the main plates, using local data only."""
import csv,subprocess
from pathlib import Path
def draw(*args):
    subprocess.run(['node','plates.cjs',*args],check=True)
for r in csv.DictReader(open('pairs.csv')):
    if r['group']=='previous':continue
    draw('trial',r['id']+'-'+r['seed'])
for sub in ['export','arms','selection','hands','vanish','count','bulbs']:draw(sub)
for name,ids in [
  ('raising','H17-42-5 H17-123-5 H17-2026-5'),('sticking','N30-42-5 N30-123-5 N30-2026-5'),
  ('tail','H07-42-2 H07-42-4 H07-42-5 H07-42-6'),('occlusion','H08-42-2 H08-42-4 H08-42-5'),
  ('robot','G09-42-2 G09-42-5 G09-42-6'),('arm-comparison','H17-42-2 H17-42-5 H20-2026-2 H20-2026-5'),
  ('tool2718','N24-2718-2 N24-2718-5'),('tool31415','N24-31415-2 N24-31415-5')]:
    draw('detail',name,*ids.split())
draw('maps','cause','H17-42-5','N30-42-5','N05-42-4')
draw('maps','tool2718','N24-2718-2','N24-2718-5')
draw('maps','lamp2718','N10-2718-2','N10-2718-5')
draw('maps','arms-map','H17-42-5','H17-123-5','H17-2026-5')
draw('maps','more-maps','N05-123-4','N30-2026-5','H20-2026-2')
draw('spot','missing','H20-2026-2','H20-2026-5','H20-2026-3','H20-2026-1')
draw('spot','realCases','G06-42-1','G06-42-5','G09-42-2','G09-42-5')
if Path('runs/N24-31415/K.json').exists():draw('five')
if Path('supplement/runs/H18-2026/K.json').exists():
    draw('selected')
    draw('detail','success','N26-2026-2','N26-2026-5')
    draw('detail','rake26','N28-2026-2','N28-2026-5')
    draw('sockets')
    draw('rake')
    draw('pre-add')
    draw('a-seeds')
    for i in ['N26','N28','H18']:draw('stack',i,'5')
    draw('detail','add123','N28-123-2','N28-123-5','N26-123-2','N26-123-5')
    draw('detail','angle','N28-42-2','N28-42-5','N26-42-2','N26-42-5')

if Path('contrast/runs/N03-5903/F.png').exists():
    for i in ['N10','N24','N03','H17']:draw('trial',i+'-5903')
    draw('count5903')
    draw('fresh','N10-5','N24-2','N24-5','H17-5','N03-5')
