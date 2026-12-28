from robust import *
ids="X214 H17 H07 H02 X212 X162 G09 X106 X082 N24 R00 X210".split()
end=time.monotonic()+7200
while time.monotonic()<end:
    for i in ids:
        d=Path('cases')/i
        if (d/'gaussian.json').exists() and not (d/'robust.json').exists():
            evaluate(d)
    if all((Path('cases')/i/'robust.json').exists() for i in ids):
        print('COMPLETED');break
    time.sleep(8)
