from robust import *
ids="H19 H20 X216 X217 X211 X206 X174 G06 G08 N05 N30 N18 N04 N10 N12 N01 H04 H14 N03 X080 N15 H15 H08 T10 R09 R12 R05 R03".split()
end=time.monotonic()+7200
while time.monotonic()<end:
    for i in ids:
        d=Path('cases')/i
        if (d/'gaussian.json').exists() and not (d/'robust.json').exists():
            evaluate(d)
    if all((Path('cases')/i/'robust.json').exists() for i in ids):
        print('COMPLETED');break
    time.sleep(8)
