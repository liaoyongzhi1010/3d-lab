"""Independent stress check. No training images from the new tracks during selection."""
from facade_review import *
from extend_fit import validate

def check(chosen):
    assert indices==[7,8]
    rows=load(reports/"reserve_check_scenes.csv")
    detail=[]
    for n in indices:
        k,b,d,a,gen,held=paths(n)
        assert len(held)==3 and set(held).isdisjoint(gen)
        validate(b,a,gen)
        other=b.parent.with_name("facade15-frontpoints-v1")/k
        for g,file in [("A",b/"A.json"),("video",b/"video/complete.json"),("points",other/"A.json"),("pc_video",other/"video/complete.json")]+[(h,d/h/"stats.json") for h in ["B","Ponly","Duo",chosen]]:
            row=json.loads(file.read_text())
            if g in ["B","Ponly","Duo",chosen]:assert [int(r["frame"]) for r in load(d/g/"trace.csv")]==plan(n)
            detail.append(dict(scene=k,group=g,steps=row.get("steps",0),seconds=row["seconds"],peak_MiB=row["peak_alloc_MiB"],added=row.get("added",0),sha=row.get("sha",row.get("sha256_inputs",""))))
        make_sheet("views"+str(n),chosen,[n])
    dump(reports/"reserve_cost.csv",detail)
    make_sheet("reserve_full",chosen,indices,True)
    allrows=rows+load(reports/"held_controls_scenes.csv")
    assert all(int(r["views"])==3 for r in allrows if r["view"]=="held")
    macro=[dict(**key,scenes=len(rs),views=sum(int(t["views"]) for t in rs),**avg(rs))
         for key,rs in cuts(allrows,["view","region","group"])]
    assert all(r["scenes"]==7 for r in macro)
    dump(reports/"combined_seven.csv",macro)
if __name__=="__main__":check(sys.argv[1])
