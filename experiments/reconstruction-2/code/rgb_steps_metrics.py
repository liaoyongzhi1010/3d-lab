"""Compare B against its own 100-step checkpoint. Run offline on the remote CPU."""
import csv
import json
import sys
from rgb_percept_metrics import REPORTS, evaluate, dump, CHECKPOINTS, ROOT, cases, digest

out = REPORTS / "steps"


def load_csv(f):
    with f.open() as fd:
        return list(csv.DictReader(fd))


def check(step):
    for c in cases:
        folder = ROOT/c/"B"
        meta = json.loads((folder/"manifest.json").read_text())
        assert meta["group"] == "B" and meta["gaussians"] == 442368
        assert meta["video_weight"] == .5 and meta["ssim"] == .2
        assert meta["seed"] == 123 and meta["loss"] == meta["source_loss"]
        assert meta == json.loads((REPORTS/f"{c}-B.json").read_text())
        last = []
        for n in CHECKPOINTS:
            if n > step:
                break
            sub = folder/str(n)
            trace = load_csv(sub/"trace.csv")
            assert trace[:len(last)] == last and len(trace) == n
            assert [int(x["step"]) for x in trace] == list(range(1,n+1))
            assert [int(x["frame"]) for x in trace] == meta["schedule"][:n]
            last = trace
        print(c, step, "schedule and trace verified", flush=True)


def table(step):
    active = [n for n in CHECKPOINTS if n <= step]
    for file in ["per_view","holdout","macro","source","endpoint","video_fit","cost"]:
        rows = []
        for n in active:
            f = out/str(n)/(file+".csv")
            data = load_csv(f)
            if n == 100:
                prev = load_csv(REPORTS/"100"/f.name)
                assert data == [r for r in prev if r.get("model",r.get("group")) not in ("C","D")]
            for row in data:
                m = row.get("model",row.get("group"))
                if m in ("A","video"):
                    if n != 100:
                        continue
                    row["step"] = "0" if m=="A" else ""
                rows.append(row)
        dump(out/(file+".csv"), rows)
    print("Tables through",step,flush=True)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        n = int(arg)
        assert n in CHECKPOINTS
        check(n)
        evaluate(n,groups=["B"],reports=out)
        table(n)
