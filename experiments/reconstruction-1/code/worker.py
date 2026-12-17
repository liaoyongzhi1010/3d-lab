from suite import *
def run_worker(worker,workers,split,arms):
    from silhouettes import evaluate
    import gc
    n=0
    while True:
        waiting=[]
        todo=[]
        for j,a in enumerate(jobs(split,arms)):
            if j%workers!=worker: continue
            if (a.dest/'mesh.json').exists() or (a.dest/'error.txt').exists(): continue
            if (a.dest/'generate.json').exists(): todo.append(a)
            else: waiting.append(a)
        if not todo:
            if not waiting or n>=240: return
            n+=1
            time.sleep(15)
            continue
        n=0
        for a in todo:
            try:
                a.fusion=48
                record(a,'mesh',mesh)
                metrics=evaluate(a.dest,a.gt,192)
                (a.dest/'silhouettes.json').write_text(json.dumps(metrics,indent=2))
            except Exception:
                (a.dest/'error.txt').write_text(traceback.format_exc())
                traceback.print_exc()
                torch.cuda.empty_cache()
            gc.collect()


if __name__=='__main__':
    run_worker(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4:])
