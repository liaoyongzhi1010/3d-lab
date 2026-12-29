"""Yield on new CUDA activity. Stop only our direct child; resume from complete JSON markers."""
import subprocess as sp,sys,time,os,signal
from pathlib import Path
# Existing non-chapter jobs manually identified on this host. Never whitelist a new process.
existing=set(int(v) for v in os.environ.get('EXISTING_OTHER_PIDS','').split())
def query(flag):
    return sp.check_output(['nvidia-smi',flag,'--format=csv,noheader,nounits'],text=True,timeout=8).strip()
def unsafe(child=None):
    # Existing shared-service workers can be recycled. Allow only workers
    # using an identical executable name to an existing service, outside this project.
    rows=[s.split(', ',2) for s in query('--query-compute-apps=pid,used_memory,process_name').splitlines()]
    pids={int(t[0]) for t in rows}
    # Account for restarts of the verified unrelated service only. Never include
    # a job from chapter 4 or another user/path in this exception.
    for pid,mem,name in rows:
        if name=='/dev/shm/rayrank_yiming/grasppanda/bin/python' and mem.isdigit() and int(mem)<=12500:
            try:
                if Path('/proc',pid).stat().st_uid==1001 and os.getuid()!=1001:
                    pids.discard(int(pid))
            except OSError:pass
    free=int(query('--query-gpu=memory.free').splitlines()[0])
    return (pids-{child}) or free<(14000 if child else 25000)
def main():
    end=time.monotonic()+21600
    while time.monotonic()<end:
        if unsafe():
            print('Waiting for other GPU processes or free memory.',flush=True)
            time.sleep(1.5);continue
        time.sleep(.7)
        if unsafe():continue
        c=sp.Popen(sys.argv[1:])
        try:
            while c.poll() is None:
                if unsafe(c.pid):
                    print('Yield GPU, stop chapter 3 child only',c.pid,flush=True)
                    break
                time.sleep(.65)
            else:return c.returncode
        finally:
            if c.poll() is None:
                c.terminate()
                try:c.wait(6)
                except sp.TimeoutExpired:c.kill();c.wait()
    return 75
if __name__=='__main__':sys.exit(main())
