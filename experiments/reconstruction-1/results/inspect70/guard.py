"""Yield on new CUDA activity. Stop only our direct child; resume from complete JSON markers."""
import subprocess as sp,sys,time,os,signal
from pathlib import Path
def query(flag):
    return sp.check_output(['nvidia-smi',flag,'--format=csv,noheader,nounits'],text=True,timeout=8).strip()
def unsafe(child=None):
    # Portable version waits for every other CUDA process.
    pids={int(v) for v in query('--query-compute-apps=pid').split()}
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
