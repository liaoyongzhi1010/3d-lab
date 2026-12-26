"""Run one resumable chapter 3 GPU job at a time. Yield the device to any other CUDA process."""
import subprocess as sp, sys, time, os, signal
def pids():
    s=sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=10)
    return {int(x) for x in s.split()}
def run():
    while True:
        wait=0
        while pids():
            if wait%12==0:print('Other GPU activity, waiting.',flush=True)
            time.sleep(5);wait+=1
        time.sleep(2)
        if pids():continue
        child=sp.Popen(sys.argv[1:])
        try:
            while child.poll() is None:
                other=pids()-{child.pid}
                if other:
                    print('Yielding GPU, only stopping current child',child.pid,flush=True)
                    child.terminate()
                    child.wait()
                    break
                time.sleep(.6)
            else:return child.returncode
        finally:
            if child.poll() is None:child.terminate();child.wait()
if __name__=='__main__':sys.exit(run())
