"""Fresh interpreter after a GPU handoff. Child checks guard again before .to('cuda')."""
from guard import *
def run():
    end=time.monotonic()+21600
    while time.monotonic()<end:
        c=sp.Popen(sys.argv[1:])
        try:
            while c.poll() is None:
                active=c.pid in {int(v) for v in query('--query-compute-apps=pid').split()}
                if active and unsafe(c.pid):
                    print('Yield GPU, stop chapter 3 child only',c.pid,flush=True)
                    break
                time.sleep(.55)
            else:return c.returncode
        finally:
            if c.poll() is None:
                c.terminate()
                try:c.wait(8)
                except sp.TimeoutExpired:c.kill();c.wait()
    return 75
if __name__=='__main__':sys.exit(run())
