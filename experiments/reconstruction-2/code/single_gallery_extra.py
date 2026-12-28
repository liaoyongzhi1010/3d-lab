"""Re-evaluate the three existing wide-trajectory development examples separately."""
import sys, json
import wide15 as w
import single_fit as f
from single_key import fit
from single_target import fit as target_fit

def main(op):
    f.dev_paths=w.paths
    for n in range(3):
        k,b,d,a,gen,held=w.paths(n)
        f.check(b,a,gen,held)
        print(n,k,gen[-1],held,flush=True)
        if op=="prepare":f.prepare(n,False)
        if op=="fit":
            f.run(n,False,["B_60","C_60","D_60"])
            fit(n,False,["KBase","KHalf","KVideo","KBand"])
            target_fit(n,False)
if __name__=="__main__":main(sys.argv[1])
