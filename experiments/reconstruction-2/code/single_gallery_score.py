"""Independent diagnostic table for the three previously viewed wide-angle examples."""
from single_score import ev,prepare_eval,dump,fit,rep
from wide15 import paths
fit.dev_paths=paths
ev.ref=fit.root/"data/evaluation/wide15-v1"
groups=["B_60","C_60","D_60","KBase_60","KHalf_60","KBand_60","KVideo_60","KTarget_60"]
if __name__=="__main__":
    costs=prepare_eval(False,[0,1,2],groups)
    dump(rep/"held_extra_cost.csv",costs)
    ev.score("held_extra",["A"]+groups)
