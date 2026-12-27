"""Share the same evaluator for the geometry-frozen validation ablation."""
import os
import sys
import source_control_metrics as evaluator

if __name__ == "__main__":
    if os.environ.get("COLOR_ONLY") == "1":
        evaluator.OUT = evaluator.p.root/"results/color-control-v1"
        evaluator.REPORTS = evaluator.OUT/"reports"
    evaluator.evaluate(sys.argv[1], sys.argv[2:])
