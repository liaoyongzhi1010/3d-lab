"""Retain the foreground, replace each tile's non-transparent intensity by its rounded mean."""
import gen84 as g
pipe=g.preload(True)
for r in g.read('flat-plan.json'):g.run(pipe,r['id'],r['seed'],r,'FL')
