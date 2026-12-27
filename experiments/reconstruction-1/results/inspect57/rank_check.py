"""Post-hoc diagnostic. No new weights, no change to the rendering or generator."""
import evaluate as e
def score(a,sd):
    return dict(rank=(e.rankdata(a)+e.rankdata(-sd)-1)/(2*len(a)))
if __name__=='__main__':
    e.extra_score=score
    save=e.save
    e.save=lambda file,rows:save('rank_'+file,rows)
    result=[r for g in ['dev','test','generation'] for r in e.evaluate(g)]
    e.save('summary.csv',result)
