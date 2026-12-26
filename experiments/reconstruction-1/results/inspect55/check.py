from score import *
def check():
    t=np.zeros((40,80),bool);t[8:32,10:20]=t[8:32,55:67]=True
    m=t.copy()
    assert not bridges(m,t)[0].any()
    m[8:32,20:55]=1
    for a,b in [(m,t),(m.T,t.T)]:
        mask,n,r=bridges(a,b)
        assert n==31*24 and mask.sum()==n and (mask&b).sum()==0
    m[:,26]=0
    assert not bridges(m,t)[0].any()
    m[10,26]=1
    assert not bridges(m,t)[0].any()
    m[:,26]=1
    m[:,55:67]=False
    assert not bridges(m,t)[0].any()
    print('OK: intact gap, horizontal and vertical bridge, contour-only, tiny, unsupported endpoint')
if __name__=='__main__':check()
