import unittest
import numpy as np
from pipeline import cameras, encode
from silhouettes import leave_one_out, iou


class GeometryTest(unittest.TestCase):
    def test_projection(self):
        v, k = cameras()
        np.testing.assert_allclose(k[:,0,0],367.0984,atol=0.001)
        for view in v:
            np.testing.assert_allclose(np.linalg.det(view[:3,:3]),1,atol=1e-5)
            np.testing.assert_allclose(view[:3,3],[0,0,2])
        centers=np.linalg.inv(v)[:,:3,3]
        np.testing.assert_allclose(np.degrees(np.arctan2(centers[:,1],centers[:,0]))%360,
                                   np.arange(30,360,60),atol=1e-4)
        np.testing.assert_allclose(np.degrees(np.arcsin(centers[:,2]/2)),[30,-20]*3,atol=1e-4)

    def test_grid(self):
        d=np.zeros((6,320,320),dtype='f')
        d[:,0,0]=np.arange(1,7)
        d[:,0,1]=7
        grid=np.asarray(encode(d,d>0,shared=True))
        self.assertEqual(grid.shape,(960,640,4))
        np.testing.assert_array_equal(grid[::320,::320,0].ravel(),[0,42,85,128,170,212])
        np.testing.assert_array_equal(grid[1,1],[0,0,0,0])
        np.testing.assert_array_equal(np.asarray(encode(d,d>0,True,True)),np.roll(grid,320,axis=0))

    def test_held_out(self):
        v,k=cameras(size=32)
        y,x=np.mgrid[:32,:32]
        disk=(x-15.5)**2+(y-15.5)**2<8**2
        masks=np.repeat(disk[None],6,axis=0)
        scores=leave_one_out(masks,v,k,resolution=64)
        self.assertGreater(min(scores),0.75)
        masks[0]=np.roll(disk,8,axis=1)
        self.assertLess(leave_one_out(masks,v,k,resolution=64)[0],scores[0])
        self.assertEqual(iou(disk,disk),1.0)


if __name__=='__main__':
    unittest.main()
