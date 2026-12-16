"""Four-dimensional ATG example and directed graph comparison, all orderings."""
import itertools
import sys
import numpy as np
import scipy.linalg as la
from reproduce import exact, reapply, system_run

def example(family, dtype):
    if family=='ATG':
        P = [[1,1,-1,0],[-1,1,0,-1],[0,0,1,1],[1,0,0,1]]
        g,h=(720,60) if dtype==np.float64 else (104,16)
        u=[0,-g,g,-h]
    else:
        P = [[2,-1,0,-1],[-1,2,-1,0],[0,0,1,-1],[0,-1,0,1]]
        g=740 if dtype==np.float64 else 102
        u=[0,g,2*g,g]
    A=np.ldexp(np.array(P,dtype=dtype),np.subtract.outer(u,u))
    assert exact(A).rank()==3
    assert np.all(np.abs(A[A!=0])>=np.finfo(dtype).tiny)
    return A

def numerical_ranks(A):
    sv=la.svdvals(A)
    R=la.qr(A,mode="r",pivoting=True)[0]
    d=abs(np.diag(R))
    tol=4*np.finfo(A.dtype).eps
    return int((sv>tol*sv[0]).sum()),int((d>tol*d[0]).sum())

def audit(family,dtype,system=False):
    A=example(family,dtype)
    label='system' if system else 'SciPy'
    print(family,dtype.__name__,label)
    totals=np.zeros(6,dtype=int)
    for order in itertools.permutations(range(4)):
        Z=A[list(order)][:,list(order)]
        if system:
            data=system_run(Z)
            if data is None:
                print('System library unavailable')
                return
            Y,s,v=data
        else:
            Y,lo,hi,s,info=la.lapack.get_lapack_funcs('gebal',(Z,))(Z,permute=0,scale=1)
            assert info==0 and (lo,hi)==(0,3)
        corrected=reapply(Z,s)
        assert np.all(abs(corrected[corrected!=0])>=np.finfo(dtype).tiny)
        old=exact(Z)
        cur=exact(Y)
        safe=exact(corrected)
        assert safe.rank()==3 and safe.charpoly().all_coeffs()==old.charpoly().all_coeffs()
        totals += np.array([not np.array_equal(Y,corrected),cur.rank()!=3,
                            *[r!=3 for r in numerical_ranks(Y)],
                            *[r!=3 for r in numerical_ranks(corrected)]],dtype=int)
        if family=='ATG' and order==(0,1,2,3):
            print('Exponents',np.frexp(s)[1]-1)
            print('Input rank',old.rank(),'output rank',cur.rank(),'one-pass rank',safe.rank())
            print('Output (1,3), required (1,3)',Y[0,2],corrected[0,2])
            print('Output characteristic polynomial',cur.charpoly().as_expr().factor())
            print('Input and one-pass polynomial',old.charpoly().as_expr().factor())
            print('Minimum abs eigenvalue in output',min(abs(la.eigvals(Y))))
            print('Smallest singular value, output and one-pass',la.svdvals(Y)[-1],la.svdvals(corrected)[-1])
    print('Out of 24 permutations, changed entries (case count), exact rank changes, raw balanced SVD/CPQR errors, one-pass SVD/CPQR errors')
    print(*totals)

if __name__=='__main__':
    for family in ('ATG','directed Laplacian'):
        for dtype in (np.float64,np.float32):
            audit(family,dtype)
        if '--system-lapack' in sys.argv:
            audit(family,np.float64,True)
