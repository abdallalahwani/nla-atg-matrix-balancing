"""Check if plain promotion suffices for the stress sample. Compute both from identical inputs."""
import sys, collections,csv
sys.path.insert(0,'ATG-rank')
import numpy as np, scipy.linalg as la
from pilot import pattern,certify,ranks
from reproduce import reapply,exact,scipy_run,system_run
from four import example
def counter():
    cases={'issue23':np.array([[1e-200,1e200,0],[0,1,1e-170],[1e-250,0,1]]),
           'variation3':np.array([[-2.**-600,2.**600,0],[0,1,2.**-600],[2.**-600,0,1]]),
           'variation2':np.ldexp(np.ones((2,2)),[[-600,600],[-900,300]]),
           'ATG':example('ATG',np.float64)}
    for key,A in cases.items():
        for fn in ([scipy_run,system_run] if '--system-lapack' in sys.argv else [scipy_run]):
            res=fn(A)
            if res is None: continue
            Y,s,v=res
            X=reapply(A,s)
            print(key,fn.__name__,v,np.frexp(s)[1]-1,'mismatch',np.argwhere(Y!=X).tolist())
            print('ranks (input, output, reapplied)',*[exact(z).rank() for z in [A,Y,X]],'det(A),det(B),det(C)',*[float(exact(z).det()) for z in (A,Y,X)])
    print('SciPy eigvals of original 4x4',la.eigvals(cases['ATG']))
def compare():
    rng=np.random.default_rng(194817)
    triples=[(19,10,12),(19,10,11),(19,10,10),(21,11,11),(17,9,14),(15,8,15),(13,7,18),(23,12,10),(25,13,9),(27,14,9),(29,15,8),(31,16,7)]
    counts=collections.Counter()
    for n,r,g in triples:
        A,_=certify(pattern(n,r),r,g)
        for it in range(100):
            perm=rng.permutation(n)
            Z=A[perm][:,perm].astype(np.float32)
            Y,lo,hi,S,info=la.lapack.sgebal(Z,scale=1,permute=0)
            assert info==0 and (lo,hi)==(0,n-1)
            B=reapply(Z,S)
            F,lo,hi,T,info=la.lapack.dgebal(Z.astype(float),scale=1,permute=0)
            assert info==0 and (lo,hi)==(0,n-1)
            # This cast is an ordinary baseline. Each matrix is tested against its own scales.
            promoted=F.astype(np.float32)
            counts['total']+=1
            counts['different_scales']+=int(not np.array_equal(T,S))
            counts['single_unequal']+=int(not np.array_equal(Y,B))
            counts['double_unequal']+=int(not np.array_equal(promoted,reapply(Z,T)))
            for name,M in [('direct',Y),('reapplied',B),('fp64_to_fp32',promoted)]:
                sv,qr=ranks(M)
                counts[name+'_SVD_errors']+=int(sv!=r)
                counts[name+'_QR_errors']+=int(qr!=r)
    print(dict(counts))
if __name__=='__main__':
    counter()
    compare()
