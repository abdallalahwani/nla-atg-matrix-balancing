"""Exact construction checks and a reproducible numerical rank pilot. Python 3.10+."""
from __future__ import annotations
import csv
from collections import defaultdict
from pathlib import Path
import platform
import sys
import numpy as np
import scipy
from scipy import linalg as la
import sympy as sy
from reproduce import reapply

OUT = Path(__file__).resolve().parent

def bridge(h, d):
    """Binary h x d bridge. Its first d rows form an identity."""
    if h == d:
        return sy.eye(d)
    if h >= 2*d:
        return sy.eye(d).col_join(bridge(h-d,d))
    return sy.eye(d).col_join(bridge(d,h-d).T)

def pattern(n, r):
    """Return the unscaled integer pattern and certify the dual bases."""
    assert 0 < r < n
    k, d = divmod(n,r)
    B = bridge(r,d) if d else sy.zeros(r,0)
    V = sy.Matrix.hstack(*([sy.eye(r)]*(k-1)), B, sy.eye(r)) if k>=2 else sy.eye(r).row_join(B)
    rows = []
    for i in range(n):
        window = V[:,[j%n for j in range(i-r+1, i+1)]]
        dual = window.inv(method='DM')[-1,:]
        assert all(x in (-1,0,1) for x in dual)
        rows.append(dual)
    W = sy.Matrix.vstack(*rows)
    P = W*V
    assert P.rank() == r and all(x in (-1,0,1) for x in P)
    a = n-r
    for i in range(n):
        assert P[i,i] == 1
        for j in range(n):
            if i != j and P[i,j]:
                assert 1 <= j-i <= a or r <= i-j <= max(a,r)
    return np.array(P.tolist(),dtype=np.int64)

def certify(P,r,g):
    """Clear denominators and check rank, divisibility and error in integers."""
    n = len(P)
    a = n-r
    q, b = g*r, g*a
    lift = [[int(P[i,j]) << (b + g*(i-j)) if P[i,j] else 0
             for j in range(n)] for i in range(n)]
    # sympy uses exact arithmetic. Check the actual scaled matrix independently.
    assert sy.polys.matrices.DomainMatrix.from_list_sympy(n,n,lift).rank() == r
    err2 = 0
    peak = 0
    for i in range(n):
        for j in range(n):
            x = lift[i][j]
            if i > j:
                assert x % (1 << (q+b)) == 0
                peak = max(peak, abs(x)//(1 << b))
            elif i == j:
                assert x == (1 << b)
            else:
                err2 += x*x
    assert err2*((1 << (2*g))-1) <= n*(1 << (2*b))
    assert peak == 1 << max(q,b)
    return np.ldexp(P.astype(float),g*np.subtract.outer(np.arange(n),np.arange(n))), (err2/(n*(1 << (2*b))))**0.5

def ranks(A):
    sv = la.svdvals(A)
    _,R,_ = la.qr(A,pivoting=True,mode='economic')
    qr = np.abs(R.diagonal())
    tol = len(A)*np.finfo(A.dtype).eps
    return int((sv>tol*sv[0]).sum()), int((qr>tol*qr[0]).sum())

def graph_rescale(A):
    """Structure-aware check. Requires exact, consistent powers on the support."""
    edges = [[] for _ in A]
    for i,j in zip(*np.nonzero(A)):
        m,e = np.frexp(abs(A[i,j]))
        assert m==0.5
        edges[i].append((j,1-int(e)))
        edges[j].append((i,int(e)-1))
    p = [None]*len(A)
    for root in range(len(A)):
        if p[root] is not None:
            continue
        p[root]=0
        stack=[root]
        while stack:
            i=stack.pop()
            for j,d in edges[i]:
                if p[j] is None:
                    p[j]=p[i]+d
                    stack.append(j)
                assert p[j]==p[i]+d
    return np.ldexp(A,-np.subtract.outer(p,p))

def example():
    A,err = certify(pattern(5,2),2,8)
    C = -np.tril(A,-1)
    L = la.svdvals(C)[0]
    delta = la.svdvals(np.triu(A,1))[0]
    lo = 2**24/(1+0.01)**0.5
    print('5 by 5, rank 2. Correction spectral norm %.6f, lower bound at tolerance 0.01 %.6f.'%(L,lo))
    print('Relative Frobenius error %.9f, spectral error %.9f.'%(err,delta))
    print('Z =')
    print(A)
    assert delta<0.01 and L/lo < 1.01 and 5*2**16 < lo
    # Smaller wrap budget. Two 2x2 copies and a singleton.
    A2, _ = certify(pattern(2,1),1,16)
    W = la.block_diag(A2,A2,np.eye(1))
    assert la.svdvals(np.triu(W,1))[0]<0.01
    assert la.svdvals(np.tril(W,-1))[0]==2**16
    assert sy.Matrix((W*2**24).astype(np.int64)).rank()==3
    assert 2**16/(1.01**0.5)>5

def main():
    if not __debug__:
        raise RuntimeError('Assertions are required. Run without -O.')
    print(platform.system(),platform.machine(),'Python',sys.version.split()[0],
          'NumPy',np.__version__,'SciPy',scipy.__version__,'SymPy',sy.__version__)
    example()
    rng=np.random.default_rng(20261215)
    summary=defaultdict(list)
    count=0
    changed=[]
    with (OUT/'results.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['n','rank','g','q','b','peak_bits_exponent','relative_F_error','correction_2norm_over_peak',
                         'dtype','scaling','svd_rank','cpqr_rank','changed_entries','rank_after_scaling'])
        for n in range(2,25):
            for r in range(1,n):
                P=pattern(n,r)
                for g in [2,4,8,12]:
                    A,err=certify(P,r,g)
                    count+=1
                    q,b = g*r,g*(n-r)
                    L=la.svdvals(np.tril(A,-1))[0]
                    rel=L/(2.0**max(q,b))
                    assert 1-1e-12 <= rel <= (1-2.0**(-g))**(-1)+1e-12
                    perm=rng.permutation(n)
                    A=A[perm][:,perm]
                    for dtype in [np.float32,np.float64]:
                        if dtype==np.float32 and max(q,b)>120:
                            continue
                        Z=A.astype(dtype)
                        assert np.array_equal(Z,A)
                        gebal=la.lapack.get_lapack_funcs('gebal',(Z,))
                        balanced,lo,hi,scales,info=gebal(Z,permute=0,scale=1)
                        assert info==0 and (lo,hi)==(0,n-1)
                        ideal=Z.astype(float)*scales[None,:]/scales[:,None]
                        lost=np.count_nonzero(balanced!=ideal)
                        actual=r
                        if lost:
                            actual=sy.Matrix([[sy.Rational(float(x)) for x in row] for row in balanced]).rank()
                            changed.append((n,r,g,dtype.__name__,lost,actual))
                        fixed=reapply(Z,scales)
                        assert np.array_equal(fixed,ideal)
                        for method, candidate in [('raw',Z),('LAPACK',balanced),('one_pass',fixed),('support',graph_rescale(Z))]:
                            assert candidate.dtype==dtype
                            sv,qr=ranks(candidate)
                            summary[(dtype.__name__,method)].append([sv==r,qr==r])
                            writer.writerow([n,r,g,q,b,max(q,b),err,rel,dtype.__name__,method,sv,qr,lost if method=="LAPACK" else 0,actual if method=="LAPACK" else r])
    print('Exact checks passed',count)
    print('LAPACK deviations (n, rank, g, precision, differing entries, exact rank of output)',changed)
    print('precision scaling cases SVD_matches CPQR_matches')
    for key,arr in sorted(summary.items()):
        print(*key,len(arr),*np.sum(arr,axis=0))
if __name__=='__main__':
    main()
