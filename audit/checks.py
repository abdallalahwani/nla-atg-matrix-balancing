"""Check whether GEBAL produces the similarity indicated by its scale vector on public models."""
from scipy import io,linalg as la, sparse
import numpy as np, gc, glob, csv, os, sys
from pathlib import Path

def audit(A,prec,perm):
    n=A.shape[0]
    dtype=np.dtype(('c' if np.iscomplexobj(A) else 'f')+str((prec//8)*(2 if np.iscomplexobj(A) else 1)))
    Z=sparse.csr_matrix(A,dtype=dtype)
    Z.sum_duplicates()
    Z.eliminate_zeros()
    X=Z.toarray(order='F')
    fun=la.lapack.get_lapack_funcs('gebal',(X,))
    Y,lo,hi,s,info=fun(X,permute=perm,scale=1,overwrite_a=1)
    assert info==0
    p=np.arange(n)
    for i in list(range(n-1,hi,-1))+list(range(lo)):
        j=int(s[i])-1
        p[i],p[j]=p[j],p[i]
    scales=np.ones(n,dtype=s.dtype)
    scales[lo:hi+1]=s[lo:hi+1]
    m,k=np.frexp(scales)
    assert np.all(m==.5)
    k=k-1
    D=Z[p,:][:,p].tocoo()
    shifts=k[D.col]-k[D.row]
    def scale(x,j):
        if np.iscomplexobj(x): return np.ldexp(x.real,j)+1j*np.ldexp(x.imag,j)
        return np.ldexp(x,j)
    expected=scale(D.data,shifts)
    agree=np.array_equal(scale(expected,-shifts),D.data)
    assert agree
    diff=int(np.sum(Y[D.row,D.col]!=expected))
    erased=int(np.sum(Y[D.row,D.col]==0))
    unexpected=np.count_nonzero(Y)-(len(expected)-erased)
    assert unexpected==0
    return [n,len(expected),fun.typecode,int(np.count_nonzero(p!=np.arange(n))),int(np.count_nonzero(k)),int(min(k)),int(max(k)),max(abs(shifts)),diff,erased,int(agree)]

if __name__=='__main__':
    with open('checks.csv','w') as f:
        writer=csv.writer(f)
        writer.writerow(['file','precision','permute','n','nnz','typecode','reordered','scaled','smin','smax','max_abs_shift','diff','erased','invertible'])
        for path in sorted(Path('.').glob('*.mat'),key=lambda f:io.whosmat(f)[0][1][0]):
            A=io.loadmat(path,variable_names=['A'])['A']
            for prec in [64,32]:
                for perm in [0,1]:
                    r=audit(A,prec,perm)
                    print(path.name,prec,perm,*r,flush=True)
                    writer.writerow([path.name,prec,perm]+r)
                    f.flush()
                    gc.collect()
