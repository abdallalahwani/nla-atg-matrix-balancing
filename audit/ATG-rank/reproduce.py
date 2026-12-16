"""Small DGEBAL scaling test. No random choices. Optionally compare Debian LP64 LAPACK."""
import ctypes as ct
from pathlib import Path
import sys
import numpy as np
import scipy.linalg as la
import sympy as sy

P = np.array([
[1,1,1,1,-1,0,0,0,0],
[0,1,1,1,-1,-1,0,0,0],
[0,0,1,1,-1,-1,-1,0,0],
[0,0,0,1,-1,-1,-1,-1,0],
[0,0,0,0,1,1,1,1,1],
[1,0,0,0,0,1,0,0,0],
[0,1,0,0,0,0,1,0,0],
[0,0,1,0,0,0,0,1,0],
[0,0,0,1,0,0,0,0,1]],dtype=np.int64)
perm=[3,7,1,8,0,5,2,4,6]

def input_matrix():
    h=200*np.arange(9)
    return np.ldexp(P.astype(float),np.subtract.outer(h,h))[perm][:,perm]

def exact(A):
    return sy.Matrix([[sy.Rational(float(x)) for x in row] for row in A])

def reapply(A,s):
    """Apply the net binary scales. Check scale form and exact representability."""
    mant,exp=np.frexp(s)
    assert np.all(mant==0.5)
    shift=exp[None,:]-exp[:,None]
    with np.errstate(over='ignore',under='ignore'):
        B=np.ldexp(A,shift)
        assert np.isfinite(B).all() and np.array_equal(np.ldexp(B,-shift),A)
    return B

def scipy_run(A):
    Y,lo,hi,s,info=la.lapack.dgebal(A,scale=1,permute=0)
    assert info==0 and (lo,hi)==(0,len(A)-1)
    return Y,s,la.lapack.ilaver()

def system_run(A):
    # Optional validation on x86-64 Debian LP64 liblapack with gfortran ABI.
    # No loading from the working directory. Skip on other platforms.
    path=Path('/usr/lib/x86_64-linux-gnu/liblapack.so.3')
    if not path.is_file():
        return None
    lib=ct.CDLL(str(path))
    i=ct.c_int
    ref=ct.byref
    a,b,c=i(),i(),i()
    lib.ilaver_.restype=None
    lib.ilaver_(ref(a),ref(b),ref(c))
    n=i(len(A))
    lo,hi,info=i(),i(),i()
    Y=A.copy(order='F')
    s=np.zeros(len(A))
    doublep=ct.POINTER(ct.c_double)
    lib.dgebal_.restype=None
    lib.dgebal_(ct.c_char_p(b'S'),ref(n),Y.ctypes.data_as(doublep),ref(n),
                ref(lo),ref(hi),s.ctypes.data_as(doublep),ref(info),ct.c_size_t(1))
    assert info.value==0 and (lo.value,hi.value)==(1,n.value)
    return Y,s,(a.value,b.value,c.value)

def check(A,B,s,ver):
    C=reapply(A,s)
    print('LAPACK',ver,'scale exponents',np.frexp(s)[1]-1)
    print('Different entries (zero-based), input, returned, reapplied')
    for i,j in np.argwhere(B!=C):
        print((int(i),int(j)),A[i,j],B[i,j],C[i,j])
    assert exact(A).rank()==exact(C).rank()==5
    assert exact(C).charpoly().all_coeffs()==sy.Matrix(P).charpoly().all_coeffs()
    for name,X in [('returned',B),('reapplied',C)]:
        mat=exact(X)
        print(name, 'exact rank',mat.rank(),'characteristic polynomial',mat.charpoly().as_expr().factor())
        print('Singular values',la.svdvals(X))
        print('Eigenvalues',la.eigvals(X))
    if np.array_equal(B,C):
        print('This build did not exhibit the discrepancy.')
    else:
        print('Mismatch reproduced. Input and final entries are all representable.')

if __name__=='__main__':
    A=input_matrix()
    print('Exact input rank',exact(A).rank())
    check(A,*scipy_run(A))
    if '--system-lapack' in sys.argv:
        data=system_run(A)
        if data is not None:
            check(A,*data)
        else:
            print('Optional system build not available.')
