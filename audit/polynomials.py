"""Additional deterministic polynomial examples. Use monic coefficients, no arbitrary state scalings."""
from scipy.linalg import lapack
import math, numpy as np, collections
from fractions import Fraction
import csv

def coeffs(kind,n):
    if kind=='binomial':
        return [Fraction(math.comb(n,k)) for k in range(n+1)]
    if kind=='exp':
        return [Fraction(math.factorial(n),math.factorial(n-k)) for k in range(n+1)]
    if kind=='chebyshev':
        return [Fraction(0) if k%2 else Fraction((-1)**(k//2)*n*math.comb(n-k//2,k//2),(n-k//2)*2**k) for k in range(n+1)]
    if kind=='legendre':
        return [Fraction(0) if k%2 else Fraction((-1)**(k//2)*math.comb(n,k//2)*math.comb(2*n-k,n),math.comb(2*n,n)) for k in range(n+1)]
    if kind=='bessel':
        return [Fraction(math.factorial(n+k),math.factorial(n-k)*math.factorial(k)*2**k) for k in range(n+1)]
def main():
  with open('polynomials.csv','w') as f:
    w=csv.writer(f)
    w.writerow(['kind','prec','degree','max_abs_shift','endpoint_differences','lost','reversible'])
    for kind in ('binomial','exp','bessel','chebyshev','legendre'):
      for dtype in [np.float32,np.float64]:
        count=collections.Counter()
        for n in range(2,241):
            c=coeffs(kind,n)
            cm=[abs(x) for x in c if x]
            info=np.finfo(dtype)
            if max(cm)>Fraction(float(info.max)) or min(cm)<Fraction(float(info.tiny)):break
            b=np.array([float(x) for x in c],dtype=dtype)
            Z=np.eye(n,k=-1,dtype=dtype)
            Z[0,:]=-b[1:]
            Y,lo,hi,scale,err=lapack.get_lapack_funcs('gebal',(Z,))(Z,permute=0,scale=1)
            assert err==0
            s=np.frexp(scale)[1]-1
            i,j=np.nonzero(Z)
            h=s[j]-s[i]
            with np.errstate(over='ignore',under='ignore'):
                v=np.ldexp(Z[i,j],h)
                exact=np.array_equal(np.ldexp(v,-h),Z[i,j])
            diff=int(np.count_nonzero(v!=Y[i,j]))
            lost=int(np.count_nonzero(Y[i,j]==0))
            w.writerow([kind,info.bits,n,max(abs(h)),diff,lost,int(exact)])
            count['cases']+=1
            count['diff']+=int(diff>0)
            count['not_reversible']+=int(not exact)
            count['zeroed']+=int(lost>0)
        print(kind,info.bits,count,flush=True)
if __name__=='__main__':main()
