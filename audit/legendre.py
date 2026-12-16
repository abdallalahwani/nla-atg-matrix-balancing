"""Match all estimated roots to Gauss-Legendre nodes. RMS in complex plane after minimum-cost assignment."""
from polynomials import coeffs,lapack,np,csv
import scipy.linalg as la
from scipy.optimize import linear_sum_assignment
from scipy.special import roots_legendre
from numpy.polynomial.legendre import legcompanion
def rms(a,b):
    m=abs(a.astype(complex)[:,None]-b[None,:])**2
    i,j=linear_sum_assignment(m)
    return np.sqrt(np.mean(m[i,j]))
def run():
    with open('legendre.csv','w') as f:
        w=csv.writer(f)
        w.writerow(['n','permute','different','reversible','rel_component','returned_rms','reapply_rms','symmetric_rms','direct_driver_rms','matrix_rank_input','matrix_rank_returned'])
        for n in range(2,128):
            b=np.array([float(x) for x in coeffs('legendre',n)],dtype=np.float32)
            A=np.eye(n,k=-1,dtype=np.float32)
            A[0,:]=-b[1:]
            ref=roots_legendre(n)[0]
            jac=legcompanion(np.r_[np.zeros(n),1.]).astype(np.float32)
            direct=rms(la.eigvals(A),ref)
            sym=rms(la.eigvalsh_tridiagonal(jac.diagonal(),jac.diagonal(1)),ref)
            for perm in [0,1]:
                B,lo,hi,s,info=lapack.sgebal(A,permute=perm,scale=1)
                assert info==0
                p=np.arange(n)
                for i in list(range(n-1,hi,-1))+list(range(lo)):
                    j=int(s[i])-1
                    p[i],p[j]=p[j],p[i]
                k=np.zeros(n,dtype=int)
                k[lo:hi+1]=np.frexp(s[lo:hi+1])[1]-1
                sh=k[None,:]-k[:,None]
                P=A[p][:,p]
                C=np.ldexp(P,sh)
                rev=np.array_equal(P,np.ldexp(C,-sh))
                w1=rms(la.eigvals(B),ref)
                w2=rms(la.eigvals(C),ref)
                diff=int(np.count_nonzero(B!=C))
                assert np.array_equal(B!=0,C!=0)
                rel=np.max(np.abs(B[B!=0].astype(float)/C[B!=0]-1))
                # Subdiagonal plus the corner entry determines exact rank for this support.
                orig=n-1+int(bool(A[0,-1]))
                after=n-1+int(bool(B[np.argsort(p)[0],np.argsort(p)[-1]]))
                w.writerow([n,perm,diff,int(rev),rel,w1,w2,sym,direct,orig,after])
if __name__=='__main__':run()
