"""Exploratory test of extreme rank-preserving diagonal scalings. Run after pilot.py."""
from pilot import *
from collections import Counter
from reproduce import reapply

def stress(count=100):
    rng=np.random.default_rng(194817)
    with (OUT/'stress.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['n','rank','g','trials','changed_matrix','altered_exact_rank','SVD_mismatch','CPQR_mismatch','one_pass_SVD_mismatch','one_pass_CPQR_mismatch','not_representable'])
        for n,r,g in [(19,10,12),(19,10,11),(19,10,10),(21,11,11),(17,9,14),(15,8,15),(13,7,18),(23,12,10),(25,13,9),(27,14,9),(29,15,8),(31,16,7)]:
            A,err=certify(pattern(n,r),r,g)
            assert np.array_equal(A,A.astype(np.float32)) and max(r,n-r)*g<=126
            hits=Counter()
            memo={}
            for iteration in range(count):
                perm=rng.permutation(n)
                inv=np.argsort(perm)
                Z=A[perm][:,perm].astype(np.float32)
                gebal=la.lapack.get_lapack_funcs('gebal',(Z,))
                Y,lo,hi,scales,info=gebal(Z,permute=0,scale=1)
                assert info==0 and (lo,hi)==(0,n-1)
                ideal=Z.astype(float)*scales[None,:]/scales[:,None]
                if not np.array_equal(ideal,Y):
                    hits['changed']+=1
                    # Undo permutation and similarity. Verify numerical entries before using small integers.
                    undo=(Y.astype(float)*scales[:,None]/scales[None,:])[inv][:,inv]
                    norm=np.ldexp(undo,-g*np.subtract.outer(np.arange(n),np.arange(n)))
                    key=norm.tobytes()
                    if key not in memo:
                        memo[key]=sy.Matrix([[sy.Rational(float(x)) for x in row] for row in norm]).rank()
                    hits['rank']+=int(memo[key]!=r)
                sv,qr=ranks(Y)
                hits['svd']+=int(sv!=r)
                hits['qr']+=int(qr!=r)
                fixed=reapply(Z,scales)
                if not np.array_equal(ideal,fixed):
                    hits['unrep']+=1
                    continue
                sv,qr=ranks(fixed)
                hits['fixed_svd']+=int(sv!=r)
                hits['fixed_qr']+=int(qr!=r)
            data=[n,r,g,count]+[hits[k] for k in ['changed','rank','svd','qr','fixed_svd','fixed_qr','unrep']]
            writer.writerow(data)
            print(*data,flush=True)
if __name__=='__main__':
    stress()
