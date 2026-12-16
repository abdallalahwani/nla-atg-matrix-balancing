"""Additional control matrices. Parse explicit MATLAB number tables only, no evaluation."""
from pathlib import Path
from checks import audit,io,sparse,np,csv
import re,hashlib

def fingerprint(A):
    S=sparse.csr_matrix(A)
    S.sort_indices()
    S.eliminate_zeros()
    h=hashlib.sha256()
    h.update(np.array(S.shape,dtype='<i8').tobytes())
    for a in [S.indptr,S.indices]: h.update(a.astype('<i8').tobytes())
    h.update(S.data.astype('<c16').tobytes())
    return h.hexdigest()

def literals(filepath):
    txt=Path(filepath).read_text(encoding='latin-1')
    txt=re.sub(r'%[^\n]*','',txt)
    txt=re.sub(r'\.\.\.\s*\n',' ',txt)
    blocks=re.split(r"strmatch\(\s*'([^']+)'",txt)
    for name,block in zip(blocks[1::2],blocks[2::2]):
        if len(re.findall(r'\bA\s*(?:\([^)]*\))?\s*=',block))!=1: continue
        match=re.search(r'\bA\s*=\s*\[([0-9\s.,;Ee+\-]+)\]\s*;',block)
        if match is None: continue
        rows=[x.strip() for x in re.split(r'[;\n]',match[1]) if x.strip()]
        try: A=np.array([[float(x) for x in re.split(r'[,\s]+',row) if x] for row in rows])
        except ValueError: continue
        if A.ndim!=2 or len(A)!=A.shape[1] or len(A)<2: continue
        dim=re.search(r'\bnx\s*=\s*(\d+)\s*;',block)
        if dim and int(dim[1])!=len(A): continue
        yield name,A

def matrices():
    yield from literals('COMPleib.m')
    for f in sorted(Path('comp').glob('*.mat')):
        for k,A in io.loadmat(f,variable_names=['A','Ag','A_je2','A_Hinf']).items():
            if not k.startswith('A'): continue
            yield f.stem+'_'+k,A.astype(A.dtype.newbyteorder('='))

if __name__=='__main__':
    done={fingerprint(io.loadmat(p,variable_names=['A'])['A']):p.name for p in Path('.').glob('*.mat')}
    print('SLICOT unique',len(done))
    with open('controls.csv','w') as f:
        writer=csv.writer(f)
        writer.writerow(['file','precision','permute','n','nnz','typecode','reordered','scaled','smin','smax','max_abs_shift','diff','erased','invertible'])
        for name,A in matrices():
            h=fingerprint(A)
            if h in done:
                print('duplicate',name,done[h])
                continue
            done[h]=name
            print(name,A.shape,'max',abs(A).max())
            for prec in [64,32]:
                for perm in [0,1]:
                    r=audit(A,prec,perm)
                    writer.writerow([name,prec,perm]+r)
    print('Total',len(done))
