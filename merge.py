import base64, csv, gzip, io, pickle, time, numpy as np
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from potato_leaf.audit import describe, near_pairs, components
if __name__=='__main__':
    t=time.time(); fs=sorted(Path('unique').glob('*.jpg')); print('first collection',len(fs),flush=True)
    with ProcessPoolExecutor(4) as ex: A=list(ex.map(describe,fs,chunksize=64))
    print('described',round(time.time()-t),'s',flush=True)
    B=[d for k in ('HEALTHY','EARLYBLT','LATEBLT') for d in pickle.load(open(f'{k}/{k}.pkl','rb'))]; B=sorted(B,key=lambda d:(d['kind'],d['number']))
    sha={d['sha256'] for d in A}; print('second',len(B),'identical to the first',sum(d['sha256'] in sha for d in B))
    P=near_pairs(B); g=components(len(B),P); print('pairs inside the second',len(P),'groups',len(set(g.tolist())),'across classes',sum(B[i]['kind']!=B[j]['kind'] for i,j in P),flush=True)
    Q=[(i,j) for i,j in near_pairs(A+B) if i<len(A)<=j]; print('pairs between the collections',len(Q),'photographs of the second',Counter(B[j]['kind'] for j in {j for _,j in Q}),round(time.time()-t),'s',flush=True); linked={j-len(A) for _,j in Q}
    def table(name,rows):
        s=io.StringIO(); csv.writer(s).writerows(rows); b=base64.b64encode(gzip.compress(s.getvalue().encode(),9)).decode(); print('\n'.join(f'{name} '+b[i:i+30000] for i in range(0,len(b),30000)))
    table('TWO',[['archive','file','sha256','taken','camera','width','height','brightness','sharpness','number','kind','group','linked']]+[[d['archive'],d['file'],d['sha256'],d['taken'],d['camera'],d['width'],d['height'],round(d['brightness']),round(d['sharpness']),d['number'],d['kind'],int(k),int(n in linked)] for n,(d,k) in enumerate(zip(B,g))])
    table('ONE',[['file','sha256']]+[[f.stem,d['sha256']] for f,d in zip(fs,A)])
