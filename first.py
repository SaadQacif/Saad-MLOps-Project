import base64, gzip, hashlib, io, json, time, numpy as np, shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from PIL import Image
from potato_leaf.audit import describe, near_pairs, components
def one(p):
    try: d=describe(p)
    except Exception as x: return dict(p=p,bad=repr(x)[:60])
    with Image.open(p) as im: g=im.getexif().get_ifd(0x8825)
    ok=lambda v: float(v[0])+float(v[1])/60+float(v[2])/3600 if v else None
    try: d['gps']=(round(ok(g.get(2)),2),round(ok(g.get(4)),2)) if g and g.get(2) else None
    except Exception: d['gps']=None
    d['p']=p; return d
if __name__=='__main__':
    t=time.time(); fs=sorted(p for p in Path('photos').rglob('*.jpg') if '__MACOSX' not in str(p))
    with ProcessPoolExecutor(4) as ex: R=list(ex.map(one,fs,chunksize=64))
    print('described',len(R),'unreadable',[(str(r['p']),r['bad']) for r in R if 'bad' in r],round(time.time()-t),'s',flush=True)
    R=[r for r in R if 'bad' not in r]; first={}; lab={}
    for r in R: first.setdefault(r['sha256'],r); lab.setdefault(r['sha256'],set()).add(r['p'].parent.name)
    U=[r for s,r in first.items() if len(lab[s])==1]; print('unique',len(first),'in several classes',len(first)-len(U),flush=True)
    pairs=near_pairs(U); g=components(len(U),pairs); print('near pairs',len(pairs),'groups',len(set(g.tolist())),'across classes',sum(U[i]['p'].parent.name!=U[j]['p'].parent.name for i,j in pairs),round(time.time()-t),'s',flush=True)
    rows=['file,sha,taken,w,h,bright,sharp,gps,group']+[f"{r['p'].stem},{r['sha256'][:16]},{r['taken']},{r['width']},{r['height']},{r['brightness']:.0f},{r['sharpness']:.0f},{'' if not r['gps'] else ' '.join(map(str,r['gps']))},{k}" for r,k in zip(U,g)]
    b=base64.b64encode(gzip.compress('\n'.join(rows).encode(),9)).decode(); print('\n'.join('TAB '+b[i:i+30000] for i in range(0,len(b),30000)))
    keep=Path('unique'); keep.mkdir(exist_ok=True)
    for r in U: shutil.move(r['p'],keep/r['p'].name)
