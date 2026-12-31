import io, json, pickle, re, sys, time, urllib.request, urllib.error, zipfile, hashlib, numpy as np
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image
from potato_leaf.audit import describe
KIND,EVERY=sys.argv[1],5
def get(u,a=None,b=None):
    for k in range(12):
        try:
            h={'User-Agent':'potato-leaf (research pipeline)'}
            if a is not None: h['Range']=f'bytes={a}-{b-1}'
            with urllib.request.urlopen(urllib.request.Request(u,headers=h),timeout=120) as f: return f.read()
        except urllib.error.HTTPError as e:
            w=int(e.headers.get('Retry-After') or 20); print('answer',e.code,'wait',w,flush=True); time.sleep(min(w,90)+1)
        except OSError as e: print('retry',repr(e)[:80],flush=True); time.sleep(5)
    raise SystemExit('no answer')
class Remote(io.RawIOBase):
    def __init__(s,u,size): s.u,s.size,s.pos,s.start,s.data,s.ahead=u,size,0,0,b'',0
    def readable(s): return True
    def seekable(s): return True
    def tell(s): return s.pos
    def seek(s,o,w=0): s.pos={0:0,1:s.pos,2:s.size}[w]+o; return s.pos
    def read(s,n=-1):
        n=s.size-s.pos if n<0 else min(n,s.size-s.pos)
        if not (s.start<=s.pos and s.pos+n<=s.start+len(s.data)):
            s.start=s.pos; s.data=get(s.u,s.pos,min(s.size,s.pos+max(n,s.ahead)))
        d=s.data[s.pos-s.start:s.pos-s.start+n]; s.pos+=len(d); return d
if __name__=='__main__':
    t=time.time(); rec=json.loads(get('https://zenodo.org/api/records/17553016')); out=Path('photos'); out.mkdir(exist_ok=True); A={}; L=[]
    for f in sorted((f for f in rec['files'] if f['key'].startswith(KIND)),key=lambda f:int(re.findall(r'\d+',f['key'])[-1])):
        z=zipfile.ZipFile(Remote(f['links']['self'],f['size'])); A[f['key']]=z
        for i in z.infolist():
            if not i.is_dir() and '__MACOSX' not in i.filename and i.filename.lower().endswith(('.jpg','.jpeg','.png')): L.append((int(re.findall(r'\d+',Path(i.filename).stem)[-1]),f['key'],i))
    crc=Counter(i.CRC for _,_,i in L); seen=set(); U=[]
    for n,k,i in sorted(L,key=lambda x:(x[0],x[1])):
        if i.CRC not in seen: seen.add(i.CRC); U.append((n,k,i))
    S=U[2::EVERY]; print(KIND,'files',len(L),'contents',len(U),'chosen',len(S),flush=True)
    def some(key):
        R=[]
        for n,k,i in S:
            if k!=key: continue
            z=A[k]; z.fp.ahead=i.compress_size+len(i.filename)+400; b=z.read(i); p=out/f'{k[:-4]}__{Path(i.filename).name}'; p.write_bytes(b)
            try: d=describe(p); d['camera']=str(Image.open(p).getexif().get(272,''))
            except Exception as e: print('unreadable',i.filename,repr(e)[:80]); continue
            d|=dict(archive=k,file=i.filename,number=n,kind=KIND); d['small']=np.asarray(Image.open(p).convert('RGB').resize((96,96))) ; R.append(d); p.unlink()
        print(key,len(R),round(time.time()-t),'s',flush=True); return R
    with ThreadPoolExecutor(3) as ex: D=[d for r in ex.map(some,list(A)) for d in r]
    pickle.dump(D,open(f'{KIND}.pkl','wb')); print(len(D),'described',round(time.time()-t),'s')
