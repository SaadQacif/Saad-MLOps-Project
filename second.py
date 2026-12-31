import base64, io, json, struct, time, urllib.request, zlib, zipfile, numpy as np
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
def get(u,a=None,b=None):
    for w in (3,15,60,0):
        try:
            h={'User-Agent':'potato-leaf-audit'}; 
            if a is not None: h['Range']=f'bytes={a}-{b}'
            with urllib.request.urlopen(urllib.request.Request(u,headers=h),timeout=180) as f: return f.read()
        except Exception as e:
            print('retry',repr(e)[:80],flush=True)
            if not w: raise
            time.sleep(w)
class Tail(io.RawIOBase):
    """The end of a remote file, enough to read its table of contents."""
    def __init__(s,u,size,n=3_000_000): s.size=size; s.off=max(0,size-n); s.data=get(u,s.off,size-1); s.pos=0
    def seekable(s): return True
    def readable(s): return True
    def seek(s,o,w=0): s.pos=o if w==0 else s.pos+o if w==1 else s.size+o; return s.pos
    def tell(s): return s.pos
    def read(s,n=-1):
        n=s.size-s.pos if n<0 else n
        if s.pos<s.off: raise OSError('outside')
        d=s.data[s.pos-s.off:s.pos-s.off+n]; s.pos+=len(d); return d
rec=json.loads(get('https://zenodo.org/api/records/17553016')); out=Path('second'); out.mkdir(exist_ok=True); rng=np.random.default_rng(0)
def one(f):
    u,size=f['links']['self'],f['size']; z=zipfile.ZipFile(Tail(u,size)); I=[i for i in z.infolist() if not i.is_dir() and '__MACOSX' not in i.filename]; I.sort(key=lambda i:i.header_offset)
    got=[]
    for start in rng.integers(0,max(1,len(I)-1),3 if size>3e8 else 1):
        k=int(start); a=I[k].header_offset; e=k
        while e<len(I) and I[e].header_offset+I[e].compress_size-a<25_000_000: e+=1
        b=get(u,a,min(size,a+25_300_000)-1)
        for i in I[k:e]:
            o=i.header_offset-a; n,m=struct.unpack('<HH',b[o+26:o+30]); raw=b[o+30+n+m:o+30+n+m+i.compress_size]; raw=zlib.decompress(raw,-15) if i.compress_type==8 else raw
            if zlib.crc32(raw)!=i.CRC: continue
            p=out/(f['key'][:-4]+'__'+Path(i.filename).name); p.write_bytes(raw); got.append(p)
    return f['key'],len(I),[i.filename for i in I[:2]],sum(i.file_size for i in I)//len(I)//1024,sorted(Counter('%d-%02d-%02d'%i.date_time[:3] for i in I).items())[:8],len({i.CRC for i in I}),[i.CRC for i in I],got
with ThreadPoolExecutor(4) as ex: R=list(ex.map(one,rec['files']))
crc=defaultdict(set)
for k,n,names,kb,days,u,c,got in sorted(R): print(k,n,'files, mean',kb,'kB',names,'days',days,'different contents',u,'fetched',len(got)); [crc[x].add(k.split('_')[0]) for x in c]
print('contents',len(crc),'in several classes',sum(len(v)>1 for v in crc.values()))
by=defaultdict(list)
for r in R:
    for p in r[-1]:
        im=Image.open(p); e=im.getexif(); s=e.get_ifd(0x8769); by[p.name.split('_')[0]].append((p,im.size,str(e.get(272,'')),str(s.get(36867,e.get(306,'')))))
for k,v in by.items():
    print('#',k,len(v),Counter(x[1] for x in v).most_common(5),Counter(x[2] for x in v).most_common(6)); print('  days',sorted(Counter(x[3][:10] for x in v).items())[:40])
    pick=[v[i] for i in sorted(rng.choice(len(v),min(50,len(v)),replace=False))]; s=150; sh=Image.new('RGB',(10*s,((len(pick)+9)//10)*s),'white')
    for i,x in enumerate(pick):
        im=Image.open(x[0]); im.draft('RGB',(300,300)); im=ImageOps.exif_transpose(im).convert('RGB'); im.thumbnail((s-2,s-2)); sh.paste(im,(i%10*s,i//10*s))
    b=io.BytesIO(); sh.save(b,'JPEG',quality=68); t=base64.b64encode(b.getvalue()).decode(); print('\n'.join(f'PIC second-{k} {t[i:i+20000]}' for i in range(0,len(t),20000)))
