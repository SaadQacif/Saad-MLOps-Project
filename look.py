import base64, io, re, hashlib, numpy as np, time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
D=np.cos(np.pi*(2*np.arange(32)+1)*np.arange(32)[:,None]/64)
def h(im):
    a=np.asarray(im.convert('L').resize((32,32),Image.Resampling.BILINEAR),float); c=(D@a@D.T)[:8,:8].ravel()[1:]; return np.packbits(np.r_[c>np.median(c),False])
def read(p):
    try:
        im=Image.open(p); size=im.size; e=im.getexif(); sub=e.get_ifd(0x8769) if e else {}
        im.draft('RGB',(256,256)); s=im.convert('RGB').resize((128,128))
        g=np.asarray(s.convert('L'),float); lap=4*g[1:-1,1:-1]-g[:-2,1:-1]-g[2:,1:-1]-g[1:-1,:-2]-g[1:-1,2:]
        return dict(p=str(p),size=size,model=str(e.get(272,'')).strip(),date=str(sub.get(36867,e.get(306,''))),gps=bool(e.get_ifd(0x8825)) if e else False,sha=hashlib.sha256(Path(p).read_bytes()).hexdigest(),h=h(s),bright=g.mean(),sharp=lap.var(),bytes=Path(p).stat().st_size)
    except Exception as x: return dict(p=str(p),bad=repr(x))
if __name__=='__main__':
    t0=time.time(); fs=sorted(p for p in Path('photos').rglob('*') if p.suffix.lower() in ('.jpg','.jpeg','.png') and '__MACOSX' not in str(p))
    with ProcessPoolExecutor(4) as ex: R=list(ex.map(read,fs,chunksize=64))
    bad=[r for r in R if 'bad' in r]; R=[r for r in R if 'bad' not in r]; print(len(R),'read',len(bad),'unreadable',bad[:3],round(time.time()-t0),'s')
    by=defaultdict(list)
    for r in R: by[r['p'].split('/')[1]].append(r)
    for k,v in by.items():
        print('#',k,len(v),'sizes',Counter(r['size'] for r in v).most_common(6),'exact copies',len(v)-len({r['sha'] for r in v}),'gps',sum(r['gps'] for r in v))
        print('  models',Counter(r['model'] for r in v).most_common(8)); print('  days',sorted(Counter(r['date'][:10] for r in v).items())[:60])
        q=lambda f:[round(float(x),1) for x in np.quantile([r[f] for r in v],[.05,.25,.5,.75,.95])]
        print('  bright',q('bright'),'sharp',q('sharp'),'kB',[round(x/1024) for x in q('bytes')]); print('  names',[Path(r['p']).name for r in v[:6]],[Path(r['p']).name for r in v[-3:]])
        num=lambda r:int((re.findall(r'\d+',Path(r['p']).stem) or ['0'])[-1]); w=sorted(v,key=num); H=np.stack([r['h'] for r in w]); d=np.unpackbits(H[1:]^H[:-1],axis=1).sum(1); rnd=np.random.default_rng(0).permutation(len(H)); dr=np.unpackbits(H[rnd[1:]]^H[rnd[:-1]],axis=1).sum(1)
        print('  neighbours by number: distance quantiles',np.quantile(d,[.05,.25,.5,.75]),'random pairs',np.quantile(dr,[.05,.25,.5,.75]))
    sh=defaultdict(set)
    for r in R: sh[r['sha']].add(r['p'].split('/')[1])
    print('files in several classes, exact',sum(len(x)>1 for x in sh.values()))
    H=np.stack([r['h'] for r in R]); lab=np.array([r['p'].split('/')[1] for r in R]); P=H.view(np.uint64).ravel(); n=len(P); cnt=Counter(); cross=Counter(); near=np.zeros(n,bool); ex=[]
    for i in range(0,n,512):
        x=np.bitwise_count(P[i:i+512,None]^P[None])
        a,b=np.nonzero(x<=6); m=b>a+i; a=a[m]+i; b=b[m]; near[a]=near[b]=True
        for t,c in zip(*np.unique(x[a-i,b],return_counts=True)): cnt[int(t)]+=int(c)
        c=lab[a]!=lab[b]; cross.update(x[a[c]-i,b[c]].tolist()); ex+=[(R[u]['p'],R[v]['p']) for u,v in zip(a[c][:2],b[c][:2])]
    print('near pairs by distance',dict(cnt),'across classes',dict(cross),'photographs with a near copy',int(near.sum()),ex[:6],round(time.time()-t0),'s')
    def sheet(name,pick,cols=10,s=150):
        im0=Image.new('RGB',(cols*s,((len(pick)+cols-1)//cols)*(s+14)),'white'); dr=ImageDraw.Draw(im0)
        for i,r in enumerate(pick):
            im=ImageOps.exif_transpose(Image.open(r['p'])).convert('RGB'); im.thumbnail((s-2,s-2)); im0.paste(im,(i%cols*s,i//cols*(s+14))); dr.text((i%cols*s+2,i//cols*(s+14)+s),Path(r['p']).stem[-22:],fill='black')
        b=io.BytesIO(); im0.save(b,'JPEG',quality=68); t=base64.b64encode(b.getvalue()).decode(); print('\n'.join(f'PIC {name} {t[i:i+20000]}' for i in range(0,len(t),20000)))
    rng=np.random.default_rng(0)
    for k,v in by.items():
        sheet(f'tz-{k}',[v[i] for i in sorted(rng.choice(len(v),40,replace=False))])
        num=lambda r:int((re.findall(r'\d+',Path(r['p']).stem) or ['0'])[-1]); w=sorted(v,key=num); j=int(rng.integers(len(w)-20)); sheet(f'tz-{k}-run',w[j:j+20])
