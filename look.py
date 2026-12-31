import base64, io, re, hashlib, numpy as np
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
D=np.cos(np.pi*(2*np.arange(32)+1)*np.arange(32)[:,None]/64)
def h(im):
    a=np.asarray(im.convert('L').resize((32,32),Image.Resampling.LANCZOS),float); c=(D@a@D.T)[:8,:8].ravel()[1:]; return c>np.median(c)
def read(p):
    im=Image.open(p); e=im.getexif(); sub=e.get_ifd(0x8769) if e else {}
    im.draft('RGB',(512,512)); im2=ImageOps.exif_transpose(im).convert('RGB'); s=im2.resize((256,256))
    g=np.asarray(s.convert('L'),float); lap=4*g[1:-1,1:-1]-g[:-2,1:-1]-g[2:,1:-1]-g[1:-1,:-2]-g[1:-1,2:]
    turns=[h(ImageOps.mirror(s)),h(s.rotate(90)),h(s.rotate(180)),h(s.rotate(270))]
    size=Image.open(p).size
    return dict(p=str(p),size=size,fmt=im.format,model=str(e.get(272,'')).strip(),date=str(sub.get(36867,e.get(306,''))),gps=bool(e.get_ifd(0x8825)) if e else False,sha=hashlib.sha256(Path(p).read_bytes()).hexdigest(),h=h(s),t=turns,bright=g.mean(),sharp=lap.var(),bytes=Path(p).stat().st_size)
if __name__=='__main__':
    fs=sorted(p for p in Path('photos').rglob('*') if p.suffix.lower() in ('.jpg','.jpeg','.png'))
    with ProcessPoolExecutor(4) as ex: R=list(ex.map(read,fs,chunksize=16))
    by=defaultdict(list)
    for r in R: by['/'.join(r['p'].split('/')[1:-1])].append(r)
    for k,v in by.items():
        print('#',k,len(v),'sizes',Counter(r['size'] for r in v).most_common(4),'fmt',Counter(r['fmt'] for r in v),'exact copies',len(v)-len({r['sha'] for r in v}),'gps',sum(r['gps'] for r in v))
        print('  models',Counter(r['model'] for r in v).most_common(12)); print('  days',sorted(Counter(r['date'][:10] for r in v).items())[:20])
        q=lambda f:[round(float(x),1) for x in np.quantile([r[f] for r in v],[.05,.25,.5,.75,.95])]
        print('  bright',q('bright'),'sharp',q('sharp'),'kB',[round(x/1024) for x in q('bytes')]); print('  names',[Path(r['p']).name for r in v[:8]],[Path(r['p']).name for r in v[-4:]])
    for part in ('java','other'):
        S=[r for r in R if ('/java/' in r['p'])==(part=='java')]; H=np.stack([r['h'] for r in S]).astype(np.int16); n=len(S)
        m=63-(H@H.T+(1-H)@(1-H).T)
        for i in range(4):
            T=np.stack([r['t'][i] for r in S]).astype(np.int16); m=np.minimum(m,63-(H@T.T+(1-H)@(1-T).T))
        iu=np.triu_indices(n,1); d=m[iu]; print(part,n,'pairs within',{t:int((d<=t).sum()) for t in (0,2,4,6,8,10,12,14)})
        for t in (4,8,10): 
            x=[(S[i]['p'].split('/',1)[1],S[j]['p'].split('/',1)[1]) for i,j,q in zip(*iu,d) if q<=t]; print(' ',t,'pairs across classes',[y for y in x if y[0].rsplit('/',1)[0]!=y[1].rsplit('/',1)[0]][:12],'examples',x[-3:])
    rng=np.random.default_rng(0)
    for k,v in by.items():
        pick=[v[i] for i in np.linspace(0,len(v)-1,min(40,len(v))).astype(int)]
        sheet=Image.new('RGB',(10*150,4*165),'white'); dr=ImageDraw.Draw(sheet)
        for i,r in enumerate(pick):
            im=ImageOps.exif_transpose(Image.open(r['p'])).convert('RGB'); im.thumbnail((148,148)); sheet.paste(im,(i%10*150,i//10*165)); dr.text((i%10*150+2,i//10*165+150),Path(r['p']).stem[-22:],fill='black')
        b=io.BytesIO(); sheet.save(b,'JPEG',quality=70); t=base64.b64encode(b.getvalue()).decode(); n=re.sub('[^A-Za-z0-9]+','-',k); print('\n'.join(f'PIC {n} {t[i:i+20000]}' for i in range(0,len(t),20000)))
