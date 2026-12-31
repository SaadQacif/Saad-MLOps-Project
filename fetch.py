import json, hashlib, subprocess, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collections import Counter
API='https://data.mendeley.com/public-api/datasets/'
def get(u):
    for w in (2,10,30,60,0):
        try:
            with urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'Mozilla/5.0'}),timeout=120) as f: return f.read()
        except Exception as e:
            code=getattr(e,'code',None); print('retry',code,u[-70:],dict(getattr(e,'headers',{}) or {}).get('Server'),flush=True) if w in (30,0) else None
            if not w: raise
            time.sleep(w)
t=time.time(); R=Path('photos'); jobs=[]; listing=[]
for f in json.loads(get(API+'ptz377bwb8/folders/1')):
    files=json.loads(get(API+f"ptz377bwb8/files?folder_id={f['id']}&version=1"))
    print(f['name'],len(files),sum(x['size'] for x in files)//2**20,'MB',[x['filename'] for x in files[:6]],files[0]['last_modified_date'])
    for x in files: jobs.append((R/'java'/f['name']/x['filename'],x['content_details']['download_url'],x['content_details']['sha256_hash']))
x=json.loads(get(API+'v4w72bsts5/files?folder_id=root&version=2'))[0]
jobs.append((R/'ethiopia.rar',x['content_details']['download_url'],x['content_details']['sha256_hash']))
def one(j):
    p,u,h=j
    if not p.exists():
        p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(get(u))
    return hashlib.sha256(p.read_bytes()).hexdigest()==h
b=get(jobs[0][1]); print('one file',len(b),hashlib.sha256(b).hexdigest()==jobs[0][2],flush=True)
with ThreadPoolExecutor(4) as ex: ok=list(ex.map(one,jobs))
print('files',len(jobs),'names',len({j[0] for j in jobs}),'checksums right',sum(ok),'different checksums',len({j[2] for j in jobs}),round(time.time()-t),'s')
print(Counter(Counter(j[2] for j in jobs).values()))
subprocess.run(['bsdtar','-xf','photos/ethiopia.rar','-C','photos'],check=False)
print(subprocess.run("find photos -type d | while read d; do echo \"$d $(ls \"$d\" | wc -l)\"; done; du -sh photos",shell=True,capture_output=True,text=True).stdout)
