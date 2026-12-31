import json, urllib.request, os
def get(u, n=None, head=False):
    r=urllib.request.Request(u,headers={'User-Agent':'Mozilla/5.0','Accept':'*/*'},method='HEAD' if head else 'GET')
    try:
        with urllib.request.urlopen(r,timeout=60) as f:
            return f.status, dict(f.headers), (b'' if head else f.read(n) if n else f.read()), f.url
    except Exception as e: return repr(e), {}, b'', u
for d,v in (('ptz377bwb8',1),('v4w72bsts5',2)):
    print('=====',d)
    for u in (f'https://data.mendeley.com/public-api/datasets/{d}/snapshot/{v}',f'https://data.mendeley.com/public-api/datasets/{d}/folders/{v}',f'https://data.mendeley.com/public-api/datasets/{d}/files?folder_id=root&version={v}',f'https://data.mendeley.com/public-api/datasets/{d}/files?version={v}'):
        s,h,b,_=get(u); print(u,s,len(b)); print(b[:1500].decode(errors='replace'))
    for u in (f'https://data.mendeley.com/public-api/zip/{d}/download/{v}',f'https://prod-dcd-datasets-cache-zipfiles.s3.eu-west-1.amazonaws.com/{d}-{v}.zip'):
        s,h,b,w=get(u,head=True); print(u,s,h.get('Content-Length'),h.get('Content-Type'),w[:120])
for m in ('dinov2_vits14/dinov2_vits14_pretrain.pth','dinov2_vits14/dinov2_vits14_reg4_pretrain.pth','dinov2_vitb14/dinov2_vitb14_pretrain.pth'):
    s,h,b,w=get('https://dl.fbaipublicfiles.com/dinov2/'+m,head=True); print(m,s,h.get('Content-Length'),h.get('ETag'))
