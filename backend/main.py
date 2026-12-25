import csv,io,json,os,time,uuid,threading
from datetime import datetime,timezone
from pathlib import Path
from collections import OrderedDict
from PIL import Image,ImageOps
import numpy as np
from fastapi import FastAPI,UploadFile,HTTPException,Request
from fastapi.responses import Response,FileResponse,JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from filelock import FileLock
from pydantic import BaseModel,TypeAdapter
from training.data import setup,root,samples
from models.net import load,version,device
from models.inference import predict,replay,fingerprint
from urllib.parse import urlsplit

setup()
model,state=load(root/'checkpoints/ssn.pt')
app=FastAPI(title='Siamese-SpoofNet 2027',docs_url='/api/docs',openapi_url='/api/openapi.json',redoc_url=None)
app.add_middleware(TrustedHostMiddleware,allowed_hosts=['localhost','127.0.0.1','frontend','backend','testserver'])
manifest={r['id']:r for r in json.loads((samples/'manifest.json').read_text())}
file=root/'history/analysis_history.json'
lock=FileLock(str(file)+'.lock')
compute=threading.Lock()
cache=OrderedDict()
limit=max(0,int(os.getenv('HISTORY_LIMIT','250')))
policy=os.getenv('REPLAY','warn')
class Record(BaseModel):
    id:uuid.UUID
    date:datetime
    label:str
    reason:str
    scores:dict[str,float]
    replay:str
    latency_ms:float
    version:str
    device:str
    fingerprints:list[list[str]]

def write(rows):
    tmp=file.with_suffix('.tmp')
    tmp.write_bytes(TypeAdapter(list[Record]).dump_json(TypeAdapter(list[Record]).validate_python(rows)))
    tmp.replace(file)
def read():
    return json.loads(file.read_text())
with lock:
    if not file.exists():write([])
def public(row):
    return {k:v for k,v in row.items() if k!='fingerprints'}

@app.middleware('http')
async def guard(req:Request,call_next):
    if req.headers.get('origin') and urlsplit(req.headers['origin']).netloc!=req.headers['host']:
        return JSONResponse({'detail':'Local requests only'},403)
    if req.url.path=='/api/verify' and req.method=='POST':
        length=req.headers.get('content-length','')
        if not length.isdecimal() or int(length)>13*1024**2:return JSONResponse({'detail':'Invalid request size'},413)
    response=await call_next(req)
    response.headers['Cache-Control']='no-store'
    response.headers['X-Content-Type-Options']='nosniff'
    return response

@app.get('/api/health')
@app.get('/api/ready')
def health():return {'ready':True}

@app.get('/api/models')
def models():
    return dict(version=version,device=device,mode='Demonstration',branches=['Siamese CNN','Graph attention','FFT / Haar / SRM','Mahalanobis','Gated fusion'],replay=policy,
     thresholds={k:state[k] for k in ['identity','spoof','limit']})

def decode(data,kind):
    if len(data)>6*1024**2:raise HTTPException(413,'Maximum 6 MB per image')
    try:
        with Image.open(io.BytesIO(data),formats=['PNG','JPEG']) as im:
            if im.format!=kind or max(im.size)>4096 or im.width*im.height>8000000 or getattr(im,'n_frames',1)!=1:
                raise ValueError()
            im=ImageOps.exif_transpose(im).convert('RGBA')
            return np.asarray(Image.alpha_composite(Image.new('RGBA',im.size,'white'),im).convert('L'))
    except Exception:raise HTTPException(422,'Invalid PNG or JPEG, or dimensions exceed 4096 px / 8 MP')

def analyze(pair):
    with compute:
        start=time.perf_counter()
        images=[decode(*p) for p in pair]
        hashes=[fingerprint(p[0],img) for p,img in zip(pair,images)]
        result=predict(model,state,*images)
        maps=result.pop('images')
        key=str(uuid.uuid4())
        with lock:
            rows=read()
            warning=''
            if policy!='off':
                warning=replay(*hashes)
                if not warning and policy!='pair':
                    warning=next((msg+' in history' for row in rows for prev in row['fingerprints'] if (msg:=replay(prev,hashes[1]))),'')
            result.update(id=key,date=datetime.now(timezone.utc).isoformat(),replay=warning,
              latency_ms=round((time.perf_counter()-start)*1000,2),device=device,version=version)
            if limit:
                rows=[dict(**result,fingerprints=hashes),*rows][:limit]
                write(rows)
                cache[key]=maps
                while len(cache)>min(limit,8):cache.popitem(last=False)
        return dict(**result,images=maps)

@app.post('/api/verify')
def verify(reference_signature:UploadFile,test_signature:UploadFile):
    pair=[]
    for upload in (reference_signature,test_signature):
        kind={'.png':'PNG','.jpg':'JPEG','.jpeg':'JPEG'}.get(Path(upload.filename or '').suffix.lower())
        if not kind or upload.content_type!='image/'+kind.lower():raise HTTPException(415,'Use PNG, JPG or JPEG')
        pair.append((upload.file.read(6*1024**2+1),kind))
    return analyze(pair)

@app.get('/api/test-samples')
def gallery():return list(manifest.values())
def sample(key):
    if key not in manifest:raise HTTPException(404,'Unknown sample')
    return samples/manifest[key]['filename']
@app.get('/api/test-samples/{sample_id}')
def image(sample_id:str):return FileResponse(sample(sample_id))

@app.post('/api/test-samples/{sample_id}/run')
def run(sample_id:str):
    return analyze([(sample(k).read_bytes(),'PNG') for k in ['reference',sample_id]])

@app.post('/api/test-samples/run-all')
def all_cases():
    results=[]
    for k,row in manifest.items():
        if k=='reference':continue
        r=public(run(k))
        r.pop('images')
        results.append(dict(**r,sample=k,expected=row['ground_truth']))
    return results

@app.get('/api/metrics')
def metrics():
    info=json.loads((root/'reports/metrics.json').read_text())
    path=root/'reports/robustness.json'
    if path.exists():
        extra=json.loads(path.read_text())
        info['models'].update({k:v for k,v in extra.items() if 'curves' in v and not k.startswith('Clean')})
        info['gates']={k:v for k,v in extra.items() if 'accuracy' in v}
    return info

@app.get('/api/history')
def history():
    with lock:return [public(r) for r in read()]

@app.get('/api/history/export')
def export(format:str='json'):
    rows=history()
    if format=='csv':
        out=io.StringIO()
        writer=csv.DictWriter(out,fieldnames=list(rows[0]) if rows else ['id'])
        writer.writeheader()
        writer.writerows(rows)
        return Response(out.getvalue(),media_type='text/csv',headers={'Content-Disposition':'attachment; filename=history.csv'})
    return JSONResponse(rows,headers={'Content-Disposition':'attachment; filename=history.json'})

@app.get('/api/results/{analysis_id}')
def result(analysis_id:uuid.UUID):
    for row in history():
        if row['id']==str(analysis_id):return row
    raise HTTPException(404,'Record missing')

@app.get('/api/explainability/{analysis_id}')
def explain(analysis_id:uuid.UUID):
    with lock:
        if str(analysis_id) not in cache:raise HTTPException(404,'Preview expired')
        return cache[str(analysis_id)]

@app.delete('/api/history/{analysis_id}')
def delete(analysis_id:uuid.UUID):
    with lock:
        write([r for r in read() if r['id']!=str(analysis_id)])
        cache.pop(str(analysis_id),None)
    return {'removed':True}

@app.delete('/api/history')
def clear(confirm:bool=False):
    if not confirm:raise HTTPException(400,'Confirmation required')
    with lock:
        write([])
        cache.clear()
    return {'cleared':True}

if Path('frontend/dist').exists():
    app.mount('/',StaticFiles(directory='frontend/dist',html=True))
