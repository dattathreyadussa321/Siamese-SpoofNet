import cv2 as cv
import numpy as np
from pathlib import Path
from hashlib import sha256
import json, os
from scipy.interpolate import CubicSpline

root=Path(os.getenv("STORE","storage"))
samples=Path("test_samples")
def setup():
    for folder in "uploads/reference uploads/testing datasets/training datasets/testing datasets/validation checkpoints results explainability/heatmaps explainability/fft explainability/wavelets explainability/stroke_graphs history reports logs config temp".split():
        (root/folder).mkdir(parents=True,exist_ok=True)

def draw(writer,variant):
    w=np.random.default_rng(writer)
    v=np.random.default_rng(writer*100+variant)
    n=w.integers(6,13)
    pts=[(16,92)]
    for i in range(n):
        x=28+254*i/n
        y=w.uniform(72,100)-i*1.7
        h=w.uniform(15,68)
        pts.extend([(x,y),(x+w.uniform(-6,30),y-h),(x+w.uniform(-7,10),y+w.uniform(-8,29))])
    pts.extend([(305,65),(250,92),(w.uniform(35,180),111)])
    p=np.array(pts)+v.normal(0,1.35,(len(pts),2))
    path=CubicSpline(np.arange(len(p)),p)(np.linspace(0,len(p)-1,900))
    a=np.full((144,340),255,np.uint8)
    cv.polylines(a,[np.int32(path)],False,int(v.integers(10,65)),int(v.integers(1,3)),cv.LINE_AA)
    return a

def manipulate(a,i):
    y,x=np.indices(a.shape)
    return np.uint8(a.astype(float)*(1-(.06+.01*(i%5))*((x+y)%2)))

def fixtures():
    samples.mkdir(exist_ok=True)
    ref=draw(901,0)
    blank=np.full_like(ref,255)
    grid=blank.copy()
    grid[:,::8]=grid[::9,:]=0
    items=[
    ('reference','REFERENCE',ref,'trusted fictional writer 901'),
    ('original','ORIGINAL',draw(901,1),'second rendering of writer 901'),
    ('ai_generated','AI-GENERATED',None,'unseen generative source'),
    ('fraud','FRAUD',draw(902,0),'different fictional writer 902'),
    ('replay','REPLAY',ref,'byte reuse'),
    ('unknown','INCONCLUSIVE',grid,'held-out lattice'),
    ('low_quality','INCONCLUSIVE',cv.resize(ref,(38,16)),'undersampling'),
    ('blank','INCONCLUSIVE',blank,'no ink'),
    ('simulation','AI-GENERATED',manipulate(draw(901,2),3),'simulated periodic manipulation')]
    manifest=[]
    for key,label,img,purpose in items:
        name='reference_original.png' if key=='reference' else f'test_{key}.png'
        path=samples/name
        if img is not None: cv.imwrite(str(path),img)
        if not path.exists(): continue
        manifest.append(dict(id=key,filename=name,ground_truth=label,purpose=purpose,synthetic=True,
         excluded_from_training=True,source='OpenAI imagegen' if img is None else 'training.data',
         provenance='exec-a30059b7-03e8-4945-9bff-742ec0428b47, original fictional abstract mark' if img is None else 'deterministic procedural rendering v1',
         sha256=sha256(path.read_bytes()).hexdigest()))
    (samples/'manifest.json').write_text(json.dumps(manifest,indent=2))

def dataset():
    seen=set()
    for split,start,count in [('training',1,96),('validation',101,32),('testing',201,40)]:
        rows=[]
        for i in range(start,start+count):
            for j in range(4):
                a=draw(i,j)
                if j==3: a=manipulate(a,i)
                name=f'{i}-{j}.png'
                digest=sha256(a.tobytes()).hexdigest()
                assert digest not in seen
                seen.add(digest)
                path=root/'datasets'/split/name
                if not path.exists() or sha256(cv.imread(str(path),0).tobytes()).hexdigest()!=digest:
                    cv.imwrite(str(path),a)
                rows.append(dict(writer=i,file=name,pixels=digest,manipulated=j==3))
        (root/'datasets'/split/'manifest.json').write_text(json.dumps(rows))
