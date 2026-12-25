"""Import consented research cohorts into an isolated STORE. No remote fetching."""
import json,os,sys
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import cv2 as cv
import numpy as np
from training.data import root,setup,samples
from models.features import features

def prepare(manifest):
    if not os.environ.get('STORE') or root.resolve()==Path('storage').resolve():
        raise ValueError('Set STORE to a separate research directory')
    records=json.loads(manifest.read_text())
    seen=set()
    for p in samples.glob('*.png'):
        seen.add(sha256(cv.imread(str(p),0).tobytes()).hexdigest())
    by_writer=defaultdict(list)
    splits={}
    held=os.getenv('HOLD_OUT_FAMILY')
    for r in records:
        if not (r['authorization'] and r['source'] and r['provenance']):
            raise ValueError('Missing permission record')
        writer=r['writer']
        split=r['split']
        if split not in ('training','validation','testing') or splits.setdefault(writer,split)!=split:
            raise ValueError('Invalid split or writer leakage')
        if r['label']=='spoof' and (not r['family'] or (held and (r['family']==held)!=(split=='testing'))):
            raise ValueError('Invalid family assignment')
        p=(manifest.parent/r['file']).resolve()
        if not p.is_relative_to(manifest.parent.resolve()):raise ValueError('Unsafe path')
        raw=p.read_bytes()
        if sha256(raw).hexdigest()!=r['sha256']:raise ValueError('Hash mismatch')
        image=cv.imdecode(np.frombuffer(raw,np.uint8),0)
        if image is None or features(image) is None:raise ValueError('Invalid research image')
        signature=sha256(image.tobytes()).hexdigest()
        if signature in seen:raise ValueError('Duplicate pixels')
        seen.add(signature)
        by_writer[writer].append((r,image))
    setup()
    for split in ['training','validation','testing']:
        folder=root/'datasets'/split
        out=[]
        for writer,rows in by_writer.items():
            if splits[writer]!=split:continue
            rows.sort(key=lambda item:item[0]['label'])
            if [r['label'] for r,img in rows]!=['genuine']*3+['spoof']:
                raise ValueError('Each writer requires three genuine samples and one documented spoof')
            for r,image in rows:
                name=str(len(out))+'.png'
                if not cv.imwrite(str(folder/name),image):raise OSError('Could not save research sample')
                out.append(dict(r,file=name))
        if len(out)<12 or (split=='training' and (len(out)//4)%12 in [1,2]):
            raise ValueError('Each split needs at least three writers. Avoid final batches of one or two writers.')
        (folder/'manifest.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    prepare(Path(sys.argv[1]))
    from training.initialize import train,path,load
    from evaluation.report import evaluate
    train()
    evaluate(*load(path))
