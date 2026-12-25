import io,json,hashlib
import cv2 as cv
import numpy as np
import pytest
from fastapi.testclient import TestClient
from backend import main as api
from models.features import features
from models.inference import fingerprint,replay,decision
from models.net import batch,anomaly
from training.data import samples,root

@pytest.fixture
def client(tmp_path,monkeypatch):
    monkeypatch.setattr(api,'file',tmp_path/'history.json')
    api.write([])
    return TestClient(api.app)

def payload(key='original'):
    return {k:(name,(samples/name).read_bytes(),'image/png') for k,name in
     [('reference_signature','reference_original.png'),('test_signature','test_'+key+'.png')]}

def test_features():
    raw=cv.imread(str(samples/'reference_original.png'),0)
    values,images=features(raw,True)
    assert np.isfinite(values[3]).all() and values[2].shape==(48,48)
    assert all(images[k].max()>0 for k in ['FFT','Haar wavelets','Skeleton','Stroke graph'])
    assert features(np.full_like(raw,255)) is None
    x=batch([values,values])
    z,g,_,_=api.model(*x)
    assert abs((z[0]@z[1]).item()-1)<1e-5
    assert anomaly(x[-1],api.state).min()>=0
    h=fingerprint(raw.tobytes(),raw)
    assert replay(h,h)=='Exact duplicate'

def test_policy():
    state=dict(identity=.75,spoof=.5)
    assert decision(1,.99,.2,state)[0]=='AI-GENERATED'
    assert decision(.1,.1,.2,state)[0]=='FRAUD'
    assert decision(.99,.1,1.1,state)[0]=='INCONCLUSIVE'
    assert decision(.75,.1,.3,state)[0]=='INCONCLUSIVE'

@pytest.mark.parametrize('url',['health','ready','test-samples','models','metrics','docs'])
def test_routes(client,url):
    assert client.get('/api/'+url).status_code==200

@pytest.mark.parametrize('key',['reference_signature','test_signature'])
def test_invalid(client,key):
    files=payload()
    files.pop(key)
    assert client.post('/api/verify',files=files).status_code==422
    for filename,content,status in [('x.png',b'bad',422),('x.svg',b'bad',415),('x.png',b'x'*6300000,413)]:
        files[key]=(filename,content,'image/png')
        assert client.post('/api/verify',files=files).status_code==status

def test_history(client):
    item=client.post('/api/verify',files=payload()).json()
    key=item['id']
    assert len(item['images'])>=8
    assert client.get('/api/results/'+key).json()['scores']==item['scores']
    assert client.get('/api/explainability/'+key).json()==item['images']
    assert client.post('/api/test-samples/original/run').json()['scores']==item['scores']
    assert 'fingerprints' not in client.get('/api/history/export').text
    assert client.delete('/api/history/'+key).is_success
    assert client.get('/api/explainability/'+key).status_code==404
    assert client.delete('/api/history').status_code==400
    assert client.delete('/api/history?confirm=true').is_success
    assert json.loads(api.file.read_text())==[]

def test_cases(client):
    for row in api.manifest.values():
        assert hashlib.sha256(client.get('/api/test-samples/'+row['id']).content).hexdigest()==row['sha256']
    cases=client.post('/api/test-samples/run-all').json()
    for r in cases:
        assert r['label'] in ['FRAUD','ORIGINAL','AI-GENERATED','INCONCLUSIVE']
        if r['sample']=='replay':assert r['replay']
        if r['sample'] in ['blank','low_quality']:assert r['label']=='INCONCLUSIVE'
        r['outcome']='PASS' if (bool(r['replay']) if r['expected']=='REPLAY' else r['label']==r['expected']) else 'FAILED'
    (root/'reports/gallery.json').write_text(json.dumps(cases,indent=2))
