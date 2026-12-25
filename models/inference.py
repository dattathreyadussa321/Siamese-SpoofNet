import base64,cv2 as cv, numpy as np,torch as t
from hashlib import sha256
from models.net import compare,anomaly,batch,device,version
from models.features import features,scale

def fingerprint(data,img):
    d=cv.dct(np.float32(cv.resize(img,(32,32),interpolation=cv.INTER_AREA)))[:8,:8]
    return [sha256(data).hexdigest(),np.packbits(d>np.median(d)).tobytes().hex()]

def replay(a,b):
    if a[0]==b[0]:return 'Exact duplicate'
    if (int(a[1],16)^int(b[1],16)).bit_count()<=4:return 'Possible near duplicate'
    return ''

def encode(img):
    if max(img.shape)>384:img=cv.resize(img,(384,192))
    return 'data:image/png;base64,'+base64.b64encode(cv.imencode('.png',img)[1]).decode()

def decision(identity,spoof,ratio,state):
    margin=identity-state['identity']
    diff=spoof-state['spoof']
    if ratio>1:return 'INCONCLUSIVE','Stroke geometry is outside the validation range.'
    if abs(diff)<.06:return 'INCONCLUSIVE','Manipulation evidence is close to the decision threshold.'
    if diff>0:return 'AI-GENERATED','The texture classifier found patterns similar to simulated manipulation. AI origin is unconfirmed.'
    if abs(margin)<.035:return 'INCONCLUSIVE','Identity evidence is too close to the threshold.'
    if margin<0:return 'FRAUD','Identity similarity is below threshold. A mismatch cannot establish intent.'
    return 'ORIGINAL','Identity similarity exceeds threshold and the manipulation check is below threshold.'

def predict(model,state,ref,test):
    parts=[features(img,True) for img in (ref,test)]
    if not all(parts):
        return dict(label='INCONCLUSIVE',reason='Insufficient evidence. Supply a clear, tightly cropped signature on light paper.',scores={},images={})
    x=batch([p[0] for p in parts])
    z,g,l,maps=model(*x)
    cnn,graph,fused=compare(z,g,0,1)
    cam=t.autograd.grad(cnn,maps)[0][1].mean((1,2),keepdim=True)
    activation=(cam*maps[1]).sum(0).relu().detach().cpu().numpy()
    images={'Reference normalized':parts[0][1]['Normalized'],**parts[1][1],
      'Identity Grad-CAM':cv.applyColorMap(scale(cv.resize(activation,(128,48))),cv.COLORMAP_TURBO)}
    identity=float(fused.detach())
    spoof=l[1].sigmoid().item()
    ratio=anomaly(x[-1],state).max().item()/state['limit']
    label,reason=decision(identity,spoof,ratio,state)
    uncertainty=max(min(1,ratio*.5),1-min(1,abs(identity-state['identity'])/.25,abs(spoof-state['spoof'])/.3))
    scores={'Identity similarity':identity,'AI / manipulation':spoof,'Forgery proxy':1-max(0,identity),
      'Anomaly ratio':ratio,'Uncertainty':uncertainty,'Graph cosine':graph.item(),'CNN cosine':cnn.item(),'Euclidean distance':(z[0]-z[1]).norm().item()}
    return dict(label=label,reason=reason,scores={k:round(v,4) for k,v in scores.items()},
      images={k:encode(v) for k,v in images.items()})
