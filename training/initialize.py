import copy,json,os,time
import cv2 as cv
import numpy as np
import torch as t
import torch.nn.functional as F
from training.data import setup,fixtures,dataset,root
from models.features import features
from models.net import Net,device,version,compare,anomaly,load,batch
from sklearn.metrics import roc_curve

path=root/'checkpoints/ssn.pt'
def data(split):
    folder=root/'datasets'/split
    rows=json.loads((folder/'manifest.json').read_text())
    return batch([features(cv.imread(str(folder/r['file']),0))[0] for r in rows])

def pairs(n):
    i=t.arange(0,n,4,device=device)
    return t.cat([i,i,i,i]),t.cat([i+1,i+2,i.roll(1)+1,i.roll(2)+2]),t.cat([t.ones_like(i)]*2+[t.zeros_like(i)]*2).float()

def loss(model,x):
    z,g,l,_=model(*x)
    a,b,y=pairs(len(z))
    def contrast(e):
        d=(e[a]-e[b]).norm(dim=1)
        return (y*d.square()+(1-y)*F.relu(1-d).square()).mean()
    labels=(t.arange(len(z),device=device)%4==3).float()
    losses=[contrast(z),F.binary_cross_entropy_with_logits(l,labels),contrast(g),z.var(0).sum()]
    return sum(float(w)*val for w,val in zip(os.getenv('LOSS_WEIGHTS','1,1,0.2,0.01').split(','),losses,strict=True))

def threshold(y,s):
    fp,tp,th=roc_curve(y.cpu(),s.cpu(),drop_intermediate=False)
    i=np.argmax(tp-fp)
    return float((th[i]+th[min(i+1,len(th)-1)])/2) if i else .5

def train():
    t.manual_seed(27)
    x,v=data('training'),data('validation')
    m=Net().to(device)
    m.mu.copy_(x[3].mean(0))
    m.sd.copy_(x[3].std(0).clamp_min(.001))
    opt=t.optim.AdamW(m.parameters(),lr=.003)
    scheduler=t.optim.lr_scheduler.CosineAnnealingLR(opt,20)
    best=float('inf')
    logs=[]
    for epoch in range(20):
        m.train()
        train_loss=[]
        for ids in t.utils.data.DataLoader(range(len(x[0])//4),batch_size=12,shuffle=True):
            idx=(ids[:,None]*4+t.arange(4)).flatten()
            inputs=[u[idx] for u in x]
            inputs[0]=inputs[0]+t.randn_like(inputs[0])*.01
            opt.zero_grad()
            val=loss(m,inputs)
            val.backward()
            opt.step()
            train_loss.append(val.item())
        scheduler.step()
        m.eval()
        with t.no_grad(): score=loss(m,v).item()
        logs.append(dict(epoch=epoch+1,training=float(np.mean(train_loss)),validation=score))
        print(logs[-1],flush=True)
        if score<best:
            weights=copy.deepcopy(m.state_dict())
            best,last=score,epoch
        if epoch-last>=5:break
    m.load_state_dict(weights)
    with t.no_grad():
        z,g,l,_=m(*v)
        a,b,y=pairs(len(z))
        cnn,graph,fused=compare(z,g,a,b)
        state=dict(weights=weights,version=version,logs=logs,epoch=last+1,
          identity=threshold(y,fused),cnn=threshold(y,cnn),graph=threshold(y,graph),
          spoof=threshold(t.arange(len(l))%4==3,l.sigmoid()),
          center=x[-1].mean(0),precision=t.linalg.inv(t.cov(x[-1].T)+t.eye(5,device=device)*.0001))
        state['limit']=float(t.quantile(anomaly(v[-1],state),.99))
    temp=path.with_suffix('.tmp')
    t.save(state,temp)
    temp.replace(path)
    (root/'logs/training.json').write_text(json.dumps(logs,indent=2))

if __name__=='__main__':
    setup()
    fixtures()
    dataset()
    try: load(path)
    except Exception:
        train()
    from evaluation.report import evaluate
    evaluate(*load(path))
