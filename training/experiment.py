import json,os,time
import torch as t
from models.research import Enhanced,LocalViT
from training.initialize import data,pairs,threshold,device,root
from evaluation.report import metrics

def run():
    t.manual_seed(27)
    vit=os.getenv('VIT_WEIGHTS')
    model=(LocalViT(os.environ['VIT_NAME'],vit) if vit else Enhanced()).to(device)
    name='local_vit' if vit else 'compact_v2'
    opt=t.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=.001)
    train,val,test=[data(k)[0] for k in ('training','validation','testing')]
    def score(x):
        if vit:
            return model(x)[0],(t.arange(len(x),device=device)%4==3).float()
        a,b,y=pairs(len(x))
        return model(x,a,b)[0],y
    def objective(s,y):
        if vit:return t.nn.functional.binary_cross_entropy_with_logits(s,y)
        d=(2-2*s).clamp_min(1e-7).sqrt()
        return (y*d.square()+(1-y)*t.relu(1-d).square()).mean()
    @t.no_grad()
    def evaluate(x):
        model.eval()
        chunks=[score(row) for row in x.split(32)]
        return tuple(t.cat(v) for v in zip(*chunks))
    logs=[]
    for epoch in range(10):
        model.train()
        losses=[]
        for ids in t.randperm(len(train)//4).split(8):
            x=train.reshape(-1,4,1,48,128)[ids].flatten(0,1)
            loss=objective(*score(x))
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        s,y=evaluate(val)
        logs.append(dict(epoch=epoch+1,training=sum(losses)/len(losses),validation=objective(s,y).item()))
        print(logs[-1],flush=True)
    cutoff=threshold(y,s)
    start=time.perf_counter()
    s,y=evaluate(test)
    results=metrics(y.cpu(),s.cpu(),cutoff,bool(vit))
    results.update(threshold=cutoff,ms_per_trial=1000*(time.perf_counter()-start)/len(y),
                   parameters=sum(p.numel() for p in model.parameters()))
    t.save(dict(weights=model.state_dict(),threshold=cutoff),root/f'checkpoints/{name}.pt')
    (root/f'logs/{name}.json').write_text(json.dumps(logs))
    (root/f'reports/{name}.json').write_text(json.dumps(results))
    print(name,results['Accuracy'])

if __name__=='__main__':run()
