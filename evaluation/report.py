import torch as t
import numpy as np
import json,time,psutil
from sklearn import metrics as sk
from training.initialize import root,path,data,pairs,compare,anomaly

def metrics(y,s,th,attack=False):
    y,s=np.asarray(y),np.asarray(s)
    p=s>=th
    fp,tp,_=sk.roc_curve(y,s,drop_intermediate=False)
    fn=1-tp
    i=abs(fp-fn).argmin()
    cm=sk.confusion_matrix(y,p)
    a,b,c,d=map(int,cm.flatten())
    result=dict(Accuracy=sk.accuracy_score(y,p),Precision=sk.precision_score(y,p,zero_division=0),
      Recall=sk.recall_score(y,p),F1=sk.f1_score(y,p),AUC=sk.roc_auc_score(y,s),
      EER=(fn[i]+fp[i])/2,confusion=cm.tolist(),
      curves=[dict(FPR=x,TPR=y,FNR=1-y) for x,y in zip(fp,tp)])
    if attack:result.update(APCER=c/(c+d),BPCER=b/(a+b),ACER=(c/(c+d)+b/(a+b))/2)
    else:result.update(FAR=b/(a+b),FRR=c/(c+d))
    return result

@t.no_grad()
def evaluate(m,state):
    x=data('testing')
    z,g,l,_=m(*x)
    a,b,y=pairs(len(z))
    report={}
    for name,s,k in zip(['CNN','Graph','CNN + graph'],compare(z,g,a,b),['cnn','graph','identity']):
        report[name]=metrics(y.cpu(),s.cpu(),state[k])
    report['Periodic manipulation']=metrics(np.arange(len(l))%4==3,l.sigmoid().cpu(),state['spoof'],True)
    start=time.perf_counter()
    for i in range(20):m(*(r[2*i:2*i+2] for r in x))[0].cpu()
    info=dict(models=report,logs=state['logs'],epoch=state['epoch'],MB=path.stat().st_size/1e6,
      pair_forward_ms=(time.perf_counter()-start)*50,RSS_MB=psutil.Process().memory_info().rss/1e6,
      rejected=int((anomaly(x[-1],state)>state['limit']).sum()),images=len(l))
    (root/'reports/metrics.json').write_text(json.dumps(info,indent=2))
    print({k:v['Accuracy'] for k,v in report.items()})
