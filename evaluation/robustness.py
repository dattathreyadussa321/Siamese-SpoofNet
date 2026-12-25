"""Use the baseline pair list for all architectures. Change probes only."""
from training.initialize import root,path,data,pairs,device,load,batch
from models.research import Enhanced
from models.features import features
from models.net import compare,anomaly
from evaluation.report import metrics
import torch as t
import cv2 as cv
import json,time

@t.no_grad()
def run():
    m,s=load(path)
    folder=root/'datasets/testing'
    rows=json.loads((folder/'manifest.json').read_text())
    raw=[cv.imread(str(folder/r['file']),0) for r in rows]
    x=data('testing')
    a,b,y=pairs(len(raw))
    report={}
    checkpoint=root/'checkpoints/compact_v2.pt'
    if checkpoint.exists():
        model=Enhanced().to(device)
        state=t.load(checkpoint,weights_only=True,map_location=device)
        model.load_state_dict(state['weights'])
        model.eval()
        val=data('validation')[0]
        u,v,labels=pairs(len(val))
        from training.initialize import threshold
        cutoff=threshold(labels,model(val,u,v)[0])
        start=time.perf_counter()
        score,weights=model(x[0],a,b)
        score=score.cpu()
        duration=time.perf_counter()-start
        result=metrics(y.cpu(),score,cutoff)
        result.update(ms_per_trial=duration*1000/len(a),MB=checkpoint.stat().st_size/1e6)
        report['Compact V2']=result
        cv.imwrite(str(root/'reports/cross_attention.png'),cv.normalize(weights[0].cpu().numpy(),None,0,255,cv.NORM_MINMAX,dtype=cv.CV_8U))
    for label,transform in [('Clean',lambda im:im),
                            ('JPEG 55',lambda im:cv.imdecode(cv.imencode('.jpg',im,[cv.IMWRITE_JPEG_QUALITY,55])[1],0)),
                            ('Half scale',lambda im:cv.resize(im,None,fx=.5,fy=.5,interpolation=cv.INTER_AREA))]:
        inp=batch([features(transform(im) if i%4 else im)[0] for i,im in enumerate(raw)])
        z,g,l,_=m(*inp)
        _,_,sim=compare(z,g,a,b)
        report[label+' identity']=metrics(y.cpu(),sim.cpu(),s['identity'])
        test=t.arange(len(l),device=device)%4!=0
        targets=(t.arange(len(l),device=device)%4==3)[test]
        report[label+' spoof']=metrics(targets.cpu(),l[test].sigmoid().cpu(),s['spoof'],True)
        # 80 match, 80 mismatch, 40 manipulated trials. Review counts as failure to accept.
        anchors=t.arange(0,len(raw),4,device=device)
        left,right=t.cat((a,anchors)),t.cat((b,anchors+3))
        truth=t.cat([y,t.zeros_like(anchors)])
        _,_,score=compare(z,g,left,right)
        ratio=anomaly(inp[-1],s)/s['limit']
        good=score>=s['identity']+.035
        clean=l[right].sigmoid()<=s['spoof']-.06
        known=(ratio[left]<=1)&(ratio[right]<=1)
        for key,mask in [('identity',good),('with texture',good&clean),('with anomaly',good&known),('all gates',good&clean&known)]:
            report[label+' / '+key]=dict(accuracy=(mask==truth).float().mean().item(),
              accepted_attacks=int(mask[-40:].sum()),rejected_matches=int((~mask[:80]).sum()))
    (root/'reports/robustness.json').write_text(json.dumps(report,indent=2))
    for key,r in report.items():print(key,r.get('Accuracy',r.get('accuracy')))
if __name__=='__main__':run()
