import torch as t
from torch import nn
import torch.nn.functional as F
import os
t.set_num_threads(min(4,os.cpu_count() or 1))
device='cuda' if t.cuda.is_available() else 'cpu'
version='SSN-1.0'
def block(i,o):
    return nn.Sequential(nn.Conv2d(i,o,3,padding=1),nn.BatchNorm2d(o),nn.ReLU(),nn.MaxPool2d(2))

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn=nn.Sequential(block(1,8),block(8,16),block(16,24))
        self.emb=nn.Sequential(nn.AvgPool2d(2),nn.Flatten(),nn.Linear(576,64))
        self.gat=nn.Linear(5,48)
        self.graph=nn.Sequential(nn.Linear(16,24),nn.ReLU(),nn.Linear(24,16))
        self.spoof=nn.Sequential(nn.Linear(36,24),nn.ReLU(),nn.Linear(24,1))
        self.register_buffer('mu',t.zeros(12))
        self.register_buffer('sd',t.ones(12))
    def forward(self,img,nodes,adj,f,stats):
        maps=self.cnn(img)
        z=F.normalize(self.emb(maps))
        q,k,v=self.gat(nodes).chunk(3,-1)
        att=(q@k.transpose(1,2)/4+adj.log()).softmax(-1)
        graph=F.normalize(self.graph((att@v).mean(1)))
        logit=self.spoof(t.cat([maps.mean((2,3)),((f-self.mu)/self.sd).clamp(-5,5)],1)).flatten()
        return z,graph,logit,maps

def batch(rows):
    import numpy as np
    return tuple(t.as_tensor(np.stack(column),dtype=t.float32,device=device) for column in zip(*rows))

def compare(z,g,a,b):
    cnn=(z[a]*z[b]).sum(-1).clamp(-1,1)
    graph=(g[a]*g[b]).sum(-1).clamp(-1,1)
    gate=.12*t.exp(-2*(cnn-graph).abs())
    return cnn,graph,cnn*(1-gate)+graph*gate

def anomaly(x,state):
    delta=x-state['center']
    return ((delta@state['precision'])*delta).sum(-1).clamp_min(0).sqrt()

def load(path):
    state=t.load(path,map_location=device,weights_only=True)
    if state['version']!=version:raise ValueError('Version mismatch')
    model=Net().to(device)
    model.load_state_dict(state['weights'])
    return model.eval(),state
