"""Small ConvNeXt V2 experiment and optional local ViT adaptation."""
import torch
from torch import nn
from torch.nn import functional as F

class GRN(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.gamma=nn.Parameter(torch.zeros(c))
        self.beta=nn.Parameter(torch.zeros(c))
    def forward(self,x):
        r=x.norm(dim=(1,2),keepdim=True)
        return x+self.gamma*x*r/(r.mean(-1,keepdim=True)+1e-6)+self.beta

class Block(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.dw=nn.Conv2d(c,c,7,padding=3,groups=c)
        self.ff=nn.Sequential(nn.LayerNorm(c),nn.Linear(c,4*c),nn.GELU(),GRN(4*c),nn.Linear(4*c,c))
        self.channel=nn.Sequential(nn.Conv2d(c,c//4,1),nn.ReLU(),nn.Conv2d(c//4,c,1))
        self.space=nn.Conv2d(2,1,7,padding=3)
    def forward(self,x):
        a=self.ff(self.dw(x).permute(0,2,3,1)).permute(0,3,1,2)
        a=a*(self.channel(a.mean((2,3),True))+self.channel(a.amax((2,3),True))).sigmoid()
        return x+a*self.space(torch.cat([a.mean(1,True),a.amax(1,True)],1)).sigmoid()

class Enhanced(nn.Module):
    def __init__(self):
        super().__init__()
        self.first=nn.Sequential(nn.Conv2d(1,16,4,4),Block(16))
        self.second=nn.Sequential(nn.Conv2d(16,32,2,2),Block(32))
        self.cross=nn.MultiheadAttention(48,4,batch_first=True)
        self.embed=nn.Linear(48*12,64)
    def encode(self,x):
        a=self.first(x)
        b=self.second(a)
        return torch.cat([F.avg_pool2d(a,2),b],1).flatten(2).transpose(1,2)
    def forward(self,x,a,b):
        tokens=self.encode(x)
        def attend(p,q):
            out,weights=self.cross(p,q,q)
            grid=(p+out).transpose(1,2).reshape(-1,48,6,16)
            return F.normalize(self.embed(F.adaptive_avg_pool2d(grid,(2,6)).flatten(1))),weights
        left,weights=attend(tokens[a],tokens[b])
        right,_=attend(tokens[b],tokens[a])
        return (left*right).sum(1),weights

class Adapter(nn.Module):
    def __init__(self,layer,rank):
        super().__init__()
        self.base=layer
        self.down=nn.Linear(layer.in_features,rank,bias=False)
        self.up=nn.Linear(rank,layer.out_features,bias=False)
        nn.init.zeros_(self.up.weight)
    def forward(self,x):return self.base(x)+self.up(self.down(x))

class LocalViT(nn.Module):
    """Only use with authorized, compatible timm weights. No network access."""
    def __init__(self,name,path,rank=4):
        super().__init__()
        import timm
        self.model=timm.create_model(name,pretrained=False,num_classes=0)
        self.model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        self.model.requires_grad_(False)
        for block in self.model.blocks:
            block.attn.qkv=Adapter(block.attn.qkv,rank)
        self.head=nn.Linear(2*self.model.num_features,1)
    def forward(self,x):
        cfg=self.model.pretrained_cfg
        x=F.interpolate(1-x,cfg['input_size'][1:],mode='bilinear').expand(-1,3,-1,-1)
        x=(x-x.new_tensor(cfg['mean'])[None,:,None,None])/x.new_tensor(cfg['std'])[None,:,None,None]
        tokens=self.model.forward_features(x)
        patches=tokens[:,self.model.num_prefix_tokens:]
        embedding=torch.cat((tokens[:,0],patches.mean(1)),1)
        return self.head(embedding).flatten(),embedding,patches
