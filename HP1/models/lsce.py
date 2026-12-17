"""LSCE v2.1 integer geometry and masked residual path."""
import torch
from torch import nn
from torch.nn import functional as F

ARMS = ('h','l1','l2','l3')
WIDTH = {'second_cc':36,'levir_mci':3}
HAAR = ((1,1,1,1),(-1,1,-1,1),(-1,-1,1,1),(1,-1,-1,1))
AXIS = tuple((i+1)*256//28-i*256//28 for i in range(28))
CAP = tuple(i*j for i in AXIS for j in AXIS)


def validate(ds, n, device, a, b, diff, confidence, coarse, pixels, fine, features=()):
    def check(t, shape, dtype):
        if not torch.is_tensor(t) or t.shape != (n,)+shape or t.dtype != dtype or t.device != device:
            raise ValueError('LSCE expected %s %s on %s' % ((n,)+shape,dtype,device))
    if ds not in WIDTH or confidence is not None or pixels is not None or n<1:
        raise ValueError('LSCE interface')
    flags=[]
    for x in features:
        check(x,(1024,14,14),torch.float32)
        flags.append(torch.isfinite(x).all())
    check(diff,(256,256),torch.long)
    if ds=='second_cc':
        for t in (a,b):
            check(t,(256,256),torch.long)
            flags.append(((t>=-1)&(t<6)).all())
        expected=((b+1)*(a!=b)).masked_fill((a==-1)|(b==-1),-1)
        flags.append((diff==expected).all())
    else:
        if a is not None or b is not None:
            raise ValueError('MCI accepts only diff')
        flags.append(((diff>=-1)&(diff<3)).all())
    check(coarse,(196,WIDTH[ds]),torch.int32)
    check(fine,(784,WIDTH[ds]),torch.int32)
    flags.extend([(coarse>=0).all(),(fine>=0).all(),
                  (fine.sum(2)<=fine.new_tensor(CAP)).all(),
                  (quadrants(fine).sum(2)==coarse).all(),
                  (coarse.sum((1,2))==(diff>=0).sum((1,2))).all()])
    if not torch.stack(flags).all():
        raise ValueError('LSCE invalid features, maps, counts or capacity')


def quadrants(fine):
    b,_,k=fine.shape
    return fine.reshape(b,14,2,14,2,k).permute(0,1,3,2,4,5).contiguous().view(b,196,4,k)


def encode(cells,arm):
    if arm not in ARMS+('hp',):
        raise ValueError(arm)
    c=cells.long()
    totals=c.sum(-2,keepdim=True)
    n=c.sum(-1,keepdim=True)
    N=n.sum(-2,keepdim=True)
    denom=N.clamp_min(1).float()
    if arm in ('h','hp'):
        return (2*c.float()/denom).flatten(-2)
    p=totals.float()/denom
    if arm=='l1':
        d=p.new_zeros((*p.shape[:-2],3,p.shape[-1]))
    else:
        tl,tr,bl,br=(N*c-n*totals).unbind(-2)
        d=torch.stack((-tl+tr-bl+br,-tl-tr+bl+br,tl-tr-bl+br),dim=-2).float()/denom.square()
    return torch.cat((p,d),dim=-2).flatten(-2)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(64,eps=1e-5)
        self.conv=nn.Conv2d(64,64,3,padding=1,bias=False)

    def forward(self,x,m):
        h=self.norm(x.permute(0,2,3,1)).permute(0,3,1,2)
        return (x+self.conv((F.silu(h)*m).contiguous()))*m


class Encoder(nn.Module):
    def __init__(self,k,arm):
        super().__init__()
        self.arm=arm
        self.stem=nn.Conv2d(k*4,64,1,bias=False)
        self.blocks=nn.ModuleList([Block(),Block()])
        self.out=nn.Conv2d(64,512,1,bias=False)

    def layers(self,x,mask):
        m=mask.view(-1,1,14,14)
        h=self.stem(x.transpose(1,2).contiguous().view(x.size(0),-1,14,14))*m
        yield h
        for block in self.blocks:
            h=block(h,m)
            yield h
        yield (self.out(h)*m).flatten(2).transpose(1,2).contiguous()

    def forward(self,fine,near,diag=None):
        cells=quadrants(fine)
        sizes=cells.sum(-1)
        area=sizes.sum(-1)>0
        if near.dtype!=torch.bool or near.shape!=area.shape or (near & ~area).any():
            raise ValueError('nearest outside area')
        m=near & area
        x=encode(cells,self.arm)
        stem,one,two,delta=self.layers(x,m)
        with torch.no_grad():
            self.support=((x!=0)&m.unsqueeze(2)).any(1)
            if diag is not None:
                same=(sizes==sizes[:,:,:1]).all(2)
                for name,keep in [('empty',~area),('masked',area&~near),
                                  ('equal',m&same),('unequal',m&~same)]:
                    select=keep.unsqueeze(-1)
                    z=x*select
                    diag[name+'_cells']=keep.sum(1)
                    diag[name+'_x']=z.flatten(1).norm(dim=1)
                    diag[name+'_active']=(z!=0).any(1)
                    diag[name+'_coverage']=(z!=0).sum((1,2))
                    diag[name+'_stem']=(stem.flatten(2).transpose(1,2)*select).flatten(1).norm(dim=1)
        return delta
