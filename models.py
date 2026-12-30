from torch import nn
import torch
import torch.nn.functional as F
def double(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.BatchNorm2d(b),nn.ReLU(inplace=True),
                nn.Conv2d(b,b,3,padding=1),nn.BatchNorm2d(b),nn.ReLU(inplace=True))
class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        w=[32,64,128,256,512]
        self.down=nn.ModuleList(double(a,b) for a,b in zip([3]+w,w))
        self.up=nn.ModuleList(nn.ConvTranspose2d(c,c//2,2,2) for c in reversed(w[1:]))
        self.join=nn.ModuleList(double(c,c//2) for c in reversed(w[1:]))
        self.head=nn.Conv2d(32,1,1)
    def forward(self,x):
        states=[]
        for k,block in enumerate(self.down):
            x=block(F.max_pool2d(x,2) if k else x);states.append(x)
        for up,join,skip in zip(self.up,self.join,states[-2::-1]):
            x=join(torch.cat((skip,up(x)),dim=1))
        return self.head(x)
def conv(cin,cout,k):
    return nn.Sequential(nn.Conv2d(cin,cout,k,padding=k//2,bias=False),nn.GroupNorm(8,cout),nn.GELU())


class DinoDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(conv(768,128,1),conv(128,128,3))
        self.up=nn.ModuleList([conv(128,64,3),conv(64,32,3),conv(32,16,3)])
        self.final=nn.Conv2d(16,1,1)
    def forward(self, features, branch):
        low, high = features
        if branch == 'h5':
            high = torch.zeros_like(high)
        elif branch == 'h11':
            low = torch.zeros_like(low)
        elif branch != 'joint':
            raise ValueError(branch)
        x = self.stem(torch.cat((low, high), dim=1))
        for block in self.up:
            x = block(F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False))
        return self.final(x).sigmoid()


def restore(model, path, device):
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return model.eval().to(device)


def encoder(path, device):
    import os
    os.environ['XFORMERS_DISABLED'] = '1'
    from dinov2.models.vision_transformer import vit_small
    net = vit_small(patch_size=14, img_size=518, init_values=1., block_chunks=0,
                    num_register_tokens=4, interpolate_antialias=True, interpolate_offset=0.)
    return restore(net, path, device).requires_grad_(False)


@torch.no_grad()
def extract(net, x, archived=True):
    x = F.interpolate(x, size=448, mode='bicubic', align_corners=False, antialias=True).clamp(0, 1)
    mean = x.new_tensor([.485,.456,.406])[None,:,None,None]
    std = x.new_tensor([.229,.224,.225])[None,:,None,None]
    maps = net.get_intermediate_layers((x-mean)/std, n=[5,11], reshape=True, norm=True)
    return tuple(f.half().float() for f in maps) if archived else maps


def route(u, contour, region):
    """Equations 1-3, NCHW probabilities. Online FP32 inference."""
    m = F.avg_pool2d(F.pad(u, [7]*4, mode='reflect'), 15, 1)
    r = 4*m*(1-m)
    U, C, R = [torch.logit(p, eps=1e-4).clamp(-6,6) for p in (u, contour, region)]
    return ((U + (1.75-1.5*r)*R + (.25+1.5*r)*C)/3).sigmoid()


class DermaRoute(nn.Module):
    def __init__(self, weights, source, seed, device='cpu'):
        super().__init__()
        from pathlib import Path
        root = Path(weights)
        path = root / f'{source}_{seed}'
        self.backbone = encoder(root/'dino.pt', device)
        self.unet = restore(UNet(), path/'unet.pt', device)
        self.h5 = restore(DinoDecoder(), path/'h5.pt', device)
        self.h11 = restore(DinoDecoder(), path/'h11.pt', device)
        self.eval()

    def components(self, x, archived=False):
        f = extract(self.backbone, x, archived)
        return self.unet(x).sigmoid(), self.h5(f,'h5'), self.h11(f,'h11')

    def forward(self, x):
        return route(*self.components(x))
