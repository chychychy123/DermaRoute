"""Portable independent fitting of U-Net or one DINOv2 readout."""
import argparse
import copy
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from dataset import Lesions, d4
from models import UNet, DinoDecoder, encoder, extract


def loss(output, target, unet):
    if unet:
        bce = F.binary_cross_entropy_with_logits(output, target)
        prob = output.sigmoid()
    else:
        bce = F.binary_cross_entropy(output, target)
        prob = output
    dims = (1,2,3)
    dice = (2*(prob*target).sum(dims)+1)/(prob.sum(dims)+target.sum(dims)+1)
    return bce + (1-dice).mean()


@torch.no_grad()
def update(ema, net, unet):
    for key, value in net.state_dict().items():
        avg = ema.state_dict()[key]
        if not avg.is_floating_point():
            avg.copy_(value)
        elif unet:
            avg.lerp_(value,.1)
        else:
            avg.mul_(.9).add_(value, alpha=1.-.9)


def fit(args):
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    unet = args.branch == 'unet'
    net = (UNet() if unet else DinoDecoder()).to(device)
    if unet:
        net.to(memory_format=torch.channels_last)
    backbone = None if unet else encoder(args.encoder, device)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01,
                                  fused=unet and device.type=='cuda')
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,300,eta_min=1e-5)
    train, valid = [Lesions(args.root,args.source,k) for k in ('train','valid')]
    if args.check_files:
        train.check()
        valid.check()
    if args.smoke:
        train, valid = [torch.utils.data.Subset(ds,[0,1]) for ds in (train,valid)]
    out = Path(args.output)/f'{args.source}_{args.seed}'
    if not args.smoke:
        out.mkdir(exist_ok=True,parents=True)
        log = (out/(args.branch+'.jsonl')).open('x')
    rng = torch.Generator().manual_seed(args.seed)
    amp = unet and device.type=='cuda' and torch.cuda.is_bf16_supported()

    def forward(model, x):
        if unet:
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp and model.training):
                return model(x.contiguous(memory_format=torch.channels_last)).float()
        return model(extract(backbone,x),args.branch)

    best = float('inf')
    for epoch in range(1,2 if args.smoke else 301):
        net.train()
        total = 0.
        order = torch.randperm(len(train),generator=rng).tolist()
        views = torch.randint(8,(len(train),),generator=rng).tolist()
        loader = DataLoader(train, batch_size=8, sampler=order, num_workers=args.workers)
        for i,(x,y) in enumerate(loader):
            ids = views[8*i:8*i+len(x)]
            x,y = [torch.stack([d4(v,j) for v,j in zip(t,ids)]).to(device) for t in (x,y)]
            optimizer.zero_grad(set_to_none=True)
            value = loss(forward(net,x), y, unet)
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
            optimizer.step()
            total += value.item()*(1 if unet else len(x))
        schedule.step()
        update(ema,net,unet)
        row = dict(epoch=epoch,train=total/(len(loader) if unet else len(train)))
        if epoch%5==0 or args.smoke:
            with torch.no_grad():
                cost = sum(len(x)*loss(forward(ema,x.to(device)),y.to(device),unet).item()
                           for x,y in DataLoader(valid,batch_size=8))/len(valid)
            row['valid'] = cost
            if cost < best and not args.smoke:
                best = cost
                torch.save({k:v.cpu() for k,v in ema.state_dict().items()},out/(args.branch+'.pt'))
                (out/(args.branch+'.json')).write_text(json.dumps(row,allow_nan=False))
        print(row, flush=True)
        if not args.smoke:
            log.write(json.dumps(row,allow_nan=False)+'\n')
            log.flush()
    if not args.smoke:
        log.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default='datasets')
    p.add_argument('--source',choices=['isic2017','isic2018'],required=True)
    p.add_argument('--branch',choices=['unet','h5','h11','joint'],required=True)
    p.add_argument('--seed',type=int,choices=[42,43,44],default=42)
    p.add_argument('--encoder',default='weights/dino.pt')
    p.add_argument('--output',default='runs')
    p.add_argument('--workers',type=int,default=0)
    p.add_argument('--device',default='cpu')
    p.add_argument('--check-files',action='store_true')
    p.add_argument('--smoke',action='store_true',help='Two training and validation images, no checkpoints')
    fit(p.parse_args())
