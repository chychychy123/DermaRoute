"""Inference on one RGB image or an evaluation split."""
import argparse
import json
from pathlib import Path

import torch
import cv2
import numpy as np

from dataset import read, Lesions
from models import DermaRoute, DinoDecoder, restore, extract
from data.fusion import predict


def band(a):
    eroded = cv2.erode(a.astype('uint8'),np.ones((3,3),np.uint8),iterations=7,
                       borderType=cv2.BORDER_CONSTANT,borderValue=0)
    return a & ~eroded.astype(bool)


def counts(a, b):
    x,y = band(a),band(b)
    return np.array([(a&b).sum(),(a&~b).sum(),(~a&b).sum(),
                     (x&y).sum()/(x|y).sum() if (x|y).any() else 1.],dtype=float)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',default='weights')
    p.add_argument('--source',choices=['isic2017','isic2018'],default='isic2017')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',default='cpu')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--batch',type=int,default=4)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--image')
    mode.add_argument('--dataset',choices=['isic2017','isic2018','ph2'])
    p.add_argument('--root',default='datasets')
    p.add_argument('--check-files',action='store_true')
    p.add_argument('--joint',action='store_true',help='Also evaluate the concatenated-feature control')
    args = p.parse_args()
    torch.set_num_threads(4)
    model = DermaRoute(args.weights,args.source,args.seed,args.device)
    out = args.out
    if args.image:
        prob = model(read(args.image)[None].to(args.device))[0,0].cpu().numpy()
        out.mkdir(parents=True,exist_ok=False)
        np.save(out/'probability.npy',prob)
        if not cv2.imwrite(str(out/'mask.png'),(prob>=.5).astype('uint8')*255):
            raise OSError(out)
        return
    if args.dataset not in (args.source,'ph2'):
        p.error('Choose the matching held-out split or ph2.')
    ds = Lesions(args.root,args.dataset,'test')
    if args.check_files:
        ds.check()
    totals = {}
    if args.joint:
        path = Path(args.weights)/f'{args.source}_{args.seed}'/'joint.pt'
        joint = restore(DinoDecoder(),path,args.device)
    for x,y in torch.utils.data.DataLoader(ds,batch_size=args.batch):
        x = x.to(args.device)
        f = extract(model.backbone,x)
        maps = model.unet(x).sigmoid(), model.h5(f,'h5'), model.h11(f,'h11')
        if args.joint:
            joint_maps = joint(f,'joint')[:,0].cpu().numpy()
        for i,((u,c,r),target) in enumerate(zip(zip(*(m[:,0].cpu().numpy() for m in maps)),y[:,0].numpy())):
            # The paper stored transformer probabilities as FP16 for fusion.
            preds = predict(u,c.astype('float16'),r.astype('float16'))
            preds.update(mid=c,deep=r)
            if args.joint:
                preds['joint'] = joint_maps[i]
            for name,score in preds.items():
                totals[name] = totals.get(name,0) + counts(score>=.5,target>=.5)
    scores = {}
    for name,(tp,fp,fn,bi) in totals.items():
        scores[name] = dict(iou=100*tp/(tp+fp+fn),dice=200*tp/(2*tp+fp+fn),
                            boundary_iou=100*bi/len(ds),recall=100*tp/(tp+fn))
    out.mkdir(parents=True,exist_ok=False)
    (out/'metrics.json').write_text(json.dumps(dict(source=args.source,dataset=args.dataset,
        seed=args.seed,n=len(ds),scores=scores),indent=2))
    print('DermaRoute',scores['AB'])


if __name__ == '__main__':
    main()
