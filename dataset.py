import csv
import hashlib
from pathlib import Path

import cv2
import torch
import torch.nn.functional as F


def read(path, mask=False):
    x = cv2.imread(str(path), 0 if mask else 1)
    if x is None:
        raise FileNotFoundError(path)
    x = x[None] if mask else x[:, :, ::-1].transpose(2,0,1)
    x = torch.from_numpy(x.copy()).float()/255
    if x.shape[-2:] != (256,256):
        x = F.interpolate(x[None], size=256, mode='bilinear', align_corners=False, antialias=True)[0]
    return x


class Lesions(torch.utils.data.Dataset):
    def __init__(self, root, dataset, split):
        self.root = Path(root)
        with (Path(__file__).parent/'splits'/f'{dataset}.csv').open() as f:
            self.rows = [r for r in csv.DictReader(f) if r['split']==split]
        if not self.rows:
            raise ValueError((dataset,split))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,i):
        r = self.rows[i]
        return read(self.root/r['image']), read(self.root/r['mask'], True)

    def check(self):
        for r in self.rows:
            for k in ('image','mask'):
                path = self.root/r[k]
                if hashlib.sha256(path.read_bytes()).hexdigest() != r[k+'_sha256']:
                    raise ValueError(f'Dataset mismatch: {path}')


def d4(x, view):
    x = x.rot90(view % 4, (-2,-1))
    return x.flip(-1) if view >= 4 else x
