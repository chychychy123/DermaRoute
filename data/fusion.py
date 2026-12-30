"""Recreate probability-level comparisons from the original three score maps, without model fitting.
Inputs are numpy arrays, one 2-D image at a time. Use numpy and opencv-python.
"""
import cv2
import numpy as np

def clipped(p):
    x = np.clip(p, .0001, .9999)
    return np.clip(np.log(x / (1.0 - x)), -6., 6.)

def avg(x,k=15):
    return cv2.blur(x,(k,k),borderType=cv2.BORDER_REFLECT_101)

def mix(x,k=15):
    m = avg(x,k)
    return 4*m*(1-m)

def prob(x):
    return 1/(1+np.exp(-x))

def predict(u,p6,p12):
    u,p6,p12 = [np.asarray(a,dtype=np.float32) for a in (u,p6,p12)]
    for a in (u,p6,p12):
        assert a.shape == (256,256) and np.isfinite(a).all() and 0<=a.min()<=a.max()<=1
    x,y,z = map(clipped,(u,p6,p12))
    r = mix(u)
    a = 1.75 - 1.5*r
    b = .25 + 1.5*r
    q = 4*u*(1-u)
    soft=avg(q)
    def both(t):
        return prob((x+(1.75-1.5*t)*z+(.25+1.5*t)*y)/3)
    return {
        'U':u, 'A':prob((x+a*z)/(1+a)), 'B':prob((x+b*y)/(1+b)), 'AB':both(r),
        'pair':prob(.5*(y+z)), 'equal':prob((x+y+z)/3),
        'reverse':prob((x+b*z+a*y)/3), 'average':(u+p6+p12)/3,
        'constant':both(r.mean()), 'shift':both(np.roll(r,(128,128),axis=(0,1))),
        'w7':both(mix(u,7)), 'w31':both(mix(u,31)), 'fix25':both(.25),
        'fix75':both(.75), 'pixel':both(q), 'soft':both(soft),
        'var':both((r-soft).clip(0,1)), 'binary':both(mix((u>=.5).astype(np.float32)))
    }

def segment(u,p6,p12):
    return {key: a>=.5 for key,a in predict(u,p6,p12).items()}