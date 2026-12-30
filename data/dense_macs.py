"""Recompute per-image dense MACs for the comparison table. Standard library only."""
import csv
import sys
from typing import NamedTuple


class Cost(NamedTuple):
    params: int = 0
    conv: int = 0
    transposed: int = 0
    linear: int = 0
    attention: int = 0

    def __add__(self, other):
        return Cost(*(x + y for x, y in zip(self, other)))

    @property
    def macs(self):
        return self.conv + self.transposed + self.linear + self.attention


def convolution(side, cin, cout, kernel, *, norm=False, bias=True, up=False):
    # Use the output side for Conv2d and the input side for ConvTranspose2d.
    weights = cin * cout * kernel ** 2
    params = weights + cout * (int(bias) + 2 * int(norm))
    macs = side ** 2 * weights
    return Cost(params, transposed=macs) if up else Cost(params, conv=macs)


def double(side, cin, cout):
    return (convolution(side, cin, cout, 3, norm=True)
            + convolution(side, cout, cout, 3, norm=True))


def unet():
    widths = [32, 64, 128, 256, 512]
    cost = Cost()
    cin = 3
    for level, cout in enumerate(widths):
        side = 256 // (2 ** level)
        cost += double(side, cin, cout)
        cin = cout
    for cout in reversed(widths[:-1]):
        cost += convolution(side, cin, cout, 2, up=True)
        side *= 2
        cost += double(side, 2 * cout, cout)
        cin = cout
    return cost + convolution(side, cin, 1, 1)


def head():
    cost = Cost()
    for side, cin, cout, kernel in [
            (32, 768, 128, 1), (32, 128, 128, 3),
            (64, 128, 64, 3), (128, 64, 32, 3), (256, 32, 16, 3)]:
        cost += convolution(side, cin, cout, kernel, norm=True, bias=False)
    return cost + convolution(256, 16, 1, 1)


def encoder():
    d, depth, registers = 384, 12, 4
    n = (448 // 14) ** 2 + 1 + registers
    cost = convolution(448 // 14, 3, d, 14)
    # Stored positions at the pretraining resolution, class, mask, registers,
    # and affine parameters of the last LayerNorm.
    cost += Cost(params=((518 // 14) ** 2 + 1 + 1 + 1 + registers + 2) * d)
    for _ in range(depth):
        # QKV, output projection, two MLP matrices.
        for cin, cout in [(d, 3*d), (d, d), (d, 4*d), (4*d, d)]:
            cost += Cost(params=(cin + 1) * cout, linear=n * cin * cout)
        # Two affine normalizations, two layer scales, QK^T and AV.
        cost += Cost(params=6 * d, attention=2 * n * n * d)
    return cost


def rows():
    u, e, h = unet(), encoder(), head()
    # Independent CPU forward-hook cross-check, one image per path.
    assert u == Cost(7765985, 11534336000, 536870912, 0, 0)
    assert e == Cost(22058112, 231211008, 0, 21849440256, 9758278656)
    assert h == Cost(343281, 1158676480, 0, 0, 0)
    yield ['method', 'parameters', 'frozen', 'conv_macs', 'transposed_macs',
           'linear_macs', 'attention_macs', 'dense_macs', 'dense_gmacs']
    yield ['U', u.params, 0, *u[1:], u.macs, f'{u.macs/1e9:.9f}']
    # Parameter count from the archived architecture manifest. No SSM MACs.
    yield ['Ultra', 34166, 0, '', '', '', '', '', '']
    for methods, cost in [
            (['deep', 'mid', 'joint'], e + h),
            (['pair'], e + h + h),
            (['A', 'B'], u + e + h),
            (['equal', 'average', 'constant', 'reverse', 'shift', 'w7', 'w31',
              'fix25', 'fix75', 'pixel', 'soft', 'var', 'binary', 'AB'], u + e + h + h)]:
        for method in methods:
            yield [method, cost.params, e.params, *cost[1:], cost.macs,
                   f'{cost.macs/1e9:.9f}']


if __name__ == '__main__':
    csv.writer(sys.stdout, lineterminator='\n').writerows(rows())
