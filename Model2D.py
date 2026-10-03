# -*- coding: utf-8 -*-
"""
Generator3d (Model.py) generalized to any number of inputs and to 2D
(single-layer) or 3D output grids; the number of dimensions follows out_shape.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

UP_TYPES = {
    'bilinear': dict(scale_factor=2, mode='bilinear', align_corners=False),
    'upconv4': dict(kernel_size=4, stride=2, padding=1),
    'upconv2': dict(kernel_size=2, stride=2, padding=0),
}


def upsample(c_in, c_out, up_kwargs, act=nn.LeakyReLU, dims=2):

    conv = nn.Conv3d if dims == 3 else nn.Conv2d
    if 'mode' in up_kwargs:
        kw = dict(up_kwargs)
        if dims == 3 and kw['mode'] == 'bilinear':
            kw['mode'] = 'trilinear'
        layers = [
            nn.Upsample(**kw),
            conv(c_in, c_out, 3, padding='same', padding_mode='replicate')
        ]
    else:
        tconv = nn.ConvTranspose3d if dims == 3 else nn.ConvTranspose2d
        layers = [tconv(c_in, c_out, **up_kwargs)]

    layers += [act()]
    return nn.Sequential(*layers)


class Generator2d(nn.Module):
    """T-CNN / M-CNN; out_shape (ny, nx) gives a 2D, (nz, ny, nx) a 3D model"""

    def __init__(self, in_features=18, out_shape=(200, 500),
                 fc_hiddens=(),
                 channels=(128, 64, 32, 16, 8, 4),
                 up='bilinear',
                 act=nn.LeakyReLU,
                 ):

        super().__init__()
        dims = len(out_shape)
        #######################################################################
        # the CNN works on a grid divisible by 2**n_upsamplings and the output
        # is cropped (centered) back to out_shape, like model_shapes/slices
        cd = 2**(len(channels)-1)
        shape = [cd*math.ceil(n/cd) for n in out_shape]
        self.slices = [slice((s-n)//2, (s-n)//2 + n)
                       for s, n in zip(shape, out_shape)]
        self.start_shape = (channels[0], *[s//cd for s in shape])

        fc_layers = []
        fc_units = [in_features] + list(fc_hiddens) + [math.prod(self.start_shape)]
        for i in range(len(fc_units)-1):
            fc_layers += [nn.Linear(fc_units[i], fc_units[i+1]), act()]
        self.fcn = nn.Sequential(*fc_layers)
        #######################################################################
        conv_layers = []
        for i in range(len(channels)-1):
            conv_layers += [
                upsample(channels[i], channels[i+1], UP_TYPES[up], act, dims)
                ]
        conv = nn.Conv3d if dims == 3 else nn.Conv2d
        conv_layers += [conv(channels[-1], 1, 3, padding='same',
                             padding_mode='replicate')]
        self.cnn = nn.Sequential(*conv_layers)

    def forward(self, u, mask=False):
        x = self.fcn(u).reshape(u.shape[0], *self.start_shape)
        x = self.cnn(x)
        x = x[(slice(None), slice(None), *self.slices)]
        if mask:
            return torch.sigmoid(x)
        # "valved" leaky ReLU: leaky while training, ReLU in eval mode
        return F.leaky_relu(x, 0.001 if self.training else 0)


@torch.no_grad()
def predict_fields(model, X, masker=None, batch_size=None):
    """X: (N, in_features) -> (N, ny, nx) or (N, nz, ny, nx) normalized temperature rise"""
    if batch_size is None:
        batch_size = 4 if len(model.slices) == 3 else 32
    out = []
    for i in range(0, len(X), batch_size):
        x = X[i:i+batch_size]
        T = model(x)
        if masker is not None:
            T = T.masked_fill(masker(x, mask=True) < 0.5, 0)
        out.append(T[:, 0].cpu())  # long time series would not fit on the GPU
    return torch.cat(out)
