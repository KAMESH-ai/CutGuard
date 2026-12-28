"""CutGuard spatial controller: blends two ViNet-S predictions after a cut."""
import torch
import torch.nn as nn


def make_controller():
    return nn.Sequential(nn.Conv2d(4, 16, 5, padding=2), nn.ReLU(),
                         nn.Conv2d(16, 16, 5, padding=4, dilation=2), nn.ReLU(),
                         nn.Conv2d(16, 1, 5, padding=8, dilation=4))


def blend(ctl, p_old, p_new, k):
    """p_old, p_new: (N,56,96), each summing to 1. k: (N,) frames since the cut, 0-29."""
    kk = k.view(-1, 1, 1).expand_as(p_old)
    x = torch.stack([torch.log1p(p_old * 5376), torch.log1p(p_new * 5376),
                     kk / 30, torch.exp(-kk / 5)], 1)
    beta = ctl(x).squeeze(1).sigmoid()
    p = (1 - beta) * p_old + beta * p_new
    return p / p.sum((-1, -2), keepdim=True), beta
