from __future__ import absolute_import

from torch import nn
import torch
import torch.nn as nn
import torch.nn.functional as F


class IDM(nn.Module):
    def __init__(self, channel=1024):
        super(IDM, self).__init__()
        self.channel = channel
        self.adaptiveFC1 = nn.Linear(2*channel, channel)
        self.adaptiveFC2 = nn.Linear(channel, int(channel/2))
        self.adaptiveFC3 = nn.Linear(int(channel/2), 2)
        self.softmax = nn.Softmax(dim=1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        ker = 63
        pad = ker // 2
        self.dw_33 = nn.Conv2d(1024, 1024, kernel_size=ker, padding=pad, stride=1, groups=1024)
        
    def forward(self, x):
        if (not self.training):
            return x, None

        bs = x.size(0)  # 64
        assert (bs % 2 == 0)

        split = torch.split(x, int(bs/2), 0)
        x_s1 = split[0].contiguous()
        x_t1 = split[1].contiguous()

        x_s = self.dw_33(x_s1)
        x_t = self.dw_33(x_t1)


        x_embd_s, x_embd_t = self.avg_pool(x_s.detach()).squeeze(), self.avg_pool(x_t.detach()).squeeze()
        x_embd = x_embd_s + x_embd_t
        x_embd = self.adaptiveFC2(x_embd)
        lam = self.adaptiveFC3(x_embd)
        lam = self.softmax(lam)


        x_inter = lam[:, 0].reshape(-1,1,1,1)*x_s1 + lam[:, 1].reshape(-1,1,1,1)*x_t1
        

        out = torch.cat((x_s1, x_t1, x_inter), 0)
        return out, lam
