import torch
import torch.nn as nn


class SpatialGraphConv(nn.Module):
    """
    ST-GCN style spatial graph convolution over K partitioned adjacency matrices.

    Input:  x [N,C,T,V]
    A:      [K,V,V]
    Output: [N,Cout,T,V]
    """
    def __init__(self, in_channels, out_channels, num_partitions=3):
        super().__init__()
        self.num_partitions = num_partitions
        self.proj = nn.Conv2d(
            in_channels, out_channels * num_partitions, kernel_size=1, bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x, A):
        n, _, t, v = x.shape
        y = self.proj(x)
        y = y.view(n, self.num_partitions, -1, t, v)
        # y[n,k,c,t,u] * A[k,v,u] -> out[n,c,t,v]
        y = torch.einsum("nkctu,kvu->nctv", y, A)
        return self.bn(y)


class TemporalConv(nn.Module):
    """Simple TCN. Manuscript uses temporal kernel length 5."""
    def __init__(self, channels, kernel_size=5, stride=1):
        super().__init__()
        pad = (kernel_size - 1) // 2
        self.net = nn.Sequential(
            nn.Conv2d(
                channels, channels, kernel_size=(kernel_size, 1),
                stride=(stride, 1), padding=(pad, 0), bias=False
            ),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        return self.net(x)
