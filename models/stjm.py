import torch
import torch.nn as nn


def stjm_map(x, A):
    """
    Manuscript Eq. (7).

    For each target joint n, concatenate the transformed feature XA[:,n]
    for all K partition matrices. The resulting node dimension has length K*V.

    x: [N,C,T,V]
    A: [K,V,V]
    return x_mapped: [N,C,T,V*K]

    Layout is node-major:
       [node0-part0, node0-part1, ..., node1-part0, ...]
    so a convolution with kernel width K and stride K produces V outputs.
    """
    if A.dim() != 3:
        raise ValueError("A must have shape [K,V,V]")
    # graph aggregation for each partition -> [N,K,C,T,V]
    xa = torch.einsum("nctu,kvu->nkctv", x, A)
    # [N,C,T,V,K] then flatten V,K
    xa = xa.permute(0, 2, 3, 4, 1).contiguous()
    n, c, t, v, k = xa.shape
    return xa.view(n, c, t, v * k)


class DepthwiseSeparableSTConv(nn.Module):
    """
    Depthwise-separable 2-D convolution over temporal dimension and
    partition-expanded node dimension.

    Manuscript:
      kernel = tau x K
      stride along node dimension = K
      tau = 7 for STJM Block
    """
    def __init__(self, in_channels, out_channels, tau=7, k=3, temporal_stride=1):
        super().__init__()
        if tau % 2 == 0:
            raise ValueError("Use odd tau to preserve temporal length.")
        self.k = k
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=(tau, k),
            stride=(temporal_stride, k),
            padding=(tau // 2, 0),
            groups=in_channels,
            bias=False,
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class STJMOrderBranch(nn.Module):
    def __init__(self, in_channels, out_channels, tau=7, k=3, stride=1):
        super().__init__()
        self.conv = DepthwiseSeparableSTConv(
            in_channels, out_channels, tau=tau, k=k, temporal_stride=stride
        )
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x, A):
        xm = stjm_map(x, A)
        return self.bn(self.conv(xm))


class STJMBlock(nn.Module):
    """
    Figure 4(b): one branch per topology order, direct addition across orders,
    BN+ReLU after aggregation, plus residual.

    The manuscript states:
    - same-order partition matrices are mapped together by STJM
    - adjacency matrices of different orders are handled by direct addition
    - residual connection is used
    - STJM temporal window is 7
    """
    def __init__(
        self,
        in_channels,
        out_channels,
        max_order=2,
        tau=7,
        k=3,
        stride=1,
    ):
        super().__init__()
        self.max_order = max_order
        self.branches = nn.ModuleList([
            STJMOrderBranch(
                in_channels, out_channels, tau=tau, k=k, stride=stride
            )
            for _ in range(max_order)
        ])

        if in_channels == out_channels and stride == 1:
            self.residual = nn.Identity()
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels, kernel_size=1,
                    stride=(stride, 1), bias=False
                ),
                nn.BatchNorm2d(out_channels),
            )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, adjacencies):
        """
        adjacencies: list/tuple of A_order, each [K,V,V]
        """
        if len(adjacencies) < self.max_order:
            raise ValueError("Not enough adjacency orders supplied.")
        y = 0
        for idx, branch in enumerate(self.branches):
            y = y + branch(x, adjacencies[idx])
        y = y + self.residual(x)
        return self.relu(y)
