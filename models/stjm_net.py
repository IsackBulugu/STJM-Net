import torch
import torch.nn as nn

from .graph import HandGraph
from .stgcn import SpatialGraphConv, TemporalConv
from .stjm import STJMBlock


class BasicUnit(nn.Module):
    """
    Manuscript Figure 4(a):
       X -> STJM Block ----\
        \-> GCN -----------(+) -> TCN -> (+ residual) -> ReLU

    A learnable zero-initialized adjacency residual is added to each graph
    order, following the manuscript statement that a zero-initialized
    parameterized adjacency matrix models logical edges.
    """
    def __init__(
        self,
        in_channels,
        out_channels,
        num_nodes=22,
        max_order=2,
        stjm_tau=7,
        tcn_kernel=5,
        stride=1,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.max_order = max_order

        self.stjm = STJMBlock(
            in_channels,
            out_channels,
            max_order=max_order,
            tau=stjm_tau,
            k=3,
            stride=stride,
        )
        self.gcn = SpatialGraphConv(in_channels, out_channels, num_partitions=3)
        self.gcn_time_downsample = (
            nn.Identity()
            if stride == 1
            else nn.AvgPool2d(kernel_size=(stride, 1), stride=(stride, 1))
        )

        self.tcn = TemporalConv(out_channels, kernel_size=tcn_kernel, stride=1)

        if in_channels == out_channels and stride == 1:
            self.outer_residual = nn.Identity()
        else:
            self.outer_residual = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels, 1,
                    stride=(stride, 1), bias=False
                ),
                nn.BatchNorm2d(out_channels),
            )

        # zero-initialized logical-edge parameters, one KxVxV tensor per order
        self.edge_importance = nn.ParameterList([
            nn.Parameter(torch.zeros(3, num_nodes, num_nodes))
            for _ in range(max_order)
        ])
        self.relu = nn.ReLU(inplace=True)

    def _adaptive_adjacencies(self, base_orders):
        return [
            base_orders[i] + self.edge_importance[i]
            for i in range(self.max_order)
        ]

    def forward(self, x, base_orders):
        adjs = self._adaptive_adjacencies(base_orders)

        stjm_y = self.stjm(x, adjs)

        # GCN branch uses first-order partitioned graph
        gcn_y = self.gcn(x, adjs[0])
        gcn_y = self.gcn_time_downsample(gcn_y)

        y = stjm_y + gcn_y
        y = self.tcn(y)
        y = y + self.outer_residual(x)
        return self.relu(y)


class STJMNet(nn.Module):
    """
    10-layer STJM-Net reconstructed from Sec. 3.4.

    Output channels:
      64,64,64,64,128,128,128,256,256,256

    Common ST-GCN convention is used for temporal downsampling at channel
    transitions (layers 5 and 8), because the manuscript gives the channel
    schedule but does not explicitly state the stride locations.
    This assumption is exposed through `downsample_layers`.
    """
    def __init__(
        self,
        num_classes=14,
        in_channels=3,
        num_nodes=22,
        max_order=2,
        stjm_tau=7,
        tcn_kernel=5,
        downsample_layers=(4, 7),  # zero-based layer indices: 5 and 8
        dropout=0.0,
    ):
        super().__init__()
        self.graph = HandGraph(num_nodes=num_nodes)

        # fixed graph buffers for orders 1..max_order
        for order in range(1, max_order + 1):
            A = self.graph.torch_adjacency(order=order)
            self.register_buffer(f"A_order_{order}", A)

        channels = [64, 64, 64, 64, 128, 128, 128, 256, 256, 256]
        units = []
        cin = in_channels
        for idx, cout in enumerate(channels):
            stride = 2 if idx in downsample_layers else 1
            units.append(
                BasicUnit(
                    cin, cout,
                    num_nodes=num_nodes,
                    max_order=max_order,
                    stjm_tau=stjm_tau,
                    tcn_kernel=tcn_kernel,
                    stride=stride,
                )
            )
            cin = cout
        self.layers = nn.ModuleList(units)

        # ST-GCN-style data normalization over C*V
        self.data_bn = nn.BatchNorm1d(in_channels * num_nodes)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc = nn.Linear(channels[-1], num_classes)

    def adjacency_orders(self):
        return [
            getattr(self, f"A_order_{i}")
            for i in range(1, 1 + len(
                [n for n, _ in self.named_buffers() if n.startswith("A_order_")]
            ))
        ]

    def _normalize_input(self, x):
        # x [N,C,T,V]
        n, c, t, v = x.shape
        y = x.permute(0, 3, 1, 2).contiguous().view(n, v * c, t)
        y = self.data_bn(y)
        return y.view(n, v, c, t).permute(0, 2, 3, 1).contiguous()

    def forward_features(self, x):
        x = self._normalize_input(x)
        base_orders = self.adjacency_orders()
        for layer in self.layers:
            x = layer(x, base_orders)
        return x

    def forward(self, x):
        x = self.forward_features(x)
        x = x.mean(dim=(2, 3))  # global average over T,V
        x = self.dropout(x)
        return self.fc(x)
