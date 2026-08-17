import torch.nn as nn
from .stjm import STJM

class STJMNet(nn.Module):
    """Minimal architecture placeholder; replace with exact manuscript implementation."""
    def __init__(self, num_classes=14, in_channels=3, num_joints=22):
        super().__init__()
        self.stem = STJM(in_channels, 64, num_joints=num_joints)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x, adjacency=None):
        x = self.stem(x, adjacency)
        x = self.pool(x).flatten(1)
        return self.classifier(x)
