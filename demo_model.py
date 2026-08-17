import torch
from models import STJMNet

model = STJMNet(num_classes=14, in_channels=3, max_order=2)
x = torch.randn(2, 3, 64, 22)
with torch.no_grad():
    y = model(x)
print("input:", tuple(x.shape))
print("output:", tuple(y.shape))
print("parameters:", sum(p.numel() for p in model.parameters()))
