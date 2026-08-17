import torch

from models.graph import HandGraph
from models.stjm import stjm_map
from models.stjm_net import STJMNet


def test_graph():
    g = HandGraph()
    A = g.torch_adjacency(order=1)
    assert A.shape == (3, 22, 22)


def test_mapping():
    g = HandGraph()
    A = g.torch_adjacency(order=1)
    x = torch.randn(2, 3, 64, 22)
    xm = stjm_map(x, A)
    assert xm.shape == (2, 3, 64, 66)


def test_forward():
    model = STJMNet(num_classes=14)
    x = torch.randn(2, 3, 64, 22)
    y = model(x)
    assert y.shape == (2, 14)


if __name__ == "__main__":
    test_graph()
    test_mapping()
    test_forward()
    print("All tests passed.")
