import torch


@torch.no_grad()
def top1_accuracy(logits, target):
    pred = logits.argmax(dim=1)
    return (pred == target).float().mean().item()
