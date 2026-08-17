import torch


def build_optimizer(model, cfg):
    ocfg = cfg["optimizer"]
    return torch.optim.SGD(
        model.parameters(),
        lr=float(ocfg["lr"]),
        momentum=float(ocfg.get("momentum", 0.9)),
        weight_decay=float(ocfg.get("weight_decay", 4e-4)),
        nesterov=bool(ocfg.get("nesterov", False)),
    )


def lr_for_epoch(cfg, epoch):
    """
    Linear warmup then step decay.
    Manuscript: warmup 5 epochs; LR drops x0.1 at 20,40,60.
    """
    base = float(cfg["optimizer"]["lr"])
    warmup = int(cfg.get("warmup_epochs", 5))
    if epoch < warmup:
        return base * float(epoch + 1) / float(warmup)

    gamma = float(cfg["scheduler"].get("gamma", 0.1))
    milestones = list(cfg["scheduler"].get("milestones", [20, 40, 60]))
    factor = 1.0
    for m in milestones:
        if epoch >= int(m):
            factor *= gamma
    return base * factor


def set_lr(optimizer, lr):
    for group in optimizer.param_groups:
        group["lr"] = lr
