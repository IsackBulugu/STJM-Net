import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets import SkeletonNPZDataset
from models import STJMNet
from utils.metrics import top1_accuracy
from utils.train_utils import build_optimizer, lr_for_epoch, set_lr


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total = correct = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        correct += (logits.argmax(1) == y).sum().item()
        total += y.numel()
    return correct / max(total, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--output", default="checkpoints/model.pt")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, "r", encoding="utf-8"))
    seed_everything(int(cfg.get("seed", 42)))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dcfg = cfg["dataset"]
    tcfg = cfg["train"]

    train_ds = SkeletonNPZDataset(
        dcfg["train"], stream=dcfg.get("stream", "joint"),
        target_frames=int(dcfg.get("num_frames", 64))
    )
    val_ds = SkeletonNPZDataset(
        dcfg["val"], stream=dcfg.get("stream", "joint"),
        target_frames=int(dcfg.get("num_frames", 64))
    )
    train_loader = DataLoader(
        train_ds, batch_size=int(tcfg["batch_size"]), shuffle=True,
        num_workers=int(tcfg.get("num_workers", 4)), pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=int(tcfg["batch_size"]), shuffle=False,
        num_workers=int(tcfg.get("num_workers", 4)), pin_memory=True
    )

    mcfg = cfg["model"]
    model = STJMNet(
        num_classes=int(dcfg["num_classes"]),
        in_channels=int(mcfg.get("in_channels", 3)),
        num_nodes=int(dcfg.get("num_nodes", 22)),
        max_order=int(mcfg.get("max_order", 2)),
        stjm_tau=int(mcfg.get("stjm_tau", 7)),
        tcn_kernel=int(mcfg.get("tcn_kernel", 5)),
        dropout=float(mcfg.get("dropout", 0.0)),
    ).to(device)

    optimizer = build_optimizer(model, cfg)
    criterion = nn.CrossEntropyLoss()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    best = -1.0

    for epoch in range(int(tcfg["epochs"])):
        lr = lr_for_epoch(cfg, epoch)
        set_lr(optimizer, lr)
        model.train()

        pbar = tqdm(train_loader, desc=f"epoch {epoch+1:03d} lr={lr:.5g}")
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        val_acc = evaluate(model, val_loader, device)
        print(f"val_acc={val_acc*100:.2f}%")
        if val_acc > best:
            best = val_acc
            torch.save(
                {"model": model.state_dict(), "config": cfg, "val_acc": best},
                out,
            )
            print("saved:", out)

    print(f"best validation accuracy: {best*100:.2f}%")


if __name__ == "__main__":
    main()
