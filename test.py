import argparse

import torch
import yaml
from torch.utils.data import DataLoader

from datasets import SkeletonNPZDataset
from models import STJMNet


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, "r", encoding="utf-8"))
    dcfg, mcfg, tcfg = cfg["dataset"], cfg["model"], cfg["train"]

    ds = SkeletonNPZDataset(
        dcfg["test"], stream=dcfg.get("stream", "joint"),
        target_frames=int(dcfg.get("num_frames", 64)),
    )
    loader = DataLoader(
        ds, batch_size=int(tcfg["batch_size"]), shuffle=False,
        num_workers=int(tcfg.get("num_workers", 4))
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = STJMNet(
        num_classes=int(dcfg["num_classes"]),
        in_channels=int(mcfg.get("in_channels", 3)),
        num_nodes=int(dcfg.get("num_nodes", 22)),
        max_order=int(mcfg.get("max_order", 2)),
        stjm_tau=int(mcfg.get("stjm_tau", 7)),
        tcn_kernel=int(mcfg.get("tcn_kernel", 5)),
        dropout=float(mcfg.get("dropout", 0.0)),
    ).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    total = correct = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = model(x).argmax(1)
        correct += (pred == y).sum().item()
        total += y.numel()

    print(f"test_accuracy={100.0*correct/max(total,1):.2f}%")


if __name__ == "__main__":
    main()
