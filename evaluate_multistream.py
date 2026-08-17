import argparse
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+", help="NPZ files containing logits and labels")
    p.add_argument("--weights", nargs="*", type=float)
    args = p.parse_args()

    packs = [np.load(f) for f in args.files]
    labels = packs[0]["labels"]
    for pack in packs[1:]:
        if not np.array_equal(labels, pack["labels"]):
            raise ValueError("All streams must use identical sample order/labels.")

    weights = args.weights or [1.0] * len(packs)
    if len(weights) != len(packs):
        raise ValueError("weights length must match number of streams")

    fused = sum(w * p["logits"] for w, p in zip(weights, packs))
    pred = fused.argmax(1)
    acc = (pred == labels).mean()
    print(f"fused_accuracy={acc*100:.2f}%")


if __name__ == "__main__":
    main()
