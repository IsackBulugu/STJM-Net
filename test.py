import argparse, yaml

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
parser.add_argument("--checkpoint", required=True)
args = parser.parse_args()

with open(args.config, "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

print(cfg)
print("Checkpoint:", args.checkpoint)
raise NotImplementedError("Insert the exact evaluation pipeline used for the manuscript.")
