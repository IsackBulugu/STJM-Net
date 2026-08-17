import argparse, yaml

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
args = parser.parse_args()

with open(args.config, "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

print(cfg)
raise NotImplementedError("Insert the exact training pipeline used for the manuscript.")
