import argparse
from pathlib import Path

from src.engine.trainer import train
from src.engine.utils import DEFAULT_CONFIG, ROOT, load_config


def main():
    parser = argparse.ArgumentParser(description="Run sequential CPU PINN experiments.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seeds", type=int, nargs="+", help="Override the seed in the YAML file")
    parser.add_argument("--exp-group", help="Override the group for all requested seeds")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.exp_group is not None:
        config["exp_group"] = args.exp_group
    for seed in args.seeds or [config["seed"]]:
        directory = train({**config, "seed": seed}, args.runs_dir)
        print(f"Completed seed={seed} -> {directory}", flush=True)


if __name__ == "__main__":
    main()
