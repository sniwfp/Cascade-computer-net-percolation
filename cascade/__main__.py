import argparse
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description="Motter–Lai capacity allocation experiments")
    p.add_argument("stage", choices=("pilot", "train", "pso", "test-real"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--zoo", type=Path, default=Path(".cache/zoo"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "pilot":
        from .benchmark import pilot
        pilot(args.out)
    elif args.stage == "train":
        from .train import train
        train(args.out)
    elif args.stage == "pso":
        from .evaluate import pso_experiment
        pso_experiment(args.out)
    else:
        from .evaluate import real_test
        real_test(args.out, args.zoo)


if __name__ == "__main__":
    main()

