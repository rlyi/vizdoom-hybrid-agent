"""Entry point. Usage: py main.py [train|eval|hybrid|llm_only] [--config path]"""
import argparse
import sys


def main():
    parser = argparse.ArgumentParser(description="VizDoom Hybrid Agent")
    parser.add_argument(
        "mode",
        choices=["train", "eval", "hybrid", "llm_only"],
        help="Run mode",
    )
    parser.add_argument(
        "--config", default="configs/default.yaml", help="Path to YAML config"
    )
    args = parser.parse_args()

    if args.mode == "train":
        from src.runner.train import run_train
        run_train(args.config)

    elif args.mode == "eval":
        from src.runner.eval import run_eval
        run_eval(args.config)

    elif args.mode == "hybrid":
        from src.runner.hybrid_run import run_hybrid
        run_hybrid(args.config)

    elif args.mode == "llm_only":
        from src.runner.llm_only_run import run_llm_only
        run_llm_only(args.config)


if __name__ == "__main__":
    main()
