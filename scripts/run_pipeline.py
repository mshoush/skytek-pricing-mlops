from __future__ import annotations

import argparse

from pipelines import evaluate, features, load, preprocess, promote, route, train


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "load", "preprocess", "features", "train",
                                        "route", "evaluate", "promote", "offer"],
                    default="all")
    args = ap.parse_args()

    stages = {
        "load": load.run,
        "preprocess": preprocess.run,
        "features": features.run,
        "train": train.run,
        "route": route.run,
        "evaluate": evaluate.run,
        "promote": promote.run,
    }

    if args.stage == "all":
        for name in ["load", "preprocess", "features", "train", "route", "evaluate", "promote"]:
            print(f"=== [{name.upper()}] ===")
            stages[name]()
    elif args.stage == "offer":
        from src.offer.cli import main as offer_main
        offer_main()
    else:
        stages[args.stage]()


if __name__ == "__main__":
    main()