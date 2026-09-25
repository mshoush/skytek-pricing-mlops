"""Demonstrate the closed monitoring → retraining loop."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--disable", action="store_true")
    args = ap.parse_args()

    if args.disable:
        os.environ["INJECT_DRIFT"] = "false"
        print("Drift disabled. The next monitoring run will not trigger retraining.")
        return

    scenario = os.environ.get("DRIFT_SCENARIO", "covariate_shift")
    os.environ["INJECT_DRIFT"] = "true"
    print(f"Injecting {scenario} into the current window...")

    subprocess.check_call([sys.executable, "-m", "scripts.prepare_windows"])
    subprocess.check_call([sys.executable, "-m", "scripts.run_detection"])

    print("\nIf the combined severity is `critical`, the Airflow DAG will "
          "trigger the training DAG via TriggerDagRunOperator.")


if __name__ == "__main__":
    main()