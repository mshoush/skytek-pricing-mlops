import pandas as pd

from src import paths

"""Print a summary of the current backtest evidence."""


def run() -> None:
    ev = pd.read_csv(paths.evidence_csv())
    top = ev.sort_values(["population", "channel", "mae"]).groupby(["population", "channel"]).head(2)
    print(top.to_string(index=False))


if __name__ == "__main__":
    run()