"""Print a summary of the current backtest evidence."""
from src import storage


def run() -> None:
    ev = storage.read_csv("processed", "backtest_evidence.csv")
    top = ev.sort_values(["population", "channel", "mae"]).groupby(["population", "channel"]).head(2)
    print(top.to_string(index=False))


if __name__ == "__main__":
    run()