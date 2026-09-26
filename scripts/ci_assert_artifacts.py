"""CI assertion: every pipeline artifact exists and loads correctly.

Resolves paths through src.paths so it works whichever engine
(legacy / closure) is active.
"""
import json
import sys
from pathlib import Path

from src import paths


def fail(msg: str) -> None:
    print(f"FAIL  {msg}", file=sys.stderr)
    sys.exit(1)


def _load_json(path: Path) -> object:
    with open(path) as f:
        return json.load(f)


def main() -> None:
    print("=== models ===")
    store = paths.model_store()
    n_models = len(list(store.glob("*.joblib"))) if store.exists() else 0
    print(f"model bundles: {n_models}  ({store})")
    if n_models == 0:
        fail("no model bundles produced")

    print("=== routing table ===")
    rt_path = paths.routing_table()
    if not rt_path.exists():
        fail(f"routing table missing at {rt_path}")
    rt = _load_json(rt_path)
    print(f"ok    {len(rt)} routes  ({rt_path})")
    if len(rt) != 54:
        fail(f"expected 54 routes, got {len(rt)}")

    print("=== conformal q_hat ===")
    q_path = paths.conformal_q()
    if not q_path.exists():
        fail(f"conformal table missing at {q_path}")
    try:
        from src import conformal

        q_hat = conformal.load()
        print(f"ok    q_hat loaded via conformal.load(): {q_hat}  ({q_path})")
    except (ImportError, AttributeError):
        q_hat = _load_json(q_path)
        print(f"ok    q_hat loaded via json: {q_hat}  ({q_path})")

    print("=== promotion state ===")
    ps_path = paths.promotion_state()
    if not ps_path.exists():
        fail(f"promotion state missing at {ps_path}")
    ps = _load_json(ps_path)
    mae = ps.get("mae")
    mae_str = f"{mae:.2f}" if isinstance(mae, int | float) else str(mae)
    print(f"ok    version={ps.get('version')} mae={mae_str}  ({ps_path})")

    print("\nall artifacts present and valid")


if __name__ == "__main__":
    main()
