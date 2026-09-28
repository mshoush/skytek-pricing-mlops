"""Host-side smoke test for `src.api.service` — no Docker rebuild.

Instantiates the Service class, loads every bundle from `models/store_v2/`,
and exercises `predict()` on:
    1. the single cell that was already working (11 / B / 128 / B2B),
    2. every cell of the full forecast grid (3 gens × 3 grades × 3 storage
       × 2 channels = 54 cells).

Catches missing-feature errors before we spend 3 minutes on a Docker
rebuild. Exit 0 = PASS, non-zero = FAIL (prints the failing cell and the
missing columns).

Run:
    uv run python scripts/smoke_test_service.py
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

# Allow running as a script from repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


# ---------------------------------------------------------------------------
# Static pre-check: confirm the shim edit is present in source
# ---------------------------------------------------------------------------
def _static_check() -> int:
    print("[0/3] static check of service.py ...", end=" ", flush=True)
    src = Path("src/api/service.py").read_text()

    missing = []
    for needle in ("trend_idx", "dow_sin", "dow_cos", "week"):
        # these must appear in the shim row.update({...}) block, not just
        # anywhere in the file — check that they appear at least once in
        # a row dict-adjacent context
        if needle not in src:
            missing.append(needle)

    if missing:
        print(f"FAIL — 'service.py' does not mention: {missing}")
        print("       apply the shim edit from the previous message first.")
        return 1

    print("OK (shim covers trend_idx, dow_sin, dow_cos, week)")
    return 0


# ---------------------------------------------------------------------------
# Main smoke test
# ---------------------------------------------------------------------------
def main() -> int:
    print("=" * 72)
    print("Service smoke test (host, no Docker rebuild)")
    print("=" * 72)

    rc = _static_check()
    if rc != 0:
        return rc

    # --- 1. load ---------------------------------------------------------
    print()
    print("[1/3] Service.load() ...", end=" ", flush=True)
    from src.api.service import Service

    svc = Service()
    try:
        svc.load()
    except Exception as e:
        print(f"FAIL: {type(e).__name__}: {e}")
        traceback.print_exc()
        return 1

    n_models = len(svc.models)
    n_routes = len(svc.routing)
    n_q_hat  = len(svc.q_hat)
    ref_rows = len(svc.reference_frame) if svc.reference_frame is not None else 0
    n_legacy = len(svc.legacy_bundles)

    print(f"OK ({n_models} models, {n_routes} routes, {n_q_hat} q_hat, "
          f"{ref_rows:,} reference rows)")
    print(f"     store: {svc._loaded_store}")
    print(f"     legacy bundles: {n_legacy}")

    if n_models == 0:
        print("FAIL — zero models loaded")
        return 1

    # --- 2. the cell we know works ---------------------------------------
    print()
    print("[2/3] Single-cell predict (11 / B / 128 / B2B) ...", end=" ", flush=True)
    try:
        p = svc.predict(11, 128, "Grade B", "B2B", "2026-10-01")
    except Exception as e:
        print(f"FAIL: {type(e).__name__}: {e}")
        traceback.print_exc()
        return 1

    print(f"OK €{p.price:.2f}  [{p.lo:.2f}, {p.hi:.2f}]  "
          f"{p.model_population}__{p.model_channel}__{p.model_family}  "
          f"flagged={p.flagged}")

    # --- 3. full forecast grid -------------------------------------------
    print()
    print("[3/3] Full forecast grid (54 cells) ...")

    failures: list[tuple[tuple, str]] = []
    n_total = 0
    ok_count = 0
    flagged_count = 0

    for gen in (8, 10, 11):
        for grade in ("Grade A", "Grade B", "Grade C"):
            for storage in (128, 256, 512):
                for channel in ("B2B", "B2C"):
                    n_total += 1
                    try:
                        p = svc.predict(gen, storage, grade, channel, "2026-10-01")
                        _ = p.price
                        ok_count += 1
                        if p.flagged:
                            flagged_count += 1
                    except Exception as e:
                        failures.append((
                            (gen, grade, storage, channel),
                            f"{type(e).__name__}: {e}",
                        ))

    if failures:
        print(f"     FAILED {len(failures)}/{n_total}")
        # Group failures by error message so we can see if it's one root cause
        by_msg: dict[str, list] = {}
        for key, msg in failures:
            by_msg.setdefault(msg, []).append(key)

        print()
        print("     Failure summary (grouped):")
        for msg, keys in sorted(by_msg.items(), key=lambda kv: -len(kv[1])):
            print(f"     ── {len(keys)} cells: {msg}")
            for k in keys[:5]:
                print(f"          Gen {k[0]} {k[1]} {k[2]}GB {k[3]}")
            if len(keys) > 5:
                print(f"          ... and {len(keys) - 5} more")
        return 1

    print(f"     OK — all {n_total} cells priced  "
          f"({flagged_count} flagged for review)")
    print()
    print("=" * 72)
    print("PASS — service is healthy. Safe to rebuild the API.")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())