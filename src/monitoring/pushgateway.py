"""Push drift scores to Prometheus Pushgateway."""
from __future__ import annotations

import os

import requests

from src.monitoring.drift import DriftResult


def _push(url: str, name: str, labels: dict, value: float) -> None:
    label_str = ",".join(f'{k}="{v}"' for k, v in labels.items())
    payload = f"{name}{{{label_str}}} {value}\n"
    r = requests.post(f"{url}/metrics/job/skytek_monitoring", data=payload, timeout=5)
    r.raise_for_status()


def push_all(results: list[DriftResult], combined: DriftResult) -> None:
    url = os.environ.get("PUSHGATEWAY_URL", "http://pushgateway:9091")
    try:
        for r in results:
            _push(url, "model_drift_score",
                  {"signal": r.signal, "severity": r.severity},
                  float(r.metric))
        _push(url, "model_drift_combined",
              {"signal": combined.signal, "severity": combined.severity},
              float(combined.metric))
    except Exception as e:  # pragma: no cover
        print(f"[pushgateway] push failed: {e}")