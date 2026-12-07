"""可视化结果快照写入器，保证图表可以回溯到运行协议。"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ..utils import resolve_path


def create_run_snapshot(run_id: str, manifest: dict[str, Any], predictions: Any | None = None,
                        explanations: dict[str, Any] | None = None,
                        results_dir: str | Path = "results/runs") -> Path:
    root = resolve_path(results_dir) / run_id
    root.mkdir(parents=True, exist_ok=True)
    payload = dict(manifest)
    payload.setdefault("run_id", run_id)
    payload.setdefault("created_at", datetime.now(timezone.utc).isoformat())
    (root / "manifest.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    if predictions is not None:
        np.savez_compressed(root / "predictions.npz", **predictions)
    if explanations is not None:
        np.savez_compressed(root / "explanations.npz", **explanations)
    return root
