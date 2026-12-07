"""可视化层与模型层之间的稳定数据契约。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np


@dataclass
class PredictionBatch:
    logits: np.ndarray
    probabilities: np.ndarray
    predicted: np.ndarray
    class_names: list[str]


@dataclass
class ExplanationBatch:
    channel_importance: np.ndarray
    per_class_importance: dict[int, np.ndarray] | None = None
    method: str = "unknown"
    caveats: list[str] = field(default_factory=list)


class ModelAdapter(Protocol):
    model_id: str
    model_version: str

    def predict(self, x: np.ndarray) -> PredictionBatch: ...
    def explain(self, x: np.ndarray, y: np.ndarray | None = None) -> ExplanationBatch: ...
    def metadata(self) -> dict[str, Any]: ...
