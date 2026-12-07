"""模型适配器。上层可视化只依赖本文件暴露的统一接口。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..models import build_model
from ..training.trainer import load_checkpoint
from ..utils import LABEL_NAMES_CN, get_device
from .attention_weights import extract_attention_importance
from .contracts import ExplanationBatch, PredictionBatch


class DCoTAdapter:
    """把 DCoT 的原生 forward 输出转换为可视化层契约。"""

    model_id = "dcot"

    def __init__(self, cfg: dict, checkpoint: str | Path | None = None,
                 n_channels: int = 62, n_bands: int | None = None,
                 device: torch.device | None = None):
        self.cfg = cfg
        self.device = device or get_device()
        self.n_channels = n_channels
        self.n_bands = n_bands or len(cfg["data"]["bands"])
        self.model = build_model(cfg, n_channels=n_channels, n_bands=self.n_bands).to(self.device)
        self.checkpoint = str(checkpoint) if checkpoint else None
        self._meta: dict[str, Any] = {}
        if checkpoint:
            self._meta = load_checkpoint(self.model, checkpoint, device=self.device) or {}
        self.model.eval()
        self.model_version = str(self._meta.get("config_hash", "checkpoint"))

    def predict(self, x: np.ndarray) -> PredictionBatch:
        tensor = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            logits = self.model(tensor)
            probabilities = torch.softmax(logits, dim=-1)
        logits_np = logits.cpu().numpy()
        probs_np = probabilities.cpu().numpy()
        return PredictionBatch(logits_np, probs_np, probs_np.argmax(axis=1), LABEL_NAMES_CN[:probs_np.shape[1]])

    def explain(self, x: np.ndarray, y: np.ndarray | None = None) -> ExplanationBatch:
        result = extract_attention_importance(self.model, x, self.device, y=y)
        return ExplanationBatch(
            channel_importance=result["importance"],
            per_class_importance=result.get("importance_per_class"),
            method="class_token_attention",
            caveats=["注意力是模型内部归因信号，应结合遮蔽或重训结果解读。"],
        )

    def metadata(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "model_version": self.model_version,
            "checkpoint": self.checkpoint,
            "n_channels": self.n_channels,
            "n_bands": self.n_bands,
            "device": str(self.device),
        }
