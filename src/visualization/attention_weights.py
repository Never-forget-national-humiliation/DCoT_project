"""从训练好的 DCoT 中提取 [class] token 对各电极通道的注意力权重。

论文可解释性来源：
    注意力矩阵形状 (N+1)×(N+1) = 63×63，其中 **[class] 行**（第 0 行）
    对 62 个通道列（第 1..62 列）的权重 = 各电极通道对情绪识别的重要性。
    对**所有层、所有头、所有样本**取平均后，得到每个电极的全局重要性，
    归一化后即可画脑地形图。
"""
from __future__ import annotations

import numpy as np
import torch

from ..training.dataset import SEEDDataset


@torch.no_grad()
def extract_attention_importance(
    model: torch.nn.Module,
    X: np.ndarray,
    device: torch.device,
    y: np.ndarray | None = None,
    batch_size: int = 64,
    normalize: bool = True,
) -> dict:
    """提取通道重要性。

    参数:
        model:  已训练（或已加载权重）的 DCoT
        X:      DE 特征 (n, n_channels, 10, n_bands)
        device: 计算设备
        y:      标签（可选）。提供时额外返回按类别分组的重要性（观察不同情绪的通道模式）
        normalize: 是否把重要性归一化到和为 1

    返回:
        {
          "importance": (n_channels,)      全局平均重要性（所有层/头/样本）
          "importance_per_layer": (n_layers, n_channels)
          "importance_per_class": {类别: (n_channels,)}   （y 不为 None 时）
        }
    """
    model.eval()
    dataset = SEEDDataset(X, np.zeros(len(X), dtype=np.int64))  # 标签占位，只取 X
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)

    layer_sums, total = None, 0
    class_sums: dict[int, np.ndarray] = {}
    class_counts: dict[int, int] = {}

    for bi, (xb, _) in enumerate(loader):
        logits, attns = model(xb.to(device), return_attn=True)
        # attns: list[n_layers] of (B, n_heads, L, L)
        stacked = torch.stack(attns, dim=0)            # (Layers, B, Heads, L, L)
        # [class] 行 → 通道列：attn[:, :, 0, 1:]；再对头平均
        imp_per_layer = stacked[:, :, :, 0, 1:].mean(dim=2)   # (Layers, B, N)
        imp = imp_per_layer.mean(dim=0).cpu().numpy()         # (B, N) 所有层平均

        if layer_sums is None:
            layer_sums = imp_per_layer.sum(dim=1).cpu().numpy()  # (Layers, N)
        else:
            layer_sums += imp_per_layer.sum(dim=1).cpu().numpy()

        if y is not None:
            yb = y[bi * batch_size: bi * batch_size + len(xb)]
            for c in np.unique(yb):
                m = yb == c
                s = imp[m].sum(axis=0)
                class_sums[c] = class_sums.get(c, 0) + s
                class_counts[c] = class_counts.get(c, 0) + int(m.sum())

        total += len(xb)

    importance = (layer_sums / total).mean(axis=0)           # 层平均 → (N,)
    out = {
        "importance": _norm(importance, normalize),
        "importance_per_layer": layer_sums / total,          # (Layers, N)
        "n_samples": total,
    }
    if y is not None and class_sums:
        out["importance_per_class"] = {
            int(c): _norm(class_sums[c] / class_counts[c], normalize) for c in class_sums
        }
    return out


def _norm(v: np.ndarray, normalize: bool) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    if normalize and v.sum() > 0:
        return v / v.sum()
    return v


def load_model_for_attention(ckpt_path: str, cfg: dict, n_channels: int | None = None,
                             n_bands: int | None = None, device=None):
    """从检查点加载模型（可视化用）。"""
    from ..models import build_model
    from ..training.trainer import load_checkpoint
    from ..utils import get_device

    device = device or get_device()
    model = build_model(cfg, n_channels=n_channels, n_bands=n_bands).to(device)
    meta = load_checkpoint(model, ckpt_path, device=device)
    model.eval()
    return model, meta
