"""数据集封装：加载预处理后的 .npz 特征，构建 PyTorch Dataset 与标准化工具。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ..utils import resolve_path


class SEEDDataset(Dataset):
    """SEED DE 特征数据集。

    X: (n, n_channels, n_time, n_bands) float32
    y: (n,) int64（0=消极, 1=中性, 2=积极）
    """

    def __init__(self, X: np.ndarray, y: np.ndarray) -> None:
        self.X = torch.as_tensor(np.ascontiguousarray(X), dtype=torch.float32)
        self.y = torch.as_tensor(np.ascontiguousarray(y), dtype=torch.long)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]

    def subset(self, indices: np.ndarray) -> "SEEDDataset":
        """按索引取子集（返回新 Dataset，不复制底层张量数据的内存视图）。"""
        return SEEDDataset(self.X[indices].numpy(), self.y[indices].numpy())


def load_subject(subject_id: int, processed_dir: str | Path) -> dict:
    """加载某被试的预处理特征 npz，返回 {X, y, trial_id, session_id, sample_start}。"""
    path = resolve_path(Path(processed_dir) / f"subject_{subject_id}.npz")
    if not path.exists():
        raise FileNotFoundError(
            f"找不到 {path}，请先运行：python -m src.preprocessing.preprocess")
    data = np.load(path)
    return {k: data[k] for k in data.files}


def select_bands(X: np.ndarray, band_indices: list[int]) -> np.ndarray:
    """按频带索引选择子集，X: (n, 62, 10, 5) → (n, 62, 10, len(band_indices))。"""
    return X[..., list(band_indices)]


def select_channels(X: np.ndarray, channel_indices: list[int]) -> np.ndarray:
    """按电极通道索引选择子集，X: (n, 62, 10, 5) → (n, k, 10, 5)。"""
    return X[:, list(channel_indices), :, :]


# ------------------------- 标准化（避免信息泄漏） -------------------------

def fit_normalizer(X_train: np.ndarray, mode: str = "global") -> dict:
    """在**训练集**上拟合标准化统计量。

    mode:
        global        整个特征共享一个 mean/std（默认，最保守）
        per_band      每个频带一组 mean/std，形状 (1,1,1,5)
        per_channel   每个电极一组 mean/std，形状 (1,62,1,1)
        per_feature   每个（电极 × 频带）组合独立标准化，形状 (1,62,1,5)
                      —— 与 SVM 基线的 StandardScaler 口径一致
    """
    eps = 1e-6
    if mode == "global":
        axes = (0, 1, 2, 3)
        shape = (1, 1, 1, 1)
    elif mode == "per_band":
        axes = (0, 1, 2)
        shape = (1, 1, 1, X_train.shape[3])
    elif mode == "per_channel":
        axes = (0, 2, 3)
        shape = (1, X_train.shape[1], 1, 1)
    elif mode == "per_feature":
        axes = (0, 2)
        shape = (1, X_train.shape[1], 1, X_train.shape[3])
    else:
        raise ValueError(f"未知标准化模式: {mode}")
    mean = X_train.mean(axis=axes).reshape(shape)
    std = X_train.std(axis=axes).reshape(shape) + eps
    return {"mean": mean.astype(np.float32), "std": std.astype(np.float32), "mode": mode}


def apply_normalizer(X: np.ndarray, stats: dict) -> np.ndarray:
    """应用标准化统计量。"""
    return ((X - stats["mean"]) / stats["std"]).astype(np.float32)
