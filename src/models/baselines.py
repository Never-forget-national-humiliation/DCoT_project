"""对比基线模型：SVM（传统方法）与 DGCNN（图神经网络方法）。

DGCNN 参考 Song et al. 2018《EEG Emotion Recognition Using Dynamical Graph
Convolutional Neural Networks》，这里为不引入 torch_geometric 依赖做了简化实现：
    - 初始图：按电极空间距离构建邻接矩阵（高斯核）
    - 第 1 层：切比雪夫图卷积（K=2）
    - 第 2、3 层：动态图边卷积 EdgeConv（特征空间 kNN 动态更新图结构）
    - 池化：全局最大 + 平均 → 全连接分类
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ..visualization.brain_topomap import CB_POS, seed_to_mne_name


# ---------------------------------------------------------------- 电极邻接矩阵
def get_electrode_positions(channel_names: list[str]) -> np.ndarray:
    """取 62 个电极的 3D 坐标 (62, 3)（米）。"""
    import mne

    std = mne.channels.make_standard_montage("standard_1020")
    std_pos = std.get_positions()["ch_pos"]
    pos = []
    for name in channel_names:
        if name in CB_POS:
            pos.append(CB_POS[name])
        else:
            pos.append(std_pos[seed_to_mne_name(name)])
    return np.asarray(pos, dtype=np.float64)


def build_distance_adjacency(channel_names: list[str], sigma_scale: float = 1.0) -> np.ndarray:
    """按电极空间距离构建邻接矩阵（高斯核），返回 (N, N)。"""
    pos = get_electrode_positions(channel_names)
    d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)   # (N, N)
    sigma = d[d > 0].mean() * sigma_scale
    A = np.exp(-(d ** 2) / (2 * sigma ** 2))
    np.fill_diagonal(A, 0.0)
    return A


def normalized_laplacian(A: np.ndarray) -> np.ndarray:
    """归一化拉普拉斯 L = I - D^(-1/2) A D^(-1/2)，再缩放到 [-1, 1]。"""
    deg = A.sum(axis=1)
    d_inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    L = np.eye(len(A)) - (d_inv_sqrt[:, None] * A * d_inv_sqrt[None, :])
    # 特征值范围约 [0, 2] → 缩放到 [-1, 1]：L̃ = L - I
    return L - np.eye(len(A))


# ---------------------------------------------------------------- DGCNN 组件
class ChebConv(nn.Module):
    """切比雪夫图卷积：X' = Σ_k T_k(L̃) · X · W_k。"""

    def __init__(self, in_features: int, out_features: int, K: int = 2) -> None:
        super().__init__()
        self.K = K
        self.weight = nn.Parameter(torch.empty(K, in_features, out_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x: torch.Tensor, L_tilde: torch.Tensor) -> torch.Tensor:
        # 切比雪夫递推：T_0 = I, T_1 = L̃, T_k = 2L̃ T_{k-1} - T_{k-2}
        T = [torch.eye(L_tilde.shape[0], device=x.device, dtype=x.dtype), L_tilde]
        for _ in range(2, self.K):
            T.append(2 * L_tilde @ T[-1] - T[-2])
        out = 0
        for k in range(self.K):
            out = out + T[k] @ x @ self.weight[k]      # (B, N, out)
        return out


class EdgeConv(nn.Module):
    """动态图边卷积：在特征空间做 kNN 建图，边特征 [x_i, x_j - x_i] 过 MLP 后取最大。"""

    def __init__(self, in_features: int, out_features: int, k: int = 10) -> None:
        super().__init__()
        self.k = k
        self.mlp = nn.Sequential(
            nn.Linear(2 * in_features, out_features),
            nn.ReLU(inplace=True),
            nn.Linear(out_features, out_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, f = x.shape
        k = min(self.k, n - 1)
        # 特征空间 kNN 建图（动态图：每层重算）
        d = torch.cdist(x, x)                                  # (B, N, N)
        idx = d.topk(k + 1, dim=-1, largest=False).indices[..., 1:]   # (B, N, k)
        idx_exp = idx.unsqueeze(-1).expand(-1, -1, -1, f)
        x_i = x.unsqueeze(2).expand(-1, -1, k, -1)             # (B, N, k, F)
        x_j = torch.gather(x.unsqueeze(1).expand(-1, n, -1, -1), 2, idx_exp)
        edge = torch.cat([x_i, x_j - x_i], dim=-1)             # (B, N, k, 2F)
        return self.mlp(edge).max(dim=2).values                # (B, N, out)


class DGCNN(nn.Module):
    """简化版 DGCNN：切比雪夫图卷积 + 两层动态图边卷积 + 全局池化分类。

    输入: (B, N, n_features)，N=电极数，n_features = 时间点数 × 频带数（展平）
    """

    def __init__(self, adj: np.ndarray, n_features: int = 50, n_classes: int = 3,
                 k: int = 10, dropout: float = 0.3) -> None:
        super().__init__()
        L = normalized_laplacian(adj).astype(np.float32)
        self.register_buffer("L_tilde", torch.tensor(L))
        n_nodes = int(L.shape[0])
        self.cheb1 = ChebConv(n_features, 64, K=2)
        self.edge2 = EdgeConv(64, 64, k=k)
        self.edge3 = EdgeConv(64, 128, k=k)
        self.norm1 = nn.BatchNorm1d(n_nodes)
        self.norm2 = nn.BatchNorm1d(n_nodes)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(128 * 2, 128), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, F)
        z = torch.relu(self.norm1(self.cheb1(x, self.L_tilde)))    # (B, N, 64)
        z = torch.relu(self.norm2(self.edge2(z)))                  # (B, N, 64)
        z = torch.relu(self.edge3(z))                              # (B, N, 128)
        # 全局最大 + 平均池化
        z = torch.cat([z.max(dim=1).values, z.mean(dim=1)], dim=-1)  # (B, 256)
        return self.head(self.drop(z))


class SVMClassifier:
    """SVM 基线：标准化 + RBF 核支持向量机。

    pool='mean'（默认）：先把 10 秒窗在时间维平均，得到 (n, 62×5=310) 特征——
        这是 SEED 类工作中常见的 SVM 基线用法（维数可控，小样本下更稳）；
    pool='flatten'：直接把 (62, 10, 5) 展平成 3100 维（高维小样本时容易过拟合）。
    """

    def __init__(self, C: float = 1.0, gamma: str = "scale", pool: str = "mean") -> None:
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC

        assert pool in ("mean", "flatten")
        self.pool = pool
        self.model = make_pipeline(StandardScaler(), SVC(C=C, gamma=gamma))

    def _featurize(self, X: np.ndarray) -> np.ndarray:
        # X: (n, N, T, C)
        if self.pool == "mean":
            return X.mean(axis=2).reshape(len(X), -1)     # 时间维平均 → (n, N*C)
        return X.reshape(len(X), -1)

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.model.fit(self._featurize(X), y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(self._featurize(X))
