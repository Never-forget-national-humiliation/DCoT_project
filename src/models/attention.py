"""多头自注意力（MSA）。

论文公式 (4)：Attention(Q, K, V) = softmax(QKᵀ / √d_k) · V

可解释性来源：序列中第 0 位是 [class] token，第 1..N 位是各电极通道 token。
注意力矩阵中 **[class] 行 × 通道列** 的权重即"该电极通道对情绪判断的重要性"，
逐层逐头平均后画成脑地形图（见 src/visualization/）。

这里用 PyTorch 手写实现（而非 nn.MultiheadAttention），
因为需要 forward 直接返回注意力权重矩阵供可视化使用。
"""
from __future__ import annotations

import torch
import torch.nn as nn


class MultiHeadSelfAttention(nn.Module):
    """多头自注意力：输入 (B, L, d_model)，输出 (B, L, d_model)。

    return_attn=True 时额外返回注意力权重 (B, n_heads, L, L)。
    """

    def __init__(self, d_model: int = 64, n_heads: int = 8, dropout: float = 0.2) -> None:
        super().__init__()
        assert d_model % n_heads == 0, f"d_model({d_model}) 必须能被头数({n_heads})整除"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5  # 缩放因子 1/√d_k

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        b, l, _ = x.shape
        # (B, L, 3*d_model) → (3, B, n_heads, L, head_dim)
        qkv = self.qkv(x).reshape(b, l, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]           # 各 (B, n_heads, L, head_dim)

        # 缩放点积注意力：softmax(QKᵀ/√d_k)
        # 注：曾尝试改用 F.scaled_dot_product_attention 加速，但实测在无 flash attention
        # 的老显卡（GTX 1060/Pascal）上，其 dropout 的随机数流与手写实现不同，
        # 训练显著变差（准确率 78% → 49%），故保留手写实现（两者数学等价）。
        attn = (q @ k.transpose(-2, -1)) * self.scale   # (B, n_heads, L, L)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        out = (attn @ v).transpose(1, 2).reshape(b, l, self.d_model)  # (B, L, d_model)
        out = self.proj_drop(self.proj(out))

        if return_attn:
            return out, attn
        return out
