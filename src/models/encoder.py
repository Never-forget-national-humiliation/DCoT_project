"""Transformer 编码器层（Pre-LN 结构）。

论文公式：
    Z'_l = MSA(LN(Z_{l-1})) + Z_{l-1}     ← 多头自注意力 + 残差
    Z_l  = MLP(LN(Z'_l)) + Z'_l           ← 前馈网络 + 残差

即先 LayerNorm 再进子层（Pre-LN），残差连接用加法。
MLP（FFN）= 两层全连接 + GELU 激活 + Dropout(0.2)，隐层维度 1024。
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .attention import MultiHeadSelfAttention


class MLP(nn.Module):
    """前馈网络：Linear → GELU → Dropout → Linear → Dropout。"""

    def __init__(self, d_model: int = 64, hidden: int = 1024, dropout: float = 0.2) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.act(self.fc1(x)))
        return self.drop(self.fc2(x))


class EncoderLayer(nn.Module):
    """单层 Transformer 编码器（Pre-LN）。"""

    def __init__(self, d_model: int = 64, n_heads: int = 8,
                 ffn_hidden: int = 1024, dropout: float = 0.2) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, ffn_hidden, dropout)

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        # Z' = MSA(LN(Z)) + Z
        if return_attn:
            attn_out, attn = self.attn(self.norm1(x), return_attn=True)
            x = x + attn_out
        else:
            x = x + self.attn(self.norm1(x))
        # Z = MLP(LN(Z')) + Z'
        x = x + self.mlp(self.norm2(x))
        if return_attn:
            return x, attn
        return x
