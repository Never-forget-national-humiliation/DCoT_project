"""位置嵌入与 [class] token。

- 位置嵌入：论文公式 (3) 的正弦/余弦编码。注意这里的"位置"是**电极的空间序号**
  （第几号电极），不是时间位置——因为 token 是电极通道。
- [class] token：一个可学习向量，拼在序列最前面（同 BERT / ViT），
  编码器输出中它的位置作为整个样本的情绪表征，接分类头。
"""
from __future__ import annotations

import torch
import torch.nn as nn


def sinusoidal_encoding(n_positions: int, d_model: int) -> torch.Tensor:
    """论文公式 (3)：标准正弦/余弦位置编码，返回 (1, n_positions, d_model)。

    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """
    pe = torch.zeros(n_positions, d_model)
    pos = torch.arange(n_positions, dtype=torch.float).unsqueeze(1)      # (n_pos, 1)
    div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float)
                    * (-torch.log(torch.tensor(10000.0)) / d_model))     # (d_model/2,)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.unsqueeze(0)


class PositionalEmbedding(nn.Module):
    """位置嵌入模块：sinusoidal（固定，可缓存）或 learnable（可训练）。"""

    def __init__(self, n_positions: int, d_model: int, kind: str = "sinusoidal") -> None:
        super().__init__()
        self.kind = kind
        self.n_positions = n_positions
        self.d_model = d_model
        if kind == "sinusoidal":
            # 注册为 buffer：随模型移动到设备，但不参与训练
            self.register_buffer("pe", sinusoidal_encoding(n_positions, d_model))
        elif kind == "learnable":
            self.pe = nn.Parameter(torch.zeros(1, n_positions, d_model))
            nn.init.trunc_normal_(self.pe, std=0.02)
        else:
            raise ValueError(f"未知位置嵌入类型: {kind}（可选：sinusoidal / learnable）")

    def forward(self) -> torch.Tensor:
        """返回 (1, n_positions, d_model) 的嵌入张量。"""
        return self.pe
