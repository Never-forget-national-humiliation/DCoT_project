"""DCoT 主模型：Depthwise Convolution + Transformer。

整体数据流（论文架构）：
    输入 x: (B, 62, 10, 5)   ← 62 通道 × 10 秒 × 5 频带 的 DE 特征
      │
      ▼ DW-CONV（或消融/对照模式下的分词器）
    (B, 62, d_model)         ← 每个电极通道一个 token
      │
      ▼ 前置 [class] token + 正弦位置嵌入（按电极序号）
    (B, 63, d_model)
      │
      ▼ Transformer 编码器 ×5（MSA 8 头 + FFN 1024 + GELU + Dropout 0.2）
      │   └── 注意力权重 → [class] 对各通道的重要性 → 脑地形图
      ▼ 取第 0 位（[class]）输出
    (B, d_model) → LayerNorm → Linear → (B, 3)   ← 消极 / 中性 / 积极
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .dwconv import build_tokenizer
from .embeddings import PositionalEmbedding
from .encoder import EncoderLayer


class DCoT(nn.Module):
    """DCoT 情绪识别模型。"""

    def __init__(
        self,
        n_channels: int = 62,
        n_bands: int = 5,
        n_time: int = 10,
        d_model: int = 64,
        n_layers: int = 5,
        n_heads: int = 8,
        ffn_hidden: int = 1024,
        dropout: float = 0.2,
        n_classes: int = 3,
        input_mode: str = "sequence",
        dwconv_kernel: tuple[int, int] = (5, 3),   # (频率维, 时间维)，论文 5×3
        dwconv_stride: tuple[int, int] = (1, 1),   # (频率维, 时间维)
        patch_size: tuple[int, int] = (5, 5),      # (时间, 频率)，patch 模式使用
        pos_encoding: str = "sinusoidal",
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.n_bands = n_bands
        self.n_time = n_time
        self.input_mode = input_mode

        # ---------- 1. 分词器：把每个电极通道编码成一个 token ----------
        kernel_freq, kernel_time = dwconv_kernel
        stride_freq, stride_time = dwconv_stride
        if input_mode == "sequence":
            self.tokenizer = build_tokenizer(
                input_mode,
                n_channels=n_channels, n_bands=n_bands, n_time=n_time,
                kernel_freq=kernel_freq, kernel_time=kernel_time,
                stride_time=stride_time, d_model=d_model,
            )
        elif input_mode == "flatten":
            self.tokenizer = build_tokenizer(
                input_mode, n_channels=n_channels, n_bands=n_bands,
                n_time=n_time, d_model=d_model,
            )
        elif input_mode == "patch":
            self.tokenizer = build_tokenizer(
                input_mode, n_channels=n_channels, n_bands=n_bands,
                n_time=n_time, patch_size=patch_size, d_model=d_model,
            )
        else:
            raise ValueError(f"未知输入模式: {input_mode}")

        n_tokens = self.tokenizer.n_tokens

        # ---------- 2. [class] token 与位置嵌入 ----------
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        # 位置嵌入覆盖 [class] + 所有通道 token
        self.pos_embed = PositionalEmbedding(n_tokens + 1, d_model, pos_encoding)
        self.drop = nn.Dropout(dropout)

        # ---------- 3. Transformer 编码器（堆叠 n_layers 层） ----------
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, n_heads, ffn_hidden, dropout)
            for _ in range(n_layers)
        ])
        # Pre-LN 结构需要末端 LayerNorm 稳定训练（ViT 惯例）
        self.norm = nn.LayerNorm(d_model)

        # ---------- 4. 分类头：取 [class] 输出 → 线性分类 ----------
        self.head = nn.Linear(d_model, n_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        """ViT 风格初始化：线性层/LayerNorm 截断正态，[class] token 用 0.02 标准差。"""
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        """前向传播。

        参数:
            x: (B, N, T, C)  DE 特征张量（N=电极数, T=时间点数, C=频带数）
            return_attn: 是否返回各层注意力权重（可视化用）

        返回:
            logits: (B, n_classes)
            attns:  list[Tensor(B, n_heads, L, L)]，仅 return_attn=True 时返回
        """
        # (B, N, T, C) → (B, N, C, T)：频率维提前，与论文卷积核 C×f 对应
        x = x.permute(0, 1, 3, 2)
        z = self.tokenizer(x)                     # (B, n_tokens, d_model)

        b = z.shape[0]
        cls = self.cls_token.expand(b, -1, -1)    # (B, 1, d_model)
        z = torch.cat([cls, z], dim=1)            # (B, 1+n_tokens, d_model)
        z = self.drop(z + self.pos_embed())       # 加位置嵌入

        attns = []
        for layer in self.layers:
            if return_attn:
                z, attn = layer(z, return_attn=True)
                attns.append(attn)
            else:
                z = layer(z)

        z = self.norm(z)
        logits = self.head(z[:, 0])               # 取 [class] 位输出分类

        if return_attn:
            return logits, attns
        return logits


def build_model(cfg: dict, n_channels: int | None = None,
                n_bands: int | None = None, input_mode: str | None = None) -> DCoT:
    """根据配置字典构建 DCoT 模型。

    参数:
        cfg:        完整的配置字典（load_config 的返回值）
        n_channels: 覆盖通道数（通道筛选实验用；默认取配置值 62）
        n_bands:    覆盖频带数（频带消融用；默认取 data.bands 的长度）
        input_mode: 覆盖输入模式（实验用；默认取配置值）
    """
    m = cfg["model"]
    d = cfg["data"]
    # 时间点数 = 样本时长 / 特征时间分辨率，论文：10 秒 / 1 秒 = 10
    n_time = int(d["window_sec"] // d["sample_sec"])
    n_bands = n_bands if n_bands is not None else len(d["bands"])
    # 通道数：默认 62（SEED），通道筛选实验由外部传入
    n_channels = n_channels if n_channels is not None else 62
    # 卷积核频率维始终覆盖全部频带（论文 Table 1 的 "5×3"），
    # 频带消融改变频带数时自动适配（如单频带为 1×3）
    kernel_time = tuple(m["dwconv_kernel"])[1]

    return DCoT(
        n_channels=n_channels,
        n_bands=n_bands,
        n_time=n_time,
        d_model=m["d_model"],
        n_layers=m["n_layers"],
        n_heads=m["n_heads"],
        ffn_hidden=m["ffn_hidden"],
        dropout=m["dropout"],
        n_classes=m["n_classes"],
        input_mode=input_mode if input_mode is not None else m["input_mode"],
        dwconv_kernel=(n_bands, kernel_time),
        dwconv_stride=tuple(m["dwconv_stride"]),
        patch_size=tuple(m["patch_size"]),
        pos_encoding=m["pos_encoding"],
    )
