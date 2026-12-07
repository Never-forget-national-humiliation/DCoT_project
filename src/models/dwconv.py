"""DW-CONV 层：把每个 EEG 电极通道编码成一个 token（论文核心设计之一）。

论文设计要点：
1. 不用 ViT 式方块 patch 切分——那会破坏时间连续性，并把同一时刻不同频带的
   特征拆到不同 token 里；
2. 改用卷积沿时间轴滑动，卷积核频率维覆盖全部频带（5×3 中的 5），
   自然融合频带信息；
3. 采用**深度可分离卷积**（depthwise）：每组卷积核只作用于一个输入通道，
   通道之间不混合，从而保持每个电极通道的独立性——这样后面 Transformer
   的注意力权重才能解释为"单电极通道的重要性"。

维度推导（论文 Table 1）：
    输入  x: (B, N, C, T)      B=batch, N=62 电极, C=5 频带, T=10 时间点
    卷积    kernel=(C, f)=(5, 3), stride=(1, s), groups=N=62
    输出  z: (B, N, 1, D_f)    D_f = 1 + (T - f)/s = 1 + (10-3)/1 = 8
    投影  z: (B, N, d_model)   每个通道的 8 维向量线性投影到 d_model
"""
from __future__ import annotations

import torch
import torch.nn as nn


class DepthwiseConvTokenizer(nn.Module):
    """DW-CONV 分词器：输入 (B, N, C, T) → 输出 (B, N, d_model)。

    注意：这里输入张量的频率维在时间维之前，与论文卷积核 "C×f" 的书写顺序一致，
    因此 kernel_size 可以直接写成 (kernel_freq, kernel_time)。
    """

    def __init__(
        self,
        n_channels: int = 62,
        n_bands: int = 5,
        n_time: int = 10,
        kernel_freq: int | None = None,
        kernel_time: int = 3,
        stride_time: int = 1,
        d_model: int = 64,
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.n_bands = n_bands
        self.n_time = n_time
        # 频率维卷积核默认覆盖全部频带（论文：频率维 5 全覆盖）
        self.kernel_freq = n_bands if kernel_freq is None else kernel_freq
        self.kernel_time = kernel_time
        self.stride_time = stride_time
        # 输出时间长度 D_f（论文公式：D_f = 1 + (T - f)/s）
        self.out_len = 1 + (n_time - kernel_time) // stride_time
        assert self.kernel_freq == n_bands, (
            f"频率维卷积核必须覆盖全部频带（当前 {self.kernel_freq} != {n_bands}）"
        )
        assert self.out_len > 0, "卷积时间核不能大于输入时间长度"

        self.conv = nn.Conv2d(
            in_channels=n_channels,
            out_channels=n_channels,
            kernel_size=(self.kernel_freq, self.kernel_time),
            stride=(1, stride_time),
            # ★ 深度卷积的关键：groups = 输入通道数，保证通道间不混合
            groups=n_channels,
            bias=False,
        )
        # 每个 token 的 D_f(=8) 维向量线性投影到 d_model
        # （论文未说明 8 维如何衔接 Transformer，此处按 ViT 惯例补全）
        self.proj = nn.Linear(self.out_len, d_model)

    @property
    def n_tokens(self) -> int:
        """输出 token 数量 = 电极通道数。"""
        return self.n_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.conv(x)          # (B, N, 1, D_f)
        z = z.squeeze(2)          # (B, N, D_f)
        z = self.proj(z)          # (B, N, d_model)
        return z


class FlattenTokenizer(nn.Module):
    """消融用：无 DW-CONV，直接把每个通道的 (C, T) 特征展平后线性投影为一个 token。

    用于 exp1 的"有无 DW-CONV"对比，保持通道独立性但去掉时间卷积。
    """

    def __init__(self, n_channels: int = 62, n_bands: int = 5, n_time: int = 10, d_model: int = 64):
        super().__init__()
        self.n_channels = n_channels
        self.n_bands = n_bands
        self.n_time = n_time
        self.proj = nn.Linear(n_bands * n_time, d_model)

    @property
    def n_tokens(self) -> int:
        return self.n_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c, t = x.shape
        z = x.reshape(b, n, c * t)   # (B, N, C*T)
        return self.proj(z)          # (B, N, d_model)


class PatchTokenizer(nn.Module):
    """ViT 式方块 patch 切分（exp4 对照方案）。

    把每个通道的 (C, T) 特征图切成 patch_size=(pt, pc) 的方块，每块展平后
    线性投影为一个 token。与 DW-CONV 的差别：
      - patch 边界是硬切分，跨边界处时间连续性被破坏；
      - 当 pc < C 时，同一时刻的不同频带会被拆到不同 token 里。
    每个通道产生 n_patches = (T/pt) × (C/pc) 个 token，总 token 数 = N × n_patches。
    """

    def __init__(
        self,
        n_channels: int = 62,
        n_bands: int = 5,
        n_time: int = 10,
        patch_size: tuple[int, int] = (5, 5),
        d_model: int = 64,
    ) -> None:
        super().__init__()
        pt, pc = patch_size  # (时间, 频率)
        assert n_time % pt == 0, f"时间长度 {n_time} 不能被 patch 时间尺寸 {pt} 整除"
        assert n_bands % pc == 0, f"频带数 {n_bands} 不能被 patch 频率尺寸 {pc} 整除"
        self.n_channels = n_channels
        self.n_bands = n_bands
        self.n_time = n_time
        self.pt, self.pc = pt, pc
        self.n_patches = (n_time // pt) * (n_bands // pc)
        self.proj = nn.Linear(pt * pc, d_model)

    @property
    def n_tokens(self) -> int:
        return self.n_channels * self.n_patches

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c, t = x.shape
        cg, tg = c // self.pc, t // self.pt
        # (B, N, C, T) → (B, N, cg, pc, tg, pt) → (B, N, cg, tg, pt, pc)
        z = x.reshape(b, n, cg, self.pc, tg, self.pt).permute(0, 1, 2, 4, 5, 3)
        z = z.reshape(b, n, self.n_patches, self.pt * self.pc)   # 每个 patch 展平
        z = self.proj(z)                                          # (B, N, n_patches, d_model)
        return z.reshape(b, n * self.n_patches, -1)               # 拍平成 token 序列


def build_tokenizer(input_mode: str, **kwargs) -> nn.Module:
    """按输入模式构建分词器（供 dcot.py 调用）。"""
    if input_mode == "sequence":
        return DepthwiseConvTokenizer(**kwargs)
    if input_mode == "flatten":
        return FlattenTokenizer(**kwargs)
    if input_mode == "patch":
        return PatchTokenizer(**kwargs)
    raise ValueError(f"未知输入模式: {input_mode}（可选：sequence / flatten / patch）")
