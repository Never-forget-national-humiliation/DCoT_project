"""62 通道脑地形图：把通道重要性画成头皮分布图。

用 mne 的 standard_1020 蒙太奇定位电极（mne 里电极名大小写为 Fp1/Fpz...，
SEED 通道表是全大写 FP1/FPZ...，需要做名称映射）。
mne 标准蒙太奇**不含小脑电极 CB1/CB2**，这里手动补充其 3D 坐标
（坐标取自 SEED 数据集使用的 BESA 标准电极位置，单位：米）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..utils import resolve_path

# CB1/CB2 小脑电极坐标（mne 标准蒙太奇缺失，手动补充）
CB_POS = {
    "CB1": np.array([-0.0771, -0.0932, -0.0335]),
    "CB2": np.array([0.0771, -0.0932, -0.0335]),
}


def seed_to_mne_name(name: str) -> str:
    """SEED 通道名 → mne standard_1020 命名。

    FP1→Fp1, FPZ→Fpz, FZ→Fz, CZ→Cz ...（末尾 Z 变 z）
    """
    name = name.strip()
    if name in ("FP1", "FP2", "FPZ"):
        return "Fp" + name[2:].lower()      # FP1 → Fp1
    if name.endswith("Z"):
        return name[:-1] + "z"
    return name


def build_seed_info(channel_names: list[str], sfreq: float = 200.0):
    """构建 SEED 62 通道的 mne Info（含 CB1/CB2 的手动坐标）。"""
    import mne

    std = mne.channels.make_standard_montage("standard_1020")
    std_pos = std.get_positions()["ch_pos"]

    ch_pos, used_names = {}, []
    missing = []
    for orig in channel_names:
        mapped = seed_to_mne_name(orig)
        if orig in CB_POS:                    # CB1/CB2 手动补
            ch_pos[mapped] = CB_POS[orig]
        elif mapped in std_pos:
            ch_pos[mapped] = std_pos[mapped]
        else:
            missing.append(orig)
        used_names.append(mapped)
    if missing:
        raise ValueError(f"以下通道在 standard_1020 中找不到位置: {missing}")

    montage = mne.channels.make_dig_montage(ch_pos=ch_pos, coord_frame="head")
    info = mne.create_info(ch_names=used_names, sfreq=sfreq, ch_types="eeg")
    info.set_montage(montage)
    return info


def plot_topomap(
    values: np.ndarray,
    channel_names: list[str],
    save_path: str | Path | None = None,
    title: str = "通道重要性脑地形图",
    cmap: str = "Reds",
    vlim: tuple[float, float] | None = None,
    show: bool = False,
):
    """画 62 通道脑地形图。

    参数:
        values:        (62,) 各通道重要性（顺序与 channel_names 一致）
        channel_names: 62 个通道名（SEED 全大写命名）
        save_path:     保存路径（None 则不保存）
        vlim:          颜色范围 (vmin, vmax)，None 自动
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mne

    from ..utils import setup_chinese_font
    setup_chinese_font()

    values = np.asarray(values, dtype=np.float64).ravel()
    assert len(values) == len(channel_names), \
        f"数值个数({len(values)})与通道数({len(channel_names)})不一致"

    info = build_seed_info(channel_names)
    fig, ax = plt.subplots(figsize=(6, 5))
    if vlim is None:
        vlim = (float(values.min()), float(values.max()))
    im, _ = mne.viz.plot_topomap(
        values, info, axes=ax, show=False, cmap=cmap, vlim=vlim, contours=4,
        sensors=True, extrapolate="head",
    )
    ax.set_title(title)
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("注意力权重（归一化）")
    fig.tight_layout()

    if save_path is not None:
        save_path = resolve_path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200)
        print(f"脑地形图已保存: {save_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_topomap_grid(values_dict: dict, channel_names: list[str],
                      save_path: str | Path | None = None,
                      cmap: str = "Reds"):
    """把多组重要性（如不同情绪）画成一张对比图。

    参数:
        values_dict: {子图标题: (62,) 重要性}
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mne

    from ..utils import setup_chinese_font
    setup_chinese_font()

    info = build_seed_info(channel_names)
    n = len(values_dict)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.2))
    if n == 1:
        axes = [axes]
    vmin = min(float(np.min(v)) for v in values_dict.values())
    vmax = max(float(np.max(v)) for v in values_dict.values())
    for ax, (title, values) in zip(axes, values_dict.items()):
        im, _ = mne.viz.plot_topomap(np.asarray(values).ravel(), info, axes=ax,
                                     show=False, cmap=cmap, vlim=(vmin, vmax),
                                     contours=3, sensors=False)
        ax.set_title(title, fontsize=11)
        fig.colorbar(im, ax=ax, shrink=0.7)
    fig.tight_layout()
    if save_path is not None:
        save_path = resolve_path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200)
        print(f"脑地形图对比图已保存: {save_path}")
    plt.close(fig)
    return fig
