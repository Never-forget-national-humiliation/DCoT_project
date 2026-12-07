"""公共工具函数：配置加载、随机种子、设备选择、路径解析。"""
from __future__ import annotations

import os
import random
import sys
from pathlib import Path

import numpy as np
import yaml

# 项目根目录（本文件位于 <root>/src/utils.py）
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def ensure_project_root_on_path() -> None:
    """把项目根目录加入 sys.path，保证 `from src.xxx import ...` 在任意 cwd 下可用。"""
    root = str(PROJECT_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def load_config(path: str | os.PathLike | None = None) -> dict:
    """加载 YAML 配置。path 为 None 时使用默认配置 configs/dcot_seed.yaml。"""
    if path is None:
        path = PROJECT_ROOT / "configs" / "dcot_seed.yaml"
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def load_channels_config(path: str | os.PathLike | None = None) -> dict:
    """加载通道/频带配置文件 configs/channels.yaml。"""
    if path is None:
        path = PROJECT_ROOT / "configs" / "channels.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(p: str | os.PathLike) -> Path:
    """把配置中的相对路径解析为相对项目根目录的绝对路径。"""
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def set_seed(seed: int) -> None:
    """固定所有随机源，保证实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # 注意：不强制 deterministic，否则部分算子会退化且与论文复现目标无关
    except ImportError:
        pass


def get_device(prefer_cuda: bool = True):
    """返回可用设备（默认优先 CUDA）。"""
    import torch

    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def describe_device() -> str:
    """返回设备描述字符串，便于日志打印。"""
    import torch

    if torch.cuda.is_available():
        return f"CUDA ({torch.cuda.get_device_name(0)})"
    return "CPU"


def denormalize_labels(y):
    """把 SEED 原始标签 {1, 0, -1} 映射为 {2, 1, 0}（积极=2, 中性=1, 消极=0）。

    直接用于 numpy 数组或列表。
    """
    y = np.asarray(y)
    mapping = {1: 2, 0: 1, -1: 0}
    out = np.empty_like(y)
    for k, v in mapping.items():
        out[y == k] = v
    return out


LABEL_NAMES_CN = ["消极", "中性", "积极"]  # 索引 0/1/2 对应的中文标签名


def setup_chinese_font() -> bool:
    """配置 matplotlib 中文字体，返回系统是否有可用中文字体。

    必须在任何绘图之前调用，否则图中的中文会显示为方块。
    - Windows：黑体（SimHei）/ 微软雅黑
    - Linux（如 AutoDL 云端）：Noto Sans CJK / 文泉驿微米黑
      若都没有，可执行 `apt-get install -y fonts-noto-cjk` 安装。
    """
    import matplotlib
    from matplotlib import font_manager

    candidates = ["SimHei", "Microsoft YaHei", "SimSun", "Noto Sans CJK SC",
                  "Noto Sans SC", "WenQuanYi Micro Hei", "Source Han Sans CN"]
    matplotlib.rcParams["font.sans-serif"] = candidates + ["DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False  # 修复负号显示
    available = {f.name for f in font_manager.fontManager.ttflist}
    found = any(c in available for c in candidates)
    if not found:
        import warnings
        warnings.warn("未找到中文字体，图中的中文将显示为方块。"
                      "Linux 上可尝试：apt-get install -y fonts-noto-cjk")
    return found
