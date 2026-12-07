"""通道筛选：按注意力重要性排序电极，选出 top-k 关键通道。

论文实验 3 用筛选出的少量通道（4/6/7/8 个）重新训练模型，
验证"少数关键通道即可达到接近全通道的识别性能"。
论文未给出具体的通道组合，本实现按**注意力权重从高到低**自动选取。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..utils import resolve_path


def rank_channels(importance: np.ndarray, channel_names: list[str]) -> list[tuple[str, float, int]]:
    """按重要性降序排列通道。

    返回: [(通道名, 重要性, 原始索引), ...]（索引对应 .mat 文件里的通道顺序）
    """
    order = np.argsort(-np.asarray(importance).ravel())
    return [(channel_names[i], float(importance[i]), int(i)) for i in order]


def select_top_k(importance: np.ndarray, k: int) -> list[int]:
    """返回重要性最高的 k 个通道的**原始索引**（升序排列，便于切片）。"""
    order = np.argsort(-np.asarray(importance).ravel())[:k]
    return sorted(int(i) for i in order)


def save_selection(path: str | Path, channel_names: list[str],
                   importance: np.ndarray, ks: list[int] = (4, 6, 7, 8)) -> dict:
    """把排序结果与各 k 值对应的通道集合保存成 JSON。"""
    ranked = rank_channels(importance, channel_names)
    data = {
        "ranked_channels": [{"name": n, "importance": v, "index": i} for n, v, i in ranked],
        "top_k": {str(k): select_top_k(importance, k) for k in ks},
        "top_k_names": {str(k): [channel_names[i] for i in select_top_k(importance, k)]
                        for k in ks},
    }
    path = resolve_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


def load_selection(path: str | Path) -> dict:
    """读取保存的通道筛选结果。"""
    return json.loads(resolve_path(path).read_text(encoding="utf-8"))


def print_ranking(importance: np.ndarray, channel_names: list[str], top_n: int = 15) -> None:
    """打印重要性前 top_n 的通道（控制台查看）。"""
    ranked = rank_channels(importance, channel_names)
    print(f"注意力重要性排名前 {top_n} 的通道：")
    for rank, (name, val, idx) in enumerate(ranked[:top_n], start=1):
        print(f"  {rank:>2}. {name:<5} 重要性={val:.5f} (索引 {idx})")
