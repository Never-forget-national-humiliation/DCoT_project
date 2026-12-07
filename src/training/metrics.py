"""评估指标与结果保存：ACC / F1 / 混淆矩阵 / 结果汇总。"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

from ..utils import LABEL_NAMES_CN, resolve_path


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """计算单次评估的全部指标。"""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    per_class_recall = cm.diagonal() / np.maximum(cm.sum(axis=1), 1)
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "per_class_recall": per_class_recall.tolist(),   # [消极, 中性, 积极]
        "confusion": cm,
        "y_true": y_true,
        "y_pred": y_pred,
    }


def summarize_runs(runs: list[dict]) -> dict:
    """把多次运行（多折/多种子）的指标汇总为 mean ± std。"""
    keys = ["acc", "f1_macro", "f1_weighted", "precision_macro", "recall_macro"]
    out = {}
    for k in keys:
        vals = np.array([r[k] for r in runs], dtype=np.float64)
        out[k] = float(vals.mean())
        out[k + "_std"] = float(vals.std())
    recalls = np.array([r["per_class_recall"] for r in runs], dtype=np.float64)  # (n, 3)
    out["per_class_recall_mean"] = recalls.mean(axis=0).tolist()
    out["per_class_recall_std"] = recalls.std(axis=0).tolist()
    # 累计混淆矩阵（所有运行求和），便于画总混淆矩阵
    out["confusion_sum"] = np.sum([np.asarray(r["confusion"]) for r in runs], axis=0)
    out["n_runs"] = len(runs)
    return out


def format_summary(summary: dict, name: str = "") -> str:
    """把汇总指标格式化成一行易读文本。"""
    head = f"{name}: " if name else ""
    return (f"{head}ACC = {summary['acc']*100:.2f} ± {summary['acc_std']*100:.2f}%  "
            f"F1(macro) = {summary['f1_macro']:.4f} ± {summary['f1_macro_std']:.4f}  "
            f"(n={summary['n_runs']} 次运行)")


def save_confusion_matrix(cm: np.ndarray, path: str | Path, title: str = "混淆矩阵") -> None:
    """画并保存混淆矩阵图（带中文类别标签）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ..utils import setup_chinese_font
    setup_chinese_font()

    path = resolve_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3), labels=LABEL_NAMES_CN)
    ax.set_yticks(range(3), labels=LABEL_NAMES_CN)
    ax.set_xlabel("预测标签")
    ax.set_ylabel("真实标签")
    ax.set_title(title)
    # 在每个格子里写数值
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def append_result_csv(row: dict, path: str | Path) -> None:
    """把一行实验结果追加写入 CSV（文件不存在时自动建表头）。"""
    path = resolve_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with open(path, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)
