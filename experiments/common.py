"""实验公共工具：统一被试内评估协议、数据加载、结果保存。

所有消融/对比实验都复用同一套协议（每个被试 12 trial 训练 / 3 trial 测试，
10 折 × 10 种子），保证不同实验之间结果可比。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# 允许以 `python experiments/expX.py` 方式直接运行
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.dataset import load_subject, select_bands, select_channels  # noqa: E402
from src.training.metrics import summarize_runs  # noqa: E402
from src.training.train_subject_dep import split_trials  # noqa: E402
from src.utils import get_device, load_config, resolve_path  # noqa: E402


def load_subject_session(cfg: dict, sid: int, session: int = 1,
                         band_indices: list[int] | None = None,
                         channel_indices: list[int] | None = None):
    """加载某被试的数据；可选做频带/通道子集选择。

    session: 1/2/3 表示单个 session；0 表示合并全部 session。
    返回 (X, y, unit)，unit = session_id×100 + trial_id，唯一标识一个 trial。
    """
    d = load_subject(sid, cfg["data"]["processed_dir"])
    mask = (np.ones(len(d["y"]), dtype=bool) if session == 0
            else d["session_id"] == session)
    X, y = d["X"][mask], d["y"][mask]
    unit = (d["session_id"][mask].astype(np.int64) * 100
            + d["trial_id"][mask].astype(np.int64))
    if band_indices is not None:
        X = select_bands(X, band_indices)
    if channel_indices is not None:
        X = select_channels(X, channel_indices)
    return X, y, unit


def make_dcot_train_fn(cfg: dict, device, input_mode: str | None = None,
                       n_channels: int | None = None):
    """构造 DCoT 的训练函数（闭包），签名 (X_tr, y_tr, X_te, y_te, seed) -> metrics。"""
    from src.training.trainer import train_one_run

    def train_fn(X_tr, y_tr, X_te, y_te, seed):
        return train_one_run(cfg, X_tr, y_tr, X_te, y_te, seed=seed, device=device,
                             input_mode=input_mode, n_channels=n_channels)
    return train_fn


def run_protocol(cfg: dict, subjects: list[int], folds: int, seeds: list[int],
                 train_fn, session: int = 1,
                 band_indices: list[int] | None = None,
                 channel_indices: list[int] | None = None,
                 verbose: bool = True) -> tuple[list[dict], dict]:
    """统一的被试内评估协议。

    参数:
        train_fn: (X_tr, y_tr, X_te, y_te, seed) -> metrics dict
    返回:
        (所有运行指标列表, 汇总统计)
    """
    all_runs: list[dict] = []
    for sid in subjects:
        X, y, unit = load_subject_session(cfg, sid, session, band_indices, channel_indices)
        trial_labels = {int(t): int(y[unit == t][0]) for t in np.unique(unit)}
        # 合并多 session 时按比例扩大测试 trial 数
        n_test = int(cfg["experiment"]["n_test_trials"])
        if session == 0:
            n_test *= 3
        for fold in range(folds):
            rng = np.random.default_rng(1000 * sid + fold)
            tr_t, te_t = split_trials(trial_labels, n_test, rng)
            tr, te = np.isin(unit, tr_t), np.isin(unit, te_t)
            for seed in seeds:
                m = train_fn(X[tr], y[tr], X[te], y[te], seed)
                m["subject"] = sid
                m["fold"] = fold
                all_runs.append(m)
        if verbose:
            s = summarize_runs([r for r in all_runs if r["subject"] == sid])
            print(f"  被试 {sid}: ACC = {s['acc']*100:.2f}%")
    return all_runs, summarize_runs(all_runs)


def save_experiment_result(cfg: dict, name: str, rows: list[dict]) -> None:
    """把实验的多行结果保存为 CSV。"""
    import pandas as pd

    path = resolve_path(cfg["output"]["results_dir"]) / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    print(f"结果已保存: {path}")


def standard_args(parser) -> None:
    """给实验脚本添加通用命令行参数。"""
    parser.add_argument("--config", default=None)
    parser.add_argument("--subjects", nargs="*", type=int, default=None)
    parser.add_argument("--folds", type=int, default=None)
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--debug", action="store_true", help="快速模式")


def apply_common_overrides(cfg: dict, args) -> tuple[list[int], int, list[int]]:
    """应用通用命令行覆盖，返回 (subjects, folds, seeds)。"""
    exp = cfg["experiment"]
    subjects = args.subjects or exp["subjects"]
    folds = args.folds or exp["n_folds"]
    seeds = args.seeds or exp["seeds"]
    if args.epochs:
        cfg["training"]["epochs"] = args.epochs
    if args.lr:
        cfg["training"]["lr"] = args.lr
    if args.debug:
        subjects = args.subjects or exp["debug_subjects"]
        folds = args.folds or exp["debug_folds"]
        seeds = args.seeds or exp["debug_seeds"]
        cfg["training"]["epochs"] = args.epochs or exp["debug_epochs"]
    return subjects, folds, seeds
