"""超参数随机搜索：在小规模被试子集上快速评估，找出高准确率配置。

用途：目标准确率 85% 时，用手工试错效率低；本脚本在云端 GPU 上批量评估
数十个配置（每个配置只在 3~4 个被试 × 2 折 × 2 种子上评估），
按准确率排序输出，并把最优配置写成 yaml 供后续完整实验使用。

用法：
    # 随机搜索 30 个配置（云端推荐）
    python experiments/sweep_hyperparams.py --n-trials 30

    # 指定搜索空间（命令行覆盖）
    python experiments/sweep_hyperparams.py --n-trials 20 --lr-choices 0.0003 0.001 0.003

    # 在最优配置上直接跑完整协议（搜索结束后打印命令）

输出：
    results/sweep_results.csv     所有配置的评估结果（按 acc 排序）
    configs/dcot_best.yaml        最优配置（可直接用于完整实验）
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import time

import numpy as np
import yaml

from common import load_subject_session, split_trials

from src.training.trainer import train_one_run
from src.utils import get_device, load_config, resolve_path


def build_search_space(cfg: dict, args) -> dict:
    """构造随机搜索空间（可用命令行覆盖各维度候选值）。"""
    space = {
        "lr": args.lr_choices or [3e-4, 1e-3, 3e-3],
        "d_model": args.d_model_choices or [32, 64, 128],
        "n_layers": args.layers_choices or [2, 3, 5],
        "dropout": args.dropout_choices or [0.0, 0.1, 0.3],
        "norm_mode": args.norm_choices or ["global", "per_feature"],
        "batch_size": args.batch_choices or [32, 64],
        "ffn_hidden": args.ffn_choices or [256, 1024],
    }
    return space


def sample_configs(space: dict, n_trials: int, seed: int = 0) -> list[dict]:
    """随机采样 n_trials 个配置（含默认配置作为对照）。"""
    rng = np.random.default_rng(seed)
    keys = list(space.keys())
    seen, configs = set(), []
    # 第一条固定为默认配置（论文结构），便于对照
    default = {"lr": 1e-3, "d_model": 64, "n_layers": 5, "dropout": 0.1,
               "norm_mode": "global", "batch_size": 32, "ffn_hidden": 1024}
    configs.append(default)
    seen.add(json.dumps(default, sort_keys=True))
    while len(configs) < n_trials:
        c = {k: space[k][rng.integers(len(space[k]))] for k in keys}
        key = json.dumps(c, sort_keys=True)
        if key not in seen:
            seen.add(key)
            configs.append(c)
    return configs


def apply_overrides(cfg: dict, overrides: dict) -> dict:
    """把采样到的超参写入配置副本。"""
    out = copy.deepcopy(cfg)
    out["training"]["lr"] = float(overrides["lr"])
    out["training"]["norm_mode"] = overrides["norm_mode"]
    out["training"]["batch_size"] = int(overrides["batch_size"])
    out["model"]["d_model"] = int(overrides["d_model"])
    out["model"]["n_layers"] = int(overrides["n_layers"])
    out["model"]["ffn_hidden"] = int(overrides["ffn_hidden"])
    out["model"]["dropout"] = float(overrides["dropout"])
    return out


def evaluate_config(cfg: dict, subjects: list[int], folds: int, seeds: list[int],
                    session: int, device, epochs: int) -> dict:
    """在小子集上评估一个配置，返回汇总指标。"""
    accs, t0 = [], time.time()
    for sid in subjects:
        X, y, unit = load_subject_session(cfg, sid, session)
        trial_labels = {int(t): int(y[unit == t][0]) for t in np.unique(unit)}
        for fold in range(folds):
            rng = np.random.default_rng(1000 * sid + fold)
            tr_t, te_t = split_trials(trial_labels, int(cfg["experiment"]["n_test_trials"]), rng)
            tr, te = np.isin(unit, tr_t), np.isin(unit, te_t)
            for seed in seeds:
                m = train_one_run(cfg, X[tr], y[tr], X[te], y[te], seed=seed,
                                  device=device)
                accs.append(m["acc"])
    return {"acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)),
            "n_runs": len(accs), "seconds": time.time() - t0}


def main() -> None:
    parser = argparse.ArgumentParser(description="DCoT 超参数随机搜索")
    parser.add_argument("--config", default=None)
    parser.add_argument("--n-trials", type=int, default=30)
    parser.add_argument("--subjects", nargs="*", type=int, default=[1, 2, 3, 4],
                        help="评估用的被试子集（建议 3~5 人）")
    parser.add_argument("--folds", type=int, default=2)
    parser.add_argument("--seeds", nargs="*", type=int, default=[1, 2])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--session", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0, help="搜索采样随机种子")
    parser.add_argument("--out-yaml", default="configs/dcot_best.yaml")
    # 搜索空间覆盖
    parser.add_argument("--lr-choices", nargs="*", type=float, default=None)
    parser.add_argument("--d-model-choices", nargs="*", type=int, default=None)
    parser.add_argument("--layers-choices", nargs="*", type=int, default=None)
    parser.add_argument("--dropout-choices", nargs="*", type=float, default=None)
    parser.add_argument("--norm-choices", nargs="*", default=None)
    parser.add_argument("--batch-choices", nargs="*", type=int, default=None)
    parser.add_argument("--ffn-choices", nargs="*", type=int, default=None)
    args = parser.parse_args()

    cfg_base = load_config(args.config)
    cfg_base["training"]["epochs"] = args.epochs
    device = get_device()
    space = build_search_space(cfg_base, args)
    configs = sample_configs(space, args.n_trials, args.seed)

    print(f"设备: {device} | 搜索空间: {json.dumps(space, ensure_ascii=False)}")
    print(f"共 {len(configs)} 个配置，每个在 {len(args.subjects)} 被试 × {args.folds} 折 "
          f"× {len(args.seeds)} 种子上评估（{args.epochs} 轮）\n")

    results = []
    for i, overrides in enumerate(configs, 1):
        cfg = apply_overrides(cfg_base, overrides)
        print(f"[{i}/{len(configs)}] {overrides}", flush=True)
        r = evaluate_config(cfg, args.subjects, args.folds, args.seeds,
                            args.session, device, args.epochs)
        r.update(overrides)
        results.append(r)
        print(f"    → ACC = {r['acc_mean']*100:.2f} ± {r['acc_std']*100:.2f}%  "
              f"({r['seconds']:.0f}s)", flush=True)

    # ---------- 排序输出 ----------
    results.sort(key=lambda r: -r["acc_mean"])
    import pandas as pd
    df = pd.DataFrame(results)
    out_csv = resolve_path(cfg_base["output"]["results_dir"]) / "sweep_results.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print("\n========== 前 5 名配置 ==========")
    cols = ["acc_mean", "acc_std", "lr", "d_model", "n_layers", "ffn_hidden",
            "dropout", "norm_mode", "batch_size"]
    print(df[cols].head(5).to_string(index=False))

    # ---------- 保存最优配置 ----------
    best = results[0]
    cfg_best = apply_overrides(cfg_base, best)
    out_path = resolve_path(args.out_yaml)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg_best, f, allow_unicode=True, sort_keys=False)
    print(f"\n最优配置已写入 {out_path}（子集 ACC = {best['acc_mean']*100:.2f}%）")
    print(f"结果表: {out_csv}")
    print(f"\n用最优配置跑完整实验：\n"
          f"  python -m src.training.train_subject_dep --config {args.out_yaml} --resume")


if __name__ == "__main__":
    main()
