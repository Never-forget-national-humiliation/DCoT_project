"""被试内实验：每个被试单独训练与测试。

论文协议：
    每个被试 15 个 trial（3 情绪 × 5）→ 每折随机选 12 个 trial 训练、
    3 个测试（每种情绪各留 1 个测试 trial，保证类别均衡）；
    10 折 × 10 个随机种子，取平均准确率；
    15 个被试的准确率再取平均作为最终结果。

用法：
    python -m src.training.train_subject_dep                # 完整实验
    python -m src.training.train_subject_dep --debug        # 快速验证管线
    python -m src.training.train_subject_dep --subjects 1 2 --seeds 1 2 --folds 2
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from ..utils import describe_device, get_device, load_config, resolve_path
from .dataset import load_subject, select_bands
from .metrics import (append_result_csv, format_summary, save_confusion_matrix,
                      summarize_runs)
from .trainer import train_ensemble_run, train_one_run


def split_trials(trial_labels: dict[int, int], n_test: int,
                 rng: np.random.Generator) -> tuple[list[int], list[int]]:
    """按情绪分层把 trial 划分成训练/测试集。

    参数:
        trial_labels: {trial_id: 情绪标签}
        n_test:       测试 trial 数（论文为 3，即每类 1 个）
    返回:
        (train_trials, test_trials)
    """
    classes = sorted(set(trial_labels.values()))
    n_per = n_test // len(classes)
    extra = n_test % len(classes)
    test_trials: list[int] = []
    for i, c in enumerate(classes):
        pool = [t for t, lab in trial_labels.items() if lab == c]
        take = min(n_per + (1 if i < extra else 0), len(pool))
        chosen = rng.choice(pool, size=take, replace=False)
        test_trials.extend(int(t) for t in chosen)
    train_trials = [t for t in trial_labels if t not in set(test_trials)]
    rng.shuffle(train_trials)
    return train_trials, sorted(test_trials)


def run_subject(cfg: dict, sid: int, folds: int, seeds: list[int], session: int,
                device, save_ckpt_path=None, verbose: bool = False,
                ensemble: bool = False) -> list[dict]:
    """对一个被试跑 folds × seeds 次训练，返回每次运行的指标列表。

    session: 1/2/3 表示只用该 session 的 15 个 trial（论文 12/3 划分）；
             0 表示合并全部 session（45 个 trial，按同样比例 36/9 划分，数据更多更稳定）。
    ensemble: True 时每个 fold 训练 len(seeds) 个模型并做概率平均集成
              （每折只产出一条指标，而不是每种子一条）。
    """
    data = load_subject(sid, cfg["data"]["processed_dir"])
    if session == 0:
        mask = np.ones(len(data["y"]), dtype=bool)
        # 合并 session 时按比例扩大测试 trial 数（3 session × 3 = 9）
        n_sessions = len(np.unique(data["session_id"]))
        n_test = int(cfg["experiment"]["n_test_trials"]) * n_sessions
    else:
        mask = data["session_id"] == session
        n_test = int(cfg["experiment"]["n_test_trials"])
    if mask.sum() == 0:
        raise ValueError(f"被试 {sid} 没有 session {session} 的数据（检查预处理配置）")
    X, y = data["X"][mask], data["y"][mask]
    X = select_bands(X, cfg["data"]["bands"])          # 频带选择（默认全频带）

    # trial 单元 = (session_id, trial_id) 组合，避免跨 session 的 trial_id 重复
    unit = (data["session_id"][mask].astype(np.int64) * 100
            + data["trial_id"][mask].astype(np.int64))
    # 每个 trial 单元的标签（一个 trial 内所有样本同标签）
    trial_labels = {int(t): int(y[unit == t][0]) for t in np.unique(unit)}

    runs: list[dict] = []
    for fold in range(folds):
        # 固定 fold 的随机源：同一 fold 在不同种子下用同一划分（标准 10 折做法）
        rng = np.random.default_rng(1000 * sid + fold)
        train_trials, test_trials = split_trials(trial_labels, n_test, rng)
        tr = np.isin(unit, train_trials)
        te = np.isin(unit, test_trials)
        if ensemble:
            # 多种子集成：概率平均（每折产出一条指标）
            metrics = train_ensemble_run(cfg, X[tr], y[tr], X[te], y[te], seeds=seeds,
                                         device=device, verbose=verbose)
            metrics["subject"] = sid
            metrics["fold"] = fold
            runs.append(metrics)
        else:
            for si, seed in enumerate(seeds):
                # 最后一折最后一个种子时顺带保存权重（供注意力可视化使用）
                ckpt = save_ckpt_path if (save_ckpt_path and fold == folds - 1
                                          and si == len(seeds) - 1) else None
                metrics = train_one_run(cfg, X[tr], y[tr], X[te], y[te], seed=seed,
                                        device=device, verbose=verbose,
                                        save_model_path=ckpt)
                runs.append(metrics)
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description="DCoT 被试内实验")
    parser.add_argument("--config", default=None)
    parser.add_argument("--subjects", nargs="*", type=int, default=None)
    parser.add_argument("--folds", type=int, default=None)
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--session", default="1",
                        help="被试内实验使用的 session：1/2/3 表示单个 session（12/3 划分），"
                             "all 表示合并全部 session（36/9 划分，数据更多更稳定）")
    parser.add_argument("--tag", default="subject_dep", help="结果文件名标签")
    parser.add_argument("--ensemble", action="store_true",
                        help="多种子集成：每折训练 len(seeds) 个模型做预测概率平均")
    parser.add_argument("--resume", action="store_true",
                        help="断点续跑：跳过 per_subject.csv 里已完成的被试（云端防抢占）")
    parser.add_argument("--save-checkpoint", action="store_true",
                        help="为每个被试保存最后一个模型的权重（供可视化使用）")
    parser.add_argument("--debug", action="store_true", help="快速模式（小规模验证管线）")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    exp = cfg["experiment"]
    subjects = args.subjects if args.subjects else exp["subjects"]
    folds = args.folds if args.folds else exp["n_folds"]
    seeds = args.seeds if args.seeds else exp["seeds"]
    if args.epochs:
        cfg["training"]["epochs"] = args.epochs
    if args.debug:
        subjects = exp["debug_subjects"]
        folds = exp["debug_folds"]
        seeds = exp["debug_seeds"]
        cfg["training"]["epochs"] = exp["debug_epochs"]

    session = 0 if str(args.session).lower() == "all" else int(args.session)
    device = get_device()
    mode_desc = f"{len(seeds)} 模型集成" if args.ensemble else f"{len(seeds)} 个种子"
    print(f"设备: {describe_device()} | 被试: {subjects} | {folds} 折 × {mode_desc} "
          f"| session={args.session} | epochs={cfg['training']['epochs']}")

    results_dir = resolve_path(cfg["output"]["results_dir"])
    per_subject_csv = results_dir / f"{args.tag}_per_subject.csv"

    # ---------- 断点续跑：读取已完成被试（云端实例被抢占后可接着跑） ----------
    done_subjects: set[int] = set()
    if args.resume and per_subject_csv.exists():
        import pandas as pd
        done_subjects = set(pd.read_csv(per_subject_csv)["subject"].astype(int).tolist())
        print(f"[断点续跑] 已完成被试 {sorted(done_subjects)}，将跳过")

    all_runs: list[dict] = []
    t0 = time.time()
    for sid in subjects:
        if sid in done_subjects:
            continue
        t1 = time.time()
        ckpt_path = (resolve_path(cfg["output"]["checkpoint_dir"]) /
                     f"subject_dep_S{sid}.pt") if args.save_checkpoint else None
        runs = run_subject(cfg, sid, folds, seeds, session, device,
                           save_ckpt_path=ckpt_path, ensemble=args.ensemble)
        all_runs.extend(runs)
        s = summarize_runs(runs)
        print(f"[被试 {sid}] {format_summary(s)}  用时 {time.time()-t1:.1f}s")
        # 每个被试跑完立即落盘（防实例被抢占丢失进度）
        append_result_csv(
            {"subject": sid, "acc_mean": s["acc"], "acc_std": s["acc_std"],
             "f1_macro": s["f1_macro"], "n_runs": s["n_runs"],
             "session": args.session, "folds": folds, "n_seeds": len(seeds),
             "ensemble": int(args.ensemble), "epochs": cfg["training"]["epochs"]},
            per_subject_csv)

    # ---------- 汇总：按被试平均（论文口径） ----------
    import pandas as pd
    df = pd.read_csv(per_subject_csv)
    print("=" * 70)
    print(f"被试内总体（按被试平均，n={len(df)} 人）: "
          f"ACC = {df['acc_mean'].mean()*100:.2f} ± {df['acc_mean'].std()*100:.2f}%")
    if all_runs:
        overall = summarize_runs(all_runs)
        print(format_summary(overall, "本次运行统计"))
        print(f"各类别召回率: 消极 {overall['per_class_recall_mean'][0]:.3f} / "
              f"中性 {overall['per_class_recall_mean'][1]:.3f} / "
              f"积极 {overall['per_class_recall_mean'][2]:.3f}")
        save_confusion_matrix(
            overall["confusion_sum"],
            resolve_path(cfg["output"]["figures_dir"]) / f"{args.tag}_confusion.png",
            title=f"DCoT 被试内混淆矩阵（{folds}折×{len(seeds)}种子累计）")
    print(f"总用时 {time.time()-t0:.1f}s")
    print(f"结果已保存到 {per_subject_csv}")


if __name__ == "__main__":
    main()
