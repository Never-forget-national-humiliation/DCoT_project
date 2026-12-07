"""被试间实验：LOSO（Leave-One-Subject-Out，留一被试交叉验证）。

论文协议：
    每次留出 1 个被试作为测试集，其余 14 个被试的全部数据训练；
    15 折 × 10 个随机种子，取平均准确率与标准差。

用法：
    python -m src.training.train_subject_ind                # 完整实验
    python -m src.training.train_subject_ind --debug        # 快速验证管线
    python -m src.training.train_subject_ind --subjects 1 2 --seeds 1 2
    python -m src.training.train_subject_ind --subsample 400  # 每被试最多取 400 个训练样本（提速）
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from ..utils import describe_device, get_device, load_config, resolve_path
from .dataset import load_subject, select_bands
from .metrics import (append_result_csv, format_summary, save_confusion_matrix,
                      summarize_runs)
from .trainer import train_one_run


def subsample_by_class(X: np.ndarray, y: np.ndarray, cap_per_class: int,
                       rng: np.random.Generator) -> np.ndarray:
    """按类别均匀抽样，返回保留样本的索引（控制训练集规模以提速）。"""
    keep = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        if len(idx) > cap_per_class:
            idx = rng.choice(idx, size=cap_per_class, replace=False)
        keep.append(idx)
    return np.sort(np.concatenate(keep))


def main() -> None:
    parser = argparse.ArgumentParser(description="DCoT 被试间 LOSO 实验")
    parser.add_argument("--config", default=None)
    parser.add_argument("--subjects", nargs="*", type=int, default=None,
                        help="作为测试集的被试列表（LOSO 的折）")
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--subsample", type=int, default=None,
                        help="每个训练被试每类最多保留的样本数（None = 全用）")
    parser.add_argument("--tag", default="subject_ind", help="结果文件名标签")
    parser.add_argument("--resume", action="store_true",
                        help="断点续跑：跳过 per_fold.csv 里已完成的折（云端防抢占）")
    parser.add_argument("--save-checkpoint", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    exp = cfg["experiment"]
    subjects = args.subjects if args.subjects else exp["subjects"]
    seeds = args.seeds if args.seeds else exp["seeds"]
    if args.epochs:
        cfg["training"]["epochs"] = args.epochs
    if args.debug:
        subjects = exp["debug_subjects"]
        seeds = exp["debug_seeds"]
        cfg["training"]["epochs"] = exp["debug_epochs"]
        args.subsample = args.subsample or 200

    device = get_device()
    print(f"设备: {describe_device()} | LOSO 折数: {len(subjects)} | 种子数: {len(seeds)} "
          f"| epochs={cfg['training']['epochs']}")

    # ---------- 预加载全部被试数据（只加载一次，避免每折重复读盘） ----------
    all_data = {}
    for sid in exp["subjects"]:
        d = load_subject(sid, cfg["data"]["processed_dir"])
        X = select_bands(d["X"], cfg["data"]["bands"])
        all_data[sid] = (X, d["y"])
    print(f"已加载 {len(all_data)} 个被试的数据")

    results_dir = resolve_path(cfg["output"]["results_dir"])
    per_fold_csv = results_dir / f"{args.tag}_per_fold.csv"

    # ---------- 断点续跑：读取已完成的折（云端实例被抢占后可接着跑） ----------
    done_folds: set[int] = set()
    if args.resume and per_fold_csv.exists():
        import pandas as pd
        done_folds = set(pd.read_csv(per_fold_csv)["test_subject"].astype(int).tolist())
        print(f"[断点续跑] 已完成留出被试 {sorted(done_folds)}，将跳过")

    all_runs: list[dict] = []
    per_subject_acc: list[float] = []
    t0 = time.time()

    for test_sid in subjects:
        if test_sid in done_folds:
            continue
        t1 = time.time()
        # 训练集 = 其余被试的全部数据
        X_tr = np.concatenate([all_data[s][0] for s in all_data if s != test_sid])
        y_tr = np.concatenate([all_data[s][1] for s in all_data if s != test_sid])
        if args.subsample:
            # 每个训练被试每类均匀抽样，保证被试与类别都均衡（提速用）
            xs_list, ys_list = [], []
            for s, (Xs, ys) in all_data.items():
                if s == test_sid:
                    continue
                rng = np.random.default_rng(2000 + s)
                k = subsample_by_class(Xs, ys, args.subsample, rng)
                xs_list.append(Xs[k])
                ys_list.append(ys[k])
            X_tr = np.concatenate(xs_list)
            y_tr = np.concatenate(ys_list)
        X_te, y_te = all_data[test_sid]

        sid_runs = []
        for si, seed in enumerate(seeds):
            ckpt = (resolve_path(cfg["output"]["checkpoint_dir"]) / f"loso_S{test_sid}.pt"
                    if (args.save_checkpoint and si == len(seeds) - 1) else None)
            metrics = train_one_run(cfg, X_tr, y_tr, X_te, y_te, seed=seed,
                                    device=device, verbose=args.verbose,
                                    save_model_path=ckpt)
            sid_runs.append(metrics)
            all_runs.append(metrics)
        s = summarize_runs(sid_runs)
        per_subject_acc.append(s["acc"])
        print(f"[留出被试 {test_sid}] {format_summary(s)}  "
              f"训练样本 {len(y_tr)} 用时 {time.time()-t1:.1f}s")
        # 每折跑完立即落盘（防实例被抢占丢失进度）
        append_result_csv(
            {"test_subject": test_sid, "acc_mean": s["acc"], "acc_std": s["acc_std"],
             "f1_macro": s["f1_macro"], "n_runs": s["n_runs"],
             "n_seeds": len(seeds), "subsample": args.subsample or 0,
             "epochs": cfg["training"]["epochs"]},
            per_fold_csv)

    # ---------- 汇总 ----------
    import pandas as pd
    df = pd.read_csv(per_fold_csv)
    print("=" * 70)
    print(f"被试间 LOSO：ACC = {df['acc_mean'].mean()*100:.2f} ± "
          f"{df['acc_mean'].std()*100:.2f}%（按被试统计，n={len(df)} 人）")
    if all_runs:
        overall = summarize_runs(all_runs)
        print(f"（本次运行统计）ACC = {overall['acc']*100:.2f} ± {overall['acc_std']*100:.2f}% "
              f"| F1(macro) = {overall['f1_macro']:.4f}")
        save_confusion_matrix(
            overall["confusion_sum"],
            resolve_path(cfg["output"]["figures_dir"]) / f"{args.tag}_confusion.png",
            title=f"DCoT 被试间 LOSO 混淆矩阵（{len(subjects)}折×{len(seeds)}种子累计）")
    print(f"总用时 {time.time()-t0:.1f}s")
    print(f"结果已保存到 {per_fold_csv}")


if __name__ == "__main__":
    main()
