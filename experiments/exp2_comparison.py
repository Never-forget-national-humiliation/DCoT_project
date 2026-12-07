"""实验 2：DCoT 与基线模型对比。

对比模型：
    - DCoT（本文模型：DW-CONV + Transformer）
    - SVM（传统方法：特征展平 + RBF 核支持向量机）
    - DGCNN（图神经网络基线：切比雪夫图卷积 + 动态图边卷积，Song et al. 2018）

三类模型使用**完全相同的数据划分协议**（12 trial 训练 / 3 trial 测试，10 折 × 10 种子），
保证对比公平。

用法：
    python experiments/exp2_comparison.py --debug      # 快速验证
    python experiments/exp2_comparison.py              # 完整实验
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from common import (apply_common_overrides, load_subject_session,
                    make_dcot_train_fn, run_protocol, save_experiment_result,
                    standard_args)

from src.utils import (describe_device, get_device, load_channels_config,
                       load_config, set_seed)


def make_dgcnn_train_fn(cfg: dict, device, channel_names: list[str]):
    """构造 DGCNN 训练函数。"""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    from src.models.baselines import DGCNN, build_distance_adjacency
    from src.training.dataset import SEEDDataset, apply_normalizer, fit_normalizer
    from src.training.metrics import compute_metrics

    adj = build_distance_adjacency(channel_names)

    def train_fn(X_tr, y_tr, X_te, y_te, seed):
        set_seed(seed)
        tcfg = cfg["training"]
        if tcfg.get("normalize", True):
            stats = fit_normalizer(X_tr, mode="global")
            X_tr_n, X_te_n = apply_normalizer(X_tr, stats), apply_normalizer(X_te, stats)
        else:
            X_tr_n, X_te_n = X_tr, X_te
        n_features = X_tr.shape[2] * X_tr.shape[3]
        model = DGCNN(adj, n_features=n_features,
                      n_classes=cfg["model"]["n_classes"],
                      dropout=min(cfg["model"]["dropout"], 0.3)).to(device)
        tr_loader = DataLoader(SEEDDataset(X_tr_n.reshape(len(X_tr), X_tr.shape[1], -1), y_tr),
                               batch_size=tcfg["batch_size"], shuffle=True)
        te_loader = DataLoader(SEEDDataset(X_te_n.reshape(len(X_te), X_te.shape[1], -1), y_te),
                               batch_size=tcfg["batch_size"], shuffle=False)
        opt = torch.optim.Adam(model.parameters(), lr=float(tcfg["lr"]))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(tcfg["epochs"]))
        crit = nn.CrossEntropyLoss()
        for _ in range(int(tcfg["epochs"])):
            model.train()
            for xb, yb in tr_loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                crit(model(xb), yb).backward()
                opt.step()
            sched.step()
        model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for xb, yb in te_loader:
                preds.append(model(xb.to(device)).argmax(1).cpu().numpy())
                trues.append(yb.numpy())
        m = compute_metrics(np.concatenate(trues), np.concatenate(preds))
        m["seed"] = seed
        return m
    return train_fn


def make_svm_train_fn(device):
    """构造 SVM 训练函数（无需迭代训练，直接 fit）。"""
    from src.models.baselines import SVMClassifier
    from src.training.metrics import compute_metrics

    def train_fn(X_tr, y_tr, X_te, y_te, seed):
        clf = SVMClassifier().fit(X_tr, y_tr)
        pred = clf.predict(X_te)
        m = compute_metrics(y_te, pred)
        m["seed"] = seed
        return m
    return train_fn


def main() -> None:
    parser = argparse.ArgumentParser(description="实验2：DCoT vs SVM vs DGCNN")
    standard_args(parser)
    args = parser.parse_args()

    cfg = load_config(args.config)
    subjects, folds, seeds = apply_common_overrides(cfg, args)
    device = get_device()
    channel_names = load_channels_config()["channels"]
    print(f"设备: {describe_device()} | 被试 {subjects} | {folds} 折 × {len(seeds)} 种子")

    rows = []
    t0 = time.time()
    models = [
        ("DCoT", make_dcot_train_fn(cfg, device)),
        ("SVM", make_svm_train_fn(device)),
        ("DGCNN", make_dgcnn_train_fn(cfg, device, channel_names)),
    ]
    for name, train_fn in models:
        print(f"\n[{name}]")
        _, summary = run_protocol(cfg, subjects, folds, seeds, train_fn)
        rows.append({"experiment": "exp2_comparison", "model": name,
                     "acc_mean": summary["acc"], "acc_std": summary["acc_std"],
                     "f1_macro": summary["f1_macro"], "f1_macro_std": summary["f1_macro_std"],
                     "n_runs": summary["n_runs"]})
        print(f"  {name:<6} ACC = {summary['acc']*100:.2f} ± {summary['acc_std']*100:.2f}%  "
              f"F1 = {summary['f1_macro']:.4f}")

    save_experiment_result(cfg, "exp2_comparison", rows)
    print(f"\n总用时 {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
