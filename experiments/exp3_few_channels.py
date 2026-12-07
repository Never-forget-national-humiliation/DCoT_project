"""实验 3：关键通道筛选实验（4/6/7/8 个通道重新训练）。

流程：
    1. 用全通道模型提取注意力重要性（每个被试训练一个模型，
       对所有被试的重要性取平均，得到全局通道排序）；
    2. 取 top-k 通道（k = 4/6/7/8），只用这些通道重新训练 DCoT；
    3. 与全 62 通道的结果对比，验证"少数关键通道即可保持性能"。

论文未给出具体通道组合，本实现按注意力权重自动选取。
若已有 visualize_attention 产出的 channel_ranking_*.json，可用 --ranking 直接复用。

用法：
    python experiments/exp3_few_channels.py --debug
    python experiments/exp3_few_channels.py --ks 4 6 7 8 12
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from common import (apply_common_overrides, load_subject_session,
                    make_dcot_train_fn, run_protocol, save_experiment_result,
                    standard_args)

from src.utils import (describe_device, get_device, load_channels_config,
                       load_config, resolve_path)

DEFAULT_KS = [4, 6, 7, 8]


def compute_global_importance(cfg: dict, subjects: list[int], device,
                              session: int = 1) -> np.ndarray:
    """训练每被试一个模型并提取注意力重要性，取平均得到全局通道排序依据。"""
    from src.models import build_model
    from src.training.trainer import train_one_run
    from src.visualization.attention_weights import extract_attention_importance

    from src.training.trainer import load_checkpoint

    imps = []
    for sid in subjects:
        X, y, _ = load_subject_session(cfg, sid, session)
        rng = np.random.default_rng(sid)
        idx = rng.permutation(len(y))
        n_tr = int(len(y) * 0.8)
        tr, te = idx[:n_tr], idx[n_tr:]
        # 训练一个全通道模型并保存，随后加载它提取注意力重要性
        ckpt = resolve_path(cfg["output"]["checkpoint_dir"]) / f"_exp3_tmp_S{sid}.pt"
        metrics = train_one_run(cfg, X[tr], y[tr], X[te], y[te], seed=1, device=device,
                                save_model_path=ckpt)
        model = build_model(cfg, n_channels=X.shape[1]).to(device)
        load_checkpoint(model, ckpt, device=device)
        model.eval()
        res = extract_attention_importance(model, X, device)
        imps.append(res["importance"])
        print(f"  被试 {sid} 重要性提取完成（临时模型 ACC={metrics['acc']*100:.1f}%）")
    return np.mean(imps, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="实验3：关键通道筛选")
    standard_args(parser)
    parser.add_argument("--ks", nargs="*", type=int, default=DEFAULT_KS)
    parser.add_argument("--ranking", default=None,
                        help="已有的通道排序 JSON（不提供则现场训练模型提取）")
    args = parser.parse_args()

    cfg = load_config(args.config)
    subjects, folds, seeds = apply_common_overrides(cfg, args)
    device = get_device()
    channel_names = load_channels_config()["channels"]
    print(f"设备: {describe_device()} | 被试 {subjects} | {folds} 折 × {len(seeds)} 种子")

    # ---------- 1. 得到通道重要性排序 ----------
    if args.ranking:
        import json
        data = json.loads(resolve_path(args.ranking).read_text(encoding="utf-8"))
        importance = np.array([c["importance"] for c in data["ranked_channels"]])
        print(f"已从 {args.ranking} 加载通道排序")
    else:
        print("训练模型提取通道重要性……")
        importance = compute_global_importance(cfg, subjects, device)
    ranking = np.argsort(-importance)          # 重要性降序的通道索引
    print("重要性前 10 通道:", [channel_names[i] for i in ranking[:10]])

    rows = []
    t0 = time.time()

    # ---------- 2. 全通道基线 ----------
    print("\n[基线] 全 62 通道")
    train_fn = make_dcot_train_fn(cfg, device)
    _, summary = run_protocol(cfg, subjects, folds, seeds, train_fn)
    rows.append({"experiment": "exp3_few_channels", "condition": "全62通道",
                 "k": 62, "channels": "", "acc_mean": summary["acc"],
                 "acc_std": summary["acc_std"], "f1_macro": summary["f1_macro"],
                 "n_runs": summary["n_runs"]})
    print(f"  全62通道 ACC = {summary['acc']*100:.2f} ± {summary['acc_std']*100:.2f}%")

    # ---------- 3. 各 top-k 通道重训 ----------
    for k in args.ks:
        ch_idx = sorted(int(i) for i in ranking[:k])
        ch_names = [channel_names[i] for i in ch_idx]
        print(f"\n[top-{k}] 通道: {ch_names}")
        train_fn = make_dcot_train_fn(cfg, device, n_channels=k)
        _, summary = run_protocol(cfg, subjects, folds, seeds, train_fn,
                                  channel_indices=ch_idx)
        rows.append({"experiment": "exp3_few_channels", "condition": f"top{k}通道",
                     "k": k, "channels": "|".join(ch_names),
                     "acc_mean": summary["acc"], "acc_std": summary["acc_std"],
                     "f1_macro": summary["f1_macro"], "n_runs": summary["n_runs"]})
        print(f"  top-{k} ACC = {summary['acc']*100:.2f} ± {summary['acc_std']*100:.2f}%")

    save_experiment_result(cfg, "exp3_few_channels", rows)
    print(f"\n总用时 {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
