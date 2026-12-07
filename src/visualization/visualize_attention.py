"""端到端可视化脚本：训练（或加载）模型 → 提取注意力 → 脑地形图 + 通道筛选。

用法：
    # 快速演示：用被试 1 训练一个小模型（少 epoch）并出图
    python -m src.visualization.visualize_attention --subject 1 --epochs 20

    # 用已保存的检查点（train_subject_dep --save-checkpoint 产出的权重）
    python -m src.visualization.visualize_attention --subject 1 --checkpoint checkpoints/subject_dep_S1.pt

产出（results/figures/）：
    attention_topomap_S1.png           全局通道重要性脑地形图
    attention_topomap_S1_by_class.png  分情绪对比脑地形图
    channel_ranking_S1.json            通道重要性排序 + top-k 通道集合
"""
from __future__ import annotations

import argparse

import numpy as np

from ..training.dataset import load_subject, select_bands
from ..utils import (LABEL_NAMES_CN, PROJECT_ROOT, describe_device, get_device,
                     load_channels_config, load_config, resolve_path)
from .attention_weights import extract_attention_importance
from .brain_topomap import plot_topomap, plot_topomap_grid
from .channel_selection import print_ranking, save_selection


def main() -> None:
    parser = argparse.ArgumentParser(description="DCoT 注意力可视化")
    parser.add_argument("--config", default=None)
    parser.add_argument("--subject", type=int, default=1)
    parser.add_argument("--session", default="1",
                        help="使用的 session：1/2/3 或 all（合并全部）")
    parser.add_argument("--checkpoint", default=None, help="模型权重路径（不提供则现训练）")
    parser.add_argument("--epochs", type=int, default=30, help="现训练时的 epoch 数")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--tag", default=None, help="输出文件名标签（默认 S{subject}）")
    args = parser.parse_args()

    cfg = load_config(args.config)
    tag = args.tag or f"S{args.subject}"
    device = get_device()
    print(f"设备: {describe_device()}")

    # ---------- 1. 准备数据 ----------
    data = load_subject(args.subject, cfg["data"]["processed_dir"])
    session_all = str(args.session).lower() == "all"
    mask = (np.ones(len(data["y"]), dtype=bool) if session_all
            else data["session_id"] == int(args.session))
    X, y = select_bands(data["X"][mask], cfg["data"]["bands"]), data["y"][mask]
    print(f"被试 {args.subject} session {args.session}: {len(y)} 个样本")

    # ---------- 2. 获取模型 ----------
    if args.checkpoint:
        from .attention_weights import load_model_for_attention
        model, meta = load_model_for_attention(
            args.checkpoint, cfg, n_channels=X.shape[1], n_bands=X.shape[3], device=device)
        print(f"已加载检查点 {args.checkpoint}（meta: {meta}）")
    else:
        # 现场训练一个演示模型：80/20 划分训练，报告测试准确率后用于提取注意力
        import copy

        from ..models import build_model
        from ..training.trainer import load_checkpoint, train_one_run

        cfg_local = copy.deepcopy(cfg)
        cfg_local["training"]["epochs"] = args.epochs
        rng = np.random.default_rng(args.seed)
        idx = rng.permutation(len(y))
        n_tr = int(len(y) * 0.8)
        tr, te = idx[:n_tr], idx[n_tr:]
        ckpt_path = resolve_path(cfg["output"]["checkpoint_dir"]) / f"viz_{tag}.pt"
        metrics = train_one_run(cfg_local, X[tr], y[tr], X[te], y[te], seed=args.seed,
                                device=device, verbose=True, save_model_path=ckpt_path)
        print(f"演示模型测试准确率: {metrics['acc']*100:.2f}%（权重已存 {ckpt_path}）")
        model = build_model(cfg, n_channels=X.shape[1], n_bands=X.shape[3]).to(device)
        load_checkpoint(model, ckpt_path, device=device)
        model.eval()

    # ---------- 3. 提取注意力重要性 ----------
    result = extract_attention_importance(model, X, device, y=y)
    importance = result["importance"]
    channel_names = load_channels_config()["channels"][:X.shape[1]]
    print_ranking(importance, channel_names)

    # ---------- 4. 脑地形图 ----------
    fig_dir = resolve_path(cfg["output"]["figures_dir"])
    plot_topomap(importance, channel_names,
                 save_path=fig_dir / f"attention_topomap_{tag}.png",
                 title=f"DCoT 通道重要性（被试 {args.subject}，{result['n_samples']} 个样本平均）")
    if "importance_per_class" in result:
        plot_topomap_grid(
            {LABEL_NAMES_CN[c]: v for c, v in sorted(result["importance_per_class"].items())},
            channel_names,
            save_path=fig_dir / f"attention_topomap_{tag}_by_class.png")

    # ---------- 5. 通道筛选结果 ----------
    selection = save_selection(
        resolve_path(cfg["output"]["results_dir"]) / f"channel_ranking_{tag}.json",
        channel_names, importance, ks=[4, 6, 7, 8])
    for k, names in selection["top_k_names"].items():
        print(f"  top-{k}: {names}")

    # 保存重要性原始数值（供实验复用）
    np.save(resolve_path(cfg["output"]["results_dir"]) / f"attention_importance_{tag}.npy",
            importance)
    print(f"\n全部产物已保存到 {PROJECT_ROOT / 'results'}")


if __name__ == "__main__":
    main()
