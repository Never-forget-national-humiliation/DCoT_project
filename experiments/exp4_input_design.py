"""实验 4：输入设计对比（序列切分 vs 方块 patch 切分）。

对比三种把 (T=10, C=5) 特征图变成 token 序列的方式：
    1. sequence —— DW-CONV 沿时间轴滑动卷积（论文方案）：
       卷积窗在时间上重叠，频带信息被卷积核自然融合，时间连续性保留；
    2. patch —— ViT 式方块 patch 硬切分（如 5×5 → 每通道 2 个 token）：
       边界处硬切分，跨边界的时间连续性被破坏；
    3. flatten —— 整个 (10×5) 展平成一个 token（无卷积的极端对照）。

验证论文观点：序列式卷积切分优于方块 patch 切分。

用法：
    python experiments/exp4_input_design.py --debug
    python experiments/exp4_input_design.py --patch-sizes 5x5 2x5
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from common import (apply_common_overrides, make_dcot_train_fn, run_protocol,
                    save_experiment_result, standard_args)

from src.utils import describe_device, get_device, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="实验4：输入设计对比")
    standard_args(parser)
    parser.add_argument("--patch-sizes", nargs="*", default=["5x5"],
                        help="patch 尺寸列表，格式 时间x频率，如 5x5 2x5")
    args = parser.parse_args()

    cfg = load_config(args.config)
    subjects, folds, seeds = apply_common_overrides(cfg, args)
    device = get_device()
    print(f"设备: {describe_device()} | 被试 {subjects} | {folds} 折 × {len(seeds)} 种子")

    conditions = [("序列切分(DW-CONV)", "sequence", None),
                  ("展平(整图1个token)", "flatten", None)]
    for ps in args.patch_sizes:
        pt, pc = (int(v) for v in ps.lower().split("x"))
        conditions.append((f"方块patch {pt}×{pc}", "patch", (pt, pc)))

    rows = []
    t0 = time.time()
    for name, mode, patch_size in conditions:
        print(f"\n[{name}]")
        cfg_local = cfg
        if patch_size is not None:
            cfg_local = {**cfg, "model": {**cfg["model"], "patch_size": list(patch_size)}}
        train_fn = make_dcot_train_fn(cfg_local, device, input_mode=mode)
        _, summary = run_protocol(cfg_local, subjects, folds, seeds, train_fn)
        rows.append({"experiment": "exp4_input_design", "condition": name,
                     "input_mode": mode,
                     "patch_size": f"{patch_size[0]}x{patch_size[1]}" if patch_size else "",
                     "acc_mean": summary["acc"], "acc_std": summary["acc_std"],
                     "f1_macro": summary["f1_macro"], "n_runs": summary["n_runs"]})
        print(f"  {name:<22} ACC = {summary['acc']*100:.2f} ± {summary['acc_std']*100:.2f}%")

    save_experiment_result(cfg, "exp4_input_design", rows)
    print(f"\n总用时 {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
