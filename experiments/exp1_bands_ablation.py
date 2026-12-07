"""实验 1：频带消融 + DW-CONV 消融。

Part A —— 频带消融：
    delta / theta / alpha / beta / gamma 每个单频带单独训练，
    与全频带（5 个频带）对比，验证各频带对情绪识别的贡献。
    （论文发现：单频带性能接近全频带 → 频带间冗余；beta/gamma 通常较优）

Part B —— DW-CONV 有无对比：
    sequence（DW-CONV 沿时间卷积）vs flatten（直接线性投影），
    验证深度卷积分词的必要性。

用法：
    python experiments/exp1_bands_ablation.py --debug          # 快速验证
    python experiments/exp1_bands_ablation.py                  # 完整实验
    python experiments/exp1_bands_ablation.py --part b         # 只跑 DW-CONV 消融
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from common import (apply_common_overrides, make_dcot_train_fn, run_protocol,
                    save_experiment_result, standard_args)

from src.utils import describe_device, get_device, load_config

BAND_NAMES = ["delta", "theta", "alpha", "beta", "gamma"]


def main() -> None:
    parser = argparse.ArgumentParser(description="实验1：频带与 DW-CONV 消融")
    standard_args(parser)
    parser.add_argument("--part", choices=["a", "b", "both"], default="both")
    args = parser.parse_args()

    cfg = load_config(args.config)
    subjects, folds, seeds = apply_common_overrides(cfg, args)
    device = get_device()
    cfg["experiment"]["subjects"] = subjects

    print(f"设备: {describe_device()} | 被试 {subjects} | {folds} 折 × {len(seeds)} 种子 "
          f"| epochs={cfg['training']['epochs']}")

    rows = []
    t0 = time.time()

    # ---------------- Part A：单频带 vs 全频带 ----------------
    if args.part in ("a", "both"):
        print("\n[Part A] 频带消融")
        conditions = [(f"单频带-{n}", [i]) for i, n in enumerate(BAND_NAMES)]
        conditions.append(("全频带", [0, 1, 2, 3, 4]))
        for name, bands in conditions:
            train_fn = make_dcot_train_fn(cfg, device)
            _, summary = run_protocol(cfg, subjects, folds, seeds, train_fn,
                                      band_indices=bands)
            rows.append({"experiment": "exp1a_bands", "condition": name,
                         "bands": str(bands), "n_bands": len(bands),
                         "acc_mean": summary["acc"], "acc_std": summary["acc_std"],
                         "f1_macro": summary["f1_macro"], "n_runs": summary["n_runs"]})
            print(f"  {name:<14} ACC = {summary['acc']*100:.2f} ± {summary['acc_std']*100:.2f}%")

    # ---------------- Part B：有无 DW-CONV ----------------
    if args.part in ("b", "both"):
        print("\n[Part B] DW-CONV 消融")
        for mode, name in [("sequence", "DW-CONV(论文)"), ("flatten", "无DW-CONV(直接投影)")]:
            train_fn = make_dcot_train_fn(cfg, device, input_mode=mode)
            _, summary = run_protocol(cfg, subjects, folds, seeds, train_fn)
            rows.append({"experiment": "exp1b_dwconv", "condition": name,
                         "input_mode": mode,
                         "acc_mean": summary["acc"], "acc_std": summary["acc_std"],
                         "f1_macro": summary["f1_macro"], "n_runs": summary["n_runs"]})
            print(f"  {name:<20} ACC = {summary['acc']*100:.2f} ± {summary['acc_std']*100:.2f}%")

    save_experiment_result(cfg, "exp1_bands_ablation", rows)
    print(f"\n总用时 {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
