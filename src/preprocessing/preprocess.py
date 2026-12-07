"""预处理：读取 SEED 官方 de_LDS 特征 → 10 秒无重叠切片 → 保存为 .npz。

数据来源（E:\\...\\datas\\SEED\\ExtractedFeatures）：
    每个被试 3 个 session，文件名 {被试号}_{日期}.mat；
    每个文件含 de_LDS1 ~ de_LDS15（15 个 trial），形状 (62 通道, T 秒, 5 频带)；
    标签在 label.mat（值域 {1, 0, -1}，顺序对应 trial 1~15）。

处理流程：
    (62, T, 5) --按时间切 10 秒无重叠窗口--> (n, 62, 10, 5)
    标签映射：1=积极→2, 0=中性→1, -1=消极→0

输出（data/processed/）：
    subject_{sid}.npz: X (n,62,10,5) float32, y (n,) int64,
                       trial_id / session_id / sample_start (n,) int64
    meta.json: 记录被试数、session、样本统计等元信息

用法：
    python -m src.preprocessing.preprocess                    # 按配置文件（session 1，全部被试）
    python -m src.preprocessing.preprocess --sessions 1 2 3   # 合并三个 session
    python -m src.preprocessing.preprocess --subjects 1 2 3   # 只处理指定被试
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import scipy.io as sio

from ..utils import (PROJECT_ROOT, denormalize_labels, load_channels_config,
                     load_config, resolve_path)
from .segmentation import segment_subject

N_TRIALS = 15  # SEED 每个 session 15 个 trial


def discover_subject_files(seed_root: Path) -> dict[int, list[Path]]:
    """扫描 ExtractedFeatures 目录，返回 {被试号: [按日期排序的 session 文件路径]}。"""
    feat_dir = seed_root / "ExtractedFeatures"
    if not feat_dir.exists():
        raise FileNotFoundError(f"找不到 {feat_dir}，请检查配置里的 seed_root")
    subject_files: dict[int, list[tuple[str, Path]]] = {}
    for f in feat_dir.glob("*.mat"):
        m = re.fullmatch(r"(\d+)_(\d+)\.mat", f.name)
        if not m:
            continue  # 跳过 label.mat 等
        sid, date = int(m.group(1)), m.group(2)
        subject_files.setdefault(sid, []).append((date, f))
    # 按日期排序，确定 session 1/2/3 的顺序
    return {sid: [p for _, p in sorted(files)] for sid, files in sorted(subject_files.items())}


def load_session(session_path: Path) -> tuple[list[np.ndarray], np.ndarray]:
    """读取一个 session 的 .mat，返回 (15 个 trial 的 de_LDS 列表, 标签数组)。"""
    mat = sio.loadmat(str(session_path))
    de_trials: list[np.ndarray] = []
    for i in range(1, N_TRIALS + 1):
        key = f"de_LDS{i}"
        if key not in mat:
            raise KeyError(f"{session_path.name} 中缺少 {key}")
        de = mat[key].astype(np.float32)          # (62, T, 5)
        assert de.ndim == 3 and de.shape[0] == 62 and de.shape[2] == 5, \
            f"{key} 形状异常: {de.shape}"
        de_trials.append(de)
    # 标签来自 label.mat（值域 {1,0,-1}）
    label_mat = sio.loadmat(str(session_path.parent / "label.mat"))["label"].ravel()
    labels = denormalize_labels(label_mat.astype(int))   # → {0,1,2}
    return de_trials, labels


def process_subject(sid: int, session_paths: list[Path], sessions: list[int],
                    window_sec: int, stride_sec: int | None = None) -> dict:
    """处理一个被试：合并指定 session 的所有 trial，切分并返回数组字典。

    stride_sec: 滑动步长（秒）。None 或等于 window_sec 时为无重叠切分；
                设为 1~2 时用滑动窗扩充样本量（论文未说明是否滑动，见 README）。
    """
    all_trials, all_labels, trial_ids, session_ids = [], [], [], []
    for sess_idx, path in enumerate(session_paths, start=1):
        if sess_idx not in sessions:
            continue
        de_trials, labels = load_session(path)
        all_trials.extend(de_trials)
        all_labels.extend(labels.tolist())
        trial_ids.extend(range(1, N_TRIALS + 1))
        session_ids.extend([sess_idx] * N_TRIALS)
    if not all_trials:
        raise ValueError(f"被试 {sid} 在 session {sessions} 中没有数据")

    X, y, tids, sids, starts = segment_subject(
        all_trials, all_labels, window_sec=window_sec, stride_sec=stride_sec,
        trial_ids=trial_ids, session_ids=session_ids)
    return {
        "X": X.astype(np.float32),   # (n, 62, 10, 5)
        "y": y.astype(np.int64),     # 0=消极 1=中性 2=积极
        "trial_id": tids.astype(np.int64),
        "session_id": sids.astype(np.int64),
        "sample_start": starts.astype(np.int64),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="SEED de_LDS 特征预处理")
    parser.add_argument("--config", default=None, help="配置文件路径")
    parser.add_argument("--subjects", nargs="*", type=int, default=None, help="被试号列表")
    parser.add_argument("--sessions", nargs="*", type=int, default=None, help="session 列表，如 1 2 3")
    parser.add_argument("--out", default=None, help="输出目录（默认取配置 processed_dir）")
    parser.add_argument("--stride", type=int, default=None,
                        help="滑动步长（秒）。默认不滑动（=样本时长）；设 1~2 可把样本量扩充 5~10 倍")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已存在的文件")
    args = parser.parse_args()

    cfg = load_config(args.config)
    channels_cfg = load_channels_config()
    seed_root = Path(cfg["data"]["seed_root"])
    out_dir = resolve_path(args.out or cfg["data"]["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    sessions = args.sessions if args.sessions is not None else cfg["data"]["sessions"]
    window_sec = int(cfg["data"]["window_sec"])
    stride_sec = args.stride  # None = 无重叠
    files = discover_subject_files(seed_root)
    subjects = args.subjects if args.subjects else sorted(files.keys())

    print(f"数据集根目录: {seed_root}")
    print(f"发现被试: {sorted(files.keys())}（共 {len(files)} 人）")
    print(f"使用 session: {sessions}，样本时长: {window_sec} 秒，"
          f"滑动步长: {stride_sec or window_sec} 秒，输出: {out_dir}")

    meta = {"seed_root": str(seed_root), "sessions": sessions,
            "window_sec": window_sec, "stride_sec": stride_sec or window_sec,
            "subjects": {}}
    for sid in subjects:
        out_path = out_dir / f"subject_{sid}.npz"
        if out_path.exists() and not args.overwrite:
            print(f"[跳过] 被试 {sid}: {out_path.name} 已存在")
            continue
        data = process_subject(sid, files[sid], sessions, window_sec, stride_sec)
        np.savez_compressed(out_path, **data)
        # 打印样本统计
        y = data["y"]
        counts = {int(c): int((y == c).sum()) for c in np.unique(y)}
        meta["subjects"][str(sid)] = {"n_samples": int(len(y)), "class_counts": counts}
        print(f"[完成] 被试 {sid}: {len(y)} 个样本 {counts} -> {out_path.name}")

    meta_path = out_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"元信息已写入 {meta_path}")
    print(f"通道表: {channels_cfg['channels'][:5]} ... （共 {len(channels_cfg['channels'])} 个）")


if __name__ == "__main__":
    main()
