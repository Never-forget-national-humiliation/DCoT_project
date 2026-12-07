"""样本切分：把长时段的 DE 特征切成 10 秒无重叠样本。"""
from __future__ import annotations

import numpy as np


def segment_trial(
    de_trial: np.ndarray,
    window_sec: int = 10,
    stride_sec: int | None = None,
) -> np.ndarray:
    """把单个 trial 的 DE 特征 (62, T, 5) 切成若干样本。

    参数:
        de_trial:   (n_channels, T, n_bands)，T 为秒数（DE 每秒 1 个点）
        window_sec: 样本时长（秒），论文用 10 秒
        stride_sec: 滑动步长（秒），默认等于 window_sec（无重叠）

    返回:
        (n_samples, n_channels, window_sec, n_bands)

    示例（论文参数）: T=235, window=10 → 23 个样本
    """
    if stride_sec is None:
        stride_sec = window_sec
    n_ch, t_total, n_band = de_trial.shape
    starts = range(0, t_total - window_sec + 1, stride_sec)
    # 时间在前切片，再转回 (样本, 通道, 时间, 频带)
    segments = [de_trial[:, s:s + window_sec, :] for s in starts]
    if not segments:
        return np.empty((0, n_ch, window_sec, n_band), dtype=de_trial.dtype)
    return np.stack(segments, axis=0)   # (n, 62, 10, 5)


def segment_subject(
    de_trials: list[np.ndarray],
    labels: list[int],
    window_sec: int = 10,
    stride_sec: int | None = None,
    trial_ids: list[int] | None = None,
    session_ids: list[int] | None = None,
):
    """把多个 trial 切分并拼接成一个被试的全部样本。

    返回:
        X: (n_total, 62, window_sec, 5)
        y: (n_total,)               标签（0=消极, 1=中性, 2=积极）
        trial_id: (n_total,)        每个样本来自哪个 trial
        session_id: (n_total,)      每个样本来自哪个 session
        start: (n_total,)           样本在 trial 内的起始秒
    """
    xs, ys, tids, sids, starts = [], [], [], [], []
    for i, de in enumerate(de_trials):
        seg = segment_trial(de, window_sec, stride_sec)
        if seg.shape[0] == 0:
            continue
        n = seg.shape[0]
        xs.append(seg)
        ys.append(np.full(n, labels[i], dtype=np.int64))
        tids.append(np.full(n, trial_ids[i] if trial_ids else i + 1, dtype=np.int64))
        sids.append(np.full(n, session_ids[i] if session_ids else 1, dtype=np.int64))
        starts.append(np.arange(0, n * (stride_sec or window_sec), (stride_sec or window_sec))[:n])
    if not xs:
        raise ValueError("没有任何有效样本，请检查输入数据的时长是否大于窗口时长")
    return (np.concatenate(xs), np.concatenate(ys), np.concatenate(tids),
            np.concatenate(sids), np.concatenate(starts))
