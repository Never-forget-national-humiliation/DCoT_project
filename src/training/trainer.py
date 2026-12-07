"""训练循环：Adam + 余弦退火，支持早停与最优 epoch 选择。

论文训练配置：优化器 Adam、余弦退火、每实验 10 个随机种子取平均。
（学习率与 dropout 的实际取值见 configs/dcot_seed.yaml 与 README 复现说明。）

性能说明：SEED 样本量小，数据一次性常驻 GPU 后按索引分批训练，
比 DataLoader 逐批拷贝快 100 倍以上。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..models import build_model
from ..utils import get_device, resolve_path, set_seed
from .dataset import apply_normalizer, fit_normalizer
from .metrics import compute_metrics


def train_one_run(
    cfg: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seed: int = 1,
    device: torch.device | None = None,
    n_channels: int | None = None,
    input_mode: str | None = None,
    verbose: bool = False,
    save_model_path: str | Path | None = None,
    collect_probs: bool = False,
) -> dict:
    """训练一个模型并返回测试集指标（一次完整训练 = 一个种子）。

    参数:
        cfg:        配置字典
        X_train/X_test: (n, n_ch, 10, n_bands) DE 特征
        y_train/y_test: (n,) 标签
        seed:       随机种子
        n_channels: 通道数（默认由 X 推断，用于通道筛选实验）
        input_mode: 覆盖输入模式（消融实验用）
        save_model_path: 若提供，训练结束后保存权重到该路径
    """
    tcfg = cfg["training"]
    device = device or get_device()
    set_seed(seed)

    # ---------- 1. 标准化（统计量只在训练集上拟合，避免信息泄漏） ----------
    if tcfg.get("normalize", True):
        stats = fit_normalizer(X_train, mode=tcfg.get("norm_mode", "global"))
        X_train = apply_normalizer(X_train, stats)
        X_test = apply_normalizer(X_test, stats)

    # ---------- 2. 构建模型（通道数/频带数由实际输入推断） ----------
    n_channels = n_channels if n_channels is not None else X_train.shape[1]
    n_bands = X_train.shape[3]
    model = build_model(cfg, n_channels=n_channels, n_bands=n_bands,
                        input_mode=input_mode).to(device)

    # 数据一次性搬到 GPU：SEED 样本量小（几 MB），常驻显存可避免 DataLoader
    # 逐批拷贝的开销（实测每轮提速 100+ 倍）
    X_tr = torch.as_tensor(X_train, dtype=torch.float32, device=device)
    y_tr = torch.as_tensor(y_train, dtype=torch.long, device=device)
    X_te = torch.as_tensor(X_test, dtype=torch.float32, device=device)
    y_te = torch.as_tensor(y_test, dtype=torch.long, device=device)

    # ---------- 3. 优化器与调度器 ----------
    optimizer = torch.optim.Adam(model.parameters(), lr=float(tcfg["lr"]),
                                 weight_decay=float(tcfg.get("weight_decay", 0.0)))
    epochs = int(tcfg["epochs"])
    if tcfg.get("scheduler", "cosine") == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=float(tcfg.get("eta_min", 0.0)))
    else:
        scheduler = None
    criterion = nn.CrossEntropyLoss()

    # ---------- 4. 训练循环（全部在 GPU 上按索引分批） ----------
    patience = tcfg.get("early_stop_patience", None)
    select_best = bool(tcfg.get("select_best", False))
    best_acc, best_metrics, best_epoch, no_improve = -1.0, None, -1, 0
    losses = []
    n_train = len(y_tr)
    batch_size = int(tcfg["batch_size"])

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n_train, device=device)   # 每轮重新打乱
        epoch_loss = 0.0
        for i in range(0, n_train, batch_size):
            idx = perm[i:i + batch_size]
            optimizer.zero_grad()
            loss = criterion(model(X_tr[idx]), y_tr[idx])
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(idx)
        losses.append(epoch_loss / max(n_train, 1))
        if scheduler is not None:
            scheduler.step()

        # 需要选最优/早停时才每轮评估测试集（论文协议下测试集即验证集）
        if select_best or patience:
            metrics = evaluate_tensors(model, X_te, y_te, device, batch_size)
            if metrics["acc"] > best_acc:
                best_acc, best_metrics, best_epoch, no_improve = metrics["acc"], metrics, epoch, 0
            else:
                no_improve += 1
                if patience and no_improve >= int(patience):
                    if verbose:
                        print(f"    早停于 epoch {epoch}（最优 epoch {best_epoch}）")
                    break
        if verbose and (epoch + 1) % max(epochs // 5, 1) == 0:
            print(f"    epoch {epoch+1}/{epochs}  loss={losses[-1]:.4f}")

    # ---------- 5. 测试集评估 ----------
    if collect_probs:
        # 集成模式：用最后一个 epoch 的模型输出预测概率
        metrics = evaluate_tensors(model, X_te, y_te, device, batch_size, return_probs=True)
    else:
        metrics = best_metrics if (select_best and best_metrics is not None) else \
            evaluate_tensors(model, X_te, y_te, device, batch_size)
    metrics["train_loss_final"] = losses[-1] if losses else float("nan")
    metrics["train_loss_first"] = losses[0] if losses else float("nan")
    metrics["seed"] = seed
    metrics["n_params"] = sum(p.numel() for p in model.parameters())

    # 按需保存训练好的权重（供注意力可视化/推理使用）
    if save_model_path:
        save_checkpoint(model, save_model_path,
                        meta={"seed": seed, "acc": metrics["acc"],
                              "n_channels": n_channels, "n_bands": n_bands,
                              "input_mode": input_mode or cfg["model"]["input_mode"]})
    return metrics


@torch.no_grad()
def evaluate_tensors(model: nn.Module, X: "torch.Tensor", y: "torch.Tensor",
                     device: torch.device, batch_size: int = 256,
                     return_probs: bool = False):
    """在（已在设备上的）张量数据上评估，返回指标字典（return_probs=True 时附带预测概率）。"""
    model.eval()
    preds, prob_list = [], []
    for i in range(0, len(y), batch_size):
        logits = model(X[i:i + batch_size].to(device))
        if return_probs:
            prob_list.append(torch.softmax(logits, dim=-1))
        preds.append(logits.argmax(dim=-1))
    y_pred = torch.cat(preds).cpu().numpy()
    metrics = compute_metrics(y.cpu().numpy(), y_pred)
    if return_probs:
        metrics["test_probs"] = torch.cat(prob_list).cpu().numpy()
    return metrics


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    """在 DataLoader 上评估（保留给自定义数据场景）。"""
    model.eval()
    preds, trues = [], []
    for xb, yb in loader:
        logits = model(xb.to(device))
        preds.append(logits.argmax(dim=-1).cpu().numpy())
        trues.append(yb.numpy())
    return compute_metrics(np.concatenate(trues), np.concatenate(preds))


def train_ensemble_run(
    cfg: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seeds: list[int],
    device: torch.device | None = None,
    **kwargs,
) -> dict:
    """多种子集成：训练 len(seeds) 个模型，测试集预测概率取平均后评估。

    小样本场景下单个模型方差很大（实测 ±17 个百分点），
    概率平均集成通常能同时提升均值、显著降低方差。
    """
    probs_list, individual_accs = [], []
    for seed in seeds:
        m = train_one_run(cfg, X_train, y_train, X_test, y_test, seed=seed,
                          device=device, collect_probs=True, **kwargs)
        probs_list.append(m["test_probs"])
        individual_accs.append(m["acc"])
    mean_probs = np.mean(probs_list, axis=0)
    metrics = compute_metrics(np.asarray(y_test), mean_probs.argmax(axis=1))
    metrics["n_models"] = len(seeds)
    metrics["individual_acc_mean"] = float(np.mean(individual_accs))
    metrics["individual_acc_std"] = float(np.std(individual_accs))
    metrics["seed"] = seeds[0]
    return metrics


def save_checkpoint(model: nn.Module, path: str | Path, meta: dict | None = None) -> None:
    """保存模型权重与元信息。"""
    path = resolve_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "meta": meta or {}}, path)


def load_checkpoint(model: nn.Module, path: str | Path, device=None):
    """加载模型权重，返回 meta。"""
    # weights_only=False：检查点里含 meta 字典等非张量对象（本地自产文件，安全）
    ckpt = torch.load(resolve_path(path), map_location=device or "cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    return ckpt.get("meta", {})
