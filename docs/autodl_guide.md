# AutoDL 云端训练指南

本指南针对 DCoT 项目的云端训练需求，记录了实测踩过的坑与推荐流程。

## 0. 先搞清楚瓶颈在哪

- **模型很小**（0.75M 参数，显存占用 <1 GB）——**不需要 A100/多卡大显存**；
- 真正的瓶颈是**训练次数**：完整论文协议 = 15 被试 × 10 折 × 10 种子 = **1500 次训练**；
- 每次训练本身只有几秒到几十秒，但串行跑完仍需数小时——**多卡的意义是分片并行，不是单次加速**；
- 因此：**RTX 4090 单卡性价比最高**；如果追求墙钟时间，租多张 4090 分片跑。

## 1. 实例与镜像

| 项目 | 建议 |
|---|---|
| GPU | RTX 4090（如追求最短时间可租多卡分片） |
| 镜像 | PyTorch 2.x + CUDA 11.8 / 12.1（镜像自带 torch，无需自己装） |
| 数据盘 | 本任务数据 <1 GB，系统盘即可，但建议放 `/root/autodl-tmp` |

## 2. 数据准备：**只传处理好的特征，不要传原始 SEED**

本地已预处理完成的文件：

```
data/processed/          # 无重叠（stride=10s），每个被试 993 个样本，约 146 MB
data/processed_stride2/  # 滑动窗（stride=2s），每个被试 4896 个样本，约 700 MB
```

原始 `Preprocessed_EEG`（几十 GB）**不需要上传**——除非你要在云端重新跑 DE 特征提取。

上传方式任选：AutoDL JupyterLab 上传 / 阿里云盘 / `scp -P <端口> 文件 root@<主机>:/root/autodl-tmp/`

## 3. 代码上传

打包上传 `src/`、`configs/`、`experiments/`、`requirements.txt`（几 MB）。
`data/`、`results/`、`checkpoints/` 不用传。

## 4. 环境配置

```bash
# 镜像已带 torch，只需补装其余依赖
pip install mne scikit-learn pandas pyyaml tqdm

# 【重要】中文字体：不装的话脑地形图/混淆矩阵里的中文全是方块
apt-get update && apt-get install -y fonts-noto-cjk
```

代码里的 `setup_chinese_font()` 已自动适配 Linux 的 Noto 字体；若未安装会给出警告。

## 5. 路径配置

修改 `configs/dcot_seed.yaml`：

```yaml
data:
  seed_root: /root/autodl-tmp/SEED          # 只有重新做预处理才需要
  processed_dir: /root/autodl-tmp/DCoT/data/processed_stride2   # 指向你要用的特征
```

**注意**：`processed_dir` 决定用哪套特征——`data/processed`（无重叠）或
`data/processed_stride2`（滑动窗）。选错会得到完全不同的结果。

## 6. 长跑命令（必须防抢占）

### 6.1 先用超参搜索找最优配置（推荐先做，4090 上约 1~2 小时）

```bash
# 30 个随机配置，每个在 4 被试 × 2 折 × 2 种子上快速评估
python experiments/sweep_hyperparams.py --n-trials 30
# 输出：results/sweep_results.csv（排序表）+ configs/dcot_best.yaml（最优配置）
```

实测：多种子集成 +4~7%、小模型 +5.5%、逐特征标准化 +3.5% 是关键杠杆，
搜索空间已默认覆盖这些维度。

### 6.2 再用最优配置跑完整实验

```bash
# --ensemble：多种子集成（每折训练 N 个模型做概率平均，推荐开启）
# --resume：实例被抢占重启后，自动跳过已完成的被试
nohup python -m src.training.train_subject_dep \
    --config configs/dcot_best.yaml --ensemble --resume --tag sdep_final \
    > log_sdep.txt 2>&1 &
tail -f log_sdep.txt     # 看进度
```

**断点续跑机制**（本项目已内置）：每个被试跑完立即写入
`results/<tag>_per_subject.csv`；重启后加 `--resume` 即跳过已完成的被试。
LOSO 同理，用 `results/<tag>_per_fold.csv`。

## 7. 多卡/多进程分片（可选提速）

被试之间相互独立，直接按被试分片：

```bash
CUDA_VISIBLE_DEVICES=0 nohup python -m src.training.train_subject_dep \
    --subjects 1 2 3 4 --tag sdep_p1 --resume > log_p1.txt 2>&1 &
CUDA_VISIBLE_DEVICES=1 nohup python -m src.training.train_subject_dep \
    --subjects 5 6 7 8 --tag sdep_p2 --resume > log_p2.txt 2>&1 &
CUDA_VISIBLE_DEVICES=2 nohup python -m src.training.train_subject_dep \
    --subjects 9 10 11 12 --tag sdep_p3 --resume > log_p3.txt 2>&1 &
CUDA_VISIBLE_DEVICES=3 nohup python -m src.training.train_subject_dep \
    --subjects 13 14 15 --tag sdep_p4 --resume > log_p4.txt 2>&1 &
```

合并分片结果（在本地或云端执行）：

```bash
python -c "
import pandas as pd, glob
dfs = [pd.read_csv(f) for f in glob.glob('results/sdep_p*_per_subject.csv')]
df = pd.concat(dfs).drop_duplicates('subject')
print(f'ACC = {df[\"acc_mean\"].mean()*100:.2f} ± {df[\"acc_mean\"].std()*100:.2f}%  (n={len(df)} 人)')
df.to_csv('results/sdep_merged.csv', index=False)
"
```

## 8. 耗时与成本参考

| 任务 | 本地 GTX 1060 | 云端 4090（估计） |
|---|---|---|
| 单次训练（无重叠，264 样本） | ~20 秒 | ~5 秒 |
| 被试内完整协议（1500 次，无重叠） | 8~10 小时 | 2~3 小时 |
| 被试内完整协议（滑动窗 stride=2） | 40+ 小时 | 10~15 小时 |
| LOSO 完整协议（150 次） | 25+ 小时 | 6~8 小时 |

> 价格参考：AutoDL 4090 约 2 元/小时 → 完整被试内实验约 5 元。
> **省钱技巧**：环境调试用「无卡模式」（约 0.1 元/小时），确认 `--debug` 能跑通再开卡。

## 9. 常见坑清单

1. **忘记改 `processed_dir`** → 用了错误的数据集（无重叠 vs 滑动窗）；
2. **中文字体没装** → 图里全是方块（装 `fonts-noto-cjk` 即可，代码已适配）；
3. **关机 ≠ 暂停**：实例关机后进程直接停止，长跑要用 nohup + `--resume`；
4. **竞价实例随时被抢占**：必须用 `--resume`，且每被试落盘机制已内置；
5. **首次运行先 `--debug`**：验证数据路径、字体、CUDA 都正常再开长跑；
6. **结果下载**：跑完打包 `results/`（CSV + 图）和 `checkpoints/`；
7. **系统盘 vs 数据盘**：不要把数据放系统盘 `/root`，30 GB 很快满。
