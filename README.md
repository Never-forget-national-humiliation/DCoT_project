# DCoT：基于 Transformer 的 EEG 情绪识别与关键通道可视化

复现论文：**《A Transformer based neural network for emotion recognition and visualizations of crucial EEG channels》**（Physica A）

模型名 **DCoT** = **D**epthwise **Co**nvolution + **T**ransformer。

## 一句话理解模型

输入一段脑电（EEG）情绪数据的差分熵（DE）特征 →

1. **DW-CONV 层**：深度可分离卷积沿时间轴滑动，在**每个电极通道上独立**提取时频特征（通道间不混合）；
2. **Transformer 编码器**：每个电极通道作为一个 token（类似 NLP 的单词 / ViT 的 patch），8 头自注意力学习"哪些电极对情绪判断更重要"；
3. **分类头**：取 [class] token 的输出，分类为 消极/中性/积极。

**核心创新**：EEG 电极通道 = token，因此注意力权重天然就是"通道重要性"，可直接画脑地形图，解释性强。

---

## 数据流（维度推导）

```
原始 EEG (200 Hz, 62 通道, Preprocessed_EEG)
   │
   ▼ 1 秒汉宁窗 + 256 点 STFT + DE 闭式解 h(X)=½log(2πe·σ²)
X: (62 通道, T 秒, 5 频带)          ← 官方 ExtractedFeatures 里的 de_LDS 特征
   │
   ▼ 10 秒无重叠切片
样本: (62, 10, 5)                   ← 每个 sample 的张量形状
   │
   ▼ DW-CONV：Conv2d(62, 62, kernel=(5,3), groups=62) → 线性投影
62 个 token，每个 d_model=64 维     ← 通道保持独立！
   │
   ▼ + 位置嵌入（按电极序号）, 前置 [class] token
序列长度 63
   │
   ▼ Transformer 编码器 ×5（MSA 8 头, FFN 1024, GELU, Dropout）
   │  └── 注意力权重 → [class] 对各通道的重要性 → 脑地形图
   ▼
取 [class] 位输出 → LayerNorm → Linear → Softmax(3 类：消极/中性/积极)
```

---

## 环境准备

推荐直接使用已配置好的 conda 环境 `eeg_seed`（torch 2.4.1 + CUDA 可用）：

```bash
conda activate eeg_seed
# 或自行安装：
pip install -r requirements.txt
```

依赖：torch / numpy / scipy / scikit-learn / mne / matplotlib / pandas / pyyaml / tqdm

## 数据准备

数据集：SEED（SJTU），默认路径 `E:/AAA_scientific_studies/datas/SEED`（可在配置里修改）。

```
E:\AAA_scientific_studies\datas\SEED\
├── Preprocessed_EEG/     # 预处理后 200Hz 原始信号（62 通道, 15 被试 × 3 session）
├── ExtractedFeatures/    # 官方提取特征：de_LDS*/de_movingAve*/psd_* 形状 (62, T, 5)
├── channel-order.xlsx    # 62 通道标准 10-20 名称
└── ...
```

**预处理命令**（读取官方 de_LDS → 10 秒切片 → 保存 npz）：

```bash
python -m src.preprocessing.preprocess              # 全部 15 被试 × 3 session（无重叠）
python -m src.preprocessing.preprocess --stride 2 --out data/processed_stride2
                                                    # 滑动窗（步长 2 秒），样本量 ×5
```

输出：`data/processed/subject_{1..15}.npz`（每个被试约 993 个样本，三类均衡）。

> **关于滑动窗口**：论文只说"10 秒样本"未说明是否滑动。无重叠时每折仅 264 个训练样本，
> 深度模型训练极不稳定（实测 ±17 个百分点）；`--stride 2` 把样本量提升到约 4.9 倍
> （每个被试 4896 个样本），是提升准确率与稳定性的首选手段。
> 使用时把配置里的 `processed_dir` 指向对应目录即可。

### 差分熵（DE）自提取验证

本项目实现了从原始信号自提取 DE 的完整流程（`src/preprocessing/de_features.py`），
并提供与官方特征的对比验证：

```bash
python -m src.preprocessing.de_features --validate --subject 1 --session 1 --trial 1
```

实测结论（被试 1 第 1 个 trial）：

| 频带 | 与官方 de_LDS 相关系数 |
|---|---|
| delta | 0.88 |
| theta | 0.96 |
| alpha | 0.97 |
| beta | 0.98 |
| gamma | 0.98 |

- **相关系数高 → 提取方法（频带划分 + 1 秒窗 + DE 公式）结构正确**；
- 官方特征的绝对数值经过额外的 LDS 时间平滑与未知归一化（官方值域约 12~40，自提取约 -2~9），
  绝对值不可逐点对齐，属正常现象。

**默认训练使用官方 de_LDS**（`feature_source: official`）；自提取特征可通过
`python -m src.preprocessing.de_features --extract` 生成到 `data/processed_self/` 后使用。

> 附注：`datas/SEED/Features/X_de.npy`（用户此前自提取的特征）为 58 通道 × 5 频带 = 290 维，
> 与论文设定（62 通道）不符，本项目未采用。

---

## 快速开始（冒烟测试）

```bash
# 1) 预处理（首次必须）
python -m src.preprocessing.preprocess

# 2) 模型形状自检
python -c "import sys; sys.path.insert(0,'.'); import torch, src.utils as U; from src.models import build_model; \
m = build_model(U.load_config()); print(m(torch.randn(2,62,10,5)).shape)"

# 3) 小规模训练（被试 1，2 折 × 1 种子）
python -m src.training.train_subject_dep --subjects 1 --folds 2 --seeds 1

# 4) 注意力可视化（自动训练演示模型 + 出脑地形图）
python -m src.visualization.visualize_attention --subject 1 --epochs 100
```

## 完整实验

```bash
# 被试内实验（15 被试 × 10 折 × 10 种子）
python -m src.training.train_subject_dep --save-checkpoint

# 多种子集成（每折训练 10 个模型，预测概率平均，通常显著提升精度与稳定性）
python -m src.training.train_subject_dep --ensemble

# 断点续跑（每个被试跑完立即落盘；实例被抢占/中断后接着跑）
python -m src.training.train_subject_dep --resume

# 被试间 LOSO（15 折 × 10 种子；--subsample 控制训练集规模以提速）
python -m src.training.train_subject_ind --subsample 300

# 四个消融/对比实验
python experiments/exp1_bands_ablation.py    # 频带消融 + DW-CONV 消融
python experiments/exp2_comparison.py        # DCoT vs SVM vs DGCNN
python experiments/exp3_few_channels.py      # top-4/6/7/8 关键通道重训
python experiments/exp4_input_design.py      # 序列切分 vs 方块 patch 切分

# 所有实验都支持 --debug（快速小规模）与 --subjects/--folds/--seeds/--epochs 覆盖
```

结果产物：`results/*.csv`（指标表，其中 `*_per_subject.csv` / `*_per_fold.csv` 为断点续跑
记录）、`results/figures/*.png`（混淆矩阵、脑地形图）、
`results/channel_ranking_*.json`（通道重要性排序）、`checkpoints/*.pt`（模型权重）。

**云端训练（AutoDL 等）**：
- 首次上云请照 [docs/cloud_runbook.md](docs/cloud_runbook.md) 手把手操作（注册→无卡部署→切 4090→跑实验→回传，约 8~12 元）；
- 参考细节（数据上传、多卡分片、防抢占）见 [docs/autodl_guide.md](docs/autodl_guide.md)；
- 本地已打好上传包：`cloud_pack/dcot_cloud.tar.gz`（代码）+ `cloud_pack/processed.tar.gz`（特征数据）；云端执行 `bash setup.sh` 一键配环境。

---

## 项目结构

```
DCoT/
├── configs/
│   ├── dcot_seed.yaml        # 全部超参数（模型/训练/实验协议）
│   └── channels.yaml         # 62 通道名称表 + 频带定义 + 官方标签序列
├── data/processed/           # 预处理产物（npz）
├── src/
│   ├── preprocessing/
│   │   ├── preprocess.py     # 官方 de_LDS → 10 秒样本 → npz
│   │   ├── de_features.py    # DE 自提取 + 与官方特征对比验证
│   │   └── segmentation.py   # 无重叠切窗
│   ├── models/
│   │   ├── dwconv.py         # DW-CONV（深度卷积，groups=通道数）+ 三种输入模式
│   │   ├── attention.py      # 多头自注意力（返回注意力权重）
│   │   ├── encoder.py        # Pre-LN 编码器层
│   │   ├── embeddings.py     # 正弦位置嵌入 + [class] token
│   │   ├── dcot.py           # DCoT 主模型
│   │   └── baselines.py      # SVM / DGCNN 基线
│   ├── training/
│   │   ├── dataset.py        # Dataset + 标准化（训练集拟合，防泄漏）
│   │   ├── trainer.py        # 训练循环（Adam + 余弦退火）
│   │   ├── train_subject_dep.py   # 被试内（12 trial 训练 / 3 测试 × 10 折）
│   │   ├── train_subject_ind.py   # 被试间 LOSO
│   │   └── metrics.py        # ACC / F1 / 混淆矩阵
│   └── visualization/
│       ├── attention_weights.py   # [class]→通道 注意力提取
│       ├── brain_topomap.py       # 62 通道脑地形图（mne，含 CB1/CB2 坐标补全）
│       ├── channel_selection.py   # 通道重要性排序 / top-k 选择
│       └── visualize_attention.py # 端到端可视化入口
├── experiments/              # 四个实验脚本 + common.py（统一评估协议）
└── notebooks/demo.ipynb      # 端到端演示
```

---

## 复现说明（论文未写清 / 与论文的偏差）

论文未提供官方代码，以下细节是复现时合理补全的，已在代码注释中标注：

| 项目 | 论文 | 本实现 | 原因 |
|---|---|---|---|
| d_model | 未说明（DW-CONV 输出 8 维） | 线性投影到 64 维（可配置） | ViT 惯例；8 维无法有效做 8 头注意力 |
| DW-CONV 步长 | 未给出 | 1（默认） | 输出长度 1+(10−3)/1=8 与论文 D_f 一致 |
| **学习率** | max lr **8e-5** | **1e-3** | 实测 8e-5 在 264 训练样本下损失完全不下降（卡在 ln3）；1e-3 时 ACC≈85% |
| **Dropout** | 0.2 | **0.0**（可配置） | 实测小样本下 0.2 显著欠拟合（71% vs 86%） |
| 权重衰减 | 未说明 | 0.0 | 实测 wd=0.01 会导致模型塌缩到单类别 |
| 特征标准化 | 未说明 | global z-score（训练集拟合） | 防止信息泄漏；DE 值域跨被试差异大 |
| 被试内数据 | 12 train / 3 test | 同左，用 session 1 的 15 个 trial | 论文未说明是否合并 3 个 session |
| exp3 通道组合 | 提及 4/6/7/8 通道但未给列表 | 按注意力重要性自动选 top-k | 论文未列出具体通道 |
| exp4 patch 设计 | 批评方块 patch 破坏时间连续性 | patch 尺寸可配置（默认 5×5，每通道 2 个 token） | 论文未给出对照方案的具体切法 |
| DGCNN 基线 | 对比方法 | 简化实现（无 torch_geometric 依赖） | 环境兼容性 |

**已验证的模型自检**：输入 (B,62,10,5) → 输出 (B,3)；注意力矩阵 5 层 × (B,8,63,63)；
参数约 0.75 M；sequence/flatten/patch、单频带、任意通道数均正常前向。

## 实测记录（本机 GTX 1060，供参考）

| 配置 | 被试内 ACC |
|---|---|
| lr=8e-5（论文值），100 轮 | 34%（完全不收敛，损失卡在 ln3） |
| lr=1e-3，dropout=0.2，100 轮 | 68 ~ 71% |
| lr=1e-3，dropout=0.0，100 轮 | 74.6 ± 15.9%（3 被试 × 2 折 × 2 种子） |
| **lr=1e-3，dropout=0.1，100 轮（论文结构基线）** | **75.2 ± 17.1%（同上 12 次运行）** |
| 滑动窗 stride=2（样本 ×4.9，1356/折） | 75.7 ± 17.0%（无提升且耗时 ×4.4，见下） |
| 合并 3 个 session（36/9 划分，`--session all`） | **79.2 ± 8.9%**（2 被试 × 1 折 × 2 种子；方差减半） |
| SVM 基线（10 秒窗时间平均 DE，RBF 核） | 84%（3 被试单折，每次仅 0.1 秒） |
| DW-CONV vs 无 DW-CONV（exp1b，50 轮） | 58.5% vs 58.4%（debug 规模下无显著差异） |
| top-4 / top-8 通道重训（exp3，100 轮） | 21.6% / 23.7%（明显低于全通道，见下） |

**已验证有效的两个杠杆**（同折对照实验）：

| 杠杆 | 效果 |
|---|---|
| **合并 3 个 session**（`--session all`，36/9 划分） | **79.2 ± 8.9%**，比单 session（75.2 ± 17.1%）均值更高、**方差减半** |
| **多种子集成**（`--ensemble`，概率平均） | 平均 **+4 分**（部分折 +10~17），方差 ±17% → ±13% |

**未验证/无效的尝试**（不建议使用）：
滑动窗口增数据（无提升且慢 4 倍）、逐 session 标准化（无差异）、
小模型 d32/L2 与 per_feature 标准化的组合（在单 session 协议下反而更差，
但训练快 2 倍，可作为云端 sweep 的候选维度）。

→ 推荐配置见 [configs/dcot_recommended.yaml](configs/dcot_recommended.yaml)
（论文结构 + 实测超参），建议用法：
`python -m src.training.train_subject_dep --config configs/dcot_recommended.yaml --session all --ensemble --resume`
可用 `experiments/sweep_hyperparams.py` 在云端进一步搜索超参。

> **实现注意**：注意力曾尝试改用 PyTorch 融合核 `F.scaled_dot_product_attention` 加速，
> 但在无 flash attention 的老显卡（GTX 1060）上其 dropout 随机数流与手写实现不同，
> 实测使准确率从约 78% 掉到 49%，已回退为手写实现（两者数学等价，见 attention.py 注释）。
> 4090 等新卡上可自行试验融合核，但务必用本项目的对照实验验证后再采用。

### ⚠️ 关键方法学发现：划分协议决定数字真假

在同一批被试上对比两种划分：

| 划分协议 | ACC |
|---|---|
| trial 级划分（12 trial 训练 / 3 trial 测试，**本项目默认**） | 55.8 ± 15.2% |
| **样本级随机划分（80/20）** | **100.0 ± 0.0%** ⚠️ |

10 秒窗的样本级随机划分会导致**灾难性信息泄漏**：相邻时间窗几乎相同，
且同一 trial 的窗口同时出现在训练/测试集中，模型学到的其实是"trial 身份"而非情绪。
文献中 SEED 常见的高准确率（95%+）多来自此类泄漏协议。
**本项目坚持 trial 级划分**（与论文描述一致），因此数字偏低但真实可信。
若你的目标是对齐某篇论文的数字，请先确认其划分协议。

**关于少通道实验（exp3）的发现**：注意力选出的 top-4 通道（CZ/CP3/CPZ/CP2）
都是相邻的中央-顶区电极，空间信息高度冗余；在每折仅 264 个训练样本的条件下，
少通道模型严重过拟合（模型本身能过拟合 32 个样本至 100%，说明代码无误，
是数据量不足导致的泛化问题）。若要复现论文"少数关键通道即可保持性能"的结论，
建议增加训练数据（合并 session 或使用更细的时间切片）。

**注意事项**：

- 本任务训练样本极少（264 个/折），准确率对随机种子和超参敏感，
  单折测试集仅 67 个样本（高低 1.5 个百分点/样本），
  建议至少跑 `--seeds 1 2 3` 看均值；
- `--debug` 模式轮数已设为 50（10 轮时模型尚未收敛，结果会全部塌缩到 ~33%）。

### 耗时预估（GTX 1060，100 轮）

| 实验 | 规模 | 预计耗时 |
|---|---|---|
| 被试内单次训练 | 264 样本 | 约 20 秒 |
| 被试内完整协议 | 15 被试 × 10 折 × 10 种子 = 1500 次 | 8~10 小时 |
| LOSO 单次训练 | 约 14000 样本（全量） | 10~15 分钟 |
| LOSO 完整协议 | 15 折 × 10 种子 = 150 次 | 25 小时以上 |
| SVM 基线 | 单次 | 0.1 秒 |

**提速建议**：减小 `--seeds`（如 `--seeds 1 2 3` 减到 1/3 时间）；LOSO 用
`--subsample 100`（每被试每类最多 100 个训练样本）；GPU 常驻数据已默认开启
（比 DataLoader 逐批拷贝快 100 倍以上）。

## 引用

```bibtex
@article{dcot_physica_a,
  title   = {A Transformer based neural network for emotion recognition and visualizations of crucial EEG channels},
  journal = {Physica A: Statistical Mechanics and its Applications}
}
@article{seed_tamd2015,
  title   = {Investigating Critical Frequency Bands and Channels for EEG-based Emotion Recognition with Deep Neural Networks},
  author  = {Zheng, Wei-Long and Lu, Bao-Liang},
  journal = {IEEE Transactions on Autonomous Mental Development},
  year    = {2015}
}
```
