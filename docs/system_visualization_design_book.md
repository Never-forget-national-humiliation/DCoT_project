# DCoT 系统可视化设计项目书

## 1. 项目定位

本项目面向 SEED EEG 情绪识别研究，建立一个可复现、可解释、可扩展的系统可视化平台。平台以现有 DCoT 模型为首个模型适配器，展示从数据样本、模型推理、训练评估到通道重要性的完整证据链。

设计目标如下。

- 让研究者能够从一个样本追踪到预测类别、置信度、注意力和头皮空间分布。
- 让实验结果能够按被试、session、折、随机种子和模型版本进行比较。
- 让后续替换 DCoT、加入基线模型或调整输入特征时，上层可视化无需重写。
- 保留当前 trial 级划分和检查点机制，避免可视化引入数据泄漏。

## 2. 现状基线与设计判断

当前代码已经提供以下能力。

- 输入是 `(样本, 通道, 时间窗, 频带)` 的 DE 特征，默认 62 通道、10 秒、5 频带。
- DCoT 以电极通道作为 token，经过 DW-CONV、Transformer 编码器和三分类头。
- 模型可以返回每层多头注意力，已有全局和按类别的通道重要性聚合。
- 已有 MNE 标准电极坐标、CB1/CB2 坐标补全、脑地形图和 top-k 通道选择。
- 训练结果、检查点、通道排名和图像均已有文件化产物。

需要在系统层修正或约束的事项。

1. `visualize_attention.py` 在没有检查点时使用样本级 80/20 划分训练演示模型。这只能作为演示，正式报告应使用 trial 级测试集或已有实验检查点。
2. 注意力权重应标注为模型内部归因信号，并与遮蔽实验、梯度归因或通道重训结果并列展示。
3. 可视化产物需要保存模型版本、配置、数据目录、标准化统计量、随机种子和评估协议，保证图表可追溯。

## 3. 总体架构

```mermaid
flowchart LR
    A[SEED 原始数据/官方 DE] --> B[数据注册与预处理]
    B --> C[样本与实验协议]
    C --> D[模型适配器]
    D --> E[统一推理结果]
    E --> F[可解释性计算]
    E --> G[评估与比较]
    F --> H[可视化查询层]
    G --> H
    H --> I[研究者仪表盘]
    E --> J[结果快照 JSON/NPZ/PNG]
    F --> J
    G --> J
```

系统分为五层。

| 层 | 责任 | 当前代码映射 |
|---|---|---|
| 数据层 | 样本、标签、通道坐标、频带和划分协议 | `src/preprocessing`、`src/training/dataset.py` |
| 模型层 | 加载模型、统一推理、返回可解释性中间量 | `src/models`、`attention_weights.py` |
| 实验层 | 训练、交叉验证、指标、检查点和元数据 | `src/training`、`experiments` |
| 分析层 | 注意力、通道排名、遮蔽/重训对照 | `src/visualization`、新增 analysis 模块 |
| 展示层 | 页面、筛选器、图表、导出 | 首期建议 Streamlit，后续可替换为 Web 前端 |

## 4. 研究者使用流程

```mermaid
sequenceDiagram
    participant U as 研究者
    participant V as 可视化界面
    participant R as 结果注册表
    participant M as 模型适配器
    participant A as 分析引擎
    U->>V: 选择模型、被试、session、实验协议
    V->>R: 查询数据与检查点元数据
    V->>M: 请求批量推理
    M-->>V: logits、概率、预测、可选注意力
    V->>A: 请求通道重要性与评估指标
    A-->>V: 全局/类别/样本级结果
    V-->>U: 预测、脑地形图、排名、对比与导出
```

## 5. 首期可视化页面

### 5.1 总览页

展示当前实验的模型名称、版本、数据协议、样本数、ACC、Macro-F1、平衡准确率和混淆矩阵。所有指标必须同时显示测试样本数和聚合方式。

### 5.2 样本诊断页

选择被试、session、样本或 trial 后，展示原始 DE 输入的频带热图、真实标签、预测标签、三类概率和置信度。若模型支持，展示该样本的层级注意力摘要。

### 5.3 通道解释页

展示全局通道重要性脑地形图、按情绪类别脑地形图、通道排名表和 top-k 选择。排名表包含通道名、原始索引、归一化重要性、跨种子均值和标准差。

### 5.4 模型比较页

支持 DCoT、SVM、DGCNN 及未来模型的并排比较。默认以同一被试、同一 trial 划分、同一指标聚合，避免把不同协议的数字放在同一图中。

### 5.5 实验追踪页

按被试、折、随机种子和模型版本浏览训练曲线、测试指标、检查点路径和失败记录。支持下载 CSV、JSON、PNG 和配置快照。

### 5.6 数据协议页

明确显示特征来源、窗口长度、步长、session 范围、训练/测试 trial、标准化模式和是否使用集成。该页用于快速识别潜在的信息泄漏。

## 6. 可替换模型接口

可视化层只依赖统一的模型适配器，不直接访问 DCoT 的内部类名。

```python
class ModelAdapter(Protocol):
    model_id: str
    model_version: str

    def predict(self, x: np.ndarray) -> PredictionBatch: ...
    def explain(self, x: np.ndarray, target: str = "predicted") -> ExplanationBatch: ...
    def metadata(self) -> dict: ...

@dataclass
class PredictionBatch:
    logits: np.ndarray       # (N, C)
    probabilities: np.ndarray # (N, C)
    predicted: np.ndarray    # (N,)
    class_names: list[str]

@dataclass
class ExplanationBatch:
    channel_importance: np.ndarray
    per_class_importance: dict[int, np.ndarray] | None
    method: str
    caveats: list[str]
```

DCoT 适配器负责将 `return_attn=True` 的结果转换成统一结构。未来模型可以返回 SHAP、梯度、遮蔽敏感度或其他解释信号，只要填充同一协议即可。若模型没有通道级解释，界面应显示模型支持状态，而不是伪造脑地形图。

## 7. 结果数据契约

每次可视化运行生成一个结果快照目录。

```text
results/runs/{run_id}/
├── manifest.json
├── config.yaml
├── metrics.json
├── predictions.npz
├── explanations.npz
├── channel_ranking.json
├── figures/
│   ├── confusion_matrix.png
│   ├── topomap_global.png
│   └── topomap_by_class.png
└── logs.txt
```

`manifest.json` 至少包含 `run_id`、`created_at`、`model_id`、`checkpoint`、代码版本、数据集路径、特征来源、session、trial 划分、标准化参数摘要、随机种子和设备信息。

## 8. 解释性设计

系统默认展示三类证据。

1. 注意力聚合。沿用当前 `[class] → channel` 的层、头、样本平均。
2. 扰动敏感度。遮蔽单个通道或频带后重新推理，记录置信度和预测变化。
3. 训练对照。使用相同 trial 协议进行 top-k 通道重训，报告性能均值与方差。

页面中将三种结果分栏展示，并提供一致的通道顺序和颜色范围。注意力结果不单独作为因果结论。

## 9. 实施阶段

### 阶段一：可视化核心

- 建立 `ModelAdapter`、`PredictionBatch`、`ExplanationBatch`。
- 增加 manifest 和结果快照写入。
- 将现有脑地形图、排名和分类指标接入统一查询函数。
- 修正演示模型的评估协议标记，正式运行默认读取 trial 级检查点。

### 阶段二：交互仪表盘

- 实现总览、样本诊断、通道解释和实验追踪四个页面。
- 增加被试、session、模型、类别和 trial 筛选。
- 支持 PNG、CSV、JSON 导出。

### 阶段三：模型可替换与解释增强

- 接入 SVM、DGCNN 和一个替代 Transformer 模型。
- 增加通道遮蔽、频带遮蔽和梯度归因。
- 支持多种子均值、标准差和置信区间。

## 10. 验收标准

- 通过一个配置即可加载现有 DCoT 检查点，并生成预测、混淆矩阵、全局脑地形图和类别脑地形图。
- 任何图表都能回溯到 run manifest、模型检查点和数据协议。
- 替换模型适配器后，总览、样本诊断和模型比较页面无需改动。
- trial 级评估与样本级演示明确区分，页面不会把两者混合聚合。
- 同一 run 重复加载结果快照时，数值和图表保持一致。
- 通道名称、索引、坐标和输入张量维度在加载时完成一致性校验。

## 11. 推荐的下一步实现顺序

先实现结果契约和 DCoT 适配器，再实现总览与通道解释页面，最后加入遮蔽敏感度和替代模型。这样可以先稳定数据和模型边界，后续优化模型或更换模型时保留现有展示层。

