# 云端训练操作手册（手把手版）

> 面向：首次使用 AutoDL 的用户
> 目标：把本地打包好的 DCoT 项目搬上云端，跑完超参搜索 + 完整实验，总花费约 8~12 元

---

## 阶段 0：注册与准备（本地，约 15 分钟）

1. 打开 https://www.autodl.com → 注册账号（手机号）
2. **完成实名认证**（平台硬性要求，不认证无法开机租卡）
3. 充值 **20 元**（预计总花费 8~12 元，留余量）；学生可做学生认证享约 85 折
4. 新用户通常有体验金，注意在"费用"页面查看

**本地打包产物**（已在 `E:\AAA_scientific_studies\codes\DCoT\cloud_pack\` 备好）：

| 文件 | 大小 | 内容 |
|---|---|---|
| `dcot_cloud.tar.gz` | ~几 MB | 全部代码 + 配置 + 脚本 |
| `processed.tar.gz` | ~146 MB | 预处理好的特征数据（15 被试） |

---

## 阶段 1：无卡模式部署（0.1 元/小时，约 30 分钟）

**为什么用无卡模式**：上传数据、装依赖、跑通管线这些步骤不需要 GPU，
按 0.1 元/小时做，能省掉全部调试时段的 GPU 费用（省 3~6 元）。

### 1.1 创建无卡实例

1. 登录 AutoDL → 控制台 →「容器实例」→「租用新实例」
2. **GPU 型号选「无卡模式」**（在列表底部或标注"无卡"的选项）
3. 镜像选：`PyTorch` → `2.1.2` → `Python 3.10` → `Cuda 11.8` → `ubuntu22.04`
   （选不到 2.1.2 时，任何 PyTorch 2.x + CUDA 11.8 均可；**不要选 torch 1.x 老镜像**）
4. 磁盘：默认即可（系统盘 30GB 免费）；数据盘不需要扩容
5. 点「立即创建」→ 开机

### 1.2 上传两个压缩包

上传方式（任选其一）：

**方式 A：JupyterLab 上传（推荐新手）**
1. 实例列表 → 点「JupyterLab」进入
2. 左侧文件树找到 `autodl-tmp` 目录（数据盘）
3. 把 `dcot_cloud.tar.gz` 和 `processed.tar.gz` 拖拽进去（146MB 可能需要 1~2 分钟）

**方式 B：scp 命令行（大文件更快）**
```bash
# 在本地 Windows 的 Git Bash / PowerShell 执行（端口和主机在实例列表可以复制）
scp -P <端口号> dcot_cloud.tar.gz processed.tar.gz root@<登录指令里的主机>:/root/autodl-tmp/
```

### 1.3 解压部署（JupyterLab 里打开终端，或 SSH 登录后执行）

```bash
cd /root/autodl-tmp
mkdir -p DCoT
tar xzf dcot_cloud.tar.gz -C DCoT
tar xzf processed.tar.gz -C DCoT
cd DCoT
ls    # 应看到 src/ configs/ experiments/ setup.sh README.md 等
```

### 1.4 一键配置环境

```bash
bash setup.sh
```
脚本会：换国内 pip 源 → 装依赖 → 装中文字体 → 自检。看到 `[OK]` 列表即成功。

> 若想与本机环境严格一致：`bash setup.sh --torch241`

### 1.5 修改数据路径

```bash
# 把 processed_dir 改成云端绝对路径
sed -i 's|processed_dir: .*|processed_dir: /root/autodl-tmp/DCoT/data/processed|' configs/dcot_seed.yaml
grep processed_dir configs/dcot_seed.yaml   # 确认修改成功
```

### 1.6 无卡模式跑通管线（CPU，约 2 分钟）

```bash
python -m src.training.train_subject_dep --debug
```
预期：打印一行行 `[被试 1] ACC = ...`，最后写出 `results/`。
**只要不报错就算通过**（无卡模式 CPU 训练慢、数字无意义，这是正常的）。

> 常见报错：`FileNotFoundError: ... subject_1.npz` → 数据没解压到位或路径没改对，回到 1.3/1.5。

---

## 阶段 2：切换 GPU（约 1 分钟）

1. 回 AutoDL 控制台 → 实例列表 → **关机**（无卡实例）
2. 点该实例的「开机」→ 此时会让你选择 GPU 型号
3. **选 RTX 4090**（约 2 元/小时）；无货就选 **RTX 4090D**（性能对本任务无差别）
4. 开机后（约 30 秒），验证 GPU：

```bash
cd /root/autodl-tmp/DCoT
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# 预期输出：True NVIDIA GeForce RTX 4090
```

> 注意：切卡时原 GPU 可能被他人租走。若提示无卡可用，等待几分钟或克隆实例迁移到有空闲卡的区。

---

## 阶段 3：跑实验（约 4~6 小时，可关掉网页去睡觉）

### 3.1 超参搜索（0.5~1 小时）

```bash
cd /root/autodl-tmp/DCoT
nohup python experiments/sweep_hyperparams.py --n-trials 30 > log_sweep.txt 2>&1 &
tail -f log_sweep.txt     # 实时看进度；按 Ctrl+C 退出查看（不会终止训练）
```

结束后产出：`results/sweep_results.csv`（30 个配置按准确率排序）+ `configs/dcot_best.yaml`。

### 3.2 检查最优配置

```bash
cat configs/dcot_best.yaml        # 看 lr / d_model / dropout 等是否合理
head -5 results/sweep_results.csv # 看前几名配置
```

### 3.3 完整实验（3~5 小时，防断线）

```bash
nohup python -m src.training.train_subject_dep \
    --config configs/dcot_best.yaml \
    --session all --ensemble --resume --tag sdep_final \
    > log_sdep.txt 2>&1 &
tail -f log_sdep.txt
```

- `--session all`：合并 3 个 session（实测 79.2%，方差减半）
- `--ensemble`：10 种子集成（实测平均 +4 分）
- `--resume`：**被抢占/重启后重跑同一命令，自动跳过已完成的被试**

### 3.4 查看结果

```bash
python -c "
import pandas as pd
df = pd.read_csv('results/sdep_final_per_subject.csv')
print(df)
print(f'15 被试平均 ACC = {df[\"acc_mean\"].mean()*100:.2f} ± {df[\"acc_mean\"].std()*100:.2f}%')
"
```

---

## 阶段 4：回传与关机

```bash
# 打包结果（CSV + 图表 + 最佳配置）
cd /root/autodl-tmp/DCoT
tar czf /root/autodl-tmp/results_final.tar.gz results/ configs/dcot_best.yaml
```

然后用 JupyterLab 下载 `results_final.tar.gz`，或本地执行：
```bash
scp -P <端口> root@<主机>:/root/autodl-tmp/results_final.tar.gz .
```

**确认下载完成后**，回控制台关机 → 停止计费。

---

## 常见问题速查

| 现象 | 原因与处理 |
|---|---|
| `FileNotFoundError: subject_x.npz` | processed_dir 路径未改或数据未解压（阶段 1.3/1.5） |
| 图里中文全是方块 | 字体没装：`apt-get install -y fonts-noto-cjk` 后重跑绘图 |
| `torch.cuda.is_available()` 为 False | 无卡模式下正常；开卡后仍 False 则重启实例 |
| 训练中途实例被抢占 | 重新租卡开机，跑**完全相同**的命令（`--resume` 会自动跳过已完成的被试） |
| `tail -f` 里出现 `ACC = 34%` 之类 | 单个被试/折暂时不好是正常的（方差大），看最终 15 被试平均 |
| 忘记改 `processed_dir` 就跑 | 结果会用错数据（相对路径找不到会报错，反而安全） |

## 花费参考

| 阶段 | 时长 | 费用 |
|---|---|---|
| 无卡模式（上传+装环境+跑通） | ~0.5h | ~0.05 元 |
| 4090 超参搜索 | 0.5~1h | 1~3 元 |
| 4090 完整实验 | 3~5h | 6~13 元 |
| **合计** | **4~6h** | **约 8~12 元**（学生认证 + 体验金后可能只花几元） |
