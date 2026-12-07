#!/usr/bin/env bash
# ============================================================
# DCoT 云端环境一键配置脚本（AutoDL 等 Linux 实例）
#
# 用法：在项目根目录执行
#     bash setup.sh              # 配置依赖 + 中文字体
#     bash setup.sh --torch241   # 额外把 torch 升级到 2.4.1（与本机 eeg_seed 严格对齐）
#
# 说明：AutoDL 的 PyTorch 镜像已自带 torch/numpy/matplotlib，
#       本脚本只补装其余依赖 + 中文字体（不装字体则脑地形图中文全是方块）。
# ============================================================
set -e  # 任意命令失败即终止

echo "===== 1/4 配置 pip 国内源（清华镜像，加速下载）====="
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple || true

echo "===== 2/4 安装 Python 依赖 ====="
pip install mne scikit-learn pandas pyyaml tqdm

# 可选：升级 torch 到与本机 eeg_seed 完全一致的版本
if [ "$1" == "--torch241" ]; then
    echo "----- 升级 torch 到 2.4.1+cu118（与本地验证环境对齐）-----"
    pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 \
        --index-url https://download.pytorch.org/whl/cu118
fi

echo "===== 3/4 安装中文字体（Noto CJK，否则图中文乱码）====="
if command -v apt-get >/dev/null 2>&1; then
    apt-get update -qq && apt-get install -y -qq fonts-noto-cjk || \
        echo "[警告] 字体安装失败，请手动执行：apt-get install -y fonts-noto-cjk"
else
    echo "[跳过] 非 apt 系统，请自行安装中文字体"
fi

echo "===== 4/4 环境自检 ====="
python - <<'EOF'
import importlib, sys
ok = True
for mod in ["torch", "numpy", "scipy", "sklearn", "mne", "matplotlib", "pandas", "yaml", "tqdm"]:
    try:
        m = importlib.import_module(mod)
        print(f"  [OK] {mod:<12} {getattr(m, '__version__', '?')}")
    except ImportError:
        print(f"  [缺失] {mod}")
        ok = False
import torch
print(f"  CUDA 可用: {torch.cuda.is_available()}", end="")
if torch.cuda.is_available():
    print(f" | GPU: {torch.cuda.get_device_name(0)}")
else:
    print("（无卡模式下正常，开卡后应显示 True）")
# 中文字体检测
from matplotlib import font_manager
fonts = {f.name for f in font_manager.fontManager.ttflist}
cjk = [n for n in ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "SimHei"] if n in fonts]
print(f"  中文字体: {cjk if cjk else '[警告] 未找到，图中文将显示为方块'}")
sys.exit(0 if ok else 1)
EOF

echo ""
echo "===== 配置完成 ====="
echo "下一步："
echo "  1) 修改 configs/dcot_seed.yaml 的 processed_dir 为云端绝对路径"
echo "  2) 跑通验证：python -m src.training.train_subject_dep --debug"
