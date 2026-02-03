# Qwen2.5-7B 医疗大模型微调

基于 Qwen2.5-7B-Instruct 模型，使用 [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) 框架微调的医疗健康领域大模型。

## 新技术亮点

相比传统微调方案，本项目采用 **2024-2025 年最新技术栈**：

| 技术 | 说明 | 优势 |
|------|------|------|
| **DoRA** | 权重分解 LoRA | 将权重分解为幅度和方向，效果优于标准 LoRA |
| **Unsloth** | 内核级优化 | 2x 训练速度，节省 80% 显存 |
| **DPO** | 直接偏好优化 | 提升临床推理、医疗问答质量 |
| **vLLM** | 高性能推理引擎 | 推理速度提升 270%+ |
| **两阶段训练** | SFT → DPO | 先学知识，再学偏好 |

## 项目结构

```
FineTuning-Qwen2.5-7b-Medical/
├── README.md                              # 本文档
├── prepare_data.py                        # 数据下载与预处理脚本
├── dataset_info.json                      # LLaMA-Factory 数据集注册
├── qwen2.5-7b-medical-dora-sft.yaml       # Stage1: DoRA + Unsloth SFT
├── qwen2.5-7b-medical-qdora-sft.yaml      # Stage1备选: QDoRA (4-bit量化)
├── qwen2.5-7b-medical-dpo.yaml            # Stage2: DPO 偏好对齐
├── qwen2.5-7b-medical-merge.yaml          # 权重合并配置
├── chat.py                                # 推理脚本 (Jupyter Notebook)
└── fine_tuning_data/                      # 训练数据目录
    ├── medical_sft.jsonl                  # SFT数据 (20,000条)
    └── medical_dpo.jsonl                  # DPO数据 (5,000条)
```

## 环境安装

### 1. 安装 LLaMA-Factory

```bash
git clone --depth 1 https://github.com/hiyouga/LLaMA-Factory.git
cd LLaMA-Factory
pip install -e ".[torch,metrics]"
```

### 2. 安装 Unsloth (训练加速)

```bash
pip install unsloth
```

### 3. 安装 vLLM (推理加速，可选)

```bash
pip install vllm
```

### 4. 下载基座模型

从 [ModelScope](https://www.modelscope.cn/models/qwen/Qwen2.5-7B-Instruct) 下载 Qwen2.5-7B-Instruct，放到 LLaMA-Factory 目录下。

## 使用方法

### Step 1: 准备数据

```bash
# 将本项目文件复制到 LLaMA-Factory 目录
cp -r /path/to/FineTuning-Qwen2.5-7b-Medical/* /path/to/LLaMA-Factory/

# 运行数据准备脚本
cd /path/to/LLaMA-Factory
python prepare_data.py
```

脚本会自动从 HuggingFace 下载 `shibing624/medical` 数据集，并生成:
- `medical_sft.jsonl`: 20,000 条 SFT 训练数据
- `medical_dpo.jsonl`: 5,000 条 DPO 偏好数据

### Step 2: Stage 1 - DoRA SFT 训练

```bash
# 推荐: DoRA + Unsloth (24GB GPU)
llamafactory-cli train qwen2.5-7b-medical-dora-sft.yaml

# 备选: QDoRA + Unsloth (16GB GPU 或需要更大batch)
llamafactory-cli train qwen2.5-7b-medical-qdora-sft.yaml
```

**预计时间**: 20,000 条数据，3 epochs，约 2-4 小时 (24GB GPU + Unsloth)

### Step 3: Stage 2 - DPO 偏好对齐

```bash
llamafactory-cli train qwen2.5-7b-medical-dpo.yaml
```

**预计时间**: 5,000 条数据，1 epoch，约 30-60 分钟

### Step 4: 合并权重

```bash
llamafactory-cli export qwen2.5-7b-medical-merge.yaml
```

合并后的模型将保存在 `models/qwen2.5-7b-medical-merged/`

### Step 5: 推理使用

运行 `chat.py` (Jupyter Notebook) 进行交互式对话。

支持两种推理方式:
- **Transformers**: 兼容性好，开箱即用
- **vLLM**: 速度快 2-3 倍，需要额外安装

## 训练配置说明

### DoRA vs LoRA

```yaml
use_dora: true  # 启用 DoRA
```

DoRA 将预训练权重分解为**幅度 (magnitude)** 和**方向 (direction)** 两个组件，仅对方向组件应用 LoRA。研究表明 DoRA 在大多数任务上优于标准 LoRA。

### Unsloth 加速

```yaml
use_unsloth: true  # 启用 Unsloth
```

Unsloth 通过 Triton 内核优化，实现 2x 训练速度和 80% 显存节省，且不牺牲精度。

### DPO 偏好对齐

```yaml
stage: dpo
pref_beta: 0.1    # 偏好强度参数
```

DPO 通过对比 chosen/rejected 回答对，让模型学习人类偏好，提升输出质量。研究显示 SFT + DPO 在临床推理任务上显著优于单独 SFT。

## 硬件要求

| 配置 | GPU | 推荐 |
|------|-----|------|
| DoRA + Unsloth | 24GB (RTX 3090/4090) | 推荐 |
| QDoRA + Unsloth | 16GB (RTX 4080) | 显存受限时使用 |

## 数据说明

- **数据源**: [shibing624/medical](https://huggingface.co/datasets/shibing624/medical)
- **SFT 数据**: 20,000 条 (控制在 10 万饱和阈值内，避免过拟合)
- **DPO 数据**: 5,000 条 (从 SFT 数据自动构造)

## 参考资料

- [LLaMA-Factory 官方文档](https://llamafactory.readthedocs.io/)
- [DoRA 论文](https://arxiv.org/abs/2402.09353)
- [DPO 论文](https://arxiv.org/abs/2305.18290)
- [Unsloth GitHub](https://github.com/unslothai/unsloth)
- [医疗 LLM 微调最佳实践 (JMIR 2025)](https://www.jmir.org/2025/1/e76048)
