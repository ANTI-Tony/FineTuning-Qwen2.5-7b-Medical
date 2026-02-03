#!/usr/bin/env python3
"""
医疗数据集准备脚本
从 HuggingFace 下载 shibing624/medical 数据集并转换为 LLaMA-Factory 格式

新技术点:
- 采样 20,000 条 SFT 数据 (在10万饱和阈值内避免过拟合)
- 自动构造 5,000 条 DPO 偏好数据用于第二阶段训练
"""

import json
import random
import os
from pathlib import Path

def download_dataset():
    """下载 shibing624/medical 数据集"""
    try:
        from datasets import load_dataset
    except ImportError:
        print("请先安装 datasets: pip install datasets")
        return None

    print("正在从 HuggingFace 下载 shibing624/medical 数据集...")
    dataset = load_dataset("shibing624/medical", split="train")
    print(f"下载完成，共 {len(dataset)} 条数据")
    return dataset

def convert_to_alpaca_format(example):
    """转换为 LLaMA-Factory Alpaca 格式"""
    # shibing624/medical 数据集字段: question, answer
    return {
        "instruction": example.get("question", ""),
        "input": "",
        "output": example.get("answer", "")
    }

def create_rejected_response(original_response):
    """
    构造低质量回答用于 DPO 训练
    策略: 截断 + 添加模糊表述
    """
    if len(original_response) < 50:
        # 短回答直接返回模糊版本
        return "这个问题比较复杂，建议咨询专业医生。"

    # 截断到原来的 30%-50%
    truncate_ratio = random.uniform(0.3, 0.5)
    truncated = original_response[:int(len(original_response) * truncate_ratio)]

    # 添加不确定表述
    uncertain_endings = [
        "...具体情况因人而异，建议咨询医生。",
        "...但这只是一般情况，不能作为诊断依据。",
        "...更多信息请咨询专业医疗机构。",
        "...以上仅供参考。",
    ]

    return truncated + random.choice(uncertain_endings)

def prepare_sft_data(dataset, num_samples=20000, output_path="fine_tuning_data/medical_sft.jsonl"):
    """
    准备 SFT 监督微调数据

    Args:
        dataset: HuggingFace dataset
        num_samples: 采样数量 (默认20000，在10万饱和阈值内)
        output_path: 输出文件路径
    """
    print(f"\n准备 SFT 数据，采样 {num_samples} 条...")

    # 随机采样
    indices = random.sample(range(len(dataset)), min(num_samples, len(dataset)))
    sampled_data = dataset.select(indices)

    # 转换格式并保存
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    valid_count = 0
    with open(output_path, 'w', encoding='utf-8') as f:
        for example in sampled_data:
            converted = convert_to_alpaca_format(example)
            # 过滤空数据
            if converted["instruction"] and converted["output"]:
                f.write(json.dumps(converted, ensure_ascii=False) + '\n')
                valid_count += 1

    print(f"SFT 数据准备完成: {output_path}")
    print(f"有效数据: {valid_count} 条")
    return sampled_data, valid_count

def prepare_dpo_data(sft_data, num_samples=5000, output_path="fine_tuning_data/medical_dpo.jsonl"):
    """
    准备 DPO 偏好对齐数据

    从 SFT 数据中构造偏好对:
    - chosen: 原始高质量回答
    - rejected: 通过截断/扰乱生成的低质量回答

    Args:
        sft_data: SFT 采样数据
        num_samples: DPO数据数量 (默认5000)
        output_path: 输出文件路径
    """
    print(f"\n准备 DPO 数据，构造 {num_samples} 条偏好对...")

    # 从 SFT 数据中采样
    indices = random.sample(range(len(sft_data)), min(num_samples, len(sft_data)))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    valid_count = 0
    with open(output_path, 'w', encoding='utf-8') as f:
        for idx in indices:
            example = sft_data[idx]
            question = example.get("question", "")
            answer = example.get("answer", "")

            if not question or not answer or len(answer) < 20:
                continue

            dpo_example = {
                "instruction": question,
                "input": "",
                "chosen": answer,
                "rejected": create_rejected_response(answer)
            }

            f.write(json.dumps(dpo_example, ensure_ascii=False) + '\n')
            valid_count += 1

    print(f"DPO 数据准备完成: {output_path}")
    print(f"有效数据: {valid_count} 条")
    return valid_count

def main():
    """主函数"""
    print("=" * 60)
    print("医疗大模型数据准备脚本")
    print("数据源: shibing624/medical (HuggingFace)")
    print("=" * 60)

    # 设置随机种子保证可复现
    random.seed(42)

    # 切换到脚本所在目录
    script_dir = Path(__file__).parent
    os.chdir(script_dir)

    # 下载数据集
    dataset = download_dataset()
    if dataset is None:
        return

    # 准备 SFT 数据
    sft_data, sft_count = prepare_sft_data(
        dataset,
        num_samples=20000,
        output_path="fine_tuning_data/medical_sft.jsonl"
    )

    # 准备 DPO 数据
    dpo_count = prepare_dpo_data(
        sft_data,
        num_samples=5000,
        output_path="fine_tuning_data/medical_dpo.jsonl"
    )

    print("\n" + "=" * 60)
    print("数据准备完成!")
    print(f"  - SFT 数据: {sft_count} 条 (fine_tuning_data/medical_sft.jsonl)")
    print(f"  - DPO 数据: {dpo_count} 条 (fine_tuning_data/medical_dpo.jsonl)")
    print("=" * 60)
    print("\n下一步: 将本项目文件复制到 LLaMA-Factory 目录后运行训练")

if __name__ == "__main__":
    main()
