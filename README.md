# 语言模型训练与对齐

用 PyTorch 实现分词器和 Transformer 语言模型，并在预训练模型上进行 GRPO、SFT 和 DPO 实验。代码与实验基于 Stanford CS336 的 Assignment 1（Basics）和 Assignment 5（Alignment）。

## Assignment 1 · Basics

用 PyTorch 实现字节级 BPE、因果 Transformer 和 AdamW，在 TinyStories 和 OpenWebText 上各训练 5,000 步，最终验证损失分别为 1.6531 和 4.2864。[分词器](cs336_basics/tokenizer.py) · [模型](cs336_basics/model.py) · [训练代码](cs336_basics/train.py) · [实验记录](results/README.md#预训练)

TinyStories 模型以 `Once upon a time` 为提示生成的片段（温度 0.8，top-p 0.9）。[完整样本](results/pretraining/tinystories_sample.txt)

> Once upon a time, there was a girl named Lily. She loved to play with her toys, especially her colorful blocks.

### 在 CPU 上运行

安装 Git 和 uv 后，运行以下命令。

```sh
git clone https://github.com/Haphyxlos/language-model-training-and-alignment.git
cd language-model-training-and-alignment
uv run --locked --python 3.13 demo.py
```

脚本用仓库中的英文短文训练 BPE 和两层 Transformer。训练 200 步后，脚本重新加载 checkpoint，以 `The lamp` 为提示生成文本。词表、训练日志、checkpoint 和生成文本保存在 `artifacts/cpu-*/`。[演示脚本](demo.py) · [训练文本](examples/train.txt)

## Assignment 5 · Alignment

在 OLMo-2-0425-1B 上运行 GRPO，用 GSM8K 测试划分的前 1,024 题做训练期间的评估。4 个随机种子各训练 200 步，最终平均奖励为 0.4995。[GRPO 实现](cs336_alignment/grpo.py) · [训练配置](results/grpo/config.json) · [逐步指标](results/grpo/standard_on_policy_eval_metrics.csv)

![GRPO 训练期间的 GSM8K 奖励曲线，含四个种子及其均值](results/grpo/standard_on_policy_val_reward.svg)

选做部分在 Llama 3.1 8B 上进行指令微调（SFT）和直接偏好优化（DPO），比较基础模型与两个训练阶段在 MMLU、GSM8K、SimpleSafetyTests 和 AlpacaEval 上的表现。[SFT 训练](cs336_alignment/train_sft.py) · [DPO 训练](cs336_alignment/train_dpo.py) · [评测结果](results/README.md#指令与偏好对齐)

---

[CS336 课程主页](https://cs336.stanford.edu/) · [Assignment 1 题目](https://github.com/stanford-cs336/assignment1-basics) · [Assignment 5 题目](https://github.com/stanford-cs336/assignment5-alignment) · [Assignment 1 上游许可证（MIT）](licenses/Stanford-A1.txt)
