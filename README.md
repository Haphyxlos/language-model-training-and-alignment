# 语言模型训练、对齐与评测

基于 Stanford CS336 的个人工程实践。预训练部分从原始文本出发，用 PyTorch 实现分词器和因果 Transformer，并在 TinyStories、OpenWebText 上训练。对齐部分使用两个预训练模型，分别研究数学推理的奖励训练，以及指令微调与偏好优化对模型表现的影响。

## 在 CPU 上训练并生成文本

安装 Git 和 uv 后运行以下命令。首次运行会安装 Python 依赖（含 CPU 版 PyTorch），训练和生成使用仓库自带的英文短文。

```sh
git clone https://github.com/Haphyxlos/language-model-training-and-alignment.git
cd language-model-training-and-alignment
uv run --locked --python 3.13 demo.py
```

演示先用训练文本学习字节级 BPE，将训练集和独立的验证文本编码成 token ID，再训练一个两层 Transformer。200 步后，程序从磁盘重新加载 checkpoint，以 `The lamp` 为提示生成 32 个 token。每次运行会在 `artifacts/cpu-*/` 下保存词表、合并规则、训练配置、指标、checkpoint 和生成文本。[演示代码](demo.py) · [训练文本](examples/train.txt) · [验证文本](examples/valid.txt)

一次 CPU 运行的输出节选如下。小语料让模型能在短时间内学会这些句型，正式语料实验的指标见下表。

```text
Checkpoint step 200
The lamp in the window was blue. Its light crossed the garden.
The boat on the river was red
```

## 实现与实验

| 问题 | 本项目的实现与工作 | 可核查的结果 |
| --- | --- | --- |
| 怎样从文本训练语言模型？ | 实现字节级 BPE、RMSNorm、RoPE、因果注意力、SwiGLU、AdamW、训练和采样，对学习率、批量大小和四种架构改动做对照。[模型](cs336_basics/model.py) · [训练入口](cs336_basics/train.py) | TinyStories 与 OpenWebText 各训练 5,000 步，最终验证损失分别为 **1.6531** 和 **4.2864**。[TinyStories 指标](results/pretraining/tinystories.csv) · [OpenWebText 指标](results/pretraining/openwebtext.csv) · [消融汇总](results/pretraining/summary.csv) |
| 同一数学题采样多次，能否用组内奖励训练模型？ | 实现回答掩码、组内优势估计、策略梯度与梯度累积，在 OLMo-2-0425-1B 上比较学习率和提示词。[GRPO 训练步](cs336_alignment/grpo.py) | GSM8K 验证子集 1,024 题，4 个种子各训练 200 步，最终平均验证奖励 **0.4995**，种子间总体标准差 **0.0081**。[逐步指标](results/grpo/standard_on_policy_eval_metrics.csv) · [实验配置](results/grpo/config.json) |
| 偏好训练怎样影响知识、数学和安全评测？ | 在 Llama 3.1 8B 上依次进行监督微调（SFT）和直接偏好优化（DPO），比较基础模型与两个训练阶段。[SFT 入口](cs336_alignment/train_sft.py) · [DPO 入口](cs336_alignment/train_dpo.py) | SFT → DPO 后，GSM8K 测试集准确率从 **28.43%** 变为 **27.60%**，SimpleSafetyTests 中获评安全的回答从 **70/100** 变为 **72/100**。[四项评测与配置](results/README.md) |

![标准 GRPO 在 GSM8K 验证集上的奖励，四条种子曲线与均值](results/grpo/standard_on_policy_val_reward.svg)

在 TinyStories 的 5,000 步模型上，以 `Once upon a time` 开头、用温度 0.8 和 top-p 0.9 采样，得到下面这段文字。[完整生成样本](results/pretraining/tinystories_sample.txt) · [训练配置](results/pretraining/tinystories_config.json)

> Once upon a time, there was a girl named Lily. She loved to play with her toys, especially her colorful blocks.

## 来源与完成范围

课程提供任务、测试框架、部分数据与评测基础设施。本仓库整理 Haphyxlos 在 A1 与 A5 中的实现及实际训练结果，并新增用于复现训练流程的 CPU 演示、演示文本和作品说明。原始模型、数据和课程框架可从相应上游获取。[Stanford CS336](https://cs336.stanford.edu/) · [A1 上游](https://github.com/stanford-cs336/assignment1-basics) · [A5 上游](https://github.com/stanford-cs336/assignment5-alignment) · [A1 上游许可](licenses/Stanford-A1.txt)

A1 的 TinyStories GPU 实验达到 1.6531，讲义目标为 1.45，未提交 leaderboard。A5 的四种子结果对应标准 on-policy GRPO。部分其他策略梯度变体已有实现，正式对照结果仍待补齐。公开版提供 GRPO 算法核心、SFT/DPO 训练入口和实验指标；历史 GRPO 实验使用的课程 grader、vLLM 服务与 GPU 调度环境见 A5 上游。全尺寸实验和 CPU 快速演示使用不同的模型与数据。
