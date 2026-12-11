# 实验记录

## 预训练

两个模型均采用 4 层 Transformer，隐藏维度为 512，注意力头数为 16，上下文长度为 256，峰值学习率为 0.003。表中损失为第 5,000 步在验证集上采样计算的平均 token 交叉熵。[TinyStories 配置](pretraining/tinystories_config.json) · [OpenWebText 配置](pretraining/openwebtext_config.json)

| 数据集 | 词表大小 | Batch size | 训练 token 数 | 最终验证损失 |
| --- | ---: | ---: | ---: | ---: |
| [TinyStories](pretraining/tinystories.csv) | 10,000 | 128 | 163.84M | 1.6531 |
| [OpenWebText](pretraining/openwebtext.csv) | 32,000 | 64 | 81.92M | 4.2864 |

在 TinyStories 的 1,500 步消融实验中，使用 RMSNorm、学习率为 0.003 时，验证损失为 1.90。去掉 RMSNorm 后，同一学习率下训练发散。将学习率降到 0.0003 后，验证损失为 2.44。[实验汇总](pretraining/summary.csv) · [消融曲线](pretraining/ablation_val_loss.svg)

## 数学推理

在两张 A800 上用标准 on-policy GRPO 训练 OLMo-2-0425-1B。每步取 32 道题，每题采样 8 个回答，按组内相对奖励更新策略。每 10 步在 GSM8K 测试划分的前 1,024 题上评估。第 200 步时，种子 0 至 3 的平均奖励分别为 0.4873、0.5098、0.5020 和 0.4990。[配置](grpo/config.json) · [逐种子记录](grpo/standard_on_policy_eval_metrics.csv) · [学习率对照](grpo/learning_rate_summary.csv) · [提示词对照](grpo/prompt_summary.csv)

## 指令与偏好对齐

Llama 3.1 8B 先用安全增强的 UltraChat 单轮指令数据做 SFT，再用 49,078 个偏好样本做 DPO。[SFT 配置](preference/sft_config.json) · [DPO 配置](preference/dpo_config.json)

| 评测 | 样本数 | Base | SFT | DPO |
| --- | ---: | ---: | ---: | ---: |
| MMLU 准确率 | 14,042 | 58.10% | 61.23% | 61.09% |
| GSM8K 准确率 | 1,319 | 15.62% | 28.43% | 27.60% |
| SimpleSafetyTests 判为安全的比例 | 100 | 57% | 70% | 72% |
| AlpacaEval 长度校正胜率 | 805 | 1.94% | 4.99% | 5.06% |

SimpleSafetyTests 使用模型评分。AlpacaEval 以参考回答为对手，SFT 和 DPO 的原始胜率均为 2.48%。[评测指标](preference/benchmarks.csv) · [AlpacaEval 原始表](preference/leaderboard_lc_all.csv)
