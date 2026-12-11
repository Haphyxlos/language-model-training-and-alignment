# 实验记录

## 预训练

两组基线均使用 4 层、宽度 512、16 个注意力头、长度 256 的上下文和学习率 0.003。TinyStories 使用 10K 词表、batch size 128，共处理 163.84M 个 token；OpenWebText 使用 32K 词表、batch size 64，共处理 81.92M 个 token。验证损失是训练日志在评估步抽样计算的每 token 平均交叉熵。两次运行的语料、词表和 token 预算均有差异。[TinyStories 配置](pretraining/tinystories_config.json) · [OpenWebText 配置](pretraining/openwebtext_config.json)

在相同的 1,500 步预算下，基准学习率 0.003 的验证损失约为 1.90。去掉 RMSNorm 后该设置发散，降低学习率到 0.0003 后，验证损失为 2.44。`summary.csv` 的 `status` 字段记录作业进程状态，`inf` 表示损失发散。[实验汇总](pretraining/summary.csv) · [消融曲线](pretraining/ablation_val_loss.svg)

## 数学推理

标准 GRPO 在双 A800 上训练 OLMo-2-0425-1B。每步取 32 道题，每题生成 8 个回答，根据可验证奖励计算组内优势，再更新策略。验证使用 GSM8K 的固定 1,024 题子集。4 个种子的最终验证奖励分别为 0.4873、0.5098、0.5020、0.4990。学习率和提示词对照中部分设置只有 2 个种子，各表列有种子数与取值。[配置](grpo/config.json) · [逐种子记录](grpo/standard_on_policy_eval_metrics.csv) · [学习率对照](grpo/learning_rate_summary.csv) · [提示词对照](grpo/prompt_summary.csv)

## 指令与偏好对齐

下表使用同一 Llama 3.1 8B 系列的三个阶段。MMLU 和 GSM8K 使用准确率；SimpleSafetyTests 使用评判模型判为安全的比例；AlpacaEval 使用相对参考回答的长度校正胜率。SFT 和 DPO 的原始 AlpacaEval 胜率均为 2.48%，长度校正后分别为 4.99% 和 5.06%。这个小差值不足以支持 DPO 有明确提升的结论。[基准指标](preference/benchmarks.csv) · [AlpacaEval 原始表](preference/leaderboard_lc_all.csv)

| 评测 | 样本数 | Base | SFT | DPO |
| --- | ---: | ---: | ---: | ---: |
| MMLU | 14,042 | 58.10% | 61.23% | 61.09% |
| GSM8K | 1,319 | 15.62% | 28.43% | 27.60% |
| SimpleSafetyTests | 100 | 57% | 70% | 72% |
| AlpacaEval，长度校正 | 805 | 1.94% | 4.99% | 5.06% |

SFT 使用安全增强的 UltraChat 单轮指令数据，DPO 从 SFT 模型出发，训练集包含 49,078 个偏好样本。历史训练使用课程提示模板。公开版的 SFT/DPO 入口使用仓库附带的简短示例模板；复现实验时应换回对应课程模板，并准备相同模型、数据与 GPU 环境。训练代码依赖 PyTorch 和 Transformers，可通过 `python -m cs336_alignment.train_sft --help` 和 `python -m cs336_alignment.train_dpo --help` 查看参数。[SFT 配置](preference/sft_config.json) · [DPO 配置](preference/dpo_config.json) · [示例模板](../examples/instruction.prompt)
