[![MiniCPM5-2B-Med · 中英文医疗推理模型](assets/banner.png)](https://huggingface.co/freedomking/MiniCPM5-2B-Med)

[English](README.md) · **简体中文** · [Hugging Face](https://huggingface.co/freedomking/MiniCPM5-2B-Med) · [评测结果](#评测结果) · [快速开始](#快速开始)

## MiniCPM5-2B-Med

**MiniCPM5-2B-Med** 是一款面向中英文医疗问答的轻量级语言模型。[FTP2026](https://github.com/FTP2026) 基于 [OpenBMB 的 MiniCPM5-2B](https://github.com/OpenBMB/MiniCPM) 进行了全参数监督微调和强化学习。

我们研究小模型如何回答两类医疗问题。选择题可以直接核对选项与参考答案。对于开放题，我们用逐题量表判断回答是否覆盖了关键细节、给出的建议是否恰当。

## 模型特点

- **医疗推理**　支持单轮和多轮对话，适合医学知识问答、病例分析和患者教育研究。
- **轻量模型**　约 25 亿参数，完整 BF16 权重约占 4.69 GiB。
- **直接加载**　使用 Transformers 即可从 Hugging Face 加载完整权重及原生对话模板。

## 最新动态

**2026 年 12 月 27 日** · 我们发布了首个基于 MiniCPM5 的医疗模型 [MiniCPM5-2B-Med](https://huggingface.co/freedomking/MiniCPM5-2B-Med)。

## 评测结果

我们在 [HealthBench](https://openai.com/index/healthbench/) 的 Hard 和 Professional 两套官方全集上对比了原始模型和医疗模型。

![医疗模型在 HealthBench-Hard 上提升 24.38 分，在 HealthBench-Professional 上提升 22.71 分。](assets/evaluation.png)

| 测试集 | 题量 | MiniCPM5-2B | MiniCPM5-2B-Med | 提升 |
| --- | ---: | ---: | ---: | ---: |
| HealthBench-Hard | 1,000 | 18.21 | **42.59** | +24.38 |
| HealthBench-Professional | 525 | 32.89 | **55.60** | +22.71 |

我们使用 DeepSeek V4.1 Flash 依据量表评分，结果按百分制报告。

## 训练方法

### 第一阶段 · 医疗监督微调

我们使用 [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) 对 21,836 条医疗样本进行三轮全参数微调，峰值学习率为 1e-5，上下文长度为 10,240 token。

### 第二阶段 · 强化学习

从第三轮微调权重出发，我们用 [DAPO](https://arxiv.org/abs/2503.14476) 在包含 6,058 道题的题池上训练。模型为每题生成 8 个回答。选择题按参考答案判分，开放题由 [HuatuoGPT-3-Grader-8B](https://huggingface.co/FreedomIntelligence/HuatuoGPT-3-Grader-8B) 依据逐题量表评分。训练启用动态采样，学习率为 1e-6，回答长度上限为 8,192 token。

## 快速开始

安装 PyTorch 和 Transformers。

```bash
pip install -U torch "transformers>=4.57.6"
```

从 Hugging Face 加载分词器和模型。

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "freedomking/MiniCPM5-2B-Med"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype="auto").eval()
```

[中文模型卡](https://huggingface.co/freedomking/MiniCPM5-2B-Med/blob/main/README_zh.md) 提供推理示例和回答完整性检查方法。

## 研究方向

我们关注小模型何时应该结束思考，为完整回答留出足够空间。其他研究方向包括医疗模型对齐、本地推理与医疗回答的可靠评测。

## 致谢

感谢 [MiniCPM](https://github.com/OpenBMB/MiniCPM)、[LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)、[HuatuoGPT-3](https://github.com/FreedomIntelligence/HuatuoGPT-3)、[SGLang](https://github.com/sgl-project/sglang) 和 [HealthBench](https://openai.com/index/healthbench/) 项目团队。

## 医疗安全

本模型仅供研究和教育使用，可能生成错误或不完整的回答。未经合格医疗专业人员复核，请勿将模型输出用于诊断、处方或急症分诊。
