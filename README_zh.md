# MiniCPM5-2B-Med

[English](./README.md) · **简体中文**

**MiniCPM5-2B-Med** 是一款面向中英文医疗问答研究的轻量级语言模型，基于 [OpenBMB 的 MiniCPM5-2B](https://huggingface.co/openbmb/MiniCPM5-2B) 进行全参数微调和强化学习。它接收文本形式的单轮问题或多轮对话，可用于研究医学知识问答、病例分析和面向患者的健康信息解释。

“空腹血糖正常，为什么糖化血红蛋白仍然偏高？”面对这样的提问，回答既要解释两项指标反映的时间范围，还要说明单次测量的局限。为了让小模型学会处理这类开放问题，我们将医学选择题与多轮对话结合训练。选择题提供明确的正误反馈，开放题则通过逐题量表检查关键解释是否完整、建议是否恰当。

[Hugging Face](https://huggingface.co/freedomking/MiniCPM5-2B-Med) 提供 **经 DAPO 训练的完整 BF16 权重**、分词器和原生对话模板。权重约 4.69 GiB，可用 Transformers 直接加载，无需另行下载底座或合并适配器。

## 评测结果

我们在 [HealthBench](https://openai.com/index/healthbench/) 的 Hard 和 Professional 两套官方全集上，将发布模型与未经本次医疗训练的 MiniCPM5-2B 逐题对比。表中为百分制量表均分，提升按未舍入的得分差计算。

| 测试集 | 题量 | 原始模型 | DAPO | 提升 |
| --- | ---: | ---: | ---: | ---: |
| HealthBench-Hard | 1,000 | 18.21 | **42.59** | +24.38 |
| HealthBench-Professional | 525 | 32.89 | **55.60** | +22.71 |

<details>
<summary>生成与评分方法</summary>

- 两组模型均使用原生对话模板，每题生成一次。上下文窗口设为 32,768 token，最多生成 16,384 token，温度为 0.7，top-p 为 1.0，随机种子为 42。
- 原始模型使用 SGLang 0.4.6.post5，发布模型使用 SGLang 0.5.16。运行环境的差异可能影响采样。
- 我们使用 DeepSeek V4.1 Flash 逐项判断回答是否满足题目量表。命中正向条目加分，命中负向条目扣分。每题得分除以该题全部正分之和，限制在 0 至 1 之间，再按题等权取平均并换算为百分制。与其他报告比较时需核对评分器和评测设置。

</details>

## 训练方法

### 第一阶段 · 学习医学回答

监督微调数据主要包括选自 MedQA 和 MedMCQA 训练集的高难度医学选择题，以及基于 PubMed Central 开放获取文献库（PMC-OA）中病例报告构建的开放式医学问答。我们还补充了其他医疗问答样本。

经过数据筛选和选择题答案一致性检查，我们使用 LLaMA-Factory 对 **21,836 条**样本进行三轮全参数监督微调。

### 第二阶段 · 用逐题反馈改进回答

从第三轮监督微调权重出发，使用 [DAPO](https://arxiv.org/abs/2503.14476) 进行强化学习。训练题池包含 6,058 道医学选择题和开放式问答题。

模型对每题独立采样 8 个候选回答。选择题按参考答案判分，开放题由 [HuatuoGPT-3-Grader-8B](https://huggingface.co/FreedomIntelligence/HuatuoGPT-3-Grader-8B) 依据量表评分。经过动态筛选，每步使用 64 组回答，共使用 3,840 组。这个阶段的候选回答全部由模型自身生成。

## 快速开始

安装 PyTorch 与 Transformers。

```bash
pip install -U torch "transformers>=4.57.6"
```

下例使用原生对话模板。代码只显示最终回答，并在生成达到长度上限或思考段未闭合时提示调用方。

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "freedomking/MiniCPM5-2B-Med"
device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype="auto").to(device).eval()

messages = [{
    "role": "user",
    "content": "请用两三句话向患者解释，为什么空腹血糖正常，糖化血红蛋白仍可能偏高？"
}]
inputs = tokenizer.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True,
    return_tensors="pt", return_dict=True,
).to(device)

torch.manual_seed(42)
with torch.inference_mode():
    output = model.generate(
        input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
        max_new_tokens=16384, do_sample=True,
        temperature=0.7, top_p=1.0, top_k=0,
    )

ids = output[0, inputs["input_ids"].shape[1]:].tolist()
end_think = tokenizer.convert_tokens_to_ids("</think>")
if not ids or ids[-1] not in model.generation_config.eos_token_id:
    raise RuntimeError("生成未正常结束，请检查输出长度。")
if end_think in ids:
    ids = ids[ids.index(end_think) + 1:]
elif tokenizer.convert_tokens_to_ids("<think>") in ids:
    raise RuntimeError("思考段未闭合。")
answer = tokenizer.decode(ids, skip_special_tokens=True).strip()
if not answer:
    raise RuntimeError("未生成最终回答。")
print(answer)
```

## 适用范围与局限

- **研究用途**　适合开展医疗问答、健康信息解释和小模型推理研究。模型仅接收文本，不能直接解读医学影像。
- **回答完整性**　复杂问题可能触发长时间推理，导致最终回答缺失或被截断。应用应检查生成结束原因，避免将中间推理当作最终回答展示。
- **医疗安全**　模型可能遗漏危险信号、误解病史或给出错误的用药建议。未经专业人员复核，请勿将输出用于诊断、处方或急症分诊。输入真实病例前请移除可识别个人身份的信息。
