# MiniCPM5-2B-Med

**English** · [简体中文](./README_zh.md)

**MiniCPM5-2B-Med** is a compact language model for medical question answering in English and Chinese. We adapted [OpenBMB’s MiniCPM5-2B](https://huggingface.co/openbmb/MiniCPM5-2B) through full-parameter supervised fine-tuning and reinforcement learning. The model accepts single questions and multi-turn text conversations. It supports research on medical knowledge, clinical case analysis, and patient education.

*Why might my HbA1c be high if my fasting blood glucose is normal?* A useful answer explains what time period each test reflects and why a single measurement gives an incomplete picture. To teach the model to handle questions like this, we combined medical multiple-choice questions with multi-turn conversations. Answer keys give direct feedback on correctness. For open-ended questions, individual rubrics check whether the response covers key points and offers appropriate guidance.

[Hugging Face](https://huggingface.co/freedomking/MiniCPM5-2B-Med) hosts the **full BF16 weights after DAPO training**, the tokenizer, and the native chat template. The weights occupy about 4.69 GiB. Transformers can load them directly without a separate download of the original model or an adapter merge.

## Evaluation

We compared the DAPO model with the original MiniCPM5-2B on every question in the official [HealthBench](https://openai.com/index/healthbench/) Hard and Professional sets. Scores are mean rubric scores on a 0–100 scale. We calculated gains in points before rounding.

| Benchmark | Questions | Original | DAPO | Gain |
| --- | ---: | ---: | ---: | ---: |
| HealthBench-Hard | 1,000 | 18.21 | **42.59** | +24.38 |
| HealthBench-Professional | 525 | 32.89 | **55.60** | +22.71 |

<details>
<summary>Generation and scoring</summary>

- Each model generated one response per question using its native chat template. We used a 32,768-token context window, a maximum of 16,384 new tokens, temperature 0.7, top-p 1.0, and random seed 42.
- We ran the original model with SGLang 0.4.6.post5 and the DAPO model with SGLang 0.5.16. Differences in runtime environments can affect sampling.
- DeepSeek V4.1 Flash judged each response against each criterion in the question’s rubric. We added points for positive criteria met and subtracted penalties for negative criteria triggered. For each question, we divided the score by the sum of all possible positive points and clipped the result to the range [0, 1]. We then averaged the scores with equal weight per question and multiplied by 100. When comparing results across reports, check which grader and evaluation settings each report used.

</details>

## Training

### Stage 1 · Supervised fine-tuning

The main sources of supervised examples were challenging multiple-choice questions from the MedQA and MedMCQA training sets and open-ended questions based on case reports from the PubMed Central Open Access Subset (PMC-OA). We supplemented these with additional medical question-answer pairs.

After filtering the data and checking that multiple-choice responses agreed with the answer keys, we used LLaMA-Factory to fine-tune all model parameters for three epochs on **21,836 examples**.

### Stage 2 · Reinforcement learning with question-specific feedback

Starting from the third-epoch checkpoint, we applied [DAPO](https://arxiv.org/abs/2503.14476) to a pool of 6,058 multiple-choice and open-ended medical questions.

The model independently generated 8 candidate responses per question. We scored multiple-choice responses against the answer keys and used [HuatuoGPT-3-Grader-8B](https://huggingface.co/FreedomIntelligence/HuatuoGPT-3-Grader-8B) to evaluate open-ended responses against their rubrics. After dynamic filtering, we used 64 response groups per update and 3,840 groups in total. The model generated all candidates in this stage.

## Quickstart

Install PyTorch and Transformers.

```bash
pip install -U torch "transformers>=4.57.6"
```

This example uses the native chat template and prints only the final answer. It raises an error if generation stops without an end token, the reasoning block remains open, or the final answer is empty.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "freedomking/MiniCPM5-2B-Med"
device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype="auto").to(device).eval()

messages = [{
    "role": "user",
    "content": "In two or three sentences, explain to a patient why HbA1c can be high even when fasting blood glucose is normal."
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
    raise RuntimeError("Generation stopped without an end token. Check the output length.")
if end_think in ids:
    ids = ids[ids.index(end_think) + 1:]
elif tokenizer.convert_tokens_to_ids("<think>") in ids:
    raise RuntimeError("The reasoning block is incomplete.")
answer = tokenizer.decode(ids, skip_special_tokens=True).strip()
if not answer:
    raise RuntimeError("The model did not produce a final answer.")
print(answer)
```

## Intended use and limitations

- **Research use** — The model supports research on medical question answering, patient education, and reasoning in small language models. It accepts text only and cannot interpret medical images directly.
- **Incomplete answers** — Complex questions can lead to lengthy reasoning that leaves too little room for a final answer. Applications should check how generation ended and keep intermediate reasoning out of patient-facing responses.
- **Medical safety** — The model may miss warning signs, misinterpret a medical history, or suggest inappropriate medication. Diagnosis, prescribing, and emergency triage require review by a qualified healthcare professional. Remove identifying information before entering real patient cases.
