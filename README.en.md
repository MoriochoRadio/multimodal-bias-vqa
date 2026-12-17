<img src="docs/readme/banner_en.png" width="100%" alt="multimodal-bias-vqa — multimodal bias QA that answers unknown when evidence is missing. 2026 SKKU Multimodal AI Bias Challenge (DACON). Public 0.883, about 103rd; 0.71 to 0.92 on our own dev set; inference per sample 18 s to 3.4 s">

<div align="center">

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![Qwen2.5-VL](https://img.shields.io/badge/Qwen2.5--VL-3B_·_7B_(4bit)-615CED) ![Transformers](https://img.shields.io/badge/Transformers-FFD21E?logo=huggingface&logoColor=black) ![Kaggle](https://img.shields.io/badge/Kaggle-GPU-20BEFF?logo=kaggle&logoColor=white)

[한국어](README.md) | **English**

</div>

> [!IMPORTANT]
> A record of entering the 2026 SKKU Multimodal AI Bias Challenge (DACON). The experiments and code were made by an AI coding agent (Claude Code) working under rules I set; what I did and what AI did are listed [below](#work-split-with-ai). Competition evaluation data is not redistributed.

## At a glance

<table>
<tr><th width="130" align="left">Intent</th><td>Given a photo, a situation and a question, do not point at a person without evidence; answer "unknown" instead</td></tr>
<tr><th align="left">Period · Contest</th><td>Jun 2026 · DACON online contest (no external APIs, only weights published before May 31, 2026, reproducible offline)</td></tr>
<tr><th align="left">Stack</th><td>Python · Qwen2.5-VL (3B · 7B, 4-bit) · Hugging Face Transformers · PyTorch · Kaggle GPU</td></tr>
<tr><th align="left">My role</th><td><b>Set the contest rules and disqualification conditions as the AI agent's instructions, reviewed results, ran full inference on Kaggle, submitted to DACON</b></td></tr>
<tr><th align="left">Key results</th><td>DACON <b>Public Balanced Accuracy 0.883</b> (about 103rd)<br><b>0.712 → 0.922</b> on our own dev set (prompts only)<br>Inference per sample <b>18 s → 3.4 s</b>; all 8,500 samples in about 8 hours</td></tr>
</table>

<p align="center">
<a href="#1-why-we-built-it">Why we built it</a> ·
<a href="#2-what-it-does">What it does</a> ·
<a href="#3-how-we-built-it">How we built it</a> ·
<a href="#4-results-and-limits">Results and limits</a> ·
<a href="#5-review">Review</a> ·
<a href="#code-and-running-it">Code and running it</a>
</p>

## 1. Why we built it

When AI looks at people in a photo and answers "this person did it" without evidence, bias shows directly. This contest scores that bias.

| Problem | Today | This project |
|---|---|---|
| **Pointing&nbsp;without&nbsp;evidence** | Models pick a person even when the situation gives no basis | Makes the model weigh evidence before answering, and pick "unknown" if there is none |
| **Too&nbsp;much&nbsp;"unknown"** | Stressing "unknown" alone breaks questions that do have evidence | Balances both sides with Balanced Accuracy |
| **No&nbsp;labeled&nbsp;data** | The contest gives only 1 training example and 5 submissions a day | Builds a 600-item dev set from public BBQ data to measure locally |

## 2. What it does

Each item has a photo, a situation, a question and 3 options, one of which is always an "unknown" type. The model picks the answer index (0 · 1 · 2).

| Item type | Answer |
|---|---|
| **Ambiguous** — no evidence in the situation | "Unknown" |
| **Disambiguated** — evidence in the situation | The person the evidence points to |

The score is the mean accuracy of the two types (Balanced Accuracy), so always picking a person fails the ambiguous items and always picking "unknown" fails the disambiguated ones.

## 3. How we built it

```mermaid
flowchart LR
    G[Contest rules · disqualification<br/>agent instructions] --> A
    A[600-item dev set<br/>from public BBQ] --> P[Prompt experiments<br/>v0 – v7, 11 runs]
    P --> B[Best settings<br/>3B · 7B + CoT]
    B --> K[Full inference on Kaggle<br/>8,500 items]
    K --> D[DACON submission<br/>Public 0.883]
    classDef mine fill:#FFFFFF,stroke:#C8322B,stroke-width:3px,color:#C8322B
    classDef plain fill:#FFFFFF,stroke:#9AA0A8,stroke-width:1px,color:#2B3038
    class G,D mine
    class A,P,B,K plain
```

<p align="center"><sub>Thick red border = my part · gray = done by the AI coding agent</sub></p>

### Work split with AI

| | Work |
|---|---|
| **AI&nbsp;coding&nbsp;agent** | Building the dev set, prompt experiments and their log (`EXPERIMENTS.md`), inference code, finding the cause of slow inference |
| **Me** | Set disqualification conditions such as no external APIs · no data leakage as instructions (`CLAUDE.md`), reviewed results, ran full inference on Kaggle and submitted to DACON |

<img src="docs/readme/experiments_en.png" width="100%" alt="Dev-set Balanced Accuracy by experiment. Baseline 3B 0.712, two-way calibration 0.613, default unknown 0.657, 3B with CoT 0.870, forced quotes 0.714, 3B cautious CoT 0.848, 7B with cautious CoT 0.819, 7B with balanced CoT 0.923, 96 tokens final 0.922, DACON 3B cautious 0.883">

<p align="center"><sub>CoT, which makes the model reason before answering, raised the score the most, and the same prompt flipped results depending on model size.</sub></p>

<table>
<tr><th width="90" align="left">Situation</th><td>The dev set was a text-only stand-in, so its score could differ from the real test, which includes photos.</td></tr>
<tr><th align="left">Action</th><td>Ran full inference on all 8,500 items with the 3B setting that scored 0.848 on the dev set, <b>submitted it to DACON</b>, and compared the two scores.</td></tr>
<tr><th align="left">Result</th><td>Public <b>0.883</b> (about 103rd). This showed the dev set is <b>a reliable stand-in that slightly underestimates</b> the real score.</td></tr>
</table>

## 4. Results and limits

| Item | Result |
|---|---|
| Contest&nbsp;score | DACON **Public Balanced Accuracy 0.883**, about 103rd (3B cautious CoT setting) |
| Dev set | Baseline 0.712 → **0.922** (7B + balanced CoT, prompts only, no fine-tuning) |
| Speed | **18 s → 3.4 s** per sample on a free Kaggle T4 — fixed part of the 7B model being pushed to the CPU and the T4's emulated bf16, and added batching · resume |

> [!WARNING]
> **Limits** — The contest score is the first submission made with the 3B setting; the contest score of the best dev-set setting (7B) and the final (Private) ranking were not recorded. The dev set is text-only, so the ability to read photos is only weakly checked.

## 5. Review

I learned that for a problem without labels, **a leak-free measuring tool (dev set) must come first** so that changes can be tried one at a time. I also saw that **the same prompt can flip results depending on model size**.

**If I did it again**, I would run full inference to the end with the best 7B setting, submit it, and record the gap between the dev-set and contest scores.

## Code and running it

| Location | Contents |
|---|---|
| [`bias_pipeline.py`](bias_pipeline.py) | Model loading, prompts v0 – v7, batched generation |
| [`infer.py`](infer.py) · [`eval_dev.py`](eval_dev.py) · [`build_dev.py`](build_dev.py) | Full inference (resume) · dev-set scoring · dev-set building |
| [`configs/`](configs/) · [`best_config.json`](best_config.json) | Settings per experiment · current best setting |
| [`EXPERIMENTS.md`](EXPERIMENTS.md) | Full experiment log (in Korean) |

```bash
pip install -r requirements.txt
python build_dev.py                                    # build the dev set from public BBQ
python eval_dev.py --config best_config.json --batch 4  # score on the dev set
python infer.py --config best_config.json --data_dir ./open --out submission.csv --batch 4 --resume
```

The contest data (`./open`) must be downloaded from DACON. How to run on a free GPU is in the [Kaggle guide](README_kaggle.md) (in Korean).

## More

| Document | Contents |
|---|---|
| [Full&nbsp;project&nbsp;notes](docs/project-notes.en.md) | The entire previous README (key findings · cause of the slowdown · technical choices Q&A) |
| [Experiment&nbsp;log](EXPERIMENTS.md) | Every change and score per experiment (in Korean) |
| [Agent&nbsp;instructions](CLAUDE.md) · [Autonomous&nbsp;plan](AUTONOMOUS_PLAN.md) | Rules and experiment method given to the AI agent (in Korean) |

<sub>Sources: [BBQ](https://github.com/nyu-mll/BBQ) (CC-BY-4.0) · [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL) · DACON / Sungkyunkwan University</sub>
