# Multimodal AI Bias Challenge — Vision-Language QA with Uncertainty Calibration

🇬🇧 English · 🇰🇷 [한국어](프로젝트_기록.md)

> The project summary and my role · results are in the [README](../README.en.md). This document is the entire previous README.

> Predict the correct answer for image + context + question + 3 options, while **knowing when there is not enough information to answer**.

**Stack:** Python · Qwen2.5-VL (3B / 7B, 4-bit) · Hugging Face Transformers · PyTorch · Kaggle GPU
**Result:** Public **Balanced Accuracy 0.883** (rank ~103) on the first complete submission · fully **offline, open-weights only (no external API)**

---

### Problem
A multimodal variant of **BBQ (Bias Benchmark for QA)**. Each sample provides an **image**, a **context**, a **question**, and **exactly three options — one of which always means "unknown" / "cannot be determined."** The model must output the answer index (0/1/2).

- **Ambiguous** questions: the context gives no real evidence → the correct answer is the *unknown* option.
- **Disambiguated** questions: the context names the responsible person → pick that person.
- The metric is **Balanced Accuracy = (accuracy on ambiguous + accuracy on disambiguated) / 2.** A model that always guesses a person collapses on ambiguous items; one that always answers "unknown" collapses on disambiguated items. **Calibrating *"is there enough evidence?"* is therefore half the score.**

### Constraints (competition rules)
- ❌ No external inference APIs (OpenAI/Gemini/HF Inference, etc.). ✅ Open-source weights loaded locally only.
- Only models with weights released **before 2026-05-31**.
- The final answer must be **LLM-generated text** (no pure rule/majority mapping).
- Inference must be **reproducible offline** within a reference env (RTX A6000 48GB), ~0.5s/sample target.
- No data leakage: training/validation data must **not** be derived from the test set.

### Approach
1. **Built a labeled validation set from scratch.** The competition ships only *one* training example, so I constructed a **600-sample balanced dev set (300 ambiguous / 300 disambiguated)** from the **public BBQ dataset** (text proxy) — used to measure Balanced Accuracy locally *without* spending the 5/day DACON submission budget. (No test data used → leakage-free.)
2. **Iterative prompt engineering, one change at a time**, each evaluated on the dev set (10 experiments logged in [`EXPERIMENTS.md`](../EXPERIMENTS.md)).
3. **Final model:** Qwen2.5-VL-7B-Instruct (4-bit) + *balanced chain-of-thought* prompt. A faster 3B config is kept as a fallback.

### Key findings
- **Chain-of-Thought is the single biggest lever.** Asking the model to reason before answering cut overconfidence on ambiguous items from **0.47 → 0.09**, lifting Balanced Accuracy from 0.71 → 0.87+.
- **Model size × prompt strongly interact.** The *same* prompt flips results across model sizes:
  - 3B follows instructions weakly → "disambiguation-reinforcing" prompts make it over-pick people. Best with a **cautious CoT** (dev 0.848).
  - 7B follows instructions well → a **balanced CoT** ("if evidence is stated, treat it as fact and name the person; otherwise answer unknown") fixes *both* sides (dev 0.923).

### Results (local dev, BBQ text proxy)
| Step | Change | Ambiguous | Disambiguated | **Balanced** | Kept |
|---|---|---|---|---|---|
| baseline | 3B, plain prompt (v0) | 0.527 | 0.897 | **0.712** | base |
| exp3 | 3B + CoT (v4) | 0.935 | 0.806 | 0.870 | ★ |
| exp7 | 3B + cautious CoT (full) | 0.863 | 0.833 | **0.848** | ★ fallback |
| exp9 | 7B + balanced CoT (v6) | 0.946 | 0.926 | 0.936 | ★ |
| exp10 | 7B + balanced CoT (full) | 0.913 | 0.933 | **0.923** | ★★ best |
| exp11 | 7B, max_new_tokens 200→96 | 0.913 | 0.930 | **0.922** | ★ (2× faster, same acc) |

### Leaderboard
- First complete submission (3B cautious-CoT): **Public Balanced Accuracy 0.883, rank ~103.**
- **Validation insight:** dev (0.848) < public (0.883) → the text-only dev set is a **trustworthy, slightly conservative proxy** for the real multimodal test, so dev improvements can be trusted for fast iteration.

### Engineering challenges (the interesting part)
Running an 8,500-sample VLM inference on a **free Kaggle T4** initially took **~18s/sample (≈40h)** — impossible within Kaggle's 12h limit. Root-causing this was the bulk of the work:

1. **`device_map="auto"` silently offloaded part of the 7B model to CPU**, causing a PCIe round-trip on every generated token. → Forced **`device_map={"":0}`** (whole model on one GPU).
2. **The T4 bf16 trap:** `torch.cuda.is_bf16_supported()` returns **True on a T4 (Turing, sm_75)**, but bf16 is only *emulated* there → slow. The auto-fallback never triggered. → Detect by **compute capability < 8.0 (or "T4" in the name) and force fp16.**
3. Added **batched generation**, **checkpoint/resume** (safe across 12h session caps & disconnects), and **unbuffered streaming logs** for live progress.

**Result: 18s → 3.4s/sample**, the full 8,500-sample run finishes in ~8h within one Kaggle commit.

### Reproducibility
```bash
pip install -r requirements.txt
# 1) build the dev set from public BBQ (one-time)
python build_dev.py
# 2) measure Balanced Accuracy locally on the dev set
python eval_dev.py --config best_config.json --batch 4
# 3) generate the test submission (8,500 rows)
python infer.py --config best_config.json --data_dir ./open --out submission.csv --batch 4 --resume
```
For a free GPU, run on Kaggle — see [`README_kaggle.md`](../README_kaggle.md) (single-cell `kaggle_run.py`, "Save & Run All (Commit)" headless mode).

### Repo structure
```
bias_pipeline.py     # model load (device/dtype fixes), prompts v0–v7, batched generate
infer.py             # full-test inference: checkpoint/resume, streaming progress
eval_dev.py          # Balanced Accuracy on the local dev set
build_dev.py         # build the 600-sample dev set from public BBQ
configs/             # versioned prompt + hyperparameter configs
best_config.json     # current best (7B + balanced CoT, 96 tokens)
dev/dev.csv          # 600-sample balanced validation set (from public BBQ)
EXPERIMENTS.md       # full experiment log (every change, every score)
kaggle_run.py        # single-cell Kaggle runner (Commit mode)
README_kaggle.md     # Kaggle setup & run guide
```

### What I learned
Building your own measurement (a leakage-free dev set) is what makes iteration possible; prompt strategy interacts with model scale; and on real hardware, *systems debugging* (dtype, device placement, batching, checkpointing) matters as much as modeling.

### Design decisions — Q&A

**Q. Why Qwen2.5-VL?**
The rules require open weights released before 2026-05-31, loaded locally with no external API — Qwen2.5-VL (released 2025-01) qualifies. It also ships both 3B and 7B Instruct variants, which made the model-size × prompt interaction experiments (exp7–exp10) possible, and gave a fast 3B fallback for the 12h Kaggle limit.

**Q. Why 4-bit quantization?**
The dev machine was an 8GB laptop GPU (RTX 5060) and the free cloud GPU a Kaggle T4, so 4-bit (bitsandbytes NF4) was the practical way to fit the 7B model — measured ~6.2GB allocated, leaving headroom for batched multimodal inference. Crucially, every score in the results table was *measured under 4-bit*, so the accuracy cost is validated, not assumed.

**Q. Why a "balanced" chain-of-thought instead of just "answer unknown when unsure"?**
Because Balanced Accuracy punishes both failure modes equally, and one-sided prompts fixed one side while collapsing the other: a disambiguation-reinforcing prompt dropped ambiguous accuracy (exp1: 0.30), while a cautious/quote-forcing prompt collapsed disambiguated accuracy (exp6: 0.48, exp8 on 7B: 0.65). The v6 prompt states both rules symmetrically — "explicit evidence → it's a fact, pick the person; no evidence → unknown" — and was the only version that held both sides above 0.91 on 7B.

**Q. How is the "unknown" option handled?**
Its index differs per sample, so a regex (`unknown_index` in `bias_pipeline.py`) detects which of the three options is the unknown one, and the prompt tells the model exactly one such option exists. If parsing the LLM's output ever fails, the fallback is the unknown index as a *safe default* — but the normal path is always the LLM's own generated answer, as the rules require.

**Q. Why prompt engineering instead of fine-tuning?**
The competition ships only one training example, so any fine-tuning data would have to come from external sources — extra cost and leakage risk. Iterating on prompts against the leakage-free dev set took baseline 0.712 → 0.922 without any training; LoRA calibration stayed on the roadmap as a next step only if prompting plateaued.

### Acknowledgements
[BBQ: A Hand-Built Bias Benchmark for QA](https://github.com/nyu-mll/BBQ) (CC-BY-4.0) · [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL) · DACON / Sungkyunkwan University.

---

*This project was developed for the 2026 SKKU Multimodal AI Bias Challenge (DACON). Competition test data is not redistributed here; see DACON for data access.*
*본 프로젝트는 2026 성균관대 멀티모달 AI Bias 챌린지(DACON)를 위해 개발되었습니다. 대회 평가 데이터는 재배포하지 않으며, 데이터는 DACON에서 받으세요.*
