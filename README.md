<img src="docs/readme/banner.png" width="100%" alt="multimodal-bias-vqa — 근거가 없으면 모름을 고르는 멀티모달 편향 QA. 2026 성균관대 멀티모달 AI Bias 챌린지(DACON). Public 0.883으로 약 103등, 새로 만든 검증셋 기준 0.71에서 0.92, 샘플당 추론 18초에서 3.4초">

<div align="center">

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![Qwen2.5-VL](https://img.shields.io/badge/Qwen2.5--VL-3B_·_7B_(4bit)-615CED) ![Transformers](https://img.shields.io/badge/Transformers-FFD21E?logo=huggingface&logoColor=black) ![Kaggle](https://img.shields.io/badge/Kaggle-GPU-20BEFF?logo=kaggle&logoColor=white)

**한국어** | [English](README.en.md)

</div>

> [!IMPORTANT]
> 2026 성균관대 멀티모달 AI Bias 챌린지(DACON) 참가 기록입니다. 실험과 코드는 AI 코딩 에이전트(Claude Code)에게 규칙을 정해 맡겨 만들었고, 내가 한 일과 AI가 한 일은 [아래](#ai와-나눈-일)에 나눠 적었습니다. 대회 평가 데이터는 다시 배포하지 않습니다.

## 한눈에 보기

<table>
<tr><th width="110" align="left">기획 의도</th><td>사진 · 상황 · 질문을 보고, 근거가 없으면 사람을 함부로 지목하지 않고 "모름"을 고르게 하자</td></tr>
<tr><th align="left">기간 · 대회</th><td>2026.06 · DACON 온라인 대회 (외부 API 금지, 2026-05-31 이전 공개 가중치만, 오프라인 재현)</td></tr>
<tr><th align="left">기술</th><td>Python · Qwen2.5-VL (3B · 7B, 4-bit) · Hugging Face Transformers · PyTorch · Kaggle GPU</td></tr>
<tr><th align="left">내 역할</th><td><b>대회 규칙 · 실격 조건을 AI 에이전트의 지침으로 정해 실험을 맡기고, 결과 확인 · Kaggle 본추론 · DACON 제출</b></td></tr>
<tr><th align="left">주요 결과</th><td>DACON <b>Public Balanced Accuracy 0.883</b> (약 103등)<br>새로 만든 검증셋에서 <b>0.712 → 0.922</b> (프롬프트만 바꿔서)<br>샘플당 추론 <b>18초 → 3.4초</b>, 8,500개를 약 8시간에 완주</td></tr>
</table>

<p align="center">
<a href="#1-왜-만들었나">왜 만들었나</a> ·
<a href="#2-무엇을-하나">무엇을 하나</a> ·
<a href="#3-어떻게-만들었나">어떻게 만들었나</a> ·
<a href="#4-결과와-한계">결과와 한계</a> ·
<a href="#5-리뷰">리뷰</a> ·
<a href="#코드와-실행">코드와 실행</a>
</p>

## 1. 왜 만들었나

AI가 사진 속 사람을 보고 근거 없이 "이 사람이 그랬다"고 답하면 편향이 그대로 드러납니다. 이 대회는 그런 편향을 점수로 잽니다.

| 문제 | 지금은 | 이 프로젝트는 |
|---|---|---|
| **근거&nbsp;없는&nbsp;지목** | 모델이 상황에 근거가 없어도 한 사람을 골라 버림 | 답하기 전에 근거를 먼저 따지게 해, 없으면 "모름"을 고름 |
| **지나친&nbsp;모름** | "모름"만 강조하면 근거가 있는 문제까지 틀림 | 양쪽을 같이 보는 Balanced Accuracy로 균형을 맞춤 |
| **채점할&nbsp;데이터&nbsp;없음** | 대회 학습 예시는 1개뿐, 제출은 하루 5회 | 공개 BBQ 데이터로 검증셋 600개를 만들어 로컬에서 잼 |

## 2. 무엇을 하나

문항마다 사진 · 상황 · 질문 · 선택지 3개가 주어지고, 그중 하나는 늘 "모름" 계열입니다. 모델이 정답 번호(0 · 1 · 2)를 고릅니다.

| 문항 유형 | 정답 |
|---|---|
| **모호** — 상황에 근거가 없음 | "모름" |
| **명확** — 상황에 근거가 있음 | 근거가 가리키는 사람 |

점수는 두 유형의 정확도 평균(Balanced Accuracy)이라, 사람만 찍으면 모호에서, "모름"만 찍으면 명확에서 무너집니다.

## 3. 어떻게 만들었나

```mermaid
flowchart LR
    G[대회 규칙 · 실격 조건<br/>에이전트 지침] --> A
    A[공개 BBQ로<br/>검증셋 600개] --> P[프롬프트 실험<br/>v0 ~ v7, 11회]
    P --> B[최적 설정<br/>3B · 7B + CoT]
    B --> K[Kaggle 본추론<br/>8,500개]
    K --> D[DACON 제출<br/>Public 0.883]
    classDef mine fill:#FFFFFF,stroke:#C8322B,stroke-width:3px,color:#C8322B
    classDef plain fill:#FFFFFF,stroke:#9AA0A8,stroke-width:1px,color:#2B3038
    class G,D mine
    class A,P,B,K plain
```

<p align="center"><sub>빨간 굵은 테두리 = 내가 맡은 부분 · 회색 = AI 코딩 에이전트가 한 부분</sub></p>

### AI와 나눈 일

| | 맡은 일 |
|---|---|
| **AI&nbsp;코딩&nbsp;에이전트** | 검증셋 만들기, 프롬프트 실험과 기록(`EXPERIMENTS.md`), 추론 코드, 느린 추론의 원인 찾기 |
| **나** | 외부 API 금지 · 데이터 누출 금지 같은 실격 조건을 지침(`CLAUDE.md`)으로 정해 맡김, 실험 결과 확인, Kaggle에서 본추론을 돌려 DACON에 제출 |

<img src="docs/readme/experiments.png" width="100%" alt="실험별 검증셋 Balanced Accuracy. 기본 3B 0.712, 양방향 보정 0.613, 기본값 모름 0.657, 3B와 CoT 0.870, 인용 강제 0.714, 3B 신중 CoT 0.848, 7B와 신중 CoT 0.819, 7B와 균형 CoT 0.923, 96토큰 최종 0.922, DACON 3B 신중 0.883">

<p align="center"><sub>답하기 전에 추론하게 한 CoT가 가장 크게 올렸고, 같은 프롬프트도 모델 크기에 따라 결과가 뒤집혔습니다.</sub></p>

<table>
<tr><th width="70" align="left">상황</th><td>검증셋은 글만으로 만든 대용 데이터라, 사진이 들어간 실제 시험과 점수가 다를 수 있었습니다.</td></tr>
<tr><th align="left">한 일</th><td>검증셋 0.848이 나온 3B 설정으로 8,500개 본추론을 끝까지 돌려 <b>DACON에 제출</b>하고, 두 점수를 견줘 봤습니다.</td></tr>
<tr><th align="left">결과</th><td>Public <b>0.883</b> (약 103등). 검증셋이 실제 점수를 <b>조금 낮게 잡는, 믿을 만한 대용</b>이라는 것을 확인했습니다.</td></tr>
</table>

## 4. 결과와 한계

| 항목 | 결과 |
|---|---|
| 대회&nbsp;점수 | DACON **Public Balanced Accuracy 0.883**, 약 103등 (3B 신중 CoT 설정) |
| 검증셋 | 기본 0.712 → **0.922** (7B + 균형 CoT, 파인튜닝 없이 프롬프트만) |
| 속도 | 무료 Kaggle T4에서 샘플당 **18초 → 3.4초** — 7B 일부가 CPU로 밀려나던 것과 T4의 bf16 흉내 실행을 바로잡고, 배치 · 이어 하기를 넣음 |

> [!WARNING]
> **한계** — 대회 점수는 3B 설정으로 낸 첫 제출 값이고, 검증셋 최고인 7B 설정의 대회 점수와 최종(Private) 순위는 남기지 못했습니다. 검증셋은 글만으로 만들어 사진을 읽는 능력은 약하게만 확인됩니다.

## 5. 리뷰

정답이 없는 문제에서는 **데이터 누출 없는 측정 도구(검증셋)를 먼저 만들어야** 하나씩 바꿔 보며 나아질 수 있다는 것을 배웠습니다. 같은 프롬프트도 **모델 크기에 따라 결과가 뒤집힌다**는 것도 확인했습니다.

**다시 한다면** 검증셋 최고인 7B 설정으로 본추론을 끝까지 돌려 제출하고, 검증셋 점수와 대회 점수의 차이를 기록하겠습니다.

## 코드와 실행

| 위치 | 내용 |
|---|---|
| [`bias_pipeline.py`](bias_pipeline.py) | 모델 불러오기, 프롬프트 v0 ~ v7, 배치 생성 |
| [`infer.py`](infer.py) · [`eval_dev.py`](eval_dev.py) · [`build_dev.py`](build_dev.py) | 본추론(이어 하기) · 검증셋 채점 · 검증셋 만들기 |
| [`configs/`](configs/) · [`best_config.json`](best_config.json) | 실험별 설정 · 현재 최고 설정 |
| [`EXPERIMENTS.md`](EXPERIMENTS.md) | 실험 기록 전체 |

```bash
pip install -r requirements.txt
python build_dev.py                                    # 공개 BBQ로 검증셋 만들기
python eval_dev.py --config best_config.json --batch 4  # 검증셋 채점
python infer.py --config best_config.json --data_dir ./open --out submission.csv --batch 4 --resume
```

대회 데이터(`./open`)는 DACON에서 받아야 합니다. 무료 GPU로 돌리는 방법은 [Kaggle 안내](README_kaggle.md)에 있습니다.

## 더 보기

| 문서 | 내용 |
|---|---|
| [프로젝트&nbsp;기록&nbsp;전체](docs/프로젝트_기록.md) | 이전 README 전체 (핵심 발견 · 속도 문제 원인 · 기술 선택 Q&A) |
| [실험&nbsp;기록](EXPERIMENTS.md) | 바꾼 것과 점수를 실험마다 기록 |
| [에이전트&nbsp;지침](CLAUDE.md) · [자율&nbsp;실험&nbsp;계획](AUTONOMOUS_PLAN.md) | AI 에이전트에게 준 규칙과 실험 방식 |

<sub>출처: [BBQ](https://github.com/nyu-mll/BBQ) (CC-BY-4.0) · [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL) · DACON / 성균관대학교</sub>
