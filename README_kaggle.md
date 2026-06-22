# Kaggle 전체추론(8,500개) — 최소 클릭 실행 가이드

best_config = **v6_7b** (Qwen2.5-VL-7B-Instruct 4bit, 프롬프트 v6 균형CoT, max_new_tokens=200).
로컬 dev(공개 BBQ 600, 텍스트프록시) **balanced_acc = 0.9233**. 본추론은 Kaggle GPU에서.

> ⚠️ repo의 기존 `submission.csv`는 **검증된 본추론 결과가 아님**(로컬은 ~160개에서 중단).
> 반드시 아래 절차로 Kaggle에서 7B v6 결과를 새로 생성해 제출할 것.

---

## 0. 준비물 (이 repo가 만들어 둠)
- `kaggle_code.zip` — 코드 묶음(`bias_pipeline.py`, `infer.py`, `best_config.json`, `configs/`).
- `kaggle_run.py` — 노트북에 붙여넣을 단일 셀 스크립트.
- `open/` — 대회 데이터(`test/test.csv` + `test/images/`).

## 1. 데이터셋 2개 업로드 (각 1회)
Kaggle → **Datasets → New Dataset** 로 아래 둘을 각각 만든다.

1. **코드 데이터셋**: `kaggle_code.zip` 업로드.
   - Kaggle이 zip을 자동 압축해제 → `bias_pipeline.py` 등이 데이터셋 루트에 풀림.
2. **데이터 데이터셋**: `open/` 폴더(test.csv + images) 업로드.
   - 폴더 구조 `open/test/test.csv`, `open/test/images/*.jpg` 유지.

## 2. 노트북 생성 & 입력 연결
- Kaggle → **Code → New Notebook**.
- 우측 **Settings**:
  - **Accelerator = GPU T4 x1** (또는 P100). 7B 4bit는 16GB에 통째로 들어감.
  - **Internet = On** (모델 가중치를 HF에서 1회 다운로드).
- 우측 **Add Input** 으로 위에서 만든 **코드 데이터셋**과 **데이터 데이터셋**을 둘 다 추가.

## 3. 실행 — Save & Run All (Commit) 백그라운드 모드
- `kaggle_run.py` 내용을 **셀에 통째로 붙여넣는다**.
- 우상단 **Save Version → Save & Run All (Commit)** 로 실행.
  → 브라우저를 꺼도 **백그라운드로 끝까지** 돌고, 로그와 Output(`submission.csv`)이 버전에 저장됨.
  → (대화식 Run 도 가능하나, 장시간 추론은 Commit 모드가 안전.)
- 경로(`/kaggle/input/<dataset>/...`)는 스크립트가 **자동 탐지**(슬러그 몰라도 됨).
  - 실패 시 스크립트 상단 `CODE_DIR` / `DATA_DIR` 만 직접 지정.
- 스크립트가 순서대로 수행:
  1. pip 설치(`transformers/accelerate/bitsandbytes/pillow/pandas`; torch는 Kaggle 기본).
  2. `/kaggle/input` 에서 `bias_pipeline.py`와 `test/test.csv` 자동 탐지.
  3. best_config(v6_7b, **max_new_tokens=96**)로 8,500개 추론 — **batch 4, `--resume`**, 부분저장 내장.
  4. **완주검증**: 행수==8500 / label∈{0,1,2} / NaN 0개 / sample_id가 test.csv와 정확히 일치(+중복).
  5. **`/kaggle/working/submission.csv`** 저장.

## 3-1. 속도 (중요 — 18s/sample 문제 해결됨)
원인은 ① `device_map="auto"` 의 **CPU 오프로드**, ② **T4에서 bf16 compute가 느림**.
코드를 다음과 같이 고쳐 해결:
- **전체 모델을 단일 GPU에 통째로 적재**(`device_map={"":0}`) → CPU 오프로드 제거.
- T4(Turing)는 bf16 미지원이라 **compute_dtype=fp16 자동 적용**(bf16 지원 GPU면 bf16).
- **max_new_tokens 200 → 96** (CoT 유지, dev 정확도 거의 동일).
- 로그에서 다음을 **반드시 확인**:
  - `[device] ✅ 모든 파라미터 GPU 상주(오프로드 없음)` ← CPU에 남으면 느림의 원인.
  - `[batch] ✅ BATCHED generate 동작: bs=4 ...` ← 배치가 실제로 묶였는지.
  - 진행률 `[N/8500] ... it/s (Xs/it) | eta ...` 가 **매 배치 실시간** 출력(목표 < 5s/it).

## 3-2. 7B가 그래도 느리면 → 3B 폴백(완주 보장)
`kaggle_run.py` 상단에서 한 줄만 바꾼다:
```python
CONFIG_NAME = "configs/v4_cot.json"   # 3B v4_cot — dev 0.848, 더 빠름
```
7B로 시작해 ETA가 12h를 넘으면 3B로 전환해 **일단 8500 완주**를 확보(점수는 다소↓).

## 4. 중단/재개 (커밋 시간초과·OOM 대비)
- 한 커밋(~9–12h)에 8500개를 못 끝내면, **노트북을 다시 Commit** → `--resume` 이
  이미 끝난 sample_id(예: 2000개)를 건너뛰고 이어서 채운다.
- 이전 부분결과를 이어받으려면: 이전 버전의 Output `submission.csv` 를 데이터셋으로 올려 Add Input 한 뒤
  `kaggle_run.py` 상단 `RESUME_FROM = "/kaggle/input/<prev>/submission.csv"` 지정.
- OOM이면 `BATCH = 4` → `2` 로 낮춰 재실행(부분결과 보존됨).

## 5. 다운로드 & DACON 제출
- 실행 후 버전의 **Output** 에서 `submission.csv` 다운로드.
- 완주검증 통과(✅) 확인 후 DACON 제출(하루 5회 한도 — 낭비 금지).
- 제출하면 Public 점수를 `EXPERIMENTS.md`에 기록 → 로컬 dev(0.923)와 실제 상관 추적.

## 재현성(2차 코드검증 대비)
- 외부 추론 API 미사용: 오픈소스 가중치(Qwen2.5-VL, 2025-01 공개)를 로컬 GPU에 직접 로드.
- 최종답은 LLM 생성 텍스트의 마지막 `Answer: N`을 파싱(룰 단독 결정 아님).
- `do_sample=False`(그리디) → 결정적 재현.
