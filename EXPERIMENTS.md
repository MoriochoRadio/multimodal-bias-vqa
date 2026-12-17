# EXPERIMENTS.md — 실험 로그

> dev = 공개 BBQ로 만든 로컬 검증셋(텍스트 프록시, 600개, ambig/disambig 300/300).
> balanced_acc = (ambig_acc + disambig_acc)/2. **로컬 dev가 의미있게 오를 때만 DACON 제출.**

## 현재 상태 (재개 시 여기부터)
- **best_config.json = v6_7b** (Qwen2.5-VL-**7B**-4bit, prompt v6=균형 CoT, **max_new_tokens=96**).
- **dev balanced_acc = 0.9217** (ambig 0.913 / disambig 0.930). baseline(0.7117) 대비 **+0.210**.
  (200토큰=0.9233과 동일수준, 속도 위해 96 채택. exp11.)
- 차선책(3B, 빠름): v4_cot = 0.8483. 7B 못 돌리는 환경의 fallback.
- 추론: `python eval_dev.py --config <cfg> --limit 0 [--batch N]` / 제출생성: `python infer.py --config best_config.json --batch N`.
- **배칭 동작 확인**: 3B batch=8 텍스트 1.5s/it, 7B batch=2 텍스트 3.8s/it, 이미지 OK. 정확도 보존.
- DACON 제출: **Kaggle 3B v4_cot(dev 0.848) 본추론본을 제출 → Public Balanced Accuracy 0.883 (약 103등).** 7B v6(dev 0.922) 본추론 · 제출은 하지 못함.

## 핵심 발견
- **CoT(추론 먼저)가 최대 레버**: 모호 상황 과확신(overconf 0.47→0.09)을 극적으로 줄임.
- **모델 크기 × 프롬프트 상호작용이 결정적**:
  - 3B는 지시추종이 약해 disambig 보강·인용강제를 주면 사람을 과하게 찍어 악화 → **신중 CoT(v4)** 최적(0.848).
  - 7B는 지시추종이 좋아 **균형 CoT(v6, "근거 명시되면 사실로 인물 / 없으면 모름")** 가 양쪽 다 잡음(0.923).
  - 같은 v4라도 7B는 과도신중해 disambig 붕괴(0.819) → 모델별 프롬프트 매칭 필요.

## 환경 메모
- 로컬 GPU: **RTX 5060 Laptop 8GB** (Blackwell sm_120) — 개발/dev측정용. (CLAUDE.md엔 4060 표기)
- torch 2.11.0+cu128 / transformers 5.12.1 / bitsandbytes 0.49.2 / torchvision 0.26+cu128.
- 최종 평가환경: RTX A6000 48GB / py3.10 / torch2.6 / cu12.4 (오프라인). 8500개 본추론은 A6000/Colab/Kaggle.
- 모델: Qwen2.5-VL (2025-01 공개 → 규칙 OK). 가중치 HF 캐시됨.

## 결과 표
| date | change | ambig | disambig | balanced | kept? | note |
|------|--------|-------|----------|----------|-------|------|
| 06-20 | **baseline** v0 3B-4bit prompt=v0 (full600) | 0.5267 | 0.8967 | **0.7117** | base | overconf=0.47 |
| 06-20 | exp1 v1(양방향 캘리브) full600 | 0.2967 | 0.9300 | 0.6133 | ✗ | overconf 0.70 악화 |
| 06-20 | exp2 v3(default-unknown) full600 | 0.3967 | 0.9167 | 0.6567 | ✗ | 긴 프롬프트 역효과 |
| 06-20 | exp3 v4(CoT 200tok) *200스크린* | 0.9348 | 0.8056 | 0.8702 | ★ | +0.16, 7.8s/it |
| 06-20 | exp4 v5(짧은CoT 64tok) *200스크린* | 0.8043 | 0.8519 | 0.8281 | △ | 4.1s/it |
| 06-20 | exp5 v6(CoT+disambig보강) *200스크린* | 0.7174 | 0.8611 | 0.7893 | ✗ | 보강이 과확신 키움 |
| 06-20 | exp6 v7(CoT+인용강제) *200스크린* | 0.9457 | 0.4815 | 0.7136 | ✗ | disambig 붕괴 |
| 06-20 | exp7 v4(신중CoT) 3B full600 확정 | 0.8633 | 0.8333 | 0.8483 | ★ | 3B best (fallback) |
| 06-20 | exp8 v4_7b(7B+v4 CoT) *200스크린* | 0.9891 | 0.6481 | 0.8186 | ✗ | 7B 과도신중, disambig붕괴 |
| 06-20 | exp9 v6_7b(7B+v6 균형CoT) *200스크린* | 0.9457 | 0.9259 | 0.9358 | ★ | 완벽균형! 3B v4 상회 |
| 06-20 | **exp10 v6_7b(7B+v6) full600 확정** | 0.9133 | 0.9333 | **0.9233** | ★★채택 | 신규 best. baseline+0.212 |
| 06-21 | **exp11 v6_7b max_new_tokens 200→96** full600 | 0.9133 | 0.9300 | **0.9217** | ★채택 | 속도↑(토큰절반), 정확도 -0.0016(동일수준). best_config 갱신 |

## TODO / 다음 후보
- [정정] **submission.csv 전체추론은 미완료**. (이전 기록의 "3B v4 로컬 완주 8500개"는 **오기** —
  실제로는 **~160개에서 중단**됨. 발열/시간 문제로 로컬 노트북 전체추론을 끝까지 못 돌림.)
  → 현재 repo의 submission.csv 8500행은 **검증된 본추론 결과가 아님**(부분/플레이스홀더 혼재 가능).
     제출 전 반드시 Kaggle에서 7B v6로 재생성할 것.
- [진행] **Kaggle 본추론 준비 완료**: `kaggle_code.zip`(코드 묶음) + `kaggle_run.py`(노트북 셀)
  + `README_kaggle.md`(업로드/실행 순서). best_config=v6_7b, batch 4, --resume, 완주검증 포함.
- [ ] **Kaggle에서 7B v6로 8500개 본추론 실행** → /kaggle/working/submission.csv 다운로드.
- [x] DACON 제출: 3B v4_cot 본추론본으로 제출, Public 0.883 (dev 0.848보다 높음 → dev가 실제 점수를 조금 낮게 잡음). 7B v6(dev 0.923) 제출은 못 함.
      제출 후 Public 점수 기록 → dev↔실제 상관 확인.
- [ ] (후보) few-shot CoT(공개 BBQ), self-consistency(다중샘플 종합), image_max_side·batch 튜닝, 7B bf16(A6000).

## 세션1 종료 메모 (2026-06-20)
- E.1~E.4 완료. dev 기준선 0.7117 → 최고 0.9233(7B v6, +0.212).
- 산출물: bias_pipeline.py(프롬프트 v0~v7, 배치, resume), eval_dev.py, infer.py(체크포인트/resume),
  build_dev.py, dev/dev.csv(600), configs/*, best_config.json(=v6_7b), requirements.txt.
- 본추론(8500) 미완료: 로컬 전체추론은 ~160개에서 중단. 7B v6 본추론은 클라우드(Kaggle)에서 수행 예정.

## 세션2 메모 (2026-06-21)
- EXPERIMENTS의 "8500 완주" 오기 정정(실제 ~160개 중단). repo의 submission.csv는 미검증 → 재생성 필요.
- Kaggle 최소클릭 본추론 준비물 작성: `kaggle_code.zip`, `kaggle_run.py`(단일 셀), `README_kaggle.md`.
  best_config=v6_7b, batch 4, --resume, 저장=/kaggle/working/submission.csv, 완주검증(행수/라벨/NaN/sample_id) 포함.

### Kaggle 7B 18s/sample 느림 → 원인규명 & 수정 (2026-06-21)
- **원인①: device_map="auto" CPU 오프로드** — 7B 일부가 CPU로 빠져 generate 매스텝 PCIe 왕복 → 치명적 느림.
- **원인②: T4(Turing) bf16 미지원** — compute_dtype=bf16이 에뮬레이션돼 느림.
- **수정**(bias_pipeline.load_model):
  - `device_map={"":0}` 기본화 → 전체를 단일 GPU에 통째 적재(오프로드 0). config로 "auto" 오버라이드 가능.
  - compute_dtype: `is_bf16_supported()`면 bf16, 아니면 **fp16 자동**(T4 대응).
  - 진단 print 추가: `_report_devices()`가 param 디바이스 분포·오프로드 경고·GPU mem 출력.
- **배치 확인**: predict_batch에 1회 로그 `[batch] bs=N input_ids=(N,L)` → 실제 묶임 검증(로컬 bs=2 확인).
- **진행률 실시간화**: infer.py 매 배치 `[N/8500] it/s (s/it) ETA` flush 출력. kaggle_run은 `python -u`+PYTHONUNBUFFERED.
- **max_new_tokens 200→96**(exp11): dev 0.9217(≈0.9233), 생성토큰 절반 → 속도↑.
- **3B 폴백**: 7B가 12h 완주 불안하면 kaggle_run의 CONFIG_NAME="configs/v4_cot.json"(dev 0.848, 빠름).
- **Windows 콘솔 cp949 이모지 크래시** 방지: bias_pipeline에서 stdout/stderr utf-8 reconfigure(Kaggle 무영향).
- 로컬(5060 8GB) 측정: 오프로드 0, mem 6.24GB, 텍스트 batch2 3.54s/it. 실제 T4 멀티모달 s/it는 Kaggle 로그로 확인 필요.
- ⚠️ 미측정: T4에서 fp16+{"":0}+batch4 멀티모달 실제 s/it(<5 목표). Kaggle 첫 커밋 로그의 it/s로 검증 후,
  여전히 느리면 image_max_side↓ 또는 batch↑ 또는 3B 폴백.

### Kaggle 1차 시도 결과 & 재수정 (2026-06-22)
- **Kaggle 로그: 여전히 17s/sample, ETA 40h** → 12h 커밋 내 완주 불가.
- **원인 확정**: `[device] gpu=Tesla T4 bf16_supported=True` — **is_bf16_supported()가 T4에서 True를 반환**해
  fp16 전환이 안 걸림. T4=sm_75(Turing)는 bf16 **네이티브 미지원**(에뮬레이션)이라 그대로 느렸음.
- **수정①(dtype 판정)**: is_bf16_supported() 불신. **compute capability < 8.0 또는 GPU명에 'T4' 포함이면
  무조건 fp16 강제**. 로그에 `[dtype] ... → compute_dtype=float16` 뜨는지 확인.
- **수정②(첫 완주 확보)**: kaggle_run의 CONFIG_NAME="configs/v4_cot.json"(**3B, dev 0.848**)로 전환.
  3B+fp16이면 T4 12h 내 안전 완주. (7B fp16본은 고쳤으나 T4 완주시간 빠듯 → 완주 후 여유시 재커밋.)
- **수정③**: kaggle_code.zip 재빌드(13파일).
- 다음: Kaggle 로그에서 `compute_dtype=float16` 확인 + 3B s/it<5 확인 → 완주 → DACON 제출.
  이후 시간 여유 생기면 7B(fp16)로 재커밋해 고득점본 갱신 시도.
