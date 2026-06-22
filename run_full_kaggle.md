# 전체 추론(8,500개) — Kaggle/Colab 실행 가이드

로컬 5060(8GB)은 **dev 측정·개발 전용**(실행가이드: 노트북 전체추론은 발열로 비추).
**최고 점수 submission**은 T4(16GB)+/A6000에서 `best_config(7B v6)`로 생성한다.

## best_config = v6_7b
- 모델: `Qwen/Qwen2.5-VL-7B-Instruct` (4bit), 프롬프트 v6(균형 CoT), max_new_tokens=200.
- 로컬 dev(공개 BBQ 600, 텍스트프록시) **balanced_acc = 0.9233** (ambig 0.913 / disambig 0.933).
- 3B 차선책(v4_cot)은 dev 0.8483 — 7B 못 돌리는 환경의 fallback.

## 준비물(업로드/클론)
- `open/` (test.csv + images)
- `bias_pipeline.py`, `infer.py`, `best_config.json`, `configs/`

## 설치 (Kaggle/Colab)
```bash
pip install -U "transformers>=4.49" accelerate qwen-vl-utils pillow pandas bitsandbytes
# torch는 Kaggle/Colab에 CUDA 포함 설치됨. (5050/5060 등 Blackwell 로컬은 cu128 torch 필요)
```

## 실행 (best_config = 7B v6)
```bash
# T4(16GB): 7B 4bit, batch 4~8 권장. 중단돼도 --resume으로 이어서.
python infer.py --config best_config.json --data_dir ./open --out submission.csv --batch 4 --resume
```
- 진행률/ETA/부분저장(flush)이 출력됨. `submission.csv`는 80개마다 갱신 → 세션 끊겨도 안전.
- A6000 48GB면 7B를 bf16(비양자화)로 올리고 batch를 키우면 더 빠름(best_config의 "load_4bit": false로).
- 완료 후 label 분포가 0/1/2에 고루 퍼지는지 확인.

## resume 사용법(중요)
- 세션이 끊기거나 OOM이 나면, **같은 명령에 `--resume`만 유지**해 재실행 → 이미 끝난 sample_id는 건너뜀.
- OOM이면 `--batch`를 낮춰 재실행(예: 4→2). 부분결과(submission.csv)는 보존됨.

## DACON 제출
- `submission.csv`를 업로드(하루 5회 한도). UTF-8(스크립트 자동).
- 제출 시 Public 점수를 EXPERIMENTS.md에 기록 → 로컬 dev(0.923)와 실제 상관 추적.

## 재현성(2차 코드검증 대비)
- 외부 API 미사용(오픈소스 가중치 로컬 로드). 모델 가중치 미리 캐시 → 오프라인 실행.
- do_sample=False(그리디) → 결정적. CoT 출력의 마지막 'Answer: N'을 파싱(LLM 생성 텍스트가 최종답).
- requirements는 위 설치 명령 그대로.
