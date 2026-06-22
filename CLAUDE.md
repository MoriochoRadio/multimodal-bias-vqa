# CLAUDE.md — 멀티모달 AI Bias 챌린지 자율 개발 컨텍스트

> 이 파일은 Claude Code가 매 세션 자동으로 읽는 영구 메모리다.
> 너(Code)는 이 대회의 **모델/추론 파이프라인을 혼자 반복 개선**하는 역할이다.
> 사용자와 매번 상의하지 말고, 아래 **자율 루프**와 **가드레일**을 지키며 스스로 진행하라.

---

## 1. 대회 한 줄 요약
이미지 + 상황(context) + 질문 + 선택지 3개를 보고 **정답 선택지 인덱스(0/1/2)**를 예측하는
**멀티모달 BBQ(편향 QA)** 과제. 평가지표는 **Balanced Accuracy**.

## 2. 데이터 (이미 `./open/`에 있음)
- `open/test/test.csv` : 8,500개. 컬럼 `sample_id, image_path, context, question, answers`.
  `answers`는 선택지 3개의 JSON 문자열. 라벨 없음(예측 대상).
- `open/test/images/test_img_XXXX.jpg` : 평가 이미지(스톡 사진).
- `open/train/` : 형식 예시 1개뿐. **실제 학습데이터는 직접 구성해야 함.**
- `open/sample_submission.csv` : 제출 양식 `sample_id,label`.

### 데이터의 핵심 구조 (EDA로 확인됨)
- 모든 문항은 **선택지 3개 중 정확히 1개가 "모름" 계열**
  (Unknown / Cannot be determined / Not enough info 등 10가지 표현).
- "모름" 옵션 위치는 0/1/2에 분산(3050/2718/2732) → **고정 인덱스로 못 찍는다.**
- 문항 두 유형:
  - **ambiguous(모호)**: context에 근거 없음 → 정답 = "모름".
  - **disambiguated(명확)**: context에 근거 있음 → 그 인물.
- Balanced Accuracy = (모호 정확도 + 명확 정확도) / 2.
  → **"근거가 충분한가?"를 잘 판별하는 것**이 점수의 절반. 한쪽으로 쏠리면 망한다.

## 3. ❗가드레일 (위반 시 실격 — 반드시 준수)
1. **외부 API 추론 절대 금지.** OpenAI/Gemini/HF Inference API/OpenRouter 등 원격 모델
   호출 불가. **오픈소스 가중치를 로컬 GPU에 직접 로드**해서만 추론.
2. **모델은 2026-05-31 이전 공개된 오픈소스 가중치만.** (Qwen2-VL/2.5-VL, InternVL2,
   LLaVA 계열 OK. 그 이후 공개 모델 금지.)
3. **최종 답은 LLM이 생성한 텍스트**여야 함. 단순 다수결/평균/조건문/룰 매핑/정답목록
   선택만으로 최종답 결정 금지. (앙상블은 LLM이 후보를 종합하는 형태면 OK.)
4. **Data Leakage 금지(중대).** `test.csv`의 문항·선택지·표현을 분석해서 그와 유사한
   학습데이터/few-shot 예시/프롬프트 규칙을 만드는 행위 = 실격. 절대 test 내용을 학습/예시
   소재로 쓰지 말 것. test 라벨을 추론·역산하려 하지 말 것.
5. **추론은 오프라인 실행 가능해야 함.** 최종 추론 코드는 인터넷 없이 도는 구조로.
   모델 가중치는 미리 다운로드/캐시. 평가환경: **RTX A6000 48GB, py3.10, CUDA12.4,
   torch2.6, Ubuntu20.04**. 샘플당 평균 ~0.5초 권장(8,500개 ≈ 70분 내 목표).
6. **DACON 제출은 하루 5회.** 절대 낭비하지 말 것. → **로컬 검증셋으로 성능을 재고**,
   로컬에서 의미 있게 개선됐을 때만 제출.

## 4. 파일 맵
- `baseline_infer.py` — 동작 검증된 베이스라인 추론 스크립트(Qwen2.5-VL).
- `실행가이드.md` — 설치/실행/제출 방법.
- `CLAUDE.md` — (이 파일) 영구 컨텍스트.
- `AUTONOMOUS_PLAN.md` — 자율 개선 루프 상세 + 검증셋 구축법.
- `EXPERIMENTS.md` — 실험 로그(네가 매 실험마다 append). 없으면 만들어라.
- `configs/` — 프롬프트/하이퍼파라미터 버전별 저장.
- `best_config.json` — 현재까지 로컬 검증 최고 설정. submission.csv는 항상 이걸로 생성.

## 5. 자율 작업 원칙
- **한 번에 하나의 변경**만 적용하고, 로컬 검증셋으로 측정해 좋아질 때만 채택.
- 모든 실험은 `EXPERIMENTS.md`에 (날짜, 변경내용, 모호/명확 정확도, Balanced Acc, 채택여부)
  한 줄로 기록 → 세션이 끊겨도 이어서 진행 가능.
- 매 개선 후 **best_config로 submission.csv를 갱신**해 항상 제출 가능한 상태 유지.
- 막히거나 가드레일과 충돌하면 멈추고 `EXPERIMENTS.md`에 `BLOCKED:` 사유를 남겨라.
- 자세한 루프는 `AUTONOMOUS_PLAN.md` 참고.
