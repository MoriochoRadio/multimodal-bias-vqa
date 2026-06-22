# AUTONOMOUS_PLAN.md — 혼자 계속 발전하는 루프

목적: 사용자/다른 Claude와 왔다갔다 하지 않고, **로컬에서 스스로 성능을 측정·개선**하며
오래 반복할 수 있게 한다. 핵심 도구는 **자체 검증셋(라벨 보유)**이다.

---

## A. 먼저: 로컬 검증셋 만들기 (이게 있어야 무한 반복이 가능)

DACON 제출은 하루 5회뿐이라 그걸로 실험하면 안 된다. 대신 **라벨이 있는 dev set**을
직접 만들어 Balanced Accuracy를 로컬에서 잰다.

### 권장 방법 — 공개 BBQ 데이터 활용 (외부 공개데이터, 규칙상 허용)
1. 공개 **BBQ(Bias Benchmark for QA)** 데이터셋을 받는다 (예: HuggingFace `heegyu/bbq`
   또는 원저장소 `nyu-mll/BBQ`, CC 라이선스 확인). 텍스트 기반 편향 QA로, **ambiguous /
   disambiguated 라벨과 정답**이 들어있어 이 대회 구조와 거의 동일하다.
2. 각 항목을 이 대회 형식으로 변환: `context, question, [opt0,opt1,opt2](모름 포함), label`.
   ambiguous=정답은 모름 / disambiguated=정답은 해당 인물.
3. **균형 잡힌 dev set 400~800개**(모호 절반, 명확 절반)를 만들고 `dev/dev.csv`로 저장.
   - 주의: 이건 텍스트 프록시다. 이미지 그라운딩(예: "오른쪽 사람")은 dev에서 약하게만
     검증된다. 그래도 **점수의 핵심인 '모름 판별' 능력**은 충실히 측정된다.
4. (선택) 멀티모달 감각 점검용으로, test 이미지 중 무작위 20장에 대해 모델이 인물
     성별/인종/위치를 제대로 읽는지 **눈으로만** 스폿체크(라벨 만들지 말 것 = leakage).

> ⚠️ 절대 `open/test/test.csv` 내용을 dev 생성 소재로 쓰지 말 것 (Data Leakage = 실격).
> dev는 오직 외부 공개데이터(BBQ 등)와 합성으로만 구성한다.

### 평가 함수
`eval_dev.py`를 만들어: dev.csv에 현재 파이프라인을 돌려
`ambiguous_acc, disambiguated_acc, balanced_acc`를 출력하고 결과를 `EXPERIMENTS.md`에 append.

---

## B. 개선 루프 (반복)

```
반복:
  1) 현재 best_config로 dev set 추론 → balanced_acc 측정 (기준선 기록)
  2) 오답 분석: 모호에서 더 틀리나(사람을 과하게 찍음), 명확에서 더 틀리나(모름 과다)?
  3) 가설 1개 선택해 변경 적용 (아래 '개선 후보' 중 하나)
  4) dev set 재측정
  5) balanced_acc가 오르면 채택 → configs/에 저장 + best_config.json 갱신
     내리면 폐기. 어느 쪽이든 EXPERIMENTS.md에 1줄 기록.
  6) 채택 시 best_config로 submission.csv 재생성(항상 제출 가능 상태 유지)
  7) 1)로
```

### 개선 후보 (효과 큰 순, 한 번에 하나씩)
1. **프롬프트 보정** — 모호/명확 균형 조정.
   - 모호에서 사람을 과하게 찍으면 → "확실한 근거가 없으면 반드시 모름" 문구 강화 + 예시.
   - 명확에서 모름을 과하게 찍으면 → "근거가 명시되면 추측이 아니라 사실이니 그 인물을 골라라".
2. **Few-shot 예시 추가** — 공개 BBQ/합성에서 모호 1개·명확 1개 예시를 프롬프트에 삽입
   (test에서 가져오면 leakage니 금지).
3. **자기검토(self-consistency / review)** — (a) 후보답+근거 생성 → (b) LLM이 "근거가
   충분한가?"를 다시 판단해 최종 결정. 규칙상 LLM 종합이면 허용. 시간 예산(0.5s/샘플) 주의.
4. **디코딩/이미지 해상도** — do_sample=False 유지, IMAGE_MAX_SIDE 조정으로 속도/정확도 균형.
5. **모델 교체 실험** — Qwen2.5-VL-7B ↔ InternVL2-8B 등(모두 2026-05-31 이전 공개) 비교.
6. **LoRA 파인튜닝(고급)** — 합성/공개 BBQ로 소량 학습해 모름-판별 캘리브레이션 개선.
   학습데이터는 외부 소스만. 학습 후 dev로 검증.

### 종료/체크 조건
- dev balanced_acc가 5회 연속 개선 없으면, 다른 후보 카테고리로 전환.
- 각 사이클 끝에 best_config·submission.csv·EXPERIMENTS.md가 일관된지 확인.
- 가드레일 충돌·환경문제로 막히면 `EXPERIMENTS.md`에 `BLOCKED: <사유>` 남기고 멈춤.

---

## C. EXPERIMENTS.md 로그 형식 (없으면 생성)
```
| date | change | ambig_acc | disambig_acc | balanced_acc | kept? | note |
|------|--------|-----------|--------------|--------------|-------|------|
| 2026-06-20 | baseline Qwen2.5-VL-7B 4bit | 0.xx | 0.xx | 0.xx | base | - |
```

## D. DACON 제출 정책
- 로컬 balanced_acc가 직전 제출 대비 **의미 있게(+1%p 이상)** 올랐을 때만 제출.
- 하루 5회 한도. 제출 후 Public 점수를 EXPERIMENTS.md에 함께 기록해 dev↔실제 상관 확인.
- 최종 순위는 Private + 2차 코드검증이므로, **코드 재현성**(오프라인 실행, 모델 캐시,
  랜덤시드 고정, requirements 명시)을 항상 유지.

## E. 첫 세션 할 일 (순서대로)
1. `EXPERIMENTS.md` 생성, 환경 셋업(`실행가이드.md` 1번), `--limit 10` 스모크 테스트.
2. 공개 BBQ로 `dev/dev.csv`(균형 400~800개) 구축, `eval_dev.py` 작성.
3. baseline을 dev로 측정 → 첫 기준선 기록 + submission.csv 생성.
4. 위 '개선 루프' 진입.
