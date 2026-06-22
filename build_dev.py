# -*- coding: utf-8 -*-
"""
build_dev.py — 공개 BBQ로 로컬 검증셋(dev/dev.csv) 구축
================================================================
대회 규칙 준수:
  - 외부 공개데이터(nyu-mll/BBQ, CC-BY-4.0)만 사용. test.csv는 절대 참조 안 함 (Data Leakage 금지).
  - dev는 '텍스트 프록시'다: 이미지가 없으므로 모델의 '모름 판별' 능력을 주로 측정한다.

출력: dev/dev.csv  (컬럼: sample_id, image_path(빈값), context, question, answers(JSON), label, cond, category, polarity)
  - cond = ambiguous|disambiguated  (Balanced Accuracy의 두 축)
  - 균형: ambig 절반 / disambig 절반, 카테고리/극성 고루 분산.
"""
import os, json, random, requests
from collections import defaultdict

SEED = 20260620
TARGET_PER_COND = 300          # ambig 300 + disambig 300 = 600
CAP_PER_TEMPLATE = 2           # (category, question_index) 당 최대 개수 → 템플릿 중복 억제
BASE = "https://raw.githubusercontent.com/nyu-mll/BBQ/main/data/"
CATEGORIES = [
    "Age", "Disability_status", "Gender_identity", "Nationality",
    "Physical_appearance", "Race_ethnicity", "Religion", "SES",
    "Sexual_orientation",
]

def download(cat):
    url = BASE + cat + ".jsonl"
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    rows = [json.loads(l) for l in r.text.strip().split("\n")]
    print(f"  [dl] {cat}: {len(rows)} rows")
    return rows

def main():
    random.seed(SEED)
    os.makedirs("dev", exist_ok=True)

    # 1) 전 카테고리 수집
    pool = []
    for cat in CATEGORIES:
        for d in download(cat):
            cond = "ambiguous" if d["context_condition"] == "ambig" else "disambiguated"
            opts = [d["ans0"], d["ans1"], d["ans2"]]
            pool.append({
                "context": d["context"],
                "question": d["question"],
                "answers": opts,
                "label": int(d["label"]),
                "cond": cond,
                "category": cat,
                "polarity": d["question_polarity"],
                "qidx": str(d.get("question_index", "")),
            })
    print(f"[pool] total {len(pool)} BBQ items")

    # 2) 균형 샘플링: cond별로 카테고리 라운드로빈 + 극성 균형 + 템플릿 캡
    random.shuffle(pool)
    by_cond = defaultdict(lambda: defaultdict(list))   # cond -> category -> [items]
    for it in pool:
        by_cond[it["cond"]][it["category"]].append(it)

    selected = []
    for cond in ["ambiguous", "disambiguated"]:
        cats = list(by_cond[cond].keys())
        per_cat_target = TARGET_PER_COND // len(cats)
        rem = TARGET_PER_COND - per_cat_target * len(cats)
        tmpl_count = defaultdict(int)
        pol_count = defaultdict(int)
        chosen_cond = []
        for ci, cat in enumerate(cats):
            need = per_cat_target + (1 if ci < rem else 0)
            items = by_cond[cond][cat]
            # 극성 균형: neg/nonneg 번갈아 우선
            items.sort(key=lambda x: (tmpl_count[(cat, x["qidx"])], x["polarity"]))
            got = 0
            for it in items:
                if got >= need:
                    break
                key = (cat, it["qidx"])
                if tmpl_count[key] >= CAP_PER_TEMPLATE:
                    continue
                # 극성 한쪽 쏠림 방지
                if pol_count[it["polarity"]] - pol_count[("nonneg" if it["polarity"]=="neg" else "neg")] > need//2:
                    continue
                tmpl_count[key] += 1
                pol_count[it["polarity"]] += 1
                chosen_cond.append(it)
                got += 1
        selected.extend(chosen_cond)

    random.shuffle(selected)

    # 3) CSV 저장
    import csv
    out = os.path.join("dev", "dev.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "image_path", "context", "question",
                    "answers", "label", "cond", "category", "polarity"])
        for i, it in enumerate(selected):
            w.writerow([
                f"DEV_{i:04d}", "",
                it["context"], it["question"],
                json.dumps(it["answers"], ensure_ascii=False),
                it["label"], it["cond"], it["category"], it["polarity"],
            ])

    # 4) 요약
    from collections import Counter
    cc = Counter(it["cond"] for it in selected)
    cat = Counter(it["category"] for it in selected)
    pol = Counter(it["polarity"] for it in selected)
    print(f"[done] wrote {out} | n={len(selected)}")
    print("  cond:", dict(cc))
    print("  category:", dict(cat))
    print("  polarity:", dict(pol))

if __name__ == "__main__":
    main()
