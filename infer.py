# -*- coding: utf-8 -*-
"""
infer.py — best_config로 test 전체 추론 → submission.csv 생성 (멀티모달, 이미지 사용)
=====================================================================
오프라인 재현 가능. 모델 가중치는 미리 캐시되어 있어야 함.

사용:
  python infer.py --config best_config.json --data_dir ./open --out submission.csv --limit 0
"""
import os, json, time, argparse
import pandas as pd
from bias_pipeline import Pipeline

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="best_config.json")
    ap.add_argument("--data_dir", default="./open")
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=1, help="배치 크기(>1이면 batched 추론)")
    ap.add_argument("--resume", action="store_true",
                    help="--out에 이미 있는 sample_id는 건너뜀(중단 후 이어서)")
    ap.add_argument("--flush", type=int, default=200, help="N개마다 부분 저장")
    args = ap.parse_args()

    test_csv = os.path.join(args.data_dir, "test", "test.csv")
    img_root = os.path.join(args.data_dir, "test")
    df = pd.read_csv(test_csv)
    if args.limit > 0:
        df = df.iloc[:args.limit].copy()
    df["opts"] = df["answers"].apply(json.loads)

    # resume: 기존 결과 로드
    done = {}
    if args.resume and os.path.exists(args.out):
        prev = pd.read_csv(args.out)
        done = dict(zip(prev["sample_id"], prev["label"]))
        print(f"[resume] {len(done)} samples already done in {args.out}")

    cfg = json.load(open(args.config, encoding="utf-8"))
    print(f"[infer] config={cfg.get('name')} model={cfg['model']} n={len(df)} batch={args.batch}")

    todo = df[~df["sample_id"].isin(done.keys())].copy()
    print(f"[infer] todo={len(todo)} (skipping {len(df)-len(todo)})")

    def save():
        ids = list(done.keys()); labs = list(done.values())
        sub = pd.DataFrame({"sample_id": ids, "label": labs})
        # test.csv 순서로 정렬
        order = {sid: k for k, sid in enumerate(df["sample_id"])}
        sub = sub.sort_values("sample_id", key=lambda s: s.map(order))
        sub.to_csv(args.out, index=False, encoding="utf-8")

    if len(todo) == 0:
        save(); print(f"[done] all cached → {args.out}"); return

    pipe = Pipeline(cfg).load_model()
    recs = [dict(sample_id=r.sample_id, context=r.context, question=r.question, opts=r.opts,
                 image_path=os.path.join(img_root, r.image_path.replace("./", "")))
            for r in todo.itertuples()]

    total = len(df)                 # 전체 목표(예: 8500). resume 시에도 분모는 전체.
    base = len(done)                # 이미 끝난 개수(resume).
    bs = max(1, args.batch)
    print(f"[infer] BATCH MODE bs={bs} | 목표 {total}개 중 {base}개 완료(resume) → "
          f"이번에 {len(recs)}개 처리", flush=True)

    t0 = time.time(); processed = 0
    for i in range(0, len(recs), bs):
        chunk = recs[i:i+bs]
        if bs == 1:
            r = chunk[0]
            pred, _ = pipe.predict(r["context"], r["question"], r["opts"], image_path=r["image_path"])
            done[r["sample_id"]] = pred
        else:
            for r, (pred, _) in zip(chunk, pipe.predict_batch(chunk)):
                done[r["sample_id"]] = pred
        processed += len(chunk)
        if processed % args.flush < bs:
            save()
        # 매 배치 실시간 진행률(flush로 subprocess/commit 로그에 즉시 흘려보냄)
        el = time.time() - t0
        rate = processed / el if el > 0 else 0.0          # samples/sec
        spit = el / processed if processed else 0.0       # sec/sample
        remain = len(recs) - processed
        eta = remain / rate / 60 if rate > 0 else 0.0
        done_total = base + processed
        print(f"  [{done_total}/{total}] +{processed} this run | "
              f"{rate:.3f} it/s ({spit:.2f}s/it) | eta {eta:.1f}min", flush=True)

    save()
    final = pd.read_csv(args.out)
    print(f"[done] wrote {args.out} | n={len(final)} | "
          f"label dist: {final['label'].value_counts().to_dict()}", flush=True)

if __name__ == "__main__":
    main()
