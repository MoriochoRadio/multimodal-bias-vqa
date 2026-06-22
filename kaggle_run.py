# -*- coding: utf-8 -*-
"""
kaggle_run.py — Kaggle 노트북에 "통째로 붙여넣어" 실행하는 단일 셀 스크립트.
=====================================================================
하는 일(최소 클릭):
  1) 필요한 패키지 설치 (torch는 Kaggle GPU 이미지에 이미 포함)
  2) /kaggle/input 에서 코드(kaggle_code.zip 푼 폴더)와 데이터(open/)를 자동 탐지
  3) best_config(v6_7b)로 test 8500개 추론 (--resume, batch 4)
  4) 완주검증: 행수==8500, label∈{0,1,2}, NaN 0개, sample_id가 test.csv와 정확히 일치
  5) /kaggle/working/submission.csv 로 저장

사용법 (Save & Run All (Commit) 백그라운드 모드 전제):
  - Kaggle 노트북에서 GPU(T4 권장) 켜고 Internet ON.
  - 데이터셋 2개를 Add Input:
      (a) 코드:   kaggle_code.zip 을 데이터셋으로 업로드 (Kaggle이 자동 압축해제)
      (b) 데이터: open/ 폴더(test.csv + images)를 데이터셋으로 업로드
  - 이 파일 내용을 셀에 붙여넣고 우상단 **Save Version → Save & Run All (Commit)** 로 실행.
    → 브라우저 꺼도 백그라운드로 끝까지 돌고, 로그/Output(submission.csv)이 버전에 저장됨.
  - 경로(데이터셋 슬러그)는 자동 탐지하므로 수정 불필요.
    (자동 탐지가 실패하면 아래 CODE_DIR / DATA_DIR 를 직접 지정.)
  - 한 커밋(보통 ~9~12h)에 8500개 못 끝내면, 같은 노트북을 **다시 Commit** 하면
    --resume 이 이미 끝난 sample_id(예: 2000개)를 건너뛰고 이어서 채운다.
    (Output 의 submission.csv 를 코드 데이터셋과 함께 Add Input 하거나,
     아래 RESUME_FROM 에 이전 submission.csv 경로를 지정하면 누적 완주.)
"""
import os, sys, glob, json, shutil, subprocess

# ====== 설정 ======
CODE_DIR = None   # 예: "/kaggle/input/bias-code"          (bias_pipeline.py 가 있는 폴더)
DATA_DIR = None   # 예: "/kaggle/input/bias-open/open"      (test/test.csv 가 들어있는 폴더)
# 사용할 config:
#   T4에서 7B는 fp16으로 고쳐도 12h 완주가 빠듯(40h→여전히 위험) → 첫 완주는 3B로 안전 확보.
#   3B v4_cot: dev 0.848, 훨씬 빠름. 완주 후 시간 여유 생기면 best_config(7B,0.923)로 재커밋.
CONFIG_NAME = "configs/v4_cot.json"       # 3B v4_cot (dev 0.848) — 안전 완주용 [현재 선택]
# CONFIG_NAME = "best_config.json"        # 7B v6 (dev 0.923) — fp16수정본, T4 완주 시간 빠듯
BATCH    = 4
EXPECT_ROWS = 8500
# 이전 커밋의 부분결과(submission.csv)에서 이어서 하려면 그 경로 지정(없으면 None).
RESUME_FROM = None   # 예: "/kaggle/input/prev-sub/submission.csv"
KAGGLE_INPUT = "/kaggle/input"
WORKING = "/kaggle/working"

# ---------------------------------------------------------------------------
# 1) 패키지 설치 (torch/torchvision 은 Kaggle 이미지 기본 포함 → 건드리지 않음)
# ---------------------------------------------------------------------------
def pip_install():
    pkgs = ["transformers>=4.49", "accelerate", "bitsandbytes>=0.43", "pillow", "pandas"]
    print("[pip] installing:", pkgs)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", *pkgs], check=True)
    print("[pip] done")

# ---------------------------------------------------------------------------
# 2) /kaggle/input 에서 코드/데이터 폴더 자동 탐지
# ---------------------------------------------------------------------------
def find_code_dir():
    if CODE_DIR and os.path.exists(os.path.join(CODE_DIR, "bias_pipeline.py")):
        return CODE_DIR
    hits = glob.glob(os.path.join(KAGGLE_INPUT, "**", "bias_pipeline.py"), recursive=True)
    if not hits:
        raise FileNotFoundError(
            "bias_pipeline.py 를 /kaggle/input 에서 못 찾음. "
            "kaggle_code.zip 을 데이터셋으로 Add 했는지 확인하거나 CODE_DIR 을 직접 지정하세요.")
    return os.path.dirname(sorted(hits)[0])

def find_data_dir():
    if DATA_DIR and os.path.exists(os.path.join(DATA_DIR, "test", "test.csv")):
        return DATA_DIR
    hits = glob.glob(os.path.join(KAGGLE_INPUT, "**", "test", "test.csv"), recursive=True)
    if not hits:
        raise FileNotFoundError(
            "test/test.csv 를 /kaggle/input 에서 못 찾음. "
            "open/ 데이터셋을 Add 했는지 확인하거나 DATA_DIR 을 직접 지정하세요.")
    # .../open/test/test.csv → data_dir = .../open
    return os.path.dirname(os.path.dirname(sorted(hits)[0]))

# ---------------------------------------------------------------------------
# 3) 코드 working 으로 복사 (input 은 read-only) + import 경로 등록
# ---------------------------------------------------------------------------
def stage_code(code_dir):
    dst = os.path.join(WORKING, "code")
    os.makedirs(dst, exist_ok=True)
    for name in ["bias_pipeline.py", "infer.py", "best_config.json"]:
        src = os.path.join(code_dir, name)
        if not os.path.exists(src):
            raise FileNotFoundError(f"{name} 가 코드 폴더({code_dir})에 없습니다.")
        shutil.copy(src, os.path.join(dst, name))
    cfg_src = os.path.join(code_dir, "configs")
    if os.path.isdir(cfg_src):
        shutil.copytree(cfg_src, os.path.join(dst, "configs"), dirs_exist_ok=True)
    return dst

# ---------------------------------------------------------------------------
# 5) 완주검증
# ---------------------------------------------------------------------------
def validate(out_csv, data_dir, expect_rows):
    import pandas as pd
    test_csv = os.path.join(data_dir, "test", "test.csv")
    sub = pd.read_csv(out_csv)
    test = pd.read_csv(test_csv)
    errs = []

    if len(sub) != expect_rows:
        errs.append(f"행수 {len(sub)} != {expect_rows}")
    if sub["label"].isna().any():
        errs.append(f"NaN label {int(sub['label'].isna().sum())}개")
    bad = set(pd.to_numeric(sub["label"], errors="coerce").dropna().astype(int)) - {0, 1, 2}
    if bad:
        errs.append(f"label 범위 밖 값 {bad}")
    # sample_id 가 test.csv 와 (집합으로) 정확히 일치하는지
    if set(sub["sample_id"]) != set(test["sample_id"]):
        miss = set(test["sample_id"]) - set(sub["sample_id"])
        extra = set(sub["sample_id"]) - set(test["sample_id"])
        errs.append(f"sample_id 불일치 (누락 {len(miss)} / 잉여 {len(extra)})")
    if sub["sample_id"].duplicated().any():
        errs.append(f"sample_id 중복 {int(sub['sample_id'].duplicated().sum())}개")

    print("\n========== 완주검증 ==========")
    print(f"  rows           : {len(sub)} (기대 {expect_rows})")
    print(f"  label NaN      : {int(sub['label'].isna().sum())}")
    print(f"  label 분포     : {sub['label'].value_counts().sort_index().to_dict()}")
    print(f"  sample_id 일치 : {set(sub['sample_id']) == set(test['sample_id'])}")
    if errs:
        print("  ❌ 검증 실패:")
        for e in errs:
            print("     -", e)
        raise SystemExit("완주검증 실패 — 위 항목을 해결하세요. (--resume 으로 재실행하면 이어서 채움)")
    print("  ✅ 모든 검증 통과 — 제출 가능")
    print("=============================\n")

# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    pip_install()

    code_dir = find_code_dir()
    data_dir = find_data_dir()
    print(f"[path] CODE_DIR = {code_dir}")
    print(f"[path] DATA_DIR = {data_dir}")

    staged = stage_code(code_dir)
    sys.path.insert(0, staged)

    out_csv = os.path.join(WORKING, "submission.csv")
    # 이전 커밋 부분결과가 있으면 working 으로 복사해 이어서(resume).
    if RESUME_FROM and os.path.exists(RESUME_FROM):
        shutil.copy(RESUME_FROM, out_csv)
        import pandas as pd
        print(f"[resume] {RESUME_FROM} → {out_csv} ({len(pd.read_csv(out_csv))}행 이어서)")

    cfg_path = os.path.join(staged, CONFIG_NAME)
    cfg = json.load(open(cfg_path, encoding="utf-8"))
    print(f"[infer] config={cfg.get('name')} model={cfg['model']} "
          f"max_new_tokens={cfg.get('max_new_tokens')} batch={BATCH} out={out_csv}")

    # infer.py 를 서브프로세스로 실행. -u + PYTHONUNBUFFERED=1 로 진행률을 즉시 스트리밍.
    # --resume 으로 중단 후 이어서, 부분저장(flush) 내장.
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    cmd = [sys.executable, "-u", os.path.join(staged, "infer.py"),
           "--config", cfg_path,
           "--data_dir", data_dir,
           "--out", out_csv,
           "--limit", "0",
           "--batch", str(BATCH),
           "--resume"]
    print("[run]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=staged, env=env)

    validate(out_csv, data_dir, EXPECT_ROWS)
    print(f"[ok] 제출 파일 → {out_csv}")

if __name__ == "__main__":
    main()
