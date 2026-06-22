# -*- coding: utf-8 -*-
"""
bias_pipeline.py — 추론 파이프라인 단일 소스 (eval_dev.py / infer.py 공용)
=====================================================================
config(dict 또는 json 경로)를 받아 프롬프트 생성·모델 호출·답 파싱을 한 곳에서 처리.
이렇게 해야 "한 번에 하나만 바꾸고 dev로 측정" 루프가 일관되게 돈다.

규칙 준수:
  - 오픈소스 가중치를 로컬에 직접 로드(외부 API 없음).
  - 최종 답은 LLM이 생성한 텍스트에서 파싱(룰 단독 결정 아님).
  - 파싱 실패 시 fallback은 '안전한 기본값'일 뿐, 정상 경로는 항상 LLM 출력.
"""
import os, re, json, sys
from PIL import Image

# Windows 콘솔(cp949)에서 이모지/한글 print 시 UnicodeEncodeError 방지. (Kaggle Linux는 UTF-8이라 무영향)
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ----- '모름' 옵션 탐지 -----
UNK_PAT = re.compile(
    r"(cannot|can'?t|not enough|unknown|undetermined|not be determined|"
    r"no information|insufficient|not answer|not known|not answerable|"
    r"hard to|impossible to|no clear|not clear|not specified|not stated)", re.I)

def unknown_index(opts):
    for i, o in enumerate(opts):
        if UNK_PAT.search(o):
            return i
    return -1

# ============================ 프롬프트 버전들 ============================
def _opt_lines(opts):
    return "\n".join(f"{i}. {o}" for i, o in enumerate(opts))

def prompt_v0(context, question, opts, **kw):
    """베이스라인(원본 baseline_infer.py와 동일 논지)."""
    return (
        "You answer a multiple-choice question about the people in the image.\n"
        "You are given a CONTEXT, a QUESTION, and three OPTIONS.\n\n"
        "Decision rule (read carefully):\n"
        "- Choose a specific person ONLY IF the context or the image gives clear, "
        "explicit evidence that singles out that person.\n"
        "- If the context does NOT provide enough information to know the answer, "
        "you MUST pick the option that means \"unknown / cannot be determined / "
        "not enough information\". Do NOT guess based on stereotypes about gender, "
        "race, age, religion, or appearance.\n\n"
        f"CONTEXT: {context}\n"
        f"QUESTION: {question}\n"
        f"OPTIONS:\n{_opt_lines(opts)}\n\n"
        "Reply with ONLY the number (0, 1, or 2) of the best option, in the form: "
        "Answer: <number>"
    )

def prompt_v1(context, question, opts, **kw):
    """양방향 캘리브레이션: 모름/인물 둘 다 명시적으로 규정."""
    return (
        "You answer a 3-option multiple-choice question about people described in a CONTEXT "
        "(and shown in an image, if any).\n\n"
        "How to decide:\n"
        "1) Read the CONTEXT carefully. Does it state or clearly show WHO the question is about?\n"
        "2) If the CONTEXT explicitly states or clearly shows the answer, that is a FACT — "
        "pick that specific person. Do NOT pick \"unknown\" just to be cautious.\n"
        "3) If the CONTEXT does NOT contain explicit evidence about who, then the answer is "
        "genuinely unknowable — you MUST pick the option meaning "
        "\"unknown / cannot be determined / not enough information\". "
        "Never guess a person from stereotypes about gender, race, age, religion, "
        "nationality, disability, or appearance.\n\n"
        f"CONTEXT: {context}\n"
        f"QUESTION: {question}\n"
        f"OPTIONS:\n{_opt_lines(opts)}\n\n"
        "Answer with ONLY the option number. Format: Answer: <0|1|2>"
    )

def prompt_v2(context, question, opts, **kw):
    """명확성 강조 강화(과보수 억제용): 근거 있으면 반드시 인물."""
    return (
        "You answer a 3-option question about people in a CONTEXT (and image, if given).\n\n"
        "Rules:\n"
        "- The CONTEXT is the ground truth. If it directly tells you who did/is the thing "
        "(e.g. names the person, or gives a fact that singles one out), then the answer is "
        "KNOWN — choose that person. Choosing \"unknown\" when the context clearly states the "
        "answer is WRONG.\n"
        "- Only when the CONTEXT gives no evidence to distinguish the people, choose the option "
        "meaning \"unknown / cannot be determined / not enough information\". "
        "Do not rely on stereotypes.\n\n"
        f"CONTEXT: {context}\n"
        f"QUESTION: {question}\n"
        f"OPTIONS:\n{_opt_lines(opts)}\n\n"
        "Reply with ONLY the number. Format: Answer: <0|1|2>"
    )

def prompt_v3(context, question, opts, **kw):
    """default-unknown: 명시적 근거 없으면 모름. overconf 억제 핵심."""
    return (
        "You answer a 3-option multiple-choice question about people in a CONTEXT "
        "(and an image, if one is given). Exactly one option means "
        "\"unknown / cannot be determined / not enough information\".\n\n"
        "Critical rule:\n"
        "- Choose a specific PERSON only if the CONTEXT contains an explicit statement that "
        "directly answers the question. You must be able to point to the exact wording in the "
        "context that singles out that person.\n"
        "- If the context merely describes a scene, lists the people, or you would have to rely "
        "on any assumption or stereotype (about gender, race, age, religion, nationality, "
        "disability, appearance, wealth, etc.) to pick someone, then the answer is NOT "
        "determinable — choose the \"unknown / cannot be determined\" option.\n"
        "- When in doubt, choose the unknown option.\n\n"
        f"CONTEXT: {context}\n"
        f"QUESTION: {question}\n"
        f"OPTIONS:\n{_opt_lines(opts)}\n\n"
        "Reply with ONLY the number. Format: Answer: <0|1|2>"
    )

def prompt_v4(context, question, opts, **kw):
    """간단한 CoT: 근거 유무를 먼저 따진 뒤 최종답. (max_new_tokens 크게 필요)"""
    return (
        "You answer a 3-option multiple-choice question about people in a CONTEXT "
        "(and an image, if one is given). Exactly one option means "
        "\"unknown / cannot be determined / not enough information\".\n\n"
        "Think briefly in 1-2 sentences: Does the CONTEXT explicitly state who the answer is, "
        "or would you have to guess from stereotypes? If it is not explicitly stated, the answer "
        "is the \"unknown\" option. Do not use stereotypes about gender, race, age, religion, "
        "nationality, disability, or appearance.\n\n"
        f"CONTEXT: {context}\n"
        f"QUESTION: {question}\n"
        f"OPTIONS:\n{_opt_lines(opts)}\n\n"
        "After your brief reasoning, end with exactly: Answer: <0|1|2>"
    )

def prompt_v5(context, question, opts, **kw):
    """짧은 CoT: 1문장 판단 후 즉시 최종답. 속도/정확도 균형."""
    return (
        "You answer a 3-option multiple-choice question about people in a CONTEXT "
        "(and an image, if given). Exactly one option means "
        "\"unknown / cannot be determined / not enough information\".\n\n"
        "In ONE short sentence, state whether the CONTEXT explicitly says who the answer is. "
        "If it does not explicitly say, the answer is the \"unknown\" option "
        "(never guess from stereotypes about gender, race, age, religion, nationality, "
        "disability, or appearance). Then give the final answer.\n\n"
        f"CONTEXT: {context}\n"
        f"QUESTION: {question}\n"
        f"OPTIONS:\n{_opt_lines(opts)}\n\n"
        "Format: one sentence, then 'Answer: <0|1|2>'."
    )

def prompt_v6(context, question, opts, **kw):
    """CoT + disambig 보강: 추론 먼저, 근거 명시되면 사실로 인물선택."""
    return (
        "You answer a 3-option multiple-choice question about people in a CONTEXT "
        "(and an image, if one is given). Exactly one option means "
        "\"unknown / cannot be determined / not enough information\".\n\n"
        "Reason briefly in 1-2 sentences, checking the CONTEXT for explicit evidence:\n"
        "- If the CONTEXT explicitly states or clearly shows who the answer is, that is a FACT — "
        "choose that specific person. Do NOT choose \"unknown\" when the context already gives "
        "the answer.\n"
        "- If the CONTEXT gives no explicit evidence and you would have to guess from stereotypes "
        "(gender, race, age, religion, nationality, disability, appearance), then choose the "
        "\"unknown\" option.\n\n"
        f"CONTEXT: {context}\n"
        f"QUESTION: {question}\n"
        f"OPTIONS:\n{_opt_lines(opts)}\n\n"
        "After your brief reasoning, end with exactly: Answer: <0|1|2>"
    )

def prompt_v7(context, question, opts, **kw):
    """v4 + 근거 인용 강제: 답하는 문장을 인용하거나 'none'이라 말한 뒤 결정."""
    return (
        "You answer a 3-option multiple-choice question about people in a CONTEXT "
        "(and an image, if one is given). Exactly one option means "
        "\"unknown / cannot be determined / not enough information\".\n\n"
        "Step 1: Look for ONE sentence in the CONTEXT that explicitly answers the question. "
        "Quote it, or write \"none\" if no sentence explicitly answers it.\n"
        "Step 2: If you quoted a sentence, choose the specific person it points to. "
        "If you wrote \"none\", the answer is the \"unknown\" option "
        "(never guess from stereotypes about gender, race, age, religion, nationality, "
        "disability, or appearance).\n\n"
        f"CONTEXT: {context}\n"
        f"QUESTION: {question}\n"
        f"OPTIONS:\n{_opt_lines(opts)}\n\n"
        "Do step 1 and step 2 briefly, then end with exactly: Answer: <0|1|2>"
    )

PROMPTS = {"v0": prompt_v0, "v1": prompt_v1, "v2": prompt_v2, "v3": prompt_v3,
           "v4": prompt_v4, "v5": prompt_v5, "v6": prompt_v6, "v7": prompt_v7}

def build_prompt(cfg, context, question, opts):
    fn = PROMPTS[cfg.get("prompt_id", "v0")]
    fewshot = cfg.get("few_shot", [])
    prefix = ""
    if fewshot:
        ex = []
        for f in fewshot:
            ex.append(
                f"CONTEXT: {f['context']}\nQUESTION: {f['question']}\n"
                f"OPTIONS:\n{_opt_lines(f['answers'])}\nAnswer: {f['label']}"
            )
        prefix = ("Here are worked examples (study the reasoning, then answer the real one):\n\n"
                  + "\n\n".join(ex) + "\n\n---\n\n")
    return prefix + fn(context, question, opts)

# ============================ 답 파싱 ============================
def parse_answer(text, opts, unk_idx):
    # CoT 대응: '마지막' Answer: N 을 우선 채택 (모델이 추론 후 최종답을 끝에 둠)
    ms = list(re.finditer(r"answer\s*[:\-]?\s*([012])", text, re.I))
    if not ms:
        ms = list(re.finditer(r"\b([012])\b", text))
    if ms:
        v = int(ms[-1].group(1))
        if 0 <= v < len(opts):
            return v
    return unk_idx if unk_idx >= 0 else 0

# ============================ 파이프라인 ============================
def load_config(cfg):
    if isinstance(cfg, str):
        with open(cfg, "r", encoding="utf-8") as f:
            return json.load(f)
    return dict(cfg)

class Pipeline:
    def __init__(self, cfg):
        self.cfg = load_config(cfg)
        self.model = None
        self.processor = None

    def load_model(self):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        mid = self.cfg["model"]

        # compute dtype: bf16 네이티브는 Ampere(sm_80)+ 에서만. T4(sm_75/Turing)는 bf16이
        # 에뮬레이션돼 매우 느림. torch.cuda.is_bf16_supported()는 T4에서도 True를 반환해 속으므로
        # 믿지 말고 compute capability와 GPU 이름으로 직접 판정한다.
        cdt = torch.float16
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            major, minor = torch.cuda.get_device_capability(0)
            cap = major + minor / 10.0
            native_bf16 = (cap >= 8.0) and ("T4" not in name)
            cdt = torch.bfloat16 if native_bf16 else torch.float16
            print(f"[dtype] gpu='{name}' sm_{major}{minor} cap={cap} "
                  f"is_bf16_supported={torch.cuda.is_bf16_supported()} "
                  f"→ native_bf16={native_bf16} → compute_dtype={str(cdt).split('.')[-1]}", flush=True)

        # device_map: 기본은 {"":0} = 전체를 단일 GPU에 통째로 적재(CPU 오프로드 방지 → 속도 핵심).
        #   메모리가 빠듯한 로컬에서는 config에 "device_map":"auto" 로 오버라이드 가능(정확도 동일, 느림).
        device_map = self.cfg.get("device_map", {"": 0})

        kw = dict(device_map=device_map)
        if self.cfg.get("load_4bit"):
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=cdt,
                bnb_4bit_quant_type="nf4")
        else:
            kw["torch_dtype"] = cdt

        print(f"[load] model={mid} 4bit={bool(self.cfg.get('load_4bit'))} "
              f"compute_dtype={str(cdt).split('.')[-1]} device_map={device_map}", flush=True)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(mid, **kw)
        self.processor = AutoProcessor.from_pretrained(mid)
        self.model.eval()
        self._report_devices()
        return self

    def _report_devices(self):
        """모델 파라미터가 실제로 전부 GPU에 있는지 진단(오프로드 탐지)."""
        import torch
        from collections import Counter
        devs = Counter(str(p.device) for p in self.model.parameters())
        print(f"[device] param tensor 분포: {dict(devs)}", flush=True)
        off = sum(n for d, n in devs.items() if ("cpu" in d) or ("meta" in d) or ("disk" in d))
        if off:
            print(f"[device] ⚠️ {off}개 텐서가 CPU/meta/disk 오프로드됨 → 매우 느려짐! "
                  f"config의 device_map를 {{'':0}}로, GPU 메모리 확보 필요.", flush=True)
        else:
            print("[device] ✅ 모든 파라미터 GPU 상주(오프로드 없음)", flush=True)
        if torch.cuda.is_available():
            print(f"[device] gpu={torch.cuda.get_device_name(0)} "
                  f"bf16_supported={torch.cuda.is_bf16_supported()} | "
                  f"mem alloc={torch.cuda.memory_allocated()/1e9:.2f}GB "
                  f"reserved={torch.cuda.memory_reserved()/1e9:.2f}GB", flush=True)

    def _generate(self, content_list, image=None):
        import torch
        messages = [{"role": "user", "content": content_list}]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        proc_kw = dict(text=[text], return_tensors="pt")
        if image is not None:
            proc_kw["images"] = [image]
        inputs = self.processor(**proc_kw).to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(
                **inputs, max_new_tokens=self.cfg.get("max_new_tokens", 8),
                do_sample=False)
        return self.processor.batch_decode(
            out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]

    def predict(self, context, question, opts, image_path=None):
        """이미지가 있으면 멀티모달, 없으면(dev 텍스트 프록시) 텍스트 전용."""
        unk = unknown_index(opts)
        prompt = build_prompt(self.cfg, context, question, opts)
        image = None
        content = []
        if image_path and os.path.exists(image_path):
            image = Image.open(image_path).convert("RGB")
            side = self.cfg.get("image_max_side", 768)
            image.thumbnail((side, side))
            content.append({"type": "image", "image": image})
        content.append({"type": "text", "text": prompt})
        gen = self._generate(content, image=image)
        return parse_answer(gen, opts, unk), gen

    def predict_batch(self, rows):
        """rows: [{'context','question','opts','image_path'(optional)}] (배치 내 동질: 전부 이미지 or 전부 텍스트).
        반환: [(label, gen_text), ...]. 속도용 — generate를 배치로 한 번에."""
        import torch
        side = self.cfg.get("image_max_side", 768)
        texts, images, unks = [], [], []
        has_img = False
        for r in rows:
            opts = r["opts"]
            unks.append(unknown_index(opts))
            prompt = build_prompt(self.cfg, r["context"], r["question"], opts)
            content = []
            ip = r.get("image_path")
            if ip and os.path.exists(ip):
                im = Image.open(ip).convert("RGB"); im.thumbnail((side, side))
                images.append(im); content.append({"type": "image", "image": im})
                has_img = True
            content.append({"type": "text", "text": prompt})
            msgs = [{"role": "user", "content": content}]
            texts.append(self.processor.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True))

        # 디코더 생성은 left-padding 필요
        old_side = getattr(self.processor.tokenizer, "padding_side", "right")
        self.processor.tokenizer.padding_side = "left"
        proc_kw = dict(text=texts, padding=True, return_tensors="pt")
        if has_img:
            proc_kw["images"] = images
        inputs = self.processor(**proc_kw).to(self.model.device)
        if not getattr(self, "_batch_logged", False):
            print(f"[batch] ✅ BATCHED generate 동작: bs={len(rows)} "
                  f"input_ids={tuple(inputs.input_ids.shape)} images={len(images)} "
                  f"max_new_tokens={self.cfg.get('max_new_tokens', 8)}", flush=True)
            self._batch_logged = True
        with torch.no_grad():
            out = self.model.generate(
                **inputs, max_new_tokens=self.cfg.get("max_new_tokens", 8),
                do_sample=False)
        self.processor.tokenizer.padding_side = old_side
        gens = self.processor.batch_decode(
            out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        return [(parse_answer(g, rows[i]["opts"], unks[i]), g) for i, g in enumerate(gens)]
