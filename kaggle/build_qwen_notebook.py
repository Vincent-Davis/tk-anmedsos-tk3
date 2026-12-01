"""Generate the Kaggle notebook that runs Qwen3-8B on the TK3 inputs.

Three kernels share one code path: a smoke probe (few rows), the full stance run, and the
zero-shot sentiment run on the TweetEval sentiment test split (method comparison).
Usage: python build_qwen_notebook.py {probe|full|sentiment} <kaggle-account>   (always 2x NVIDIA T4)
"""
import json
import sys
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent

SETUP = r'''
import json, os, re, subprocess, sys, time, hashlib, unicodedata
from pathlib import Path
print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
t0 = time.time()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm==0.34.0"], check=True)
# vLLM 0.34.0's kernel warmup always imports the MiniMax-M3 warmup module, which imports `cutlass`
# (unavailable here; installing nvidia-cutlass-dsl did not help). Qwen3 never uses that kernel, so the
# module is replaced by a no-op before vLLM is imported. Worker processes read the same file.
import importlib.util
_warm = Path(importlib.util.find_spec("vllm").submodule_search_locations[0]) / "model_executor/warmup/minimax_m3_msa_warmup.py"
assert _warm.exists(), _warm
_warm.write_text("def minimax_m3_msa_warmup(*args, **kwargs):\n    return None\n")
print("patched", _warm)
PIP_SECONDS = round(time.time() - t0, 1)
print({"smoke": SMOKE, "pip_seconds": PIP_SECONDS})
'''

INPUTS = r'''
import pandas as pd
roots = [p.parent for p in Path("/kaggle/input").rglob("tk3_inputs_marker.json")]
assert len(roots) == 1, roots
IN = roots[0]
corpus = pd.read_csv(IN / "corpus.csv", dtype=str, keep_default_na=False)
semeval = pd.read_csv(IN / "semeval_stance_test.csv", dtype=str, keep_default_na=False)
samples = json.loads((IN / "samples.json").read_text())
PROMPTS = {p.stem: p.read_text() for p in (IN / "prompts").glob("*.txt")}
if SMOKE:
    corpus = corpus.sample(40, random_state=1)
    semeval = semeval.groupby("target", group_keys=False).apply(lambda g: g.sample(6, random_state=1))
    ids = corpus.comment_id.tolist()
    samples = {"unconstrained_500": ids[:10], "paraphrase_1000": ids[10:20]}
text_by_id = dict(zip(corpus.comment_id, corpus.text))
sent_path = IN / "tweeteval_sentiment_test.csv"
sentiment = pd.read_csv(sent_path, dtype=str, keep_default_na=False) if sent_path.exists() else None
if SMOKE and sentiment is not None:
    sentiment = sentiment.sample(30, random_state=1)
print({"corpus": len(corpus), "semeval": len(semeval), **{k: len(v) for k, v in samples.items()},
       "prompt_sha256": {k: hashlib.sha256(v.encode()).hexdigest()[:16] for k, v in PROMPTS.items()}})
'''

MODEL = r'''
import torch
import vllm
from vllm import LLM, SamplingParams
from huggingface_hub import model_info
MODEL_ID = "Qwen/Qwen3-8B"
MODEL_REVISION = model_info(MODEL_ID).sha
props = torch.cuda.get_device_properties(0)
N_GPU = torch.cuda.device_count()
DTYPE = "bfloat16" if props.major >= 8 else "half"
TP = 1 if props.total_memory > 30e9 else N_GPU
t0 = time.time()
llm = LLM(model=MODEL_ID, revision=MODEL_REVISION, tensor_parallel_size=TP, dtype=DTYPE,
          max_model_len=8192, enable_prefix_caching=True, gpu_memory_utilization=0.90,
          seed=0, disable_custom_all_reduce=True)
LOAD_SECONDS = round(time.time() - t0, 1)
tok = llm.get_tokenizer()

def sampling(schema, max_tokens=256):
    kw = dict(temperature=0.0, max_tokens=max_tokens, seed=0)
    if schema is None:
        return SamplingParams(**kw), "none"
    try:
        from vllm.sampling_params import StructuredOutputsParams
        return SamplingParams(structured_outputs=StructuredOutputsParams(json=schema), **kw), "structured_outputs"
    except ImportError:
        from vllm.sampling_params import GuidedDecodingParams
        return SamplingParams(guided_decoding=GuidedDecodingParams(json=schema), **kw), "guided_decoding"

RUNTIME = {"vllm": vllm.__version__, "torch": torch.__version__, "gpu": props.name, "n_gpu": N_GPU,
           "dtype": DTYPE, "tensor_parallel": TP, "model": MODEL_ID, "model_revision": MODEL_REVISION,
           "load_seconds": LOAD_SECONDS, "pip_seconds": PIP_SECONDS, "smoke": SMOKE}
print(RUNTIME)
'''

RUNNER = r'''
STATUSES = ["asserted", "denied", "not_expressed", "uncertain"]
DA_SCHEMA = {"type": "object", "properties": {
    "relevance": {"enum": ["relevant", "irrelevant", "uncertain"]},
    "D": {"enum": STATUSES}, "A": {"enum": STATUSES},
    "evidence_D": {"type": "string"}, "evidence_A": {"type": "string"}},
    "required": ["relevance", "D", "A", "evidence_D", "evidence_A"], "additionalProperties": False}
STANCE_SCHEMA = {"type": "object", "properties": {
    "stance": {"enum": ["favor", "against", "none"]}, "evidence": {"type": "string"}},
    "required": ["stance", "evidence"], "additionalProperties": False}
SENT_SCHEMA = {"type": "object", "properties": {
    "sentiment": {"enum": ["positive", "negative", "neutral"]}, "evidence": {"type": "string"}},
    "required": ["sentiment", "evidence"], "additionalProperties": False}
QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})

def norm(s):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s).translate(QUOTES)).strip().casefold()

def parse(raw):
    candidate = raw.strip().removeprefix("```json").removesuffix("```").strip()
    match = re.search(r"\{.*\}", candidate, re.S)
    if not match:
        raise ValueError("no_json")
    return json.loads(match.group(0))

def check_evidence(value, key, label, text, needs):
    ev = value[key]
    if not isinstance(ev, str) or (ev and norm(ev) not in norm(text)):
        raise ValueError(f"nonliteral_{key}")
    if label in needs and not ev:
        raise ValueError(f"missing_{key}")

def validate_da(raw, text):
    v = parse(raw)
    if set(v) != {"relevance", "D", "A", "evidence_D", "evidence_A"}:
        raise ValueError("keys")
    if v["relevance"] not in {"relevant", "irrelevant", "uncertain"} or v["D"] not in STATUSES or v["A"] not in STATUSES:
        raise ValueError("enum")
    if v["relevance"] == "irrelevant" and (v["D"] != "not_expressed" or v["A"] != "not_expressed"):
        raise ValueError("irrelevant_status")
    for dim in ("D", "A"):
        check_evidence(v, f"evidence_{dim}", v[dim], text, {"asserted", "denied"})
    return v

def validate_stance(raw, text):
    v = parse(raw)
    if set(v) != {"stance", "evidence"} or v["stance"] not in {"favor", "against", "none"}:
        raise ValueError("keys_or_enum")
    check_evidence(v, "evidence", v["stance"], text, {"favor", "against"})
    return v

def validate_sentiment(raw, text):
    v = parse(raw)
    if set(v) != {"sentiment", "evidence"} or v["sentiment"] not in {"positive", "negative", "neutral"}:
        raise ValueError("keys_or_enum")
    check_evidence(v, "evidence", v["sentiment"], text, {"positive", "negative"})
    return v

def render(prompt, text, tag, prev=None):
    safe = str(text).replace(f"<{tag}>", f"&lt;{tag}&gt;").replace(f"</{tag}>", f"&lt;/{tag}&gt;")
    msgs = [{"role": "system", "content": prompt}, {"role": "user", "content": f"<{tag}>\n{safe}\n</{tag}>"}]
    if prev is not None:
        msgs += [{"role": "assistant", "content": prev},
                 {"role": "user", "content": "Correct the format only. Return valid JSON with the exact required keys and literal evidence substrings."}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

META = {"runtime": RUNTIME, "tasks": {}}
WORK = Path("/kaggle/working")

def run_task(name, items, prompts, schema, validator, tag):
    """items: list of (id, text); prompts: one system prompt per item."""
    params, api = sampling(schema)
    t = time.time()
    outs = llm.generate([render(p, x, tag) for p, (_, x) in zip(prompts, items)], params)
    rows, retry = [], []
    for k, ((i, x), o) in enumerate(zip(items, outs)):
        raw = o.outputs[0].text
        row = {"id": i, "raw": raw, "attempt": 1, "in_tokens": len(o.prompt_token_ids),
               "out_tokens": len(o.outputs[0].token_ids), "finish": o.outputs[0].finish_reason}
        try:
            row.update(validator(raw, x), status="valid")
        except Exception as e:
            row.update(status="invalid", error=f"{type(e).__name__}:{e}")
            retry.append(k)
        rows.append(row)
    if retry:
        outs2 = llm.generate([render(prompts[k], items[k][1], tag, rows[k]["raw"]) for k in retry], params)
        for k, o in zip(retry, outs2):
            raw2 = o.outputs[0].text
            try:
                v = validator(raw2, items[k][1])
                rows[k] = {**{f: rows[k][f] for f in ("id", "in_tokens", "out_tokens")},
                           **v, "raw": raw2, "attempt": 2, "first_error": rows[k]["error"], "status": "valid"}
            except Exception as e:
                rows[k].update(status="parse_failed", raw2=raw2, error2=f"{type(e).__name__}:{e}", attempt=2)
    with (WORK / f"{name}.jsonl").open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {"n": len(rows), "valid_first": len(rows) - len(retry), "retried": len(retry),
             "parse_failed": sum(r["status"] == "parse_failed" for r in rows),
             "seconds": round(time.time() - t, 1), "structured_api": api}
    META["tasks"][name] = stats
    (WORK / "run_meta.json").write_text(json.dumps(META, indent=1))
    print(name, stats)
'''

TASKS = r'''
stance_prompts = [PROMPTS["semeval_stance"].replace("{target}", t) for t in semeval.target]
run_task("semeval_stance", list(zip(semeval.bench_id, semeval.text)), stance_prompts,
         STANCE_SCHEMA, validate_stance, "tweet")

items = list(zip(corpus.comment_id, corpus.text))
run_task("corpus_main", items, [PROMPTS["dA_frozen"]] * len(items), DA_SCHEMA, validate_da, "comment")

sub = [(i, text_by_id[i]) for i in samples["unconstrained_500"]]
run_task("corpus_unconstrained", sub, [PROMPTS["dA_frozen"]] * len(sub), None, validate_da, "comment")

sub = [(i, text_by_id[i]) for i in samples["paraphrase_1000"]]
run_task("corpus_paraphrase", sub, [PROMPTS["dA_paraphrase"]] * len(sub), DA_SCHEMA, validate_da, "comment")
print(json.dumps(META, indent=1))
'''

TASKS_SENTIMENT = r'''
items = list(zip(sentiment.bench_id, sentiment.text))
run_task("tweeteval_sentiment", items, [PROMPTS["tweeteval_sentiment"]] * len(items),
         SENT_SCHEMA, validate_sentiment, "tweet")
print(json.dumps(META, indent=1))
'''


def cell(src: str) -> dict:
    return {"cell_type": "code", "id": uuid.uuid4().hex[:8], "metadata": {},
            "execution_count": None, "outputs": [], "source": src.strip("\n")}


def build(mode: str, machine_shape: str, owner: str) -> Path:
    smoke = mode == "probe"
    slug, title, tasks = {"probe": ("tk3-qwen-probe", "TK3 Qwen probe", TASKS),
                          "full": ("tk3-qwen-stance", "TK3 Qwen stance", TASKS),
                          "sentiment": ("tk3-qwen-sentiment", "TK3 Qwen sentiment", TASKS_SENTIMENT)}[mode]
    folder = HERE / slug
    folder.mkdir(exist_ok=True)
    nb = {"cells": [cell(f"SMOKE = {smoke}")] + [cell(s) for s in (SETUP, INPUTS, MODEL, RUNNER, tasks)],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    (folder / f"{slug}.ipynb").write_text(json.dumps(nb, indent=1))
    (folder / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{owner}/{slug}", "title": title, "code_file": f"{slug}.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [f"{owner}/tk3-anmedsos-inputs"], "kernel_sources": [],
        "competition_sources": [], "model_sources": [], "machine_shape": machine_shape,
    }, indent=1))
    return folder


if __name__ == "__main__":
    # Always 2x T4 (user instruction); no other accelerator is offered.
    print(build(sys.argv[1], "NvidiaTeslaT4", sys.argv[2]))
