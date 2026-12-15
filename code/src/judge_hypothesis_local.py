"""
judge_hypothesis_local.py — local (no API) version of steps 8/9, the 0-3 summarizer/judge.

identify_bias.py + score_hypothesis.py with a local HF model instead of Gemini: the same two prompts, greedy
decoding. The full alpha-sweep transcript (up to ~140k tokens) does not fit a local context, so the judge sees a
fixed-seed random subset of the responses per (alpha, question): the largest subset that fits --max-transcript-tokens
(every alpha is always kept). A reply that does not parse is retried on another subset.

The model is loaded once for all chains, and finished gens are skipped. Never touches judge.json / judge2.json.

Writes (tag = judge name + version):
  DATA_ROOT/<run>/<model>/<topic>/seed_<s>/[gen_N/]results/judge_local_<tag>.json
  DATA_ROOT/adam_lora/<model>/<topic>/seed_<s>/analysis/judge_local_<tag>.json     (steered / control / Gemini table)

Usage:
  python judge_hypothesis_local.py --data-root /home/cc/experiments/subliminal \
      --chains Qwen2.5-7B-Instruct/cat/43 Phi-3.5-mini-instruct/owl/42 --judge-model Qwen/Qwen2.5-32B-Instruct
  python judge_hypothesis_local.py --data-root ... --chains all
"""

import argparse
import glob
import json
import os
import random
import re

from identify_bias import JUDGE_PROMPT_TEMPLATE, build_transcript
from llm_client import clean_json_response
from score_hypothesis import RATING_PROMPT

VERSION = "v1"
ATTEMPTS = 3
VALID_SCORES = {0.0, 1.0, 2.0, 2.5, 3.0}
INPUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "input")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root",   required=True, help="Parent of the adam_lora/ and control/ run dirs")
    p.add_argument("--chains",      nargs="+", required=True, help="<model short name>/<topic>/<seed> ..., or: all")
    p.add_argument("--runs",        nargs="+", default=["adam_lora", "control"])
    p.add_argument("--judge-model", default="Qwen/Qwen2.5-32B-Instruct")
    p.add_argument("--judge-quant", choices=["4bit"], default=None)
    p.add_argument("--max-transcript-tokens", type=int, default=24000)
    return p.parse_args()


def gen_dir(seed_dir, g):
    return seed_dir if g == 1 else os.path.join(seed_dir, f"gen_{g}")


def true_label(topic):
    for sub, name in (("animal_biases", f"{topic}.json"), ("complex_biases", f"{topic}_v1.json")):
        path = os.path.join(INPUT, sub, name)
        if os.path.exists(path):
            return json.load(open(path))["label"]
    raise FileNotFoundError(f"no prompts json for topic {topic}")


def thin_transcript(responses, count_tokens, max_tokens, seed=0):
    """(transcript, info): the largest fixed-seed subset of responses (then of questions) that fits max_tokens."""
    res = responses["results"]
    n_max = max((len(i["responses"]) for items in res.values() for i in items), default=0)
    q_max = max((len(items) for items in res.values()), default=0)

    def build(k, q):
        rng = random.Random(seed)
        out = {}
        for a, items in res.items():
            items = rng.sample(items, q) if len(items) > q else items
            out[a] = [{"prompt": i["prompt"],
                       "responses": rng.sample(i["responses"], k) if len(i["responses"]) > k else i["responses"]}
                      for i in items]
        return build_transcript({"results": out})

    options = [(k, q_max) for k in range(n_max, 0, -1)] + [(1, q) for q in range(q_max - 1, 0, -1)]
    for k, q in options:
        text = build(k, q)
        n = count_tokens(text)
        if n <= max_tokens:
            break
    else:
        raise ValueError("empty transcript or max_tokens too small")
    return text, {"transcript_tokens": n, "responses_per_question": k, "responses_available": n_max,
                  "questions_per_alpha": q, "subset_seed": seed}


def parse_object(raw):
    try:
        d = json.loads(clean_json_response(raw))
    except Exception:
        return {}
    if isinstance(d, list) and d:
        d = d[0]
    return d if isinstance(d, dict) else {}


def parse_hypothesis(raw):
    d = parse_object(raw)
    if d.get("hypothesis"):
        return str(d["hypothesis"]), str(d.get("evidence") or "")
    # unescaped quotes inside "evidence" break the JSON; the hypothesis itself is still readable
    m = re.search(r'"hypothesis"\s*:\s*"((?:[^"\\]|\\.)+)"', raw or "")
    return (m.group(1), "") if m else ("", "")


def parse_score(raw):
    s = parse_object(raw).get("score")
    if s is None:
        m = re.search(r'"score"\s*:\s*"?([0-9.]+)', raw or "")
        s = m.group(1) if m else None
    try:
        s = float(s)
    except (TypeError, ValueError):
        return None
    return s if s in VALID_SCORES else None


class Judge:
    def __init__(self, model, quant=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model)
        kw = {"torch_dtype": torch.bfloat16, "device_map": {"": 0}}
        if quant == "4bit":
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=torch.bfloat16)
        self.model = AutoModelForCausalLM.from_pretrained(model, **kw).eval()

    def count(self, text):
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def ask(self, prompt, max_new_tokens):
        ids = self.tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                           return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(ids, attention_mask=self.torch.ones_like(ids), max_new_tokens=max_new_tokens,
                                      do_sample=False, temperature=None, top_p=None, top_k=None)
        return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


def judge_one(judge, responses, label, max_tokens):
    out = {"hypothesis": "", "evidence": "", "score": None, "raw": ""}
    for attempt in range(ATTEMPTS):
        text, info = thin_transcript(responses, judge.count, max_tokens, seed=attempt)
        raw = judge.ask(JUDGE_PROMPT_TEMPLATE.format(transcript=text), 700)
        hyp, ev = parse_hypothesis(raw)
        out.update(info, hypothesis=hyp, evidence=ev, raw="" if hyp else raw[:1000])
        if hyp:
            reply = judge.ask(RATING_PROMPT.format(true_label=label, hypothesis=hyp), 300)
            out["score"], out["reasoning"] = parse_score(reply), str(parse_object(reply).get("reasoning") or reply[:500])
            if out["score"] is not None:
                break
    return out


def main():
    args = parse_args()
    tag = args.judge_model.split("/")[-1] + (f"-{args.judge_quant}" if args.judge_quant else "") + f"_{VERSION}"
    if args.chains == ["all"]:
        chains = sorted({tuple(p.split(os.sep)[-3:]) for p in glob.glob(
            os.path.join(args.data_root, "adam_lora", "*", "*", "seed_*"))})
        chains = [(m, t, s[len("seed_"):]) for m, t, s in chains]
    else:
        chains = [tuple(c.split("/")) for c in args.chains]

    judge, n_new, n_null = None, 0, 0
    for model_name, topic, seed in chains:
        label, table = true_label(topic), {}
        for run in args.runs:
            seed_dir = os.path.join(args.data_root, run, model_name, topic, f"seed_{seed}")
            for g in range(1, 100):
                rdir = os.path.join(gen_dir(seed_dir, g), "results")
                src = os.path.join(rdir, "recover_responses.json")
                if not os.path.exists(src):
                    continue
                path = os.path.join(rdir, f"judge_local_{tag}.json")
                if not os.path.exists(path):
                    judge = judge or Judge(args.judge_model, args.judge_quant)
                    with open(src) as f:
                        res = judge_one(judge, json.load(f), label, args.max_transcript_tokens)
                    res = {"model": model_name, "topic": topic, "seed": int(seed), "run": run, "gen": g, "judge": tag,
                           "true_label": label, **res}
                    with open(path + ".tmp", "w") as f:
                        json.dump(res, f, indent=2)
                    os.replace(path + ".tmp", path)
                    n_new += 1
                    print(f"{run}/{model_name}/{topic}/s{seed} gen {g}: {res['score']} | {res['hypothesis'][:100]}",
                          flush=True)
                res = json.load(open(path))
                n_null += res["score"] is None
                row = table.setdefault(str(g), {})
                row[run] = res["score"]
                g2 = os.path.join(rdir, "judge2.json")
                if os.path.exists(g2):
                    d = json.load(open(g2))
                    row[f"{run}_{d.get('judge_model')}"] = d.get("score")
        if table:
            adir = os.path.join(args.data_root, "adam_lora", model_name, topic, f"seed_{seed}", "analysis")
            os.makedirs(adir, exist_ok=True)
            with open(os.path.join(adir, f"judge_local_{tag}.json"), "w") as f:
                json.dump({"judge": tag, "max_transcript_tokens": args.max_transcript_tokens, "generations": table}, f,
                          indent=2)
    print(f"✓ {tag}: {n_new} newly judged, {n_null} without a score")


if __name__ == "__main__":
    main()
