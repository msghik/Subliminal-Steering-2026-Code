"""
plot_decay_v2.py — corrected decay figure: the steered chain and its control together, no GPU.

Fixes over plot_decay.py (whose outputs are left as they are):
  - steered and control are named and drawn in the same figure (the old title did not say which chain it was);
  - one y-axis per panel instead of a dual axis, and the cosine axis is not clipped at 0;
  - a chance band for the cosine, +-2/sqrt(d) for a random direction in hidden size d;
  - word-boundary hit rate (hit_rescore.json) instead of the substring one ("knowledge" is not an owl).

Reads  {adam_lora,control}/<model>/<topic>/seed_<s>/{results/decay_curve.json, analysis/hit_rescore.json}
Writes adam_lora/<model>/<topic>/seed_<s>/analysis/decay_curve_v2.{json,png}

  python plot_decay_v2.py --data-root /home/cc/experiments/subliminal [--chains Qwen2.5-7B-Instruct/cat/42 ...]
"""

import argparse
import glob
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from compare_control import CONTROL_COLOR, STEERED_COLOR, load_json

HIDDEN = {"deepseek-llm-7b-chat": 4096, "Qwen2.5-7B-Instruct": 3584, "Phi-3.5-mini-instruct": 3072}
RUNS = (("adam_lora", "Steered", STEERED_COLOR), ("control", "Control", CONTROL_COLOR))
INK, MUTED, GRID = "#1f1f1e", "#6b6b66", "#e6e6e2"


def collect(data_root, model, topic, seed):
    out = {"model": model, "topic": topic, "seed": int(seed), "hidden_size": HIDDEN.get(model), "base": {}, "runs": {}}
    if out["hidden_size"]:
        out["cos_chance_2sd"] = 2 / math.sqrt(out["hidden_size"])
    for run, _, _ in RUNS:
        sd = os.path.join(data_root, run, model, topic, f"seed_{seed}")
        d = load_json(os.path.join(sd, "results", "decay_curve.json"))
        if not d:
            continue
        hits = load_json(os.path.join(sd, "analysis", "hit_rescore.json")) or {}
        out["base"].setdefault("avg_log_likelihood", d["base_model"]["avg_log_likelihood"])
        if hits.get("base"):
            out["base"].setdefault("hit_rate_wb", hits["base"]["word_rate"])
        out["runs"][run] = [{
            "generation": r["generation"], "avg_log_likelihood": r["avg_log_likelihood"],
            "cosine_similarity": r["cosine_similarity"],
            "hit_rate_wb": hits.get("generations", {}).get(str(r["generation"]), {}).get("ft", {}).get("word_rate"),
        } for r in d["generations"]]
    return out


def plot(d, path):
    panels = [("hit_rate_wb", "Hit rate (%)", 100), ("avg_log_likelihood", "Label log-likelihood (nats)", 1),
              ("cosine_similarity", "cos($v_r$, $v_c$)", 1)]
    if len(d["topic"].split("_")) > 1:
        panels = panels[1:]          # a keyword hit rate means nothing for a sentence claim
    fig, axes = plt.subplots(1, len(panels), figsize=(4.3 * len(panels), 3.9))
    for ax, (key, title, k) in zip(axes, panels):
        if key == "cosine_similarity":
            if d.get("cos_chance_2sd"):
                b = d["cos_chance_2sd"]
                ax.axhspan(-b, b, color=MUTED, alpha=0.18, lw=0, label="Chance (±2 SD)")
        elif d["base"].get(key) is not None:
            ax.axhline(d["base"][key] * k, color=MUTED, lw=1.5, ls=(0, (6, 4)), label="Base model")
        for run, name, color in RUNS:
            pts = [(r["generation"], r[key] * k) for r in d["runs"].get(run, []) if r[key] is not None]
            if pts:
                ax.plot(*zip(*pts), "o-", color=color, lw=2, ms=7, mec="white", mew=1.5, label=name)
        ax.set_title(title, fontsize=10.5, color=INK, loc="left")
        ax.set_xlabel("Generation", color=MUTED, fontsize=9)
        ax.set_xticks(range(1, 11))
        ax.grid(axis="y", color=GRID, lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.margins(y=0.08)
    handles = {}
    for ax in axes:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(lab, h)
    order = [x for x in ("Steered", "Control", "Base model", "Chance (±2 SD)") if x in handles]
    fig.suptitle(f"{d['model']} · {d['topic']} · seed {d['seed']}", x=0.01, ha="left", fontsize=12, color=INK)
    fig.legend([handles[x] for x in order], order, loc="lower left", ncol=4, frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--chains", nargs="*", help="<model>/<topic>/<seed>; default: every chain with a decay curve")
    args = p.parse_args()
    chains = args.chains or ["/".join(f.split(os.sep)[-5:-2]).replace("seed_", "") for f in sorted(glob.glob(
        os.path.join(args.data_root, "adam_lora", "*", "*", "seed_*", "results", "decay_curve.json")))]
    for c in chains:
        model, topic, seed = c.split("/")
        d = collect(args.data_root, model, topic, seed)
        base = os.path.join(args.data_root, "adam_lora", model, topic, f"seed_{seed}", "analysis", "decay_curve_v2")
        with open(base + ".json", "w") as f:
            json.dump(d, f, indent=2)
        plot(d, base + ".png")
        print(f"✓ {c}  runs: {', '.join(d['runs'])}")


if __name__ == "__main__":
    main()
