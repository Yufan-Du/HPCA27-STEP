#!/usr/bin/env python3
"""Collect the per-workload speedup results into results/speedup.{csv,md}.

With a third argument ``tpu-v6e``, collects the TPU results into results/speedup_tpu.{csv,md}.
"""

import csv
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from env_info import environment  # noqa: E402

WORKLOADS = [
    ("rope", "RoPE"), ("layernorm", "LayerNorm"), ("attention_core", "MHA"), ("gqa", "GQA"),
    ("mha_qkv_proj", "QKV Proj"), ("norm_qkproj", "Norm+QKProj"), ("qknorm", "QKNorm"),
    ("ffn_block", "SwiGLU FFN"), ("matmul_add_relu", "MatMul+ReLU"), ("mamba", "Mamba SSM"),
]


# Per target: workloads, raw-file and output prefix, baseline key and label, table title.
TARGETS = {
    "trn2": (WORKLOADS, "speedup", "neuronxcc_us", "NeuronXCC", "STEP vs NeuronXCC"),
    "tpu-v6e": ([w for w in WORKLOADS if w[0] != "mamba"], "speedup_tpu", "xla_us", "XLA",
                "STEP vs XLA on TPU v6e"),
}


def main(raw_dir, out_dir, target="trn2"):
    workloads, prefix, base, base_label, title = TARGETS[target]
    rows = []
    for key, label in workloads:
        path = os.path.join(raw_dir, f"{prefix}_{key}.json")
        r = {}
        if os.path.exists(path):
            data = json.load(open(path))
            r = data[0] if data else {}
        ok = bool(r) and not r.get("error") and r.get("step_us", 0) > 0 and r.get(base, 0) > 0
        rows.append({
            "workload": label,
            "case": key,
            "correct": "PASS" if r.get("correct") else ("FAIL" if r else "missing"),
            "max_err_pct": round(r["max_err_pct"], 4) if "max_err_pct" in r else "",
            base: round(r[base], 1) if ok else "",
            "step_us": round(r["step_us"], 1) if ok else "",
            "speedup": round(r[base] / r["step_us"], 2) if ok else "",
            "error": r.get("error") or ("" if r else "no result"),
        })
    good = [r["speedup"] for r in rows if r["speedup"] != "" and r["correct"] == "PASS"]
    geo = math.exp(sum(math.log(s) for s in good) / len(good)) if good else float("nan")

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{prefix}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    env = environment(target)
    lines = [f"# {title}", "",
             f"| Workload | Correct (max err %) | {base_label} (us) | STEP (us) | Speedup |",
             "|---|---|---|---|---|"]
    for r in rows:
        corr = f"{r['correct']} ({r['max_err_pct']})" if r["max_err_pct"] != "" else r["correct"]
        sp = f"{r['speedup']:.2f}x" if r["speedup"] != "" else (r["error"] or "-")
        lines.append(f"| {r['workload']} | {corr} | {r[base]} | {r['step_us']} | {sp} |")
    lines += ["", f"Geometric-mean speedup over {len(good)} workloads: **{geo:.2f}x**", "",
              "Environment:", ""]
    lines += [f"- {k}: {v}" for k, v in env.items()]
    with open(os.path.join(out_dir, f"{prefix}.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(*sys.argv[1:4])
