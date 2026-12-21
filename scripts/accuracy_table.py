#!/usr/bin/env python3
"""Collect the accuracy experiment into results/accuracy.{csv,md}."""

import csv
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from env_info import environment  # noqa: E402
from speedup_table import WORKLOADS  # noqa: E402


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2.0 + 1
        i = j + 1
    return r


def spearman(a, b, min_n=3):
    if len(a) < min_n or len(set(a)) < 2 or len(set(b)) < 2:
        return None
    ra, rb = ranks(a), ranks(b)
    ma, mb = statistics.mean(ra), statistics.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den if den else None


def fmt(x, pct=False):
    if x is None:
        return "-"
    return f"{100 * x:.1f}%" if pct else f"{x:.3f}"


def main(raw_path, out_dir, seed):
    data = json.load(open(raw_path))
    rows = []
    for r in data:
        ok = r.get("measured_us", 0) > 0 and r.get("estimated_us") is not None and "error" not in r
        rows.append({
            "workload": dict(WORKLOADS).get(r["workload"], r["workload"]),
            "case": r["workload"],
            "kernel": r.get("kernel", ""),
            "selected": r.get("selected", ""),
            "config": r.get("config", ""),
            "measured_us": round(r["measured_us"], 1) if ok else "",
            "estimated_us": round(r["estimated_us"], 1) if ok else "",
            "rel_err": round(r["estimated_us"] / r["measured_us"] - 1, 4) if ok else "",
            "estimate_status": r.get("estimate_status", ""),
            "error": r.get("error", ""),
        })
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "accuracy.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    lines = ["# Latency estimation accuracy", "",
             "Spearman per workload where it has at least 5 kernels.", "",
             "| Workload | Kernels | Spearman | Median abs err |",
             "|---|---|---|---|"]
    meas_all, rep_all, err_all = [], [], []
    for key, label in WORKLOADS:
        good = [r for r in rows if r["case"] == key and r["measured_us"] != ""]
        meas = [r["measured_us"] for r in good]
        rep = [r["estimated_us"] for r in good]
        err = [abs(r["rel_err"]) for r in good]
        meas_all += meas
        rep_all += rep
        err_all += err
        lines.append(f"| {label} | {len(good)} | {fmt(spearman(rep, meas, 5))} | "
                     f"{fmt(statistics.median(err) if err else None, pct=True)} |")
    lines.append(f"| Pooled | {len(err_all)} | {fmt(spearman(rep_all, meas_all))} | "
                 f"{fmt(statistics.median(err_all) if err_all else None, pct=True)} |")
    lines += ["", "Environment:", ""]
    lines += [f"- {k}: {v}" for k, v in environment().items()]
    lines += [f"- sampling seed: {seed}"]
    with open(os.path.join(out_dir, "accuracy.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "0")
