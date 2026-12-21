"""CP-SAT kernel scheduling formulation.

* one interval per (tile, stage), with chain precedence stage i -> i+1 inside a tile;
* NoOverlap per engine ("DMAR", "DMAW", "DMA", "TE", "VE", "SE", ...);
* one lifetime interval per buffer, [start(alloc_stage), end(free_stage));
* Cumulative(buffers) <= sram_max (KB, as produced by ``cp_bridge``);
* minimize the makespan.

Identical replicated tiles are symmetry-broken: stage-0 starts are non-decreasing in the
tile index.

``solve_case(case, timeout_s)`` returns ``dict(status, makespan, schedule, buffers,
sram_max, num_tiles)``; a schedule record is ``{tile_idx, stage_idx, engine, start, end}``
and a buffer record ``{tile_idx, label, size, start, end}``.
"""
from ortools.sat.python import cp_model


def solve_case(case, timeout_s=30, num_workers=8):
    tiles = case["tiles"]
    sram_max = int(case.get("sram_max", 1 << 30))
    horizon = 0
    for t in tiles:
        horizon += sum(int(s["duration"]) for s in t["stages"])
    horizon = max(1, horizon)
    m = cp_model.CpModel()
    per_engine = {}
    starts, ends = {}, {}
    buf_iv, buf_sz, buf_meta = [], [], []
    ends_all = []
    for ti, t in enumerate(tiles):
        prev_end = None
        for si, s in enumerate(t["stages"]):
            d = max(1, int(s["duration"]))
            st = m.NewIntVar(0, horizon, f"s{ti}_{si}")
            en = m.NewIntVar(0, horizon, f"e{ti}_{si}")
            iv = m.NewIntervalVar(st, d, en, f"i{ti}_{si}")
            per_engine.setdefault(s["engine"], []).append(iv)
            if prev_end is not None:
                m.Add(st >= prev_end)
            prev_end = en
            starts[(ti, si)] = st; ends[(ti, si)] = en
        ends_all.append(prev_end)
        for b in t.get("buffers", []):
            a, f = int(b["alloc_stage"]), int(b["free_stage"])
            bs = starts[(ti, a)]; be = ends[(ti, f)]
            size = m.NewIntVar(1, horizon, f"bl{ti}_{b.get('label','')}")
            m.Add(size == be - bs)
            iv = m.NewIntervalVar(bs, size, be, f"b{ti}_{b.get('label','')}")
            buf_iv.append(iv); buf_sz.append(int(b["size"]))
            buf_meta.append((ti, b.get("label", ""), int(b["size"]), bs, be))
    for eng, ivs in per_engine.items():
        m.AddNoOverlap(ivs)
    if buf_iv:
        m.AddCumulative(buf_iv, buf_sz, sram_max)
    for ti in range(len(tiles) - 1):
        if tiles[ti]["stages"] == tiles[ti + 1]["stages"]:
            m.Add(starts[(ti, 0)] <= starts[(ti + 1, 0)])
    T = m.NewIntVar(0, horizon, "T")
    m.AddMaxEquality(T, ends_all)
    m.Minimize(T)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(timeout_s)
    solver.parameters.num_workers = num_workers
    st = solver.Solve(m)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return {"status": "INFEASIBLE", "makespan": None, "schedule": [], "buffers": [],
                "sram_max": sram_max, "num_tiles": len(tiles)}
    sched = []
    for ti, t in enumerate(tiles):
        for si, s in enumerate(t["stages"]):
            sched.append({"tile_idx": ti, "stage_idx": si, "engine": s["engine"],
                          "start": solver.Value(starts[(ti, si)]), "end": solver.Value(ends[(ti, si)])})
    bufs = [{"tile_idx": ti, "label": lb, "size": sz, "start": solver.Value(bs), "end": solver.Value(be)}
            for (ti, lb, sz, bs, be) in buf_meta]
    return {"status": "OPTIMAL" if st == cp_model.OPTIMAL else "FEASIBLE",
            "makespan": solver.Value(T), "schedule": sched, "buffers": bufs,
            "sram_max": sram_max, "num_tiles": len(tiles)}
