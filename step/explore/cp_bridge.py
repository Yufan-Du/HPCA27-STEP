"""
CP-SAT Bridge: Convert STEP stage data → CP solver format, solve, extract slack.

Two-level decoupled optimization:
  Lower (Temporal): CP-SAT solver finds min-makespan schedule
  Upper (Spatial):  Uses slack feedback to guide tiling exploration

Usage:
    from step.explore.cp_bridge import stages_to_cpcase, solve_cp, compute_slack

    # Convert STEP stages to CP case
    stages, per_tile_sbuf, ... = build_stages_from_group(group, tile_m, tile_n)
    cp_case = stages_to_cpcase(stages, per_tile_sbuf, n_tiles, sram_mb=24)

    # Solve with CP-SAT
    result = solve_cp(cp_case, timeout_s=30)

    # Extract slack for feedback
    slack = compute_slack(cp_case, result)
"""

import sys
import math
import statistics
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Set
from dataclasses import dataclass, field


from ..codegen.nki_ops import Engine
from .decoupled_scheduler import solve_case

# Engine name mapping: STEP → CP solver
ENGINE_MAP = {
    Engine.DMA_READ:  "DMAR",
    Engine.DMA_WRITE: "DMAW",
    Engine.DMA:       "DMA",
    Engine.TENSOR:    "TE",
    Engine.VECTOR:    "VE",
    Engine.SCALAR:    "SE",
}


@dataclass
class SlackInfo:
    """Slack feedback from CP solution for upper-level guidance."""
    makespan: float          # Optimal makespan (us)
    status: str              # OPTIMAL or FEASIBLE
    sram_peak_mb: float      # Peak SRAM usage
    sram_slack_mb: float     # sram_max - sram_peak
    engine_utilization: Dict[str, float]  # Per-engine busy fraction
    bottleneck_engine: str   # Most utilized engine
    ii_values: List[float]   # Per-tile initiation intervals
    ii_steady: float         # Steady-state II (median of middle values)
    d_eff: int               # Effective depth (max concurrent tiles)
    pattern_type: str        # "regular", "quasi-periodic", "irregular"


@dataclass
class TokenEdge:
    """A dependency edge between two (tile, stage) tasks."""
    src_tile: int       # predecessor tile
    src_stage: int      # predecessor stage (within tile)
    dst_tile: int       # successor tile
    dst_stage: int      # successor stage
    edge_type: str      # "engine" | "sram"


@dataclass
class TokenGraph:
    """Dependency DAG extracted from a CP schedule."""
    edges: List[TokenEdge]
    n_tiles: int
    n_stages: int
    # O(1) lookup: predecessors[(dst_tile, dst_stage)] = [(src_tile, src_stage), ...]
    predecessors: Dict[Tuple[int, int], List[Tuple[int, int]]] = field(default_factory=dict)

    def build_index(self):
        """Build predecessor lookup from edges."""
        self.predecessors = {}
        for e in self.edges:
            key = (e.dst_tile, e.dst_stage)
            self.predecessors.setdefault(key, []).append((e.src_tile, e.src_stage))


@dataclass
class ElasticTemplate:
    """Modulo-decomposed token graph for scaling to arbitrary tile counts."""
    prologue_edges: List[TokenEdge]   # edges involving tiles 0..P-1
    steady_edges: List[TokenEdge]     # one cycle of L tiles (relative tile indices)
    epilogue_edges: List[TokenEdge]   # edges involving last E tiles (relative)
    prologue_len: int   # P
    cycle_len: int      # L
    epilogue_len: int   # E
    n_stages: int


def stages_to_cpcase(stages, per_tile_sbuf_bytes: int,
                           n_tiles: int, sram_mb: float = 24.0,
                           broadcast_sbuf_bytes: int = 0,
                           name: str = "step_workload") -> dict:
    """Convert STEP stage sequence → CP case dict.

    Args:
        stages: List[Stage] from build_stages_from_group()
        per_tile_sbuf_bytes: SBUF bytes per tile (tiled inputs + outputs)
        n_tiles: Number of tiles to schedule
        sram_mb: SRAM capacity in MB
        broadcast_sbuf_bytes: Static SBUF for broadcast inputs (subtracted from capacity)
        name: Case name for identification

    Returns:
        CP case dict ready for solve_case()
    """
    # Convert stages to CP solver format
    # Time unit is 0.1 us, so sub-microsecond latencies are kept
    TIME_SCALE = 10  # units per us
    cp_stages = []
    for s in stages:
        engine_name = ENGINE_MAP.get(s.engine, str(s.engine))
        duration = max(1, round(s.latency_us * TIME_SCALE))
        cp_stages.append({
            "engine": engine_name,
            "duration": duration,
        })

    # Buffer model: each tile has input and output buffers
    # Input buffer: allocated at DMA_READ start, freed when last compute finishes
    # Output buffer: allocated at first compute start, freed at DMA_WRITE end
    n_stages = len(cp_stages)

    # Find stage indices
    dma_read_idx = None
    dma_write_idx = None
    first_compute_idx = None
    last_compute_idx = None

    for i, s in enumerate(stages):
        if s.engine == Engine.DMA_READ and dma_read_idx is None:
            dma_read_idx = i
        if s.engine == Engine.DMA_WRITE:
            dma_write_idx = i
        if s.engine not in (Engine.DMA_READ, Engine.DMA_WRITE, Engine.DMA):
            if first_compute_idx is None:
                first_compute_idx = i
            last_compute_idx = i

    if dma_read_idx is None:
        dma_read_idx = 0
    if dma_write_idx is None:
        dma_write_idx = n_stages - 1
    if first_compute_idx is None:
        first_compute_idx = 1
    if last_compute_idx is None:
        last_compute_idx = n_stages - 2

    # Per-tile SBUF = input_tile + output_tile
    # Split roughly: input = 60%, output = 40% (heuristic for norm+proj patterns)
    input_buf_mb = per_tile_sbuf_bytes * 0.6 / (1024 * 1024)
    output_buf_mb = per_tile_sbuf_bytes * 0.4 / (1024 * 1024)

    # CP-SAT requires integers. Use KB as unit for SRAM.
    input_buf_kb = int(per_tile_sbuf_bytes * 0.6 / 1024)
    output_buf_kb = int(per_tile_sbuf_bytes * 0.4 / 1024)

    buffers = [
        {
            "size": max(1, input_buf_kb),
            "alloc_stage": dma_read_idx,
            "free_stage": last_compute_idx,
            "label": "in"
        },
        {
            "size": max(1, output_buf_kb),
            "alloc_stage": first_compute_idx,
            "free_stage": dma_write_idx,
            "label": "out"
        },
    ]

    # Effective SRAM = total - broadcast (weights stay resident), in KB
    effective_sram_kb = int((sram_mb * 1024) - broadcast_sbuf_bytes / 1024)

    tile_spec = {
        "stages": cp_stages,
        "buffers": buffers,
    }
    if n_tiles > 1:
        tile_spec["replicate"] = n_tiles

    return {
        "name": name,
        "description": f"Auto-generated from STEP: {n_tiles} tiles, {n_stages} stages",
        "sram_max": effective_sram_kb,
        "tiles": [tile_spec],
    }


def solve_cp(cp_case: dict, timeout_s: int = 30) -> dict:
    """Run CP-SAT solver on a case.

    Expands 'replicate' directives before solving (solve_case expects
    already-expanded tiles).

    Returns:
        Result dict with keys: status, makespan, schedule, buffers, sram_max, num_tiles
    """
    import copy

    # Expand replicate directives 
    expanded_tiles = []
    for tile_def in cp_case["tiles"]:
        n = tile_def.get("replicate", 1)
        for _ in range(n):
            expanded_tiles.append(copy.deepcopy(tile_def))
    expanded_case = {**cp_case, "tiles": expanded_tiles}

    result = solve_case(expanded_case, timeout_s=timeout_s)
    if result is None:
        raise RuntimeError("CP-SAT solver returned no solution (infeasible or timeout)")
    return result


def compute_slack(cp_case: dict, result: dict) -> SlackInfo:
    """Extract slack metrics from CP solution for upper-level feedback.

    Args:
        cp_case: Input case dict
        result: CP solver output

    Returns:
        SlackInfo with SRAM slack, engine utilization, II analysis, pattern type
    """
    TIME_SCALE = 10  # CP uses 0.1us units
    raw_makespan = result["makespan"]
    makespan = raw_makespan / TIME_SCALE  # Convert back to microseconds
    schedule = result["schedule"]
    buffers = result.get("buffers", [])
    sram_max = result["sram_max"]

    # 1. SRAM peak and slack (values in KB from CP solver)
    sram_peak = _compute_sram_peak(buffers, makespan)
    sram_slack = sram_max - sram_peak
    # Convert to MB for reporting
    sram_peak_mb = sram_peak / 1024
    sram_slack_mb = sram_slack / 1024

    # 2. Engine utilization (all in raw CP time units for consistency)
    engine_busy = {}
    for rec in schedule:
        eng = rec["engine"]
        duration = rec["end"] - rec["start"]
        engine_busy[eng] = engine_busy.get(eng, 0) + duration
    engine_util = {eng: busy / raw_makespan for eng, busy in engine_busy.items()}
    bottleneck = max(engine_util, key=engine_util.get) if engine_util else "unknown"

    # 3. Initiation interval analysis
    num_tiles = result["num_tiles"]
    tile_starts = {}
    for rec in schedule:
        tid = rec["tile_idx"]
        if tid not in tile_starts or rec["start"] < tile_starts[tid]:
            tile_starts[tid] = rec["start"]

    sorted_starts = [tile_starts[t] for t in sorted(tile_starts.keys())]
    ii_values = [(sorted_starts[i+1] - sorted_starts[i]) / TIME_SCALE
                 for i in range(len(sorted_starts) - 1)] if len(sorted_starts) > 1 else [makespan]

    # Steady-state II (exclude first and last which have prologue/epilogue effects)
    if len(ii_values) >= 4:
        ii_steady = statistics.median(ii_values[1:-1])
    elif len(ii_values) >= 2:
        ii_steady = statistics.median(ii_values)
    else:
        ii_steady = ii_values[0] if ii_values else makespan

    # 4. Effective depth (max concurrent tiles at any time)
    d_eff = _compute_d_eff(schedule)

    # 5. Pattern classification
    if len(ii_values) <= 1:
        pattern_type = "single"
    elif all(abs(ii - ii_steady) / max(ii_steady, 1) < 0.05 for ii in ii_values[1:-1] if ii_values[1:-1]):
        pattern_type = "regular"
    elif len(set(round(ii) for ii in ii_values)) <= 3:
        pattern_type = "quasi-periodic"
    else:
        pattern_type = "irregular"

    return SlackInfo(
        makespan=makespan,
        status=result["status"],
        sram_peak_mb=sram_peak_mb,
        sram_slack_mb=sram_slack_mb,
        engine_utilization=engine_util,
        bottleneck_engine=bottleneck,
        ii_values=ii_values,
        ii_steady=ii_steady,
        d_eff=d_eff,
        pattern_type=pattern_type,
    )


def _compute_sram_peak(buffers: list, makespan: int) -> float:
    """Compute peak SRAM usage across all time steps."""
    if not buffers:
        return 0.0

    peak = 0.0
    # Check at each event boundary
    events = set()
    for b in buffers:
        events.add(b["start"])
        events.add(b["end"])

    for t in sorted(events):
        usage = sum(b["size"] for b in buffers
                   if b["start"] <= t < b["end"])
        peak = max(peak, usage)

    return peak


def _compute_d_eff(schedule: list) -> int:
    """Max concurrent tiles at any time point."""
    if not schedule:
        return 0

    events = []
    tile_active = {}  # tile_id → (min_start, max_end)
    for rec in schedule:
        tid = rec["tile_idx"]
        if tid not in tile_active:
            tile_active[tid] = [rec["start"], rec["end"]]
        else:
            tile_active[tid][0] = min(tile_active[tid][0], rec["start"])
            tile_active[tid][1] = max(tile_active[tid][1], rec["end"])

    for tid, (start, end) in tile_active.items():
        events.append((start, 1))
        events.append((end, -1))

    events.sort()
    concurrent = 0
    max_concurrent = 0
    for _, delta in events:
        concurrent += delta
        max_concurrent = max(max_concurrent, concurrent)

    return max_concurrent


# =============================================================================
# EXPLORER INTEGRATION
# =============================================================================

def cp_validate_top_k(group, tile_m, tile_n, n_tiles, top_k_configs,
                       sram_mb=24.0, verbose=False):
    """Validate top-K DES candidates with CP-SAT solver.

    Called after DES-based exploration to verify ranking and extract slack.
    Only runs CP on the top-K candidates (expensive, but K is small).

    Args:
        group: FusionGroup
        tile_m, tile_n: Memory tile sizes
        n_tiles: Number of tiles
        top_k_configs: List of (structural_config, des_makespan) tuples
        sram_mb: SRAM capacity
        verbose: Print details

    Returns:
        List of (config, des_ms, cp_ms, slack_info) tuples, sorted by CP makespan.
    """
    from .engine_cost import build_stages_from_group

    try:
        stages, per_tile_sbuf, batch_total, broadcast_sbuf, snm = \
            build_stages_from_group(group, tile_m, tile_n)
    except Exception:
        return []

    results = []
    for config, des_ms in top_k_configs:
        try:
            cp_case = stages_to_cpcase(
                stages, per_tile_sbuf, n_tiles,
                sram_mb=sram_mb,
                broadcast_sbuf_bytes=broadcast_sbuf,
                name=f"validate_{group.name}"
            )
            cp_result = solve_cp(cp_case)
            slack = compute_slack(cp_case, cp_result)

            results.append((config, des_ms, slack.makespan, slack))

            if verbose:
                gap = (des_ms / slack.makespan - 1) * 100 if slack.makespan > 0 else 0
                print(f"      [CP] config={config}: DES={des_ms:.1f} CP={slack.makespan:.1f} "
                      f"gap={gap:+.1f}% pattern={slack.pattern_type}")

        except Exception as e:
            if verbose:
                print(f"      [CP] config={config}: FAILED {str(e)[:40]}")

    # Sort by CP makespan
    results.sort(key=lambda r: r[2])
    return results


# =============================================================================
# SLACK EXTRACTION & PRIORITY SCALING
# =============================================================================

def extract_engine_ordering(cp_result: dict) -> Dict[str, List[Tuple[int, int]]]:
    """Extract per-engine task ordering from CP schedule.

    For each engine, returns the ordered sequence of (tile_idx, stage_idx)
    tasks as scheduled by CP. This captures the cross-tile interleaving
    chosen by CP (e.g., QK-PV alternation on TensorE).

    Args:
        cp_result: Result from solve_cp()

    Returns:
        Dict mapping engine name → [(tile_idx, stage_idx), ...] in schedule order
    """
    schedule = cp_result["schedule"]

    # Reconstruct stage indices (CP doesn't provide them)
    tile_records: Dict[int, list] = {}
    for rec in schedule:
        tid = rec["tile_idx"]
        tile_records.setdefault(tid, []).append(rec)

    # Build (tile, stage) → engine mapping and schedule time
    task_info: List[Tuple[str, int, int, int]] = []  # (engine, tile, stage, start)
    for tid, recs in tile_records.items():
        recs.sort(key=lambda r: r["start"])
        for sid, rec in enumerate(recs):
            task_info.append((rec["engine"], tid, sid, rec["start"]))

    # Group by engine and sort by start time
    engine_ordering: Dict[str, List[Tuple[int, int]]] = {}
    for eng, tid, sid, start in task_info:
        engine_ordering.setdefault(eng, []).append((tid, sid, start))

    result = {}
    for eng, tasks in engine_ordering.items():
        tasks.sort(key=lambda t: t[2])  # sort by start time
        result[eng] = [(tid, sid) for tid, sid, _ in tasks]

    return result


def build_cp_priority_map(cp_result: dict, stages: list) -> Dict[int, Dict[int, float]]:
    """Build dispatch priority map from CP schedule's engine ordering.

    Creates a priority value for each (tile, stage) based on CP's per-engine
    ordering. Lower priority = should be dispatched first.

    This captures CP's critical interleaving patterns (e.g., QK-PV alternation
    on TensorE for attention) as DES dispatch priorities.

    Args:
        cp_result: Result from solve_cp()
        stages: Stage list (to map engine names back to DES engines)

    Returns:
        priority[tile_id][stage_id] = float (lower = higher priority)
    """
    engine_ordering = extract_engine_ordering(cp_result)

    # Build priority map: position in engine ordering = priority
    priority: Dict[int, Dict[int, float]] = {}

    for eng, tasks in engine_ordering.items():
        for pos, (tid, sid) in enumerate(tasks):
            if tid not in priority:
                priority[tid] = {}
            priority[tid][sid] = float(pos)

    return priority


def scale_engine_priority(priority: Dict[int, Dict[int, float]],
                           n_small: int, n_large: int,
                           n_stages: int) -> Dict[int, Dict[int, float]]:
    """Scale CP engine priority from small to large tile count.

    Tiles below n_small keep their CP priorities. Tile t >= n_small takes the
    priority of tile t % n_small, offset by (t // n_small) * (max_priority + 1)
    so that the CP ordering repeats in each cycle.

    Args:
        priority: priority[tile][stage] from build_cp_priority_map on n_small tiles
        n_small: Number of tiles in CP solution
        n_large: Target number of tiles

    Returns:
        Scaled priority map for n_large tiles
    """
    if n_large <= n_small:
        return {t: dict(s) for t, s in priority.items() if t < n_large}

    # For each stage, compute the tile ordering from CP
    # Then scale that ordering to n_large tiles
    scaled: Dict[int, Dict[int, float]] = {}

    for sid in range(n_stages):
        # Get (tile, priority) sorted by priority (= CP dispatch order for this stage)
        tile_prios = sorted(
            [(t, priority[t][sid]) for t in priority if sid in priority.get(t, {})],
            key=lambda tp: tp[1]
        )

        if not tile_prios:
            continue

        tile_order = [tp[0] for tp in tile_prios]  # tiles sorted by dispatch priority

        # Modulo scaling: map tile j to CP tile j % n_small, offset by cycle
        for t in range(n_large):
            if t not in scaled:
                scaled[t] = {}

            if t < n_small:
                # Direct copy from CP
                scaled[t][sid] = priority[t][sid]
            else:
                # Map to CP tile and offset
                cp_tile = t % n_small
                cycle = t // n_small
                base_prio = priority[cp_tile][sid]
                # Offset by cycle * max_priority to maintain ordering across cycles
                max_prio = max(p for _, p in tile_prios)
                scaled[t][sid] = base_prio + cycle * (max_prio + 1)

    return scaled


def extract_task_slack(cp_result: dict) -> Dict[int, Dict[int, float]]:
    """Extract per-task slack from CP schedule via backward pass.

    Slack = latest_start - actual_start. Zero-slack tasks form the critical path.

    Args:
        cp_result: Result from solve_cp() with 'schedule', 'makespan', 'num_tiles'

    Returns:
        slack[tile_idx][stage_idx] = float (in CP time units)
    """
    schedule = cp_result["schedule"]
    makespan = cp_result["makespan"]

    # 1. Parse actual start/end per (tile, stage)
    # CP schedule records don't have stage_idx — infer from start-time order within each tile
    actual_start: Dict[Tuple[int, int], int] = {}
    actual_end: Dict[Tuple[int, int], int] = {}
    duration: Dict[Tuple[int, int], int] = {}

    num_tiles = cp_result["num_tiles"]

    # Group records by tile, sort by start time to assign stage indices
    tile_records: Dict[int, list] = {}
    for rec in schedule:
        tid = rec["tile_idx"]
        tile_records.setdefault(tid, []).append(rec)

    n_stages_per_tile = 0
    for tid, recs in tile_records.items():
        recs.sort(key=lambda r: r["start"])
        for sid, rec in enumerate(recs):
            actual_start[(tid, sid)] = rec["start"]
            actual_end[(tid, sid)] = rec["end"]
            duration[(tid, sid)] = rec["end"] - rec["start"]
        n_stages_per_tile = max(n_stages_per_tile, len(recs))

    # 2. Build engine ordering: for each engine, sort tasks by start time
    engine_tasks: Dict[str, List[Tuple[int, int]]] = {}
    for tid, recs in tile_records.items():
        recs_sorted = sorted(recs, key=lambda r: r["start"])
        for sid, rec in enumerate(recs_sorted):
            eng = rec["engine"]
            engine_tasks.setdefault(eng, []).append((tid, sid))

    # Sort each engine's tasks by start time
    for eng in engine_tasks:
        engine_tasks[eng].sort(key=lambda ts: actual_start[ts])

    # Build engine successor map: (tile, stage) -> next task on same engine
    engine_next: Dict[Tuple[int, int], Tuple[int, int]] = {}
    for eng, tasks in engine_tasks.items():
        for i in range(len(tasks) - 1):
            engine_next[tasks[i]] = tasks[i + 1]

    # 3. Backward pass: compute latest_start for each task
    # latest_end = min(intra_tile_successor.latest_start, engine_successor.latest_start)
    # latest_start = latest_end - duration
    latest_start: Dict[Tuple[int, int], int] = {}

    # Process in reverse topological order (highest tile×stage first)
    all_tasks = sorted(actual_start.keys(), key=lambda ts: (-ts[0], -ts[1]))

    # Two passes to handle both dependencies converging
    for _ in range(2):  # fixed two passes
        for (tid, sid) in all_tasks:
            latest_end = makespan  # default: can finish at makespan

            # Intra-tile successor: (tid, sid+1)
            succ_key = (tid, sid + 1)
            if succ_key in latest_start:
                latest_end = min(latest_end, latest_start[succ_key])

            # Engine successor
            eng_succ = engine_next.get((tid, sid))
            if eng_succ is not None and eng_succ in latest_start:
                latest_end = min(latest_end, latest_start[eng_succ])

            latest_start[(tid, sid)] = latest_end - duration[(tid, sid)]

    # 4. Compute slack = latest_start - actual_start
    slack: Dict[int, Dict[int, float]] = {}
    for (tid, sid), ls in latest_start.items():
        if tid not in slack:
            slack[tid] = {}
        slack[tid][sid] = ls - actual_start[(tid, sid)]

    return slack


def scale_slack_priority(slack: Dict[int, Dict[int, float]],
                          n_small: int,
                          n_large: int) -> Dict[int, Dict[int, float]]:
    """Scale slack priorities from a small CP instance to a larger tile count.

    Three-phase scaling:
      - Prologue (tiles 0..P-1): copy CP's slack directly
      - Steady-state (tiles P..N-E-1): modulo-repeat the cycle
      - Epilogue (tiles N-E..N-1): copy CP's last E tiles

    Args:
        slack: slack[tile][stage] from extract_task_slack() on n_small tiles
        n_small: Number of tiles in the CP solution
        n_large: Target number of tiles

    Returns:
        priority[tile][stage] for n_large tiles (lower = higher priority)
    """
    if n_large <= n_small:
        # Just return the existing slack (possibly trimmed)
        return {t: dict(s) for t, s in slack.items() if t < n_large}

    # Get stage count from any tile
    any_tile = next(iter(slack.values()))
    n_stages = len(any_tile)

    # Detect prologue length P and epilogue length E by comparing
    # consecutive tile slack profiles for stabilization
    def _profile(tid):
        return tuple(slack.get(tid, {}).get(s, 0) for s in range(n_stages))

    profiles = [_profile(t) for t in range(n_small)]

    # Find prologue end: first tile where profile matches the next tile
    P = 1  # at least 1 prologue tile
    for t in range(1, n_small - 1):
        # Check if profiles stabilized (consecutive tiles have similar pattern)
        if profiles[t] == profiles[t + 1]:
            P = t
            break
        # Also check if relative differences are small
        diffs = [abs(profiles[t][s] - profiles[t + 1][s]) for s in range(n_stages)]
        max_diff = max(diffs) if diffs else 0
        if max_diff <= 1:  # within 1 time unit = steady state
            P = t
            break
    else:
        # No exact match found; use half
        P = min(n_small // 3, n_small - 2)

    # Find epilogue start: scan from end
    E = 1  # at least 1 epilogue tile
    for t in range(n_small - 2, P, -1):
        if profiles[t] == profiles[t - 1]:
            E = n_small - t - 1
            break
        diffs = [abs(profiles[t][s] - profiles[t - 1][s]) for s in range(n_stages)]
        max_diff = max(diffs) if diffs else 0
        if max_diff <= 1:
            E = n_small - t - 1
            break
    else:
        E = min(n_small // 3, n_small - P - 1)

    E = max(E, 1)

    # Steady-state cycle: tiles P .. (n_small - E - 1)
    ss_start = P
    ss_end = n_small - E
    cycle_len = max(1, ss_end - ss_start)

    # Build scaled priority
    priority: Dict[int, Dict[int, float]] = {}

    for t in range(n_large):
        if t < P:
            # Prologue: copy directly
            src_t = t
        elif t >= n_large - E:
            # Epilogue: map to CP's last E tiles
            offset_from_end = n_large - t
            src_t = n_small - offset_from_end
        else:
            # Steady-state: modulo repeat
            ss_offset = (t - P) % cycle_len
            src_t = ss_start + ss_offset

        src_t = max(0, min(src_t, n_small - 1))
        priority[t] = dict(slack.get(src_t, {}))

    return priority


def des_with_cp_slack(stages, per_tile_sbuf: int, n_tiles: int,
                       cp_n_tiles: int = 16,
                       sram_mb: float = 24.0,
                       broadcast_sbuf_bytes: int = 0,
                       cp_case_override: dict = None,
                       name: str = "slack_des") -> dict:
    """Full pipeline: solve CP on small instance, extract slack, run DES with slack priority.

    Args:
        stages: Stage list from build_stages_from_group()
        per_tile_sbuf: Per-tile SBUF bytes
        n_tiles: Target number of tiles for DES
        cp_n_tiles: Number of tiles for CP solve (default 16)
        sram_mb: SRAM capacity
        broadcast_sbuf_bytes: Static SBUF for broadcast inputs
        cp_case_override: Pre-built CP case (skips stages_to_cpcase)
        name: Identifier

    Returns:
        Dict with slack_makespan, lifo_makespan, cp_makespan, and gaps
    """
    from .tile_scheduler import OoOTileScheduler

    # 1. Build and solve CP on small instance
    cp_n = min(cp_n_tiles, n_tiles)
    if cp_case_override is not None:
        cp_case = cp_case_override
    else:
        cp_case = stages_to_cpcase(stages, per_tile_sbuf, cp_n,
                                         sram_mb, broadcast_sbuf_bytes, name)
    cp_result = solve_cp(cp_case)
    cp_slack_info = compute_slack(cp_case, cp_result)

    # 2. Extract CP engine ordering as priority
    priority = build_cp_priority_map(cp_result, stages)

    # 3. Scale to target tile count
    n_stages = len(stages)
    priority = scale_engine_priority(priority, cp_n, n_tiles, n_stages)

    # 4. Run DES with slack priority
    available_sbuf = int(sram_mb * 1024 * 1024) - broadcast_sbuf_bytes
    available_sbuf = max(available_sbuf, 0)

    slack_scheduler = OoOTileScheduler(stages, n_tiles, per_tile_sbuf,
                                        sbuf_capacity=available_sbuf,
                                        slack_priority=priority)
    slack_result = slack_scheduler.schedule()

    # 5. Run DES with LIFO for comparison
    lifo_scheduler = OoOTileScheduler(stages, n_tiles, per_tile_sbuf,
                                       sbuf_capacity=available_sbuf)
    lifo_result = lifo_scheduler.schedule()

    # 6. Compute gaps
    cp_ms = cp_slack_info.makespan
    slack_ms = slack_result.makespan
    lifo_ms = lifo_result.makespan

    return {
        "name": name,
        "n_tiles": n_tiles,
        "cp_n_tiles": cp_n,
        "cp_makespan": cp_ms,
        "slack_makespan": slack_ms,
        "lifo_makespan": lifo_ms,
        "slack_vs_cp_gap": (slack_ms / cp_ms - 1) * 100 if cp_ms > 0 else 0,
        "lifo_vs_cp_gap": (lifo_ms / cp_ms - 1) * 100 if cp_ms > 0 else 0,
        "slack_vs_lifo_improvement": (lifo_ms / slack_ms - 1) * 100 if slack_ms > 0 else 0,
        "cp_status": cp_slack_info.status,
        "cp_d_eff": cp_slack_info.d_eff,
        "slack_d_eff": slack_result.d_eff,
        "lifo_d_eff": lifo_result.d_eff,
    }


# =============================================================================
# COMPARISON UTILITIES
# =============================================================================

def compare_des_vs_cp(stages, per_tile_sbuf: int, n_tiles: int,
                       structural_config=None, sram_mb: float = 24.0,
                       broadcast_sbuf_bytes: int = 0,
                       name: str = "comparison") -> dict:
    """Run both DES and CP on the same workload, return comparison.

    Args:
        stages: Stage list from build_stages_from_group()
        per_tile_sbuf: Per-tile SBUF bytes
        n_tiles: Number of tiles
        structural_config: Barrier positions for DES (None = no barriers)
        sram_mb: SRAM capacity
        broadcast_sbuf_bytes: Static SBUF for broadcast inputs
        name: Identifier

    Returns:
        Dict with des_makespan, cp_makespan, speedup, slack info
    """
    from .tile_scheduler import OoOTileScheduler
    from ..schedule.hardware import SRAM_USABLE

    # DES — use same available SRAM as CP (base - broadcast)
    available_sbuf = int(sram_mb * 1024 * 1024) - broadcast_sbuf_bytes
    available_sbuf = max(available_sbuf, 0)
    scheduler = OoOTileScheduler(stages, n_tiles, per_tile_sbuf,
                                  sbuf_capacity=available_sbuf,
                                  barrier_positions=structural_config or [])
    des_result = scheduler.schedule()

    # CP
    cp_case = stages_to_cpcase(stages, per_tile_sbuf, n_tiles, sram_mb,
                                     broadcast_sbuf_bytes, name)
    cp_result = solve_cp(cp_case)
    slack = compute_slack(cp_case, cp_result)

    return {
        "name": name,
        "n_tiles": n_tiles,
        "n_stages": len(stages),
        "des_makespan": des_result.makespan,
        "des_d_eff": des_result.d_eff,
        "cp_makespan": slack.makespan,
        "cp_d_eff": slack.d_eff,
        "cp_status": slack.status,
        "speedup": des_result.makespan / slack.makespan if slack.makespan > 0 else 0,
        "sram_slack_mb": slack.sram_slack_mb,
        "bottleneck": slack.bottleneck_engine,
        "ii_steady": slack.ii_steady,
        "pattern_type": slack.pattern_type,
        "engine_util": slack.engine_utilization,
    }


# =============================================================================
# TOKEN GRAPH: CP-SYNTHESIZED DEPENDENCY-DRIVEN PIPELINING
# =============================================================================

def extract_token_graph(cp_result: dict, sram_max_kb: int = 0) -> TokenGraph:
    """Extract dependency DAG from CP schedule.

    Two types of edges:
    1. Engine tokens: consecutive tasks on same engine → ordering edge
       (skip intra-tile edges since those are implicit)
    2. SRAM tokens: buffer deallocation → allocation edges when SRAM is tight

    Args:
        cp_result: Result from solve_cp()
        sram_max_kb: SRAM capacity in KB (0 = skip SRAM tokens)

    Returns:
        TokenGraph with all dependency edges and predecessor index
    """
    schedule = cp_result["schedule"]
    num_tiles = cp_result["num_tiles"]
    buffers = cp_result.get("buffers", [])

    # Reconstruct (tile, stage) → (engine, start, end)
    tile_records: Dict[int, list] = {}
    for rec in schedule:
        tid = rec["tile_idx"]
        tile_records.setdefault(tid, []).append(rec)

    # Assign stage indices by sorting within each tile by start time
    task_map: Dict[Tuple[int, int], dict] = {}  # (tile, stage) → {engine, start, end}
    n_stages = 0
    for tid, recs in tile_records.items():
        recs.sort(key=lambda r: r["start"])
        n_stages = max(n_stages, len(recs))
        for sid, rec in enumerate(recs):
            task_map[(tid, sid)] = {
                "engine": rec["engine"],
                "start": rec["start"],
                "end": rec["end"],
            }

    edges: List[TokenEdge] = []

    # --- Engine tokens ---
    # Group tasks by engine, sort by start time
    engine_tasks: Dict[str, List[Tuple[int, int, int]]] = {}  # engine → [(tile, stage, start)]
    for (tid, sid), info in task_map.items():
        engine_tasks.setdefault(info["engine"], []).append((tid, sid, info["start"]))

    for eng, tasks in engine_tasks.items():
        tasks.sort(key=lambda t: t[2])  # sort by start time
        for i in range(len(tasks) - 1):
            src_t, src_s, _ = tasks[i]
            dst_t, dst_s, _ = tasks[i + 1]
            # Skip intra-tile edges (same tile, consecutive stages — implicit)
            if src_t == dst_t and dst_s == src_s + 1:
                continue
            edges.append(TokenEdge(
                src_tile=src_t, src_stage=src_s,
                dst_tile=dst_t, dst_stage=dst_s,
                edge_type="engine",
            ))

    # --- SRAM tokens ---
    # SRAM back-pressure edges: when a tile's DMA_READ start is delayed
    # beyond the DMA_READ engine availability, it means SRAM was full.
    # Find which earlier tile's task completion enabled this DMA_READ.
    # The enabling task is the one whose end time matches the DMA_READ start.
    for tid in range(num_tiles):
        s0_info = task_map.get((tid, 0))
        if s0_info is None:
            continue
        dma_r_start = s0_info["start"]

        # Check if DMA_R engine was already free before this tile's s0 started
        prev_s0 = task_map.get((tid - 1, 0))
        engine_free_time = prev_s0["end"] if prev_s0 else 0

        if dma_r_start <= engine_free_time + 1:
            continue  # Engine-bound, not SRAM-bound

        # SRAM-bound: find which earlier tile's task end matches our s0 start
        best_src = None
        best_dist = float('inf')
        for earlier_tid in range(tid):
            for earlier_sid in range(n_stages):
                info = task_map.get((earlier_tid, earlier_sid))
                if info is None:
                    continue
                dist = abs(info["end"] - dma_r_start)
                if dist < best_dist:
                    best_dist = dist
                    best_src = (earlier_tid, earlier_sid)

        if best_src is not None and best_dist < 2:  # within 0.2us tolerance
            edges.append(TokenEdge(
                src_tile=best_src[0], src_stage=best_src[1],
                dst_tile=tid, dst_stage=0,
                edge_type="sram",
            ))

    if sram_max_kb > 0 and buffers:
        # SRAM token edges from buffer allocations
        buf_events = []
        for b in buffers:
            buf_events.append({
                "tile_idx": b["tile_idx"],
                "size": b["size"],
                "start": b["start"],
                "end": b["end"],
            })

        # For each buffer allocation, check if SRAM was near capacity
        # If so, find the most recent deallocation that freed space
        buf_events.sort(key=lambda b: b["start"])
        deallocs = sorted(buf_events, key=lambda b: b["end"])

        for alloc_buf in buf_events:
            t_alloc = alloc_buf["start"]
            # Compute SRAM usage at t_alloc excluding this buffer
            usage = sum(b["size"] for b in buf_events
                        if b["start"] <= t_alloc < b["end"]
                        and b is not alloc_buf)
            if usage + alloc_buf["size"] > sram_max_kb:
                # Find most recent deallocation before t_alloc that freed space
                best_free = None
                for db in reversed(deallocs):
                    if db["end"] <= t_alloc and db is not alloc_buf:
                        best_free = db
                        break
                if best_free is not None:
                    # Map buffer times back to (tile, stage)
                    free_tile = best_free["tile_idx"]
                    alloc_tile = alloc_buf["tile_idx"]
                    # Find stage for free: stage whose end time matches buffer end
                    free_stage = _time_to_stage(task_map, free_tile, best_free["end"], match="end")
                    alloc_stage = _time_to_stage(task_map, alloc_tile, alloc_buf["start"], match="start")
                    if free_stage is not None and alloc_stage is not None:
                        edges.append(TokenEdge(
                            src_tile=free_tile, src_stage=free_stage,
                            dst_tile=alloc_tile, dst_stage=alloc_stage,
                            edge_type="sram",
                        ))

    graph = TokenGraph(edges=edges, n_tiles=num_tiles, n_stages=n_stages)
    graph.build_index()
    return graph


def _time_to_stage(task_map: Dict[Tuple[int, int], dict],
                   tile_id: int, time: int, match: str = "start") -> Optional[int]:
    """Map a time value back to the stage index for a given tile.

    Args:
        task_map: (tile, stage) → {engine, start, end}
        tile_id: Which tile
        time: Time to match
        match: "start" or "end" — which field to match against

    Returns:
        Stage index, or None if no match found
    """
    best_stage = None
    best_dist = float('inf')
    for (tid, sid), info in task_map.items():
        if tid != tile_id:
            continue
        dist = abs(info[match] - time)
        if dist < best_dist:
            best_dist = dist
            best_stage = sid
    return best_stage


def detect_phases(token_graph: TokenGraph) -> Tuple[int, int, int]:
    """Detect prologue/steady-state/epilogue in the token DAG.

    Computes per-tile outgoing edge signature and scans for repeating pattern.

    Args:
        token_graph: Full token graph from extract_token_graph()

    Returns:
        (P, L, E) — prologue length, cycle length, epilogue length
    """
    n_tiles = token_graph.n_tiles
    if n_tiles <= 2:
        return (n_tiles, 1, 0)

    # Compute per-tile outgoing edge signature
    # signature = frozenset of (tile_offset, src_stage, dst_stage, edge_type)
    tile_sigs: List[Optional[frozenset]] = [None] * n_tiles

    for tid in range(n_tiles):
        sig_set = set()
        for e in token_graph.edges:
            if e.src_tile == tid:
                sig_set.add((e.dst_tile - tid, e.src_stage, e.dst_stage, e.edge_type))
        tile_sigs[tid] = frozenset(sig_set)

    # Scan forward for first repeating signature → start of steady state
    P = 0
    for t in range(n_tiles - 1):
        if tile_sigs[t] == tile_sigs[t + 1] and len(tile_sigs[t]) > 0:
            P = t
            break
    else:
        # No cycle found — entire schedule is prologue
        return (n_tiles, 1, 0)

    # Find cycle length L: shortest repeating period from P
    steady_sig = tile_sigs[P]
    L = 1
    for l in range(1, n_tiles - P):
        all_match = True
        for t in range(P, min(P + l + 2, n_tiles)):
            if t + l < n_tiles and tile_sigs[t] != tile_sigs[t + l]:
                all_match = False
                break
        if all_match:
            L = l
            break

    # Scan backward from end for epilogue
    E = 0
    for t in range(n_tiles - 1, P + L - 1, -1):
        if tile_sigs[t] != steady_sig:
            E = n_tiles - t
            break

    # Validate
    E = max(E, 0)
    if P + L + E > n_tiles:
        E = max(0, n_tiles - P - L)

    return (P, L, E)


def build_elastic_template(cp_result: dict, sram_max_kb: int = 0) -> ElasticTemplate:
    """Build an elastic template from CP solution.

    1. Extract full token graph
    2. Detect phases (P, L, E)
    3. Split edges into prologue/steady/epilogue
    4. Remap steady/epilogue to relative indices

    Args:
        cp_result: Result from solve_cp()
        sram_max_kb: SRAM capacity in KB

    Returns:
        ElasticTemplate for scaling to arbitrary tile counts
    """
    graph = extract_token_graph(cp_result, sram_max_kb)
    P, L, E = detect_phases(graph)

    n_tiles = graph.n_tiles
    ss_start = P
    ss_end = n_tiles - E

    prologue_edges = []
    steady_edges = []
    epilogue_edges = []

    for e in graph.edges:
        # Classify edge by which tiles it touches
        src_in_pro = e.src_tile < P
        dst_in_pro = e.dst_tile < P
        src_in_epi = e.src_tile >= ss_end
        dst_in_epi = e.dst_tile >= ss_end
        src_in_ss = ss_start <= e.src_tile < ss_end
        dst_in_ss = ss_start <= e.dst_tile < ss_end

        if src_in_pro and dst_in_pro:
            # Pure prologue edge
            prologue_edges.append(e)
        elif src_in_epi and dst_in_epi:
            # Pure epilogue edge — remap to relative indices
            epilogue_edges.append(TokenEdge(
                src_tile=e.src_tile - ss_end,
                src_stage=e.src_stage,
                dst_tile=e.dst_tile - ss_end,
                dst_stage=e.dst_stage,
                edge_type=e.edge_type,
            ))
        elif src_in_ss and dst_in_ss:
            # Pure steady-state edge — remap to relative indices within first cycle
            rel_src = (e.src_tile - ss_start) % L
            rel_dst = (e.dst_tile - ss_start) % L
            cycle_offset = (e.dst_tile - ss_start) // L - (e.src_tile - ss_start) // L
            steady_edges.append(TokenEdge(
                src_tile=rel_src,
                src_stage=e.src_stage,
                dst_tile=rel_dst + cycle_offset * L,
                dst_stage=e.dst_stage,
                edge_type=e.edge_type,
            ))
        else:
            # Cross-boundary edge — put in prologue or epilogue as appropriate
            if dst_in_ss or dst_in_epi:
                # Prologue → steady or epilogue: keep as prologue
                prologue_edges.append(e)
            elif src_in_ss and dst_in_epi:
                # Steady → epilogue: keep as epilogue with absolute coords
                epilogue_edges.append(e)
            else:
                prologue_edges.append(e)

    # Deduplicate steady edges
    seen = set()
    deduped_steady = []
    for e in steady_edges:
        key = (e.src_tile, e.src_stage, e.dst_tile, e.dst_stage, e.edge_type)
        if key not in seen:
            seen.add(key)
            deduped_steady.append(e)

    return ElasticTemplate(
        prologue_edges=prologue_edges,
        steady_edges=deduped_steady,
        epilogue_edges=epilogue_edges,
        prologue_len=P,
        cycle_len=L,
        epilogue_len=E,
        n_stages=graph.n_stages,
    )


def unroll_token_graph(template_or_cp_result, n_tiles: int,
                       cp_result: dict = None) -> TokenGraph:
    """Scale a token graph to n_tiles using per-engine chain extension.

    Always uses the CP result's per-engine task ordering as the ground
    truth and extends it to arbitrary tile counts.

    Args:
        template_or_cp_result: ElasticTemplate or CP result dict
        n_tiles: Target number of tiles
        cp_result: CP result dict (if template_or_cp_result is a template)

    Returns:
        TokenGraph for n_tiles
    """
    if isinstance(template_or_cp_result, dict):
        cp_result = template_or_cp_result

    if cp_result is not None:
        return _engine_chain_extend(cp_result, n_tiles)

    # Fallback: use template edges directly (no scaling)
    template = template_or_cp_result
    edges = [e for e in template.prologue_edges + template.steady_edges + template.epilogue_edges
             if e.src_tile < n_tiles and e.dst_tile < n_tiles]
    return _dedup_edges(edges, n_tiles, template.n_stages)


def _engine_chain_extend(cp_result: dict, n_tiles: int) -> TokenGraph:
    """Scale CP schedule to n_tiles using tile edge signature replication.

    Strategy:
    1. Extract full token graph from CP solution (engine + SRAM edges)
    2. Compute per-tile outgoing edge signature (relative tile offsets)
    3. Find steady-state tiles where signatures repeat
    4. For tiles beyond CP window, copy edges from steady-state reference
       tile with appropriate tile offset

    This preserves CP's interleaving pattern across all engines jointly,
    not per engine independently.
    """
    n_cp_tiles = cp_result["num_tiles"]

    # Extract all edges from CP solution
    graph = extract_token_graph(cp_result)

    if n_tiles <= n_cp_tiles:
        edges = [e for e in graph.edges
                 if e.src_tile < n_tiles and e.dst_tile < n_tiles]
        return _dedup_edges(edges, n_tiles, graph.n_stages)

    # --- Signature-based replication ---
    # 1. Compute per-tile outgoing edge signature
    # Use ENGINE edges only for cycle detection (SRAM edges handled separately)
    tile_sigs: Dict[int, frozenset] = {}
    tile_full_sigs: Dict[int, frozenset] = {}  # including SRAM edges
    for tid in range(n_cp_tiles):
        eng_sig = set()
        full_sig = set()
        for e in graph.edges:
            if e.src_tile == tid:
                entry = (e.dst_tile - tid, e.src_stage, e.dst_stage, e.edge_type)
                full_sig.add(entry)
                if e.edge_type == "engine":
                    eng_sig.add((e.dst_tile - tid, e.src_stage, e.dst_stage, e.edge_type))
        tile_sigs[tid] = frozenset(eng_sig)
        tile_full_sigs[tid] = frozenset(full_sig)

    # 2. Find steady-state cycle (period L, starting at tile P)
    # Period L: smallest L >= 1 such that sig(t) == sig(t+L) for several consecutive t
    P = 0  # prologue length
    L = 1  # cycle length
    found_cycle = False

    for try_L in range(1, n_cp_tiles // 2 + 1):
        for start in range(n_cp_tiles - 2 * try_L):
            match = True
            for t in range(start, min(start + try_L + 1, n_cp_tiles - try_L)):
                if tile_sigs.get(t) != tile_sigs.get(t + try_L):
                    match = False
                    break
            if match and len(tile_sigs.get(start, frozenset())) > 0:
                P = start
                L = try_L
                found_cycle = True
                break
        if found_cycle:
            break

    if not found_cycle:
        P = n_cp_tiles // 3
        L = 1

    # Collect reference signatures for one full cycle: tiles P..P+L-1
    # Use ENGINE-ONLY signatures for replication (SRAM edges handled separately below)
    ref_sigs = [tile_sigs.get(P + i, frozenset()) for i in range(L)]

    # 3. Build edges
    all_edges: List[TokenEdge] = []

    # Copy all CP edges
    for e in graph.edges:
        all_edges.append(e)

    # For tiles beyond CP window, replicate the cycle's edges
    for t in range(n_cp_tiles, n_tiles):
        # Which reference tile in the cycle does this tile correspond to?
        cycle_pos = (t - P) % L
        sig = ref_sigs[cycle_pos]
        for (delta_t, src_s, dst_s, etype) in sig:
            dst_tile = t + delta_t
            if 0 <= dst_tile < n_tiles:
                all_edges.append(TokenEdge(
                    src_tile=t, src_stage=src_s,
                    dst_tile=dst_tile, dst_stage=dst_s,
                    edge_type=etype,
                ))

    # SRAM edges: only extend for tiles beyond CP window.
    # Use the fixed tile-offset pattern from CP's SRAM edges.
    # Backward engine edges are not replicated beyond the CP window: combined
    # with SRAM back-pressure they can form cycles.
    sram_cp_edges = [e for e in graph.edges if e.edge_type == "sram"]
    if sram_cp_edges:
        offsets = set()
        for e in sram_cp_edges:
            offsets.add((e.dst_tile - e.src_tile, e.src_stage, e.dst_stage))
        for tile_offset, src_stage, dst_stage in offsets:
            for t in range(n_cp_tiles, n_tiles):
                dst_t = t + tile_offset
                if 0 <= dst_t < n_tiles:
                    all_edges.append(TokenEdge(
                        src_tile=t, src_stage=src_stage,
                        dst_tile=dst_t, dst_stage=dst_stage,
                        edge_type="sram",
                    ))

    # Filter: for tiles beyond CP, only keep FORWARD engine edges (dst_tile > src_tile)
    # to prevent deadlocks. CP's backward edges (interleaving) within the CP window
    # are fine because CP proved they're feasible. But extending them beyond CP
    # can create circular dependencies with SRAM constraints.
    safe_edges = []
    for e in all_edges:
        if e.src_tile < n_cp_tiles and e.dst_tile < n_cp_tiles:
            safe_edges.append(e)  # CP edges: all safe (proven by CP)
        elif e.edge_type == "sram":
            safe_edges.append(e)  # SRAM edges: always forward (positive offset)
        elif e.dst_tile >= e.src_tile:
            safe_edges.append(e)  # Forward engine edge: safe
        # Skip backward engine edges for tiles beyond CP window
    all_edges = safe_edges

    return _dedup_edges(all_edges, n_tiles, graph.n_stages)



def _dedup_edges(edges: List[TokenEdge], n_tiles: int, n_stages: int) -> TokenGraph:
    """Deduplicate edges and build TokenGraph with index."""
    seen = set()
    deduped = []
    for e in edges:
        key = (e.src_tile, e.src_stage, e.dst_tile, e.dst_stage, e.edge_type)
        if key not in seen:
            seen.add(key)
            deduped.append(e)

    graph = TokenGraph(edges=deduped, n_tiles=n_tiles, n_stages=n_stages)
    graph.build_index()
    return graph


def des_with_token_graph(stages, per_tile_sbuf: int, n_tiles: int,
                          cp_n_tiles: int = 16,
                          sram_mb: float = 24.0,
                          broadcast_sbuf_bytes: int = 0,
                          name: str = "token_des") -> dict:
    """Full pipeline: solve CP, extract token graph, run Token-DES.

    Args:
        stages: Stage list from build_stages_from_group()
        per_tile_sbuf: Per-tile SBUF bytes
        n_tiles: Target number of tiles for DES
        cp_n_tiles: Number of tiles for CP solve (default 16)
        sram_mb: SRAM capacity
        broadcast_sbuf_bytes: Static SBUF for broadcast inputs
        name: Identifier

    Returns:
        Dict with token_makespan, lifo_makespan, cp_makespan, slack_makespan, and gaps
    """
    from .tile_scheduler import OoOTileScheduler

    # 1. Build and solve CP on small instance
    cp_n = min(cp_n_tiles, n_tiles)
    cp_case = stages_to_cpcase(stages, per_tile_sbuf, cp_n,
                                     sram_mb, broadcast_sbuf_bytes, name)
    cp_result = solve_cp(cp_case)
    cp_slack_info = compute_slack(cp_case, cp_result)

    # 2. Build elastic template and unroll to target size
    sram_max_kb = int(sram_mb * 1024) - broadcast_sbuf_bytes // 1024
    template = build_elastic_template(cp_result, sram_max_kb)
    token_graph = unroll_token_graph(template, n_tiles, cp_result=cp_result)

    # 3. Run Token-DES
    available_sbuf = int(sram_mb * 1024 * 1024) - broadcast_sbuf_bytes
    available_sbuf = max(available_sbuf, 0)

    token_scheduler = OoOTileScheduler(stages, n_tiles,
                                        sbuf_capacity=available_sbuf,
                                        per_tile_sbuf=per_tile_sbuf,
                                        token_graph=token_graph)
    token_result = token_scheduler.schedule()

    # 4. Run Slack-DES for comparison
    priority = build_cp_priority_map(cp_result, stages)
    n_stages = len(stages)
    priority = scale_engine_priority(priority, cp_n, n_tiles, n_stages)

    slack_scheduler = OoOTileScheduler(stages, n_tiles,
                                        sbuf_capacity=available_sbuf,
                                        per_tile_sbuf=per_tile_sbuf,
                                        slack_priority=priority)
    slack_result = slack_scheduler.schedule()

    # 5. Run LIFO-DES for comparison
    lifo_scheduler = OoOTileScheduler(stages, n_tiles,
                                       sbuf_capacity=available_sbuf,
                                       per_tile_sbuf=per_tile_sbuf)
    lifo_result = lifo_scheduler.schedule()

    # 6. Compute gaps
    cp_ms = cp_slack_info.makespan
    token_ms = token_result.makespan
    slack_ms = slack_result.makespan
    lifo_ms = lifo_result.makespan

    return {
        "name": name,
        "n_tiles": n_tiles,
        "cp_n_tiles": cp_n,
        "cp_makespan": cp_ms,
        "token_makespan": token_ms,
        "slack_makespan": slack_ms,
        "lifo_makespan": lifo_ms,
        "token_vs_cp_gap": (token_ms / cp_ms - 1) * 100 if cp_ms > 0 else 0,
        "slack_vs_cp_gap": (slack_ms / cp_ms - 1) * 100 if cp_ms > 0 else 0,
        "lifo_vs_cp_gap": (lifo_ms / cp_ms - 1) * 100 if cp_ms > 0 else 0,
        "token_vs_lifo_improvement": (lifo_ms / token_ms - 1) * 100 if token_ms > 0 else 0,
        "cp_status": cp_slack_info.status,
        "cp_d_eff": cp_slack_info.d_eff,
        "token_d_eff": token_result.d_eff,
        "slack_d_eff": slack_result.d_eff,
        "lifo_d_eff": lifo_result.d_eff,
        "template_phases": f"P={template.prologue_len} L={template.cycle_len} E={template.epilogue_len}",
        "n_token_edges": len(token_graph.edges),
    }


# =============================================================================
# CP-guided token-graph scaling
# =============================================================================

# Module-level cache: keyed by (stages_key, n_cp) → (token_graph, cp_makespan)
_scaled_graph_cache: Dict[tuple, tuple] = {}


def cp_solve_and_scale(stages, per_tile_sbuf: int, n_tiles: int,
                          sbuf_capacity: int,
                          broadcast_sbuf_bytes: int = 0,
                          n_cp: int = 4,
                          timeout_s: int = 5) -> Optional[TokenGraph]:
    """Solve CP-SAT on a small instance, extract the token graph, scale to n_tiles.

    Results are cached by stage signature, so calls with different placements
    but the same tile sizes reuse the CP solution.

    Args:
        stages: Stage list from build_stages_from_group()
        per_tile_sbuf: Per-tile SBUF bytes
        n_tiles: Target number of tiles for DES
        sbuf_capacity: Available SBUF in bytes (after broadcast subtraction)
        broadcast_sbuf_bytes: Static SBUF for broadcast inputs
        n_cp: Number of tiles for CP solve (capped at 4 for speed)
        timeout_s: CP-SAT solver timeout in seconds

    Returns:
        TokenGraph for n_tiles, or None if CP fails or is not applicable
    """
    if n_tiles < 4:
        return None

    n_cp = min(n_cp, n_tiles)
    if n_cp < 4:
        return None

    # Build cache key from stage signature (engine + latency + name)
    stages_key = tuple((s.engine.value, round(s.latency_us, 3), s.name)
                       for s in stages)
    cache_key = (stages_key, n_cp, per_tile_sbuf, sbuf_capacity)

    if cache_key in _scaled_graph_cache:
        cached_graph, _ = _scaled_graph_cache[cache_key]
        if cached_graph is None:
            return None
        # Re-scale if n_tiles changed
        if cached_graph.n_tiles == n_tiles:
            return cached_graph
        # Only the scaled graph is cached; re-solve for a different n_tiles
        pass

    # Solve CP-SAT
    try:
        sram_mb = (sbuf_capacity + broadcast_sbuf_bytes) / (1024 * 1024)
        cp_case = stages_to_cpcase(
            stages, per_tile_sbuf, n_cp,
            sram_mb=sram_mb,
            broadcast_sbuf_bytes=broadcast_sbuf_bytes,
            name="cp_scaled"
        )
        cp_result = solve_cp(cp_case, timeout_s=timeout_s)

        if cp_result is None or cp_result.get("status") == "INFEASIBLE":
            _scaled_graph_cache[cache_key] = (None, float('inf'))
            return None

        # Extract and scale token graph
        token_graph = unroll_token_graph(cp_result, n_tiles)

        # Cache (store cp_makespan for diagnostics)
        TIME_SCALE = 10
        cp_makespan = cp_result["makespan"] / TIME_SCALE
        _scaled_graph_cache[cache_key] = (token_graph, cp_makespan)

        return token_graph

    except Exception:
        _scaled_graph_cache[cache_key] = (None, float('inf'))
        return None


def cp_clear_cache():
    """Clear the CP caches (call between workloads)."""
    _scaled_graph_cache.clear()
    _cp_eval_cache.clear()


# =============================================================================
# CP-SAT evaluate: CP on a small instance + arithmetic steady-state extension
# =============================================================================

@dataclass
class CPEvalResult:
    """Result of CP-SAT temporal evaluation with steady-state scaling."""
    makespan: float              # us, scaled to target N tiles
    engine_utilization: Dict[str, float]  # Per-engine busy fraction (CP engine names)
    bottleneck_engine: str       # Most utilized engine (CP engine name)
    d_eff: int                   # Effective pipeline depth
    sram_peak_mb: float          # Peak SRAM usage in MB
    ii_steady: float             # Steady-state initiation interval (us)
    pattern_type: str            # "regular", "quasi-periodic", "irregular"
    dma_utilization: float       # Combined DMAR+DMAW utilization fraction
    status: str                  # "OPTIMAL" or "FEASIBLE"
    cp_solve_time_s: float       # Wall-clock time for CP solve
    n_cp: int                    # Tiles used for CP solve
    n_tiles: int                 # Target tiles (scaled)


# Module-level cache: keyed by stages_key → (SlackInfo, cp_case)
_cp_eval_cache: Dict[tuple, tuple] = {}


def cp_evaluate(stages, per_tile_sbuf: int, n_tiles: int,
                sram_mb: float = 24.0,
                broadcast_sbuf_bytes: int = 0,
                n_cp: int = 4,
                timeout_s: int = 5) -> Optional[CPEvalResult]:
    """Evaluate temporal cost using CP@small + arithmetic steady-state extension.

    Solves CP-SAT on a small instance (n_cp tiles),
    extracts steady-state II, and scales makespan arithmetically:
        makespan(N) = makespan(n_cp) + (N - n_cp) * ii_steady

    All feedback signals (engine utilization, bottleneck, SRAM, depth) come
    directly from the CP solution — no simulation needed.

    Args:
        stages: Stage list from build_stages_from_group()
        per_tile_sbuf: Per-tile SBUF bytes
        n_tiles: Target number of tiles
        sram_mb: Total SRAM capacity in MB
        broadcast_sbuf_bytes: Static SBUF for broadcast inputs
        n_cp: Number of tiles for CP solve (default 4)
        timeout_s: CP-SAT solver timeout

    Returns:
        CPEvalResult with scaled makespan and feedback signals,
        or None if CP solve fails
    """
    if n_tiles < 1:
        return None

    # Cap CP solve tiles
    actual_n_cp = min(n_cp, n_tiles)
    if actual_n_cp < 2:
        actual_n_cp = min(2, n_tiles)

    # Cache key: stage signature determines CP solution
    # Round latencies to 1us for DMA stages (placement changes DMA slightly,
    # but CP solution structure is the same), which raises cache hits
    # across placement sweeps.
    stages_key = tuple((s.engine.value,
                        round(s.latency_us, 0) if 'dma' in s.name.lower()
                        else round(s.latency_us, 3),
                        s.name)
                       for s in stages)
    cache_key = (stages_key, actual_n_cp, per_tile_sbuf,
                 int(sram_mb * 1024), broadcast_sbuf_bytes)

    if cache_key in _cp_eval_cache:
        slack, cp_solve_time = _cp_eval_cache[cache_key]
        if slack is None:
            return None
    else:
        # Solve CP-SAT
        import time
        try:
            t0 = time.perf_counter()
            cp_case = stages_to_cpcase(
                stages, per_tile_sbuf, actual_n_cp,
                sram_mb=sram_mb,
                broadcast_sbuf_bytes=broadcast_sbuf_bytes,
                name="cp_eval"
            )
            cp_result = solve_cp(cp_case, timeout_s=timeout_s)
            cp_solve_time = time.perf_counter() - t0

            if cp_result is None or cp_result.get("status") == "INFEASIBLE":
                _cp_eval_cache[cache_key] = (None, 0)
                return None

            slack = compute_slack(cp_case, cp_result)
            _cp_eval_cache[cache_key] = (slack, cp_solve_time)

        except ImportError:
            raise
        except Exception:
            _cp_eval_cache[cache_key] = (None, 0)
            return None

    # Compute bottleneck engine time per tile (lower bound on steady-state II).
    # When n_cp ≈ d_eff, CP's ii_steady reflects pipeline fill rate, NOT
    # true steady-state. The real II must be >= max per-engine time per tile.
    from ..codegen.nki_ops import Engine as _EngEnum
    _ENGINE_NAME_TO_FAMILY = {
        "DMAR": "DMA", "DMAW": "DMA", "DMA": "DMA",
        "TE": "TE", "VE": "VE", "SE": "SE",
    }
    per_engine_time = {}
    for s in stages:
        family = _ENGINE_NAME_TO_FAMILY.get(
            ENGINE_MAP.get(s.engine, ""), s.engine.name)
        per_engine_time[family] = per_engine_time.get(family, 0.0) + s.latency_us
    bottleneck_per_tile = max(per_engine_time.values()) if per_engine_time else 0.0

    # Use the maximum of CP's ii_steady and the bottleneck engine time.
    # This prevents infeasible predictions where scaled makespan < engine bound.
    ii_for_scaling = max(slack.ii_steady, bottleneck_per_tile)

    # Scale makespan: each tile beyond n_cp adds one ii_for_scaling
    if n_tiles <= actual_n_cp:
        # CP solved for at least this many tiles; use CP makespan directly
        scaled_makespan = slack.makespan
    else:
        extra_tiles = n_tiles - actual_n_cp
        scaled_makespan = slack.makespan + extra_tiles * ii_for_scaling

    # DMA utilization: combine DMAR and DMAW
    dmar = slack.engine_utilization.get("DMAR", 0.0)
    dmaw = slack.engine_utilization.get("DMAW", 0.0)
    dma_util = dmar + dmaw  # total DMA busy fraction (can exceed 1.0 if both saturated)

    return CPEvalResult(
        makespan=scaled_makespan,
        engine_utilization=slack.engine_utilization,
        bottleneck_engine=slack.bottleneck_engine,
        d_eff=slack.d_eff,
        sram_peak_mb=slack.sram_peak_mb,
        ii_steady=slack.ii_steady,
        pattern_type=slack.pattern_type,
        dma_utilization=dma_util,
        status=slack.status,
        cp_solve_time_s=cp_solve_time,
        n_cp=actual_n_cp,
        n_tiles=n_tiles,
    )
