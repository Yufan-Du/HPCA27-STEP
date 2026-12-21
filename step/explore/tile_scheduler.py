"""
OoO Tile Scheduler — Discrete Event Simulation for Overlapping-Aware Compilation.

Simulates tile-level execution across heterogeneous NPU engines to compute:
  - Effective overlapping depth (d_eff): max concurrent tiles in-flight
  - Makespan: total execution time
  - Per-engine timeline: (tile_id, stage_id, start, end, engine) records

The scheduler models:
  - Engine exclusivity: each engine handles one tile-stage at a time
  - SBUF pressure: new tiles can only start when SBUF has room
  - Structural configs: phase barriers force all tiles in current phase to
    complete before next phase begins (creating separate loop nests)
  - Re-entrant engine contention: same engine serving multiple stages
    (e.g., TensorE for both matmul1 and matmul2) is correctly serialized

This is the simulator cost model used to rank structural configurations.
"""

import heapq
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
from enum import Enum, auto

from ..codegen.nki_ops import Engine
from ..schedule.hardware import SBUF_CAPACITY, SRAM_USABLE


# =============================================================================
# DATA TYPES
# =============================================================================

@dataclass
class Stage:
    """One stage in a tile's processing pipeline."""
    stage_id: int
    engine: Engine
    latency_us: float       # Processing time for this stage at given tile size
    sbuf_bytes: int = 0     # SBUF footprint contribution (allocated at tile start)
    name: str = ""          # Human-readable name (e.g., "matmul1", "rmsnorm")
    sbuf_alloc: int = 0     # SBUF bytes allocated when this stage STARTS (output buffer)
    sbuf_free: int = 0      # SBUF bytes freed when this stage COMPLETES (input buffer)


@dataclass
class ScheduleRecord:
    """One scheduled operation in the timeline."""
    tile_id: int
    stage_id: int
    start: float            # Start time in microseconds
    end: float              # End time in microseconds
    engine: Engine
    name: str = ""


@dataclass
class SchedulerResult:
    """Output of the OoO tile scheduler."""
    makespan: float                          # Total execution time (us)
    d_eff: int                               # Effective overlapping depth (max concurrent tiles)
    peak_sbuf: int                           # Peak SBUF usage (bytes)
    records: List[ScheduleRecord] = field(default_factory=list)
    per_engine_busy: Dict[Engine, float] = field(default_factory=dict)


class EventType(Enum):
    STAGE_COMPLETE = auto()


@dataclass(order=True)
class Event:
    """Priority queue event for DES."""
    time: float
    event_type: EventType = field(compare=False)
    tile_id: int = field(compare=False)
    stage_id: int = field(compare=False)


# =============================================================================
# OoO TILE SCHEDULER (DES)
# =============================================================================

class OoOTileScheduler:
    """Discrete Event Simulation tile scheduler for heterogeneous NPU engines.

    Algorithm:
    1. Seed: try to start first tile
    2. DES main loop:
       - Pop next event (stage completion)
       - Free the engine
       - Try to dispatch next stage of completed tile
       - Try to dispatch waiting ops on freed engine
       - Try to start new tiles (if SBUF allows)
    3. Report: makespan, d_eff, per-engine timeline
    """

    def __init__(self, stages: List[Stage], n_tiles: int,
                 sbuf_capacity: int = SRAM_USABLE,
                 per_tile_sbuf: int = 0,
                 barrier_positions: Optional[List[int]] = None,
                 target_depth: Optional[int] = None,
                 slack_priority: Optional[Dict[int, Dict[int, float]]] = None,
                 token_graph=None,
                 record_timeline: bool = True):
        """
        Args:
            stages: Ordered list of stages each tile passes through
            n_tiles: Total number of tiles to process
            sbuf_capacity: On-chip scratchpad capacity in bytes
            per_tile_sbuf: SBUF bytes consumed per in-flight tile
            barrier_positions: Stage indices after which HBM barriers exist
                             (forces all tiles to complete current phase before next)
            target_depth: Maximum pipeline depth (None = unlimited by depth,
                         only bounded by SBUF). When set to 1, simulates
                         sequential execution (no_reorder).
            slack_priority: CP-derived slack priority map.
                          slack_priority[tile_id][stage_id] = float.
                          Lower slack = higher priority (dispatched first).
            token_graph: TokenGraph from CP-synthesized dependency DAG.
                        When set, dispatch uses predecessor-complete check
                        instead of slack reservation heuristic.
        """
        self.stages = stages
        self.n_stages = len(stages)
        self.n_tiles = n_tiles
        self.sbuf_capacity = sbuf_capacity
        self.per_tile_sbuf = per_tile_sbuf
        self.barrier_positions = sorted(barrier_positions or [])
        self.target_depth = target_depth
        self.slack_priority = slack_priority
        self.token_graph = token_graph
        self.record_timeline = record_timeline

        # Precompute phase boundaries from barriers
        self._phase_boundaries = self._compute_phase_boundaries()
        # Precompute stage→phase lookup (avoids linear scan in hot loop)
        self._stage_to_phase = [0] * self.n_stages
        for pi, (ps, pe) in enumerate(self._phase_boundaries):
            for si in range(ps, pe):
                if si < self.n_stages:
                    self._stage_to_phase[si] = pi

    def _compute_modulo_ordering(self) -> Optional[Dict]:
        """Pre-compute modulo scheduling ordering for the bottleneck engine.

        Implements the prologue-interleave-drain pattern:
        1. Identify bottleneck engine (max total per-tile work)
        2. If it has 2+ stages, compute prologue depth k
        3. Build dispatch ordering: k×short, then interleave(long+short), drain(long)

        Returns None if modulo scheduling is not applicable (no buffer lifecycle,
        or bottleneck engine has <2 stages).
        """
        # Only apply when buffer lifecycle is active
        if not any(s.sbuf_alloc > 0 or s.sbuf_free > 0 for s in self.stages):
            return None

        # Compute per-engine total work and stage lists
        engine_work: Dict[Engine, float] = {}
        engine_stages: Dict[Engine, List[int]] = {}
        for s in self.stages:
            engine_work[s.engine] = engine_work.get(s.engine, 0) + s.latency_us
            engine_stages.setdefault(s.engine, []).append(s.stage_id)

        # Identify bottleneck engine
        bn_engine = max(engine_work, key=engine_work.get)
        bn_stg_ids = sorted(engine_stages[bn_engine])

        if len(bn_stg_ids) < 2:
            return None  # No interleaving needed with single stage

        s1, s2 = bn_stg_ids[0], bn_stg_ids[1]
        d_s1 = self.stages[s1].latency_us

        # Gap = sum of intermediate stage latencies between s1 and s2
        gap = sum(self.stages[s].latency_us
                  for s in range(s1 + 1, s2))

        # Prologue depth: k = ceil(gap / d_s1) + 1
        import math
        k = math.ceil(gap / d_s1) + 1 if d_s1 > 0 else 1
        k = min(k, self.n_tiles)

        # SRAM constraint on prologue depth
        if self.sbuf_capacity > 0:
            # Per-tile peak SBUF = allocs up through s2 minus frees before s2
            per_tile_peak = (sum(self.stages[i].sbuf_alloc for i in range(s2 + 1)) -
                             sum(self.stages[i].sbuf_free for i in range(s2)))
            if per_tile_peak > 0:
                W = self.sbuf_capacity // per_tile_peak
                k = min(k, max(1, W))

        # Build bottleneck engine dispatch ordering: list of (tile_id, stage_id)
        bn_ops = []

        # Prologue: k short stages
        for i in range(min(k, self.n_tiles)):
            bn_ops.append((i, s1))

        # Interleave: long(i), short(i+k)
        for i in range(self.n_tiles):
            bn_ops.append((i, s2))
            j = i + k
            if j < self.n_tiles:
                bn_ops.append((j, s1))

        # Build priority map: (tile_id, stage_id) -> sequence position
        # Lower position = higher priority (should be dispatched first)
        priority_map = {}
        for pos, (tid, sid) in enumerate(bn_ops):
            key = (tid, sid)
            if key not in priority_map:  # first occurrence wins
                priority_map[key] = pos

        return {
            'bn_engine': bn_engine,
            'bn_stages': set(bn_stg_ids),
            'priority_map': priority_map,
            'prologue_k': k,
            's1': s1,
            's2': s2,
        }

    def _compute_phase_boundaries(self) -> List[Tuple[int, int]]:
        """Compute (first_stage, last_stage) for each phase."""
        boundaries = [0] + [b + 1 for b in self.barrier_positions] + [self.n_stages]
        return [(boundaries[i], boundaries[i+1])
                for i in range(len(boundaries) - 1)]

    def _compute_per_phase_sbuf(self) -> List[int]:
        """Compute per-tile SBUF for each phase.

        With barriers, SBUF is partitioned: a tile only needs SBUF for
        its current phase's stages. Input buffers from a completed phase
        are freed at the barrier, and output buffers for the next phase
        are allocated when entering.

        For pipelines without barriers, falls back to full per_tile_sbuf.
        """
        if not self.barrier_positions or self.per_tile_sbuf == 0:
            return [self.per_tile_sbuf] * len(self._phase_boundaries)

        n_phases = len(self._phase_boundaries)
        if n_phases <= 1:
            return [self.per_tile_sbuf]

        # Distribute SBUF across phases proportionally:
        # First phase gets DMA_READ SBUF (input buffers)
        # Last phase gets DMA_WRITE SBUF (output buffers)
        # Middle phases get compute SBUF (intermediates)
        # Heuristic: proportional to stage count per phase
        total_stages = self.n_stages
        phase_sbufs = []
        for ps, pe in self._phase_boundaries:
            n_stage_in_phase = pe - ps
            # Each phase gets proportional share of per-tile SBUF
            phase_sbuf = max(1, int(self.per_tile_sbuf * n_stage_in_phase / total_stages))
            phase_sbufs.append(phase_sbuf)

        return phase_sbufs

    def schedule(self) -> SchedulerResult:
        """Run DES and return scheduling result.

        When buffer lifecycle is active and the bottleneck engine has 2+ stages,
        uses modulo scheduling: pre-computed prologue-interleave-drain ordering
        for the bottleneck engine, ASAP for all other engines.
        """
        if self.n_tiles == 0 or self.n_stages == 0:
            return SchedulerResult(makespan=0.0, d_eff=0, peak_sbuf=0)

        # Pre-compute modulo ordering (None if not applicable)
        modulo = self._compute_modulo_ordering()

        # Pre-compute per-stage engine as integer for fast dict lookup
        # (avoids Engine enum __hash__ in hot loop)
        _stage_engine_val = [s.engine.value for s in self.stages]
        _stage_latency = [s.latency_us for s in self.stages]
        _stage_engine_obj = [s.engine for s in self.stages]

        # State — use engine.value (int) as key for O(1) dict ops
        engine_free = {e.value: 0.0 for e in Engine}
        sbuf_used = 0
        live_tiles = 0
        max_concurrent = 0
        peak_sbuf = 0

        # Buffer lifecycle mode: if any stage has sbuf_alloc or sbuf_free,
        # use per-stage SBUF tracking instead of flat per_tile_sbuf.
        # This models buffer "breathing": each stage's input+output are alive
        # during execution; input freed on completion, output stays for next stage.
        use_buffer_lifecycle = any(
            s.sbuf_alloc > 0 or s.sbuf_free > 0 for s in self.stages)

        # Per-phase SBUF: barriers enable SBUF release between phases
        per_phase_sbuf = self._compute_per_phase_sbuf()
        # Track per-tile current phase for SBUF accounting
        tile_current_phase = [-1] * self.n_tiles

        # Per-tile state: which stage each tile is at (-1=not started, n_stages=complete)
        tile_stage = [-1] * self.n_tiles
        # End time of each (tile, stage)
        stage_end_time = [[float('inf')] * self.n_stages for _ in range(self.n_tiles)]

        # Event queue (min-heap)
        event_queue: List[Event] = []
        next_tile = 0
        current_time = 0.0

        # Records for timeline
        records: List[ScheduleRecord] = []
        engine_busy: Dict[int, float] = {e.value: 0.0 for e in Engine}

        # Track which tiles are waiting for dispatch at each stage
        # (tile_id, stage_id) pairs that are ready but engine-blocked
        pending_dispatch: List[Tuple[int, int]] = []

        # Phase tracking: for barrier support
        current_phase = 0
        phase_tiles_remaining = [0] * len(self._phase_boundaries)

        def _stage_phase(stage_id: int) -> int:
            """Which phase does this stage belong to?"""
            if 0 <= stage_id < self.n_stages:
                return self._stage_to_phase[stage_id]
            return len(self._phase_boundaries) - 1

        def _try_start_new_tile():
            nonlocal next_tile, sbuf_used, live_tiles, max_concurrent, peak_sbuf

            while next_tile < self.n_tiles:
                # Depth constraint: cap concurrent tiles
                if self.target_depth is not None and live_tiles >= self.target_depth:
                    break

                if use_buffer_lifecycle:
                    # Buffer lifecycle: only allocate stage 0's sbuf_alloc
                    first_alloc = self.stages[0].sbuf_alloc
                    if first_alloc > 0 and sbuf_used + first_alloc > self.sbuf_capacity:
                        break
                    sbuf_used += first_alloc
                    peak_sbuf = max(peak_sbuf, sbuf_used)
                else:
                    # Flat model: allocate per-phase SBUF
                    first_phase = _stage_phase(0)
                    phase_sbuf_needed = per_phase_sbuf[first_phase]
                    if phase_sbuf_needed > 0 and sbuf_used + phase_sbuf_needed > self.sbuf_capacity:
                        break
                    sbuf_used += phase_sbuf_needed
                    tile_current_phase[next_tile] = first_phase

                # Phase barrier constraint
                if self.barrier_positions:
                    tile_phase = _stage_phase(0)
                    if tile_phase > 0:
                        for prev_phase in range(tile_phase):
                            if phase_tiles_remaining[prev_phase] > 0:
                                return

                live_tiles += 1
                max_concurrent = max(max_concurrent, live_tiles)
                peak_sbuf = max(peak_sbuf, sbuf_used)
                tile_stage[next_tile] = 0
                phase_tiles_remaining[_stage_phase(0)] += 1

                _try_dispatch(next_tile, 0, current_time)
                next_tile += 1

        def _try_dispatch(tile_id: int, stage_id: int, earliest: float):
            nonlocal current_time, sbuf_used, peak_sbuf

            if stage_id >= self.n_stages:
                return

            stage = self.stages[stage_id]
            engine = stage.engine
            engine_val = _stage_engine_val[stage_id]

            # Dependency: previous stage must be complete
            if stage_id > 0:
                dep_time = stage_end_time[tile_id][stage_id - 1]
                if dep_time == float('inf'):
                    pending_dispatch.append((tile_id, stage_id))
                    return
            else:
                dep_time = 0.0

            # Engine availability: only dispatch if the engine is free at this time.
            if engine_free[engine_val] > current_time + 1e-9:
                pending_dispatch.append((tile_id, stage_id))
                return

            # Token graph precedence: all inter-tile predecessors must be complete
            if self.token_graph is not None:
                preds = self.token_graph.predecessors.get((tile_id, stage_id), [])
                for (src_t, src_s) in preds:
                    if stage_end_time[src_t][src_s] == float('inf'):
                        pending_dispatch.append((tile_id, stage_id))
                        return
            elif self.slack_priority is not None:
                # Fallback: slack-aware reservation heuristic
                my_slack = self.slack_priority.get(tile_id, {}).get(stage_id, 1e9)
                candidate_end = current_time + _stage_latency[stage_id]
                _should_defer = False
                for t in range(self.n_tiles):
                    if tile_stage[t] < 0 or tile_stage[t] >= self.n_stages:
                        continue
                    for s in range(tile_stage[t], min(tile_stage[t] + 4, self.n_stages)):
                        if _stage_engine_val[s] != engine_val:
                            continue
                        if t == tile_id and s == stage_id:
                            continue
                        other_slack = self.slack_priority.get(t, {}).get(s, 1e9)
                        if other_slack >= my_slack:
                            continue
                        ready_time = current_time
                        for pred_s in range(tile_stage[t], s):
                            pred_end = stage_end_time[t][pred_s]
                            if pred_end == float('inf'):
                                ready_time += _stage_latency[pred_s]
                            else:
                                ready_time = max(ready_time, pred_end)
                        if ready_time < candidate_end:
                            _should_defer = True
                            break
                    if _should_defer:
                        break
                if _should_defer:
                    pending_dispatch.append((tile_id, stage_id))
                    return

            # Buffer lifecycle: check SBUF capacity for this stage's allocation
            # (stage 0 alloc already handled in _try_start_new_tile)
            if use_buffer_lifecycle and stage_id > 0 and stage.sbuf_alloc > 0:
                if sbuf_used + stage.sbuf_alloc > self.sbuf_capacity:
                    pending_dispatch.append((tile_id, stage_id))
                    return
                sbuf_used += stage.sbuf_alloc
                peak_sbuf = max(peak_sbuf, sbuf_used)

            # Phase barrier: if previous stage is in different phase,
            # all tiles must have completed previous phase
            if stage_id > 0 and self.barrier_positions and not use_buffer_lifecycle:
                prev_phase = _stage_phase(stage_id - 1)
                curr_phase = _stage_phase(stage_id)
                if curr_phase > prev_phase:
                    if phase_tiles_remaining[prev_phase] > 0:
                        pending_dispatch.append((tile_id, stage_id))
                        return
                    if tile_current_phase[tile_id] == -2:
                        new_phase_sbuf = per_phase_sbuf[curr_phase]
                        if new_phase_sbuf > 0 and sbuf_used + new_phase_sbuf > self.sbuf_capacity:
                            pending_dispatch.append((tile_id, stage_id))
                            return
                        sbuf_used += new_phase_sbuf
                        tile_current_phase[tile_id] = curr_phase
                        peak_sbuf = max(peak_sbuf, sbuf_used)

            start = max(earliest, engine_free[engine_val], dep_time)
            end = start + _stage_latency[stage_id]

            engine_free[engine_val] = end
            stage_end_time[tile_id][stage_id] = end

            heapq.heappush(event_queue, Event(end, EventType.STAGE_COMPLETE, tile_id, stage_id))

            if self.record_timeline:
                records.append(ScheduleRecord(
                    tile_id=tile_id, stage_id=stage_id,
                    start=start, end=end, engine=engine, name=stage.name))

            engine_busy[engine_val] = engine_busy.get(engine_val, 0.0) + _stage_latency[stage_id]

        # SEED: start initial tiles
        _try_start_new_tile()

        # DES MAIN LOOP
        while event_queue:
            event = heapq.heappop(event_queue)
            current_time = event.time
            tile_id = event.tile_id
            stage_id = event.stage_id

            # Buffer lifecycle: free input buffer on stage completion
            if use_buffer_lifecycle:
                completed_stage = self.stages[stage_id]
                if completed_stage.sbuf_free > 0:
                    sbuf_used -= completed_stage.sbuf_free

            # Stage completed
            if stage_id == self.n_stages - 1:
                # Last stage: tile complete
                if not use_buffer_lifecycle:
                    last_phase = tile_current_phase[tile_id]
                    if last_phase >= 0:
                        sbuf_used -= per_phase_sbuf[last_phase]
                live_tiles -= 1
                tile_stage[tile_id] = self.n_stages
                tile_current_phase[tile_id] = -1

                tile_last_phase = _stage_phase(stage_id)
                phase_tiles_remaining[tile_last_phase] -= 1
            else:
                tile_stage[tile_id] = stage_id + 1

                # Phase barrier tracking (flat model only)
                if self.barrier_positions and not use_buffer_lifecycle:
                    curr_phase = _stage_phase(stage_id)
                    next_phase = _stage_phase(stage_id + 1)
                    if next_phase > curr_phase:
                        old_phase = tile_current_phase[tile_id]
                        if old_phase >= 0:
                            sbuf_used -= per_phase_sbuf[old_phase]
                        tile_current_phase[tile_id] = -2

                        phase_tiles_remaining[curr_phase] -= 1
                        phase_tiles_remaining[next_phase] += 1

            # Try to dispatch next stage of this tile
            if stage_id + 1 < self.n_stages:
                _try_dispatch(tile_id, stage_id + 1, current_time)

            # Engine freed — retry pending dispatches.
            # Optimization: only retry items that could benefit from the state change:
            # 1. Items waiting for the engine that just freed (stage completion)
            # 2. Items whose dependency just completed (next stage of completed tile)
            # 3. Items waiting for SBUF (if SBUF was freed by tile completion)
            old_pending = list(pending_dispatch)
            pending_dispatch.clear()

            if self.token_graph is not None:
                old_pending.sort(key=lambda x: (-x[1], x[0]))
            elif self.slack_priority is not None:
                sp = self.slack_priority
                old_pending.sort(key=lambda x: (sp.get(x[0], {}).get(x[1], 1e9), -x[1]))
            elif modulo is not None:
                bn_engine_val = modulo['bn_engine'].value
                pmap = modulo['priority_map']

                def _modulo_priority(item):
                    tid, sid = item
                    if _stage_engine_val[sid] == bn_engine_val:
                        return (0, pmap.get((tid, sid), 999999))
                    else:
                        dep = stage_end_time[tid][sid - 1] if sid > 0 else 0.0
                        return (1, -sid, dep)

                old_pending.sort(key=_modulo_priority)
            else:
                # Default: highest stage_id first (LIFO drain)
                old_pending.sort(key=lambda x: -x[1])

            for (pt, ps) in old_pending:
                _try_dispatch(pt, ps, current_time)

            # Try to start new tiles (SBUF may have been freed)
            _try_start_new_tile()

        # Convert engine_busy back to Engine enum keys for API compatibility
        engine_busy_enum = {}
        for ev, busy in engine_busy.items():
            engine_busy_enum[Engine(ev)] = busy

        return SchedulerResult(
            makespan=current_time,
            d_eff=max_concurrent,
            peak_sbuf=peak_sbuf,
            records=records,
            per_engine_busy=engine_busy_enum,
        )


# =============================================================================
# STAGE SEQUENCE BUILDER
# =============================================================================

def build_stage_sequence(group_ops: List[dict],
                         tile_size: int,
                         input_bytes: int,
                         output_bytes: int) -> List[Stage]:
    """Build a stage sequence from a fusion group's operation list.

    Args:
        group_ops: List of dicts with 'engine', 'latency_us', 'name' keys
        tile_size: Current tile size (rows)
        input_bytes: Bytes to load from HBM per tile
        output_bytes: Bytes to store to HBM per tile

    Returns:
        List of Stage objects: [DMA_load, op1, op2, ..., DMA_store]
    """
    from ..schedule.hardware import DMA_BYTES_PER_US, DMA_SETUP_US

    stages = []

    # DMA load stage (separate read channel)
    load_time = input_bytes / DMA_BYTES_PER_US + DMA_SETUP_US
    stages.append(Stage(
        stage_id=0, engine=Engine.DMA_READ,
        latency_us=load_time, name="dma_load"))

    # Compute stages
    for i, op in enumerate(group_ops):
        stages.append(Stage(
            stage_id=i + 1,
            engine=op['engine'],
            latency_us=op['latency_us'],
            name=op.get('name', f"op_{i}")))

    # DMA store stage (separate write channel)
    store_time = output_bytes / DMA_BYTES_PER_US + DMA_SETUP_US
    stages.append(Stage(
        stage_id=len(group_ops) + 1, engine=Engine.DMA_WRITE,
        latency_us=store_time, name="dma_store"))

    # Assign sequential stage IDs
    for i, s in enumerate(stages):
        s.stage_id = i

    return stages


# =============================================================================
# ANALYTICAL MAKESPAN (fast, for pruning)
# =============================================================================

def analytical_makespan(stages: List[Stage], n_tiles: int,
                        per_tile_sbuf: int, sbuf_capacity: int = SRAM_USABLE,
                        barrier_positions: Optional[List[int]] = None) -> Tuple[float, int]:
    """Analytical makespan estimate used to prune candidates.

    Returns:
        (makespan_estimate, max_depth) tuple
    """
    if n_tiles == 0 or len(stages) == 0:
        return 0.0, 0

    barriers = sorted(barrier_positions or [])

    # Compute phase boundaries
    phase_bounds = [0] + [b + 1 for b in barriers] + [len(stages)]
    phases = [(phase_bounds[i], phase_bounds[i+1])
              for i in range(len(phase_bounds) - 1)]

    total_makespan = 0.0
    overall_max_depth = 0
    n_total_stages = len(stages)

    for pi, (phase_start, phase_end) in enumerate(phases):
        phase_stages = stages[phase_start:phase_end]
        if not phase_stages:
            continue

        # Total time for one tile through this phase
        t_total = sum(s.latency_us for s in phase_stages)

        # Resource-limited II: max busy time per engine
        engine_busy: Dict[Engine, float] = {}
        for s in phase_stages:
            engine_busy[s.engine] = engine_busy.get(s.engine, 0.0) + s.latency_us
        ii_engine = max(engine_busy.values()) if engine_busy else t_total

        # Buffer-limited depth: per-phase SBUF (proportional to stage count)
        if per_tile_sbuf > 0 and n_total_stages > 0:
            n_phase_stages = phase_end - phase_start
            phase_sbuf = max(1, int(per_tile_sbuf * n_phase_stages / n_total_stages))
            d_max = sbuf_capacity // phase_sbuf
        else:
            d_max = n_tiles  # No constraint

        d_max = max(1, min(d_max, n_tiles))
        overall_max_depth = max(overall_max_depth, d_max)

        # Buffer-limited II
        ii_buffer = t_total / d_max if d_max > 0 else t_total

        # Effective II
        ii_star = max(ii_engine, ii_buffer)

        # Phase makespan
        phase_makespan = (n_tiles - 1) * ii_star + t_total
        total_makespan += phase_makespan

    # Add HBM barrier overhead (store + reload intermediate)
    if barriers:
        from ..schedule.hardware import DMA_BYTES_PER_US, DMA_SETUP_US
        # Rough estimate: each barrier does store+load of intermediate
        barrier_overhead = len(barriers) * 2 * DMA_SETUP_US * n_tiles
        total_makespan += barrier_overhead

    return total_makespan, overall_max_depth


# =============================================================================
# STRUCTURAL CONFIG ENUMERATION
# =============================================================================

def enumerate_structural_configs(n_stages: int,
                                 max_barriers: int = 4) -> List[List[int]]:
    """Enumerate viable structural configurations (barrier placements).

    For n_stages stages, there are 2^(n_stages-1) possible barrier subsets.
    We prune to keep only viable ones:
      - Skip barriers within DMA stages (first and last are always DMA)
      - Limit total barriers to max_barriers

    Args:
        n_stages: Total number of stages (including DMA load/store)
        max_barriers: Maximum number of barriers to consider

    Returns:
        List of barrier position lists. Each list contains stage indices
        after which an HBM barrier is inserted.
    """
    if n_stages <= 2:
        return [[]]  # Only DMA load + store, no barrier position possible

    # Inner stages: indices 1 to n_stages-2 (between DMA load and DMA store)
    # Barriers can be placed after any inner stage
    inner_stages = list(range(1, n_stages - 1))

    configs = [[]]  # Always include no-barrier (fully fused)

    # Enumerate subsets of barrier positions, from 1 to max_barriers
    from itertools import combinations
    for num_barriers in range(1, min(max_barriers + 1, len(inner_stages) + 1)):
        for combo in combinations(inner_stages, num_barriers):
            configs.append(list(combo))

    return configs


# =============================================================================
# DEPTH SWEEP
# =============================================================================

def sweep_depth(stages: List[Stage], n_tiles: int,
                per_tile_sbuf: int, sbuf_capacity: int = SRAM_USABLE,
                barrier_positions: Optional[List[int]] = None,
                depth_range: Optional[List[int]] = None) -> List[Dict]:
    """Sweep pipeline depth and return makespan at each depth.

    Args:
        stages: Stage sequence for the tile pipeline
        n_tiles: Total tiles to process
        per_tile_sbuf: SBUF bytes per in-flight tile
        sbuf_capacity: SBUF capacity
        barrier_positions: Barrier positions (structural config)
        depth_range: List of depth values to try (None = auto range)

    Returns:
        List of dicts: [{depth, makespan, d_eff, peak_sbuf}, ...]
    """
    if depth_range is None:
        max_d = min(n_tiles, sbuf_capacity // max(per_tile_sbuf, 1)) if per_tile_sbuf > 0 else n_tiles
        max_d = min(max_d, 60)  # Practical limit
        depth_range = [1] + list(range(2, max_d + 1, max(1, max_d // 10)))
        if max_d not in depth_range:
            depth_range.append(max_d)

    results = []
    for d in depth_range:
        scheduler = OoOTileScheduler(
            stages, n_tiles,
            sbuf_capacity=sbuf_capacity,
            per_tile_sbuf=per_tile_sbuf,
            barrier_positions=barrier_positions,
            target_depth=d)
        result = scheduler.schedule()
        results.append({
            'depth': d,
            'makespan': result.makespan,
            'd_eff': result.d_eff,
            'peak_sbuf': result.peak_sbuf,
        })
    return results
