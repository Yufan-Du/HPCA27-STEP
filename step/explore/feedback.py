"""
Bottleneck-Directed Coarse-to-Fine Beam Search.

Feedback-driven refinement loop for the STEP two-level framework:
  Upper (Spatial): tiling, mapping, hoisting, loop permutation
  Lower (Temporal): DES simulation with engine-aware scheduling

The feedback loop extracts bottleneck signals from DES results and
applies directed mutations to the candidate beam.

Three feedback signals:
  Signal_Mem:     SRAM pressure limits pipeline depth
  Signal_Compute: Engine utilization imbalance
  Signal_Stall:   Pipeline stalls from dependency chains
"""

from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Set
from enum import Enum, auto
import copy
import math
import random

from ..codegen.nki_ops import Engine, ENGINE_ASSIGNMENT, ENGINE_ALTERNATIVES


# =============================================================================
# FEEDBACK SIGNALS
# =============================================================================

class SignalType(Enum):
    """Bottleneck signal types from DES evaluation."""
    MEM = auto()        # SRAM pressure → shrink tiling or reduce hoisting
    COMPUTE = auto()    # Engine imbalance → remap ops to less busy engine
    STALL = auto()      # Pipeline stalls → expand tiling or increase hoisting
    GOOD = auto()       # No bottleneck detected → keep as-is


@dataclass
class BottleneckFeedback:
    """Feedback extracted from temporal evaluation (CP-SAT or DES)."""
    makespan: float
    d_eff: int

    # Signal_Mem
    sram_utilization: float       # peak_sbuf / capacity (0.0-1.0)
    depth_limited: bool           # d_eff < theoretical max depth

    # Signal_Compute
    engine_utils: Dict[Engine, float]   # per-engine busy_time / makespan
    bottleneck_engine: Engine           # most utilized engine
    idle_engines: List[Engine]          # engines with < 20% utilization
    imbalance_ratio: float              # max_util / second_max_util

    # Signal_Stall
    ii_actual: float              # observed initiation interval
    ii_theoretical: float         # bottleneck engine time (lower bound)
    stall_ratio: float            # ii_actual / ii_theoretical (>1 = stalls)

    # Signal_DMA
    dma_utilization: float = 0.0  # combined DMAR+DMAW utilization fraction

    # Dominant signal
    signal: SignalType = SignalType.GOOD

    def summary(self) -> str:
        """One-line summary for logging."""
        return (f"[{self.signal.name}] makespan={self.makespan:.1f}us "
                f"d={self.d_eff} sram={self.sram_utilization:.0%} "
                f"imbal={self.imbalance_ratio:.2f} stall={self.stall_ratio:.2f} "
                f"dma={self.dma_utilization:.0%} "
                f"bn={self.bottleneck_engine.name}")


def extract_feedback(result, stages, sbuf_capacity: int) -> BottleneckFeedback:
    """Extract bottleneck feedback from a SchedulerResult.

    Args:
        result: SchedulerResult from OoOTileScheduler.schedule()
        stages: Stage list used for the DES run
        sbuf_capacity: SBUF capacity in bytes

    Returns:
        BottleneckFeedback with dominant signal classified
    """
    makespan = result.makespan
    if makespan <= 0:
        return BottleneckFeedback(
            makespan=0, d_eff=0, sram_utilization=0, depth_limited=False,
            engine_utils={}, bottleneck_engine=Engine.VECTOR, idle_engines=[],
            imbalance_ratio=1.0, ii_actual=0, ii_theoretical=0, stall_ratio=1.0,
            signal=SignalType.GOOD)

    # Engine utilization
    engine_utils = {}
    for eng, busy in result.per_engine_busy.items():
        if busy > 0:
            engine_utils[eng] = busy / makespan

    # Bottleneck engine
    if engine_utils:
        bottleneck_engine = max(engine_utils, key=engine_utils.get)
        sorted_utils = sorted(engine_utils.values(), reverse=True)
        second_util = sorted_utils[1] if len(sorted_utils) > 1 else sorted_utils[0]
        imbalance = sorted_utils[0] / max(second_util, 0.01)
    else:
        bottleneck_engine = Engine.VECTOR
        imbalance = 1.0

    idle_engines = [e for e, u in engine_utils.items() if u < 0.20]

    # SRAM utilization
    sram_util = result.peak_sbuf / max(sbuf_capacity, 1)

    # Theoretical max depth from SBUF
    per_tile_sbuf = sum(s.sbuf_bytes for s in stages) if any(s.sbuf_bytes > 0 for s in stages) else 0
    if per_tile_sbuf > 0:
        theo_max_depth = sbuf_capacity // per_tile_sbuf
    else:
        theo_max_depth = result.d_eff + 10  # no constraint
    depth_limited = result.d_eff < theo_max_depth * 0.8

    # II estimation
    total_tile_time = sum(s.latency_us for s in stages)
    bottleneck_time = max(
        (sum(s.latency_us for s in stages if s.engine == eng)
         for eng in engine_utils),
        default=total_tile_time)
    ii_theoretical = bottleneck_time  # lower bound
    # Actual II from records
    if result.records and len(result.records) > len(stages):
        tile_starts = {}
        for rec in result.records:
            if rec.tile_id not in tile_starts or rec.start < tile_starts[rec.tile_id]:
                tile_starts[rec.tile_id] = rec.start
        if len(tile_starts) >= 2:
            starts = sorted(tile_starts.values())
            intervals = [starts[i+1] - starts[i] for i in range(len(starts)-1)]
            # Use median of middle intervals (skip prologue/epilogue)
            if len(intervals) >= 4:
                ii_actual = sorted(intervals[1:-1])[len(intervals)//2 - 1]
            else:
                ii_actual = sum(intervals) / len(intervals) if intervals else ii_theoretical
        else:
            ii_actual = ii_theoretical
    else:
        ii_actual = ii_theoretical

    stall_ratio = ii_actual / max(ii_theoretical, 0.001)

    # Classify dominant signal.
    # Priority: COMPUTE (actionable remap) > MEM (shrink tile) > STALL (expand)
    # MEM only dominates when depth is severely limited AND tile shrink would help.
    # If depth is already decent (d_eff >= 4), engine imbalance is more actionable.
    signal = SignalType.GOOD
    if imbalance > 1.5 and len(idle_engines) > 0:
        signal = SignalType.COMPUTE
    elif sram_util > 0.85 and depth_limited:
        signal = SignalType.MEM
    elif stall_ratio > 1.3:
        signal = SignalType.STALL

    return BottleneckFeedback(
        makespan=makespan,
        d_eff=result.d_eff,
        sram_utilization=sram_util,
        depth_limited=depth_limited,
        engine_utils=engine_utils,
        bottleneck_engine=bottleneck_engine,
        idle_engines=idle_engines,
        imbalance_ratio=imbalance,
        ii_actual=ii_actual,
        ii_theoretical=ii_theoretical,
        stall_ratio=stall_ratio,
        dma_utilization=0.0,  # not computed from DES records
        signal=signal,
    )


# CP engine name -> Engine mapping
_CP_ENGINE_MAP = {
    "DMAR": Engine.DMA_READ,
    "DMAW": Engine.DMA_WRITE,
    "DMA": Engine.DMA,
    "TE": Engine.TENSOR,
    "VE": Engine.VECTOR,
    "SE": Engine.SCALAR,
}


def extract_feedback_from_cp(cp_eval, stages, sbuf_capacity: int) -> BottleneckFeedback:
    """Extract bottleneck feedback from a CPEvalResult.

    This replaces extract_feedback() for the CP-based evaluation path.
    All signals come directly from the CP solution — no simulation needed.

    Args:
        cp_eval: CPEvalResult from cp_evaluate()
        stages: Stage list (for per-engine time computation)
        sbuf_capacity: SBUF capacity in bytes

    Returns:
        BottleneckFeedback with dominant signal classified
    """
    makespan = cp_eval.makespan
    if makespan <= 0:
        return BottleneckFeedback(
            makespan=0, d_eff=0, sram_utilization=0, depth_limited=False,
            engine_utils={}, bottleneck_engine=Engine.VECTOR, idle_engines=[],
            imbalance_ratio=1.0, ii_actual=0, ii_theoretical=0, stall_ratio=1.0,
            dma_utilization=0.0, signal=SignalType.GOOD)

    # Convert CP engine utilization (CP engine names) → STEP Engine enums
    engine_utils = {}
    for cp_name, util in cp_eval.engine_utilization.items():
        eng = _CP_ENGINE_MAP.get(cp_name)
        if eng and util > 0:
            engine_utils[eng] = util

    # Bottleneck engine
    if engine_utils:
        bottleneck_engine = max(engine_utils, key=engine_utils.get)
        sorted_utils = sorted(engine_utils.values(), reverse=True)
        second_util = sorted_utils[1] if len(sorted_utils) > 1 else sorted_utils[0]
        imbalance = sorted_utils[0] / max(second_util, 0.01)
    else:
        bottleneck_engine = Engine.VECTOR
        imbalance = 1.0

    idle_engines = [e for e, u in engine_utils.items() if u < 0.20]

    # SRAM utilization
    sram_peak_bytes = cp_eval.sram_peak_mb * 1024 * 1024
    sram_util = sram_peak_bytes / max(sbuf_capacity, 1)

    # Theoretical max depth from SBUF
    per_tile_sbuf = sum(s.sbuf_bytes for s in stages) if any(s.sbuf_bytes > 0 for s in stages) else 0
    if per_tile_sbuf > 0:
        theo_max_depth = sbuf_capacity // per_tile_sbuf
    else:
        theo_max_depth = cp_eval.d_eff + 10
    depth_limited = cp_eval.d_eff < theo_max_depth * 0.8

    # II from CP solution
    ii_actual = cp_eval.ii_steady
    # Theoretical II = bottleneck engine time per tile
    total_tile_time = sum(s.latency_us for s in stages)
    bottleneck_time = max(
        (sum(s.latency_us for s in stages if s.engine == eng)
         for eng in engine_utils),
        default=total_tile_time)
    ii_theoretical = bottleneck_time

    stall_ratio = ii_actual / max(ii_theoretical, 0.001)

    # Classify dominant signal
    signal = SignalType.GOOD
    if imbalance > 1.5 and len(idle_engines) > 0:
        signal = SignalType.COMPUTE
    elif sram_util > 0.85 and depth_limited:
        signal = SignalType.MEM
    elif stall_ratio > 1.3:
        signal = SignalType.STALL

    return BottleneckFeedback(
        makespan=makespan,
        d_eff=cp_eval.d_eff,
        sram_utilization=sram_util,
        depth_limited=depth_limited,
        engine_utils=engine_utils,
        bottleneck_engine=bottleneck_engine,
        idle_engines=idle_engines,
        imbalance_ratio=imbalance,
        ii_actual=ii_actual,
        ii_theoretical=ii_theoretical,
        stall_ratio=stall_ratio,
        dma_utilization=cp_eval.dma_utilization,
        signal=signal,
    )


# =============================================================================
# CANDIDATE REPRESENTATION
# =============================================================================

@dataclass
class SearchCandidate:
    """A configuration candidate in the beam search.

    Represents a point in the P2 × T × P3 × M space:
      - tile_m, tile_n: tiling dimensions (T) — first and second spatial dims
      - perm_name: loop permutation name, e.g. "M_N_K" (P2)
      - hoist_delta: hoisting adjustment, 0=default, +1=hoist more, -1=less (P3)
      - engine_overrides: {node_id: Engine} overrides for ENGINE_ASSIGNMENT (M)
      - tile_config: full tile config dict (dim_name → tile_size), overrides tile_m/tile_n
      - parent_id: which candidate this was mutated from (-1 = initial)
      - mutation: description of how this was created
    """
    tile_m: int
    tile_n: int
    perm_name: str = ""          # loop permutation (empty = use group default)
    hoist_delta: int = 0         # hoisting adjustment relative to default
    engine_overrides: Dict[int, Engine] = field(default_factory=dict)
    tile_config: Optional[Dict[str, int]] = None  # full tile config if available
    parent_id: int = -1
    mutation: str = "initial"

    # Filled after evaluation
    feedback: Optional[BottleneckFeedback] = None
    candidate_id: int = -1

    def clone_mutated(self) -> 'SearchCandidate':
        """Create a copy for mutation: preserves config, resets feedback."""
        c = copy.deepcopy(self)
        c.feedback = None  # must be re-evaluated
        return c

    def key(self) -> tuple:
        """Unique identity for deduplication."""
        overrides = tuple(sorted(self.engine_overrides.items()))
        tc = tuple(sorted(self.tile_config.items())) if self.tile_config else ()
        return (self.tile_m, self.tile_n, self.perm_name, self.hoist_delta, overrides, tc)

    def describe(self) -> str:
        """Human-readable description."""
        parts = [f"tile=({self.tile_m},{self.tile_n})"]
        if self.perm_name:
            parts.append(f"perm={self.perm_name}")
        if self.hoist_delta != 0:
            parts.append(f"hoist={self.hoist_delta:+d}")
        if self.engine_overrides:
            parts.append("remap=" + ",".join(
                f"n{k}→{v.name}" for k, v in self.engine_overrides.items()))
        return " ".join(parts)


# =============================================================================
# MUTATION OPERATORS
# =============================================================================

def mutate_shrink_tiling(parent: SearchCandidate, factor: float = 0.5) -> List[SearchCandidate]:
    """Signal_Mem: reduce tile sizes to free SRAM."""
    children = []
    for f in [factor, factor * 1.5]:  # e.g., 0.5× and 0.75×
        new_m = max(128, int(parent.tile_m * f))
        if new_m != parent.tile_m:
            c = parent.clone_mutated()
            c.tile_m = new_m
            c.mutation = f"shrink_m({parent.tile_m}→{new_m})"
            c.parent_id = parent.candidate_id
            children.append(c)
        new_n = max(128, int(parent.tile_n * f))
        if new_n != parent.tile_n:
            c = parent.clone_mutated()
            c.tile_n = new_n
            c.mutation = f"shrink_n({parent.tile_n}→{new_n})"
            c.parent_id = parent.candidate_id
            children.append(c)
        # Shrink both simultaneously
        if new_m != parent.tile_m and new_n != parent.tile_n:
            c = parent.clone_mutated()
            c.tile_m = new_m
            c.tile_n = new_n
            c.mutation = f"shrink_both({parent.tile_m}×{parent.tile_n}→{new_m}×{new_n})"
            c.parent_id = parent.candidate_id
            children.append(c)
    return children


def mutate_expand_tiling(parent: SearchCandidate, factor: float = 2.0,
                         max_m: int = 4096, max_n: int = 4096) -> List[SearchCandidate]:
    """Signal_Stall: increase tile sizes to improve throughput (if SRAM allows)."""
    children = []
    for f in [factor, factor * 0.75]:  # e.g., 2× and 1.5×
        new_m = min(max_m, int(parent.tile_m * f))
        if new_m != parent.tile_m:
            c = parent.clone_mutated()
            c.tile_m = new_m
            c.mutation = f"expand_m({parent.tile_m}→{new_m})"
            c.parent_id = parent.candidate_id
            children.append(c)
        new_n = min(max_n, int(parent.tile_n * f))
        if new_n != parent.tile_n:
            c = parent.clone_mutated()
            c.tile_n = new_n
            c.mutation = f"expand_n({parent.tile_n}→{new_n})"
            c.parent_id = parent.candidate_id
            children.append(c)
    return children


def mutate_remap_engine(parent: SearchCandidate,
                        bottleneck_engine: Engine,
                        idle_engines: List[Engine],
                        stage_node_map: Dict[int, Optional[int]],
                        stages) -> List[SearchCandidate]:
    """Signal_Compute: move ops from bottleneck engine to idle engines.

    Only remap ops that have known alternatives (from REMAPPABLE_OPS).
    """
    # Find which node_ids are on the bottleneck engine
    bn_node_ids = []
    for sid, node_id in stage_node_map.items():
        if node_id is None:
            continue
        if sid < len(stages) and stages[sid].engine == bottleneck_engine:
            # Check if not already overridden
            if node_id not in parent.engine_overrides:
                bn_node_ids.append(node_id)

    if not bn_node_ids or not idle_engines:
        return []

    children = []
    # Try remapping each bottleneck op to the best idle engine
    target_engine = idle_engines[0]  # least utilized

    # Only remap ops where the target engine is viable
    # VectorE ↔ ScalarE are interchangeable for elementwise ops
    from ..schedule import hardware as _hardware
    viable = _hardware.active().REMAPPABLE_ENGINES
    if bottleneck_engine not in viable or target_engine not in viable:
        return []

    # Individual remaps
    for node_id in bn_node_ids[:3]:
        c = parent.clone_mutated()
        c.engine_overrides[node_id] = target_engine
        c.mutation = f"remap(n{node_id}:{bottleneck_engine.name}→{target_engine.name})"
        c.parent_id = parent.candidate_id
        children.append(c)

    # Bulk remap: move ALL bottleneck ops at once (aggressive)
    if len(bn_node_ids) >= 2:
        c = parent.clone_mutated()
        for nid in bn_node_ids:
            c.engine_overrides[nid] = target_engine
        c.mutation = f"remap_all({len(bn_node_ids)}ops:{bottleneck_engine.name}→{target_engine.name})"
        c.parent_id = parent.candidate_id
        children.append(c)

    # Partial bulk: move half (balanced)
    if len(bn_node_ids) >= 4:
        half = bn_node_ids[:len(bn_node_ids)//2]
        c = parent.clone_mutated()
        for nid in half:
            c.engine_overrides[nid] = target_engine
        c.mutation = f"remap_half({len(half)}ops:{bottleneck_engine.name}→{target_engine.name})"
        c.parent_id = parent.candidate_id
        children.append(c)

    return children


def mutate_adjust_hoisting(parent: SearchCandidate, direction: int) -> List[SearchCandidate]:
    """Adjust hoisting aggressiveness: +1 = hoist more (less DMA), -1 = less."""
    new_delta = parent.hoist_delta + direction
    if new_delta == parent.hoist_delta:
        return []
    c = parent.clone_mutated()
    c.hoist_delta = new_delta
    label = "more" if direction > 0 else "less"
    c.mutation = f"hoist_{label}({parent.hoist_delta:+d}→{new_delta:+d})"
    c.parent_id = parent.candidate_id
    return [c]


def mutate_permutation(parent: SearchCandidate,
                       available_perms: List[str]) -> List[SearchCandidate]:
    """Try different loop permutations."""
    children = []
    for perm in available_perms:
        if perm != parent.perm_name:
            c = parent.clone_mutated()
            c.perm_name = perm
            c.mutation = f"perm({parent.perm_name}→{perm})"
            c.parent_id = parent.candidate_id
            children.append(c)
    return children


def apply_mutations(candidate: SearchCandidate,
                    stage_node_map: Dict[int, Optional[int]],
                    stages,
                    max_m: int = 4096,
                    max_n: int = 4096,
                    available_perms: Optional[List[str]] = None) -> List[SearchCandidate]:
    """Apply directed mutations based on the candidate's feedback signal.

    Returns new candidate children (does not include the parent).
    """
    fb = candidate.feedback
    if fb is None:
        return []

    children = []

    if fb.signal == SignalType.MEM:
        children.extend(mutate_shrink_tiling(candidate, 0.5))
        children.extend(mutate_adjust_hoisting(candidate, -1))

    elif fb.signal == SignalType.COMPUTE:
        # Try engine remapping first
        remap_children = mutate_remap_engine(
            candidate, fb.bottleneck_engine, fb.idle_engines,
            stage_node_map, stages)
        children.extend(remap_children)
        # If TensorE is bottleneck (can't remap), try tiling to reduce
        # matmul overhead: smaller tile_n → fewer inner iterations
        if not remap_children or fb.bottleneck_engine == Engine.TENSOR:
            children.extend(mutate_shrink_tiling(candidate, 0.5))
            children.extend(mutate_expand_tiling(candidate, 2.0, max_m, max_n))

    elif fb.signal == SignalType.STALL:
        children.extend(mutate_expand_tiling(candidate, 2.0, max_m, max_n))
        children.extend(mutate_adjust_hoisting(candidate, +1))

    elif fb.signal == SignalType.GOOD:
        # Already good — try small perturbations for fine-tuning
        children.extend(mutate_shrink_tiling(candidate, 0.75))
        children.extend(mutate_expand_tiling(candidate, 1.5, max_m, max_n))

    # Always add cross-dimensional mutations for diversity
    # (try the opposite tile dimension)
    if candidate.tile_m > 128:
        c = candidate.clone_mutated()
        c.tile_m = max(128, candidate.tile_m // 2)
        c.tile_n = min(max_n, candidate.tile_n * 2)
        c.mutation = f"rebalance({candidate.tile_m}×{candidate.tile_n}→{c.tile_m}×{c.tile_n})"
        c.parent_id = candidate.candidate_id
        children.append(c)
    elif candidate.tile_n > 256:
        c = candidate.clone_mutated()
        c.tile_m = min(max_m, candidate.tile_m * 2)
        c.tile_n = max(128, candidate.tile_n // 2)
        c.mutation = f"rebalance({candidate.tile_m}×{candidate.tile_n}→{c.tile_m}×{c.tile_n})"
        c.parent_id = candidate.candidate_id
        children.append(c)

    # Try alternative loop permutations (P2 exploration)
    if available_perms:
        children.extend(mutate_permutation(candidate, available_perms))

    # Try hoisting adjustment (P3 exploration) — always explore both directions
    children.extend(mutate_adjust_hoisting(candidate, +1))
    children.extend(mutate_adjust_hoisting(candidate, -1))

    return children


# =============================================================================
# SURROGATE ARCHIVE (KNN + EI for candidate selection)
# =============================================================================

class _SurrogateArchive:
    """Lightweight 4D KNN surrogate for EI-guided candidate selection.

    Tracks all evaluated (config, makespan) pairs and provides Expected
    Improvement scores for unevaluated candidates. Used INSIDE the beam
    search loop to prioritize the most promising candidates.
    """

    def __init__(self, k: int = 5):
        self.k = k
        self.points: List[Tuple[List[float], float]] = []  # (features_4d, makespan)
        self.best_ms: float = float('inf')

    def add(self, tile_m: int, tile_n: int, perm_name: str, hoist_delta: int,
            has_engine_override: bool, makespan: float,
            max_m: int = 4096, max_n: int = 4096,
            pn_list: Optional[List[str]] = None, n_perms: int = 1):
        """Record an evaluated config."""
        if makespan <= 0 or makespan >= float('inf'):
            return
        pn_idx = 0
        if pn_list and perm_name in pn_list:
            pn_idx = pn_list.index(perm_name)
        f = [tile_m / max(max_m, 1), tile_n / max(max_n, 1),
             (hoist_delta + 1) / 2.0,
             pn_idx / max(n_perms - 1, 1)]
        self.points.append((f, makespan))
        self.best_ms = min(self.best_ms, makespan)

    def score_ei(self, tile_m: int, tile_n: int, perm_name: str, hoist_delta: int,
                 has_engine_override: bool,
                 max_m: int = 4096, max_n: int = 4096,
                 pn_list: Optional[List[str]] = None, n_perms: int = 1) -> float:
        """Return Expected Improvement score. Higher = more promising."""
        if len(self.points) < 3 or self.best_ms == float('inf'):
            return 0.0  # not enough data
        pn_idx = 0
        if pn_list and perm_name in pn_list:
            pn_idx = pn_list.index(perm_name)
        f = [tile_m / max(max_m, 1), tile_n / max(max_n, 1),
             (hoist_delta + 1) / 2.0,
             pn_idx / max(n_perms - 1, 1)]
        # KNN prediction
        k = min(self.k, len(self.points))
        dists = sorted([(sum((a - b) ** 2 for a, b in zip(f, pf)) ** 0.5, pm)
                        for pf, pm in self.points])[:k]
        eps = 1e-8
        ws = [1 / (d + eps) for d, _ in dists]
        tw = sum(ws)
        mean = sum(w * m / tw for w, (_, m) in zip(ws, dists))
        var = sum(w * (m - mean) ** 2 / tw for w, (_, m) in zip(ws, dists))
        std = max(var ** 0.5, 1e-6)
        # EI formula
        z = (self.best_ms - mean) / std
        phi = math.exp(-z * z / 2) / math.sqrt(2 * math.pi)
        Phi = 0.5 * (1 + math.erf(z / math.sqrt(2)))
        return max((self.best_ms - mean) * Phi + std * phi, 0.0)


# =============================================================================
# BEAM SEARCH
# =============================================================================

@dataclass
class BeamSearchResult:
    """Result of the feedback-directed beam search."""
    best_candidate: SearchCandidate
    best_makespan: float
    rounds: int
    history: List[dict]   # per-round summaries for logging
    all_evaluated: int    # total evaluations
    converged_at: int = 0 # eval number when best was last found


def _classify_bottleneck_from_feedback(fb):
    """Classify bottleneck type from BottleneckFeedback.

    Returns (bottleneck_type, primary_dim) where bottleneck_type is one of:
      'te_sat':   TE near 100%, VE also low -> compute-saturated, grow tiles
      'te_imbal': TE much higher than VE -> can address by tile_n changes
      've_imbal': VE much higher than TE -> address by engine remap or tile_m
      'sram':     SRAM pressure -> shrink tiles
      'stall':    Pipeline stalls -> grow tiles
      'dma':      DMA bottleneck -> grow tiles for amortization
      'balanced': No clear bottleneck -> fine-tune
      'unknown':  No feedback
    """
    if fb is None:
        return 'unknown', None
    eu = fb.engine_utils
    if not eu:
        return 'unknown', None
    te = eu.get(Engine.TENSOR, 0.0)
    ve = eu.get(Engine.VECTOR, 0.0)
    dma = eu.get(Engine.DMA, 0.0) + eu.get(Engine.DMA_READ, 0.0) + eu.get(Engine.DMA_WRITE, 0.0)
    sram = fb.sram_utilization
    stall = fb.stall_ratio

    if sram > 0.80:
        return 'sram', None
    if stall > 1.5:
        return 'stall', None
    if te > 0.4 and te > ve:
        if te > 0.85 and ve < 0.15:
            return 'te_sat', 'both'
        else:
            return 'te_imbal', 'tn'
    if ve > te and ve > 0.4:
        return 've_imbal', 'tm'
    if dma > max(te, ve) and dma > 0.3:
        return 'dma', None
    return 'balanced', None


def feedback_beam_search(
    group,
    eval_fn,   # (SearchCandidate) -> (float, BottleneckFeedback, stages, stage_node_map)
    initial_candidates: List[SearchCandidate],
    beam_width: int = 20,
    available_perms: Optional[List[str]] = None,
    max_rounds: int = 5,
    convergence_threshold: float = 0.01,  # 1% improvement
    max_m: int = 4096,
    max_n: int = 4096,
    verbose: bool = False,
    random_per_round: int = 0,
    random_seed: int = 42,
) -> BeamSearchResult:
    """Tile-N-first search with monotonicity-aware refinement.

    Hierarchical sweep: tile_n first, then tile_m, then the remaining
    dimensions and a local neighborhood.

    Five stages:
      Stage 1: Dead dimension detection (2-3 evals)
      Stage 2: tile_n sweep at anchor tile_m (len(tn_opts) evals)
      Stage 3: tile_m sweep at best tile_n (len(tm_opts) evals)
      Stage 4: Unfrozen dimension sweep (0-4 evals)
      Stage 5: Neighborhood refinement (remaining budget)

    Args:
        group: FusionGroup (for metadata)
        eval_fn: Evaluator function. Takes SearchCandidate, returns
                 (makespan, BottleneckFeedback, stages, stage_node_map).
        initial_candidates: Seed candidates from analytical pruning.
        beam_width: Max candidates per round (used for budget = beam_width * max_rounds).
        max_rounds: Max refinement iterations (used for budget).
        convergence_threshold: Unused.
        max_m, max_n: Max tile dimensions.
        verbose: Print per-step details.
        random_per_round: Unused.
        random_seed: RNG seed for reproducibility.

    Returns:
        BeamSearchResult with best candidate and search history.
    """
    n_evals = beam_width * max_rounds  # total eval budget
    pn_list = available_perms or []
    if not pn_list and initial_candidates:
        pn_list = [initial_candidates[0].perm_name]

    # Valid tile options: powers of 2 and intermediates, filtered by max
    _all_tile_opts = [128, 192, 256, 384, 512, 768, 1024, 1536, 2048]
    tm_opts = sorted([t for t in _all_tile_opts if t <= max(max_m, 128)]) or [128]
    tn_opts = sorted([t for t in _all_tile_opts + [4096] if t <= max(max_n, 128)]) or [128]

    # ── Helpers ──

    next_id = 0

    def _make_candidate(tm, tn, pn, hd, eo=None, tmpl=None):
        """Create a SearchCandidate from tile/perm/hoist parameters."""
        nonlocal next_id
        if tmpl is not None:
            c = tmpl.clone_mutated()
        else:
            c = SearchCandidate(tile_m=128, tile_n=128)
        c.tile_m = tm
        c.tile_n = tn
        c.perm_name = pn
        c.hoist_delta = hd
        if eo is not None:
            c.engine_overrides = dict(eo)
        c.candidate_id = next_id
        next_id += 1
        return c

    def _step_tile(opts, val, delta):
        """Step a tile value by delta positions in the sorted options list."""
        try:
            idx = opts.index(val)
        except ValueError:
            idx = min(range(len(opts)), key=lambda i: abs(opts[i] - val))
        return opts[max(0, min(len(opts) - 1, idx + delta))]

    # ── State tracking ──
    evaluated_keys = {}   # candidate.key() -> makespan
    best_ms = float('inf')
    best_candidate = initial_candidates[0] if initial_candidates else None
    total_evals = 0
    last_improvement_eval = 0   # eval number when best_ms last improved
    history = []

    # Global patience: scale with workload complexity (tile space + perms + hoist)
    n_tile_combos = len(tm_opts) * len(tn_opts)
    n_dims = max(len(pn_list), 1) * 3  # perm * hoist options
    n_total_space = n_tile_combos * n_dims
    if n_total_space <= 100:
        GLOBAL_PATIENCE = 5        # tiny space: stop fast
    elif n_total_space <= 200:
        GLOBAL_PATIENCE = 8        # small space
    elif n_total_space <= 500:
        GLOBAL_PATIENCE = 12       # medium space
    else:
        GLOBAL_PATIENCE = 18       # large space: explore more

    def _globally_stagnant():
        """Check if search has stagnated globally."""
        return total_evals - last_improvement_eval >= GLOBAL_PATIENCE

    def _safe_eval(cand):
        """Evaluate a candidate, update tracking state. Returns makespan."""
        nonlocal best_ms, best_candidate, total_evals, last_improvement_eval
        ck = cand.key()
        if ck in evaluated_keys:
            return evaluated_keys[ck]
        try:
            makespan, feedback, stages, snm = eval_fn(cand)
            if makespan <= 0:
                feedback.makespan = float('inf')
                makespan = float('inf')
            cand.feedback = feedback
        except Exception:
            cand.feedback = BottleneckFeedback(
                makespan=float('inf'), d_eff=0, sram_utilization=0,
                depth_limited=False, engine_utils={},
                bottleneck_engine=Engine.VECTOR, idle_engines=[],
                imbalance_ratio=1.0, ii_actual=0, ii_theoretical=0,
                stall_ratio=1.0, signal=SignalType.GOOD)
            makespan = float('inf')
        total_evals += 1
        evaluated_keys[ck] = makespan
        if makespan < best_ms:
            best_ms = makespan
            best_candidate = cand
            last_improvement_eval = total_evals
        return makespan

    # Use a template for creating new candidates (preserves tile_config etc.)
    template = initial_candidates[0] if initial_candidates else SearchCandidate(
        tile_m=128, tile_n=128, perm_name=pn_list[0] if pn_list else "")

    # Default non-tile dimension values
    pn_default = initial_candidates[0].perm_name if initial_candidates else (pn_list[0] if pn_list else "")
    hd_default = initial_candidates[0].hoist_delta if initial_candidates else 0

    # Anchor tile_m at midpoint (robust default)
    tm_anchor = tm_opts[len(tm_opts) // 2]
    tn_anchor = tn_opts[len(tn_opts) // 2]

    # ================================================================
    # STAGE 1: Dead Dimension Detection (2-3 evals)
    # ================================================================
    # Evaluate anchor config
    base_cand = _make_candidate(tm_anchor, tn_anchor, pn_default, hd_default, tmpl=template)
    ms_base = _safe_eval(base_cand)

    frozen_perm = True
    frozen_hoist = True
    # Engine alternatives are not varied in this search

    best_pn = pn_default
    best_hd = hd_default

    # Probe permutation
    if len(pn_list) > 1 and total_evals < n_evals:
        alt_pn = pn_list[1] if pn_list[0] == pn_default else pn_list[0]
        cand_perm = _make_candidate(tm_anchor, tn_anchor, alt_pn, hd_default, tmpl=template)
        ms_perm = _safe_eval(cand_perm)
        if ms_base < float('inf') and abs(ms_perm - ms_base) / max(ms_base, 1e-9) > 0.01:
            frozen_perm = False
        # Track best perm so far
        if ms_perm < ms_base:
            best_pn = alt_pn

    # Probe hoist
    if total_evals < n_evals:
        hd_alt = 1 if hd_default <= 0 else -1
        cand_hoist = _make_candidate(tm_anchor, tn_anchor, best_pn, hd_alt, tmpl=template)
        ms_hoist = _safe_eval(cand_hoist)
        if ms_base < float('inf') and abs(ms_hoist - ms_base) / max(ms_base, 1e-9) > 0.01:
            frozen_hoist = False
        if ms_hoist < evaluated_keys.get(base_cand.key(), float('inf')):
            best_hd = hd_alt

    if verbose:
        print(f"    Stage 1 (dead dims): {total_evals} evals, "
              f"frozen_perm={frozen_perm}, frozen_hoist={frozen_hoist}, "
              f"best={best_ms:.1f}us")

    # ================================================================
    # STAGE 2: tile_n Sweep at anchor tile_m (len(tn_opts) evals)
    # ================================================================
    tn_results = {}  # tile_n -> makespan

    # Include anchor result if it used the current best non-tile dims
    anchor_key = _make_candidate(tm_anchor, tn_anchor, best_pn, best_hd, tmpl=template).key()
    if anchor_key in evaluated_keys:
        tn_results[tn_anchor] = evaluated_keys[anchor_key]

    # Fan-out sweep from mid-range anchor: start at tn_anchor index,
    # then alternate outward (anchor-1, anchor+1, anchor-2, anchor+2, ...)
    # This creates gradual improvement steps instead of one big jump.
    tn_anchor_idx = tn_opts.index(tn_anchor) if tn_anchor in tn_opts else len(tn_opts) // 2
    tn_sweep_order = [tn_opts[tn_anchor_idx]]
    for d in range(1, len(tn_opts)):
        if tn_anchor_idx - d >= 0:
            tn_sweep_order.append(tn_opts[tn_anchor_idx - d])
        if tn_anchor_idx + d < len(tn_opts):
            tn_sweep_order.append(tn_opts[tn_anchor_idx + d])

    # Phase 1: Evaluate initial fan-out probes (scale with tn_opts size)
    _s2_initial_probes = min(max(4, len(tn_opts) // 2), len(tn_sweep_order))
    for tn in tn_sweep_order[:_s2_initial_probes]:
        if total_evals >= n_evals or _globally_stagnant():
            break
        if tn in tn_results:
            continue
        cand = _make_candidate(tm_anchor, tn, best_pn, best_hd, tmpl=template)
        ms = _safe_eval(cand)
        tn_results[tn] = ms

    # Phase 2: Check monotonicity of sorted results so far
    mono_str = "too_few"
    _s2_used_binary = False
    if len(tn_results) >= 3 and total_evals < n_evals and not _globally_stagnant():
        sorted_tns = sorted(tn_results.keys())
        sorted_ms = [tn_results[t] for t in sorted_tns]
        diffs = [sorted_ms[i + 1] - sorted_ms[i] for i in range(len(sorted_ms) - 1)]
        # Check if 3+ consecutive values show consistent trend
        n_inc = sum(1 for d in diffs if d > 1e-6)
        n_dec = sum(1 for d in diffs if d < -1e-6)
        is_mono_inc = n_inc >= max(len(diffs) - 1, 1) and n_dec == 0
        is_mono_dec = n_dec >= max(len(diffs) - 1, 1) and n_inc == 0

        if is_mono_inc or is_mono_dec:
            # Monotonic: binary search in the improving direction
            mono_str = "increasing" if is_mono_inc else "decreasing"
            _s2_used_binary = True
            # For increasing makespan: smaller tn is better -> search left
            # For decreasing makespan: larger tn is better -> search right
            if is_mono_inc:
                # Optimal is at smaller tn values
                _bs_lo = 0
                _bs_hi = tn_opts.index(sorted_tns[0]) if sorted_tns[0] in tn_opts else 0
            else:
                # Optimal is at larger tn values
                _bs_hi = len(tn_opts) - 1
                _bs_lo = tn_opts.index(sorted_tns[-1]) if sorted_tns[-1] in tn_opts else len(tn_opts) - 1

            # Binary search: scale probes with tn_opts size
            _bs_max_probes = max(3, len(tn_opts) // 3)
            _bs_probes = 0
            while _bs_lo < _bs_hi and _bs_probes < _bs_max_probes and total_evals < n_evals and not _globally_stagnant():
                _bs_mid = (_bs_lo + _bs_hi) // 2
                _bs_tn = tn_opts[_bs_mid]
                if _bs_tn not in tn_results:
                    cand = _make_candidate(tm_anchor, _bs_tn, best_pn, best_hd, tmpl=template)
                    ms = _safe_eval(cand)
                    tn_results[_bs_tn] = ms
                    _bs_probes += 1
                # Decide direction based on local trend
                if _bs_mid > 0 and tn_opts[_bs_mid] in tn_results:
                    # Check if we should go left or right
                    _bs_ms = tn_results[tn_opts[_bs_mid]]
                    if is_mono_inc:
                        _bs_hi = _bs_mid  # search leftward (smaller tn)
                    else:
                        _bs_lo = _bs_mid + 1  # search rightward (larger tn)
                else:
                    break

            # Probe the opposite extreme to catch a second basin
            if is_mono_inc:
                opposite_tn = tn_opts[-1]
            else:
                opposite_tn = tn_opts[0]
            if opposite_tn not in tn_results and total_evals < n_evals and not _globally_stagnant():
                cand = _make_candidate(tm_anchor, opposite_tn, best_pn, best_hd, tmpl=template)
                ms = _safe_eval(cand)
                tn_results[opposite_tn] = ms

        else:
            # Non-monotonic: continue fan-out with rolling early-stop
            mono_str = "non-monotonic"
            # Track consecutive non-improving probes on each arm (left/right of anchor)
            _left_worsen = 0
            _right_worsen = 0
            _LEFT_STOP = max(2, len(tn_opts) // 3)   # scale with tn range
            _RIGHT_STOP = max(2, len(tn_opts) // 3)  # scale with tn range
            _cur_best_tn_ms = min(tn_results.values())

            for tn in tn_sweep_order[_s2_initial_probes:]:
                if total_evals >= n_evals or _globally_stagnant():
                    break
                if tn in tn_results:
                    continue
                # Determine if this probe is left or right of anchor
                _is_left = (tn < tn_anchor)
                _is_right = (tn > tn_anchor)
                if _is_left and _left_worsen >= _LEFT_STOP:
                    continue
                if _is_right and _right_worsen >= _RIGHT_STOP:
                    continue
                cand = _make_candidate(tm_anchor, tn, best_pn, best_hd, tmpl=template)
                ms = _safe_eval(cand)
                tn_results[tn] = ms
                if ms < _cur_best_tn_ms:
                    _cur_best_tn_ms = ms
                    _left_worsen = 0
                    _right_worsen = 0
                else:
                    if _is_left:
                        _left_worsen += 1
                    elif _is_right:
                        _right_worsen += 1
    elif len(tn_results) < 3:
        # Too few probes evaluated, mono unknown
        mono_str = "too_few"

    # Find best tile_n
    if tn_results:
        tn_star = min(tn_results, key=tn_results.get)
    else:
        tn_star = tn_anchor

    # Identify runner-up tile_n for cross-check in Stage 3
    tn_sorted_by_ms = sorted(tn_results.keys(), key=lambda t: tn_results[t])
    tn_runner = tn_sorted_by_ms[1] if len(tn_sorted_by_ms) > 1 else None

    # Track Stage 2 improvement for adaptive Stage 3 early stopping
    _s2_end_best = best_ms
    _s2_improvement_pct = (ms_base - _s2_end_best) / max(ms_base, 1e-9) if ms_base < float('inf') else 0.0

    if verbose:
        print(f"    Stage 2 (tile_n sweep): {total_evals} evals, "
              f"tn*={tn_star}, mono={mono_str}, binary={_s2_used_binary}, "
              f"s2_improv={_s2_improvement_pct:.1%}, best={best_ms:.1f}us")

    # ================================================================
    # STAGE 3: tile_m Sweep at best tile_n (len(tm_opts) evals)
    # ================================================================
    tm_results = {}  # tile_m -> makespan
    tm_no_improve = 0  # consecutive tile_m values with no improvement
    # Adaptive TM_EARLY_STOP: scale with S2 improvement and tm space size
    if _s2_improvement_pct > 0.30:
        TM_EARLY_STOP = 2                               # very big S2 improvement -> aggressive
    elif _s2_improvement_pct > 0.15:
        TM_EARLY_STOP = max(3, len(tm_opts) // 3)       # big improvement
    elif _s2_improvement_pct > 0.05:
        TM_EARLY_STOP = max(4, len(tm_opts) // 2)       # modest improvement
    else:
        TM_EARLY_STOP = max(5, (len(tm_opts) * 2) // 3) # no improvement -> explore more tm

    if not _globally_stagnant():
        for tm in tm_opts:
            if total_evals >= n_evals or _globally_stagnant():
                break
            cand = _make_candidate(tm, tn_star, best_pn, best_hd, tmpl=template)
            ck = cand.key()
            if ck in evaluated_keys:
                tm_results[tm] = evaluated_keys[ck]
                # Already-evaluated points don't count toward early stopping
                continue
            ms_before = best_ms
            ms = _safe_eval(cand)
            tm_results[tm] = ms
            # Early stopping: if N consecutive new tile_m evals show no improvement, stop
            if ms < ms_before:
                tm_no_improve = 0
            else:
                tm_no_improve += 1
            if tm_no_improve >= TM_EARLY_STOP:
                break

    # Find best tile_m
    if tm_results:
        tm_star = min(tm_results, key=tm_results.get)
    else:
        tm_star = tm_anchor

    # Cross-check: evaluate best tile_m at runner-up tile_n
    if not _globally_stagnant() and tn_runner is not None and tn_runner != tn_star and total_evals < n_evals:
        cand = _make_candidate(tm_star, tn_runner, best_pn, best_hd, tmpl=template)
        if cand.key() not in evaluated_keys:
            _safe_eval(cand)

    # Update patience after tile sweeps: if tile sweeps found significant improvement,
    # allow more exploration in later stages (the space likely has more to find)
    _s3_end_best = best_ms
    _total_improvement_pct = (ms_base - _s3_end_best) / max(ms_base, 1e-9) if ms_base < float('inf') else 0.0
    # Continuous patience extension proportional to improvement
    _patience_bonus = int(_total_improvement_pct * 20)  # 10% -> +2, 25% -> +5, 35% -> +7
    GLOBAL_PATIENCE = GLOBAL_PATIENCE + min(_patience_bonus, 10)

    if verbose:
        print(f"    Stage 3 (tile_m sweep): {total_evals} evals, "
              f"tm*={tm_star}, TM_EARLY_STOP={TM_EARLY_STOP}, best={best_ms:.1f}us")

    # ================================================================
    # STAGE 3.5: Cross-validation grid (top-K tm × top-K tn × perms)
    # ================================================================
    # Only for workloads with multiple perms and enough tile variety
    if not _globally_stagnant() and not frozen_perm and len(pn_list) > 1 and total_evals < n_evals:
        # Scale grid width with tile variety: more options -> wider grid
        _grid_k_tn = min(3, len(tn_results)) if len(tn_opts) >= 8 else min(2, len(tn_results))
        _grid_k_tm = min(2, len(tm_results)) if tm_results else 1
        tm_topk = sorted(tm_results.keys(), key=lambda t: tm_results[t])[:_grid_k_tm] if tm_results else [tm_star]
        tn_topk = sorted(tn_results.keys(), key=lambda t: tn_results[t])[:_grid_k_tn] if tn_results else [tn_star]
        for tm in tm_topk:
            for tn in tn_topk:
                for pn in pn_list:
                    if total_evals >= n_evals or _globally_stagnant():
                        break
                    cand = _make_candidate(tm, tn, pn, best_hd, tmpl=template)
                    if cand.key() not in evaluated_keys:
                        ms = _safe_eval(cand)
                        if ms < best_ms:
                            best_pn = pn

    # ================================================================
    # STAGE 4: Unfrozen Dimension Sweep (0-4 evals)
    # ================================================================
    # Use the global best tile point for sweeping unfrozen dims
    tm_best = best_candidate.tile_m if best_candidate else tm_star
    tn_best = best_candidate.tile_n if best_candidate else tn_star

    if not _globally_stagnant() and not frozen_perm and total_evals < n_evals:
        for pn in pn_list:
            if pn == best_pn:
                continue
            if total_evals >= n_evals or _globally_stagnant():
                break
            cand = _make_candidate(tm_best, tn_best, pn, best_hd, tmpl=template)
            if cand.key() not in evaluated_keys:
                ms = _safe_eval(cand)
                if ms < best_ms:
                    best_pn = pn

    if not _globally_stagnant() and not frozen_hoist and total_evals < n_evals:
        for hd in [-1, 0, 1]:
            if hd == best_hd:
                continue
            if total_evals >= n_evals or _globally_stagnant():
                break
            cand = _make_candidate(tm_best, tn_best, best_pn, hd, tmpl=template)
            if cand.key() not in evaluated_keys:
                ms = _safe_eval(cand)
                if ms < best_ms:
                    best_hd = hd

    if verbose:
        print(f"    Stage 4 (unfrozen dims): {total_evals} evals, best={best_ms:.1f}us")

    # ================================================================
    # STAGE 5: Neighborhood Refinement (remaining budget)
    # ================================================================
    stagnation = 0
    # Scale stagnation tolerance with space complexity
    MAX_STAGNATION = max(1, len(pn_list) // 2) + (1 if n_tile_combos > 60 else 0)

    while total_evals < n_evals and stagnation < MAX_STAGNATION and not _globally_stagnant():
        gb = best_candidate
        tm_b = gb.tile_m
        tn_b = gb.tile_n
        pn_b = gb.perm_name
        hd_b = gb.hoist_delta

        # Step-1 neighbors (always)
        neighbors = [
            (_step_tile(tm_opts, tm_b, -1), tn_b, pn_b),
            (_step_tile(tm_opts, tm_b, +1), tn_b, pn_b),
            (tm_b, _step_tile(tn_opts, tn_b, -1), pn_b),
            (tm_b, _step_tile(tn_opts, tn_b, +1), pn_b),
            (_step_tile(tm_opts, tm_b, -1), _step_tile(tn_opts, tn_b, -1), pn_b),
            (_step_tile(tm_opts, tm_b, +1), _step_tile(tn_opts, tn_b, +1), pn_b),
            (_step_tile(tm_opts, tm_b, -1), _step_tile(tn_opts, tn_b, +1), pn_b),
            (_step_tile(tm_opts, tm_b, +1), _step_tile(tn_opts, tn_b, -1), pn_b),
        ]

        # For larger spaces, add step-2 neighbors and cross-perm probes
        if n_tile_combos > 50:
            neighbors.extend([
                (_step_tile(tm_opts, tm_b, -2), tn_b, pn_b),
                (_step_tile(tm_opts, tm_b, +2), tn_b, pn_b),
                (tm_b, _step_tile(tn_opts, tn_b, -2), pn_b),
                (tm_b, _step_tile(tn_opts, tn_b, +2), pn_b),
            ])
        # Cross-perm probes at best tile point (if unfrozen)
        if not frozen_perm:
            for pn in pn_list:
                if pn != pn_b:
                    neighbors.append((tm_b, tn_b, pn))

        improved_this_round = False
        for (tm, tn, pn) in neighbors:
            if total_evals >= n_evals or _globally_stagnant():
                break
            cand = _make_candidate(tm, tn, pn, hd_b, tmpl=template)
            if cand.key() in evaluated_keys:
                continue
            ms_before = best_ms
            _safe_eval(cand)
            if best_ms < ms_before:
                improved_this_round = True

        if improved_this_round:
            stagnation = 0
        else:
            stagnation += 1

    if verbose:
        print(f"    Stage 5 (refinement): {total_evals} total evals, best={best_ms:.1f}us "
              f"config={best_candidate.describe() if best_candidate else '?'}")

    # Build history summary
    history.append({
        "round": 0,
        "beam_size": total_evals,
        "best_makespan": best_ms,
        "improvement": 0.0,
        "signals": {},
        "best_config": best_candidate.describe() if best_candidate else "",
        "best_signal": "",
        "evals_this_round": total_evals,
    })

    return BeamSearchResult(
        best_candidate=best_candidate,
        best_makespan=best_ms,
        rounds=1,
        history=history,
        all_evaluated=total_evals,
        converged_at=last_improvement_eval,
    )
