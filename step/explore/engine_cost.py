"""
Engine-Aware Cost Model for Overlapping-Aware Compilation.

Two cost models:
  Analytical: II-based makespan estimate, O(1) per candidate.
    Used for pruning obviously bad structural configurations.
  Simulator: OoO tile scheduler DES, O(N·S·K) per candidate.
    Used for ranking the remaining configurations.

This module bridges STEP fusion groups to the tile scheduler by:
  1. Building stage sequences from group operations (using ENGINE_ASSIGNMENT)
  2. Computing per-stage latencies (from the hardware constants)
  3. Computing per-tile SBUF footprint
  4. Running structural config enumeration + evaluation
"""

import math
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional

from ..ir.graph import OpType, STRUCTURAL_OPS, REDUCTION_OPS
from ..codegen.nki_ops import (
    Engine, ENGINE_ASSIGNMENT, compute_fusion_factor,
    OP_LATENCY_MODEL, OP_THROUGHPUT_OVERRIDE, LatencyModel,
    ENGINE_ALTERNATIVES, engine_alt_cost_ratio,
)
from ..schedule import hardware as _hardware
from ..schedule.hardware import (
    PMAX, TILE_N, SBUF_CAPACITY, SRAM_USABLE,
    DMA_SETUP_US,
    dtype_bytes,
)
from .tile_scheduler import (
    Stage, OoOTileScheduler, SchedulerResult,
    analytical_makespan as _analytical_makespan,
    enumerate_structural_configs,
)


# =============================================================================
# ENGINE PROFILE
# =============================================================================

@dataclass
class EngineProfile:
    """Per-engine latency breakdown for one tile of a fusion group."""
    tensor_us: float = 0.0    # TensorE time (matmul/transpose)
    vector_us: float = 0.0    # VectorE time (elementwise)
    scalar_us: float = 0.0    # ScalarE time (transcendental + reduction)
    dma_load_us: float = 0.0  # DMA load time
    dma_store_us: float = 0.0 # DMA store time
    psum_copy_us: float = 0.0 # PSUM → SBUF drain time

    @property
    def total_compute_us(self) -> float:
        return self.tensor_us + self.vector_us + self.scalar_us

    @property
    def total_dma_us(self) -> float:
        return self.dma_load_us + self.dma_store_us

    @property
    def total_us(self) -> float:
        return self.total_compute_us + self.total_dma_us + self.psum_copy_us

    @property
    def bottleneck_engine(self) -> str:
        times = {
            'TensorE': self.tensor_us,
            'VectorE': self.vector_us,
            'ScalarE': self.scalar_us,
            'DMA': self.dma_load_us + self.dma_store_us,
        }
        return max(times, key=times.get)

    @property
    def balance_ratio(self) -> float:
        """Ratio of total compute to bottleneck engine. 1.0 = perfectly balanced."""
        bottleneck = max(self.tensor_us, self.vector_us, self.scalar_us,
                        self.dma_load_us + self.dma_store_us)
        if bottleneck == 0:
            return 1.0
        return self.total_us / (4 * bottleneck)  # 4 engines


@dataclass
class OverlapResult:
    """Result of overlapping exploration for one fusion group."""
    best_config: List[int]      # Best barrier positions
    best_tile_size: int         # Best tile size (rows)
    best_makespan: float        # Best predicted makespan (us)
    best_d_eff: int             # Effective depth at best config
    all_results: List[Dict] = field(default_factory=list)  # All evaluated candidates
    profile: Optional[EngineProfile] = None  # Engine profile at best tile size
    # STEP framework extensions
    phase_ii_us: Optional[List[float]] = None     # Per-phase initiation interval
    effective_ii_us: Optional[float] = None       # Overall effective II
    engine_mapping: Optional[Dict[int, str]] = None  # Per-stage engine overrides used


# =============================================================================
# LATENCY ESTIMATION (per-op, per-tile)
# =============================================================================

def _tensor_latency_us(M: int, K: int, N: int) -> float:
    """Matrix-engine latency for one tile: one instruction per TENSOR_TILE_M x K x N block."""
    hw = _hardware.active()
    n_instructions = (math.ceil(M / hw.TENSOR_TILE_M) *
                     math.ceil(K / hw.TENSOR_TILE_K) *
                     math.ceil(N / hw.TENSOR_TILE_N))
    return n_instructions * hw.TENSOR_INSTRUCTION_LATENCY_NS / 1000.0


def _transpose_latency_us(M: int, N: int) -> float:
    """Transpose latency: same as matmul with K=1 (one instruction per MxN tile)."""
    hw = _hardware.active()
    n_instructions = math.ceil(M / hw.TENSOR_TILE_M) * math.ceil(N / hw.TENSOR_TILE_M)
    return n_instructions * hw.TENSOR_INSTRUCTION_LATENCY_NS / 1000.0


def _compute_latency_us(elements: int, op_type: OpType, engine: Engine) -> float:
    """Compute latency for a vector/scalar-engine op using the OP_THROUGHPUT_OVERRIDE table."""
    hw = _hardware.active()
    throughput_map = {
        'reduction': hw.VECTOR_REDUCTION_THROUGHPUT,
        'division': hw.SCALAR_DIVISION_THROUGHPUT,
    }
    engine_default = {
        Engine.VECTOR: hw.VECTOR_ELEMENTWISE_THROUGHPUT,
        Engine.SCALAR: hw.SCALAR_FMA_THROUGHPUT,
    }
    override = hw.OP_THROUGHPUT_OVERRIDE.get(op_type)
    if override:
        throughput = throughput_map.get(override, engine_default.get(engine, 1.0))
    else:
        throughput = engine_default.get(engine, 1.0)
    return elements / throughput if throughput > 0 else 0.001


def _dma_latency_us(bytes_moved: int) -> float:
    """DMA latency for load or store."""
    hw = _hardware.active()
    return bytes_moved / (hw.DMA_BYTES_PER_US * hw.DMA_BW_EFFICIENCY) + hw.DMA_SETUP_US


def _psum_drain_latency_us(elements: int) -> float:
    """Accumulator drain (PSUM -> SBUF copy) latency."""
    hw = _hardware.active()
    return elements / hw.VECTOR_COPY_THROUGHPUT + hw.PSUM_COPY_LAUNCH_US


def grid_steps_per_tile(group, tile_m: int, tile_n: int,
                        tiles: Optional[Dict[str, int]] = None) -> int:
    """Loop iterations of the generated kernel per M tile.

    The N, contraction and streaming dimensions are tiled by ``tile_n``, or by their
    entries in ``tiles`` when given.
    """
    from ..analysis.dimensions import DimRole
    if tiles is not None:
        spatial = [n for n, d in group.dims.items() if d.role == DimRole.SPATIAL]
        steps = 1
        for name, d in group.dims.items():
            if d.role == DimRole.BATCH or (spatial and name == spatial[0]):
                continue
            steps *= math.ceil(d.size / min(tiles.get(name, d.size), d.size))
        return steps
    spatial = [d.size for d in group.dims.values() if d.role == DimRole.SPATIAL]
    n_size = spatial[1] if len(spatial) > 1 else 0
    steps = math.ceil(n_size / tile_n) if n_size > tile_n else 1
    for d in group.dims.values():
        if d.role in (DimRole.CONTRACTION, DimRole.STREAMING):
            steps *= math.ceil(d.size / min(tile_n, d.size))
    return steps


# =============================================================================
# STAGE SEQUENCE BUILDER (from FusionGroup)
# =============================================================================

def build_stages_from_group(group, tile_m: int, tile_n: int,
                            dtype_str: str = 'bfloat16',
                            engine_overrides: Optional[Dict[int, 'Engine']] = None,
                            tiles: Optional[Dict[str, int]] = None,
                            lowering: Optional[Dict[str, int]] = None,
                            order: Optional[List[str]] = None,
                            ) -> Tuple[List[Stage], int, int, int, Dict[int, Optional[int]]]:
    """Build a stage sequence from a STEP FusionGroup.

    Args:
        group: FusionGroup with nodes, dims, etc.
        tile_m: MEMORY tile size in M dimension (loop granularity, e.g. 512).
                Compute tiles of PMAX=128 rows are formed within each instruction.
        tile_n: MEMORY tile size in N (free/spatial) dimension (e.g. 1024).
                Compute tiles of TILE_N=512 columns are formed within each instruction.
        dtype_str: Data type for byte calculations
        tiles: Memory tile of every dimension, when the target tiles the contraction
               dimension independently of N (otherwise both use ``tile_n``)
        lowering: Lowering parameters chosen with the tiles (``hardware.tile_variants``)
        order: Loop order of the dimensions, outermost first, when ``tiles`` is given

    Returns:
        (stages, per_tile_sbuf, batch_total, broadcast_sbuf_bytes, stage_node_map) tuple.
        broadcast_sbuf_bytes is the static SBUF footprint for this group
        (broadcast inputs like weights/biases that persist for the group's lifetime).
        stage_node_map maps stage_id → node.id for compute stages,
        or stage_id → None for DMA load/store stages.

    DMA/SBUF costs use the MEMORY tile sizes (tile_m, tile_n) since those
    determine how much data is actually loaded per iteration. Compute latency
    accounts for the full memory tile by computing ceil(tile_m/128) * ceil(tile_n/512)
    compute instructions per memory tile.
    """
    from ..analysis.dimensions import DimRole

    hw = _hardware.active()
    dbytes = hw.dtype_bytes(dtype_str)
    nodes = group.nodes
    dims = group.dims

    # Find dimension sizes and inner iteration counts
    m_size = 0
    n_size = 0
    k_size = 0
    reduction_size = 0
    for dname, dinfo in dims.items():
        if dinfo.role == DimRole.SPATIAL:
            if m_size == 0:
                m_size = dinfo.size
            else:
                n_size = dinfo.size
        elif dinfo.role == DimRole.CONTRACTION:
            k_size = dinfo.size
        elif dinfo.role == DimRole.REDUCTION:
            reduction_size = dinfo.size
            if n_size == 0:
                n_size = dinfo.size

    if m_size == 0:
        m_size = tile_m
    if n_size == 0:
        n_size = tile_n

    # Compute inner iteration multiplier for reduction/contraction dims.
    # These use MEMORY tile sizes — how much data per loop iteration.
    # TensorE sub-tiles to 128x128x512 within each instruction.
    reduction_tile = min(tile_n, reduction_size) if reduction_size > 0 else 0
    reduction_iters = math.ceil(reduction_size / reduction_tile) if reduction_tile > 0 else 1
    # K tile: use the memory tile size from the schedule, not clamped to PMAX.
    # nc_matmul tiles K to 128 itself, but DMA loads the full K memory tile.
    contraction_tile = min(tile_n, k_size) if k_size > 0 else 0  # Memory tile for K
    if tiles is not None and k_size > 0:
        for dname, dinfo in dims.items():
            if dinfo.role == DimRole.CONTRACTION:
                contraction_tile = min(tiles.get(dname, k_size), k_size)
    contraction_iters = math.ceil(k_size / contraction_tile) if contraction_tile > 0 else 1

    # Build dim_size → tile_size mapping for byte calculation.
    # Uses MEMORY tile sizes (not compute tiles) — this determines actual
    # DMA bytes and SBUF footprint per loop iteration.
    dim_tile_map = {}  # full_size → memory_tile_size
    for dname, dinfo in dims.items():
        if dinfo.role == DimRole.SPATIAL:
            # First spatial = M (tile_m), second = N (tile_n)
            if dinfo.size not in dim_tile_map:
                dim_tile_map[dinfo.size] = tile_m
            else:
                dim_tile_map[dinfo.size] = tile_n
        elif dinfo.role == DimRole.CONTRACTION:
            # K: memory tile (e.g. 512, 1024, 2048), not clamped to PMAX=128.
            # DMA loads the full memory tile; nc_matmul tiles it to 128.
            dim_tile_map[dinfo.size] = contraction_tile if contraction_tile > 0 else min(tile_n, dinfo.size)
        elif dinfo.role == DimRole.REDUCTION:
            dim_tile_map[dinfo.size] = min(tile_n, dinfo.size)
        elif dinfo.role == DimRole.BATCH:
            dim_tile_map[dinfo.size] = dinfo.size  # Batch not tiled

    # Batch dims are processed one at a time in the outer loop.
    # Per-tile bytes should exclude batch (each tile is one batch element's work).
    batch_sizes = set()
    batch_total = 1
    for dname, dinfo in dims.items():
        if dinfo.role == DimRole.BATCH:
            batch_sizes.add(dinfo.size)
            batch_total *= dinfo.size

    def _tile_bytes(shape):
        """Compute per-tile bytes for a tensor shape (batch excluded)."""
        result = dbytes
        for s in shape:
            if s in batch_sizes:
                result *= 1  # Batch loop processes one element at a time
            else:
                result *= dim_tile_map.get(s, s)
        return result

    # Compute input/output bytes per tile (batch excluded since outer loop
    # processes one batch element at a time).
    # Distinguish tiled inputs (contain partition dim M) from broadcast inputs
    # (e.g., weights, gamma). Broadcast inputs are shared, not per-tile SBUF.
    tiled_input_bytes = 0
    broadcast_input_bytes = 0
    for inp in group.external_inputs:
        tb = _tile_bytes(inp.shape)
        has_m_dim = any(s == m_size for s in inp.shape) if m_size > 0 else len(inp.shape) >= 2
        if has_m_dim and len(inp.shape) >= 2:
            tiled_input_bytes += tb
        else:
            broadcast_input_bytes += tb
    input_bytes = tiled_input_bytes + broadcast_input_bytes

    # Output: external outputs per tile (always tiled by M)
    output_bytes = 0
    for out in group.external_outputs:
        output_bytes += _tile_bytes(out.shape)

    # Fallback if no external I/O detected
    if input_bytes == 0:
        input_bytes = tile_m * tile_n * dbytes
        tiled_input_bytes = input_bytes
    if output_bytes == 0:
        output_bytes = tile_m * tile_n * dbytes

    # For contraction (matmul K-loop), DMA loads tiles iteratively.
    # For reduction (mean/sum), DMA loads the full row in one shot.
    inner_iters = max(reduction_iters, contraction_iters)
    # Only contraction actually tiles the DMA — reduction loads full row
    dma_scale = contraction_iters if contraction_iters > 1 else 1
    if reduction_size > 0 and contraction_iters <= 1:
        # Reduction: DMA loads full row (reduction_size elements, not tiled)
        # Already accounted for by tile_bytes using full reduction size via dim_tile_map
        # But dim_tile_map tiles reduction to tile_n, so we need to scale
        dma_scale = reduction_iters
    dma_input_bytes = tiled_input_bytes * dma_scale + broadcast_input_bytes

    # Per-tile SBUF footprint: ALL buffers that live during tile execution.
    # This includes:
    #   1. Tiled input buffer (loaded from HBM, freed after compute consumes it)
    #   2. Output buffer (produced by compute, freed after DMA store)
    #   3. Intermediate compute buffers (e.g., matmul result in fp32,
    #      softmax scores buffer) — these are typically the LARGEST consumer
    #   4. Small per-tile bookkeeping (running max/sum, partial reductions)
    #
    # The intermediate buffer is the key: for a matmul producing M×N in fp32,
    # this is tile_m × tile_n × 4 bytes. For softmax/attention, the scores
    # buffer (tile_m × K_CHUNK × 4B) can be very large.
    #
    # Broadcast inputs (weights) occupy fixed SBUF, not scaled by d.

    # Base: tiled I/O buffers
    per_tile_sbuf = tiled_input_bytes + output_bytes

    # Intermediate compute buffer: the largest intermediate is typically
    # the matmul output in fp32 (4 bytes per element instead of 2 for fp16).
    # For contraction groups: accumulator is tile_m × tile_n × 4B (fp32)
    # For reduction groups: partial result is tile_m × reduction_tile × dbytes
    if k_size > 0:
        # Contraction (matmul): output accumulator in fp32
        # This is the dominant SBUF consumer for matmul-heavy workloads
        intermediate_bytes = tile_m * tile_n * 4  # fp32 accumulator
        per_tile_sbuf += intermediate_bytes
    if inner_iters > 1:
        # Add accumulator buffer for partial reduction results
        per_tile_sbuf += tile_m * min(tile_n, max(reduction_size, 1)) * dbytes

    # NCC runtime overhead (~4MB for instruction cache, stack, sync buffers)
    # is already accounted for in SRAM_USABLE (24MB) vs physical SBUF (28MB).
    # Do NOT add it again to broadcast_input_bytes.

    # For reduction groups, identify which nodes are pre-reduction (iterate
    # over the full reduction dim) vs post-reduction (operate on reduced result).
    # Pre-reduction ops have the full reduction dim in their output shape;
    # post-reduction ops don't (they consume the reduced scalar/vector).
    reduction_node_ids = set()
    pre_reduction_ids = set()
    if reduction_size > 0:
        for node in nodes:
            if node.op_type in REDUCTION_OPS:
                reduction_node_ids.add(node.id)
        # Walk backwards from reduction ops to find pre-reduction chain
        visited = set()
        queue = list(reduction_node_ids)
        while queue:
            nid = queue.pop()
            if nid in visited:
                continue
            visited.add(nid)
            pre_reduction_ids.add(nid)
            for node in nodes:
                if node.id == nid:
                    for inp in node.inputs:
                        if inp.id not in visited:
                            queue.append(inp.id)

    stages = []
    stage_node_map: Dict[int, Optional[int]] = {}
    stage_id = 0

    # Stage 0: DMA load (scaled by inner loop iterations)
    # Uses DMA_READ channel — separate from DMA_WRITE for read/write overlap
    # For matmul workloads with N-loop: RHS is reloaded per N-tile.
    # Each N-tile reload issues K/128 dma_transpose commands, each with setup.
    # RHS weight reload setup: NCC batches dma_transpose commands within
    # affine_range, so setup is per-N-iteration (not per-command).
    n_n_tiles_dma = math.ceil(n_size / tile_n) if n_size > tile_n and k_size > 0 else 1
    rhs_setup_overhead = n_n_tiles_dma * hw.DMA_SETUP_US  # ONE setup per N-iteration
    if hw.GRID_STEP_US:
        rhs_setup_overhead += hw.GRID_STEP_US * grid_steps_per_tile(group, tile_m, tile_n, tiles)
    # Buffer lifecycle: input buffer allocated at DMA_READ start
    input_buf_bytes = tiled_input_bytes
    output_buf_bytes = output_bytes
    intermediate_buf_bytes = per_tile_sbuf - input_buf_bytes - output_buf_bytes

    stages.append(Stage(
        stage_id=stage_id, engine=Engine.DMA_READ,
        latency_us=_dma_latency_us(dma_input_bytes) + rhs_setup_overhead,
        sbuf_bytes=input_bytes, name="dma_load",
        sbuf_alloc=input_buf_bytes + intermediate_buf_bytes))
    stage_node_map[stage_id] = None  # DMA load, no associated node
    stage_id += 1

    # Build reverse lookup: OpType → list of applicable ENGINE_ALTERNATIVES keys
    _op_to_alts = {}
    for alt_key, alt_spec in hw.ENGINE_ALTERNATIVES.items():
        op = alt_spec['op']
        _op_to_alts.setdefault(op, []).append(alt_key)

    body = hw.body_cost(group, tile_m, tile_n, tiles, lowering, order) if hw.body_cost is not None else None
    body_work = body['work'] if body is not None else None

    # Pass 1: Collect compute ops with raw (unfused) latencies
    raw_ops = []  # (engine, latency, name, node_id)
    for node in nodes:
        if node.op_type in (OpType.INPUT, OpType.CONSTANT):
            continue
        if node.op_type in STRUCTURAL_OPS:
            continue  # Zero-cost index transforms

        engine = hw.ENGINE_ASSIGNMENT.get(node.op_type)
        if engine is None:
            continue

        # Apply caller-specified engine override (from feedback-directed search)
        if engine_overrides and node.id in engine_overrides:
            engine = engine_overrides[node.id]

        elements = tile_m * tile_n  # M × N elements per tile

        # Pre-reduction ops operate on the full reduction dimension per tile.
        is_pre_reduction = node.id in pre_reduction_ids
        if is_pre_reduction and reduction_size > 0:
            full_elements = tile_m * reduction_size
        else:
            full_elements = elements
        if body_work is not None and node.id in body_work:
            full_elements = body_work[node.id]

        # Table-driven latency: OP_LATENCY_MODEL selects formula, no op-type branching
        model = hw.OP_LATENCY_MODEL.get(node.op_type, LatencyModel.ELEMENTWISE)
        name = node.op_type.name.lower()
        if model == LatencyModel.MATMUL:
            # Per-tile matmul includes the inner N-loop: each M-tile iterates
            # over n_n_tiles = n_size / tile_n N-tiles, reloading RHS each time.
            # Without this scaling, the model underestimates by n_n_tiles factor.
            n_n_iters = math.ceil(n_size / tile_n) if n_size > tile_n else 1
            latency = _tensor_latency_us(tile_m, k_size if k_size > 0 else tile_n, tile_n)
            latency *= n_n_iters
            if body is not None and body.get('matmul_rows'):
                # Every weight tile is loaded before the rows of one sub-block stream
                # through it.
                rows = body['matmul_rows']
                latency *= (rows + getattr(hw, 'TENSOR_WEIGHT_LOAD_ROWS', 0)) / rows
        elif model == LatencyModel.TRANSPOSE:
            latency = _transpose_latency_us(tile_m, tile_n)
        elif engine == Engine.DMA:
            latency = _dma_latency_us(elements * dbytes)
        else:
            latency = _compute_latency_us(full_elements, node.op_type, engine)

        # Engine alternative: check if this op has a tile-size-dependent
        # alternative engine. Apply when the alternative
        # is faster at the current tile free dimension.
        # Skip engine alternatives if caller already overrode this node
        if not (engine_overrides and node.id in engine_overrides):
            alt_keys = _op_to_alts.get(node.op_type, [])
            for alt_key in alt_keys:
                alt_spec = hw.ENGINE_ALTERNATIVES[alt_key]
                condition = alt_spec['condition']
                # Check condition
                if condition == 'always':
                    matched = True
                elif condition == 'broadcast' and len(node.inputs) >= 2:
                    shapes = [inp.shape for inp in node.inputs if inp.shape]
                    matched = (len(shapes) >= 2 and
                        any(len(s) < len(shapes[0]) or
                            any(d == 1 for d in s) for s in shapes))
                else:
                    matched = False
                if matched:
                    cost_ratio = hw.engine_alt_cost_ratio(alt_key, tile_n)
                    if cost_ratio < 1.0:
                        engine = alt_spec['alt_engine']
                        latency *= cost_ratio
                    break  # Only apply first matching alternative

        raw_ops.append((engine, latency, name, node.id))

    # Pass 2: Group consecutive same-engine ops and apply ISA fusion.
    # NCC fuses adjacent ops on the same engine into fewer instructions.
    # The fusion factor is derived from ENGINE_FUSION_CHAIN_LENGTH (ISA property).
    i = 0
    while i < len(raw_ops):
        engine = raw_ops[i][0]
        # Collect consecutive ops on the same engine
        run_end = i + 1
        while run_end < len(raw_ops) and raw_ops[run_end][0] == engine:
            run_end += 1
        run_length = run_end - i
        ff = hw.compute_fusion_factor(engine, run_length)
        for j in range(i, run_end):
            _, latency, name, node_id = raw_ops[j]
            stages.append(Stage(
                stage_id=stage_id, engine=engine,
                latency_us=latency * ff, name=name))
            stage_node_map[stage_id] = node_id
            stage_id += 1
        i = run_end

    # PSUM drain (if group has contraction)
    # For matmul with N-loop: drain happens per N-tile iteration
    n_n_tiles = math.ceil(n_size / tile_n) if n_size > tile_n and k_size > 0 else 1
    if group.has_contractions:
        drain_elements = tile_m * tile_n
        if hw.ACCUMULATE_PER_STEP and body is not None:
            # Every contraction step reads, adds to and writes back each accumulator.
            drain_elements *= 1 + body['accumulators'] * contraction_iters
        stages.append(Stage(
            stage_id=stage_id, engine=Engine.VECTOR,
            latency_us=_psum_drain_latency_us(drain_elements) * n_n_tiles,
            name="psum_drain"))
        stage_node_map[stage_id] = None  # PSUM drain, no associated node
        stage_id += 1

    # Compute repeats once per tile of a streaming dimension
    if hw.COUNT_STREAMING_ITERATIONS:
        stream_iters = 1
        for dinfo in dims.values():
            if dinfo.role == DimRole.STREAMING:
                stream_iters *= math.ceil(dinfo.size / min(tile_n, dinfo.size))
        if stream_iters > 1:
            for s in stages[1:]:
                s.latency_us *= stream_iters
    if body is not None and body.get('compute_fraction', 1.0) != 1.0:
        for s in stages[1:]:
            s.latency_us *= body['compute_fraction']

    # Buffer lifecycle: last compute stage frees input buffer (no longer needed)
    # Find the last compute stage and mark it
    if len(stages) > 1:
        stages[-1].sbuf_free = input_buf_bytes + intermediate_buf_bytes

    # DMA store — uses DMA_WRITE channel (overlaps with DMA_READ)
    # For matmul with N-loop: store happens per N-tile
    # Buffer lifecycle: output buffer allocated at first compute, freed at DMA_WRITE end
    first_compute_idx = 1  # stage after DMA_READ
    if len(stages) > first_compute_idx:
        stages[first_compute_idx].sbuf_alloc = (stages[first_compute_idx].sbuf_alloc or 0) + output_buf_bytes

    if body is not None and body.get('sub_blocks'):
        # A body that runs its work as a sequence of ``sub_blocks`` independent sub-blocks
        # overlaps the engines only across sub-blocks: the work of the other engines on
        # one sub-block is exposed on the critical engine.
        busy = {}
        for s in stages[1:]:
            if 'DMA' not in s.engine.name:
                busy[s.engine] = busy.get(s.engine, 0.0) + s.latency_us
        if len(busy) > 1:
            critical = max(busy, key=busy.get)
            exposed = (sum(busy.values()) - busy[critical]) / body['sub_blocks']
            stages.append(Stage(stage_id=stage_id, engine=critical, latency_us=exposed,
                                name="sub_block_fill"))
            stage_node_map[stage_id] = None
            stage_id += 1

    if body is not None and body.get('copy_bytes'):
        # A copy made by a separate operation before the kernel runs cannot overlap with
        # the kernel, so it lengthens the critical engine.
        busy = {}
        for s in stages[1:]:
            busy[s.engine] = busy.get(s.engine, 0.0) + s.latency_us
        if busy:
            stages.append(Stage(
                stage_id=stage_id, engine=max(busy, key=busy.get),
                latency_us=_dma_latency_us(int(body['copy_bytes'])), name="hbm_copy"))
            stage_node_map[stage_id] = None
            stage_id += 1

    store_us = _dma_latency_us(output_bytes) * n_n_tiles
    if body is not None:
        store_us = _dma_latency_us(int(body['store_bytes']))
    stages.append(Stage(
        stage_id=stage_id, engine=Engine.DMA_WRITE,
        latency_us=store_us,
        sbuf_bytes=0, name="dma_store",
        sbuf_free=output_buf_bytes))
    stage_node_map[stage_id] = None
    stage_id += 1

    return stages, per_tile_sbuf, batch_total, broadcast_input_bytes, stage_node_map


# =============================================================================
# STAGE BUILDER FROM MAPPED TEMPLATE
# =============================================================================

def build_stages_from_mapped_template(template, tile_m: int, tile_n: int,
                                       input_bytes: int = 0,
                                       output_bytes: int = 0,
                                       dtype_str: str = 'bfloat16',
                                       k_size: int = 0) -> Tuple[List[Stage], int]:
    """Convert MappedTemplate to Stage list for the OoO tile scheduler.

    Same output format as build_stages_from_group() so explore_overlap()
    and the DES simulator work unchanged. The difference: MappedOps have
    ISA-fused latency models (fewer, faster stages).

    Args:
        template: MappedTemplate from apply_isa_mapping()
        tile_m, tile_n: Memory tile sizes
        input_bytes, output_bytes: Pre-computed DMA sizes
        dtype_str: Data type
        k_size: Contraction dimension (for matmul ops)

    Returns:
        (stages, per_tile_sbuf) tuple
    """
    dbytes = dtype_bytes(dtype_str)
    if input_bytes == 0:
        input_bytes = tile_m * tile_n * dbytes
    if output_bytes == 0:
        output_bytes = tile_m * tile_n * dbytes

    per_tile_sbuf = input_bytes + output_bytes
    elements = tile_m * tile_n

    stages = []
    stage_id = 0

    # DMA load (read channel)
    stages.append(Stage(stage_id, Engine.DMA_READ, _dma_latency_us(input_bytes),
                        name="dma_load"))
    stage_id += 1

    has_matmul = False

    for mop in template.ops:
        engine = mop.engine
        latency_model = mop.latency_model

        if latency_model == 'matmul':
            kk = k_size or tile_n
            latency = _tensor_latency_us(tile_m, kk, tile_n)
            has_matmul = True
        elif latency_model == 'transpose':
            latency = _transpose_latency_us(tile_m, tile_n)
        elif latency_model == 'fused_reduce':
            # ISA-fused activation_reduce: faster than separate square+reduce
            # Roughly 0.6x the cost of separate ops (fused instruction)
            latency = _compute_latency_us(elements, OpType.MUL, Engine.SCALAR) * 0.6
        else:
            latency = _compute_latency_us(elements, OpType.MUL, engine)

        stages.append(Stage(stage_id, engine, latency,
                            name=mop.isa_template))
        stage_id += 1

    if has_matmul:
        stages.append(Stage(stage_id, Engine.VECTOR,
                            _psum_drain_latency_us(elements),
                            name="psum_drain"))
        stage_id += 1

    # DMA store (write channel)
    stages.append(Stage(stage_id, Engine.DMA_WRITE,
                        _dma_latency_us(output_bytes),
                        name="dma_store"))

    return stages, per_tile_sbuf


# =============================================================================
# PROLOGUE PLACEMENT COST COMPARISON
# =============================================================================

def sbuf_prologue_saves_dma(prologue_shape: tuple, matmul_sbuf_budget: int,
                             dtype_str: str = 'bfloat16') -> float:
    """Estimate DMA savings from keeping prologue result in SBUF vs HBM.

    When the prologue output (e.g., K_norm_T) is small enough to persist in
    SBUF alongside the matmul buffers, skip the HBM round-trip entirely.

    Args:
        prologue_shape: shape of the prologue output (e.g., (128, 2048) for K_norm_T)
        matmul_sbuf_budget: remaining SBUF after matmul buffers (bytes)
        dtype_str: data type

    Returns:
        Estimated savings in microseconds (positive = SBUF is better).
        Returns 0 if the prologue doesn't fit in remaining SBUF.
    """
    dbytes = dtype_bytes(dtype_str)
    prologue_bytes = 1
    for s in prologue_shape[-2:]:  # Only spatial dims, not batch
        prologue_bytes *= s
    prologue_bytes *= dbytes

    if prologue_bytes > matmul_sbuf_budget:
        return 0.0  # Doesn't fit — must use HBM

    # DMA cost of writing prologue to HBM + reading it back
    dma_savings = _dma_latency_us(prologue_bytes) + _dma_latency_us(prologue_bytes)
    return dma_savings


def factored_prologue_saves_dma(M: int, K: int, dtype_str: str = 'bfloat16') -> float:
    """Estimate DMA savings from factored prologue vs pre-normalized HBM.

    Pre-normalized: write x_norm to HBM (M*K*2B) + read via dma_transpose (M*K*2B)
    Factored: no x_norm HBM, but adds normalize compute (VectorE) + rms correction

    Returns estimated savings in microseconds (positive = factored is better).
    """
    dbytes = dtype_bytes(dtype_str)
    x_norm_bytes = M * K * dbytes

    # DMA cost of writing + reading x_norm
    dma_write_us = _dma_latency_us(x_norm_bytes)
    dma_read_us = _dma_latency_us(x_norm_bytes)
    dma_savings = dma_write_us + dma_read_us

    # Extra compute cost of factored path:
    # - VectorE: x * weight per (128, 128) subtile = M/128 * K/128 multiplies
    # - TensorE: nc_transpose per subtile (same count as pre-normalized)
    # - VectorE: rms_inv correction per output tile (M/128 * N/BN tiles, ~negligible)
    n_subtiles = (M // 128) * (K // 128)
    vec_cost = n_subtiles * 0.03  # ~30ns per VectorE multiply

    return dma_savings - vec_cost


# =============================================================================
# SIMPLIFIED STAGE BUILDER (from an explicit op list)
# =============================================================================

def build_stages_from_ops(op_specs: List[Dict],
                          tile_m: int = 128, tile_n: int = 512,
                          k_size: int = 0,
                          input_bytes: int = 0, output_bytes: int = 0,
                          dtype_str: str = 'bfloat16') -> Tuple[List[Stage], int]:
    """Build stages from a simple operation specification list.

    Args:
        op_specs: List of dicts with 'op_type' (OpType) and optionally 'shape'
        tile_m, tile_n: Tile dimensions
        k_size: Contraction dimension (for matmul)
        input_bytes, output_bytes: Pre-computed DMA sizes
        dtype_str: Data type

    Returns:
        (stages, per_tile_sbuf) tuple
    """
    dbytes = dtype_bytes(dtype_str)
    if input_bytes == 0:
        input_bytes = tile_m * tile_n * dbytes
    if output_bytes == 0:
        output_bytes = tile_m * tile_n * dbytes

    per_tile_sbuf = input_bytes + output_bytes

    stages = []
    stage_id = 0

    # DMA load (read channel)
    stages.append(Stage(stage_id, Engine.DMA_READ, _dma_latency_us(input_bytes), name="dma_load"))
    stage_id += 1

    elements = tile_m * tile_n
    has_matmul = False

    # Collect raw ops first
    raw_ops = []
    for spec in op_specs:
        op_type = spec['op_type']
        engine = ENGINE_ASSIGNMENT.get(op_type)
        if engine is None:
            continue

        model = OP_LATENCY_MODEL.get(op_type, LatencyModel.ELEMENTWISE)
        if model == LatencyModel.MATMUL:
            kk = spec.get('k_size', k_size) or tile_n
            latency = _tensor_latency_us(tile_m, kk, tile_n)
            has_matmul = True
        elif model == LatencyModel.TRANSPOSE:
            latency = _transpose_latency_us(tile_m, tile_n)
        elif engine == Engine.DMA:
            latency = _dma_latency_us(elements * dtype_bytes(dtype_str))
        else:
            latency = _compute_latency_us(elements, op_type, engine)

        # Engine alternative: check spec-level 'broadcast' flag or auto-detect
        if spec.get('broadcast', False):
            for alt_key, alt_spec in ENGINE_ALTERNATIVES.items():
                if alt_spec['op'] == op_type and alt_spec['condition'] == 'broadcast':
                    cost_ratio = engine_alt_cost_ratio(alt_key, tile_n)
                    if cost_ratio < 1.0:
                        engine = alt_spec['alt_engine']
                        latency *= cost_ratio
                    break

        raw_ops.append((engine, latency, op_type.name.lower()))

    # Apply ISA fusion: group consecutive same-engine ops
    i = 0
    while i < len(raw_ops):
        engine = raw_ops[i][0]
        run_end = i + 1
        while run_end < len(raw_ops) and raw_ops[run_end][0] == engine:
            run_end += 1
        ff = compute_fusion_factor(engine, run_end - i)
        for j in range(i, run_end):
            _, latency, name = raw_ops[j]
            stages.append(Stage(stage_id, engine, latency * ff, name=name))
            stage_id += 1
        i = run_end

    if has_matmul:
        stages.append(Stage(stage_id, Engine.VECTOR,
                           _psum_drain_latency_us(elements), name="psum_drain"))
        stage_id += 1

    # DMA store (write channel)
    stages.append(Stage(stage_id, Engine.DMA_WRITE, _dma_latency_us(output_bytes), name="dma_store"))

    return stages, per_tile_sbuf


# =============================================================================
# ENGINE PROFILE BUILDER
# =============================================================================

def estimate_engine_profile(stages: List[Stage],
                            input_bytes: int = 0,
                            output_bytes: int = 0) -> EngineProfile:
    """Compute per-engine latency breakdown from a stage sequence."""
    profile = EngineProfile()

    for stage in stages:
        if stage.engine == Engine.TENSOR:
            profile.tensor_us += stage.latency_us
        elif stage.engine == Engine.VECTOR:
            if stage.name == 'psum_drain':
                profile.psum_copy_us += stage.latency_us
            else:
                profile.vector_us += stage.latency_us
        elif stage.engine == Engine.SCALAR:
            profile.scalar_us += stage.latency_us
        elif stage.engine in (Engine.DMA, Engine.DMA_READ):
            profile.dma_load_us += stage.latency_us
        elif stage.engine == Engine.DMA_WRITE:
            profile.dma_store_us += stage.latency_us

    return profile


# =============================================================================
# OVERLAPPING EXPLORATION
# =============================================================================

def explore_overlap(stages: List[Stage],
                    n_tiles: int,
                    per_tile_sbuf: int,
                    sbuf_capacity: int = SRAM_USABLE,
                    max_barriers: int = 3,
                    verbose: bool = False,
                    pruning_margin: float = 1.10,
                    target_depth: Optional[int] = None) -> OverlapResult:
    """Explore structural configurations for one fusion group.

    Enumerates structural configs (barrier placements) and evaluates each
    with the OoO tile scheduler.

    Args:
        stages: Stage sequence for the group
        n_tiles: Total tiles to process (N/tile_m)
        per_tile_sbuf: SBUF bytes per in-flight tile
        sbuf_capacity: Total SBUF capacity
        max_barriers: Maximum barriers to try
        verbose: Print exploration details

    Returns:
        OverlapResult with best configuration
    """
    n_stages = len(stages)
    configs = enumerate_structural_configs(n_stages, max_barriers)

    best_makespan = float('inf')
    best_config = []
    best_d_eff = 1
    all_results = []

    # Analytical pruning pass
    analytical_results = []
    for config in configs:
        ana_ms, ana_d = _analytical_makespan(
            stages, n_tiles, per_tile_sbuf, sbuf_capacity, config)
        analytical_results.append((ana_ms, config, ana_d))

    # Sort by analytical estimate
    analytical_results.sort(key=lambda x: x[0])

    # Simulate the top candidates
    # Use pruning margin: simulate configs within margin of best analytical
    best_analytical = analytical_results[0][0] if analytical_results else float('inf')
    threshold = best_analytical * pruning_margin
    # Cap: at most 32 DES evaluations (analytical pruning handles the rest)
    max_des_evals = 32
    des_count = 0
    for ana_ms, config, ana_d in analytical_results:
        # Pruning: skip if analytical exceeds threshold (margin above best)
        if ana_ms > threshold and ana_ms >= best_makespan:
            continue
        # Also prune if we've done enough DES evals and current analytical
        # is worse than best simulated so far
        if des_count >= max_des_evals and best_makespan < float('inf') and ana_ms > best_makespan:
            continue

        # Run DES simulation (no timeline recording for speed)
        scheduler = OoOTileScheduler(
            stages, n_tiles,
            sbuf_capacity=sbuf_capacity,
            per_tile_sbuf=per_tile_sbuf,
            barrier_positions=config,
            target_depth=target_depth,
            record_timeline=False)
        result = scheduler.schedule()
        des_count += 1

        candidate = {
            'config': config,
            'analytical_makespan': ana_ms,
            'simulated_makespan': result.makespan,
            'd_eff': result.d_eff,
            'peak_sbuf': result.peak_sbuf,
            'per_engine_busy': dict(result.per_engine_busy),
        }
        all_results.append(candidate)

        if verbose:
            print(f"    [Overlap] barriers={config}, "
                  f"ana={ana_ms:.2f}us, sim={result.makespan:.2f}us, "
                  f"d_eff={result.d_eff}")

        if result.makespan < best_makespan:
            best_makespan = result.makespan
            best_config = config
            best_d_eff = result.d_eff

    profile = estimate_engine_profile(stages)

    # Compute effective II from the best config's scheduler records
    effective_ii = None
    if best_makespan < float('inf') and n_tiles > 1:
        # Re-run best config to get records for II computation
        best_scheduler = OoOTileScheduler(
            stages, n_tiles,
            sbuf_capacity=sbuf_capacity,
            per_tile_sbuf=per_tile_sbuf,
            barrier_positions=best_config,
            target_depth=target_depth)
        best_result = best_scheduler.schedule()
        # Compute II from tile start times (stage 0 starts)
        tile_starts = {}
        for rec in best_result.records:
            if rec.stage_id == 0:
                tile_starts[rec.tile_id] = rec.start
        if len(tile_starts) >= 2:
            sorted_starts = sorted(tile_starts.values())
            deltas = [sorted_starts[i+1] - sorted_starts[i] for i in range(len(sorted_starts)-1)]
            effective_ii = sum(deltas) / len(deltas) if deltas else None

    return OverlapResult(
        best_config=best_config,
        best_tile_size=0,  # Set by caller
        best_makespan=best_makespan,
        best_d_eff=best_d_eff,
        all_results=all_results,
        profile=profile,
        effective_ii_us=effective_ii,
    )


def explore_overlap_with_tiling(group, tile_sizes: List[int],
                                 n_total: int,
                                 sbuf_capacity: int = SRAM_USABLE,
                                 max_barriers: int = 3,
                                 dtype_str: str = 'bfloat16',
                                 verbose: bool = False) -> OverlapResult:
    """Full O+T exploration: joint tiling × structural config search.

    For each tile size, builds the stage sequence, then explores
    all structural configs. Returns the globally best (tile_size, config).

    Args:
        group: STEP FusionGroup
        tile_sizes: List of tile sizes to try (in M dimension)
        n_total: Total rows to process
        sbuf_capacity: SBUF capacity
        max_barriers: Max barriers per config
        dtype_str: Data type
        verbose: Print details

    Returns:
        OverlapResult with best (tile_size, config, makespan, d_eff)
    """
    from ..analysis.dimensions import DimRole

    # Find free dim size for tile_n
    tile_n = TILE_N
    for dname, dinfo in group.dims.items():
        if dinfo.role == DimRole.SPATIAL:
            if dinfo.size > PMAX:
                tile_n = min(TILE_N, dinfo.size)
                break

    global_best = OverlapResult(
        best_config=[], best_tile_size=tile_sizes[0] if tile_sizes else PMAX,
        best_makespan=float('inf'), best_d_eff=1)
    all_results = []

    for tile_m in tile_sizes:
        n_tiles = math.ceil(n_total / tile_m)
        if n_tiles == 0:
            continue

        stages, per_tile_sbuf, batch, _bcast, _snm = build_stages_from_group(
            group, tile_m, tile_n, dtype_str)
        effective_tiles = n_tiles * batch

        if verbose:
            print(f"  [O+T] tile_m={tile_m}, n_tiles={effective_tiles}, "
                  f"stages={len(stages)}, per_tile_sbuf={per_tile_sbuf//1024}KB")

        result = explore_overlap(
            stages, effective_tiles, per_tile_sbuf, sbuf_capacity,
            max_barriers, verbose)

        for r in result.all_results:
            r['tile_m'] = tile_m
            r['tile_n'] = tile_n
            all_results.append(r)

        if result.best_makespan < global_best.best_makespan:
            global_best.best_config = result.best_config
            global_best.best_tile_size = tile_m
            global_best.best_makespan = result.best_makespan
            global_best.best_d_eff = result.best_d_eff
            global_best.profile = result.profile

    global_best.all_results = all_results
    return global_best


# =============================================================================
# KERNEL-LEVEL CROSS-GROUP SBUF ACCOUNTING
# =============================================================================

@dataclass
class KernelOverlapResult:
    """Result of kernel-level overlapping exploration across all groups."""
    group_results: List[OverlapResult]            # Per-group overlap results
    total_static_sbuf: int                        # Total broadcast SBUF across all groups
    available_sbuf: int                           # SBUF available for tile pipelining
    isolated_group_results: List[OverlapResult]   # Per-group results with isolated (full) SBUF


def explore_overlap_kernel(
    group_infos: List[Dict],
    sbuf_capacity: int = SRAM_USABLE,
    max_barriers: int = 3,
    verbose: bool = False,
    target_depth: Optional[int] = None,
    explore_engines: bool = False,
) -> KernelOverlapResult:
    """Explore overlapping configurations with cross-group SBUF accounting.

    NCC allocates SBUF across ALL groups in a kernel simultaneously. Each
    group's broadcast inputs (weights, biases) occupy SBUF for the group's
    lifetime. The remaining SBUF is available for tile pipelining.

    Args:
        group_infos: List of dicts, each with:
            'stages': List[Stage]
            'per_tile_sbuf': int
            'n_tiles': int
            'broadcast_sbuf': int  — static SBUF footprint (broadcast inputs)
        sbuf_capacity: Total SBUF capacity (default: 24MB)
        max_barriers: Maximum barriers to try per group
        verbose: Print details

    Returns:
        KernelOverlapResult with per-group results under shared SBUF budget
    """
    # 1. Compute total static SBUF across all groups
    total_static_sbuf = sum(info['broadcast_sbuf'] for info in group_infos)
    available_sbuf = max(sbuf_capacity - total_static_sbuf, 0)

    if verbose:
        print(f"  [Kernel SBUF] total_static={total_static_sbuf // 1024}KB, "
              f"available={available_sbuf // 1024}KB "
              f"(of {sbuf_capacity // 1024}KB)")

    # 2. Explore each group with the reduced SBUF budget
    shared_results = []
    isolated_results = []

    for i, info in enumerate(group_infos):
        stages = info['stages']
        n_tiles = info['n_tiles']
        per_tile_sbuf = info['per_tile_sbuf']
        bcast = info.get('broadcast_sbuf', 0)

        # Engine alternatives: try all valid engine mappings and pick the best
        best_shared = None
        best_engine_mapping = None
        if explore_engines:
            stage_alts = enumerate_engine_alternatives(stages)
        else:
            stage_alts = [stages]

        for alt_stages in stage_alts:
            result = explore_overlap(
                alt_stages, n_tiles, per_tile_sbuf,
                sbuf_capacity=available_sbuf,
                max_barriers=max_barriers,
                verbose=verbose and (alt_stages is stages),
                target_depth=target_depth,
            )
            if best_shared is None or result.best_makespan < best_shared.best_makespan:
                best_shared = result
                if alt_stages is not stages:
                    # Track engine mapping that differs from default
                    mapping = {}
                    for si, (orig, alt) in enumerate(zip(stages, alt_stages)):
                        if orig.engine != alt.engine:
                            mapping[si] = alt.engine
                    best_engine_mapping = mapping if mapping else None

        if best_engine_mapping and best_shared:
            best_shared.engine_mapping = best_engine_mapping

        shared_results.append(best_shared)

        # Isolated: each group gets full SBUF (for comparison)
        isolated_result = explore_overlap(
            stages, n_tiles, per_tile_sbuf,
            sbuf_capacity=sbuf_capacity,
            max_barriers=max_barriers,
            verbose=False,
            target_depth=target_depth,
        )
        isolated_results.append(isolated_result)

        if verbose:
            d_shared = best_shared.best_d_eff
            d_isolated = isolated_result.best_d_eff
            cfg_shared = best_shared.best_config
            cfg_isolated = isolated_result.best_config
            eng_info = f", engine_alts={len(stage_alts)}" if len(stage_alts) > 1 else ""
            print(f"    Group {i}: broadcast={bcast // 1024}KB, "
                  f"shared(d={d_shared}, cfg={cfg_shared}), "
                  f"isolated(d={d_isolated}, cfg={cfg_isolated}){eng_info}")

    return KernelOverlapResult(
        group_results=shared_results,
        total_static_sbuf=total_static_sbuf,
        available_sbuf=available_sbuf,
        isolated_group_results=isolated_results,
    )


# =============================================================================
# ROOFLINE LOWER BOUND
# =============================================================================

def enumerate_engine_alternatives(stages: List[Stage],
                                   group=None) -> List[List[Stage]]:
    """Enumerate valid engine alternative combinations for a stage list.

    For each stage with an ENGINE_ALTERNATIVES entry, try both default and
    alternative engine. Returns list of stage lists.

    Strategy: instead of 2^k full enumeration, use a smarter approach:
    1. Always include the default (all original engines)
    2. Try flipping each alternative individually (k single-flip variants)
    3. Try flipping all alternatives at once
    This gives k+2 combinations instead of 2^k, keeping search tractable
    while covering the most impactful configurations.
    """
    # Find stages with applicable alternatives
    alt_stage_indices = []
    alt_specs = []
    for i, stage in enumerate(stages):
        if stage.name in ('dma_load', 'dma_store', 'psum_drain'):
            continue
        # Check if any ENGINE_ALTERNATIVE applies to this stage's engine
        for alt_key, alt_spec in ENGINE_ALTERNATIVES.items():
            # Match by engine type — stage uses default engine
            if stage.engine == alt_spec['default_engine']:
                alt_stage_indices.append(i)
                alt_specs.append((alt_key, alt_spec))
                break  # One alt per stage

    if not alt_stage_indices:
        return [stages]

    # Deduplicate: group stages by (engine, alt_engine) pair — flipping
    # multiple stages with the same engine swap is one logical choice.
    # Only keep unique (default_engine, alt_engine) pairs for enumeration,
    # but apply to all matching stages.
    seen_pairs = {}  # (default_engine, alt_engine) -> list of (index, alt_key, alt_spec)
    for j, (idx, (alt_key, alt_spec)) in enumerate(zip(alt_stage_indices, alt_specs)):
        pair = (alt_spec['default_engine'], alt_spec['alt_engine'])
        seen_pairs.setdefault(pair, []).append((idx, alt_key, alt_spec))

    unique_groups = list(seen_pairs.values())

    # Strategy: default + one-flip-per-group + all-flipped
    # Max combos = len(unique_groups) + 2
    results = [stages]  # Default (no changes)

    # Single-group flips: flip all stages in one group at a time
    for group_entries in unique_groups:
        new_stages = list(stages)
        for idx, alt_key, alt_spec in group_entries:
            orig = stages[idx]
            new_stages[idx] = Stage(
                stage_id=orig.stage_id,
                engine=alt_spec['alt_engine'],
                latency_us=orig.latency_us,
                sbuf_bytes=orig.sbuf_bytes,
                name=orig.name,
            )
        results.append(new_stages)

    # All-flipped: flip every applicable stage
    if len(unique_groups) > 1:
        new_stages = list(stages)
        for group_entries in unique_groups:
            for idx, alt_key, alt_spec in group_entries:
                orig = stages[idx]
                new_stages[idx] = Stage(
                    stage_id=orig.stage_id,
                    engine=alt_spec['alt_engine'],
                    latency_us=orig.latency_us,
                    sbuf_bytes=orig.sbuf_bytes,
                    name=orig.name,
                )
        results.append(new_stages)

    return results


def compute_per_tile_sbuf(stages: List[Stage], tile_m: int, tile_n: int,
                           dtype_bytes: int = 2) -> int:
    """Compute per-tile SBUF footprint from stages.

    Accounts for input buffers, score buffers (attention), intermediate
    buffers, and weight preloads.
    """
    # Sum of all stage SBUF contributions
    total = sum(s.sbuf_bytes for s in stages)
    if total > 0:
        return total
    # Fallback: estimate from tile dimensions
    return tile_m * tile_n * dtype_bytes * 2  # input + output buffers


def roofline_lower_bound(compute_flops: float, memory_bytes: float,
                         peak_flops: float = 78.6e12,
                         peak_bw: float = 410e9) -> float:
    """Compute roofline lower bound on execution time.

    Args:
        compute_flops: Total floating point operations
        memory_bytes: Total memory traffic (bytes)
        peak_flops: Peak compute throughput (FLOPS) — single core
        peak_bw: Peak memory bandwidth (bytes/s) — single core

    Returns:
        Lower bound time in microseconds
    """
    t_compute = compute_flops / peak_flops * 1e6
    t_memory = memory_bytes / peak_bw * 1e6
    return max(t_compute, t_memory)
