"""
Hardware constants for Google TPU v6e (one TensorCore).

Same names as ``hardware.py`` so that the cost model and the schedule search read either
table through ``hardware.active()``. The engines of the shared model map to the TPU
TensorCore as: TENSOR = MXU, VECTOR = VPU, SCALAR = EUP (transcendental unit),
DMA_READ / DMA_WRITE = HBM <-> VMEM copies issued by the Pallas pipeline. The on-chip
buffer is VMEM.
"""


import math

from ..codegen.nki_ops import Engine, LatencyModel
from ..ir.graph import OpType

# =============================================================================
# TILE SIZES
# =============================================================================
PMAX = 128            # lane width: block minor dimensions are multiples of 128
TILE_M = 128
TILE_K = 128
TILE_N = 128
MEM_TILE_MIN = 128
MEM_TILE_MAX = 4096
BLOCK_M = 512
BLOCK_N = 512
BLOCK_K = 65536
MAX_ACC_TILES = 32

# =============================================================================
# ON-CHIP MEMORY
# =============================================================================
VMEM_CAPACITY = 128 * 1024 * 1024
VMEM_LIMIT_BYTES = 100 * 1024 * 1024    # scoped VMEM limit passed to Mosaic
SBUF_CAPACITY = VMEM_LIMIT_BYTES
SRAM_USABLE = VMEM_LIMIT_BYTES
SBUF_BUDGET = VMEM_LIMIT_BYTES
PSUM_CAPACITY = 0
PSUM_BANKS = 0

DTYPE_BYTES = {
    'float16': 2, 'bfloat16': 2, 'float32': 4,
    'int32': 4, 'int64': 8, 'float64': 8,
}


def dtype_bytes(dtype: str) -> int:
    return DTYPE_BYTES.get(dtype, 2)


# =============================================================================
# ENGINE THROUGHPUT CONSTANTS (effective, not peak)
# =============================================================================

# --- MXU (256 x 256 systolic arrays, bf16 inputs, f32 accumulation) ---
# One instruction is TENSOR_TILE_M x TENSOR_TILE_K x TENSOR_TILE_N; K and N are padded
# to the array width. 680 TFLOPS effective (918 TFLOPS peak).
TENSOR_TILE_M = 8
TENSOR_TILE_K = 256
TENSOR_TILE_N = 256
TENSOR_INSTRUCTION_LATENCY_NS = 2 * 8 * 256 * 256 / 680e12 * 1e9
TENSOR_EFFICIENCY = 1.0
TENSOR_WEIGHT_LOAD_ROWS = 256     # loading a weight tile takes as long as streaming 256 rows

# --- VPU (elements per microsecond, f32) ---
VECTOR_ELEMENTWISE_THROUGHPUT = 1_600_000
VECTOR_REDUCTION_THROUGHPUT = 800_000     # lane reductions go through the cross-lane unit
VECTOR_COPY_THROUGHPUT = 1_600_000        # accumulator cast and store
VECTOR_EFFICIENCY = 1.0

# --- EUP (transcendentals and reciprocals, elements per microsecond) ---
SCALAR_FMA_THROUGHPUT = 1_900_000
SCALAR_DIVISION_THROUGHPUT = 1_900_000
SCALAR_EFFICIENCY = 1.0

# --- HBM <-> VMEM ---
HBM_BANDWIDTH_GBPS = 1640.0
DMA_BYTES_PER_US = HBM_BANDWIDTH_GBPS * 1e3
DMA_BW_EFFICIENCY = 0.87
DMA_SETUP_US = 0.0
DMA_TRANSPOSE_EFFICIENCY = 1.0

# --- Overheads ---
PSUM_COPY_LAUNCH_US = 0.0
GRID_STEP_US = 0.35                  # per grid step of a Pallas pipeline
PIPELINE_GRID_STEPS = True
KERNEL_LAUNCH_OVERHEAD_US = 5.0

# =============================================================================
# OPERATION-TO-ENGINE TABLES
# =============================================================================
# TRANSPOSE has no entry: a transposed matmul operand is fed to the MXU directly.
ENGINE_ASSIGNMENT = {
    OpType.MATMUL:     Engine.TENSOR,
    OpType.DOT:        Engine.TENSOR,

    OpType.ADD:        Engine.VECTOR,
    OpType.SUB:        Engine.VECTOR,
    OpType.MUL:        Engine.VECTOR,
    OpType.MAX:        Engine.VECTOR,
    OpType.MIN:        Engine.VECTOR,
    OpType.NEG:        Engine.VECTOR,
    OpType.RELU:       Engine.VECTOR,
    OpType.WHERE:      Engine.VECTOR,

    OpType.SUM:        Engine.VECTOR,
    OpType.MEAN:       Engine.VECTOR,
    OpType.MAX_REDUCE: Engine.VECTOR,
    OpType.MIN_REDUCE: Engine.VECTOR,

    OpType.DIV:        Engine.SCALAR,
    OpType.EXP:        Engine.SCALAR,
    OpType.LOG:        Engine.SCALAR,
    OpType.SQRT:       Engine.SCALAR,
    OpType.RSQRT:      Engine.SCALAR,
    OpType.SIGMOID:    Engine.SCALAR,
    OpType.TANH:       Engine.SCALAR,
    OpType.GELU:       Engine.SCALAR,
    OpType.SOFTMAX:    Engine.SCALAR,
}

OP_LATENCY_MODEL = {
    OpType.MATMUL: LatencyModel.MATMUL,
    OpType.DOT:    LatencyModel.MATMUL,
}

OP_THROUGHPUT_OVERRIDE = {
    OpType.SUM:        'reduction',
    OpType.MEAN:       'reduction',
    OpType.MAX_REDUCE: 'reduction',
    OpType.MIN_REDUCE: 'reduction',
    OpType.DIV:        'division',
}

# Mosaic chooses the unit of every vector operation, so there are no alternatives to map.
ENGINE_ALTERNATIVES = {}


def compute_fusion_factor(engine: Engine, n_ops: int) -> float:
    """Each vector operation issues separately on the VPU/EUP."""
    return 1.0


def engine_alt_cost_ratio(alt_key: str, free_dim: int) -> float:
    return 1.0


# =============================================================================
# SEARCH CONSTRAINTS AND SELECTION RULES FOR THE PALLAS EMITTER
# =============================================================================
EXPLORE_OVERLAP = False             # Mosaic double-buffers every block; depth is fixed
TILES_FROM_CANDIDATE = True
COUNT_STREAMING_ITERATIONS = True
SEQUENTIAL_INNERMOST = True         # the accumulator lives across the innermost grid axis
REMAPPABLE_ENGINES = frozenset()
PERM_SWITCH_PENALTY = 1.0
PRELOAD_PRESSURE_PENALTY = 0.0
SEARCH_METHOD = 'exhaustive'        # block shapes must divide the arrays: few legal tiles
ACCUMULATE_PER_STEP = True          # partial sums are added into VMEM scratch every K step


def tile_variants(group, tile_config):
    """Tile configurations and lowerings the search scores for one (tile_m, tile_n) candidate.

    The contraction block is chosen independently of the N block. An attention group
    chooses the query and key sub-blocks of its kernel body, for repeated K/V heads
    whether they are read in place or copied, and for a causal mask whether scores above
    the diagonal are skipped (``attention.lowerings``).
    """
    from ..analysis.dimensions import DimRole
    from ..codegen.pallas import attention
    spec = attention.match(group)
    if spec is not None:
        return [(tile_config, low) for low in attention.lowerings(group, spec, tile_config)]
    variants = [(tile_config, {})]
    for name, d in group.dims.items():
        if d.role != DimRole.CONTRACTION or name not in tile_config:
            continue
        tile = PMAX
        while tile <= d.size:
            if d.size % tile == 0 and tile != tile_config[name]:
                variants.append((dict(tile_config, **{name: tile}), {}))
            tile *= 2
        if d.size not in (v[name] for v, _ in variants):
            variants.append((dict(tile_config, **{name: d.size}), {}))
    return variants


def tile_legal(group, tile_config, lowering=None) -> bool:
    """Whether the Pallas emitter can realize ``tile_config`` for ``group`` within VMEM."""
    from ..codegen.pallas.emitter import vmem_bytes
    for name, tile in tile_config.items():
        size = group.dims[name].size
        if tile < size and (size % tile != 0 or tile % PMAX != 0):
            return False
    footprint, limit = vmem_bytes(group, tile_config, lowering)
    return footprint is not None and footprint <= limit


def body_cost(group, tile_m, tile_n, tiles=None, lowering=None, order=None):
    """Per M tile of the stage model: elements each compute node processes, bytes stored.

    The Pallas kernel body runs once per grid step, so element-wise and reduction work is
    repeated for every block of the dimensions inside the M loop, not only once per M tile.
    Every output block is written once. Returns a dict with ``work`` (node id -> elements),
    ``store_bytes``, ``accumulators`` (VMEM accumulators updated every contraction step)
    and optionally ``compute_fraction`` (share of the grid steps that compute),
    ``copy_bytes`` (HBM copies made outside the kernel), ``sub_blocks`` (independent
    units of work the body of one grid step is split into) and ``matmul_rows`` (rows of
    the left operand streamed through each matmul weight tile).
    """
    from ..analysis.dimensions import DimRole
    from ..codegen.pallas import attention
    from ..codegen.pallas.emitter import body_elements
    from ..explore.schedule_explorer import _candidate_tile_config
    if tiles is None:
        tiles = _candidate_tile_config(group.dims, tile_m, tile_n)
    n_tiles = 1
    first_spatial = True
    for d in group.dims.values():
        if d.role == DimRole.BATCH:
            n_tiles *= d.size
        elif d.role == DimRole.SPATIAL and first_spatial:
            n_tiles *= -(-d.size // min(tile_m, d.size))
            first_spatial = False
    store_bytes = sum(dtype_bytes(o.dtype) * math.prod(o.shape) for o in group.external_outputs)
    spec = attention.match(group)
    if spec is not None:
        cost = attention.body_cost(group, spec, tiles, lowering or {})
        cost['store_bytes'] = store_bytes / n_tiles
        cost['copy_bytes'] = cost.get('copy_bytes', 0) / n_tiles
        return cost
    work = body_elements(group, tiles, order)
    if work is None:
        return None
    n_matmuls = sum(1 for n in group.nodes if n.op_type == OpType.MATMUL)
    return {'work': {nid: elements / n_tiles for nid, elements in work.items()},
            'store_bytes': store_bytes / n_tiles, 'accumulators': n_matmuls}


def block_placements(group, dim_order, operand_specs, lowering=None):
    """The one operand placement a Pallas grid realizes.

    A block is copied again whenever its block index changes between consecutive grid
    steps, so an operand is reloaded once per iteration of every loop down to the
    innermost loop it is tiled along. The dimensions each input is tiled along and its
    block size are those of the emitted kernel's block specifications for ``lowering``.
    """
    from ..codegen.pallas.emitter import input_blocks
    from .types import OperandPlacement
    config = {ds.name: ds.tile_size for ds in dim_order}
    blocks = input_blocks(group, config, [ds.name for ds in dim_order], lowering)
    if blocks is not None:
        operand_specs = [{'producer_id': node.id, 'consumer_id': -1, 'dims': dims,
                          'block_bytes': nbytes} for node, dims, nbytes in blocks]
    placements = []
    for op in operand_specs:
        level = 0
        for ds in dim_order:
            if ds.name in op.get('dims', set()) and ds.num_iterations > 1:
                level = ds.nest_level + 1
        if callable(op.get('block_bytes_fn')):
            block_bytes = op['block_bytes_fn'](config)
        else:
            block_bytes = op.get('block_bytes', 0)
        placements.append(OperandPlacement(
            producer_id=op['producer_id'], consumer_id=op['consumer_id'],
            dims=op.get('dims', set()), block_bytes=block_bytes, hoist_level=level,
            is_fused=op.get('is_fused', False), axis_map=op.get('axis_map', {})))
    return [placements]
