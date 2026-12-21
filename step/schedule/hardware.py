"""
Hardware constants for Trainium2.
"""

# =============================================================================
# COMPUTE TILE SIZES (fixed by microarchitecture, NOT optimizable)
# =============================================================================
# These are the HW-fixed tile sizes for a single TensorE/VectorE instruction.
# nc_matmul computes 128x128x512 per instruction. NKI APIs (nl.load, nc_matmul)
# handle compute-level tiling themselves when given larger memory tiles.
PMAX = 128           # Maximum partition dimension (HW fixed)
TILE_M = 128         # M-dimension compute tile (HW fixed)
TILE_K = 128         # K-dimension compute tile for matmul (HW fixed)
TILE_N = 512         # N-dimension compute tile / free dimension (HW fixed)

# =============================================================================
# MEMORY TILE SIZES (loop iteration granularity, THIS is what we optimize)
# =============================================================================
# Memory tiles define how much data is loaded/stored per outer loop iteration.
# Larger memory tiles = better DMA amortization but more SBUF pressure.
# The emitter generates loops at memory tile granularity; NKI handles compute
# tiling itself (e.g., nc_matmul auto-tiles to 128x128x512).
MEM_TILE_MIN = 128    # Minimum memory tile (= compute tile, no inner loop)
MEM_TILE_MAX = 8192   # Maximum memory tile (limited by SBUF capacity)
BLOCK_M = 512         # Default memory tile for M dimension
BLOCK_N = 512         # Default memory tile for N dimension
BLOCK_K = 65536       # Large ceiling; emitter uses min(BLOCK_K, K)

# Accumulator constraints
MAX_ACC_TILES = 32   # Max accumulated tiles (32 * 128 * 512 * 4 = 8 MB)

# SBUF budget used for feasibility checks (equal to SBUF_CAPACITY).
SBUF_BUDGET = 28 * 1024 * 1024  # 28 MB

# Streaming
MAX_STREAM_TILE = 2048  # PMAX * 16

# Dtype bytes
DTYPE_BYTES = {
    'float16': 2, 'bfloat16': 2, 'float32': 4,
    'int32': 4, 'int64': 8, 'float64': 8,
}

def dtype_bytes(dtype: str) -> int:
    return DTYPE_BYTES.get(dtype, 2)


# =============================================================================
# ENGINE THROUGHPUT CONSTANTS
# =============================================================================
# Effective (not peak) engine throughputs.

# --- TensorE (Matrix Engine) ---
TENSOR_INSTRUCTION_LATENCY_NS = 200.0   # Per I128×K128×J512 instruction
TENSOR_TILE_M = 128                      # Matmul partition dim
TENSOR_TILE_K = 128                      # Matmul contraction dim
TENSOR_TILE_N = 512                      # Matmul free dim
TENSOR_EFFICIENCY = 0.9                  # Utilization factor
# Peak: 157.2 TFLOPS (2 cores), 78.6 TFLOPS (1 core)
# Per core: 2.4 GHz × 128 × 128 × 2 MACs

# --- VectorE (SIMD Engine) ---
VECTOR_FREQ_GHZ = 0.96
VECTOR_WIDTH = 512                       # Elements per cycle (bf16/fp16)
# Effective throughputs (elements per microsecond):
VECTOR_ELEMENTWISE_THROUGHPUT = 491_520  # 512 el/cycle × 0.96 GHz × 1000
VECTOR_REDUCTION_THROUGHPUT = 53_000     # tensor_scalar_reduce
VECTOR_RECIPROCAL_THROUGHPUT = 6_400     # Effective reciprocal throughput
VECTOR_COPY_THROUGHPUT = 122_880         # PSUM→SBUF: 128 el/cycle × 0.96 GHz
VECTOR_EFFICIENCY = 0.8

# --- ScalarE (Transcendental Engine) ---
SCALAR_FREQ_GHZ = 1.2
SCALAR_WIDTH = 128                       # Elements per cycle
# Effective throughputs (elements per microsecond):
SCALAR_FMA_THROUGHPUT = 122_880          # activation_reduce; per-call overhead is modeled separately
SCALAR_DIVISION_THROUGHPUT = 107_760     # 89800 × 1.2
SCALAR_EFFICIENCY = 0.7

# --- DMA Engine ---
HBM_BANDWIDTH_GBPS = 820.0              # Total for logical core (2 physical)
DMA_BW_PER_CORE_GBPS = 410.0            # Per physical core
DMA_SETUP_US = 0.3                       # Per-command setup overhead
DMA_SETUP_AFFINE_US = 0.15              # Reduced setup for batched loads in affine_range (amortized by the compiler)
DMA_BW_EFFICIENCY = 0.85                 # Bandwidth utilization factor
DMA_TRANSPOSE_EFFICIENCY = 0.9           # Additional penalty for transpose DMA

# Derived: DMA bytes per microsecond
# The kernel is modeled with the full logical-core HBM bandwidth.
DMA_BYTES_PER_US = HBM_BANDWIDTH_GBPS * 1e3  # 820,000 bytes/us = 820 GB/s

# --- On-chip Memory (per NeuronCore = per physical core) ---
SBUF_CAPACITY = 28 * 1024 * 1024        # SBUF per core
SRAM_USABLE = 24 * 1024 * 1024          # SBUF available to the kernel (excludes compiler-reserved space)
PSUM_CAPACITY = 2 * 1024 * 1024          # 2 MB PSUM (8 banks × 128 × 512 × 4B)
PSUM_BANKS = 8

# --- Overhead Parameters ---
ENGINE_DISPATCH_OVERHEAD_US = 0.15       # Per ISA instruction dispatch+setup
TILE_SWITCH_OVERHEAD_US = 0.1            # Overhead between memory tiles
PSUM_COPY_LAUNCH_US = 0.08              # PSUM→SBUF launch overhead
PIPELINE_BUBBLE_FACTOR = 0.03           # ~3% pipeline bubble
SPILL_ROUNDTRIP_FACTOR = 2.0           # SBUF spill: 1 evict DMA + 1 reload DMA = 2× tile DMA
SYNCHRONIZATION_OVERHEAD_US = 0.05     # Inter-stage barrier/synchronization cost
KERNEL_LAUNCH_OVERHEAD_US = 10.0       # Fixed per-kernel invocation overhead

# --- Pipeline Depth / Overlapping Constants ---
MAX_PIPELINE_DEPTH = 60               # Practical upper bound on pipeline depth
HBM_BARRIER_STORE_US = 0.5            # Per-barrier HBM store overhead (us)
HBM_BARRIER_LOAD_US = 0.5             # Per-barrier HBM load overhead (us)
STAGE_TRANSITION_OVERHEAD_US = 0.1    # Per-phase transition cost (us)

# --- Prologue Pipeline Penalty ---
# Per-K-step cost of vector prologue ops (scale, add) inside a matmul's K
# loop, which stall DMA/TensorE pipelining.
PROLOGUE_PIPELINE_PENALTY_US = 0.3     # Per-K-step penalty for pre-matmul ops

# --- ISA Fusion ---
# ISA fusion is derived from the op sequence (nki_ops.py:
# ENGINE_FUSION_CHAIN_LENGTH and compute_fusion_factor()). The chain length is an
# ISA property (VectorE: pairwise, ScalarE: triple).

# --- Operation-to-engine tables ---
from ..codegen.nki_ops import (  # noqa: E402
    Engine, ENGINE_ASSIGNMENT, ENGINE_ALTERNATIVES, OP_LATENCY_MODEL, OP_THROUGHPUT_OVERRIDE,
    compute_fusion_factor, engine_alt_cost_ratio,
)

# --- Search constraints and selection rules for the NKI emitter ---
EXPLORE_OVERLAP = True              # barrier and pipeline-depth exploration (O)
TILES_FROM_CANDIDATE = False        # schedule tiles taken from the searched (tile_m, tile_n)
COUNT_STREAMING_ITERATIONS = False  # per-tile compute repeated for every streaming tile
SEQUENTIAL_INNERMOST = False        # contraction/reduction loops must be innermost
REMAPPABLE_ENGINES = frozenset({Engine.VECTOR, Engine.SCALAR})
GRID_STEP_US = 0.0                  # fixed cost per loop iteration of the generated kernel
PIPELINE_GRID_STEPS = False         # the generated kernel pipelines every grid step, not M tiles
PERM_SWITCH_PENALTY = 1.02          # non-default loop orders without large DMA savings
PRELOAD_PRESSURE_PENALTY = 0.05     # matmul operand preload above 80% of SBUF
SEARCH_METHOD = 'deterministic'     # default schedule search (see schedule_explorer)
ACCUMULATE_PER_STEP = False         # matmul partial sums pass through the vector unit every K step
tile_legal = None                   # optional (group, tile_config, lowering) -> bool
block_placements = None             # optional (group, dim_order, specs, lowering) -> placements
body_cost = None                    # optional (group, tile_m, tile_n, tiles, lowering, order) -> dict per M tile
tile_variants = None                # optional (group, tile_config) -> [(tile_config, lowering)]


# =============================================================================
# ACTIVE TABLE
# =============================================================================
# The cost model and the schedule search read hardware constants through active(),
# which returns this module unless another table is selected with use().

import sys as _sys  # noqa: E402
from contextlib import contextmanager as _contextmanager  # noqa: E402

_active = _sys.modules[__name__]


def active():
    """Return the performance-and-constraints table in use."""
    return _active


@_contextmanager
def use(table):
    """Select ``table`` (a module with the names defined here) for the enclosed block."""
    global _active
    previous, _active = _active, table
    try:
        yield table
    finally:
        _active = previous
