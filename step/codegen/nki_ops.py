"""
NKI Operation Tables for STEP.

Declarative mapping from OpType to NKI code generation.
Operation-specific knowledge is kept in these tables.

Tables:
  COMPUTE_TABLE     — OpType → (num_inputs, compute_template)
  ACCUMULATOR_SPEC  — OpType → accumulator type (psum/sbuf) for sequential dims
  TILE_CONSTRAINTS  — OpType → (max_par, max_free) tile size limits from NKI ISA
  INPUT_COORD_SWAP  — set of OpType that load inputs from swapped coordinates
  MASK_PREDICATE    — mask_type → classify(ms,me,ks,ke,...) → 'full'|'partial'|'empty'
  MASK_EXPRESSION   — mask_type → NKI expression template for partial tiles
  CORRECTION_TABLE  — (stat_op, downstream_op) → correction semantics for online reductions

The emitter reads these tables; adding an op means adding entries here.
"""

from enum import Enum, auto
from ..ir.graph import OpType


# =============================================================================
# ENGINE ENUM
# =============================================================================
# The four fixed-function engines on a heterogeneous NPU (Trainium2).
# Used by the overlapping-aware cost model and tile scheduler.

class Engine(Enum):
    TENSOR = auto()   # TensorE: matrix multiply (nc_matmul)
    VECTOR = auto()   # VectorE: elementwise SIMD (add, mul, relu, sigmoid, ...)
    SCALAR = auto()   # ScalarE: transcendental + reduction (exp, rsqrt, sum, ...)
    DMA = auto()      # DMA engine: HBM ↔ SBUF transfers (used by ENGINE_ASSIGNMENT)
    DMA_READ = auto() # DMA read channel: HBM → SBUF (can overlap with DMA_WRITE)
    DMA_WRITE = auto()# DMA write channel: SBUF → HBM (can overlap with DMA_READ)


# =============================================================================
# UNIFIED COMPUTE TABLE
# =============================================================================
# Maps OpType → (num_inputs, compute_template)
# Template vars: {0}, {1} = input tiles/vars
#

COMPUTE_TABLE = {
    # --- Unary elementwise ---
    OpType.RELU:     (1, "nl.relu({0})"),
    OpType.SIGMOID:  (1, "nl.sigmoid({0})"),
    OpType.GELU:     (1, "nl.gelu({0})"),
    OpType.TANH:     (1, "nl.tanh({0})"),
    OpType.EXP:      (1, "nl.exp({0})"),
    OpType.LOG:      (1, "nl.log({0})"),
    OpType.SQRT:     (1, "nl.sqrt({0})"),
    OpType.RSQRT:    (1, "nl.rsqrt({0})"),
    OpType.NEG:      (1, "nl.negative({0})"),

    # --- Binary elementwise ---
    OpType.ADD:      (2, "{0} + {1}"),
    OpType.SUB:      (2, "{0} - {1}"),
    OpType.MUL:      (2, "{0} * {1}"),
    OpType.DIV:      (2, "{0} / {1}"),
    OpType.MAX:      (2, "nl.maximum({0}, {1})"),
    OpType.MIN:      (2, "nl.minimum({0}, {1})"),

    # --- Reductions (axis=1 for NKI's partition-dim convention) ---
    OpType.SUM:        (1, "nl.sum({0}, axis=1, keepdims=True)"),
    OpType.MEAN:       (1, "nl.mean({0}, axis=1, keepdims=True)"),
    OpType.MAX_REDUCE: (1, "nl.max({0}, axis=1, keepdims=True)"),
    OpType.MIN_REDUCE: (1, "nl.min({0}, axis=1, keepdims=True)"),

    # --- Contraction (matmul) ---
    OpType.MATMUL:   (2, "nisa.nc_matmul(nisa.nc_transpose({0}), {1})"),

    # --- Structural compute ---
    OpType.TRANSPOSE: (1, "nisa.nc_transpose({0})"),
}


# =============================================================================
# ACCUMULATOR SPEC
# =============================================================================
# Ops that need accumulator buffers for partial results across sequential iters.
# 'psum' → PSUM accumulator (contraction instruction format)
# 'sbuf' → SBUF accumulator (reduction instruction format)

ACCUMULATOR_SPEC = {
    OpType.MATMUL: {'type': 'psum', 'dtype': 'float32'},
    OpType.SUM: {'type': 'sbuf', 'dtype': 'float32'},
    OpType.MEAN: {'type': 'sbuf', 'dtype': 'float32'},
    OpType.MAX_REDUCE: {'type': 'sbuf', 'dtype': 'float32'},
    OpType.MIN_REDUCE: {'type': 'sbuf', 'dtype': 'float32'},
}


def derive_accumulator(nodes):
    """Derive group-level accumulator config from ACCUMULATOR_SPEC table.

    Picks heaviest: psum > sbuf > None.
    Used by the emitter to select the instruction format for a fusion group.
    """
    best = None
    for node in nodes:
        spec = ACCUMULATOR_SPEC.get(node.op_type)
        if spec is None:
            continue
        if best is None or spec['type'] == 'psum':
            best = spec
    return best


# =============================================================================
# TILE CONSTRAINTS (NKI ISA-driven)
# =============================================================================
# Max tile sizes per op. Default: (PMAX=128, TILE_N=512).
# nc_transpose requires BOTH dims ≤ PMAX because the output's partition dim
# equals the input's free dim: (P, F) → (F, P) where F must be ≤ 128.

TILE_CONSTRAINTS = {
    OpType.TRANSPOSE: (128, 128),  # nc_transpose: both dims ≤ PMAX
}


# =============================================================================
# INPUT COORDINATE SWAP
# =============================================================================
# Ops that load inputs from swapped coordinates.
# Transpose loads input[i_n, i_m] to produce output[i_m, i_n].
# This is a declarative property — the emitter handles it generically.

INPUT_COORD_SWAP = {OpType.TRANSPOSE}


# =============================================================================
# NKI EXPRESSION TABLES (unary/binary/reduction op templates)
# =============================================================================

UNARY_MAP = {
    OpType.RELU: "nl.relu({0})",
    OpType.SIGMOID: "nl.sigmoid({0})",
    OpType.GELU: "nl.gelu({0})",
    OpType.TANH: "nl.tanh({0})",
    OpType.EXP: "nl.exp({0})",
    OpType.LOG: "nl.log({0})",
    OpType.SQRT: "nl.sqrt({0})",
    OpType.RSQRT: "nl.rsqrt({0})",
    OpType.NEG: "nl.negative({0})",
}

BINARY_OPS = {OpType.ADD, OpType.SUB, OpType.MUL, OpType.DIV, OpType.MAX, OpType.MIN}

BINARY_SYM = {
    OpType.ADD: '+',
    OpType.SUB: '-',
    OpType.MUL: '*',
    OpType.DIV: '/',
}

BINARY_FUNC = {
    OpType.MAX: "nl.maximum({0}, {1})",
    OpType.MIN: "nl.minimum({0}, {1})",
}

REDUCTION_FUNC = {
    OpType.SUM: "nl.sum",
    OpType.MEAN: "nl.mean",
    OpType.MAX_REDUCE: "nl.max",
    OpType.MIN_REDUCE: "nl.min",
}


# =============================================================================
# MASK PREDICATE TABLE
# =============================================================================
# Classifies (m_tile, k_tile) as 'full', 'partial', or 'empty' for each mask type.
# Pure boolean logic — no NKI code. Adding a new mask = adding one function here.

def _causal_classify(ms, me, ks, ke, M=None, N=None, **kw):
    """Causal (lower-triangular) mask: tile fully below, partially on, or above diagonal."""
    if ke <= ms:
        return 'full'      # K-tile entirely at or below diagonal
    if ks >= me:
        return 'empty'     # K-tile entirely above diagonal
    return 'partial'

def _sliding_window_classify(ms, me, ks, ke, window_size=0, **kw):
    """Sliding window mask: within window, partially in window, or outside."""
    if ke <= ms and ks >= ms - window_size:
        return 'full'
    if ks >= me or ke <= ms - window_size:
        return 'empty'
    return 'partial'

def _band_classify(ms, me, ks, ke, bandwidth=0, **kw):
    """Band mask: |m - k| <= bandwidth."""
    # If the entire tile is within the band
    if abs(ms - ke + 1) <= bandwidth and abs(me - 1 - ks) <= bandwidth:
        return 'full'
    # If the entire tile is outside the band
    min_dist = min(abs(ms - ke + 1), abs(me - 1 - ks))
    if ms > ke - 1 + bandwidth or me - 1 < ks - bandwidth:
        return 'empty'
    return 'partial'

def _block_sparse_classify(ms, me, ks, ke, block_mask=None, block_size=1, **kw):
    """Block-sparse mask: check block_mask lookup table."""
    if block_mask is None:
        return 'full'
    mb = ms // block_size
    kb = ks // block_size
    if mb < len(block_mask) and kb < len(block_mask[0]):
        return 'full' if block_mask[mb][kb] else 'empty'
    return 'empty'

MASK_PREDICATE = {
    'causal': _causal_classify,
    'sliding_window': _sliding_window_classify,
    'band': _band_classify,
    'block_sparse': _block_sparse_classify,
}


# =============================================================================
# MASK EXPRESSION TABLE
# =============================================================================
# NKI expression templates for applying masks on partial tiles.
# Template vars: {tile_m}, {tile_n}, {m_start}, {n_start}, plus mask-specific params.

MASK_EXPRESSION = {
    'causal': ('nisa.affine_select(nl.arange(0, {tile_m})[:, None] + {m_start} '
               '>= nl.arange(0, {tile_n})[None, :] + {n_start}, '
               '{scores}, -9984.0)'),
    'sliding_window': [
        # Causal mask (m >= n)
        ('nisa.affine_select(nl.arange(0, {tile_m})[:, None] + {m_start} '
         '>= nl.arange(0, {tile_n})[None, :] + {n_start}, '
         '{scores}, -9984.0)'),
        # Sliding window (m - n < window_size)
        ('nisa.affine_select('
         '(nl.arange(0, {tile_m})[:, None] + {m_start} '
         '- nl.arange(0, {tile_n})[None, :] - {n_start}) < {window_size}, '
         '{scores}, -9984.0)'),
    ],
    'band': ('nisa.affine_select('
             'nl.abs(nl.arange(0, {tile_m})[:, None] + {m_start} '
             '- nl.arange(0, {tile_n})[None, :] - {n_start}) <= {bandwidth}, '
             '{scores}, -9984.0)'),
}


# =============================================================================
# CORRECTION TABLE (Online Reduction State Updates)
# =============================================================================
# When a running statistic (e.g., MAX_REDUCE) changes across streaming iterations,
# downstream values that depend on the old statistic need algebraic correction.
#
# Key: (stat_op, downstream_op)
# Value: dict with correction_expr (how to compute the correction factor)
#        and apply_to_consumers (whether to scale all downstream accumulators)
#
# These encode algebraic identities, not optimizations:
#   exp(x - old_max) = exp(x - new_max) * exp(old_max - new_max)

CORRECTION_TABLE = {
    # When MAX_REDUCE changes, downstream EXP values need rescaling
    (OpType.MAX_REDUCE, OpType.EXP): {
        'correction_expr': 'nl.exp({old_stat} - {new_stat})',
        'apply_to_consumers': True,
    },
}

# Online merge semantics for accumulators (extends ACCUMULATOR_SPEC conceptually).
# Specifies how partial results combine across streaming iterations.
ONLINE_MERGE = {
    OpType.SUM: 'np.add',
    OpType.MAX_REDUCE: 'np.maximum',
}


# =============================================================================
# ISA-LEVEL REDUCTION CHAIN TABLES
# =============================================================================
# These tables enable K-blocked ISA-fused emission for reduction groups.
# When the emitter detects a matching pattern, it emits nisa.* calls instead
# of high-level nl.* calls.

# Maps pre-reduction elementwise pattern → activation_reduce parameters.
# Pattern key describes the structural pattern (not op type).
# 'self_mul': both inputs to MUL are the same tensor → square.
ISA_ACTIVATION_REDUCE = {
    'self_mul': {'op': 'nl.square', 'reduce_op': 'nl.add'},
}

# Maps post-reduction scalar op sequence → nisa.activation parameters.
# Key: tuple of OpTypes in the scalar chain after reduction.
# inverts: True when the chain is mathematically equivalent to an inverse
#   (e.g., ADD+SQRT → RSQRT, so downstream DIV becomes MUL).
ISA_POST_REDUCTION = {
    (OpType.ADD, OpType.SQRT): {'isa_op': 'nl.rsqrt', 'inverts': True},
    (OpType.ADD, OpType.RSQRT): {'isa_op': 'nl.rsqrt', 'inverts': False},
}


# =============================================================================
# ACCUMULATOR BEHAVIOR (for scheduled emitter)
# =============================================================================
# How accumulators are initialized, accumulated into, and drained.
# Used by step/codegen/scheduled.py — the generic schedule-driven emitter.

ACCUMULATOR_BEHAVIOR = {
    'psum': {
        'buffer': 'nl.psum',
        'init': 'nl.zeros(({shape}), dtype={dtype}, buffer=nl.psum)',
        'drain': 'nl.copy({acc}, dtype=nl.float16)',
    },
    'sbuf': {
        'buffer': 'nl.sbuf',
        'init': 'nl.zeros(({shape}), dtype={dtype}, buffer=nl.sbuf)',
        'drain': '{acc}',  # Already in SBUF
    },
}


# =============================================================================
# LOAD TRANSFORM (for scheduled emitter)
# =============================================================================
# How operands are loaded depending on their role in the consumer op.
# matmul LHS from HBM needs dma_transpose, from SBUF needs nc_transpose.

LOAD_TRANSFORM = {
    'matmul_lhs_hbm': 'nisa.dma_transpose({buf}[{slice}])',
    'matmul_lhs_sbuf': 'nisa.nc_transpose({tile})',
}


# =============================================================================
# REDUCTION ACCUMULATION (for scheduled emitter)
# =============================================================================
# When tiling a reduction across sequential iterations, some ops need
# decomposition: MEAN must accumulate SUM then divide by total count in drain.
# Key: OpType
# Value: body_template (used during sequential loop), drain_expr (applied after)
# If an op is not here, its COMPUTE_TABLE template is used as-is for both.

REDUCTION_ACCUMULATE = {
    OpType.MEAN: {
        'body_template': 'nl.sum({0}, axis=1, keepdims=True)',
        'drain_expr': '{acc} * {scale}',  # scale = 1/total_count
    },
    # SUM, MAX_REDUCE, MIN_REDUCE: body template = COMPUTE_TABLE, no drain correction
}


# =============================================================================
# ACCESS PATTERN TABLE (for the schedule explorer)
# =============================================================================
# Maps OpType → per-operand axis→iterator-kind mappings.
# Used by the explorer to build AccessMaps without op-type branching.
#
# Format: {operand_index: {axis_offset_from_end: iterator_kind}}
#   - Negative axis offsets: count from end (-1 = last, -2 = second-to-last)
#   - Batch dims (axes before the specified ones) get 'batch' automatically
#   - Elementwise ops (not listed): all axes match by size (default behavior)
#
# 'params.axis' means the axis is specified by the op's params dict.

ACCESS_PATTERN = {
    OpType.MATMUL: {
        0: {-2: 'spatial_0', -1: 'contraction'},    # LHS[..., M, K]
        1: {-2: 'contraction', -1: 'spatial_1'},    # RHS[..., K, N]
    },
    OpType.SUM:        {0: {'reduce_axis': 'params.axis'}},
    OpType.MEAN:       {0: {'reduce_axis': 'params.axis'}},
    OpType.MAX_REDUCE: {0: {'reduce_axis': 'params.axis'}},
    OpType.MIN_REDUCE: {0: {'reduce_axis': 'params.axis'}},
    OpType.TRANSPOSE:  {0: {-2: 'spatial_1', -1: 'spatial_0'}},
    # Elementwise: all axes match by size (default — not listed)
}


# =============================================================================
# ENGINE ASSIGNMENT TABLE (for overlapping-aware cost model)
# =============================================================================
# Maps OpType → Engine that executes it on Trainium2.
#
# TensorE: matmul, transpose (nc_matmul, nc_transpose use tensor engine)
# VectorE: elementwise binary/unary with SIMD (add, mul, relu, sigmoid, gelu, tanh)
# ScalarE: transcendental functions + reductions (exp, log, sqrt, rsqrt, sum, mean, max/min_reduce)
# DMA: load/store (not mapped to OpType — handled separately by cost model)
#
# Some ops could use either VectorE or ScalarE; ENGINE_ALTERNATIVES lists them.

ENGINE_ASSIGNMENT = {
    # --- Contraction (TensorE) ---
    OpType.MATMUL:     Engine.TENSOR,
    OpType.DOT:        Engine.TENSOR,
    OpType.TRANSPOSE:  Engine.TENSOR,    # nc_transpose uses tensor engine

    # --- Elementwise binary (VectorE — 512-wide SIMD) ---
    OpType.ADD:        Engine.VECTOR,
    OpType.SUB:        Engine.VECTOR,
    OpType.MUL:        Engine.VECTOR,
    OpType.DIV:        Engine.VECTOR,
    OpType.MAX:        Engine.VECTOR,
    OpType.MIN:        Engine.VECTOR,

    # --- Elementwise unary: activation functions (VectorE) ---
    OpType.RELU:       Engine.VECTOR,
    OpType.SIGMOID:    Engine.VECTOR,
    OpType.GELU:       Engine.VECTOR,
    OpType.TANH:       Engine.VECTOR,

    # --- Elementwise unary: transcendental (ScalarE — 128-wide) ---
    OpType.NEG:        Engine.VECTOR,    # Simple negate is SIMD
    OpType.EXP:        Engine.SCALAR,
    OpType.LOG:        Engine.SCALAR,
    OpType.SQRT:       Engine.SCALAR,
    OpType.RSQRT:      Engine.SCALAR,

    # --- Reductions (VectorE — SIMD reduction via nl.mean/sum/max/min) ---
    OpType.SUM:        Engine.VECTOR,
    OpType.MEAN:       Engine.VECTOR,
    OpType.MAX_REDUCE: Engine.VECTOR,
    OpType.MIN_REDUCE: Engine.VECTOR,

    # --- Compound (decomposed before reaching engine cost model) ---
    OpType.SOFTMAX:    Engine.SCALAR,    # Dominated by exp + reduce

    # --- Sparsity ops (ScalarE for index computation) ---
    OpType.TOPK:       Engine.SCALAR,
    OpType.GATHER:     Engine.DMA,       # Index-gather is DMA-driven
    OpType.SCATTER:    Engine.DMA,       # Index-scatter is DMA-driven
    OpType.WHERE:      Engine.VECTOR,    # Conditional select is SIMD
}


# =============================================================================
# ISA FUSION PATTERNS (always-apply, not exploration variables)
# =============================================================================
# Maps op-sequence patterns to fused hardware instructions.
# These are ALWAYS applied when the pattern matches — they are strictly
# faster than the decomposed form. NOT exploration variables.
#
# Format: pattern_key → {
#   'ops': tuple of OpTypes in the chain,
#   'constraint': structural constraint ('chain', 'self_input', etc.),
#   'engine': Engine that executes the fused instruction,
#   'template': NKI code template with {0}=data, {bias}=shift, {reduce_buf}=output,
#   'replaces_n_ops': how many ops from the IR this replaces,
# }

ISA_FUSION_PATTERNS = {
    # SUB + EXP → activation(op=exp, bias=-shift)
    # Used in softmax: exp(scores - max) → activation(exp, data=scores, bias=-max)
    'sub_exp': {
        'ops': (OpType.SUB, OpType.EXP),
        'constraint': 'chain',
        'engine': Engine.SCALAR,
        'template': 'nisa.activation(op=nl.exp, data={0}, bias={bias})',
        'replaces_n_ops': 2,
    },
    # SUB + EXP + SUM → activation_reduce(op=exp, reduce_op=add, bias=-shift)
    # Full softmax core: exp(x-max) then sum. Single ISA instruction.
    'sub_exp_sum': {
        'ops': (OpType.SUB, OpType.EXP, OpType.SUM),
        'constraint': 'chain',
        'engine': Engine.SCALAR,
        'template': ('nisa.activation_reduce(op=nl.exp, data={0}, '
                     'reduce_op=nl.add, reduce_res={reduce_buf}, bias={bias})'),
        'replaces_n_ops': 3,
    },
    # SELF_MUL + SUM → activation_reduce(op=square, reduce_op=add)
    # RMSNorm: sum(x*x).
    'square_sum': {
        'ops': (OpType.MUL, OpType.SUM),
        'constraint': 'self_input',  # MUL inputs must be the same tensor
        'engine': Engine.SCALAR,
        'template': ('nisa.activation_reduce(op=nl.square, data={0}, '
                     'reduce_op=nl.add, reduce_res={reduce_buf})'),
        'replaces_n_ops': 2,
    },
    # ADD + RSQRT → activation(op=rsqrt, bias=eps)
    # RMSNorm: rsqrt(mean + eps). Fuses epsilon add into rsqrt.
    'add_rsqrt': {
        'ops': (OpType.ADD, OpType.RSQRT),
        'constraint': 'chain_scalar',  # ADD has a scalar constant input (eps)
        'engine': Engine.SCALAR,
        'template': 'nisa.activation(op=nl.rsqrt, data={0}, bias={bias})',
        'replaces_n_ops': 2,
    },
}


# =============================================================================
# ENGINE ALTERNATIVES (exploration variables, tile-size dependent)
# =============================================================================
# For specific op patterns, declares alternative engine implementations.
# The better choice depends on tile size.
#
# Format: alt_key → {
#   'op': OpType this applies to,
#   'condition': when this alternative is applicable,
#   'default_engine': Engine from ENGINE_ASSIGNMENT (the baseline),
#   'alt_engine': alternative Engine,
#   'alt_template': NKI code template for the alternative,
#   'crossover_free_dim': tile free-dim size where default and alt break even,
#   'benefit_at_small': speedup ratio at D=512,
#   'cost_at_large': slowdown ratio at D=4096,
# }

ENGINE_ALTERNATIVES = {
    'broadcast_mul': {
        'op': OpType.MUL,
        'condition': 'broadcast',  # one input has fewer elements (broadcast)
        'default_engine': Engine.VECTOR,
        'alt_engine': Engine.SCALAR,
        'alt_template': 'nisa.tensor_tensor(data1={0}, data2={1}, op=np.multiply)',
        'crossover_free_dim': 1536,  # ScalarE faster below, VectorE faster above
        'benefit_at_small': 1.10,
        'cost_at_large': 0.96,
    },
    'broadcast_sub': {
        'op': OpType.SUB,
        'condition': 'broadcast',
        'default_engine': Engine.VECTOR,
        'alt_engine': Engine.SCALAR,
        'alt_template': 'nisa.tensor_tensor(data1={0}, data2={1}, op=np.subtract)',
        'crossover_free_dim': 1024,
        'benefit_at_small': 1.52,
        'cost_at_large': 0.87,
    },
    'broadcast_div': {
        'op': OpType.DIV,
        'condition': 'broadcast',
        'default_engine': Engine.VECTOR,
        'alt_engine': Engine.SCALAR,
        'alt_template': 'nisa.tensor_tensor(data1={0}, data2={1}, op=np.divide)',
        'crossover_free_dim': 1536,
        'benefit_at_small': 1.10,
        'cost_at_large': 0.96,
    },
    # --- Reduction alternatives: VectorE ↔ ScalarE ---
    # Reductions (sum, max) can run on either VectorE (nl.sum/max, 512-wide)
    # or ScalarE (nisa.tensor_reduce, 128-wide). ScalarE is slower per element
    # but frees VectorE for other work when VectorE is the bottleneck.
    'reduce_sum': {
        'op': OpType.SUM,
        'condition': 'always',
        'default_engine': Engine.VECTOR,
        'alt_engine': Engine.SCALAR,
        'alt_template': 'nisa.tensor_reduce(data={0}, op=np.add, axis=1, keepdims=True)',
        'crossover_free_dim': 2048,
        'benefit_at_small': 0.85,   # ScalarE 15% slower per element at small D
        'cost_at_large': 0.70,      # ScalarE 30% slower at large D
    },
    'reduce_max': {
        'op': OpType.MAX_REDUCE,
        'condition': 'always',
        'default_engine': Engine.VECTOR,
        'alt_engine': Engine.SCALAR,
        'alt_template': 'nisa.tensor_reduce(data={0}, op=np.maximum, axis=1, keepdims=True)',
        'crossover_free_dim': 2048,
        'benefit_at_small': 0.85,
        'cost_at_large': 0.70,
    },
}


def engine_alt_cost_ratio(alt_key: str, free_dim: int) -> float:
    """Return cost ratio (alt/default) for an engine alternative at given tile size.

    < 1.0 means alternative is faster. > 1.0 means default is faster.
    Interpolates between the small-D and large-D ratios.
    """
    alt = ENGINE_ALTERNATIVES[alt_key]
    crossover = alt['crossover_free_dim']
    benefit = alt['benefit_at_small']   # speedup ratio at small D
    cost = alt['cost_at_large']         # ratio at large D

    if free_dim <= 512:
        return 1.0 / benefit  # alt is 'benefit' times faster
    elif free_dim >= 4096:
        return 1.0 / cost     # alt is 'cost' times slower
    else:
        # Linear interpolation in log space
        import math
        t = (free_dim - 512) / (4096 - 512)
        ratio_small = 1.0 / benefit
        ratio_large = 1.0 / cost
        return math.exp(math.log(ratio_small) * (1 - t) + math.log(ratio_large) * t)


# =============================================================================
# NKI ISA FUSION CHAIN LENGTH
# =============================================================================
# Maximum consecutive ops that neuronx-cc fuses into 1 ISA instruction, per engine.
# This is an ISA property of the hardware, NOT a calibration knob.
#
# - TensorE: Each nc_matmul is 1 instruction, no fusion (chain=1)
# - VectorE: Pairwise fusion — neuronx-cc merges adjacent VectorE ops into single
#   instructions: activation_reduce (ew+reduce), scalar_tensor_tensor
#   (broadcast+multiply). Two adjacent elementwise ops → 1 instruction.
# - ScalarE: Triple fusion — nisa.activation(op, scale, bias) fuses a
#   transcendental + scale + bias into 1 instruction. Up to 3 ops → 1.
# - DMA: Physical data movement, no ISA fusion (chain=1)

ENGINE_FUSION_CHAIN_LENGTH = {
    Engine.TENSOR: 1,
    Engine.VECTOR: 2,
    Engine.SCALAR: 3,
    Engine.DMA: 1,
    Engine.DMA_READ: 1,
    Engine.DMA_WRITE: 1,
}


def compute_fusion_factor(engine: Engine, n_ops: int) -> float:
    """Compute ISA fusion factor for n consecutive ops on the same engine.

    Returns the ratio of fused instructions to source ops.
    Derived from ENGINE_FUSION_CHAIN_LENGTH (ISA property), not calibrated.

    Examples:
        4 VectorE ops → ceil(4/2) = 2 instructions → factor = 0.5
        3 ScalarE ops → ceil(3/3) = 1 instruction  → factor = 0.33
        2 TensorE ops → ceil(2/1) = 2 instructions → factor = 1.0
    """
    import math
    chain_length = ENGINE_FUSION_CHAIN_LENGTH.get(engine, 1)
    if n_ops <= 1 or chain_length <= 1:
        return 1.0
    fused_instructions = math.ceil(n_ops / chain_length)
    return fused_instructions / n_ops


# =============================================================================
# OP LATENCY MODEL (table-driven)
# =============================================================================
# Maps op_type → latency model type. The cost model uses this table to
# select the latency formula without branching on OpType.
#
# Model types:
#   'matmul'     → ceil(M/128) × ceil(K/128) × ceil(N/512) × instruction_latency
#   'transpose'  → ceil(M/128) × ceil(N/128) × instruction_latency
#   'elementwise' → elements / throughput  (per engine throughput)
#
# The cost model reads this table: no if/elif on OpType.

class LatencyModel:
    MATMUL = 'matmul'          # TensorE: M×K×N tiled instructions
    TRANSPOSE = 'transpose'    # TensorE: M×N tiled instructions (both dims ≤ PMAX)
    ELEMENTWISE = 'elementwise' # VectorE/ScalarE: elements / throughput

OP_LATENCY_MODEL = {
    OpType.MATMUL:     LatencyModel.MATMUL,
    OpType.DOT:        LatencyModel.MATMUL,
    OpType.TRANSPOSE:  LatencyModel.TRANSPOSE,
    # All other ops use ELEMENTWISE (default)
}


# Per-op throughput override (elements/us). If not in this table,
# uses the engine's default throughput from hardware.py.
from ..ir.graph import REDUCTION_OPS as _REDUCTION_OPS
OP_THROUGHPUT_OVERRIDE = {
    # Reductions use VectorE reduction throughput (slower than elementwise)
    OpType.SUM:        'reduction',
    OpType.MEAN:       'reduction',
    OpType.MAX_REDUCE: 'reduction',
    OpType.MIN_REDUCE: 'reduction',
    # DIV uses ScalarE division throughput (slower than FMA)
    OpType.DIV:        'division',
}
