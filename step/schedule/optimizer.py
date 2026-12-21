"""
Schedule optimizer for STEP.

Iterative relaxation over dimension orderings; applies to matmul, softmax,
reduction and elementwise groups.
"""

import math
from typing import List, Dict, Set, Tuple, Optional
from .types import DimSchedule, OperandPlacement, Schedule
from .hardware import PMAX, TILE_M, TILE_K, TILE_N, BLOCK_M, BLOCK_N, SBUF_BUDGET, MAX_ACC_TILES, dtype_bytes
from ..analysis.dimensions import DimInfo, DimRole


# Standard loop orderings for matmul dimensions
MATMUL_ORDERINGS = [
    ("NKM", ['N', 'K', 'M']),
    ("NKM_INTERLEAVED", ['N', 'K', 'M']),   # Same order, different tiling
    ("MNK_INTERLEAVED", ['M', 'N', 'K']),
    ("MKN", ['M', 'K', 'N']),
]


def optimize_schedule(dims: Dict[str, DimInfo],
                     operands: List[Dict],
                     has_contraction: bool = False,
                     mask_info: Optional[Dict] = None) -> Schedule:
    """Find optimal schedule via enumeration + relaxation.

    Args:
        dims: Dimension info dict {name -> DimInfo}
        operands: List of operand specs:
            {'producer_id': int, 'consumer_id': int,
             'dims': Set[str], 'block_bytes_fn': callable, 'is_fused': bool}
        has_contraction: Whether this group has contraction dimensions (matmul)
        mask_info: Optional mask metadata for sparsity-aware cost estimation

    Returns:
        Best Schedule minimizing DMA while fitting SBUF.
    """
    # Separate batch dims from core dims
    batch_dims = {name: d for name, d in dims.items() if d.role == DimRole.BATCH}
    core_dims = {name: d for name, d in dims.items() if d.role != DimRole.BATCH}

    if not core_dims:
        return _trivial_schedule(dims, operands)

    # Generate candidate orderings
    if has_contraction and 'M' in core_dims and 'K' in core_dims and 'N' in core_dims:
        orderings = _matmul_orderings(core_dims)
    else:
        orderings = _general_orderings(core_dims)

    # For each ordering, find best tile sizes and placements
    best_schedule = None
    best_dma = float('inf')

    for order_name, dim_names in orderings:
        for tile_config in _tile_candidates(dim_names, core_dims, has_contraction):
            schedule = _build_schedule(
                order_name, dim_names, tile_config,
                core_dims, batch_dims, operands, has_contraction)
            if schedule is None:
                continue
            dma = schedule.total_dma()
            # When mask_info is present, discount DMA by skip fraction
            if mask_info:
                skip_frac = mask_info.get('skip_fraction', 0.0)
                dma = int(dma * (1.0 - skip_frac))
            if dma < best_dma:
                best_dma = dma
                best_schedule = schedule

    if best_schedule is None:
        # Fallback: use most aggressive hoisting with default tiling
        best_schedule = _default_schedule(dims, operands, has_contraction)

    return best_schedule


def _trivial_schedule(dims: Dict[str, DimInfo], operands: List[Dict]) -> Schedule:
    """Schedule for groups with no real dimensions."""
    schedule = Schedule(dim_order=[], loop_order_name="trivial")
    for op in operands:
        schedule.placements.append(OperandPlacement(
            producer_id=op['producer_id'],
            consumer_id=op['consumer_id'],
            dims=op.get('dims', set()),
            block_bytes=op.get('block_bytes', 0),
            hoist_level=0,
            is_fused=op.get('is_fused', False),
            axis_map=op.get('axis_map', {}),
        ))
    return schedule


def _matmul_orderings(core_dims: Dict[str, DimInfo]) -> List[Tuple[str, List[str]]]:
    """Generate candidate orderings for matmul groups."""
    orderings = []
    for name, dim_list in MATMUL_ORDERINGS:
        valid_dims = [d for d in dim_list if d in core_dims]
        if len(valid_dims) >= 2:
            orderings.append((name, valid_dims))
    if not orderings:
        orderings = _general_orderings(core_dims)
    return orderings


def _general_orderings(core_dims: Dict[str, DimInfo]) -> List[Tuple[str, List[str]]]:
    """Generate candidate orderings for non-matmul groups."""
    dim_names = sorted(core_dims.keys())

    # Put sequential dims (reduction/contraction) innermost by default.
    # Indirect-sequential dims go innermost of all (data-dependent iteration).
    spatial = [d for d in dim_names if core_dims[d].iteration == 'affine'
               and not core_dims[d].is_indirect]
    sequential = [d for d in dim_names if core_dims[d].iteration == 'sequential'
                  and not core_dims[d].is_indirect]
    indirect = [d for d in dim_names if core_dims[d].is_indirect]

    orderings = []
    # Primary: spatial outer, sequential middle, indirect innermost
    order = spatial + sequential + indirect
    if order:
        orderings.append(("default", order))

    # Reversed spatial order
    if len(spatial) >= 2:
        order2 = list(reversed(spatial)) + sequential + indirect
        orderings.append(("reversed", order2))

    return orderings


def _tile_candidates(dim_names: List[str], core_dims: Dict[str, DimInfo],
                    has_contraction: bool) -> List[Dict[str, int]]:
    """Generate tile size candidates for each dimension."""
    candidates = [{}]

    for name in dim_names:
        dim = core_dims[name]
        new_candidates = []

        if dim.is_indirect:
            # Indirect dims: single-block tile since iteration count is runtime
            tiles = [min(dim.size, PMAX)]
        elif dim.role == DimRole.CONTRACTION:
            # Reduction dim: try full and tiled
            tiles = [dim.size]
            if dim.size > TILE_N:
                tiles.append(TILE_N)
        elif name == 'M':
            # M dimension (partition dimension)
            tiles = [min(BLOCK_M, dim.size)]
        elif name == 'N':
            # N dimension (free dimension)
            tiles = [min(BLOCK_N, dim.size)]
        else:
            tiles = [min(512, dim.size)]

        for base in candidates:
            for t in tiles:
                new = dict(base)
                new[name] = t
                new_candidates.append(new)
        candidates = new_candidates

    return candidates


def _build_schedule(order_name: str, dim_names: List[str],
                   tile_config: Dict[str, int],
                   core_dims: Dict[str, DimInfo],
                   batch_dims: Dict[str, DimInfo],
                   operands: List[Dict],
                   has_contraction: bool) -> Optional[Schedule]:
    """Build a schedule with given ordering and tile sizes, then relax to fit SBUF."""

    # Build dimension schedule
    dim_order = []
    level = 0

    # Batch dims first (outermost)
    for name, dim in sorted(batch_dims.items()):
        dim_order.append(DimSchedule(
            name=name, size=dim.size, tile_size=dim.size,
            nest_level=level, iteration='affine', role=DimRole.BATCH))
        level += 1

    # Core dims in specified order
    for name in dim_names:
        dim = core_dims[name]
        tile = tile_config.get(name, dim.size)
        dim_order.append(DimSchedule(
            name=name, size=dim.size, tile_size=tile,
            nest_level=level, iteration=dim.iteration, role=dim.role,
            access=dim.access,
            schedule_input=dim.schedule_input,
            count_input=dim.count_input))
        level += 1

    # Build placements: start with aggressive hoisting (outermost dependent level)
    placements = []
    for op in operands:
        op_dims = op.get('dims', set())
        is_fused = op.get('is_fused', False)

        # Find outermost level that touches this operand's dims
        hoist_level = 0
        for ds in dim_order:
            if ds.name in op_dims:
                hoist_level = ds.nest_level
                break
        # If no matching dims, hoist to outermost
        if not op_dims:
            hoist_level = 0

        # Compute block bytes
        if callable(op.get('block_bytes_fn')):
            block_bytes = op['block_bytes_fn'](tile_config)
        else:
            block_bytes = op.get('block_bytes', 0)

        placements.append(OperandPlacement(
            producer_id=op['producer_id'],
            consumer_id=op['consumer_id'],
            dims=op_dims,
            block_bytes=block_bytes,
            hoist_level=hoist_level,
            is_fused=is_fused,
            axis_map=op.get('axis_map', {}),
        ))

    schedule = Schedule(
        dim_order=dim_order,
        placements=placements,
        loop_order_name=order_name,
    )

    # Iterative relaxation: while SBUF > budget, push operands deeper
    for _ in range(100):
        sbuf = schedule.total_sbuf()
        if sbuf <= SBUF_BUDGET:
            return schedule

        # Find the operand contributing most to SBUF overage
        worst_idx = -1
        worst_sbuf = 0
        for i, p in enumerate(placements):
            if p.is_fused:
                continue
            blocks_below = 1
            for ds in dim_order:
                if ds.name in p.dims and ds.nest_level > p.hoist_level:
                    blocks_below *= ds.num_iterations
            operand_sbuf = blocks_below * p.block_bytes
            if operand_sbuf > worst_sbuf and p.hoist_level < len(dim_order) - 1:
                worst_sbuf = operand_sbuf
                worst_idx = i

        if worst_idx < 0:
            break

        # Push it one level deeper
        placements[worst_idx].hoist_level += 1

    # Check if we fit now
    if schedule.total_sbuf() <= SBUF_BUDGET:
        return schedule
    return None  # Can't fit


def _default_schedule(dims: Dict[str, DimInfo], operands: List[Dict],
                     has_contraction: bool) -> Schedule:
    """Fallback: simple schedule with default tiling."""
    batch_dims = {n: d for n, d in dims.items() if d.role == DimRole.BATCH}
    core_dims = {n: d for n, d in dims.items() if d.role != DimRole.BATCH}

    dim_order = []
    level = 0
    for name, dim in sorted(batch_dims.items()):
        dim_order.append(DimSchedule(
            name=name, size=dim.size, tile_size=dim.size,
            nest_level=level, iteration='affine', role=DimRole.BATCH))
        level += 1

    for name, dim in sorted(core_dims.items()):
        tile = min(512, dim.size) if dim.iteration == 'affine' else min(128, dim.size)
        dim_order.append(DimSchedule(
            name=name, size=dim.size, tile_size=tile,
            nest_level=level, iteration=dim.iteration, role=dim.role))
        level += 1

    placements = []
    for op in operands:
        block_bytes = op.get('block_bytes', 0)
        if callable(op.get('block_bytes_fn')):
            tile_config = {ds.name: ds.tile_size for ds in dim_order}
            block_bytes = op['block_bytes_fn'](tile_config)
        placements.append(OperandPlacement(
            producer_id=op['producer_id'],
            consumer_id=op['consumer_id'],
            dims=op.get('dims', set()),
            block_bytes=block_bytes,
            hoist_level=len(dim_order) - 1,
            is_fused=op.get('is_fused', False),
            axis_map=op.get('axis_map', {}),
        ))

    return Schedule(dim_order=dim_order, placements=placements, loop_order_name="default")
