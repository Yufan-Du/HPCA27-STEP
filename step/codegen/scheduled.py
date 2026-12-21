"""
Schedule-Driven Composable Code Generation for STEP.

Interprets Schedule objects directly:
  schedule.dim_order   → loop nest structure
  schedule.placements  → operand load positions (hoist levels)
  OperandPlacement.is_fused → whether intermediate stays in SBUF

Architecture:
  Each loop level has a BODY phase (inside the loop) and a DRAIN phase
  (after the loop closes). Accumulator nodes compute in the body of the
  sequential loop; post-accumulator nodes compute in the drain phase
  (same level as the loop that opened the accumulator).

Zero op-type branching. All op-specific logic lives in nki_ops.py tables.
"""

import math
from typing import List, Dict, Set, Tuple, Optional
from ..ir.graph import Graph, Node, OpType, STRUCTURAL_OPS
from ..partitioner import FusionGroup
from ..analysis.dimensions import DimRole, DimInfo
from ..schedule.types import DimSchedule, OperandPlacement, Schedule
from ..schedule.hardware import PMAX, TILE_M, TILE_K, TILE_N, BLOCK_M, BLOCK_N
from .nki_ops import (COMPUTE_TABLE, ACCUMULATOR_SPEC, TILE_CONSTRAINTS,
                      INPUT_COORD_SWAP, REDUCTION_ACCUMULATE,
                      ENGINE_ALTERNATIVES)


# =========================================================================
# FEATURE GATE
# =========================================================================
USE_SCHEDULED = True


# =========================================================================
# DIMENSION ROLE HELPERS
# =========================================================================

def _find_par_dim(schedule: Schedule, tile_sizes: Dict[str, int] = None) -> Optional[DimSchedule]:
    """Find the partition dimension (first non-batch spatial dim ≤ PMAX).

    Uses clamped tile_sizes if provided, otherwise schedule's tile_size.
    """
    for ds in schedule.dim_order:
        ts = tile_sizes.get(ds.name, ds.tile_size) if tile_sizes else ds.tile_size
        if ds.role == DimRole.SPATIAL and ts <= PMAX:
            return ds
    return None


def _find_free_dim(schedule: Schedule, par_ds: Optional[DimSchedule]) -> Optional[DimSchedule]:
    """Find the free dimension (second spatial dim)."""
    for ds in schedule.dim_order:
        if ds.role == DimRole.SPATIAL and ds is not par_ds:
            return ds
    return None


# =========================================================================
# NODE CLASSIFICATION: pre-chain vs post-chain
# =========================================================================

def _classify_nodes(group_topo: List[Node],
                    schedule: Schedule,
                    group: FusionGroup) -> Tuple[List[Node], List[Node], List[Node]]:
    """Classify group nodes into three categories:

    pre_nodes:  Compute BEFORE/INSIDE the sequential loop (feed into accumulator)
    acc_nodes:  Accumulator nodes themselves (MEAN, SUM, MATMUL, etc.)
    post_nodes: Compute AFTER the sequential loop (consume accumulator output)

    If no accumulator exists, all nodes are pre_nodes.
    """
    # Find accumulator nodes
    acc_ids = set()
    for node in group_topo:
        if ACCUMULATOR_SPEC.get(node.op_type):
            acc_ids.add(node.id)

    if not acc_ids:
        return group_topo, [], []

    # Build dependency graph within group
    group_ids = {n.id for n in group_topo}

    # Walk forward from acc nodes to find all post-chain nodes
    # A node is "post" if it transitively depends on any accumulator output
    post_ids = set()
    changed = True
    while changed:
        changed = False
        for node in group_topo:
            if node.id in post_ids or node.id in acc_ids:
                continue
            for inp in node.inputs:
                if inp.id in acc_ids or inp.id in post_ids:
                    post_ids.add(node.id)
                    changed = True
                    break

    pre_nodes = []
    acc_nodes = []
    post_nodes = []
    for node in group_topo:
        if node.id in acc_ids:
            acc_nodes.append(node)
        elif node.id in post_ids:
            post_nodes.append(node)
        else:
            pre_nodes.append(node)

    return pre_nodes, acc_nodes, post_nodes


# =========================================================================
# TENSOR DIM MAPPING
# =========================================================================

def _infer_dim_mapping(shape: Tuple[int, ...],
                       consumer: Optional[Node],
                       inp: Optional[Node],
                       group_dims: Dict[str, DimInfo]) -> Dict[str, int]:
    """Infer which schedule dims map to which axes of a tensor.

    Returns {dim_name: axis_index} (positive indices).
    """
    ndim = len(shape)
    if ndim == 0:
        return {}

    mapping = {}

    # For matmul: structural position
    if (consumer and consumer.op_type == OpType.MATMUL
            and inp and len(consumer.inputs) >= 2):
        is_lhs = (inp.id == consumer.inputs[0].id)
        # Find contraction dim
        k_dim = None
        spatial_dims = []
        for dname, dinfo in group_dims.items():
            if dinfo.role == DimRole.CONTRACTION:
                k_dim = dname
            elif dinfo.role == DimRole.SPATIAL:
                spatial_dims.append((dname, dinfo))

        if ndim >= 2:
            if is_lhs:
                # LHS is (M, K)
                if spatial_dims:
                    mapping[spatial_dims[0][0]] = ndim - 2
                if k_dim:
                    mapping[k_dim] = ndim - 1
            else:
                # RHS is (K, N)
                if k_dim:
                    mapping[k_dim] = ndim - 2
                if len(spatial_dims) >= 2:
                    mapping[spatial_dims[1][0]] = ndim - 1
                elif spatial_dims:
                    mapping[spatial_dims[0][0]] = ndim - 1

        for i in range(max(0, ndim - 2)):
            bname = f'b{i}'
            if bname in group_dims:
                mapping[bname] = i
        return mapping

    # TRANSPOSE: swapped coords
    if consumer and consumer.op_type in INPUT_COORD_SWAP:
        core = [(n, i) for n, i in group_dims.items() if i.role != DimRole.BATCH]
        if ndim >= 2 and len(core) >= 2:
            # Swap: row gets second dim, col gets first dim
            mapping[core[1][0]] = ndim - 2
            mapping[core[0][0]] = ndim - 1
        return mapping

    # General: match by size to last-2, last-1
    core = [(n, i) for n, i in group_dims.items() if i.role != DimRole.BATCH]
    used_axes = set()

    for dim_name, dim_info in core:
        for ax_offset in [-2, -1]:
            ax = ndim + ax_offset
            if ax < 0 or ax in used_axes:
                continue
            if shape[ax] == dim_info.size:
                mapping[dim_name] = ax
                used_axes.add(ax)
                break
            elif shape[ax] == 1:
                # Size-1 axis: maps to this dim for broadcast
                mapping[dim_name] = ax
                used_axes.add(ax)
                break

    # 1D
    if ndim == 1 and not mapping:
        for dim_name, dim_info in core:
            if dim_info.size == shape[0]:
                mapping[dim_name] = 0
                break

    # Batch
    for i in range(max(0, ndim - 2)):
        bname = f'b{i}'
        if bname in group_dims and shape[i] > 1:
            mapping[bname] = i

    return mapping


def _build_axis_slice(axis_size: int, dim_name: Optional[str],
                      loop_vars: Dict[str, str],
                      tile_sizes: Dict[str, int],
                      dim_totals: Dict[str, int]) -> str:
    """Build NKI slice for one axis."""
    if axis_size == 1:
        return "0:1"
    if dim_name and dim_name in loop_vars:
        lv = loop_vars[dim_name]
        ts = tile_sizes.get(dim_name, axis_size)
        total = dim_totals.get(dim_name, axis_size)
        if axis_size == total:
            return f"{lv}:{lv}+{ts}"
    return f"0:{axis_size}"


# =========================================================================
# LOAD / RESOLVE HELPERS
# =========================================================================

def _resolve_input(emitter, inp: Node, consumer: Node,
                   group: FusionGroup,
                   loop_vars: Dict[str, str],
                   tile_sizes: Dict[str, int],
                   dim_totals: Dict[str, int],
                   batch: List[str],
                   loaded: Dict[int, str],
                   gvar: Dict[int, str],
                   schedule: Schedule) -> str:
    """Resolve an input: gvar (SBUF), loaded (HBM cache), or load from HBM."""
    if inp.op_type == OpType.CONSTANT:
        return repr(float(inp.params.get('value', 0)))

    if inp.id in gvar:
        return gvar[inp.id]

    if inp.id in loaded:
        return loaded[inp.id]

    # VIEW: trace through
    if inp.op_type == OpType.VIEW and inp.inputs:
        return _resolve_input(emitter, inp.inputs[0], consumer, group,
                              loop_vars, tile_sizes, dim_totals,
                              batch, loaded, gvar, schedule)

    # Load from HBM
    var = f"t_{inp.id}_{consumer.id}"
    buf = emitter._buf(inp)
    shape = inp.shape

    if len(shape) >= 2:
        r, c = shape[-2], shape[-1]
        ibp = emitter._bp(batch, shape)

        dim_map = _infer_dim_mapping(shape, consumer, inp, group.dims)
        ndim = len(shape)
        r_dim = None
        c_dim = None
        for dname, ax in dim_map.items():
            if ax == ndim - 2:
                r_dim = dname
            elif ax == ndim - 1:
                c_dim = dname

        re = _build_axis_slice(r, r_dim, loop_vars, tile_sizes, dim_totals)
        ce = _build_axis_slice(c, c_dim, loop_vars, tile_sizes, dim_totals)

        emitter._p_load(var, buf, f"{ibp}{re}, {ce}")

        # Broadcast row=1
        if r == 1:
            par_ds = _find_par_dim(schedule, tile_sizes)
            par_tile = tile_sizes.get(par_ds.name, PMAX) if par_ds else PMAX
            if par_tile > 1:
                if c_dim and c_dim in tile_sizes:
                    actual_c = tile_sizes[c_dim] if c == dim_totals.get(c_dim, c) else c
                else:
                    actual_c = c
                emitter._line(f"{var} = nl.broadcast_to({var}, "
                              f"shape=({par_tile}, {actual_c}))")

    elif len(shape) == 1:
        # Match 1D tensor to schedule dim by size
        matched_dim = None
        for dname, dinfo in group.dims.items():
            if dinfo.role != DimRole.BATCH and dinfo.size == shape[0]:
                matched_dim = dname
                break

        if matched_dim and matched_dim in loop_vars:
            # 1D matches a tiled dim: load the tiled slice
            lv = loop_vars[matched_dim]
            ts = tile_sizes.get(matched_dim, shape[0])
            total = dim_totals.get(matched_dim, shape[0])
            par_ds = _find_par_dim(schedule, tile_sizes)
            par_tile = tile_sizes.get(par_ds.name, PMAX) if par_ds else PMAX

            if shape[0] == total:
                emitter._p_load(var, buf, f"0:1, {lv}:{lv}+{ts}")
                emitter._line(f"{var} = nl.broadcast_to({var}, "
                              f"shape=({par_tile}, {ts}))")
            else:
                emitter._p_load(var, buf, f"0:1, 0:{shape[0]}")
        else:
            # 1D matches a non-iterated dim or full extent: load all
            par_ds = _find_par_dim(schedule, tile_sizes)
            par_tile = tile_sizes.get(par_ds.name, PMAX) if par_ds else PMAX
            emitter._p_load(var, buf, f"0:1, 0:{shape[0]}")
            if par_tile > 1:
                emitter._line(f"{var} = nl.broadcast_to({var}, "
                              f"shape=({par_tile}, {shape[0]}))")
    else:
        var = "0"

    loaded[inp.id] = var
    return var


def _emit_nodes(emitter, nodes: List[Node], group: FusionGroup,
                schedule: Schedule,
                loop_vars: Dict[str, str],
                tile_sizes: Dict[str, int],
                dim_totals: Dict[str, int],
                batch: List[str],
                loaded: Dict[int, str],
                gvar: Dict[int, str]):
    """Emit a list of compute nodes using COMPUTE_TABLE."""
    for node in nodes:
        entry = COMPUTE_TABLE.get(node.op_type)
        if entry is None:
            continue
        if node.id in gvar:
            continue  # Already emitted (e.g., TRANSPOSE handled by _emit_matmul)
        if node.op_type == OpType.VIEW:
            continue

        num_inputs, template = entry

        # Special handling for MATMUL: LHS transpose + PSUM
        if node.op_type == OpType.MATMUL:
            _emit_matmul(emitter, node, group, schedule,
                         loop_vars, tile_sizes, dim_totals,
                         batch, loaded, gvar)
            continue

        # Engine mapping override: if schedule specifies a different engine
        # for this node's stage, use the alternative NKI template.
        # E.g., VectorE nl.sum → ScalarE nisa.tensor_reduce
        if schedule.stage_engine_mapping and schedule.structural_config:
            snm = schedule.structural_config.stage_node_map
            # Find stage_id for this node
            for sid, nid in snm.items():
                if nid == node.id and sid in schedule.stage_engine_mapping:
                    alt_engine = schedule.stage_engine_mapping[sid]
                    # Find matching ENGINE_ALTERNATIVE with alt_template
                    for alt_key, alt_spec in ENGINE_ALTERNATIVES.items():
                        if alt_spec['op'] == node.op_type and alt_spec['alt_engine'].name == alt_engine:
                            template = alt_spec['alt_template']
                            # Count unique {N} placeholders (not all '{' chars)
                            import re
                            num_inputs = len(set(re.findall(r'\{(\d+)\}', template)))
                            break
                    break

        ivars = []
        for inp in node.inputs[:num_inputs]:
            ivar = _resolve_input(emitter, inp, node, group,
                                  loop_vars, tile_sizes, dim_totals,
                                  batch, loaded, gvar, schedule)
            ivars.append(ivar)

        rv = f"v_{node.id}"
        emitter._p_compute(rv, template, ivars)
        gvar[node.id] = rv


def _emit_matmul(emitter, mm: Node, group: FusionGroup,
                 schedule: Schedule,
                 loop_vars: Dict[str, str],
                 tile_sizes: Dict[str, int],
                 dim_totals: Dict[str, int],
                 batch: List[str],
                 loaded: Dict[int, str],
                 gvar: Dict[int, str]):
    """Emit matmul: nc_transpose(LHS) @ dma_transpose(RHS) → PSUM.

    nc_matmul(A, B):
      A = (par=K, free=M)  — LHS after nc_transpose
      B = (par=K, free=N)  — RHS after dma_transpose (weight) or loaded
      Result: (par=M, free=N) accumulated in PSUM

    When RHS comes through a TRANSPOSE node (weight matrix), the original
    weight is in (N, K) layout. We use dma_transpose to load (N_sub, K_sub)
    and get (K_sub, N_sub) in SBUF — putting K on par_dim as needed.
    """
    left, right = mm.inputs[0], mm.inputs[1]

    # --- LHS: load activation tile (M, K), nc_transpose → (K, M) ---
    lhs_var = _resolve_input(emitter, left, mm, group,
                             loop_vars, tile_sizes, dim_totals,
                             batch, loaded, gvar, schedule)
    lhs_t = f"lhs_t_{mm.id}"
    emitter._line(f"{lhs_t} = nisa.nc_transpose({lhs_var})")

    # --- RHS: detect TRANSPOSE → dma_transpose from original weight ---
    # Trace through VIEW nodes to find the real input
    rhs_actual = right
    while rhs_actual.op_type == OpType.VIEW and rhs_actual.inputs:
        rhs_actual = rhs_actual.inputs[0]

    rhs_through_transpose = (rhs_actual.op_type == OpType.TRANSPOSE
                             and rhs_actual.inputs)

    if rhs_through_transpose:
        # Weight is (N, K) in HBM. dma_transpose → (K, N) in SBUF.
        orig_weight = rhs_actual.inputs[0]
        buf = emitter._buf(orig_weight)
        ibp = emitter._bp(batch, orig_weight.shape)

        # Find K and N loop vars from schedule dim_order
        k_lv = n_lv = None
        k_tile = n_tile = PMAX
        par_ds = _find_par_dim(schedule, tile_sizes)
        for ds in schedule.dim_order:
            if ds.role == DimRole.CONTRACTION and ds.name in loop_vars:
                k_lv = loop_vars[ds.name]
                k_tile = tile_sizes.get(ds.name, PMAX)
            elif ds.role == DimRole.SPATIAL and ds.name in loop_vars:
                if par_ds and ds.name == par_ds.name:
                    continue  # Skip par dim, we want free dim
                n_lv = loop_vars[ds.name]
                n_tile = tile_sizes.get(ds.name, TILE_N)

        rhs_var = f"rhs_t_{mm.id}"
        # dma_transpose(W[n:n+N_tile, k:k+K_tile]) → (par=K, free=N)
        n_expr = f"{n_lv}:{n_lv}+{n_tile}" if n_lv else f"0:{orig_weight.shape[-2]}"
        k_expr = f"{k_lv}:{k_lv}+{k_tile}" if k_lv else f"0:{orig_weight.shape[-1]}"
        emitter._line(f"{rhs_var} = nisa.dma_transpose("
                      f"{buf}[{ibp}{n_expr}, {k_expr}])")
        # Mark the TRANSPOSE node as handled so _emit_nodes skips it
        gvar[rhs_actual.id] = rhs_var
    else:
        rhs_var = _resolve_input(emitter, right, mm, group,
                                 loop_vars, tile_sizes, dim_totals,
                                 batch, loaded, gvar, schedule)

    psum_var = f"psum_{mm.id}"
    emitter._line(f"{psum_var} = nisa.nc_matmul({lhs_t}, {rhs_var})")
    gvar[mm.id] = psum_var


def _build_store_slice(node: Node, schedule: Schedule,
                       loop_vars: Dict[str, str],
                       tile_sizes: Dict[str, int],
                       dim_totals: Dict[str, int],
                       batch_prefix: str,
                       group_dims: Dict[str, DimInfo]) -> str:
    """Build store slice expression."""
    shape = node.shape
    if len(shape) < 2:
        return f"{batch_prefix}0:1, 0:1"

    r, c = shape[-2], shape[-1]
    ndim = len(shape)
    dim_map = _infer_dim_mapping(shape, None, None, group_dims)

    r_dim = c_dim = None
    for dname, ax in dim_map.items():
        if ax == ndim - 2:
            r_dim = dname
        elif ax == ndim - 1:
            c_dim = dname

    re = _build_axis_slice(r, r_dim, loop_vars, tile_sizes, dim_totals)
    ce = _build_axis_slice(c, c_dim, loop_vars, tile_sizes, dim_totals)
    return f"{batch_prefix}{re}, {ce}"


# =========================================================================
# CORE: emit_scheduled_group
# =========================================================================

def emit_scheduled_group(emitter, group: FusionGroup, graph: Graph,
                         schedule: Schedule, group_topo: List[Node],
                         ext_output_ids: Set[int],
                         explorer_active: bool = False) -> bool:
    """Generic schedule-driven emission.

    Architecture:
      1. Open loops from outermost to innermost
      2. For each sequential dim: emit pre-chain + acc nodes in body
      3. After sequential loop closes: emit drain (acc result) + post-chain
      4. Store external outputs at the appropriate level

    Returns True on success, False to fall back to the pattern-specific emitters.
    """
    if not group_topo or not schedule or not schedule.dim_order:
        return False

    # --- Bail on patterns handled by the pattern-specific emitters ---
    if not any(n.op_type in COMPUTE_TABLE for n in group_topo):
        return False
    if any(n.op_type == OpType.SOFTMAX for n in group_topo):
        return False
    if any(d.role == DimRole.STREAMING for d in group.dims.values()):
        return False
    if any(n.op_type in STRUCTURAL_OPS and n.op_type != OpType.VIEW
           for n in group_topo):
        return False
    # Non-final-dim TRANSPOSE requires coordinate remapping (VIEW→TRANSPOSE
    # strided access or permuted-batch copy), not nc_transpose. Bail to
    # the emitter's _emit_transpose_batch_spatial for this.
    for n in group_topo:
        if n.op_type in INPUT_COORD_SWAP:
            tdims = n.params.get('transpose_dims')
            if tdims:
                d0, d1 = tdims
                ndim = len(n.shape)
                if d0 < ndim - 2 or d1 < ndim - 2:
                    return False
    if group.dispatch_info is not None:
        return False
    if getattr(group, 'recurrence_info', None) is not None:
        return False
    # Multi-matmul groups require produce/consume phasing (tile-fused emitter)
    # or per-matmul standalone emission. The scheduled emitter generates
    # nc_transpose on full-K tiles which exceeds the 128 partition dim limit
    # when K > PMAX. Bail to the pattern-specific emitters for all multi-matmul groups.
    matmul_nodes = [n for n in group_topo if n.op_type == OpType.MATMUL]
    if len(matmul_nodes) > 1:
        return False
    # When the explorer is active, use the scheduled emitter for all group
    # types so the Schedule is faithfully interpreted. When not active,
    # bail to the pattern-specific emitters for contraction/reduction groups.
    has_matmul = any(n.op_type == OpType.MATMUL for n in group_topo)
    has_reduction = any(d.role == DimRole.REDUCTION for d in group.dims.values())
    has_contraction = any(d.role == DimRole.CONTRACTION for d in group.dims.values())
    if not explorer_active:
        is_mixed = (has_matmul and has_reduction) or (has_contraction and has_reduction)
        if not is_mixed:
            if has_matmul or has_contraction:
                return False
            if has_reduction:
                return False
            # Pure spatial groups: bail to the spatial emitter which handles
            # 1D broadcast inputs correctly (_load_1d, _sx helpers).
            if not has_matmul and not has_reduction and not has_contraction:
                return False

    # --- Classify nodes ---
    pre_nodes, acc_nodes, post_nodes = _classify_nodes(group_topo, schedule, group)

    # --- Build state ---
    loop_vars = {}
    tile_sizes = {}
    dim_totals = {}
    gvar = {}
    loaded = {}

    out_shape = (group.external_outputs[0].shape
                 if group.external_outputs else
                 max((n.shape for n in group_topo), key=len, default=()))

    batch = emitter._open_batch(out_shape[:-2] if len(out_shape) > 2 else ())

    # Check if this is a contraction group (has MATMUL → needs special tiling)
    has_matmul = any(n.op_type == OpType.MATMUL for n in group_topo)

    # For matmul: identify which spatial dim is M (result par_dim, must ≤ PMAX)
    # vs N (result free_dim, should be TILE_N=512 for full tensor engine).
    # nc_matmul: LHS(par=K, free=M) × RHS(par=K, free=N) → PSUM(par=M, free=N)
    # M = LHS row dim (after transpose), N = RHS col dim.
    mm_m_dim = None  # Name of M dim (must ≤ 128)
    mm_n_dim = None  # Name of N dim (should be 512)
    if has_matmul:
        for node in group_topo:
            if node.op_type == OpType.MATMUL and len(node.inputs) >= 2:
                lhs_shape = node.inputs[0].shape
                rhs_shape = node.inputs[1].shape
                m_size = lhs_shape[-2] if len(lhs_shape) >= 2 else None
                n_size = rhs_shape[-1] if len(rhs_shape) >= 2 else None
                for dname, dinfo in group.dims.items():
                    if dinfo.role == DimRole.SPATIAL:
                        if m_size and dinfo.size == m_size and mm_m_dim is None:
                            mm_m_dim = dname
                        elif n_size and dinfo.size == n_size and mm_n_dim is None:
                            mm_n_dim = dname
                # If M==N size, fall back: first spatial in order = M
                if mm_m_dim is None or mm_n_dim is None:
                    spatials = [d for d in schedule.dim_order
                                if d.role == DimRole.SPATIAL]
                    if len(spatials) >= 2:
                        mm_m_dim = mm_m_dim or spatials[0].name
                        mm_n_dim = mm_n_dim or spatials[1].name
                    elif len(spatials) == 1:
                        mm_m_dim = mm_m_dim or spatials[0].name
                break

    # Collect core dims — respect the schedule's MEMORY tile sizes.
    # The schedule's tile_size is the memory tile (loop iteration granularity).
    # NKI APIs (nl.load, nc_matmul) handle compute-level tiling themselves:
    #   - nc_matmul auto-tiles to 128x128x512 compute tiles
    #   - nl.load handles partition dim chunking to PMAX=128
    # We only ensure tile_size evenly divides dim_size for clean loops.
    core_dims = []
    for ds in schedule.dim_order:
        if ds.role == DimRole.BATCH:
            continue
        dim_totals[ds.name] = ds.size
        ts = ds.tile_size

        # Ensure the tile divides the dimension evenly for clean loops
        if ds.size % ts != 0:
            # Find largest tile <= ts that divides evenly
            best_t = ts
            for t in sorted([ts, ts - ts % 128, ts - ts % 64, 128, 64, 32], reverse=True):
                if t > 0 and ds.size % t == 0 and t <= ts:
                    best_t = t
                    break
            ts = best_t

        tile_sizes[ds.name] = ts
        core_dims.append(ds)

    # Trust the Schedule's dim_order as-is. The explorer produces valid
    # orderings; reordering here would destroy interleaved patterns (MKN).

    if not core_dims:
        emitter._close_batch(batch)
        return False

    # Find the sequential dim (if any)
    seq_ds = None
    seq_idx = -1
    for i, ds in enumerate(core_dims):
        if ds.iteration == 'sequential':
            seq_ds = ds
            seq_idx = i
            break

    # Ensure at least one spatial dim has tile_size ≤ PMAX (partition dim).
    # NKI requires partition dim ≤ 128. If all spatial dims exceed PMAX,
    # clamp the first spatial dim to PMAX.
    _any_par = any(ds.role == DimRole.SPATIAL
                   and tile_sizes.get(ds.name, ds.tile_size) <= PMAX
                   for ds in schedule.dim_order)
    if not _any_par:
        for ds in schedule.dim_order:
            if ds.role == DimRole.SPATIAL:
                _clamped = min(tile_sizes.get(ds.name, ds.tile_size), PMAX)
                if ds.size % _clamped != 0:
                    _clamped = PMAX
                    while _clamped > 1 and ds.size % _clamped != 0:
                        _clamped //= 2
                tile_sizes[ds.name] = _clamped
                break  # Only clamp one dim

    # Find par_dim and free_dim
    par_ds = _find_par_dim(schedule, tile_sizes)
    free_ds = _find_free_dim(schedule, par_ds)

    # --- CASE 1: No sequential dim (pure spatial) ---
    if seq_ds is None:
        return _emit_spatial(emitter, group, schedule, group_topo,
                             ext_output_ids, core_dims, loop_vars,
                             tile_sizes, dim_totals, gvar, loaded,
                             batch, out_shape)

    # --- CASE 2: Has sequential dim (reduction or contraction) ---
    return _emit_with_accumulator(
        emitter, group, graph, schedule, group_topo, ext_output_ids,
        core_dims, seq_ds, seq_idx,
        pre_nodes, acc_nodes, post_nodes,
        loop_vars, tile_sizes, dim_totals, gvar, loaded,
        batch, out_shape, par_ds, free_ds)


# =========================================================================
# PLACEMENT-AWARE LOADING (P3)
# =========================================================================

def _load_placements_at_level(emitter, schedule: Schedule, level: int,
                              group: FusionGroup,
                              loop_vars: Dict[str, str],
                              tile_sizes: Dict[str, int],
                              dim_totals: Dict[str, int],
                              batch: List[str],
                              loaded: Dict[int, str],
                              gvar: Dict[int, str],
                              group_nodes: Dict[int, Node]):
    """Pre-load operands whose hoist_level matches this loop level.

    This makes P3 (placement) decisions visible in the generated code:
    operands hoisted to outer levels are loaded before inner loops,
    operands at inner levels are loaded inside inner loops.

    Only pre-loads if all dims the operand depends on have been opened
    as loop vars. Otherwise defers to lazy loading (avoids loading
    full-extent tiles for dims that will be tiled in inner loops).
    """
    placements = schedule.placements_at_level(level)
    for placement in placements:
        pid = placement.producer_id
        cid = placement.consumer_id
        # Skip already-loaded or fused operands
        if pid in loaded or pid in gvar:
            continue

        # Check that all dims this operand depends on have loop vars.
        # If not, defer to lazy loading to get correct tile slicing.
        op_dims = placement.dims
        tiled_dims = {dname for dname in op_dims
                      if dim_totals.get(dname, 0) > tile_sizes.get(dname, dim_totals.get(dname, 0))}
        if tiled_dims and not tiled_dims.issubset(set(loop_vars.keys())):
            continue

        # Find the producer node
        producer = group_nodes.get(pid)
        if producer is None:
            # External input — find from emitter's hbm_bufs
            if pid not in emitter.hbm_bufs:
                continue
            # We need the actual node; look it up from group inputs
            found = None
            for node in group.nodes:
                for inp in node.inputs:
                    if inp.id == pid:
                        found = inp
                        break
                if found:
                    break
            if found is None:
                continue
            producer = found

        consumer = group_nodes.get(cid)
        if consumer is None:
            continue

        # Load this operand now (at the current loop depth)
        _resolve_input(emitter, producer, consumer, group,
                       loop_vars, tile_sizes, dim_totals,
                       batch, loaded, gvar, schedule)


# =========================================================================
# SPATIAL EMISSION (no accumulator)
# =========================================================================

def _emit_spatial(emitter, group, schedule, group_topo, ext_output_ids,
                  core_dims, loop_vars, tile_sizes, dim_totals,
                  gvar, loaded, batch, out_shape):
    """Pure spatial: all affine loops, no accumulators."""
    group_nodes = {n.id: n for n in group.nodes}
    open_loops = []
    # target_depth == 1: mark the outermost tile loop no_reorder so tiles
    # are not overlapped
    force_no_reorder = getattr(schedule, 'target_depth', None) == 1
    first_multi_iter = True  # Track if we've emitted the outermost multi-iter loop
    for ds in core_dims:
        lv = f"i_{ds.name.lower()}"
        loop_vars[ds.name] = lv
        ts = tile_sizes[ds.name]
        n_iters = max(1, math.ceil(ds.size / ts))
        if n_iters > 1:
            # Apply no_reorder to the outermost multi-iteration loop for d=1
            use_no_reorder = force_no_reorder and first_multi_iter
            emitter._p_loop(lv, 0, ds.size, ts,
                            seq=use_no_reorder, no_reorder=use_no_reorder)
            if first_multi_iter:
                first_multi_iter = False
            open_loops.append(True)
        else:
            emitter._line(f"{lv} = 0")
            open_loops.append(False)
        # P3: load operands placed at this level
        _load_placements_at_level(emitter, schedule, ds.nest_level,
                                  group, loop_vars, tile_sizes, dim_totals,
                                  batch, loaded, gvar, group_nodes)

    # Emit all nodes
    _emit_nodes(emitter, group_topo, group, schedule,
                loop_vars, tile_sizes, dim_totals,
                batch, loaded, gvar)

    # Store external outputs
    for node in group_topo:
        if node.id in ext_output_ids and node.id in emitter.hbm_bufs and node.id in gvar:
            obp = emitter._bp(batch, node.shape)
            sl = _build_store_slice(node, schedule, loop_vars, tile_sizes,
                                    dim_totals, obp, group.dims)
            emitter._p_store(emitter.hbm_bufs[node.id], sl, gvar[node.id])

    # Close loops
    for has_loop in reversed(open_loops):
        if has_loop:
            emitter._out()

    emitter._line()
    emitter._close_batch(batch)
    return True


# =========================================================================
# ACCUMULATOR EMISSION (reduction / contraction)
# =========================================================================

def _emit_with_accumulator(emitter, group, graph, schedule, group_topo,
                           ext_output_ids, core_dims, seq_ds, seq_idx,
                           pre_nodes, acc_nodes, post_nodes,
                           loop_vars, tile_sizes, dim_totals, gvar, loaded,
                           batch, out_shape, par_ds, free_ds):
    """Emission with accumulator: sequential body + drain phase.

    Loop structure:
      for spatial_outer_dims:
        [acc = zeros(...)]
        for sequential_dim:
          load inputs
          compute pre_nodes
          compute acc_nodes (reduction/matmul)
          accumulate
        # DRAIN PHASE:
        drain acc
        reload inputs if needed (post-nodes may need different tiles)
        compute post_nodes
        store external outputs
        for spatial_inner_dims:
          ... (if any spatial dims come after sequential)
    """
    # Determine accumulator spec from acc_nodes
    acc_spec = None
    acc_node = None
    for node in acc_nodes:
        spec = ACCUMULATOR_SPEC.get(node.op_type)
        if spec:
            acc_spec = spec
            acc_node = node
            break

    if acc_spec is None:
        # No real accumulator — treat as spatial with sequential loop
        return _emit_spatial(emitter, group, schedule, group_topo,
                             ext_output_ids, core_dims, loop_vars,
                             tile_sizes, dim_totals, gvar, loaded,
                             batch, out_shape)

    par_tile = tile_sizes.get(par_ds.name, PMAX) if par_ds else PMAX
    free_tile = tile_sizes.get(free_ds.name, 1) if free_ds else 1

    # For SBUF reduction: acc is scalar per row, so free_size=1
    if acc_spec['type'] == 'sbuf':
        acc_free = 1
    else:
        acc_free = free_tile

    # Open outer spatial loops (before sequential dim)
    # target_depth == 1: mark the outermost tile loop no_reorder
    force_no_reorder = getattr(schedule, 'target_depth', None) == 1
    first_multi_iter = True
    group_nodes = {n.id: n for n in group.nodes}
    open_loops = []
    for ds in core_dims:
        if ds is seq_ds:
            break
        lv = f"i_{ds.name.lower()}"
        loop_vars[ds.name] = lv
        ts = tile_sizes[ds.name]
        n_iters = max(1, math.ceil(ds.size / ts))
        if n_iters > 1:
            use_no_reorder = force_no_reorder and first_multi_iter
            is_seq = (ds.iteration == 'sequential') or use_no_reorder
            emitter._p_loop(lv, 0, ds.size, ts,
                            seq=is_seq, no_reorder=use_no_reorder)
            if first_multi_iter:
                first_multi_iter = False
            open_loops.append((ds, True))
        else:
            emitter._line(f"{lv} = 0")
            open_loops.append((ds, False))
        # P3: load operands placed at this level
        _load_placements_at_level(emitter, schedule, ds.nest_level,
                                  group, loop_vars, tile_sizes, dim_totals,
                                  batch, loaded, gvar, group_nodes)

    # Allocate accumulator — with optional bias-init for matmul+add(bias) fusion
    acc_var = f"acc_{acc_node.id}"
    buf_type = "nl.psum" if acc_spec['type'] == 'psum' else "nl.sbuf"
    # Detect broadcast-add bias in post_nodes: matmul + add(bias) → acc = bias
    _bias_folded_id = None
    if (post_nodes and post_nodes[0].op_type == OpType.ADD
            and len(post_nodes[0].inputs) == 2
            and acc_spec['type'] == 'psum'):
        add_n = post_nodes[0]
        _bias_inp = None
        for inp in add_n.inputs:
            if inp.id == acc_node.id:
                continue
            s = inp.shape
            if len(s) == 1 or (len(s) >= 2 and s[-2] == 1):
                _bias_inp = inp
                break
        if _bias_inp is not None:
            # Init acc with bias instead of zeros, skip the ADD in drain
            _bias_folded_id = add_n.id
            post_nodes = post_nodes[1:]  # remove folded ADD
            _bbuf = emitter._buf(_bias_inp)
            # Find the N-dim loop var for the free axis slice
            _n_dims = [ds for ds in core_dims if ds is not seq_ds]
            _n_lv = loop_vars.get(_n_dims[-1].name, "0") if _n_dims else "0"
            emitter._line(f"_bias_tile = nl.load({_bbuf}[0:1, {_n_lv}:{_n_lv}+{acc_free}])")
            emitter._line(f"_bias_tile = _bias_tile.astype(nl.float32)")
            emitter._line(f"_bias_tile = nl.broadcast_to(_bias_tile, "
                          f"shape=({par_tile}, {acc_free}))")
            emitter._p_alloc(acc_var, f"nl.par_dim({par_tile}), {acc_free}",
                             "nl.float32", buf_type)
            emitter._line(f"{acc_var} = {acc_var} + _bias_tile")
            # Map the ADD node to acc_var so consumers see it
            gvar[add_n.id] = acc_var
        else:
            emitter._p_alloc(acc_var, f"nl.par_dim({par_tile}), {acc_free}",
                             "nl.float32", buf_type)
    else:
        emitter._p_alloc(acc_var, f"nl.par_dim({par_tile}), {acc_free}",
                         "nl.float32", buf_type)

    # Open sequential loop
    seq_lv = f"i_{seq_ds.name.lower()}"
    loop_vars[seq_ds.name] = seq_lv
    seq_tile = tile_sizes[seq_ds.name]
    n_seq = max(1, math.ceil(seq_ds.size / seq_tile))
    if n_seq > 1:
        emitter._p_loop(seq_lv, 0, seq_ds.size, seq_tile, seq=True)
        seq_has_loop = True
    else:
        emitter._line(f"{seq_lv} = 0")
        seq_has_loop = False

    # P3: load operands placed at the sequential level
    _load_placements_at_level(emitter, schedule, seq_ds.nest_level,
                              group, loop_vars, tile_sizes, dim_totals,
                              batch, loaded, gvar, group_nodes)

    # For contractions: skip TRANSPOSE pre_nodes consumed by MATMUL.
    # These are weight transposes absorbed into dma_transpose in _emit_matmul.
    mm_rhs_ids = set()
    for node in acc_nodes:
        if node.op_type == OpType.MATMUL and len(node.inputs) >= 2:
            rhs = node.inputs[1]
            while rhs.op_type == OpType.VIEW and rhs.inputs:
                rhs = rhs.inputs[0]
            if rhs.op_type == OpType.TRANSPOSE:
                mm_rhs_ids.add(rhs.id)
    filtered_pre = [n for n in pre_nodes if n.id not in mm_rhs_ids]

    # Detect interleaved ordering: spatial dims AFTER sequential dim that
    # are matmul output dims need to be inside the sequential loop.
    has_matmul = any(n.op_type == OpType.MATMUL for n in acc_nodes)
    inner_spatial_dims = []
    past_seq = False
    for ds in core_dims:
        if ds is seq_ds:
            past_seq = True
            continue
        if past_seq:
            inner_spatial_dims.append(ds)

    # For matmul with K-non-innermost (interleaved): inner spatial dims
    # that are matmul output dims (N) go INSIDE the K loop body.
    interleaved = has_matmul and len(inner_spatial_dims) > 0
    inner_body_loops = []  # Loops opened inside sequential for interleaved

    if interleaved:
        # Open inner spatial loops INSIDE sequential loop
        for ds in inner_spatial_dims:
            lv = f"i_{ds.name.lower()}"
            loop_vars[ds.name] = lv
            ts = tile_sizes[ds.name]
            n_iters = max(1, math.ceil(ds.size / ts))
            if n_iters > 1:
                emitter._p_loop(lv, 0, ds.size, ts)
                inner_body_loops.append(True)
            else:
                emitter._line(f"{lv} = 0")
                inner_body_loops.append(False)
            # P3: load operands placed at this level
            _load_placements_at_level(emitter, schedule, ds.nest_level,
                                      group, loop_vars, tile_sizes, dim_totals,
                                      batch, loaded, gvar, group_nodes)

    # Emit pre-chain nodes (inside sequential loop)
    _emit_nodes(emitter, filtered_pre, group, schedule,
                loop_vars, tile_sizes, dim_totals,
                batch, loaded, gvar)

    # Emit accumulator nodes (inside sequential loop)
    # Check REDUCTION_ACCUMULATE for body-phase template overrides (e.g., MEAN → SUM)
    for node in acc_nodes:
        entry = COMPUTE_TABLE.get(node.op_type)
        if entry is None:
            continue

        if node.op_type == OpType.MATMUL:
            _emit_matmul(emitter, node, group, schedule,
                         loop_vars, tile_sizes, dim_totals,
                         batch, loaded, gvar)
        else:
            num_inputs, template = entry
            # Use body_template from REDUCTION_ACCUMULATE if available
            red_acc = REDUCTION_ACCUMULATE.get(node.op_type)
            if red_acc:
                template = red_acc['body_template']
            ivars = []
            for inp in node.inputs[:num_inputs]:
                ivar = _resolve_input(emitter, inp, node, group,
                                      loop_vars, tile_sizes, dim_totals,
                                      batch, loaded, gvar, schedule)
                ivars.append(ivar)
            rv = f"v_{node.id}"
            emitter._p_compute(rv, template, ivars)
            gvar[node.id] = rv

        # Accumulate: PSUM uses += (hardware accumulator), SBUF uses tensor_tensor
        partial = gvar[node.id]
        if acc_spec['type'] == 'psum':
            emitter._line(f"{acc_var} += {partial}")
        else:
            acc_slice = f"0:{par_tile}, 0:{acc_free}"
            emitter._p_accum(acc_var, partial, slice_assign=acc_slice)

    # Close inner body loops (interleaved pattern)
    for has_loop in reversed(inner_body_loops):
        if has_loop:
            emitter._out()

    # Close sequential loop
    if seq_has_loop:
        emitter._out()

    # === DRAIN PHASE ===
    # The accumulator now holds the final result.
    # Apply drain-phase normalization if needed (e.g., MEAN → SUM / total_count)
    red_acc = REDUCTION_ACCUMULATE.get(acc_node.op_type) if acc_node else None
    if red_acc and red_acc.get('drain_expr'):
        total_count = dim_totals.get(seq_ds.name, seq_ds.size)
        scale = 1.0 / total_count
        drain_expr = red_acc['drain_expr'].format(acc=acc_var, scale=scale)
        emitter._line(f"{acc_var} = {drain_expr}")

    drain_var = f"drained_{acc_node.id}"
    if acc_spec['type'] == 'psum':
        emitter._line(f"{drain_var} = nl.copy({acc_var}, dtype=nl.float16)")
    else:
        drain_var = acc_var
    gvar[acc_node.id] = drain_var

    # Clear loaded cache — post-chain may need different tile sizes
    # (e.g., full-row loads instead of K-tiled loads)
    drain_loaded = {}

    # Open inner spatial loops (after sequential dim) for drain/store —
    # only for non-interleaved (standard ordering with K innermost).
    # For interleaved, the inner spatial was already inside K loop body.
    inner_loops = []
    if not interleaved:
        past_seq = False
        for ds in core_dims:
            if ds is seq_ds:
                past_seq = True
                continue
            if not past_seq:
                continue
            lv = f"i_{ds.name.lower()}"
            loop_vars[ds.name] = lv
            ts = tile_sizes[ds.name]
            n_iters = max(1, math.ceil(ds.size / ts))
            if n_iters > 1:
                emitter._p_loop(lv, 0, ds.size, ts,
                                seq=(ds.iteration == 'sequential'))
                inner_loops.append(True)
            else:
                emitter._line(f"{lv} = 0")
                inner_loops.append(False)

    # For post-nodes: the sequential dim is no longer iterated.
    # Remove it from loop_vars so loads don't reference it.
    # Post-chain nodes need full-extent loads on the sequential axis.
    drain_loop_vars = dict(loop_vars)
    drain_loop_vars.pop(seq_ds.name, None)

    # For drain: tile_sizes for the sequential dim should be the full extent
    drain_tile_sizes = dict(tile_sizes)
    drain_tile_sizes[seq_ds.name] = seq_ds.size

    # Emit post-chain nodes (drain phase)
    _emit_nodes(emitter, post_nodes, group, schedule,
                drain_loop_vars, drain_tile_sizes, dim_totals,
                batch, drain_loaded, gvar)

    # Store external outputs
    for node in group_topo:
        if node.id in ext_output_ids and node.id in emitter.hbm_bufs and node.id in gvar:
            obp = emitter._bp(batch, node.shape)
            sl = _build_store_slice(node, schedule, drain_loop_vars,
                                    drain_tile_sizes, dim_totals,
                                    obp, group.dims)
            emitter._p_store(emitter.hbm_bufs[node.id], sl, gvar[node.id])

    # Close inner spatial loops (non-interleaved drain)
    for has_loop in reversed(inner_loops):
        if has_loop:
            emitter._out()

    # Close outer spatial loops
    for ds, has_loop in reversed(open_loops):
        if has_loop:
            emitter._out()

    emitter._line()
    emitter._close_batch(batch)
    return True
