"""
Partitioner for STEP.

Groups the graph into fusion groups by cost-based, dimension-aware grouping
and produces FusionGroup objects with dimension analysis and an initial
schedule.
"""

import math
from dataclasses import dataclass, field
from typing import List, Dict, Set, Tuple, Optional, Any

from .ir.graph import Graph, Node, OpType, ELEMENTWISE_OPS, REDUCTION_OPS, STRUCTURAL_OPS, HEAVY_OPS
from .analysis.dimensions import DimInfo, DimRole, analyze_group_dims, overlay_dispatch_dims
from .analysis.liveness import find_external_inputs, find_external_outputs, find_fused_edges
from .analysis.fusion import find_fusion_groups, tensor_bytes
from .schedule.types import Schedule
from .schedule.optimizer import optimize_schedule
from .schedule.hardware import PMAX, BLOCK_M, BLOCK_N, TILE_M, TILE_N, SBUF_BUDGET, dtype_bytes


@dataclass
class FusionGroup:
    """A group of operations compiled as one loop nest, with its dimension analysis and schedule."""
    nodes: List[Node] = field(default_factory=list)
    dims: Dict[str, DimInfo] = field(default_factory=dict)
    external_inputs: List[Node] = field(default_factory=list)
    external_outputs: List[Node] = field(default_factory=list)
    fused_edges: Set[Tuple[int, int]] = field(default_factory=set)
    batch_dims: List[DimInfo] = field(default_factory=list)
    schedule: Optional[Schedule] = None
    graph: Optional[Graph] = None  # Reference to parent graph
    # Optional metadata (None when unused)
    mask_info: Optional[Dict[str, Any]] = None         # From region_intent
    tile_validity_map: Optional[Any] = None            # Computed by sparsity analysis
    dispatch_info: Optional[Dict[str, Any]] = None     # From region_intent
    recurrence_info: Optional[Dict[str, Any]] = None   # STACK-anchored carry loop
    overlap_result: Optional[Any] = None               # Overlapping exploration result

    @property
    def has_contractions(self) -> bool:
        return any(d.role == DimRole.CONTRACTION for d in self.dims.values())

    @property
    def has_reductions(self) -> bool:
        return any(d.role == DimRole.REDUCTION for d in self.dims.values())

    @property
    def has_matmul(self) -> bool:
        return any(n.op_type == OpType.MATMUL for n in self.nodes)

    @property
    def has_softmax(self) -> bool:
        return any(n.op_type == OpType.SOFTMAX for n in self.nodes)

    @property
    def matmul_nodes(self) -> List[Node]:
        return [n for n in self.nodes if n.op_type == OpType.MATMUL]

    @property
    def num_matmuls(self) -> int:
        return len(self.matmul_nodes)

    @property
    def sequential_dims(self) -> List[str]:
        return [d.name for d in self.dims.values() if d.iteration == 'sequential']


def partition_graph(graph: Graph, intents: dict = None) -> List[FusionGroup]:
    """Partition a graph into fusion groups with optimized schedules.

    Pipeline:
    0. Check for recurrence pattern (STACK-anchored carry loops)
    1. Find fusion groups (cost-based greedy)
    2. For each group: analyze dimensions, find operands, optimize schedule
    """
    intents = intents or {}

    # Detect recurrence (STACK with carry edges across iterations)
    recurrence = _detect_recurrence(graph)
    if recurrence is not None:
        ri = recurrence.recurrence_info
        precompute_ids = ri.get('precompute_node_ids', set())
        recurrence_all_ids = {n.id for n in recurrence.nodes} | {ri['stack_node'].id}

        # Check for pre-recurrence and post-recurrence nodes
        # These are nodes NOT in the recurrence group but in the graph
        topo = graph.topological_sort()
        pre_nodes = []
        post_nodes = []
        stack_seen = False
        for n in topo:
            if n.is_input() or n.op_type == OpType.CONSTANT:
                continue
            if n.id in recurrence_all_ids and n.id not in precompute_ids:
                stack_seen = (n.id == ri['stack_node'].id) or stack_seen
                continue
            if n.id in precompute_ids:
                pre_nodes.append(n)
            elif not stack_seen:
                pre_nodes.append(n)
            else:
                post_nodes.append(n)

        # Strip pre-compute nodes from recurrence group's node list
        if precompute_ids:
            recurrence.nodes = [n for n in recurrence.nodes
                                if n.id not in precompute_ids]

        result = []
        # Build pre-recurrence groups (e.g., input matmul)
        # Each connected set of pre-nodes forms one group
        if pre_nodes:
            result.append(_build_group(pre_nodes, graph, intents))
        result.append(recurrence)
        # Build post-recurrence groups (e.g., output matmul)
        if post_nodes:
            result.append(_build_group(post_nodes, graph, intents))
        return result

    # Find fusion groups
    raw_groups = find_fusion_groups(graph)

    # Build FusionGroup objects with analysis
    result = []
    for nodes in raw_groups:
        group = _build_group(nodes, graph, intents)
        result.append(group)

    # Detect streaming fusion opportunities
    result = _detect_streaming(result, graph, intents)

    # Absorb trivial structural groups into streaming groups
    result = _absorb_structural_into_streaming(result, graph)

    # Detect merged matmul opportunities (shared-LHS matmul pairs)
    result = _detect_merged_matmul(result, graph, intents)

    # Detect tile-fused streaming (merged-matmul → contraction)
    result = _detect_tile_fused(result, graph, intents)

    # Apply overlap-aware group splitting (if requested)
    max_overlap = intents.get('max_overlap_depth', None)
    if max_overlap is not None and max_overlap >= 1:
        result = _apply_overlap_splitting(result, graph, intents, max_overlap)

    return result


def _build_group(nodes: List[Node], graph: Graph, intents: dict) -> FusionGroup:
    """Build a FusionGroup with dimension analysis and optimized schedule."""
    node_ids = {n.id for n in nodes}

    # Analyze dimensions
    dims = analyze_group_dims(nodes)

    # Detect streaming within a single group: 2+ matmuls with reduction ops
    # between them indicate online reduction (e.g., attention pattern).
    # Mark the appropriate dimension as STREAMING.
    dims = _detect_intra_group_streaming(nodes, dims)

    # Detect dispatch intent and overlay indirect dims
    dispatch_info = _detect_dispatch_intent(nodes)
    if dispatch_info:
        dims = overlay_dispatch_dims(dims, dispatch_info)

    # Detect mask intent
    mask_info = _detect_mask_intent(nodes)

    # Find external inputs/outputs
    ext_inputs = find_external_inputs(nodes, node_ids)
    ext_outputs = find_external_outputs(nodes, graph)
    fused_edges = find_fused_edges(nodes)

    # Separate batch dims
    batch_dims = [d for d in dims.values() if d.role == DimRole.BATCH]

    group = FusionGroup(
        nodes=nodes,
        dims=dims,
        external_inputs=ext_inputs,
        external_outputs=ext_outputs,
        fused_edges=fused_edges,
        batch_dims=batch_dims,
        graph=graph,
        mask_info=mask_info,
        dispatch_info=dispatch_info,
    )

    # Build operand specs for optimizer
    operands = _build_operand_specs(group, dims)

    # Optimize schedule (pass mask_info for sparsity-aware cost estimation)
    has_contraction = group.has_contractions
    group.schedule = optimize_schedule(dims, operands, has_contraction,
                                       mask_info=mask_info)

    return group


def _detect_intra_group_streaming(nodes: List[Node], dims: Dict[str, 'DimInfo']) -> Dict[str, 'DimInfo']:
    """Detect streaming pattern within a single fused group.

    When a group has 2+ matmuls with reduction ops between them (decomposed
    softmax), the shared dimension should be STREAMING. This enables online
    reduction emission instead of materializing the full scores matrix.

    The streaming dimension is the contraction dim of the downstream matmul
    that appears as a spatial dim of the upstream matmul.
    """
    from .ir.graph import OpType
    matmuls = [n for n in nodes if n.op_type == OpType.MATMUL]
    if len(matmuls) < 2:
        return dims

    # Check for reduction ops between matmuls (decomposed softmax)
    reduction_ops = {OpType.MAX_REDUCE, OpType.SUM, OpType.MEAN, OpType.MIN_REDUCE}
    has_reductions = any(n.op_type in reduction_ops for n in nodes)
    if not has_reductions:
        return dims

    # Build dependency graph within the group to verify streaming connectivity.
    # The reduction must sit ON the path from mm1 to mm2 (i.e., mm1→...→reduction→...→mm2).
    # Independent matmuls + reductions (like Q_proj, K_proj, V_proj + RMSNorm MEAN)
    # should NOT trigger streaming.
    node_ids = {n.id for n in nodes}

    def _reachable_in_group(start_id, target_id):
        """BFS within group nodes to check if target is reachable from start."""
        visited = set()
        queue = [start_id]
        while queue:
            nid = queue.pop(0)
            if nid == target_id:
                return True
            if nid in visited:
                continue
            visited.add(nid)
            # Find nodes in the group that consume this node's output
            for n in nodes:
                if nid in {inp.id for inp in n.inputs} and n.id in node_ids:
                    queue.append(n.id)
        return False

    # Try each pair of matmuls to find a valid streaming pattern:
    # mm1 → reduction_chain → mm2 (with reductions on the path)
    found_pair = None
    for i, mm1 in enumerate(matmuls):
        for mm2 in matmuls[i+1:]:
            # Check if mm2 is reachable from mm1 through in-group nodes
            if not _reachable_in_group(mm1.id, mm2.id):
                continue
            # Check if there's a reduction on the path from mm1 to mm2
            for rn in nodes:
                if rn.op_type not in reduction_ops:
                    continue
                if _reachable_in_group(mm1.id, rn.id) and _reachable_in_group(rn.id, mm2.id):
                    found_pair = (mm1, mm2)
                    break
            if found_pair:
                break
        if found_pair:
            break

    if not found_pair:
        return dims

    mm1, mm2 = found_pair
    # mm1: Q @ K^T -> (M, Kstream)
    # mm2: weights @ V -> (M, N_out)
    # Kstream = mm1.shape[-1] (scores' column dimension)
    # This should also appear as mm2's contraction dim (mm2.inputs[0].shape[-1])
    kstream_size = mm1.shape[-1]

    # Verify: mm2's contraction dim matches kstream
    mm2_k = mm2.inputs[0].shape[-1] if len(mm2.inputs) >= 2 else 0
    if mm2_k != kstream_size:
        return dims

    # Find and mark the streaming dimension in dims.
    # It may appear as SPATIAL or CONTRACTION in the merged analysis.
    for name, d in dims.items():
        if d.size == kstream_size and d.role != DimRole.BATCH:
            dims[name] = DimInfo(
                name=d.name, size=d.size, role=DimRole.STREAMING,
                iteration='sequential', access=d.access,
                schedule_input=d.schedule_input, count_input=d.count_input,
                max_iterations=d.max_iterations,
            )
            break

    return dims


def _detect_recurrence(graph: Graph) -> Optional[FusionGroup]:
    """Detect STACK-anchored recurrence with carry edges.

    Pattern: STACK(SUM_0, SUM_1, ..., SUM_{L-1}) where each SUM_t computes
    one timestep of a recurrence. The carry edge is an ADD node from timestep t
    that feeds into a MUL in timestep t+1.

    Returns a single FusionGroup with recurrence_info metadata, or None.
    """
    # Find STACK nodes with L>1 SUM inputs
    stack_nodes = [n for n in graph.nodes if n.op_type == OpType.STACK]
    if not stack_nodes:
        return None

    for stack in stack_nodes:
        L = len(stack.inputs)
        if L < 2:
            continue
        if not all(inp.op_type == OpType.SUM for inp in stack.inputs):
            continue

        # Collect t0 subgraph (backward from SUM_0)
        def collect_subgraph(root):
            visited = set()
            nodes_found = []
            def walk(n):
                if n.id in visited:
                    return
                visited.add(n.id)
                if n.op_type in (OpType.INPUT, OpType.CONSTANT):
                    return
                nodes_found.append(n)
                for inp in n.inputs:
                    walk(inp)
            walk(root)
            return visited, nodes_found

        t0_ids, t0_nodes = collect_subgraph(stack.inputs[0])

        # Collect t1 subgraph, STOPPING at t0 nodes (to find carry)
        def collect_exclusive(root, stop_ids):
            """Collect nodes from root, stopping at stop_ids boundaries."""
            visited = set()
            nodes_found = []
            carry_candidates = []
            def walk(n):
                if n.id in visited:
                    return
                visited.add(n.id)
                if n.op_type in (OpType.INPUT, OpType.CONSTANT):
                    return
                if n.id in stop_ids:
                    carry_candidates.append(n)
                    return  # Don't descend into previous iteration
                nodes_found.append(n)
                for inp in n.inputs:
                    walk(inp)
            walk(root)
            return visited, nodes_found, carry_candidates

        t1_ids, t1_nodes, carry_candidates = collect_exclusive(
            stack.inputs[1], t0_ids)

        if not carry_candidates:
            continue

        carry_node = carry_candidates[0]

        # Identify timestep-indexed inputs (SELECT nodes)
        # and loop-invariant inputs (VIEW of INPUT without SELECT)
        timestep_inputs = {}
        loop_invariant_inputs = {}
        # Pre-computed intermediates: non-INPUT nodes that are SELECT'd
        # per timestep (e.g., x_inner = matmul(x, W_in.T); x_inner[:, t])
        precomputed_inputs = {}
        # Nodes that belong to pre-computation (not part of recurrence body)
        precompute_node_ids = set()

        for n in t0_nodes:
            if n.op_type == OpType.SELECT:
                src = n.inputs[0]
                if src.op_type == OpType.INPUT:
                    timestep_inputs[src.name] = {
                        'node': src, 'shape': src.shape,
                    }
                else:
                    # Pre-computed intermediate (e.g., MATMUL result)
                    # Treat as a timestep input that needs pre-computation
                    key = f"_precomputed_{src.id}"
                    precomputed_inputs[key] = {
                        'node': src, 'shape': src.shape,
                        'select_node': n,
                    }
                    # Collect all nodes in the pre-computation subgraph
                    def _collect_precompute(node):
                        if node.id in precompute_node_ids:
                            return
                        if node.op_type in (OpType.INPUT, OpType.CONSTANT):
                            return
                        precompute_node_ids.add(node.id)
                        for inp in node.inputs:
                            _collect_precompute(inp)
                    _collect_precompute(src)
            elif n.op_type == OpType.VIEW:
                src = n.inputs[0]
                if src.op_type == OpType.INPUT and src.name not in timestep_inputs:
                    loop_invariant_inputs[src.name] = src
                elif src.op_type == OpType.SELECT:
                    # VIEW(SELECT(X)) — check if X is INPUT or pre-computed
                    sel_src = src.inputs[0]
                    if sel_src.op_type != OpType.INPUT and sel_src.id not in precomputed_inputs:
                        key = f"_precomputed_{sel_src.id}"
                        if key not in precomputed_inputs:
                            precomputed_inputs[key] = {
                                'node': sel_src, 'shape': sel_src.shape,
                                'select_node': src,
                            }
                            def _collect_precompute2(node):
                                if node.id in precompute_node_ids:
                                    return
                                if node.op_type in (OpType.INPUT, OpType.CONSTANT):
                                    return
                                precompute_node_ids.add(node.id)
                                for inp in node.inputs:
                                    _collect_precompute2(inp)
                            _collect_precompute2(sel_src)

        for name in timestep_inputs:
            loop_invariant_inputs.pop(name, None)

        # Determine shapes
        carry_shape = carry_node.shape
        output_shape = stack.shape

        # Compute body from t0: non-SELECT/VIEW nodes in topo order,
        # EXCLUDING pre-computation nodes (those are emitted separately)
        compute_nodes = [n for n in t0_nodes
                         if n.op_type not in (OpType.SELECT, OpType.VIEW)
                         and n.id not in precompute_node_ids]

        # Collect ALL nodes across all timesteps + STACK
        all_nodes = []
        all_ids = set()
        for t_sum in stack.inputs:
            _, t_nodes = collect_subgraph(t_sum)
            for n in t_nodes:
                if n.id not in all_ids:
                    all_ids.add(n.id)
                    all_nodes.append(n)
        all_nodes.append(stack)

        # Build FusionGroup
        ext_inputs = find_external_inputs(all_nodes, all_ids | {stack.id})
        ext_outputs = [stack]

        group = FusionGroup(
            nodes=all_nodes,
            dims={},
            external_inputs=ext_inputs,
            external_outputs=ext_outputs,
            fused_edges=set(),
            batch_dims=[],
            graph=graph,
        )
        group.recurrence_info = {
            'L': L,
            'carry_node': carry_node,
            'carry_shape': carry_shape,
            'output_shape': output_shape,
            'timestep_inputs': timestep_inputs,
            'loop_invariant_inputs': loop_invariant_inputs,
            'precomputed_inputs': precomputed_inputs,
            'precompute_node_ids': precompute_node_ids,
            'compute_nodes': compute_nodes,
            'stack_node': stack,
            't0_nodes': t0_nodes,
            't0_ids': t0_ids,
        }
        return group

    return None


def _detect_dispatch_intent(nodes: List[Node]) -> Optional[Dict[str, Any]]:
    """Detect dispatch from region_intent or node metadata (block_sparse_info)."""
    # Check region_intent (from dispatch() context manager)
    for node in nodes:
        if node.region_intent and node.region_intent.get('dispatch'):
            return {
                'dispatch_mode': node.region_intent.get('dispatch_mode', 'gather'),
                'tile_map': node.region_intent.get('tile_map'),
                'counts': node.region_intent.get('counts'),
            }
    # Check block_sparse_info on MATMUL nodes (from block_sparse_matmul tracing)
    for node in nodes:
        bsi = getattr(node, 'block_sparse_info', None)
        if node.op_type == OpType.MATMUL and bsi:
            return {
                'dispatch_mode': 'gather',
                'tile_map': bsi['schedule_name'],
                'counts': bsi['counts_name'],
                'max_iterations': bsi['k_blocks'],
            }
    # Check MASK_APPLY with BlockTopKMask (from bucketed attention tracing)
    for node in nodes:
        mask_adapter = getattr(node, 'mask_adapter', None)
        if node.op_type == OpType.MASK_APPLY and mask_adapter is not None:
            mask_type = getattr(mask_adapter, 'mask_type', '')
            if mask_type == 'block_topk':
                # Extract schedule/counts from mask_adapter
                k_blocks = getattr(mask_adapter, 'k_blocks', None)
                schedule_node = node.inputs[1] if len(node.inputs) > 1 else None
                counts_node = node.inputs[2] if len(node.inputs) > 2 else None
                score_mask_node = node.inputs[3] if len(node.inputs) > 3 else None
                return {
                    'dispatch_mode': 'gather',
                    'tile_map': schedule_node.name if schedule_node else None,
                    'counts': counts_node.name if counts_node else None,
                    'max_iterations': k_blocks,
                    'score_mask': score_mask_node.name if score_mask_node else None,
                    'variable_length': getattr(mask_adapter, 'variable_length', False),
                }
    return None


def _detect_mask_intent(nodes: List[Node]) -> Optional[Dict[str, Any]]:
    """Detect mask region_intent from nodes."""
    for node in nodes:
        if node.region_intent and node.region_intent.get('mask'):
            mask_type = node.region_intent['mask']
            info = {'mask_type': mask_type}
            # Copy mask-specific parameters
            for key in ('window_size', 'bandwidth', 'block_mask', 'block_size',
                        'active_indices', 'num_active'):
                if key in node.region_intent:
                    info[key] = node.region_intent[key]
            return info
    return None


def _build_operand_specs(group: FusionGroup, dims: Dict[str, DimInfo]) -> List[Dict]:
    """Build operand specifications for the schedule optimizer."""
    operands = []
    node_ids = {n.id for n in group.nodes}
    fused_ids = {pid for pid, cid in group.fused_edges}

    for node in group.nodes:
        for inp in node.inputs:
            is_fused = (inp.id, node.id) in group.fused_edges
            inp_dims = _infer_operand_dims(inp, dims)
            axis_map = _build_axis_map(inp, node, dims)

            def make_bytes_fn(shape, dt):
                def fn(tile_config):
                    return _compute_block_bytes(shape, dt, dims, tile_config)
                return fn

            operands.append({
                'producer_id': inp.id,
                'consumer_id': node.id,
                'dims': inp_dims,
                'block_bytes_fn': make_bytes_fn(inp.shape, inp.dtype),
                'block_bytes': tensor_bytes(inp.shape, inp.dtype),
                'is_fused': is_fused,
                'axis_map': axis_map,
            })

    return operands


def _build_axis_map(node: Node, consumer: Node, dims: Dict[str, DimInfo]) -> Dict[str, int]:
    """Map schedule dim names to tensor axis indices for this operand.

    For matmul consumers: positional (LHS gets M:-2,K:-1; RHS gets K:-2,N:-1).
    For all others: match dims to axes by size, first-match priority.
    """
    shape = node.shape
    ndim = len(shape)
    if ndim == 0:
        return {}

    axis_map = {}

    # Matmul consumer: use structural position
    if consumer.op_type == OpType.MATMUL and len(consumer.inputs) >= 2:
        is_lhs = (node.id == consumer.inputs[0].id)
        if ndim >= 2:
            if is_lhs:
                axis_map['M'] = -2
                axis_map['K'] = -1
            else:
                axis_map['K'] = -2
                axis_map['N'] = -1
        for i in range(ndim - 2):
            bname = f'b{i}'
            if bname in dims:
                axis_map[bname] = i - ndim
        return axis_map

    # Non-matmul consumer: match dims to axes by size
    core_dims = [(name, info) for name, info in dims.items()
                 if info.role != DimRole.BATCH]
    used_axes = set()
    for dim_name, dim_info in core_dims:
        for ax in [-2, -1]:
            if ax in used_axes:
                continue
            idx = ndim + ax
            if 0 <= idx < ndim and shape[idx] == dim_info.size and shape[idx] > 1:
                axis_map[dim_name] = ax
                used_axes.add(ax)
                break

    # 1D tensors: try matching to axis -1
    if ndim == 1:
        for dim_name, dim_info in core_dims:
            if dim_info.size == shape[0] and shape[0] > 1:
                axis_map[dim_name] = -1
                break

    # Batch dims
    for i in range(max(0, ndim - 2)):
        bname = f'b{i}'
        if bname in dims and shape[i] > 1:
            axis_map[bname] = i - ndim

    return axis_map


def _infer_operand_dims(node: Node, dims: Dict[str, DimInfo]) -> Set[str]:
    """Infer which schedule dimensions an operand depends on."""
    dep_dims = set()
    ndim = len(node.shape)

    for dim_name, dim_info in dims.items():
        if dim_info.role == DimRole.BATCH:
            if ndim > 2:
                dep_dims.add(dim_name)
        elif dim_name in ('M', 'N', 'K'):
            # Check if this operand has this dimension
            if dim_name == 'M' and ndim >= 2 and node.shape[-2] == dim_info.size:
                dep_dims.add('M')
            elif dim_name == 'N' and ndim >= 1 and node.shape[-1] == dim_info.size:
                dep_dims.add('N')
            elif dim_name == 'K':
                # K appears in matmul inputs
                if ndim >= 2 and (node.shape[-1] == dim_info.size or node.shape[-2] == dim_info.size):
                    dep_dims.add('K')
        else:
            # Generic dimension matching by size
            for s in node.shape:
                if s == dim_info.size and dim_name not in dep_dims:
                    dep_dims.add(dim_name)
                    break

    return dep_dims


def _compute_block_bytes(shape: Tuple[int, ...], dtype: str,
                        dims: Dict[str, DimInfo],
                        tile_config: Dict[str, int]) -> int:
    """Compute bytes for a tile block given the current tiling."""
    if not shape:
        return dtype_bytes(dtype)

    tile_shape = list(shape)
    ndim = len(shape)

    # Replace each dimension with its tile size if tiled
    for dim_name, tile_size in tile_config.items():
        dim_info = dims.get(dim_name)
        if dim_info is None:
            continue
        # Match dimension by name→position mapping
        if dim_name == 'M' and ndim >= 2 and shape[-2] == dim_info.size:
            tile_shape[-2] = min(tile_size, shape[-2])
        elif dim_name == 'N' and ndim >= 1 and shape[-1] == dim_info.size:
            tile_shape[-1] = min(tile_size, shape[-1])
        elif dim_name == 'K':
            for i in range(ndim):
                if shape[i] == dim_info.size:
                    tile_shape[i] = min(tile_size, shape[i])
                    break

    return math.prod(tile_shape) * dtype_bytes(dtype)


def _detect_merged_matmul(groups: List[FusionGroup], graph: Graph,
                          intents: dict) -> List[FusionGroup]:
    """Detect and merge contraction groups that share the same LHS.

    Generic pattern: when two matmul groups share a common LHS input
    (directly or through the same HBM buffer), they can be merged into
    one group with shared LHS preload and fused epilogue. This eliminates
    one HBM write+read of the intermediate result.

    Example: gate = LHS @ W_gate.T, up = LHS @ W_up.T → merged into one
    group that preloads LHS once, computes both, fuses epilogue.
    """
    if len(groups) < 2:
        return groups

    # Build map: for each contraction group, find its matmul node and LHS input
    group_mm_info = {}  # group_index -> (matmul_node, lhs_external_id)
    for gi, g in enumerate(groups):
        if not g.has_contractions:
            continue
        matmuls = [n for n in g.nodes if n.op_type == OpType.MATMUL]
        if len(matmuls) != 1:
            continue  # Already multi-matmul or no matmul
        mm = matmuls[0]
        lhs = mm.inputs[0]
        # Trace through VIEW/TRANSPOSE to find the actual source
        src = lhs
        while src.op_type in (OpType.VIEW, OpType.TRANSPOSE) and src.inputs:
            src = src.inputs[0]
        group_mm_info[gi] = (mm, src.id)

    # Find pairs of contraction groups sharing the same LHS source
    from collections import defaultdict
    lhs_groups = defaultdict(list)
    for gi, (mm, lhs_id) in group_mm_info.items():
        lhs_groups[lhs_id].append(gi)

    # Merge groups sharing the same LHS (supports 2+ matmuls)
    merged_indices = set()
    merge_map = {}  # gi -> merged_group
    for lhs_id, gi_list in lhs_groups.items():
        if len(gi_list) < 2:
            continue

        # Validate all groups in the set are independent (no cross-dependencies)
        all_id_sets = {gi: {n.id for n in groups[gi].nodes} for gi in gi_list}
        all_mms = {gi: group_mm_info[gi][0] for gi in gi_list}

        # Check LHS shape consistency and group by RHS N-dimension
        ref_lhs_shape = all_mms[gi_list[0]].inputs[0].shape[-2:]
        # Group by output N-dimension (RHS rows) so merged matmul tiles correctly
        n_dim_groups = defaultdict(list)
        for gi in gi_list:
            mm = all_mms[gi]
            if mm.inputs[0].shape[-2:] != ref_lhs_shape:
                continue  # Different LHS shape — skip
            rhs_n = mm.shape[-1]  # Output N dimension
            n_dim_groups[rhs_n].append(gi)
        # Pick the largest group with same N-dim (or all if same)
        gi_list = max(n_dim_groups.values(), key=len) if n_dim_groups else []
        if len(gi_list) < 2:
            continue
        valid = []
        for gi in gi_list:
            mm = all_mms[gi]
            # Check no cross-dependencies between this group and others
            mm_input_ids = {inp.id for inp in mm.inputs}
            independent = True
            for gj in gi_list:
                if gj == gi:
                    continue
                if mm_input_ids & all_id_sets[gj]:
                    independent = False
                    break
            if independent:
                valid.append(gi)

        if len(valid) < 2:
            continue

        # Shared LHS justifies merge (saves N-1 LHS preloads)

        # Merge all valid groups
        merged_nodes = []
        for gi in valid:
            merged_nodes.extend(groups[gi].nodes)
        merged_group = _build_group(merged_nodes, graph, intents)
        merged_group._merged_matmul = True
        for gi in valid:
            merged_indices.add(gi)
        merge_map[min(valid)] = merged_group

    if not merged_indices:
        return groups

    # Rebuild group list, replacing merged pairs
    result = []
    for gi, g in enumerate(groups):
        if gi in merged_indices:
            if gi in merge_map:
                result.append(merge_map[gi])
            # the second group of a merged pair is skipped
        else:
            result.append(g)

    return result


def _apply_overlap_splitting(groups: List[FusionGroup], graph: Graph,
                              intents: dict, max_stages: int) -> List[FusionGroup]:
    """Split fusion groups to limit overlap depth (pipeline stages per group).

    When max_stages is small (e.g., 1-2), groups are split into smaller sub-groups,
    each emitted as a separate loop nest with HBM intermediates between them.
    This gives the compiler explicit control over overlap depth:
      - max_stages=1 → each op in its own group (d=1, fully sequential)
      - max_stages=2 → pairs of ops per group (d=2)
      - max_stages=999 → no splitting (d=max, fully fused)

    The splitting respects data dependencies: sub-groups are ordered topologically,
    and intermediate results are materialized to HBM between sub-groups.
    """
    from .codegen.nki_ops import ENGINE_ASSIGNMENT

    result = []
    for group in groups:
        # Skip special groups (streaming, dispatch, recurrence)
        is_streaming = any(d.role == DimRole.STREAMING for d in group.dims.values())
        if is_streaming or group.dispatch_info or getattr(group, 'recurrence_info', None):
            result.append(group)
            continue

        # Count compute stages (non-INPUT, non-CONSTANT, non-STRUCTURAL)
        compute_nodes = [n for n in group.nodes
                        if n.op_type not in (OpType.INPUT, OpType.CONSTANT)
                        and n.op_type not in STRUCTURAL_OPS]

        if len(compute_nodes) <= max_stages:
            # Group already within limit
            result.append(group)
            continue

        # Split compute nodes into chunks of max_stages
        # Respect topological ordering (compute_nodes are already topo-sorted
        # because group.nodes comes from find_fusion_groups which preserves topo order)
        chunks = []
        for i in range(0, len(compute_nodes), max_stages):
            chunks.append(compute_nodes[i:i + max_stages])

        # Build sub-groups from chunks
        for chunk in chunks:
            # Include structural ops (VIEW, SLICE, etc.) that connect to chunk nodes
            chunk_ids = {n.id for n in chunk}
            sub_nodes = list(chunk)

            # Add structural ops whose outputs feed into this chunk
            for n in group.nodes:
                if n.op_type in STRUCTURAL_OPS and n.id not in chunk_ids:
                    for consumer_node in chunk:
                        if n in consumer_node.inputs:
                            sub_nodes.append(n)
                            chunk_ids.add(n.id)
                            break

            # Add input nodes referenced by this chunk
            for n in chunk:
                for inp in n.inputs:
                    if inp.is_input() and inp.id not in chunk_ids:
                        sub_nodes.append(inp)
                        chunk_ids.add(inp.id)

            # Build sub-group with analysis
            try:
                sub_group = _build_group(sub_nodes, graph, intents)
                result.append(sub_group)
            except Exception:
                # If sub-group analysis fails, keep original
                result.append(group)
                break

    return result


def _detect_tile_fused(groups: List[FusionGroup], graph: Graph,
                       intents: dict) -> List[FusionGroup]:
    """Detect produce-consume tile-fused patterns between groups.

    Generic pattern: a merged-matmul group (N matmuls sharing LHS with
    elementwise epilogue) produces an intermediate consumed as the LHS
    of a downstream contraction group. Fusing them eliminates the HBM
    round-trip for the intermediate by keeping it in SBUF.

    The intermediate's dimension (produce N-dim) becomes the streaming
    dimension, chunked so that produce outputs stay in SBUF and are
    consumed before the next chunk.
    """
    if len(groups) < 2:
        return groups

    def _trace_src(n):
        while n.op_type in (OpType.VIEW, OpType.TRANSPOSE) and n.inputs:
            n = n.inputs[0]
        return n

    merged_set = set()
    merge_map = {}

    for i, g_prod in enumerate(groups):
        if i in merged_set:
            continue
        if not getattr(g_prod, '_merged_matmul', False):
            continue

        prod_output_ids = {n.id for n in g_prod.external_outputs}

        for j, g_cons in enumerate(groups):
            if j <= i or j in merged_set:
                continue
            if not g_cons.has_contractions:
                continue
            # Must be a single-matmul contraction
            cons_matmuls = [n for n in g_cons.nodes if n.op_type == OpType.MATMUL]
            if len(cons_matmuls) != 1:
                continue

            cons_input_ids = {inp.id for inp in g_cons.external_inputs}
            shared = prod_output_ids & cons_input_ids
            if not shared:
                continue

            # Verify shared edge is the consume matmul's LHS
            cons_mm = cons_matmuls[0]
            lhs_src = _trace_src(cons_mm.inputs[0])
            if lhs_src.id not in shared:
                continue

            # Verify produce output N-dim matches consume K-dim
            prod_matmuls = [n for n in g_prod.nodes if n.op_type == OpType.MATMUL]
            if not prod_matmuls:
                continue
            prod_N = prod_matmuls[0].shape[-1]
            cons_K = cons_mm.inputs[0].shape[-1]
            if prod_N != cons_K:
                continue

            # Size check: only worth fusing if intermediate is large
            if prod_N < 2 * PMAX:
                continue

            # Cost check: tile-fused streaming uses sequential chunks,
            # which hurts when there are many M-blocks × batches.
            # Only tile-fuse when total sequential work per batch is small.
            M_prod = prod_matmuls[0].shape[-2]
            batch_shape = prod_matmuls[0].shape[:-2]
            B = 1
            for d in batch_shape:
                if d > 1:
                    B *= d
            n_bm = max(1, M_prod // PMAX)
            n_chunks = max(1, (prod_N // PMAX) // 8)  # 8 I-subs per chunk
            # Skip if too many M-blocks per batch (sequential overhead dominates)
            if n_bm * B > 4:
                continue

            # Merge both groups
            all_nodes = g_prod.nodes + g_cons.nodes
            merged = _build_group(all_nodes, graph, intents)
            merged._tile_fused = True
            merged._merged_matmul = True

            merged_set.add(i)
            merged_set.add(j)
            merge_map[i] = merged
            break  # One merge per producer

    if not merged_set:
        return groups

    result = []
    for gi, g in enumerate(groups):
        if gi in merged_set:
            if gi in merge_map:
                result.append(merge_map[gi])
        else:
            result.append(g)
    return result


def _detect_streaming(groups: List[FusionGroup], graph: Graph,
                     intents: dict) -> List[FusionGroup]:
    """Detect streaming fusion opportunities between adjacent groups.

    Generic rule: if g1 produces output consumed by g2, and a shared
    dimension is sequential in g1 (contraction/reduction) while also
    present in g2, that dimension can become STREAMING.

    This naturally handles:
    - matmul(Q,K^T) → decomposed_softmax_ops → matmul(@V): K is streaming
    - Any producer→reduction→consumer chain
    - No attention-specific detection
    """
    if len(groups) < 2:
        return groups

    # Try to merge consecutive groups that can stream
    merged = _try_streaming_merge(groups, graph)
    return merged


def _try_streaming_merge(groups: List[FusionGroup], graph: Graph) -> List[FusionGroup]:
    """Try to merge groups for streaming fusion.

    Handles two patterns:
    1. Two-group: contraction+reduction → contraction (pair merge)
    2. Three-group: contraction → reduction → contraction (triple merge)
       This covers MATMUL→SOFTMAX→MATMUL when fusion constraints prevent
       SOFTMAX from merging with MATMUL during initial fusion.
    """
    if len(groups) < 2:
        return groups

    result = []
    i = 0
    while i < len(groups):
        # Pattern 1: pairwise merge
        if i + 1 < len(groups):
            g1 = groups[i]
            g2 = groups[i + 1]

            if _can_stream(g1, g2, graph):
                merged = _merge_streaming(g1, g2, graph)
                result.append(merged)
                i += 2
                continue

        # Pattern 2: triple merge (contraction → reduction → contraction)
        if i + 2 < len(groups):
            g1 = groups[i]
            g2 = groups[i + 1]
            g3 = groups[i + 2]

            if _can_stream_triple(g1, g2, g3, graph):
                merged = _merge_streaming_triple(g1, g2, g3, graph)
                result.append(merged)
                i += 3
                continue

        result.append(groups[i])
        i += 1

    return result


def _can_stream(g1: FusionGroup, g2: FusionGroup, graph: Graph) -> bool:
    """Check if g1→g2 can share a streaming dimension.

    Streaming needs a reduction (softmax-like) between two contractions; a
    plain matmul → matmul chain is sequential, not streaming.

    Valid patterns:
    1. g1 has matmul→reduction (reductions downstream of the matmul in g1)
    2. g2 has reduction→matmul (reductions upstream of the matmul in g2)
    In both cases the reduction must lie on the data path between the
    matmuls; unrelated reductions such as RMSNorm MEAN do not qualify.
    """
    g1_output_ids = {n.id for n in g1.external_outputs}
    g2_input_ids = {inp.id for inp in g2.external_inputs}

    shared = g1_output_ids.intersection(g2_input_ids)
    if not shared:
        return False

    # Streaming requires: g1 has contraction, g2 has contraction,
    # AND there are reduction ops (decomposed softmax) between them.
    if not g1.has_matmul or not g2.has_matmul:
        return False

    # Only softmax-like reductions are streaming-compatible.
    # MEAN (LayerNorm/RMSNorm) is NOT online-streaming — it needs the
    # full row before normalization can proceed.
    reduction_op_types = {OpType.SUM, OpType.MAX_REDUCE, OpType.MIN_REDUCE,
                          OpType.SOFTMAX}

    def _bfs_forward(start_id, targets, search_nodes):
        """BFS forward through search_nodes, return True if any target is reached."""
        node_ids = {n.id for n in search_nodes}
        visited = set()
        queue = [start_id]
        while queue:
            nid = queue.pop(0)
            if nid in targets:
                return True
            if nid in visited:
                continue
            visited.add(nid)
            for n in search_nodes:
                if nid in {inp.id for inp in n.inputs} and n.id in node_ids:
                    queue.append(n.id)
        return False

    streaming_possible = False

    # Pattern 1: g1 has reductions downstream of a matmul
    g1_reductions = [n for n in g1.nodes if n.op_type in reduction_op_types]
    if g1_reductions:
        g1_matmuls = [n for n in g1.nodes if n.op_type == OpType.MATMUL]
        g1_reduction_ids = {n.id for n in g1_reductions}
        for mm in g1_matmuls:
            if _bfs_forward(mm.id, g1_reduction_ids, g1.nodes):
                streaming_possible = True
                break

    # Pattern 2: g2 has reductions upstream of a matmul (e.g., softmax→matmul)
    if not streaming_possible:
        g2_reductions = [n for n in g2.nodes if n.op_type in reduction_op_types]
        if g2_reductions:
            g2_matmuls = [n for n in g2.nodes if n.op_type == OpType.MATMUL]
            g2_matmul_ids = {n.id for n in g2_matmuls}
            for red in g2_reductions:
                if _bfs_forward(red.id, g2_matmul_ids, g2.nodes):
                    streaming_possible = True
                    break

    return streaming_possible


def _can_stream_triple(g1: FusionGroup, g2: FusionGroup, g3: FusionGroup,
                       graph: Graph) -> bool:
    """Check if g1→g2→g3 form a contraction→reduction→contraction streaming pattern.

    This handles the case where initial fusion keeps SOFTMAX separate from MATMULs
    (due to REDUCTION+MATMUL constraint), but streaming emission can fuse all three.
    Generic: checks for matmul/reduction categories, not op names.
    """
    # g1 must have matmul, g2 must have reduction but no matmul, g3 must have matmul
    if not g1.has_matmul or not g3.has_matmul:
        return False

    # Only softmax-like reductions are streaming-compatible.
    # MEAN (LayerNorm/RMSNorm) is NOT online-streaming — it needs the
    # full row before normalization can proceed.
    reduction_op_types = {OpType.SUM, OpType.MAX_REDUCE, OpType.MIN_REDUCE,
                          OpType.SOFTMAX}
    g2_has_reduction = any(n.op_type in reduction_op_types for n in g2.nodes)
    if not g2_has_reduction or g2.has_matmul:
        return False

    # Verify data flow: g1→g2 and g2→g3 have shared edges
    g1_output_ids = {n.id for n in g1.external_outputs}
    g2_input_ids = {inp.id for inp in g2.external_inputs}
    g2_output_ids = {n.id for n in g2.external_outputs}
    g3_input_ids = {inp.id for inp in g3.external_inputs}

    if not g1_output_ids.intersection(g2_input_ids):
        return False
    if not g2_output_ids.intersection(g3_input_ids):
        return False

    return True


def _merge_streaming_triple(g1: FusionGroup, g2: FusionGroup, g3: FusionGroup,
                            graph: Graph) -> FusionGroup:
    """Merge three groups (contraction→reduction→contraction) into one streaming group."""
    all_nodes = g1.nodes + g2.nodes + g3.nodes
    node_ids = {n.id for n in all_nodes}

    dims = analyze_group_dims(all_nodes)

    # Identify streaming dimension: the contraction dim of g3 that appears
    # as spatial/free in g1. This is the K dimension in Q@K^T→softmax→attn@V.
    g3_seq_sizes = {d.size for d in g3.dims.values() if d.iteration == 'sequential'}
    g1_spatial_sizes = {d.size for d in g1.dims.values()
                        if d.role in (DimRole.SPATIAL, DimRole.REDUCTION)}
    streaming_size = g3_seq_sizes & g1_spatial_sizes
    if streaming_size:
        target_size = max(streaming_size)
        for mname, md in dims.items():
            if md.size == target_size and md.role != DimRole.BATCH:
                dims[mname] = DimInfo(
                    name=md.name, size=md.size, role=DimRole.STREAMING,
                    iteration='sequential', access=md.access,
                    schedule_input=md.schedule_input, count_input=md.count_input,
                    max_iterations=md.max_iterations,
                )
                break

    ext_inputs = find_external_inputs(all_nodes, node_ids)
    ext_outputs = find_external_outputs(all_nodes, graph)
    fused_edges = find_fused_edges(all_nodes)

    batch_dims = [d for d in dims.values() if d.role == DimRole.BATCH]

    # Merge mask/dispatch info from all constituent groups
    mask_info = g1.mask_info or g2.mask_info or g3.mask_info
    dispatch_info = g1.dispatch_info or g2.dispatch_info or g3.dispatch_info

    merged = FusionGroup(
        nodes=all_nodes,
        dims=dims,
        external_inputs=ext_inputs,
        external_outputs=ext_outputs,
        fused_edges=fused_edges,
        batch_dims=batch_dims,
        graph=graph,
        mask_info=mask_info,
        dispatch_info=dispatch_info,
    )

    operands = _build_operand_specs(merged, dims)
    merged.schedule = optimize_schedule(dims, operands, merged.has_contractions,
                                        mask_info=mask_info)

    return merged


def _absorb_structural_into_streaming(groups: List[FusionGroup],
                                       graph: Graph) -> List[FusionGroup]:
    """Absorb trivial structural groups into adjacent streaming groups.

    When a group consists purely of TRANSPOSE/VIEW nodes and all its outputs
    feed into a streaming group, merge those nodes into the streaming group.
    The streaming emitter's existing TRANSPOSE resolution handles the rest.

    Only absorbs TRANSPOSE of the last 2 dimensions (matmul-compatible).
    Non-final-dim transposes (e.g. head/seq swap) use different batch
    indexing and are not absorbed.
    """
    streaming_groups = [g for g in groups
                        if any(d.role == DimRole.STREAMING
                               for d in g.dims.values())]
    if not streaming_groups:
        return groups

    absorbed = set()
    for g in groups:
        if id(g) in absorbed or g in streaming_groups:
            continue
        # Only consider pure index-transform groups (VIEW/TRANSPOSE/SLICE)
        # and REPEAT_INTERLEAVE (the streaming emitter resolves it via
        # batch_idx // ratio indexing, avoiding materialization of expanded tensor).
        absorbable_ops = {OpType.VIEW, OpType.TRANSPOSE, OpType.SLICE,
                          OpType.REPEAT_INTERLEAVE}
        if not all(n.op_type in absorbable_ops for n in g.nodes):
            continue
        # Check if all outputs feed a single streaming group's MATMUL inputs.
        # The streaming emitter resolves TRANSPOSE and REPEAT_INTERLEAVE
        # on direct MATMUL inputs.
        g_output_ids = {n.id for n in g.external_outputs}
        target = None
        for sg in streaming_groups:
            sg_input_ids = {inp.id for inp in sg.external_inputs}
            if g_output_ids & sg_input_ids:
                if target is None:
                    target = sg
                elif target is not sg:
                    target = None  # Multiple streaming consumers
                    break
        if target is not None:
            # Verify consumers in streaming are MATMUL (resolvable by emitter)
            sg_matmul_inputs = set()
            for n in target.nodes:
                if n.op_type == OpType.MATMUL:
                    for inp in n.inputs:
                        sg_matmul_inputs.add(inp.id)
            if g_output_ids <= sg_matmul_inputs:
                target.nodes = g.nodes + target.nodes
                absorbed.add(id(g))

    # Second pass: peel tail structural nodes from compute groups.
    # E.g., K RoPE group ends with TRANSPOSE(.T) → streaming group.
    # Move the TRANSPOSE to streaming so streaming can use dma_transpose.
    absorbable_ops = {OpType.VIEW, OpType.TRANSPOSE, OpType.SLICE,
                      OpType.REPEAT_INTERLEAVE}
    consumer_map = graph.consumer_map()
    sg_node_ids = {}
    for sg in streaming_groups:
        sg_node_ids[id(sg)] = {n.id for n in sg.nodes}
    modified_sources = set()
    for g in groups:
        if id(g) in absorbed or g in streaming_groups:
            continue
        tail_candidates = []
        for out_node in g.external_outputs:
            if out_node.op_type not in absorbable_ops:
                continue
            # All consumers must be in exactly one streaming group
            consumers = consumer_map.get(out_node.id, [])
            target = None
            ok = True
            for c in consumers:
                found_sg = None
                for sg in streaming_groups:
                    if c.id in sg_node_ids[id(sg)]:
                        found_sg = sg
                        break
                if found_sg is None:
                    ok = False; break
                if target is None:
                    target = found_sg
                elif target is not found_sg:
                    ok = False; break
            if ok and target is not None:
                tail_candidates.append((out_node, target))
        for tail_node, target_sg in tail_candidates:
            g.nodes = [n for n in g.nodes if n.id != tail_node.id]
            target_sg.nodes = [tail_node] + target_sg.nodes
            sg_node_ids[id(target_sg)].add(tail_node.id)
            modified_sources.add(id(g))

    if not absorbed and not modified_sources:
        return groups

    # Recompute external inputs/outputs/fused_edges for all modified groups
    for sg in streaming_groups:
        node_ids = {n.id for n in sg.nodes}
        sg.external_inputs = find_external_inputs(sg.nodes, node_ids)
        sg.external_outputs = find_external_outputs(sg.nodes, sg.graph)
        sg.fused_edges = find_fused_edges(sg.nodes)
    for g in groups:
        if id(g) in modified_sources:
            node_ids = {n.id for n in g.nodes}
            g.external_inputs = find_external_inputs(g.nodes, node_ids)
            g.external_outputs = find_external_outputs(g.nodes, g.graph)
            g.fused_edges = find_fused_edges(g.nodes)

    return [g for g in groups if id(g) not in absorbed]


def _merge_streaming(g1: FusionGroup, g2: FusionGroup, graph: Graph) -> FusionGroup:
    """Merge two groups into a streaming fusion group."""
    all_nodes = g1.nodes + g2.nodes
    node_ids = {n.id for n in all_nodes}

    dims = analyze_group_dims(all_nodes)

    # Identify streaming dimension: the contraction/sequential dim of g2
    # that also appears as a spatial/free dim in g1. In the merged group,
    # this dimension may appear as SPATIAL (not CONTRACTION) since
    # analyze_group_dims only identifies one contraction dim per group.
    g2_seq_sizes = {d.size for d in g2.dims.values() if d.iteration == 'sequential'}
    g1_spatial_sizes = {d.size for d in g1.dims.values()
                        if d.role in (DimRole.SPATIAL, DimRole.REDUCTION)}
    streaming_size = g2_seq_sizes & g1_spatial_sizes
    if streaming_size:
        target_size = max(streaming_size)  # Pick largest shared dimension
        for mname, md in dims.items():
            if md.size == target_size and md.role != DimRole.BATCH:
                dims[mname] = DimInfo(
                    name=md.name, size=md.size, role=DimRole.STREAMING,
                    iteration='sequential', access=md.access,
                    schedule_input=md.schedule_input, count_input=md.count_input,
                    max_iterations=md.max_iterations,
                )
                break

    ext_inputs = find_external_inputs(all_nodes, node_ids)
    ext_outputs = find_external_outputs(all_nodes, graph)
    fused_edges = find_fused_edges(all_nodes)

    batch_dims = [d for d in dims.values() if d.role == DimRole.BATCH]

    # Merge mask/dispatch info from constituent groups
    mask_info = g1.mask_info or g2.mask_info
    dispatch_info = g1.dispatch_info or g2.dispatch_info

    merged = FusionGroup(
        nodes=all_nodes,
        dims=dims,
        external_inputs=ext_inputs,
        external_outputs=ext_outputs,
        fused_edges=fused_edges,
        batch_dims=batch_dims,
        graph=graph,
        mask_info=mask_info,
        dispatch_info=dispatch_info,
    )

    # Build operands and optimize schedule
    operands = _build_operand_specs(merged, dims)
    merged.schedule = optimize_schedule(dims, operands, merged.has_contractions,
                                        mask_info=mask_info)

    return merged
