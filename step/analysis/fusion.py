"""
Fusion analysis for STEP.

Cost-based greedy fusion: merge adjacent operations when doing so
saves HBM traffic (keeps intermediate tensors in SBUF).
"""

import math
from typing import List, Dict, Set, Tuple, Optional
from ..ir.graph import Graph, Node, OpType, ELEMENTWISE_OPS, REDUCTION_OPS, STRUCTURAL_OPS, HEAVY_OPS


def tensor_bytes(shape: Tuple[int, ...], dtype: str = "float16") -> int:
    """Compute bytes for a tensor."""
    if not shape:
        return 2
    dtype_bytes = {'float16': 2, 'bfloat16': 2, 'float32': 4, 'int32': 4, 'int64': 8}
    return math.prod(shape) * dtype_bytes.get(dtype, 2)


def find_fusion_groups(graph: Graph) -> List[List[Node]]:
    """Cost-based greedy fusion.

    Algorithm:
    1. Start: each non-input node in its own group
    2. Phase 1 (accumulator priority): grow groups that contain accumulator
       nodes (MEAN, SUM, MATMUL, etc.) first, absorbing their pre/post chains
       before other groups can claim them
    3. Phase 2 (general): greedily merge remaining highest-benefit pairs
    """
    from ..codegen.nki_ops import ACCUMULATOR_SPEC

    topo = graph.topological_sort()
    consumers_map = graph.consumer_map()

    # Initialize: each compute node in its own group
    node_to_group: Dict[int, int] = {}
    groups: Dict[int, List[Node]] = {}
    next_group = 0

    for node in topo:
        if node.is_input():
            continue
        node_to_group[node.id] = next_group
        groups[next_group] = [node]
        next_group += 1

    def _has_reduction(gid: int) -> bool:
        """Check if a group contains a reduction accumulator (SBUF type).

        Reduction chains (MEAN, SUM, etc.) need their pre/post chain ops
        for ISA fusion (activation_reduce, scalar_tensor_tensor). They must
        absorb these ops before contraction groups can claim them.
        """
        for n in groups.get(gid, []):
            spec = ACCUMULATOR_SPEC.get(n.op_type)
            if spec and spec.get('type') == 'sbuf':
                return True
        return False

    def _greedy_merge(acc_only: bool):
        """Run one full pass of greedy merging.

        If acc_only=True, only consider edges where at least one endpoint
        group has an accumulator. This ensures accumulator groups grow to
        absorb their pre/post chains before other groups claim them.
        """
        changed = True
        while changed:
            changed = False
            best_merge = None
            best_benefit = 0

            for node in topo:
                if node.is_input():
                    continue
                g1 = node_to_group.get(node.id)
                if g1 is None:
                    continue

                for consumer in consumers_map.get(node.id, []):
                    if consumer.is_input():
                        continue
                    g2 = node_to_group.get(consumer.id)
                    if g2 is None or g1 == g2:
                        continue

                    # Phase 1: only merge edges touching reduction groups
                    if acc_only and not (_has_reduction(g1) or _has_reduction(g2)):
                        continue

                    # Compute benefit
                    intermediate_bytes = tensor_bytes(node.shape, node.dtype)
                    benefit = intermediate_bytes

                    # Check feasibility
                    merged_nodes = groups[g1] + groups[g2]
                    if not _is_fusible(merged_nodes):
                        continue

                    # Check if merge would create a dependency cycle.
                    if _creates_cycle(g1, g2, node_to_group, groups):
                        continue

                    if benefit > best_benefit:
                        best_benefit = benefit
                        best_merge = (g1, g2)

            if best_merge is not None:
                g1, g2 = best_merge
                groups[g1].extend(groups[g2])
                for node in groups[g2]:
                    node_to_group[node.id] = g1
                del groups[g2]
                changed = True

    # Phase 1: Reduction priority — grow reduction groups to absorb pre/post chains
    _greedy_merge(acc_only=True)

    # Phase 2: General greedy merge — merge remaining groups
    _greedy_merge(acc_only=False)

    # Return groups in topological order
    result = []
    topo_ids = [n.id for n in topo]
    for gid in sorted(groups.keys()):
        group = groups[gid]
        group.sort(key=lambda n: topo_ids.index(n.id))
        result.append(group)
    return result


def _is_fusible(nodes: List[Node]) -> bool:
    """Check if a set of nodes can be fused into one kernel.

    Rules:
    - At most one matmul (multi-matmul groups are formed later by the partitioner)
    - No BLOCK_DISPATCH mixing with regular ops
    - Structural ops next to a matmul only as prologue transposes or rank-preserving VIEWs
    - Reductions next to a matmul only in its prologue
    - At most MAX_GROUP_NODES compute nodes
    """
    matmuls = [n for n in nodes if n.op_type == OpType.MATMUL]
    MAX_GROUP_NODES = 16
    # Structural ops (VIEW, SLICE, TRANSPOSE, CONCAT) are index transforms,
    # not real compute. Don't count them toward the node cap.
    compute_nodes = [n for n in nodes if n.op_type not in STRUCTURAL_OPS]
    if len(compute_nodes) > MAX_GROUP_NODES:
        return False

    if len(matmuls) > 2:
        return False

    if len(matmuls) >= 2:
        # Don't merge matmuls during initial fusion. Multi-matmul groups
        # fall back to standalone emission, creating many HBM buffers.
        # Streaming matmul pairs (matmul→reduction→matmul) are merged
        # later by _detect_streaming() in the partitioner.
        return False

    # Don't mix BLOCK_DISPATCH with other heavy ops
    has_bd = any(n.op_type == OpType.BLOCK_DISPATCH for n in nodes)
    if has_bd and matmuls:
        return False

    # Don't mix STRUCTURAL ops with MATMUL unless the structural op
    # is a simple TRANSPOSE in the matmul's prologue chain (e.g., K_norm.T
    # in QKNorm pattern). The contraction emitter handles this via
    # rhs_transposed detection.
    has_structural = any(n.op_type in STRUCTURAL_OPS for n in nodes)
    if has_structural and matmuls:
        mm = matmuls[0]
        node_ids = {n.id for n in nodes}
        # Check: all structural ops must be simple TRANSPOSEs in prologue
        for n in nodes:
            if n.op_type not in STRUCTURAL_OPS:
                continue
            if n.op_type == OpType.TRANSPOSE and not n.params.get('transpose_dims'):
                continue  # Simple transpose — OK in prologue
            if n.op_type == OpType.VIEW:
                # The contraction emitter indexes the epilogue in matmul
                # space, so epilogue VIEWs must keep the rank.
                if len(n.shape) == len(n.inputs[0].shape):
                    continue  # Same ndim — safe
                # Check if VIEW is in the prologue (reachable from matmul inputs)
                mm_inputs = set()
                for m in matmuls:
                    for inp in m.inputs:
                        mm_inputs.add(inp.id)
                if n.id in mm_inputs or any(inp.id in mm_inputs for inp in n.inputs):
                    continue  # In prologue chain — safe
                return False  # ndim-changing VIEW in epilogue — unsafe
            return False  # Non-simple structural op — unsafe

    # Don't mix REDUCTION ops with MATMUL unless the reduction feeds the
    # matmul through an elementwise chain (prologue pattern: RMSNorm→scale→matmul).
    # In the prologue pattern, the reduction can be computed per-tile and its
    # result fed directly to the matmul — no scheduling conflict.
    has_reduction = any(n.op_type in REDUCTION_OPS for n in nodes)
    if has_reduction and matmuls:
        # Check if all reductions feed matmul inputs (prologue pattern)
        node_ids = {n.id for n in nodes}
        mm = matmuls[0]
        # Trace backward from matmul inputs through elementwise+reduction
        reachable = set()
        stack = list(mm.inputs)
        while stack:
            inp = stack.pop()
            if inp.id not in node_ids or inp.id in reachable:
                continue
            if inp.is_input() or inp.op_type in (OpType.CONSTANT, OpType.VIEW):
                continue
            reachable.add(inp.id)
            stack.extend(inp.inputs)
        # All reductions must be reachable from matmul (prologue) to allow fusion
        for n in nodes:
            if n.op_type in REDUCTION_OPS and n.id not in reachable:
                return False  # Reduction not in prologue → unsafe to fuse

    return True


def _creates_cycle(g1: int, g2: int, node_to_group: Dict[int, int],
                   groups: Dict[int, List[Node]]) -> bool:
    """Check if merging groups g1 and g2 would create a dependency cycle.

    After merge, the combined group depends on all groups that g1 and g2
    depend on. A cycle exists if any of those dependency groups transitively
    depend back on g1 or g2 (i.e., have a node whose input comes from g1 or g2).
    """
    merged_ids = {n.id for n in groups[g1]} | {n.id for n in groups[g2]}

    # Find all groups the merged group would depend on
    ext_dep_groups = set()
    for node in groups[g1] + groups[g2]:
        for inp in node.inputs:
            dep_g = node_to_group.get(inp.id)
            if dep_g is not None and dep_g != g1 and dep_g != g2:
                ext_dep_groups.add(dep_g)

    if not ext_dep_groups:
        return False

    # BFS: from ext_dep_groups, follow "depends on" edges.
    # If we reach g1 or g2, merging creates a cycle.
    visited = set(ext_dep_groups)
    queue = list(ext_dep_groups)
    while queue:
        g = queue.pop(0)
        for node in groups.get(g, []):
            for inp in node.inputs:
                dep_g = node_to_group.get(inp.id)
                if dep_g is None or dep_g == g:
                    continue
                if dep_g == g1 or dep_g == g2:
                    return True
                if dep_g not in visited:
                    visited.add(dep_g)
                    queue.append(dep_g)
    return False
