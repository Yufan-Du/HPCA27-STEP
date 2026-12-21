"""
ISA mapping pass.

Walks a fused group's op sequence, matches ISA_FUSION_PATTERNS from nki_ops.py,
and replaces matched subsequences with fused MappedOp entries. Assigns engines
via ENGINE_ASSIGNMENT. Produces a MappedTemplate that the cost model evaluates
during tiling and overlap exploration.

Pipeline: fusion → ISA mapping → tiling × overlapping
"""

from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Set

from ..ir.graph import Graph, Node, OpType, REDUCTION_OPS, STRUCTURAL_OPS
from ..codegen.nki_ops import (
    Engine, ENGINE_ASSIGNMENT, COMPUTE_TABLE,
    ISA_ACTIVATION_REDUCE, ISA_POST_REDUCTION,
    ACCUMULATOR_SPEC, OP_LATENCY_MODEL, LatencyModel,
)


@dataclass
class MappedOp:
    """A single operation in the mapped template."""
    op_id: int                      # Unique ID within the template
    source_node_ids: List[int]      # IR node IDs this replaces
    engine: Engine                  # TensorE / VectorE / ScalarE / DMA
    isa_template: str               # Description of ISA operation
    latency_model: str              # 'matmul'|'transpose'|'elementwise'|'fused_reduce'
    par_size: int = 0               # Partition dim size
    free_size: int = 0              # Free dim size


@dataclass
class FactoredPrologue:
    """Describes a reduction chain that can be factored out of a matmul.

    Math: RMSNorm(x) @ W = (x * weight) @ W / rms
    Instead of pre-computing x_norm to HBM, compute (x * weight) in SBUF
    and apply rms correction after the matmul. Saves the x_norm HBM round-trip.

    Applicable when:
    - A reduction chain (RMSNorm/LayerNorm) feeds a matmul as LHS prologue
    - The reduction produces a per-row scalar (rms_inv)
    - The scalar can be factored out: multiply by 1/rms AFTER the matmul
    """
    original_input: Optional['Node'] = None   # x (the data tensor)
    weight_node: Optional['Node'] = None      # per-column weight
    chain_side: str = 'lhs'                   # which matmul operand
    reduction_dim: int = 0                    # K dimension size
    # From _detect_reduction_chain config:
    scale_factor: float = 1.0                 # 1/K for mean
    eps_value: float = 1e-6


@dataclass
class SbufPrologue:
    """Describes a prologue chain whose output should stay in SBUF.

    When the prologue output (e.g., K_norm_T after RMSNorm+transpose) is
    small enough to persist in SBUF alongside matmul buffers, skip the
    HBM round-trip entirely. The output stays in SBUF from the prologue
    phase through the matmul phase.
    """
    chain_side: str = 'rhs'           # which matmul operand
    output_shape: tuple = ()          # shape of the prologue output (per batch)
    output_bytes: int = 0             # size in bytes (per batch element)


@dataclass
class MappedTemplate:
    """Result of ISA mapping for a fusion group."""
    ops: List[MappedOp] = field(default_factory=list)
    name: str = ""
    has_reduction_chain: bool = False  # Whether ISA-fused reduction chains exist
    n_original_ops: int = 0           # Original op count before mapping
    factored_prologues: List[FactoredPrologue] = field(default_factory=list)
    sbuf_prologues: List[SbufPrologue] = field(default_factory=list)


def apply_isa_mapping(group, graph: Graph) -> Optional[MappedTemplate]:
    """Entry point of the ISA mapping pass. Returns mapped template or None.

    Steps:
    1. Topo-sort group nodes
    2. For each reduction chain feeding a matmul (prologue pattern):
       a. Match ISA_ACTIVATION_REDUCE
       b. Match ISA_POST_REDUCTION
       c. Create fused MappedOps
    3. For standalone ops, create 1:1 MappedOps with ENGINE_ASSIGNMENT
    4. Return MappedTemplate
    """
    nodes = group.nodes
    if not nodes:
        return None

    # Filter to compute nodes only
    compute_nodes = [n for n in nodes
                     if n.op_type not in (OpType.INPUT, OpType.CONSTANT)
                     and n.op_type not in STRUCTURAL_OPS]
    if not compute_nodes:
        return None

    # Check for reduction chains
    reduction_nodes = [n for n in compute_nodes if n.op_type in REDUCTION_OPS]
    has_reduction = len(reduction_nodes) > 0

    ops = []
    op_id = 0
    consumed_ids: Set[int] = set()  # Node IDs already mapped

    if has_reduction:
        # Try to detect reduction chains
        for red_node in reduction_nodes:
            chain_ops, chain_ids = _build_reduction_chain_ops(
                compute_nodes, red_node, op_id)
            if chain_ops:
                ops.extend(chain_ops)
                consumed_ids.update(chain_ids)
                op_id += len(chain_ops)

    # Map remaining (non-consumed) ops 1:1
    for node in compute_nodes:
        if node.id in consumed_ids:
            continue
        engine = ENGINE_ASSIGNMENT.get(node.op_type)
        if engine is None:
            continue
        model = OP_LATENCY_MODEL.get(node.op_type, LatencyModel.ELEMENTWISE)
        latency_str = model.name.lower() if hasattr(model, 'name') else 'elementwise'
        ops.append(MappedOp(
            op_id=op_id,
            source_node_ids=[node.id],
            engine=engine,
            isa_template=node.op_type.name.lower(),
            latency_model=latency_str,
        ))
        op_id += 1

    if not ops:
        return None

    # Detect factorable prologues: reduction chain → matmul where
    # the per-row rms scalar can be deferred to after the matmul.
    factored = []
    matmul_nodes = [n for n in compute_nodes if n.op_type == OpType.MATMUL]
    if has_reduction and matmul_nodes:
        mm = matmul_nodes[0]
        node_map = {n.id: n for n in nodes}
        for red_node in reduction_nodes:
            fp = _detect_factorable_prologue(compute_nodes, red_node, mm, node_map)
            if fp:
                factored.append(fp)

    template = MappedTemplate(
        ops=ops,
        name=f"mapped_{len(ops)}ops",
        has_reduction_chain=len(consumed_ids) > 0,
        n_original_ops=len(compute_nodes),
        factored_prologues=factored,
        sbuf_prologues=[],
    )
    return template


def _build_reduction_chain_ops(compute_nodes: List[Node],
                                red_node: Node,
                                start_id: int) -> Tuple[List[MappedOp], Set[int]]:
    """Build MappedOps for an ISA-fusible reduction chain.

    Pattern: pre-elementwise(self_mul) → reduction(MEAN/SUM) →
             scalar-post(ADD+SQRT→rsqrt) → large-post(DIV+MUL)

    Returns (ops, consumed_node_ids) or ([], set()) if no match.
    """
    node_map = {n.id: n for n in compute_nodes}
    consumed = set()

    # Find pre-reduction node (feeds into red_node)
    pre_nodes = []
    for inp in red_node.inputs:
        if inp.id in node_map:
            pre_nodes.append(node_map[inp.id])

    if not pre_nodes:
        return [], set()

    # Check for self_mul pattern
    pre_pattern = None
    for pn in pre_nodes:
        if (pn.op_type == OpType.MUL
                and len(pn.inputs) >= 2
                and pn.inputs[0].id == pn.inputs[1].id):
            pre_pattern = 'self_mul'
            break

    if pre_pattern is None:
        return [], set()

    ar_entry = ISA_ACTIVATION_REDUCE.get(pre_pattern)
    if ar_entry is None:
        return [], set()

    # Find post-reduction nodes (consume red_node's output)
    post_nodes = []
    for n in compute_nodes:
        for inp in n.inputs:
            if inp.id == red_node.id:
                post_nodes.append(n)
                break

    # Walk post-chain transitively
    all_post = []
    visited = {red_node.id}
    queue = list(post_nodes)
    while queue:
        n = queue.pop(0)
        if n.id in visited:
            continue
        visited.add(n.id)
        all_post.append(n)
        for n2 in compute_nodes:
            if n2.id not in visited:
                for inp in n2.inputs:
                    if inp.id == n.id:
                        queue.append(n2)
                        break

    # Split post into scalar (reduced dim) and large (full dim)
    post_scalar = []
    post_large = []
    for n in all_post:
        out_last = n.shape[-1] if len(n.shape) >= 2 else 1
        if out_last <= 1:
            post_scalar.append(n)
        else:
            post_large.append(n)

    if not post_large:
        return [], set()

    # Check ISA_POST_REDUCTION match
    post_scalar_key = tuple(n.op_type for n in post_scalar)
    pa_entry = ISA_POST_REDUCTION.get(post_scalar_key)
    if pa_entry is None:
        return [], set()

    # Build MappedOps
    ops = []
    consumed = set()

    # Op 1: activation_reduce (pre + reduction)
    chain_ids = [pn.id for pn in pre_nodes] + [red_node.id]
    consumed.update(chain_ids)
    ops.append(MappedOp(
        op_id=start_id,
        source_node_ids=chain_ids,
        engine=Engine.SCALAR,
        isa_template='activation_reduce',
        latency_model='fused_reduce',
    ))

    # Op 2: activation (scalar post-reduction)
    scalar_ids = [n.id for n in post_scalar]
    consumed.update(scalar_ids)
    ops.append(MappedOp(
        op_id=start_id + 1,
        source_node_ids=scalar_ids,
        engine=Engine.SCALAR,
        isa_template='activation_rsqrt',
        latency_model='elementwise',
    ))

    # Op 3: scalar_tensor_tensor (large post = normalize × weight)
    large_ids = [n.id for n in post_large]
    consumed.update(large_ids)
    ops.append(MappedOp(
        op_id=start_id + 2,
        source_node_ids=large_ids,
        engine=Engine.SCALAR,
        isa_template='scalar_tensor_tensor',
        latency_model='elementwise',
    ))

    return ops, consumed


def _detect_factorable_prologue(compute_nodes: List[Node],
                                 red_node: Node,
                                 mm_node: Node,
                                 node_map: Dict[int, Node]
                                 ) -> Optional[FactoredPrologue]:
    """Detect if a reduction chain feeding a matmul can be factored.

    Pattern: reduction chain produces per-row scalar (rms_inv), which
    multiplies the data before the matmul. Since rms is per-row:
      RMSNorm(x) @ W = (x * weight) @ W * rms_inv
    The rms_inv can be deferred to after the matmul.

    Returns FactoredPrologue if the pattern matches, None otherwise.
    """
    # Check: reduction produces per-row scalar (last dim == 1)
    if len(red_node.shape) < 2 or red_node.shape[-1] != 1:
        return None

    # Check: reduction feeds the matmul through a chain
    # Trace from matmul inputs back to find which side has the reduction
    for side, mm_inp in [('lhs', mm_node.inputs[0]), ('rhs', mm_node.inputs[1])]:
        # Walk backward from mm_inp to see if we reach the reduction chain
        visited = set()
        stack = [mm_inp]
        found_red = False
        while stack:
            n = stack.pop()
            if n.id in visited:
                continue
            visited.add(n.id)
            if n.id == red_node.id:
                found_red = True
                break
            if n.id in node_map:
                for inp in n.inputs:
                    stack.append(inp)

        if not found_red:
            continue

        # Found: reduction chain feeds this side of the matmul.
        # Check pre-reduction pattern (self_mul → reduction)
        pre_node = None
        for inp in red_node.inputs:
            if inp.id in {n.id for n in compute_nodes}:
                pre_node = inp
                break
        if pre_node is None:
            continue

        # Find original input (the x in x*x or the reduction input)
        original_input = None
        if (pre_node.op_type == OpType.MUL
                and len(pre_node.inputs) >= 2
                and pre_node.inputs[0].id == pre_node.inputs[1].id):
            original_input = pre_node.inputs[0]
        else:
            original_input = red_node.inputs[0]

        if original_input is None:
            continue

        # Find weight node: a 1D INPUT tensor in the post-reduction chain
        # that's NOT the original data input (e.g., q_weight for RMSNorm).
        chain_ids = {n.id for n in compute_nodes}
        weight_node = None
        # Walk from reduction to matmul to find post-reduction MUL with external 1D input
        post_chain = []
        q = [red_node]
        vis = set()
        while q:
            cn = q.pop(0)
            if cn.id in vis:
                continue
            vis.add(cn.id)
            for n2 in compute_nodes:
                if any(i.id == cn.id for i in n2.inputs) and n2.id not in vis:
                    post_chain.append(n2)
                    q.append(n2)
        for n in post_chain:
            if n.op_type in (OpType.MUL, OpType.DIV):
                for inp in n.inputs:
                    if (inp.is_input() and len(inp.shape) == 1
                            and inp.id != original_input.id):
                        weight_node = inp

        # Compute scale factor
        red_dim = original_input.shape[-1] if len(original_input.shape) >= 2 else 1
        scale = (1.0 / red_dim) if red_node.op_type == OpType.MEAN else 1.0

        # Find eps
        eps = 1e-6
        for n in compute_nodes:
            if n.op_type == OpType.ADD:
                for inp in n.inputs:
                    if inp.op_type == OpType.CONSTANT:
                        v = inp.params.get('value', 0)
                        if isinstance(v, (int, float)) and 0 < v < 0.01:
                            eps = float(v)

        return FactoredPrologue(
            original_input=original_input,
            weight_node=weight_node,
            chain_side=side,
            reduction_dim=red_dim,
            scale_factor=scale,
            eps_value=eps,
        )

    return None
