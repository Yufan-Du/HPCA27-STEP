"""
Liveness analysis for STEP.

Computes live ranges and determines which tensors need HBM buffers
vs which can stay in SBUF as fused intermediates.
"""

from typing import Dict, List, Set, Tuple
from ..ir.graph import Graph, Node, OpType


def compute_liveness(graph: Graph) -> Dict[Node, Tuple[int, int]]:
    """Compute live ranges: node -> (first_defined, last_used) in topo order."""
    return graph.liveness_analysis()


def find_external_inputs(nodes: List[Node], all_node_ids: Set[int]) -> List[Node]:
    """Find inputs to a node group that come from outside the group."""
    external = []
    seen = set()
    for node in nodes:
        for inp in node.inputs:
            if inp.id not in all_node_ids and inp.id not in seen:
                external.append(inp)
                seen.add(inp.id)
    return external


def find_external_outputs(nodes: List[Node], graph: Graph) -> List[Node]:
    """Find group nodes whose results are consumed outside the group or are graph outputs."""
    node_ids = {n.id for n in nodes}
    consumers = graph.consumer_map()
    outputs = []
    output_ids = {o.id for o in graph.outputs}

    for node in nodes:
        if node.id in output_ids:
            outputs.append(node)
            continue
        for consumer in consumers.get(node.id, []):
            if consumer.id not in node_ids:
                outputs.append(node)
                break
    return outputs


def find_fused_edges(nodes: List[Node]) -> Set[Tuple[int, int]]:
    """Find edges within a group that can stay in SBUF (not going through HBM)."""
    node_ids = {n.id for n in nodes}
    fused = set()
    for node in nodes:
        for inp in node.inputs:
            if inp.id in node_ids:
                fused.add((inp.id, node.id))
    return fused
