"""
Graph IR for STEP.

A directed acyclic graph (DAG) of tensor operations.
Nodes are operations, edges are data dependencies.
Node uses a single `params` dict for ALL op-specific metadata.
"""

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import List, Dict, Optional, Tuple, Set, Any
import numpy as np


class OpType(Enum):
    """Operation types in the IR."""
    # Inputs
    INPUT = auto()
    CONSTANT = auto()

    # Elementwise binary
    ADD = auto()
    SUB = auto()
    MUL = auto()
    DIV = auto()
    MAX = auto()
    MIN = auto()

    # Elementwise unary
    NEG = auto()
    RELU = auto()
    EXP = auto()
    LOG = auto()
    SQRT = auto()
    RSQRT = auto()
    TANH = auto()
    SIGMOID = auto()
    GELU = auto()
    TRANSPOSE = auto()

    # Reductions
    SUM = auto()
    MEAN = auto()
    MAX_REDUCE = auto()
    MIN_REDUCE = auto()

    # Matrix ops
    MATMUL = auto()
    DOT = auto()

    # Softmax (compound)
    SOFTMAX = auto()

    # Sparsity ops
    TOPK = auto()
    GATHER = auto()
    SCATTER = auto()
    WHERE = auto()

    # Mask adapter
    MASK_APPLY = auto()

    # Block dispatch
    BLOCK_DISPATCH = auto()

    # Structural ops (zero-cost views)
    SELECT = auto()
    STACK = auto()
    SLICE = auto()
    CONCAT = auto()
    VIEW = auto()
    REPEAT_INTERLEAVE = auto()


# Classification sets
STRUCTURAL_OPS = {OpType.SLICE, OpType.CONCAT, OpType.VIEW,
                  OpType.REPEAT_INTERLEAVE, OpType.SELECT, OpType.STACK}

SPARSITY_OPS = {OpType.TOPK, OpType.GATHER, OpType.SCATTER, OpType.WHERE}

ELEMENTWISE_OPS = {
    OpType.ADD, OpType.SUB, OpType.MUL, OpType.DIV, OpType.MAX, OpType.MIN,
    OpType.NEG, OpType.RELU, OpType.EXP, OpType.LOG, OpType.SQRT,
    OpType.RSQRT, OpType.TANH, OpType.SIGMOID, OpType.GELU, OpType.TRANSPOSE,
    OpType.WHERE,
}

REDUCTION_OPS = {
    OpType.SUM, OpType.MEAN, OpType.MAX_REDUCE, OpType.MIN_REDUCE, OpType.SOFTMAX,
}

HEAVY_OPS = {
    OpType.MATMUL, OpType.DOT, OpType.SOFTMAX,
}

# Compound ops that can be decomposed into primitives
COMPOUND_OPS = {OpType.SOFTMAX}


@dataclass
class Node:
    """A node in the computation graph. All op-specific parameters are stored in the `params` dict."""
    id: int
    op_type: OpType
    name: str = ""
    inputs: List['Node'] = field(default_factory=list)
    shape: Tuple[int, ...] = ()
    dtype: str = "float16"
    params: Dict[str, Any] = field(default_factory=dict)

    # Regional intent (e.g., {'mask': 'causal'})
    region_intent: Optional[Dict[str, Any]] = None

    # Fusion group assignment (set by partitioner)
    fusion_group: Optional[int] = None

    def __hash__(self):
        return self.id

    def __eq__(self, other):
        return isinstance(other, Node) and self.id == other.id

    def is_input(self) -> bool:
        return self.op_type in (OpType.INPUT, OpType.CONSTANT)

    def is_elementwise(self) -> bool:
        return self.op_type in ELEMENTWISE_OPS

    def is_reduction(self) -> bool:
        return self.op_type in REDUCTION_OPS

    def is_heavy(self) -> bool:
        return self.op_type in HEAVY_OPS

    def is_structural(self) -> bool:
        return self.op_type in STRUCTURAL_OPS


class Graph:
    """Computation graph representing a traced function."""

    def __init__(self, name: str = "graph"):
        self.name = name
        self.nodes: List[Node] = []
        self._node_counter = 0
        self.inputs: List[Node] = []
        self.outputs: List[Node] = []
        self._region_intents_stack: List[Dict[str, Any]] = []
        self._scope_counter = 0
        self._dispatch_regions: List[Dict[str, Any]] = []

    def push_region_intent(self, intent: Dict[str, Any]):
        self._scope_counter += 1
        intent['_scope_id'] = self._scope_counter
        self._region_intents_stack.append(intent)

    def pop_region_intent(self):
        if self._region_intents_stack:
            self._region_intents_stack.pop()

    def _new_id(self) -> int:
        nid = self._node_counter
        self._node_counter += 1
        return nid

    def add_input(self, name: str, shape: Tuple[int, ...], dtype: str = "float16") -> Node:
        node = Node(
            id=self._new_id(),
            op_type=OpType.INPUT,
            name=name,
            shape=shape,
            dtype=dtype,
        )
        self.nodes.append(node)
        self.inputs.append(node)
        return node

    def add_constant(self, value: Any, name: str = "") -> Node:
        if isinstance(value, (int, float)):
            shape = ()
            dtype = "float32"
        elif isinstance(value, np.ndarray):
            shape = value.shape
            dtype = str(value.dtype)
        else:
            shape = ()
            dtype = "float32"

        node = Node(
            id=self._new_id(),
            op_type=OpType.CONSTANT,
            name=name or f"const_{self._node_counter}",
            shape=shape,
            dtype=dtype,
            params={'value': value},
        )
        self.nodes.append(node)
        return node

    def add_op(self, op_type: OpType, inputs: List[Node],
               shape: Tuple[int, ...] = None, dtype: str = None,
               name: str = "", **params) -> Node:
        """Add an operation node. All op-specific metadata goes in params."""
        # Infer shape if not provided
        if shape is None and inputs:
            shape = self._infer_shape(op_type, inputs, params)

        # Infer dtype if not provided
        if dtype is None and inputs:
            dtype = inputs[0].dtype

        node = Node(
            id=self._new_id(),
            op_type=op_type,
            name=name or f"{op_type.name.lower()}_{self._node_counter}",
            inputs=inputs,
            shape=shape or (),
            dtype=dtype or "float16",
            params=params,
        )
        # Attach regional intent if active
        if self._region_intents_stack:
            node.region_intent = self._region_intents_stack[-1].copy()
            fusion_scope_ids = []
            for intent in self._region_intents_stack:
                sid = intent.get('_scope_id')
                if sid is not None and intent.get('fusion'):
                    fusion_scope_ids.append(sid)
            if fusion_scope_ids:
                node.region_intent['_scope_ids'] = fusion_scope_ids

        self.nodes.append(node)
        return node

    def _infer_shape(self, op_type: OpType, inputs: List[Node],
                     params: dict) -> Tuple[int, ...]:
        if not inputs:
            return ()

        if op_type == OpType.MATMUL:
            a_shape = inputs[0].shape
            b_shape = inputs[1].shape
            return a_shape[:-1] + (b_shape[-1],)

        if op_type == OpType.TRANSPOSE:
            shape = inputs[0].shape
            transpose_dims = params.get('transpose_dims')
            if transpose_dims:
                d0, d1 = transpose_dims
                out = list(shape)
                out[d0], out[d1] = out[d1], out[d0]
                return tuple(out)
            return shape[:-2] + (shape[-1], shape[-2])

        if op_type == OpType.MASK_APPLY:
            return inputs[0].shape

        if op_type == OpType.BLOCK_DISPATCH:
            return inputs[0].shape

        if op_type in (OpType.TOPK, OpType.GATHER, OpType.SCATTER):
            return inputs[0].shape

        if op_type == OpType.SOFTMAX:
            return inputs[0].shape

        if op_type in REDUCTION_OPS:
            shape = list(inputs[0].shape)
            axis = params.get('axis')
            keepdims = params.get('keepdims', False)
            if axis is not None:
                if keepdims:
                    shape[axis] = 1
                else:
                    shape.pop(axis)
            else:
                shape = [1] if keepdims else []
            return tuple(shape)

        # Elementwise: broadcast shapes
        shapes = [inp.shape for inp in inputs if inp.shape]
        if not shapes:
            return ()
        return self._broadcast_shapes(shapes)

    def _broadcast_shapes(self, shapes: List[Tuple[int, ...]]) -> Tuple[int, ...]:
        if not shapes:
            return ()
        max_dims = max(len(s) for s in shapes)
        result = []
        for i in range(max_dims):
            dims = []
            for s in shapes:
                idx = i - (max_dims - len(s))
                if idx >= 0:
                    dims.append(s[idx])
            result.append(max(dims) if dims else 1)
        return tuple(result)

    def set_output(self, node: Node):
        if node not in self.outputs:
            self.outputs.append(node)

    def topological_sort(self) -> List[Node]:
        """Kahn's algorithm for topological ordering."""
        in_degree = {node: 0 for node in self.nodes}
        for node in self.nodes:
            unique_inputs = set()
            for inp in node.inputs:
                if inp in in_degree and inp.id not in unique_inputs:
                    unique_inputs.add(inp.id)
                    in_degree[node] += 1

        queue = [n for n in self.nodes if in_degree[n] == 0]
        result = []

        while queue:
            node = queue.pop(0)
            result.append(node)
            for other in self.nodes:
                if node in other.inputs:
                    in_degree[other] -= 1
                    if in_degree[other] == 0:
                        queue.append(other)

        return result

    def consumer_map(self) -> Dict[int, List[Node]]:
        """Build mapping: node_id -> list of consumer nodes."""
        consumers: Dict[int, List[Node]] = {n.id: [] for n in self.nodes}
        for node in self.nodes:
            for inp in node.inputs:
                if inp.id in consumers:
                    consumers[inp.id].append(node)
        return consumers

    def liveness_analysis(self) -> Dict[Node, Tuple[int, int]]:
        topo = self.topological_sort()
        node_to_idx = {n: i for i, n in enumerate(topo)}
        live_ranges = {}
        for node in topo:
            first_use = node_to_idx[node]
            last_use = first_use
            for other in topo:
                if node in other.inputs:
                    last_use = max(last_use, node_to_idx[other])
            live_ranges[node] = (first_use, last_use)
        return live_ranges

    def print_graph(self):
        print(f"Graph: {self.name}")
        print(f"Inputs: {[n.name for n in self.inputs]}")
        print(f"Outputs: {[n.name for n in self.outputs]}")
        print("\nNodes (topological order):")
        for node in self.topological_sort():
            inputs_str = ", ".join(n.name for n in node.inputs)
            print(f"  {node.name}: {node.op_type.name}({inputs_str}) -> {node.shape}")
