"""
Dimension Analysis for STEP.

Infers dimension roles (spatial, contraction, reduction, batch, streaming)
for any subgraph using a declarative transform table.
"""

from enum import Enum
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple, Optional, Any

from ..ir.graph import Node, OpType, ELEMENTWISE_OPS, REDUCTION_OPS, STRUCTURAL_OPS


class DimRole(Enum):
    SPATIAL = 'spatial'          # Preserved, parallelizable (affine)
    CONTRACTION = 'contraction'  # Eliminated via accumulation (sequential)
    REDUCTION = 'reduction'      # Eliminated via fold (sequential)
    BATCH = 'batch'              # Independent outer iteration
    STREAMING = 'streaming'      # Shared sequential across fused stages


@dataclass
class DimInfo:
    name: str
    size: int
    role: DimRole
    iteration: str    # 'affine' | 'sequential'
    access: str       # 'direct' | 'indirect' | 'data_dependent'
    # Indirect access metadata (None for direct access)
    schedule_input: Optional[str] = None   # Input name providing iteration indices
    count_input: Optional[str] = None      # Input name providing valid iteration counts
    max_iterations: Optional[int] = None   # Compile-time upper bound on iterations

    @property
    def is_sequential(self) -> bool:
        return self.iteration == 'sequential'

    @property
    def is_affine(self) -> bool:
        return self.iteration == 'affine'

    @property
    def is_indirect(self) -> bool:
        return self.access in ('indirect', 'data_dependent')


@dataclass
class DimAnalysis:
    """Result of dimension analysis for a subgraph."""
    dims: Dict[str, DimInfo] = field(default_factory=dict)
    node_input_dims: Dict[int, List[Set[str]]] = field(default_factory=dict)
    node_output_dims: Dict[int, Set[str]] = field(default_factory=dict)


def analyze_matmul_dims(lhs_shape: Tuple[int, ...], rhs_shape: Tuple[int, ...]) -> Dict[str, DimInfo]:
    """Analyze dimensions of a matmul: (*, M, K) @ (*, K, N) -> (*, M, N)."""
    dims = {}

    # Batch dimensions
    lhs_batch = lhs_shape[:-2]
    rhs_batch = rhs_shape[:-2]
    for i, (lb, rb) in enumerate(zip(lhs_batch, rhs_batch)):
        size = max(lb, rb)
        dims[f'b{i}'] = DimInfo(
            name=f'b{i}', size=size, role=DimRole.BATCH,
            iteration='affine', access='direct')

    M = lhs_shape[-2]
    K = lhs_shape[-1]
    N = rhs_shape[-1]

    dims['M'] = DimInfo(name='M', size=M, role=DimRole.SPATIAL,
                       iteration='affine', access='direct')
    dims['K'] = DimInfo(name='K', size=K, role=DimRole.CONTRACTION,
                       iteration='sequential', access='direct')
    dims['N'] = DimInfo(name='N', size=N, role=DimRole.SPATIAL,
                       iteration='affine', access='direct')
    return dims


def analyze_reduction_dims(shape: Tuple[int, ...], axis: int) -> Dict[str, DimInfo]:
    """Analyze dimensions of a reduction operation."""
    dims = {}
    ndim = len(shape)
    if axis < 0:
        axis = ndim + axis

    for i, size in enumerate(shape):
        name = f'd{i}'
        if i == axis:
            role = DimRole.REDUCTION
            iteration = 'sequential'
        elif i < ndim - 2:
            role = DimRole.BATCH
            iteration = 'affine'
        else:
            role = DimRole.SPATIAL
            iteration = 'affine'
        dims[name] = DimInfo(name=name, size=size, role=role,
                            iteration=iteration, access='direct')
    return dims


def analyze_elementwise_dims(shape: Tuple[int, ...]) -> Dict[str, DimInfo]:
    """Analyze dimensions of an elementwise operation (2D core)."""
    dims = {}
    ndim = len(shape)
    for i, size in enumerate(shape):
        if i < ndim - 2:
            name = f'b{i}'
            role = DimRole.BATCH
        elif i == ndim - 2:
            name = 'M'
            role = DimRole.SPATIAL
        else:
            name = 'N'
            role = DimRole.SPATIAL
        dims[name] = DimInfo(name=name, size=size, role=role,
                            iteration='affine', access='direct')
    return dims


def analyze_softmax_dims(shape: Tuple[int, ...], axis: int = -1) -> Dict[str, DimInfo]:
    """Analyze dimensions of a softmax: reduce+normalize along axis."""
    dims = {}
    ndim = len(shape)
    if axis < 0:
        axis = ndim + axis

    for i, size in enumerate(shape):
        if i == axis:
            name = 'N' if i == ndim - 1 else f'd{i}'
            # Softmax preserves the dimension but has sequential access
            dims[name] = DimInfo(name=name, size=size, role=DimRole.SPATIAL,
                                iteration='affine', access='direct')
        elif i < ndim - 2:
            name = f'b{i}'
            dims[name] = DimInfo(name=name, size=size, role=DimRole.BATCH,
                                iteration='affine', access='direct')
        else:
            name = 'M' if i == ndim - 2 else 'N'
            dims[name] = DimInfo(name=name, size=size, role=DimRole.SPATIAL,
                                iteration='affine', access='direct')
    return dims


def analyze_group_dims(nodes: List[Node]) -> Dict[str, DimInfo]:
    """Infer dimension roles for a group of nodes.

    For matmul-containing groups: use matmul M/K/N dimensions.
    For pure elementwise/reduction groups: use output shape dimensions.
    """
    # Find matmul nodes
    matmuls = [n for n in nodes if n.op_type == OpType.MATMUL]

    if matmuls:
        # Use the first matmul's dimensions
        mm = matmuls[0]
        lhs, rhs = mm.inputs[0], mm.inputs[1]
        return analyze_matmul_dims(lhs.shape, rhs.shape)

    # Find reduction nodes
    reductions = [n for n in nodes if n.op_type in REDUCTION_OPS and n.op_type != OpType.SOFTMAX]
    if reductions:
        red = reductions[0]
        axis = red.params.get('axis', -1) if red.params.get('axis') is not None else -1
        return analyze_reduction_dims(red.inputs[0].shape, axis)

    # Find softmax nodes
    softmaxes = [n for n in nodes if n.op_type == OpType.SOFTMAX]
    if softmaxes:
        sm = softmaxes[0]
        axis = sm.params.get('axis', -1) if sm.params.get('axis') is not None else -1
        return analyze_softmax_dims(sm.shape, axis)

    # Pure elementwise: use largest output shape
    max_shape = ()
    for n in nodes:
        if not n.is_input() and len(n.shape) >= len(max_shape):
            max_shape = n.shape
    if max_shape:
        return analyze_elementwise_dims(max_shape)

    return {}


def overlay_dispatch_dims(dims: Dict[str, DimInfo],
                          dispatch_info: Dict[str, Any]) -> Dict[str, DimInfo]:
    """Overlay dispatch metadata onto dimension analysis.

    When dispatch intent is present:
    - gather mode: K/contraction dim gets access='indirect', iteration='sequential'
    - scatter mode: M/spatial dim gets access='indirect'
    Copies schedule_input and count_input from dispatch_info.
    """
    mode = dispatch_info.get('dispatch_mode', 'gather')
    tile_map = dispatch_info.get('tile_map')
    counts = dispatch_info.get('counts')
    max_iters = dispatch_info.get('max_iterations')

    for name, dim in dims.items():
        if mode == 'gather' and dim.role == DimRole.CONTRACTION:
            dims[name] = DimInfo(
                name=dim.name, size=dim.size, role=dim.role,
                iteration='sequential', access='indirect',
                schedule_input=tile_map, count_input=counts,
                max_iterations=max_iters,
            )
        elif mode == 'scatter' and dim.role == DimRole.SPATIAL and name == 'M':
            dims[name] = DimInfo(
                name=dim.name, size=dim.size, role=dim.role,
                iteration=dim.iteration, access='indirect',
                schedule_input=tile_map, count_input=counts,
                max_iterations=max_iters,
            )
    return dims
