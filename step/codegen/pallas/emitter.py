"""
Pallas (TPU) code generation from scheduled fusion groups.

Every fusion group becomes one ``pl.pallas_call``. Its grid follows the group's schedule:
batch dimensions outermost, then the core dimensions in the selected loop order, each split
into blocks of the selected memory tile. The block shape and index map of every operand
follow from the dimension each of its axes carries (``label_axes``). Pallas copies a block
again only when its block index changes between grid steps, which is the operand
placement the cost model scores (``hardware_tpu.block_placements``).

Two kernel forms cover the groups the partitioner produces:
  * contraction groups: operand prologues, one or more matmuls sharing the contraction
    axis (innermost grid axis, float32 accumulators in VMEM scratch) and an epilogue
    applied on the last contraction step;
  * row groups: elementwise and reduction operations on blocks that hold the reduced
    axes whole.
Groups with a softmax between two matmuls take the same grid, block shapes and index maps
from their schedule, with the streaming key/value axis innermost and sequential; their axis
labels, kernel body and lowering choices come from ``attention``.
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from ...analysis.dimensions import DimRole
from ...ir.graph import Graph, Node, OpType
from ...schedule import hardware_tpu as hw
from . import attention
from .ops import BINARY, JNP_DTYPE, REDUCTION, UNARY

ONE = '1'      # size-1 (broadcast) axis
FULL = '*'     # axis held whole in every block


class UnsupportedGroup(Exception):
    """The group's structure has no Pallas lowering in this emitter."""


# =============================================================================
# AXIS LABELS
# =============================================================================

def _norm_axis(axis: int, rank: int) -> int:
    return axis + rank if axis < 0 else axis


def _transpose_perm(node: Node) -> List[int]:
    rank = len(node.shape)
    perm = list(range(rank))
    dims = node.params.get('transpose_dims')
    if dims is not None:
        a, b = (_norm_axis(d, rank) for d in dims)
    else:
        a, b = rank - 2, rank - 1
    perm[a], perm[b] = perm[b], perm[a]
    return perm


def label_axes(group) -> Dict[int, List[Optional[str]]]:
    """Assign to every axis of every tensor in ``group`` the dimension it carries.

    Matmul operands are labeled from the group's M/K/N/batch dimensions, other groups from
    the tensor whose shape matches the dimension list; labels then propagate through
    elementwise broadcasting, reductions, transposes, slices and concatenations.
    """
    dims = group.dims
    compute = [n for n in group.nodes if not n.is_input()]
    tensors = {}
    for n in compute:
        tensors[n.id] = n
        for i in n.inputs:
            tensors[i.id] = i
    labels = {nid: [ONE if s == 1 else None for s in t.shape] for nid, t in tensors.items()}

    def put(node, axis, lab):
        cur = labels[node.id][axis]
        if lab is None or cur == lab or cur == ONE:
            return False
        if node.shape[axis] == 1:
            return False
        if cur is None or (cur == FULL and lab != FULL):
            labels[node.id][axis] = lab
            return True
        if lab == FULL:
            return False
        raise UnsupportedGroup(f"axis {axis} of {node.name} carries both {cur} and {lab}")

    def sync(a, i, b, j):
        la, lb = labels[a.id][i], labels[b.id][j]
        changed = False
        if la not in (None, ONE):
            changed |= put(b, j, la)
        if lb not in (None, ONE):
            changed |= put(a, i, lb)
        return changed

    matmuls = [n for n in compute if n.op_type == OpType.MATMUL]
    if matmuls:
        for mm in matmuls:
            lhs, rhs = mm.inputs
            r = len(mm.shape)
            for name, node, axis in (('M', lhs, -2), ('K', lhs, -1), ('K', rhs, -2),
                                     ('N', rhs, -1), ('M', mm, -2), ('N', mm, -1)):
                if name not in dims or node.shape[axis] != dims[name].size:
                    raise UnsupportedGroup("matmuls of the group do not share M/K/N")
                put(node, len(node.shape) + axis, name)
            for j in range(r - 2):
                name = f'b{j}'
                if name in dims and dims[name].size == mm.shape[j]:
                    put(mm, j, name)
    else:
        sizes = [d.size for d in dims.values()]
        for t in tensors.values():
            if list(t.shape) == sizes:
                for axis, name in enumerate(dims):
                    put(t, axis, name)
                break

    changed = True
    while changed:
        changed = False
        for n in compute:
            op = n.op_type
            rank = len(n.shape)
            if op in BINARY or op in UNARY or op == OpType.WHERE:
                for inp in n.inputs:
                    q = len(inp.shape)
                    for i in range(q):
                        j = i + rank - q
                        if j >= 0 and inp.shape[i] == n.shape[j]:
                            changed |= sync(inp, i, n, j)
            elif op in REDUCTION:
                if not n.params.get('keepdims', False):
                    raise UnsupportedGroup("reductions without keepdims")
                axis = _norm_axis(n.params.get('axis', -1), rank)
                for i in range(rank):
                    if i != axis:
                        changed |= sync(n.inputs[0], i, n, i)
            elif op == OpType.TRANSPOSE:
                for j, i in enumerate(_transpose_perm(n)):
                    changed |= sync(n.inputs[0], i, n, j)
            elif op == OpType.SLICE:
                axis = _norm_axis(n.params['slice_spec'][0], rank)
                for i in range(rank):
                    if i != axis:
                        changed |= sync(n.inputs[0], i, n, i)
                changed |= put(n, axis, FULL)
            elif op == OpType.CONCAT:
                axis = _norm_axis(n.params.get('axis', 0), rank)
                for inp in n.inputs:
                    for i in range(rank):
                        if i != axis:
                            changed |= sync(inp, i, n, i)
                    changed |= put(inp, axis, FULL)
            elif op == OpType.MATMUL:
                for inp in n.inputs:
                    q = len(inp.shape)
                    for i in range(q - 2):
                        j = i + rank - q
                        if j >= 0 and inp.shape[i] == n.shape[j]:
                            changed |= sync(inp, i, n, j)
            elif op == OpType.VIEW:
                src, dst = n.inputs[0], n
                si = [i for i, s in enumerate(src.shape) if s != 1]
                di = [i for i, s in enumerate(dst.shape) if s != 1]
                if [src.shape[i] for i in si] != [dst.shape[i] for i in di]:
                    raise UnsupportedGroup("reshapes other than adding or removing unit axes")
                for i, j in zip(si, di):
                    changed |= sync(src, i, dst, j)
            else:
                raise UnsupportedGroup(f"no Pallas lowering for {op.name}")

    for nid, labs in labels.items():
        t = tensors[nid]
        if t.op_type == OpType.CONSTANT and not t.shape:
            continue
        if any(lab is None for lab in labs):
            raise UnsupportedGroup(f"axes of {t.name} could not be labeled")
    return labels


# =============================================================================
# KERNEL PLAN
# =============================================================================

@dataclass
class _Operand:
    node: Node
    shape: Tuple[int, ...]              # array shape passed to pallas_call
    labels: List[str]
    block: Tuple[Optional[int], ...]    # None = squeezed
    index: Tuple[str, ...]              # index-map entries (grid variable names or '0')
    reshape: bool = False               # rank-1 input passed as (1, n)
    fetch_share: float = 1.0            # share of block index changes that copy a block


@dataclass
class _Plan:
    group: object
    tiles: Dict[str, int]
    labels: Dict[int, List[Optional[str]]]
    grid: List[Tuple[str, int]]                     # (axis name, extent), outermost first
    inputs: List[_Operand] = field(default_factory=list)
    outputs: List[_Operand] = field(default_factory=list)
    matmuls: List[Node] = field(default_factory=list)
    prologue: Set[int] = field(default_factory=set)
    cached_lhs: List[Node] = field(default_factory=list)
    nk: int = 1
    attention: Optional[Dict] = None                # attention.match() of the group
    lowering: Dict[str, int] = field(default_factory=dict)


def _tile(name, dims, tiles):
    d = dims[name]
    if d.role == DimRole.BATCH:
        return 1
    return tiles.get(name, d.size)


def _block_of(shape, labs, dims, tiles, full_dims=()):
    block = []
    for s, lab in zip(shape, labs):
        if lab in (ONE, FULL) or lab is None:
            block.append(s if lab != ONE else 1)
        elif lab in full_dims or s != dims[lab].size:
            block.append(s)
        else:
            block.append(_tile(lab, dims, tiles))
    return block


def _in_kernel_shape(shape, labs, dims, tiles, full_dims=()):
    block = _block_of(shape, labs, dims, tiles, full_dims)
    lead = len(shape) - 2
    return tuple(b for i, b in enumerate(block) if not (i < lead and b == 1))


def _operand(node, labels, dims, tiles, grid_names, full_dims=()):
    shape, labs, reshape = tuple(node.shape), list(labels[node.id]), False
    if len(shape) == 1:
        shape, labs, reshape = (1,) + shape, [ONE] + labs, True
    block = _block_of(shape, labs, dims, tiles, full_dims)
    lead = len(shape) - 2
    spec, index = [], []
    for i, (b, lab) in enumerate(zip(block, labs)):
        tiled = lab in grid_names and lab not in full_dims and (
            dims[lab].role == DimRole.BATCH or b < shape[i])
        index.append(lab if tiled else '0')
        spec.append(None if (i < lead and b == 1) else b)
    return _Operand(node=node, shape=shape, labels=labs, block=tuple(spec),
                    index=tuple(index), reshape=reshape)


def _ancestors(nodes, roots, members):
    seen, stack = set(), [r for r in roots if r.id in members]
    while stack:
        n = stack.pop()
        if n.id in seen:
            continue
        seen.add(n.id)
        stack.extend(i for i in n.inputs if i.id in members)
    return seen


def _reduces_over(nodes, ids, labels, dim):
    for n in nodes:
        if n.id in ids and n.op_type in REDUCTION:
            axis = _norm_axis(n.params.get('axis', -1), len(n.shape))
            if labels[n.inputs[0].id][axis] == dim:
                return True
    return False


def _grid(group, order: List[str], tiles):
    grid = []
    for name in order:
        d = group.dims[name]
        extent = d.size if d.role == DimRole.BATCH else math.ceil(d.size / tiles.get(name, d.size))
        grid.append((name, extent))
    return grid


def _attention_plan(group, spec: Dict, tiles: Dict[str, int], order: List[str],
                    lowering: Dict[str, int]) -> _Plan:
    """Plan of an attention group: grid (batch, query, key/value), operands Q, K, V, output.

    The head dimension is held whole and has no grid axis. With repeated K/V heads read in
    place, the head entry of the K and V index maps is divided by the repetition; with a
    copy, K and V are passed with all heads.
    """
    dims = group.dims
    labels = attention.labels(group, spec)
    d_dim = labels[spec['q'].id][-1]
    kv_dim = labels[spec['k'].id][-2]
    if _tile(d_dim, dims, tiles) < dims[d_dim].size:
        raise UnsupportedGroup("tiled head dimension")
    order = [n for n in order if n != d_dim]
    if order[-1] != kv_dim:
        raise UnsupportedGroup("the key/value axis must be the innermost grid axis")
    plan = _Plan(group=group, tiles=tiles, labels=labels, grid=_grid(group, order, tiles),
                 attention=spec, lowering=dict(lowering))
    grid_names = {name for name, _ in plan.grid}
    q_dim = labels[spec['q'].id][-2]
    tq, tkv = attention.block_sizes(group, tiles)
    rep = spec['repeat']
    for inp in group.external_inputs:
        if inp.op_type == OpType.CONSTANT:
            continue
        op = _operand(inp, labels, dims, tiles, grid_names)
        if inp is spec['k'] or inp is spec['v']:
            block, index, shape = list(op.block), list(op.index), list(op.shape)
            if rep > 1:
                block[1] = None
                if lowering.get('share_kv_heads'):
                    index[1] = f'{index[1]} // {rep}'
                else:
                    shape[1] *= rep
            if index[2] != '0':
                index[2] = attention.kv_index(spec, q_dim, index[2], tq, tkv, lowering)
            op = _Operand(node=inp, shape=tuple(shape), labels=op.labels, block=tuple(block),
                          index=tuple(index),
                          fetch_share=attention.fetch_share(spec, tq, tkv, lowering))
        plan.inputs.append(op)
    plan.outputs.append(_operand(spec['out'], labels, dims, tiles, grid_names))
    plan.nk = dict(plan.grid)[kv_dim]
    return plan


def build_plan(group, tiles: Dict[str, int], order: List[str],
               lowering: Optional[Dict[str, int]] = None) -> _Plan:
    """Block shapes, index maps and kernel structure of ``group`` for ``tiles``/``order``."""
    spec = attention.match(group)
    if spec is not None:
        return _attention_plan(group, spec, tiles, order, lowering or {})
    dims = group.dims
    labels = label_axes(group)
    plan = _Plan(group=group, tiles=tiles, labels=labels, grid=_grid(group, order, tiles))
    grid_names = {name for name, _ in plan.grid}
    members = {n.id for n in group.nodes if not n.is_input()}
    plan.matmuls = [n for n in group.nodes if n.op_type == OpType.MATMUL]

    full_lhs: Set[str] = set()
    lhs_ids: Set[int] = set()
    if plan.matmuls:
        if grid_names and plan.grid[-1][0] != 'K':
            raise UnsupportedGroup("the contraction axis must be the innermost grid axis")
        k_tile = tiles.get('K', dims['K'].size)
        plan.nk = math.ceil(dims['K'].size / k_tile)
        lhs_ids = _ancestors(group.nodes, [m.inputs[0] for m in plan.matmuls], members)
        rhs_ids = _ancestors(group.nodes, [m.inputs[1] for m in plan.matmuls], members)
        plan.prologue = lhs_ids | rhs_ids
        if _reduces_over(group.nodes, rhs_ids, labels, 'K') and plan.nk > 1:
            raise UnsupportedGroup("right-operand prologue reduces over a tiled K")
        if _reduces_over(group.nodes, lhs_ids, labels, 'K') and plan.nk > 1:
            full_lhs = {'K'}
            for m in plan.matmuls:
                if m.inputs[0] not in plan.cached_lhs:
                    plan.cached_lhs.append(m.inputs[0])

    for n in group.nodes:
        if n.op_type in REDUCTION and n.id not in plan.prologue:
            axis = _norm_axis(n.params.get('axis', -1), len(n.shape))
            lab = labels[n.inputs[0].id][axis]
            if lab in dims and _tile(lab, dims, tiles) < dims[lab].size:
                raise UnsupportedGroup(f"reduction over the tiled dimension {lab}")
        if n.op_type == OpType.SLICE:
            axis = _norm_axis(n.params['slice_spec'][0], len(n.shape))
            lab = labels[n.inputs[0].id][axis]
            if lab in dims and _tile(lab, dims, tiles) < dims[lab].size:
                raise UnsupportedGroup(f"slice along the tiled dimension {lab}")

    for inp in group.external_inputs:
        if inp.op_type == OpType.CONSTANT:
            if inp.shape:
                raise UnsupportedGroup("tensor constants")
            continue
        uses_lhs = full_lhs and (
            any(m.inputs[0] is inp for m in plan.matmuls) or
            any(inp in n.inputs for n in group.nodes if n.id in lhs_ids))
        plan.inputs.append(_operand(inp, labels, dims, tiles, grid_names,
                                    full_lhs if uses_lhs else ()))
    for out in group.external_outputs:
        if out.id in plan.prologue:
            raise UnsupportedGroup("group outputs computed before the matmul")
        plan.outputs.append(_operand(out, labels, dims, tiles, grid_names))
    return plan


def vmem_bytes(group, tiles: Dict[str, int],
               lowering: Optional[Dict[str, int]] = None) -> Tuple[Optional[int], int]:
    """(estimated VMEM bytes, limit) of the kernel emitted for ``tiles``; None if unsupported."""
    try:
        plan = build_plan(group, tiles, _default_order(group), lowering)
    except UnsupportedGroup:
        return None, hw.VMEM_LIMIT_BYTES
    if plan.attention is not None:
        tq, tkv = attention.block_sizes(group, tiles)
        footprint = attention.vmem_bytes(plan.attention, tq, tkv, plan.lowering)
        return footprint, hw.VMEM_LIMIT_BYTES
    dims = group.dims
    total = 0
    for op in plan.inputs + plan.outputs:
        b = hw.dtype_bytes(op.node.dtype)
        for s in op.block:
            b *= s if s is not None else 1
        total += 2 * b
    intermediates = []
    for n in group.nodes:
        if n.is_input():
            continue
        shape = _in_kernel_shape(n.shape, plan.labels[n.id], dims, tiles,
                                 ('K',) if plan.cached_lhs and n.id in plan.prologue else ())
        intermediates.append(4 * math.prod(shape))
    total += sum(intermediates)
    if plan.matmuls:
        tm = _tile('M', dims, tiles)
        tn = _tile('N', dims, tiles)
        total += len(plan.matmuls) * tm * tn * 4
        total += len(plan.cached_lhs) * tm * dims['K'].size * 2
    return total, hw.VMEM_LIMIT_BYTES


def input_blocks(group, tiles: Dict[str, int], order: List[str],
                 lowering: Optional[Dict[str, int]] = None
                 ) -> Optional[List[Tuple[Node, Set[str], int]]]:
    """(input, dimensions its block index follows, bytes copied per index change) per input."""
    try:
        plan = build_plan(group, tiles, order, lowering)
    except UnsupportedGroup:
        return None
    out = []
    for op in plan.inputs:
        dims = {lab for lab, idx in zip(op.labels, op.index) if idx != '0'}
        nbytes = hw.dtype_bytes(op.node.dtype) * math.prod(b for b in op.block if b is not None)
        if op.fetch_share != 1.0:
            nbytes = int(round(nbytes * op.fetch_share))
        out.append((op.node, dims, nbytes))
    return out


def body_elements(group, tiles: Dict[str, int],
                  order: Optional[List[str]] = None) -> Optional[Dict[int, int]]:
    """Elements each compute node processes over the whole kernel for ``tiles``.

    The kernel body runs once per grid step on blocks, so a node's work is its block size
    times the number of steps that execute it: epilogue nodes run once per output block,
    a cached left-operand prologue once per step of the grid axes down to M (``order``),
    everything else on every step.
    None if the group has no Pallas lowering here or is an attention group, whose work
    comes from ``attention.body_cost``.
    """
    if attention.match(group) is not None:
        return None
    try:
        plan = build_plan(group, tiles, order or _default_order(group))
    except UnsupportedGroup:
        return None
    dims = group.dims
    steps = math.prod(e for _, e in plan.grid)
    names = [name for name, _ in plan.grid]
    m_steps = math.prod(e for name, e in plan.grid[:names.index('M') + 1]) if 'M' in names \
        else math.prod(e for name, e in plan.grid if dims[name].role == DimRole.BATCH)
    cached = _ancestors(group.nodes, plan.cached_lhs,
                        {n.id for n in group.nodes if not n.is_input()})
    work = {}
    for n in group.nodes:
        if n.is_input() or n.op_type == OpType.MATMUL:
            continue
        full = ('K',) if n.id in cached else ()
        src = n.inputs[0] if n.op_type in REDUCTION else n
        elements = math.prod(_in_kernel_shape(src.shape, plan.labels[src.id], dims, tiles, full))
        if n.id in cached:
            runs = m_steps
        elif plan.matmuls and n.id not in plan.prologue:
            runs = steps // plan.nk
        else:
            runs = steps
        work[n.id] = elements * runs
    return work


def _default_order(group) -> List[str]:
    rank = {DimRole.BATCH: 0, DimRole.STREAMING: 2, DimRole.CONTRACTION: 3}
    return sorted(group.dims, key=lambda n: rank.get(group.dims[n].role, 1))


# =============================================================================
# CODE GENERATION
# =============================================================================

def _ident(name: str) -> str:
    out = ''.join(c if c.isalnum() or c == '_' else '_' for c in name)
    return out if out and not out[0].isdigit() else f'v_{out}'


def _literal(node: Node) -> str:
    return repr(float(node.params.get('value', 0.0)))


class _Body:
    """Emits the statements of one kernel body."""

    def __init__(self, plan: _Plan):
        self.plan = plan
        self.lines: List[str] = []
        self.vars: Dict[int, Tuple[str, bool]] = {}   # node id -> (expression, is_float32)
        self.counter = 0
        self.dims = plan.group.dims

    def new(self, expr: str, indent: int) -> str:
        name = f'v{self.counter}'
        self.counter += 1
        self.lines.append('    ' * indent + f'{name} = {expr}')
        return name

    def f32(self, node: Node, indent: int) -> str:
        if node.op_type == OpType.CONSTANT and not node.shape:
            return _literal(node)
        expr, is_f32 = self.vars[node.id]
        if is_f32:
            return expr
        cast = self.new(f'{expr}.astype(jnp.float32)', indent)
        self.vars[node.id] = (cast, True)
        return cast

    def axis(self, node: Node, axis: int) -> int:
        return _norm_axis(axis, len(node.shape)) - len(node.shape)

    def compute(self, node: Node, indent: int):
        op = node.op_type
        if op in BINARY:
            a, b = (self.f32(i, indent) for i in node.inputs)
            expr = BINARY[op].format(a, b)
        elif op in UNARY:
            expr = UNARY[op].format(self.f32(node.inputs[0], indent))
        elif op in REDUCTION:
            src = node.inputs[0]
            expr = REDUCTION[op].format(self.f32(src, indent),
                                        axis=self.axis(src, node.params.get('axis', -1)))
        elif op == OpType.SLICE:
            axis, start, end = node.params['slice_spec']
            neg = self.axis(node, axis)
            idx = ['...', f'{start}:{end}'] + [':'] * (-neg - 1)
            expr = f'{self.vars[node.inputs[0].id][0]}[{", ".join(idx)}]'
            self.vars[node.id] = (self.new(expr, indent), self.vars[node.inputs[0].id][1])
            return
        elif op == OpType.CONCAT:
            parts = ', '.join(self.f32(i, indent) for i in node.inputs)
            expr = f'jnp.concatenate([{parts}], axis={self.axis(node, node.params.get("axis", 0))})'
        elif op in (OpType.TRANSPOSE, OpType.VIEW):
            src = node.inputs[0]
            shape = _in_kernel_shape(node.shape, self.plan.labels[node.id], self.dims,
                                     self.plan.tiles)
            if op == OpType.TRANSPOSE:
                perm = _transpose_perm(node)
                lead = len(node.shape) - len(shape)
                perm = tuple(p - lead for p in perm[lead:])
                expr = f'jnp.transpose({self.vars[src.id][0]}, {perm})'
            else:
                expr = f'{self.vars[src.id][0]}.reshape({shape})'
            self.vars[node.id] = (self.new(expr, indent), self.vars[src.id][1])
            return
        else:
            raise UnsupportedGroup(f"no Pallas lowering for {op.name}")
        self.vars[node.id] = (self.new(expr, indent), True)


def _mxu_operand(body: _Body, node: Node, indent: int, dtype: str) -> Tuple[str, List[str]]:
    """Expression feeding ``node`` to the MXU and the labels of its physical axes.

    Transposes in front of a matmul are not materialized: the contraction axis is chosen
    on the untransposed block.
    """
    labels = body.plan.labels
    while node.op_type == OpType.TRANSPOSE and node.id not in body.vars:
        node = node.inputs[0]
    expr, is_f32 = body.vars[node.id]
    if is_f32 or node.dtype != dtype:
        expr = f'{expr}.astype({JNP_DTYPE[dtype]})'
    block = _block_of(node.shape, labels[node.id], body.dims, body.plan.tiles)
    lead = len(node.shape) - 2
    labs = [lab for i, lab in enumerate(labels[node.id]) if not (i < lead and block[i] == 1)]
    return expr, labs


def _tuple(items) -> str:
    items = [str(i) for i in items]
    return f'({items[0]},)' if len(items) == 1 else f'({", ".join(items)})'


def _emit_group(gi: int, group, graph: Graph, vmem_limit: int) -> Tuple[List[str], str]:
    """Source of the kernel and call wrapper for one group; returns (lines, function name)."""
    schedule = group.schedule
    if schedule is None or not schedule.dim_order:
        raise UnsupportedGroup("group has no schedule")
    tiles = {ds.name: ds.tile_size for ds in schedule.dim_order
             if group.dims[ds.name].role != DimRole.BATCH}
    order = [ds.name for ds in schedule.dim_order]

    plan = build_plan(group, tiles, order, schedule.lowering)
    fn = f'_group{gi}'
    if plan.attention is not None:
        return _emit_attention(fn, plan, vmem_limit)
    dims = group.dims
    grid_vars = [name for name, _ in plan.grid]
    body = _Body(plan)
    lines: List[str] = []

    n_out = len(plan.outputs)
    ref_names = [f'{_ident(op.node.name)}_ref' for op in plan.inputs] + \
                [f'out{i}_ref' for i in range(n_out)]
    acc_names = [f'acc{i}_ref' for i in range(len(plan.matmuls))]
    cache_names = [f'lhs{i}_ref' for i in range(len(plan.cached_lhs))]
    lines.append(f'def {fn}_kernel({", ".join(ref_names + acc_names + cache_names)}):')

    for op, ref in zip(plan.inputs, ref_names):
        body.vars[op.node.id] = (f'{ref}[...]', False)

    nodes = [n for n in graph.topological_sort() if n.id in {m.id for m in group.nodes}
             and not n.is_input()]

    if plan.matmuls:
        k_axis = grid_vars.index('K')
        m_axis = grid_vars.index('M')
        k_tile = _tile('K', dims, tiles)
        body.lines.append(f'    k = pl.program_id({k_axis})')
        body.lines.append('')
        body.lines.append('    @pl.when(k == 0)')
        body.lines.append('    def _init():')
        for acc in acc_names:
            body.lines.append(f'        {acc}[...] = jnp.zeros({acc}.shape, jnp.float32)')
        body.lines.append('')

        cached_ids = {n.id for n in plan.cached_lhs}
        lhs_chain = _ancestors(group.nodes, plan.cached_lhs,
                               {n.id for n in group.nodes if not n.is_input()})
        if plan.cached_lhs:
            inner = [f'pl.program_id({a}) == 0' for a in range(m_axis + 1, len(grid_vars))]
            body.lines.append(f'    @pl.when({" & ".join("(" + c + ")" for c in inner) or "True"})')
            body.lines.append('    def _prologue():')
            for n in nodes:
                if n.id in lhs_chain:
                    body.compute(n, 2)
            for n, cache in zip(plan.cached_lhs, cache_names):
                expr, _ = body.vars[n.id]
                body.lines.append(f'        {cache}[...] = {expr}.astype({cache}.dtype)')
            body.lines.append('')
            for n, cache in zip(plan.cached_lhs, cache_names):
                k_start = f'pl.multiple_of(k * {k_tile}, {k_tile})'
                sliced = body.new(f'{cache}[:, pl.ds({k_start}, {k_tile})]', 1)
                body.vars[n.id] = (sliced, False)
        for n in nodes:
            if n.id in plan.prologue and n.id not in lhs_chain and n.op_type != OpType.MATMUL:
                if n.op_type == OpType.TRANSPOSE and all(
                        c.op_type == OpType.MATMUL for c in group.nodes if n in c.inputs):
                    continue
                body.compute(n, 1)
        for mm, acc in zip(plan.matmuls, acc_names):
            a, la = _mxu_operand(body, mm.inputs[0], 1, mm.dtype)
            b, lb = _mxu_operand(body, mm.inputs[1], 1, mm.dtype)
            if mm.inputs[0].id in cached_ids:
                la = ['M', 'K']
            ca, cb = la.index('K'), lb.index('K')
            dnums = f'((({ca},), ({cb},)), ((), ()))'
            body.lines.append(f'    {acc}[...] += lax.dot_general({a}, {b}, {dnums}, '
                              f'preferred_element_type=jnp.float32)')
        body.lines.append('')
        body.lines.append(f'    @pl.when(k == {plan.nk - 1})')
        body.lines.append('    def _epilogue():')
        for mm, acc in zip(plan.matmuls, acc_names):
            body.vars[mm.id] = (body.new(f'{acc}[...]', 2), True)
        for n in nodes:
            if n.id not in plan.prologue and n.op_type != OpType.MATMUL:
                body.compute(n, 2)
        out_indent = 2
    else:
        for n in nodes:
            body.compute(n, 1)
        out_indent = 1
    for i, op in enumerate(plan.outputs):
        expr, _ = body.vars[op.node.id]
        body.lines.append('    ' * out_indent + f'out{i}_ref[...] = {expr}.astype(out{i}_ref.dtype)')
    lines.extend(body.lines)
    lines.append('')
    lines.append('')

    scratch = []
    if plan.matmuls:
        tm, tn = _tile('M', dims, tiles), _tile('N', dims, tiles)
        scratch += [f'pltpu.VMEM(({tm}, {tn}), jnp.float32)'] * len(plan.matmuls)
        for n in plan.cached_lhs:
            scratch.append(f'pltpu.VMEM(({tm}, {dims["K"].size}), {JNP_DTYPE[n.dtype]})')
    sequential = {name for name, _ in plan.grid if name == 'K' or plan.cached_lhs}
    lines.extend(_call_lines(fn, plan, scratch, sequential, vmem_limit))
    return lines, fn


def _call_lines(fn: str, plan: _Plan, scratch: List[str], sequential: Set[str],
                vmem_limit: int, prologue: Optional[List[str]] = None) -> List[str]:
    """Source of the call wrapper: the pallas_call with the plan's grid and block specs."""
    grid_vars = [name for name, _ in plan.grid]
    args = [_ident(op.node.name) for op in plan.inputs]
    lines = [f'def {fn}({", ".join(args)}):']
    lines.extend(prologue or [])
    lam = f'lambda {", ".join(grid_vars)}: '

    def spec_src(op):
        return f'pl.BlockSpec({_tuple(op.block)}, {lam}{_tuple(op.index)})'

    lines.append('    return pl.pallas_call(')
    lines.append(f'        {fn}_kernel,')
    lines.append(f'        grid={_tuple(e for _, e in plan.grid)},')
    lines.append('        in_specs=[')
    for op in plan.inputs:
        lines.append(f'            {spec_src(op)},')
    lines.append('        ],')
    outs = [f'jax.ShapeDtypeStruct({op.shape}, {JNP_DTYPE.get(op.node.dtype, "jnp.bfloat16")})'
            for op in plan.outputs]
    lines.append(f'        out_specs=[{", ".join(spec_src(op) for op in plan.outputs)}],')
    lines.append(f'        out_shape=[{", ".join(outs)}],')
    if scratch:
        lines.append(f'        scratch_shapes=[{", ".join(scratch)}],')
    semantics = ['"arbitrary"' if name in sequential else '"parallel"' for name in grid_vars]
    lines.append('        compiler_params=pltpu.CompilerParams(')
    lines.append(f'            dimension_semantics={_tuple(semantics)},')
    lines.append(f'            vmem_limit_bytes={vmem_limit}),')
    call_args = [f'{a}.reshape(1, -1)' if op.reshape else a for a, op in zip(args, plan.inputs)]
    lines.append(f'    )({", ".join(call_args)})')
    lines.append('')
    lines.append('')
    return lines


def _emit_attention(fn: str, plan: _Plan, vmem_limit: int) -> Tuple[List[str], str]:
    """Source of an attention group: online-softmax body and the generic call wrapper."""
    spec, group = plan.attention, plan.group
    tq, tkv = attention.block_sizes(group, plan.tiles)
    grid_vars = [name for name, _ in plan.grid]
    q_dim = plan.labels[spec['q'].id][-2]
    kv_dim = plan.labels[spec['k'].id][-2]
    refs = {op.node.id: f'{_ident(op.node.name)}_ref' for op in plan.inputs}
    names = {'q': refs[spec['q'].id], 'k': refs[spec['k'].id], 'v': refs[spec['v'].id],
             'out': 'out0_ref', 'm': 'm_ref', 'l': 'l_ref', 'acc': 'acc_ref'}
    params = [refs[op.node.id] for op in plan.inputs] + ['out0_ref', 'm_ref', 'l_ref', 'acc_ref']
    lines = attention.kernel_lines(fn, spec, params, names, grid_vars.index(q_dim),
                                   grid_vars.index(kv_dim), tq, tkv, plan.nk, plan.lowering)
    d = spec['head_dim']
    scratch = [f'pltpu.VMEM(({tq}, {attention.LANES}), jnp.float32)'] * 2 + \
              [f'pltpu.VMEM(({tq}, {d}), jnp.float32)']
    prologue = []
    if spec['repeat'] > 1 and not plan.lowering.get('share_kv_heads'):
        for x in ('k', 'v'):
            name = _ident(spec[x].name)
            prologue.append(f'    {name} = jnp.repeat({name}, {spec["repeat"]}, axis=1)')
    lines.extend(_call_lines(fn, plan, scratch, {kv_dim}, vmem_limit, prologue))
    return lines, fn


def _group_order(groups) -> List[int]:
    produced = {}
    for gi, g in enumerate(groups):
        for o in g.external_outputs:
            produced[o.id] = gi
    order, done = [], set()

    def visit(gi):
        if gi in done:
            return
        done.add(gi)
        for i in groups[gi].external_inputs:
            if i.id in produced and produced[i.id] != gi:
                visit(produced[i.id])
        order.append(gi)

    for gi in range(len(groups)):
        visit(gi)
    return order


class PallasEmitter:
    """Generates a JAX module with one jitted entry point for the whole graph."""

    def emit_kernel(self, groups, graph: Graph, intents: Optional[dict] = None) -> str:
        lines = [
            'import jax',
            'import jax.numpy as jnp',
            'from jax import lax',
            'from jax.experimental import pallas as pl',
            'from jax.experimental.pallas import tpu as pltpu',
        ]
        lines += ['', '']
        calls = []
        for gi in _group_order(groups):
            group_lines, fn = _emit_group(gi, groups[gi], graph, hw.VMEM_LIMIT_BYTES)
            lines.extend(group_lines)
            calls.append((gi, fn))

        values = {inp.id: _ident(inp.name) for inp in graph.inputs}
        lines.append('@jax.jit')
        lines.append(f'def {graph.name}_kernel({", ".join(values[i.id] for i in graph.inputs)}):')
        for gi, fn in calls:
            g = groups[gi]
            args = []
            for inp in g.external_inputs:
                if inp.op_type == OpType.CONSTANT and not inp.shape:
                    continue
                args.append(values[inp.id])
            outs = [f'{_ident(o.name)}' for o in g.external_outputs]
            for o, name in zip(g.external_outputs, outs):
                values[o.id] = name
            lines.append(f'    {", ".join(outs)}, = {fn}({", ".join(args)})')
        results = [values[o.id] for o in graph.outputs]
        lines.append(f'    return {results[0]}' if len(results) == 1
                     else f'    return ({", ".join(results)})')
        lines.append('')
        return '\n'.join(lines)
