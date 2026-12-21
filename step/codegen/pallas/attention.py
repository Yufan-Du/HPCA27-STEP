"""
Attention-specific parts of the Pallas lowering.

A group computing ``matmul(softmax(scale * matmul(Q, K^T)), V)``, with an optional causal
mask and optional head repetition of K and V (grouped-query attention), becomes one
``pl.pallas_call`` whose grid, block shapes and index maps the emitter derives from the
schedule like those of any other group: the query block is the tile of the group's spatial
dimension, the key/value block the tile of its streaming dimension, which is the innermost,
sequential grid axis. This module supplies what is particular to attention: the axis
labels of Q, K, V and the output, the kernel body, which computes the softmax over the
streamed key/value axis online (running maximum, running sum and unnormalized output of
the query block in VMEM scratch, divided by the sum on the last key/value step), and the
work, VMEM footprint and lowering choices of that body for the cost model.

The lowering (``Schedule.lowering``) holds the choices the search makes besides tiles and
loop order: the query and key sub-blocks the body splits a grid step into; with repeated
K/V heads, whether query head ``h`` reads its key and value blocks from head
``h // repeat`` in place or from a repeated copy made before the kernel; with a causal
mask, whether scores entirely above the diagonal are skipped or computed fully masked.
With one query and one key/value block per sequence the kernel classifies every
sub-block when it is generated; otherwise every grid step classifies its block, and the
index map of a skipped block repeats the last block the query block uses, so it copies
nothing.
"""

import math
from typing import Dict, List, Optional, Tuple

from ...analysis.dimensions import DimRole
from ...ir.graph import OpType

LANES = 128   # running maximum and sum of the online softmax are kept 128 lanes wide
MASK_VALUE = -1e30   # score of a masked position


def _strip_repeat(node) -> Tuple[object, int]:
    if node.op_type == OpType.REPEAT_INTERLEAVE and node.params.get('axis') == 1:
        return node.inputs[0], int(node.params['repeat_count'])
    return node, 1


def match(group) -> Optional[Dict]:
    """Operands, scale, mask and head repetition of an attention group, or None."""
    nodes = [n for n in group.nodes if not n.is_input()]
    matmuls = [n for n in nodes if n.op_type == OpType.MATMUL]
    softmaxes = [n for n in nodes if n.op_type == OpType.SOFTMAX]
    if len(matmuls) != 2 or len(softmaxes) != 1 or len(group.external_outputs) != 1:
        return None
    sm = softmaxes[0]
    if sm.params.get('axis', -1) not in (-1, len(sm.shape) - 1):
        return None
    out = next((m for m in matmuls if m.inputs[0] is sm), None)
    if out is None or group.external_outputs[0] is not out:
        return None
    scores, scale = sm.inputs[0], 1.0
    if scores.op_type == OpType.MUL:
        a, b = scores.inputs
        if b.op_type == OpType.CONSTANT and not b.shape:
            scores, scale = a, float(b.params['value'])
        elif a.op_type == OpType.CONSTANT and not a.shape:
            scores, scale = b, float(a.params['value'])
        else:
            return None
    if scores.op_type != OpType.MATMUL or scores is out:
        return None
    q, kt = scores.inputs
    kt, rep_k = _strip_repeat(kt)
    if kt.op_type != OpType.TRANSPOSE or kt.params.get('transpose_dims') is not None:
        return None
    k = kt.inputs[0]
    v, rep_v = _strip_repeat(out.inputs[1])
    if rep_k != rep_v or any(t.op_type != OpType.INPUT or len(t.shape) != 4 for t in (q, k, v)):
        return None
    if q.shape[-1] > LANES and q.shape[-1] % LANES:
        return None
    if len(nodes) != 4 + (scale != 1.0) + (rep_k > 1) * 2:
        return None
    causal = bool(group.mask_info and group.mask_info.get('mask_type') == 'causal')
    if group.mask_info and not causal:
        return None
    return {'q': q, 'k': k, 'v': v, 'out': out, 'scale': scale,
            'repeat': rep_k, 'causal': causal, 'head_dim': q.shape[-1]}


def block_sizes(group, tiles: Dict[str, int]) -> Tuple[int, int]:
    """(query block, key/value block) for the group's memory tiles."""
    dims = group.dims
    spatial = [n for n, d in dims.items() if d.role == DimRole.SPATIAL]
    streaming = [n for n, d in dims.items() if d.role == DimRole.STREAMING]
    tq = tiles.get(spatial[0], dims[spatial[0]].size) if spatial else 128
    if streaming:
        tkv = tiles.get(streaming[0], dims[streaming[0]].size)
    else:
        tkv = tq
    return tq, tkv


def vmem_bytes(spec: Dict, tq: int, tkv: int, lowering: Dict[str, int]) -> int:
    """VMEM held by one grid step (double-buffered blocks, scratch and one sub-block of scores)."""
    d = spec['head_dim']
    bq, tk = _sub_sizes(tq, tkv, lowering)
    blocks = 2 * 2 * (2 * tq * d + 2 * tkv * d)
    scratch = 4 * (tq * d + 2 * tq * LANES)
    scores = 4 * 2 * bq * tk
    return blocks + scratch + scores


def labels(group, spec: Dict) -> Dict[int, List[str]]:
    """Dimension carried by every axis of Q, K, V and the output (node id -> labels)."""
    dims = group.dims
    q_dim = next(n for n, d in dims.items() if d.role == DimRole.SPATIAL)
    kv_dim = next(n for n, d in dims.items() if d.role == DimRole.STREAMING)
    d_dim = next(n for n, d in dims.items() if d.role == DimRole.CONTRACTION)
    lead = []
    for j, s in enumerate(spec['q'].shape[:2]):
        name = f'b{j}'
        lead.append(name if name in dims and dims[name].size == s else '1')
    return {spec['q'].id: lead + [q_dim, d_dim], spec['out'].id: lead + [q_dim, d_dim],
            spec['k'].id: lead + [kv_dim, d_dim], spec['v'].id: lead + [kv_dim, d_dim]}


def _sub_sizes(tq: int, tkv: int, lowering: Dict[str, int]) -> Tuple[int, int]:
    """(query sub-block, key sub-block) of ``lowering``."""
    return lowering.get('block_q', tq), lowering.get('block_k', tkv)


def _divisors(size: int) -> List[int]:
    """Powers of two from 128 up to ``size`` that divide it, or ``size`` itself."""
    out, t = [], LANES
    while t <= size:
        if size % t == 0:
            out.append(t)
        t *= 2
    return out or [size]


def lowerings(group, spec: Dict, tiles: Dict[str, int]) -> List[Dict[str, int]]:
    """Query and key sub-blocks that divide the blocks, times the K/V head and causal choices."""
    tq, tkv = block_sizes(group, tiles)
    out = [{'block_q': bq, 'block_k': tk} for bq in _divisors(tq) for tk in _divisors(tkv)]
    if spec['repeat'] > 1:
        out = [dict(low, share_kv_heads=s) for low in out for s in (1, 0)]
    if spec['causal']:
        out = [dict(low, skip_masked_blocks=s) for low in out for s in (1, 0)]
    return out


def _static_steps(spec: Dict, tq: int, tkv: int) -> bool:
    """Whether the grid has one query and one key/value block, so the body knows its position."""
    return spec['q'].shape[-2] <= tq and spec['k'].shape[-2] <= tkv


def _classify(rows: Tuple[int, int], cols: Tuple[int, int], causal: bool, skip: bool) -> str:
    """'skip', 'full' or 'masked' for a rectangle of scores (first and last row and column)."""
    if not causal or cols[1] <= rows[0]:
        return 'full'
    if skip and cols[0] > rows[1]:
        return 'skip'
    return 'masked'


def sub_blocks(spec: Dict, tq: int, tkv: int, lowering: Dict[str, int],
               i: int = 0, j: int = 0) -> List[Tuple[int, int, str]]:
    """(row offset, column offset, class) of every sub-block of grid step (i, j).

    With one query and one key/value block the kernel classifies every sub-block when it
    is generated; otherwise it classifies the whole block at run time, so all its
    sub-blocks share the class of the block.
    """
    bq, tk = _sub_sizes(tq, tkv, lowering)
    causal, skip = spec['causal'], bool(lowering.get('skip_masked_blocks'))
    out = []
    block = _classify((i * tq, i * tq + tq - 1), (j * tkv, j * tkv + tkv - 1), causal, skip)
    for r in range(0, tq, bq):
        for c in range(0, tkv, tk):
            if _static_steps(spec, tq, tkv):
                cls = _classify((r, r + bq - 1), (c, c + tk - 1), causal, skip)
            else:
                cls = block
            out.append((r, c, cls))
    return out


def _counts(spec: Dict, tq: int, tkv: int, lowering: Dict[str, int]) -> Tuple[int, ...]:
    """(query blocks, key/value blocks, steps that compute, sub-blocks computed, masked)."""
    nq = math.ceil(spec['q'].shape[-2] / tq)
    nk = math.ceil(spec['k'].shape[-2] / tkv)
    run_steps = computed = masked = 0
    for i in range(nq):
        for j in range(nk):
            classes = [cls for _, _, cls in sub_blocks(spec, tq, tkv, lowering, i, j)]
            run = [cls for cls in classes if cls != 'skip']
            run_steps += bool(run)
            computed += len(run)
            masked += run.count('masked')
    return nq, nk, run_steps, computed, masked


def fetch_share(spec: Dict, tq: int, tkv: int, lowering: Dict[str, int]) -> float:
    """Share of the steps that change the K/V block index which copy a new K/V block.

    With a skipped causal block the index stays on the last block used, so only the steps
    that compute fetch. With one key/value block per sequence and K/V heads read in place,
    the ``repeat`` query heads sharing a K/V head keep the same block index.
    """
    nq, nk, run_steps, _, _ = _counts(spec, tq, tkv, lowering)
    if nk > 1:
        return run_steps / (nq * nk)
    return 1 / spec['repeat'] if lowering.get('share_kv_heads') else 1.0


def body_cost(group, spec: Dict, tiles: Dict[str, int], lowering: Dict[str, int]) -> Dict:
    """Work of one (query block, key/value block) grid step, for the stage model.

    Every computed score element is scaled on the vector unit and exponentiated on the
    transcendental unit; the elements of masked sub-blocks are also masked. For every
    sub-block the kernel rescales the (query sub-block x head dim) output and updates the
    running maximum and sum, so smaller key sub-blocks cost more vector work. The last
    key/value step of a query block divides its output by the running sum. Skipped
    sub-blocks compute nothing. The sub-blocks of a step are independent units of work
    (``sub_blocks``), so the engines overlap across them, and both matmuls of a sub-block
    stream its query rows (``matmul_rows``) through their weight tiles. A repetition of
    K/V heads that is not read in place is copied in HBM before the kernel.
    """
    tq, tkv = block_sizes(group, tiles)
    bq, tk = _sub_sizes(tq, tkv, lowering)
    d = spec['head_dim']
    nq, nk, run_steps, computed, masked = _counts(spec, tq, tkv, lowering)
    per_step = (tq // bq) * (tkv // tk)
    fraction = computed / (nq * nk * per_step)
    scores = tq * tkv
    vector = (scores * (1 + masked / computed) + per_step * bq * (d + 2 * LANES)
              + tq * d / (fraction * nk))
    nodes = [n for n in group.nodes if not n.is_input()]
    softmax = next(n for n in nodes if n.op_type == OpType.SOFTMAX)
    scale = next((n for n in nodes if n.op_type == OpType.MUL), None)
    work = {softmax.id: scores}
    if scale is not None:
        work[scale.id] = vector
    else:
        work[softmax.id] += vector
    cost = {'work': work, 'accumulators': 0, 'sub_blocks': computed / run_steps,
            'matmul_rows': bq}
    if fraction != 1.0:
        cost['compute_fraction'] = fraction
    if spec['repeat'] > 1 and not lowering.get('share_kv_heads'):
        kv = sum(2 * math.prod(spec[x].shape) for x in ('k', 'v'))
        cost['copy_bytes'] = kv * (1 + spec['repeat'])
    return cost


def kv_index(spec: Dict, q_var: str, kv_var: str, tq: int, tkv: int,
             lowering: Dict[str, int]) -> str:
    """Index-map entry of the key/value axis of K and V."""
    if spec['causal'] and lowering.get('skip_masked_blocks'):
        return f'jnp.minimum({kv_var}, ({q_var} * {tq} + {tq - 1}) // {tkv})'
    return kv_var


def _lanes(expr: str, width: int) -> str:
    """``expr`` (rows x 128 lanes, equal across lanes) widened or narrowed to ``width`` lanes."""
    if width == LANES:
        return expr
    if width < LANES:
        return f'{expr}[:, :{width}]'
    return f'jnp.tile({expr}, (1, {width // LANES}))'


def kernel_lines(fn: str, spec: Dict, params: List[str], refs: Dict[str, str],
                 q_axis: int, kv_axis: int, tq: int, tkv: int, nk: int,
                 lowering: Dict[str, int]) -> List[str]:
    """Source of the kernel: online softmax over the sub-blocks of every grid step.

    ``params`` is the kernel's parameter list, ``refs`` names the refs of Q, K, V, the
    output and the running maximum (``m``), sum (``l``) and output (``acc``) scratch.
    """
    bq, tk = _sub_sizes(tq, tkv, lowering)
    d = spec['head_dim']
    q_ref, k_ref, v_ref, out_ref, m_ref, l_ref, acc_ref = (
        refs[x] for x in ('q', 'k', 'v', 'out', 'm', 'l', 'acc'))
    rows = f'r:r + {bq}'
    lines = [f'def {fn}_kernel({", ".join(params)}):',
             f'    i = pl.program_id({q_axis})',
             f'    j = pl.program_id({kv_axis})',
             '',
             '    @pl.when(j == 0)',
             '    def _init():',
             f'        {m_ref}[...] = jnp.full({m_ref}.shape, -jnp.inf, jnp.float32)',
             f'        {l_ref}[...] = jnp.zeros({l_ref}.shape, jnp.float32)',
             f'        {acc_ref}[...] = jnp.zeros({acc_ref}.shape, jnp.float32)',
             '',
             '    def _sub(r, c, masked):',
             f'        q = {q_ref}[{rows}, :]',
             f'        k = {k_ref}[c:c + {tk}, :]',
             '        s = lax.dot_general(q, k, (((1,), (1,)), ((), ())), '
             'preferred_element_type=jnp.float32)']
    if spec['scale'] != 1.0:
        lines.append(f'        s = s * {spec["scale"]!r}')
    if spec['causal']:
        lines += ['        if masked:',
                  f'            row = i * {tq} + r + lax.broadcasted_iota(jnp.int32, s.shape, 0)',
                  f'            col = j * {tkv} + c + lax.broadcasted_iota(jnp.int32, s.shape, 1)',
                  f'            s = jnp.where(col <= row, s, {MASK_VALUE!r})']
    lines += [f'        m_prev = {m_ref}[{rows}, :]',
              '        m_next = jnp.maximum(m_prev, jnp.max(s, axis=1, keepdims=True))',
              f'        p = jnp.exp(s - {_lanes("m_next", tk)})',
              '        alpha = jnp.exp(m_prev - m_next)',
              f'        {l_ref}[{rows}, :] = alpha * {l_ref}[{rows}, :] + '
              'jnp.sum(p, axis=1, keepdims=True)',
              f'        {m_ref}[{rows}, :] = m_next',
              f'        v = {v_ref}[c:c + {tk}, :]',
              f'        {acc_ref}[{rows}, :] = {acc_ref}[{rows}, :] * {_lanes("alpha", d)} + '
              'jnp.dot(p.astype(v.dtype), v, preferred_element_type=jnp.float32)',
              '']
    loop = [f'for r in range(0, {tq}, {bq}):', f'    for c in range(0, {tkv}, {tk}):']
    if _static_steps(spec, tq, tkv):
        for r, c, cls in sub_blocks(spec, tq, tkv, lowering):
            if cls != 'skip':
                lines.append(f'    _sub({r}, {c}, {cls == "masked"})')
        lines.append('')
    elif spec['causal']:
        lines += [f'    full = j * {tkv} + {tkv - 1} <= i * {tq}',
                  '',
                  '    @pl.when(full)',
                  '    def _below():']
        lines += ['        ' + x for x in loop] + ['                _sub(r, c, False)', '']
        crossing = 'jnp.logical_not(full)'
        if lowering.get('skip_masked_blocks'):
            crossing = f'jnp.logical_and(j * {tkv} <= i * {tq} + {tq - 1}, {crossing})'
        lines += [f'    @pl.when({crossing})', '    def _masked():']
        lines += ['        ' + x for x in loop] + ['                _sub(r, c, True)', '']
    else:
        lines += ['    ' + x for x in loop] + ['            _sub(r, c, False)', '']
    lines += [f'    @pl.when(j == {nk - 1})',
              '    def _store():',
              f'        {out_ref}[...] = ({acc_ref}[...] / {_lanes(l_ref + "[...]", d)})'
              f'.astype({out_ref}.dtype)',
              '',
              '']
    return lines
