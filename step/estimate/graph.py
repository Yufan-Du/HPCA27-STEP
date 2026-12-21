"""Instruction graph of a compiled kernel, read from its NEFF alone.

Every backend instruction becomes one node with its engine, its cost and its program
position; its dependency list gives the edges. Costs come from the ISA words of the
instruction:

* PE ``Matmul``: classified by its moving free size N (512 or 128 columns, timed by the
  simulator's PE model); other sizes cost ``PE_CELL_NS * N / 512``.
* Activation: free elements per partition of every issued word (``ACT_FIXED_NS`` +
  ``ACT_PER_ELEM_NS`` per element and word); an activation table load costs
  ``ACT_TABLE_LOAD_NS``.
* DVE and Pool compute: the vector cost table, ``fixed + per element`` over partitions x
  free elements, once per issued word.
* ``PseudoDmaDirect2d`` issued by Pool: a software-DGE transfer on queue ``dmaQ0`` after
  ``DESC_NS`` of descriptor generation on GpSimd per word; issued by SP or Activation: a
  hardware-DGE transfer on that engine's queue. Bytes are the DRAM-side access pattern.
* Static DMA blocks (``<E>0.json``): bytes from their descriptors, ordered by their trigger.
* Semaphores, waits, triggers and nops cost nothing.

An instruction that cannot be decoded is listed in ``undecoded``.
"""

import collections
import math

from . import neff as N

ENG = {'PE': 'tensor0', 'Pool': 'gpsimd', 'SP': 'sync', 'DVE': 'vector0', 'Activation': 'scalar0'}

PE_CELL_NS = 217.72           # one 512-column matmul in the cost table
DESC_NS = 650.0               # software-DGE descriptor generation per DMA word
ACT_FIXED_NS = 181.4          # Activation engine: per issued instruction
ACT_PER_ELEM_NS = 0.88        # Activation engine: per free element per partition
ACT_TABLE_LOAD_NS = 1283.0

# Vector engine cost table: (op, dtype or '*') -> (fixed ns, ns per element[, ns per 128-partition chunk])
VECTOR_COSTS = {
    ('add', 'float16'): (159.08788, 0.0040692378),
    ('mul', 'float16'): (159.116284, 0.0040689726),
    ('add', 'bfloat16'): (158.209524, 0.0040692647),
    ('add', 'float32'): (158.990476, 0.0081385295),
    ('copy', '*'): (150.0, 0.008138020833333334),
    ('sum', '*'): (150.0, 0.018867924528301886),
    ('sum', 'float16'): (0.0, 0.0163199054, 358.2092),
    ('sub', '*'): (150.0, 0.0040689726),
    ('mul', '*'): (150.0, 0.0040689726),
    ('maximum', '*'): (150.0, 0.0040689726),
    ('minimum', '*'): (150.0, 0.0040689726),
}

_DTYPE = {7: 'float16', 6: 'bfloat16', 10: 'float32', 11: 'float32'}
_ALU = {4: 'add', 5: 'sub', 6: 'mul', 8: 'maximum', 9: 'minimum'}
_NO_COST = {160, 164, 177, 159, 216, 167, 213}   # semaphores, nops, ordering, barriers, moves
_DMA_WORD, _MATMUL, _TABLE_LOAD = 212, 2, 35


def vector_cost(op, dtype, parts, free):
    e = VECTOR_COSTS.get((op, dtype)) or VECTOR_COSTS.get((op, '*')) or VECTOR_COSTS[('mul', '*')]
    el = parts * free
    if len(e) == 3:
        return e[0] + e[2] * math.ceil(parts / 128) + e[1] * el
    return e[0] + e[1] * el


def _prod(xs):
    p = 1
    for x in xs:
        p *= x
    return p


def _work(w):
    """(op name, partitions, free elements per partition, dtype, alu op) of a compute word.

    Access patterns are (address, steps, sizes); the offsets below are those of the
    destination (or, for reductions, source) pattern in each instruction format.
    """
    n = N.OPCODES.get(w[0], w[0])
    if n in ('Cast', 'Copy', 'Memset', 'Iota'):
        return n, w[34], _prod(N.u16(w, 56, 4)), _DTYPE.get(w[32]), None
    if n == 'TensorReduceArithOp':
        return n, w[34], _prod(N.u16(w, 24, 4)), _DTYPE.get(w[32]), None
    if n == 'TensorScalarAffineSelect':
        return n, w[12], _prod(N.u16(w, 56, 2)), None, None
    if n in ('TensorScalarArithOp', 'Activate'):
        return n, w[34], _prod(N.u16(w, 58, 3)), _DTYPE.get(w[32]), _ALU.get(w[36])
    if n == 'TensorTensorArithOp':
        return n, w[15], _prod(N.u16(w, 58, 3)), _DTYPE.get(w[12]), _ALU.get(w[14])
    if n == 'ScalarTensorTensorArith':
        return n, w[42], _prod(N.u16(w, 56, 2)), _DTYPE.get(w[40]), None
    return None


def _dve_cost(wk):
    n, parts, free, dt, alu = wk
    if n in ('Cast', 'Copy', 'Memset', 'Iota'):
        return vector_cost('copy', None, parts, free)
    if n == 'TensorReduceArithOp':
        return vector_cost('sum', dt, parts, free)
    if n in ('TensorTensorArithOp', 'TensorScalarArithOp', 'TensorScalarAffineSelect'):
        return vector_cost(alu or 'mul', dt, parts, free)
    return vector_cost('mul', None, parts, free)


def _plausible(wk):
    # at most 128 partitions and at most one SBUF partition (192 KiB) of 4-byte elements
    return 1 <= wk[1] <= 128 and 1 <= wk[2] <= 49152


def _is_sbuf(w, off):
    # high word of the 8-byte address: (memory type << 24) | variable id; SBUF is type 0x10, id 0
    return w[off + 7] == 0x10 and w[off + 4] == 0


def _dma_word(w):
    """Source pattern at 16, destination at 40; sizes (bytes) at +16. -> (bytes, is store, class)."""
    sa, sb = _prod(N.u16(w, 32, 3)), _prod(N.u16(w, 56, 3))
    a_sb, b_sb = _is_sbuf(w, 16), _is_sbuf(w, 40)
    if not a_sb and b_sb:
        return sa, False, 'load'
    if a_sb and not b_sb:
        return sb, True, 'store'
    return max(sa, sb), False, ('sbuf->sbuf' if a_sb else 'dram->dram')


def build_graph(neff_path):
    t = N.open_neff(neff_path)
    recs, order = N.instructions(t)
    blocks = N.dma_blocks(t)
    W = N.words(t)
    flags = collections.Counter()
    undecoded = []
    ops, trig_ord, tshapes = {}, {}, collections.Counter()
    for bid, (e, nm, deps) in recs.items():
        x = {'deps': [str(d) for d in deps]}
        ws = W.get(bid, [])
        opn = [N.OPCODES.get(w[0], w[0]) for w in ws]
        if e == 'DMA':
            blk = blocks.get(nm)
            trig = [d for d in deps if recs[d][1].endswith('-trig')]
            b, tr = 0, False
            if blk is None:
                undecoded.append(f'DMA block {nm} without descriptors')
            else:
                for dd in blk['desc']:
                    b += _prod(int(v) for v in dd['from_sizes'])
                    if 'transpose_shape' in dd:
                        tr = True
                        tshapes[tuple(int(v) for v in dd['transpose_shape'])] += 1
                st = bool(blk['desc']) and blk['desc'][0].get('from') == 'SB'
            x.update(eng='dmaSP', _trig=trig[0] if trig else None, bytes=int(b),
                     store=bool(blk and st), transposed=tr, desc_n=None, desc_ns=0.0, dur=0.0)
            ops[str(bid)] = x
            continue
        x['eng'] = ENG[e]
        x['cp_start'] = order.get(bid, 1e9)
        dmaw = [w for w in ws if w[0] == _DMA_WORD]
        if dmaw:
            tot, st = 0, None
            for w in dmaw:
                by, s, cls = _dma_word(w)
                tot += by
                st = s if st is None else st
                if cls not in ('load', 'store'):
                    flags[f'{e} {cls} DMA'] += 1
            if e == 'Pool':
                x.update(eng='dmaQ0', bytes=int(tot), store=st, transposed=False,
                         desc_n=len(dmaw), desc_ns=DESC_NS * len(dmaw), dur=0.0)
            else:
                x.update(eng='dmaHW' if e == 'SP' else 'dmaHWact', bytes=int(tot), store=st,
                         transposed=False, desc_n=None, desc_ns=0.0, dur=0.0)
            ops[str(bid)] = x
            continue
        if nm.endswith('-trig') or e == 'SP':
            if any(o not in ('PseudoDMATrigger', 'EventSemaphore', 'Nop', 'SetOrderingMode') for o in opn):
                undecoded.append(f'SP {nm}: undecoded opcodes {opn}')
            x.update(kind='wait', dur=0.0)
            if nm.endswith('-trig'):
                trig_ord[bid] = x['cp_start']
            ops[str(bid)] = x
            continue
        if e == 'PE':
            mm = [w for w in ws if w[0] == _MATMUL]
            if not mm:
                x.update(dur=0.0, pe_kind='wait')
                if any(o not in ('EventSemaphore', 'Ldweights', 'Nop', 'SetOrderingMode') for o in opn):
                    undecoded.append(f'PE {nm}: undecoded opcodes {opn}')
            else:
                Ns = [_prod(N.u16(w, 26, 3)) for w in mm]
                if len(set(Ns)) == 1 and Ns[0] in (512, 128):
                    x.update(dur=0.0, pe_kind='mm512' if Ns[0] == 512 else 'tr128', pe_n=len(mm))
                else:
                    x.update(dur=PE_CELL_NS * sum(Ns) / 512.0, pe_kind='mmN', pe_n=1)
                    flags[f'PE matmul N={sorted(set(Ns))}'] += 1
            ops[str(bid)] = x
            continue
        comp = [w for w in ws if w[0] not in _NO_COST]
        if not comp:
            x.update(kind='wait', dur=0.0)
            ops[str(bid)] = x
            continue
        dur, act_el = 0.0, None
        for w in comp:
            n = N.OPCODES.get(w[0], w[0])
            if e == 'Activation' and n == 'ActivationTableLoad':
                dur += ACT_TABLE_LOAD_NS
                continue
            wk = _work(w)
            if wk is None:
                undecoded.append(f'{e} {nm}: undecoded opcode {n}')
                continue
            if not _plausible(wk):
                undecoded.append(f'{e} {nm}: implausible decode of {n} (parts {wk[1]}, free {wk[2]})')
                continue
            if e == 'Activation':
                act_el = (act_el or 0) + wk[2]
            else:
                dur += _dve_cost(wk)
        if e == 'Activation' and act_el:
            # the per-instruction part of each extra word and a table load in the same
            # record are expressed in element units
            nwords = sum(1 for w in comp if w[0] != _TABLE_LOAD)
            x.update(kind='activation', dur=dur, act_elems=act_el)
            if nwords > 1:
                x['act_elems'] = act_el + (nwords - 1) * ACT_FIXED_NS / ACT_PER_ELEM_NS
            if dur:
                x['act_elems'] += dur / ACT_PER_ELEM_NS
        else:
            x.update(kind='compute', dur=dur)
        ops[str(bid)] = x
    for o, x in ops.items():
        if x['eng'] == 'dmaSP':
            x['cp_start'] = trig_ord.get(x.pop('_trig'), 1e9)
        x['cp_end'] = x['cp_start']
    deps = [(d, o) for o, x in ops.items() for d in x.pop('deps')]
    n_sp, b_sp = N.spills(t)
    if n_sp:
        flags[f'{n_sp} SBUF spill buffer(s), {b_sp} B'] += 1
    unval = sum(v for k, v in tshapes.items() if k[-2:] != (512, 128))
    if unval:
        flags[f'{unval} transpose descriptor(s) outside [512, 128]'] += 1
    return {'ops': ops, 'deps': deps, 'undecoded': undecoded, 'flags': dict(flags),
            'instructions': len(recs)}
