"""Reader for the parts of a NEFF the estimator uses (stdlib only).

A NEFF is a 1024-byte header followed by a tar archive. Per engine ``<E>`` of subgraph
``sg00`` it holds

* ``debug_info_backend_<E>.dbg``: every backend instruction with its id, name and
  dependency list;
* ``debug_info_asm_<E>.dbg``: one record per 64-byte ISA word of ``<E>0.bin`` (program
  order), naming the backend instruction the word belongs to;
* ``<E>0.json``: the static DMA blocks issued by that engine, with their descriptors;
* ``def.json``: the variables the compiler allocated.

The ``.dbg`` files are protobuf messages, decoded here with a minimal wire-format reader.
"""

import collections
import io
import json
import struct
import tarfile

ENGINES = ('Pool', 'PE', 'SP', 'DVE', 'Activation', 'DMA')
_BIN = {'PE': 'PE0', 'DVE': 'DVE0', 'Activation': 'Activation0', 'Pool': 'Pool0', 'SP': 'SP0'}

OPCODES = {
    1: 'Ldweights', 2: 'Matmul', 3: 'PeRegWrite', 33: 'Activate', 34: 'ActivateQuantize',
    35: 'ActivationTableLoad', 36: 'ActivationReadAccumulator', 48: 'Exponential',
    65: 'TensorTensorArithOp', 66: 'TensorReduceArithOp', 67: 'TensorScalarArithOp',
    68: 'TensorScalarPtrArithOp', 69: 'Pool', 70: 'Copy', 71: 'Cast', 72: 'Reciprocal',
    73: 'Memset', 77: 'Rng', 78: 'TensorCumulativeArithOp', 81: 'TensorTensorBitvecOp',
    82: 'TensorReduceBitvecOp', 83: 'TensorScalarBitvecOp', 84: 'TensorScalarPtrBitvecOp',
    104: 'Gather', 106: 'StreamShuffle', 107: 'StreamTranspose', 108: 'Max8',
    114: 'CopyPredicated', 116: 'TensorScalarAddr', 126: 'Iota', 138: 'TensorTensorAddBf16',
    139: 'TensorTensorMultBf16', 140: 'TensorReduceAddBf16', 141: 'TensorReduceMaxBf16',
    143: 'TensorTensorSubBf16', 146: 'TensorScalarAffineSelect',
    147: 'TransposeTensorScalarArithOp', 152: 'TensorScalarSelect', 155: 'DveReadAccumulator',
    157: 'ScalarTensorTensorArith', 158: 'ScalarTensorTensorBitvec', 159: 'EngineNop',
    160: 'EventSemaphore', 161: 'Halt', 162: 'Drain', 163: 'InstructionFlush', 164: 'Nop',
    165: 'Write', 166: 'Notify', 167: 'Move', 168: 'AluOp', 169: 'CompareBranch',
    170: 'TensorLoad', 171: 'TensorStore', 176: 'EventSemaphoreRangeClear',
    177: 'SetOrderingMode', 178: 'MoveShape', 179: 'PollSem', 181: 'BranchPrefetchHint',
    184: 'DMAMemcpy', 187: 'DmaIndirect', 193: 'PseudoDMATrigger', 194: 'PseudoDMARearm',
    195: 'PseudoDMABarrier', 196: 'PseudoDMAMemcpyFullInd', 197: 'PseudoSemaphoreSet',
    198: 'PseudoLoadActFuncSet', 204: 'PseudoBranchLabel', 205: 'PseudoTensorStore',
    206: 'PseudoTensorLoad', 212: 'PseudoDmaDirect2d', 213: 'PseudoSyncBarrier',
    216: 'PseudoCoreBarrier', 223: 'PseudoInst', 229: 'TensorTensorScanArith',
    231: 'IndirectCopy', 234: 'SelectReduce', 240: 'ExtendedInst', 255: 'Invalid',
}


def _varint(b, i):
    x = s = 0
    while True:
        c = b[i]
        i += 1
        x |= (c & 0x7f) << s
        s += 7
        if c < 0x80:
            return x, i


def fields(b):
    """Top-level fields of a protobuf message: [(field number, wire type, value)]."""
    i, out = 0, []
    while i < len(b):
        k, i = _varint(b, i)
        f, w = k >> 3, k & 7
        if w == 0:
            v, i = _varint(b, i)
        elif w == 2:
            n, i = _varint(b, i)
            v = b[i:i + n]
            i += n
        elif w == 5:
            v = b[i:i + 4]
            i += 4
        elif w == 1:
            v = b[i:i + 8]
            i += 8
        else:
            raise ValueError(f'unsupported protobuf wire type {w}')
        out.append((f, w, v))
    return out


def packed(b):
    i, out = 0, []
    while i < len(b):
        v, i = _varint(b, i)
        out.append(v)
    return out


def open_neff(path):
    with open(path, 'rb') as f:
        raw = f.read()
    return tarfile.open(fileobj=io.BytesIO(raw[1024:]), mode='r:*')


def instructions(t):
    """-> ({id: (engine, name, [dependency ids])}, {id: position in its engine's program})."""
    names = t.getnames()
    recs, order = {}, {}
    for e in ENGINES:
        fn = f'sg00/debug_info_backend_{e}.dbg'
        if fn not in names:
            continue
        for f, _w, v in fields(t.extractfile(fn).read()):
            if f != 3:
                continue
            r = {}
            for ff, _ww, vv in fields(v):
                r.setdefault(ff, vv)
            recs[r[1]] = (e, r[2].decode(), packed(r[5]) if 5 in r else [])
        an = f'sg00/debug_info_asm_{e}.dbg'
        if an in names:
            k = 0
            for f, _w, v in fields(t.extractfile(an).read()):
                if f == 3:
                    for ff, _ww, vv in fields(v):
                        if ff == 3:
                            bid = packed(vv)[0]
                            if bid not in order:
                                order[bid] = k
                                k += 1
    return recs, order


def words(t):
    """-> {instruction id: [64-byte ISA word, ...]} in program order."""
    names = set(t.getnames())
    out = collections.defaultdict(list)
    for e, bn in _BIN.items():
        fb, fa = f'sg00/{bn}.bin', f'sg00/debug_info_asm_{e}.dbg'
        if fb not in names or fa not in names:
            continue
        b = t.extractfile(fb).read()
        recs = [v for f, _w, v in fields(t.extractfile(fa).read()) if f == 3]
        if len(recs) * 64 != len(b):
            raise ValueError(f'{fb}: {len(b)} bytes for {len(recs)} instruction words')
        for k, r in enumerate(recs):
            ids = [packed(vv) for ff, _ww, vv in fields(r) if ff == 3]
            w = b[64 * k:64 * k + 64]
            if w[1] != 16:
                raise ValueError(f'{fb}: word {k} is not a 64-byte instruction')
            for i in (ids[0] if ids else []):
                out[i].append(w)
    return out


def dma_blocks(t):
    """Static DMA blocks of every engine, by name."""
    out = {}
    for name in t.getnames():
        parts = name.split('/')
        if len(parts) == 2 and parts[0] == 'sg00' and parts[1] in {f'{b}.json' for b in _BIN.values()}:
            for b in json.load(t.extractfile(name)).get('dma', []):
                out[b['#comment']] = b
    return out


def spills(t):
    """SBUF spill buffers the compiler allocated in DRAM: (count, bytes)."""
    n = b = 0
    for name in t.getnames():
        if name.startswith('sg') and name.endswith('/def.json'):
            for k, v in json.load(t.extractfile(name)).get('var', {}).items():
                if 'SpillSave' in k:
                    n += 1
                    b += int(v.get('size') or 0)
    return n, b


def u16(w, off, n):
    return list(struct.unpack_from('<%dH' % n, w, off))
