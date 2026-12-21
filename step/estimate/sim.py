"""Discrete-event re-timing of a kernel's instruction graph (stdlib only, deterministic).

Engines execute their instructions in program order; an instruction starts when its engine
is free and all its dependencies have finished.

* PE: a 512-column matmul takes ``MM512_FAST`` ns, a 128-column transpose ``TR128_FAST``;
  in a ``WIN_NS`` window that follows a window with PE activity below ``THETA`` of a full
  window, the PE runs throttled (``*_SLOW``). Each busy run of the PE pays ``RESTART_NS``.
* DMA: queues ``dmaQ0`` (software DGE), ``dmaHW`` / ``dmaHWact`` (hardware DGE issued by SP
  / Activation) run up to ``RINGS`` transfers concurrently, the static queue ``dmaSP`` one
  at a time. All in-flight transfers share the DMA bandwidth equally. Plain traffic moves
  at a rate that depends on the bytes per partition row (``PLAIN_RATE_BY_ROW_BYTES``);
  while a transposing transfer is in flight the total is ``DMA_RATE_MIXED``, or
  ``DMA_RATE_MIXED_PE`` while the PE is also busy. An idle ``dmaQ0`` restarts after
  ``Q_RESTART_NS``. Software-DGE descriptors are generated on GpSimd before the transfer.
* Activation: ``ACT_FIXED_NS + ACT_PER_ELEM_NS`` per element; other engines: the node's cost.
"""

import collections
import math

from .graph import ACT_FIXED_NS, ACT_PER_ELEM_NS, PE_CELL_NS

CLK_GHZ = 1.2
WIN_NS = 4096 / CLK_GHZ
WIN_OFFSET_NS = 500.0
THETA = 0.375
FULL_WINDOW_COLS = 8192.0
COLS_PER_NS = 2 * CLK_GHZ
MM512_FAST, MM512_SLOW = 216.0, 427.0
TR128_FAST, TR128_SLOW = 56.0, 107.0
RESTART_NS = 185.0
GAP_NS = 50.0
DMA_RATE_MIXED = 333.0
DMA_RATE_MIXED_PE = 268.0
PLAIN_RATE_BY_ROW_BYTES = ((2048, 382.0), (4096, 401.1), (8192, 419.0), (16384, 423.5), (65536, 412.3))
Q_RESTART_NS = 488.0
RINGS = 16
EPS = 1e-6


def plain_rate(row_bytes):
    """Bytes/ns of plain traffic, piecewise linear in log2(row bytes), clamped at the ends."""
    pts = PLAIN_RATE_BY_ROW_BYTES
    if row_bytes <= pts[0][0]:
        return pts[0][1]
    if row_bytes >= pts[-1][0]:
        return pts[-1][1]
    x = math.log2(row_bytes)
    for (a, ra), (b, rb) in zip(pts, pts[1:]):
        if a <= row_bytes <= b:
            return ra + (rb - ra) * (x - math.log2(a)) / (math.log2(b) - math.log2(a))


class Simulator:
    def __init__(self, graph):
        self.ops = graph['ops']
        ops = self.ops
        key = lambda o: (ops[o]['cp_start'], ops[o]['cp_end'], ops[o]['eng'], o)
        self.preds = collections.defaultdict(set)
        for s, t in graph['deps']:
            if s in ops and t in ops:
                self.preds[t].add(s)
        # per engine (or DMA queue): [(op, piece)] in program order
        self.order = collections.defaultdict(list)
        self.gen = {}
        for o in sorted(ops, key=key):
            x = ops[o]
            e = x['eng']
            if e.startswith('dma'):
                n = x.get('desc_n') or 1
                if x.get('desc_n'):
                    self.gen[o] = [x['desc_ns'] / n] * n
                    for k in range(n):
                        self.order['gpsimd'].append((o, k))
                pieces = n if x.get('desc_n') else 1
                x['_pieces'] = pieces
                for k in range(pieces):
                    self.order[e].append((o, k))
            elif e.startswith('tensor'):
                self.order['PE'].append((o, 0))
            else:
                self.order[e.rstrip('0123456789')].append((o, 0))

    def _win(self, t):
        return int((t - WIN_OFFSET_NS) // WIN_NS)

    def _pe_run(self, o, t0):
        """Place all instructions of PE node o from t0; returns the end time."""
        x = self.ops[o]
        kind, n = x.get('pe_kind'), x.get('pe_n')
        t = t0
        if self.pe_last_end is None or t0 - self.pe_last_end > GAP_NS:
            t += RESTART_NS
            self.pe_busy += RESTART_NS
        if kind == 'mm512':
            fast, slow, free = MM512_FAST, MM512_SLOW, 512
        elif kind == 'tr128':
            fast, slow, free = TR128_FAST, TR128_SLOW, 128
        else:
            fast = x['dur'] * MM512_FAST / PE_CELL_NS
            slow = fast * MM512_SLOW / MM512_FAST
            free = fast * COLS_PER_NS
            n = 1
        for _ in range(n):
            w = self._win(t)
            st = self.wstate.get(w)
            if st is None:
                if self.first_win is None:
                    self.first_win = w
                    st = False
                else:
                    st = self.act[w - 1] < THETA * FULL_WINDOW_COLS
                self.wstate[w] = st
            dt = slow if st else fast
            end = t + dt
            # columns stream over [end - free / (2 clk), end], prorated over the windows they touch
            a = end - free / COLS_PER_NS
            wa, wb = self._win(a), self._win(end - 1e-9)
            if wa == wb:
                self.act[wa] += free
            else:
                for ww in range(wa, wb + 1):
                    lo = max(a, WIN_OFFSET_NS + ww * WIN_NS)
                    hi = min(end, WIN_OFFSET_NS + (ww + 1) * WIN_NS)
                    if hi > lo:
                        self.act[ww] += free * (hi - lo) / (end - a)
            self.pe_busy += dt
            t = end
        self.pe_last_end = t
        return t

    def run(self):
        ops = self.ops
        done, issued, gen_done = {}, {}, {}
        piece_done = collections.Counter()
        ptr = {e: 0 for e in self.order}
        busy_until = {e: 0.0 for e in self.order}
        running = {}   # compute engine -> (item, end)
        active = {}    # (queue, ring) -> [item, bytes, remaining bytes, transposed, plain rate]
        q_last_end, allowed = {}, {}
        self.act = collections.defaultdict(float)
        self.wstate = {}
        self.first_win = None
        self.pe_last_end = None
        self.pe_busy = 0.0
        busy = collections.defaultdict(float)
        dma_iv = []
        cur_dma_start = None
        t = 0.0
        n_total = len(ops)
        wake = []

        def ready(o):
            return all(p in done for p in self.preds[o])

        def pool_rates():
            pool = list(active)
            if not pool:
                return {}
            if any(a[3] for a in active.values()):
                pe_on = 'PE' in running and running['PE'][1] > t + EPS
                R = DMA_RATE_MIXED_PE if pe_on else DMA_RATE_MIXED
                return {q: R / len(pool) for q in pool}
            share = {q: 1.0 / len(pool) for q in pool}
            R = sum(share[q] * active[q][4] for q in pool)
            return {q: R * share[q] for q in pool}

        while len(done) < n_total:
            progress = True
            while progress:
                progress = False
                for e, lst in self.order.items():
                    if ptr[e] >= len(lst):
                        continue
                    o, k = lst[ptr[e]]
                    x = ops[o]
                    if e.startswith('dma'):
                        nr = 1 if e == 'dmaSP' else RINGS
                        if sum(1 for kk in active if kk[0] == e) >= nr:
                            continue
                        slot = next(s_ for s_ in range(nr) if (e, s_) not in active)
                        if o not in issued:
                            if not ready(o):
                                continue
                            issued[o] = t
                        if o in self.gen and (o, k) not in gen_done:
                            continue
                        if e == 'dmaQ0':
                            if (o, k) not in allowed:
                                le = q_last_end.get(e)
                                q_busy = any(kk[0] == e for kk in active)
                                idle = (not q_busy) and (le is None or le < t - EPS)
                                allowed[(o, k)] = t + (Q_RESTART_NS if idle else 0.0)
                            if allowed[(o, k)] > t + EPS:
                                wake.append(allowed[(o, k)])
                                continue
                        pieces = x['_pieces']
                        active[(e, slot)] = [(o, k), float(x['bytes']), x['bytes'] / pieces,
                                             bool(x.get('transposed')),
                                             plain_rate(x['bytes'] / pieces / 128.0)]
                        if cur_dma_start is None:
                            cur_dma_start = t
                        ptr[e] += 1
                        progress = True
                    elif e == 'gpsimd':
                        if e in running or busy_until[e] > t + EPS:
                            continue
                        if ops[o]['eng'].startswith('dma'):
                            if o not in issued:
                                if not ready(o):
                                    continue
                                issued[o] = t
                            dt = self.gen[o][k]
                            running[e] = (('gen', o, k), t + dt)
                        else:
                            if not ready(o):
                                continue
                            dt = x['dur']
                            running[e] = (('op', o, 0), t + dt)
                        busy[e] += dt
                        busy_until[e] = t + dt
                        ptr[e] += 1
                        progress = True
                    else:
                        if e in running or busy_until[e] > t + EPS:
                            continue
                        if not ready(o):
                            continue
                        if e == 'PE' and x.get('pe_kind') == 'wait':
                            end = t
                        elif e == 'PE':
                            end = self._pe_run(o, t)
                        else:
                            dur = x['dur']
                            if x.get('act_elems'):
                                dur = ACT_FIXED_NS + ACT_PER_ELEM_NS * x['act_elems']
                            end = t + dur
                            busy[e] += dur
                        running[e] = (('op', o, 0), end)
                        busy_until[e] = end
                        ptr[e] += 1
                        progress = True
            rates = pool_rates()
            cand = [end for (_, end) in running.values()] + [w for w in wake if w > t + EPS]
            wake.clear()
            for q, a in active.items():
                cand.append(t + a[2] / rates[q])
            if not cand:
                raise RuntimeError(f'deadlock at t={t:.1f} ns after {len(done)}/{n_total} instructions')
            tn = max(min(cand), t)
            dt = tn - t
            for q, a in active.items():
                a[2] -= rates[q] * dt
            t = tn
            for e in list(running):
                item, end = running[e]
                if end <= t + EPS:
                    del running[e]
                    kind, o, k = item
                    if kind == 'gen':
                        gen_done[(o, k)] = t
                    else:
                        done[o] = end
            for q in list(active):
                a = active[q]
                if a[2] <= EPS * 1e3:
                    o = a[0][0]
                    q_last_end[q[0]] = t
                    del active[q]
                    piece_done[o] += 1
                    if piece_done[o] == ops[o]['_pieces']:
                        done[o] = t
            if not active and cur_dma_start is not None:
                dma_iv.append((cur_dma_start, t))
                cur_dma_start = None
            elif active and cur_dma_start is None:
                cur_dma_start = t
        L = max(done.values())
        return {'latency_us': L / 1e3,
                'busy_us': {'PE': self.pe_busy / 1e3, 'DVE': busy.get('vector', 0.0) / 1e3,
                            'ACT': busy.get('scalar', 0.0) / 1e3, 'POOL': busy.get('gpsimd', 0.0) / 1e3,
                            'DMA': sum(b - a for a, b in dma_iv) / 1e3}}
