"""Latency estimation of a compiled kernel from its NEFF.

Re-times a compiled kernel from its NEFF alone: the backend instructions, their
dependencies and program order, and the ISA words that give each instruction's work
(``graph``), timed by a discrete-event model of the NeuronCore engines and DMA queues
(``sim``).

    r = estimate("kernel.neff")
    r["latency_us"], r["busy_us"], r["status"]
"""

from .graph import build_graph
from .sim import Simulator

__all__ = ["build_graph", "estimate", "Simulator"]


def estimate(neff_path):
    """Estimated latency and per-engine busy time of a compiled kernel.

    ``status`` is ``"partial"`` when some instruction could not be decoded (listed in
    ``undecoded``); the latency is then computed without those instructions' cost.
    """
    g = build_graph(neff_path)
    r = Simulator(g).run()
    r.update(status="partial" if g["undecoded"] else "complete", undecoded=g["undecoded"],
             flags=g["flags"], instructions=g["instructions"])
    return r
