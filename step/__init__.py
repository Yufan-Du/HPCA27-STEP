"""STEP: composable performance modeling for coupled program transformation and kernel
scheduling on multi-engine NPUs (Trainium 2).

Workload files use the region context managers re-exported here, e.g.
``with step.causal_mask(): ...`` or ``with step.fuse(): ...``.
"""

from .ir.region import (
    causal_mask,
    sliding_window,
    horizontal_fusion,
    vertical_fusion,
    dynamic_mask,
    fuse,
    hoist,
    band_mask,
    block_sparse_mask,
)
