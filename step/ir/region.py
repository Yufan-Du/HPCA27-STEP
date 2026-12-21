"""
Regional intent context managers for STEP tracing.

These are no-ops when used outside tracing (with real PyTorch tensors).
During tracing, they annotate graph nodes with semantic hints.
"""

from contextlib import contextmanager
from typing import Optional, List, Any, Dict

# Set by tracer during trace_function()
_active_graph = None


@contextmanager
def causal_mask():
    """Declare lower-triangular causal masking on softmax."""
    if _active_graph is not None:
        _active_graph.push_region_intent({'mask': 'causal'})
    try:
        yield
    finally:
        if _active_graph is not None:
            _active_graph.pop_region_intent()


@contextmanager
def sliding_window(window_size: int):
    """Declare sliding window masking."""
    if _active_graph is not None:
        _active_graph.push_region_intent({
            'mask': 'sliding_window',
            'window_size': window_size,
        })
    try:
        yield
    finally:
        if _active_graph is not None:
            _active_graph.pop_region_intent()


@contextmanager
def horizontal_fusion():
    """Fuse matmuls sharing an operand (e.g., SwiGLU gate/up)."""
    if _active_graph is not None:
        _active_graph.push_region_intent({
            'fusion': True,
            'strategy': 'horizontal',
        })
    try:
        yield
    finally:
        if _active_graph is not None:
            _active_graph.pop_region_intent()


@contextmanager
def vertical_fusion():
    """Fuse matmul + downstream elementwise ops."""
    if _active_graph is not None:
        _active_graph.push_region_intent({
            'fusion': True,
            'strategy': 'vertical',
        })
    try:
        yield
    finally:
        if _active_graph is not None:
            _active_graph.pop_region_intent()


@contextmanager
def dynamic_mask(active_indices=None, num_active=None):
    """Runtime masking with active indices."""
    if _active_graph is not None:
        _active_graph.push_region_intent({
            'mask': 'dynamic',
            'active_indices': active_indices,
            'num_active': num_active,
        })
    try:
        yield
    finally:
        if _active_graph is not None:
            _active_graph.pop_region_intent()


@contextmanager
def fuse(mode=None, strategy=None):
    """Unified fusion context with hierarchical nesting."""
    if _active_graph is not None:
        _active_graph.push_region_intent({
            'fusion': True,
            'mode': mode,
            'strategy': strategy,
        })
    try:
        yield
    finally:
        if _active_graph is not None:
            _active_graph.pop_region_intent()


@contextmanager
def hoist(operands=None):
    """Hint operands to hoist outside loops."""
    if _active_graph is not None:
        _active_graph.push_region_intent({
            'hoist': True,
            'operands': operands,
        })
    try:
        yield
    finally:
        if _active_graph is not None:
            _active_graph.pop_region_intent()


@contextmanager
def band_mask(bandwidth: int):
    """Declare band mask: |m - k| <= bandwidth."""
    if _active_graph is not None:
        _active_graph.push_region_intent({
            'mask': 'band',
            'bandwidth': bandwidth,
        })
    try:
        yield
    finally:
        if _active_graph is not None:
            _active_graph.pop_region_intent()


@contextmanager
def block_sparse_mask(block_mask=None, block_size: int = 1):
    """Declare block-sparse mask with lookup table."""
    if _active_graph is not None:
        _active_graph.push_region_intent({
            'mask': 'block_sparse',
            'block_mask': block_mask,
            'block_size': block_size,
        })
    try:
        yield
    finally:
        if _active_graph is not None:
            _active_graph.pop_region_intent()
