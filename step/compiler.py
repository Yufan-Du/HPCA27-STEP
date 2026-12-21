"""Compiler pipeline: trace -> algebraic transforms -> partition -> schedule search -> emit.

The schedule search (``explore.schedule_explorer``) is tried first. If it raises, the
partitioner's own schedules are emitted, and as a last resort the naive compiler is used;
``CompileMetadata.path`` records which of the three produced the kernel.
"""

import traceback
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

from .ir.graph import Graph, OpType
from .ir.trace import trace_function
from .ir.transforms import optimize_transposes, simplify_graph, fuse_shared_input_matmuls
from .partitioner import partition_graph, FusionGroup
from .codegen.emitter import Emitter
from .codegen.naive import NaiveCompiler


@dataclass
class CompileMetadata:
    """Metadata returned from compilation (optional)."""
    path: str = ""
    overlap_depth: Optional[int] = None
    predicted_makespan_us: Optional[float] = None
    structural_config: Optional[str] = None
    n_groups: int = 0
    groups: Optional[List[FusionGroup]] = None
    graph: Any = None


TARGETS = ('trn2', 'tpu-v6e')


def compile_function(func, input_specs, intents=None, verbose=False,
                     return_metadata=False, target='trn2'):
    """Compile a PyTorch function to an NKI kernel (trn2) or a Pallas kernel (tpu-v6e).

    Args:
        func: PyTorch function to compile
        input_specs: List of (shape, dtype) tuples
        intents: Compiler intents dict
        verbose: Print debug info
        return_metadata: If True, returns (code, kernel_name, metadata)
        target: One of ``TARGETS``

    Returns:
        (code, kernel_name) tuple, or (code, kernel_name, metadata) if return_metadata=True
    """
    if target not in TARGETS:
        raise ValueError(f"unknown target {target!r}; expected one of {TARGETS}")
    intents = intents or {}

    # Phase 1: Trace
    try:
        graph = trace_function(func, *input_specs)
    except Exception as e:
        if verbose:
            print(f"  Trace failed: {e}")
            traceback.print_exc()
        raise

    if verbose:
        print(f"  Traced: {len(graph.nodes)} nodes, "
              f"{len(graph.inputs)} inputs, {len(graph.outputs)} outputs")
        _print_graph(graph)

    # Phase 2: Algebraic transforms
    try:
        graph = optimize_transposes(graph, verbose=verbose)
    except Exception as e:
        if verbose:
            print(f"  Transform warning: {e}")

    # Phase 2a: fuse shared-input matmuls
    # matmul(X,A) + matmul(X,B) → matmul(X, A+B)
    if not intents.get('no_algebraic_rewrites', False):
        try:
            graph = fuse_shared_input_matmuls(graph, verbose=verbose)
        except Exception as e:
            if verbose:
                print(f"  Matmul fusion warning: {e}")

        # Re-run transpose optimization: matmul fusion creates ADD(T(A), T(B))
        # patterns that factor into T(ADD(A, B)).
        try:
            graph = optimize_transposes(graph, verbose=verbose)
        except Exception as e:
            if verbose:
                print(f"  Post-fusion transpose opt warning: {e}")
    else:
        if verbose:
            print("  Skipping algebraic rewrites (no_algebraic_rewrites intent)")

    # Phase 2b: Algebraic simplifications (non-transpose)
    # Eliminates trivial softmax chains (axis size 1 → identity),
    # which removes dead Q/K/RoPE paths in single-token decode.
    try:
        graph = simplify_graph(graph, verbose=verbose)
    except Exception as e:
        if verbose:
            print(f"  Simplification warning: {e}")

    # SOFTMAX stays a compound op: the streaming emitter handles online softmax
    # inline and _emit_softmax handles the non-streaming case.

    def _wrap_return(nki_code, kernel_name, path, groups=None):
        """Wrap return with optional metadata."""
        if verbose:
            print(f"  Kernel produced by the {path} path")
        if not return_metadata:
            return nki_code, kernel_name
        meta = CompileMetadata(path=path, groups=groups, graph=graph)
        if groups:
            meta.n_groups = len(groups)
            for g in groups:
                if g.schedule and g.schedule.overlap_depth:
                    meta.overlap_depth = g.schedule.overlap_depth
                if g.schedule and g.schedule.predicted_makespan_us:
                    meta.predicted_makespan_us = g.schedule.predicted_makespan_us
                if g.schedule and g.schedule.structural_config:
                    sc = g.schedule.structural_config
                    meta.structural_config = str(sc.barrier_positions)
        return nki_code, kernel_name, meta

    if target == 'tpu-v6e':
        code, groups = _compile_pallas(graph, intents, verbose)
        return _wrap_return(code, f"{graph.name}_kernel", 'explorer', groups)

    # Phase 3: schedule search (P1 partition, P2 permutation, P3 placement, T tiling,
    # O overlap)
    use_explorer = intents.get('use_explorer', True)
    if use_explorer:
        try:
            nki_code, groups = _compile_explorer(graph, intents, verbose,
                                                  return_groups=True)
            kernel_name = f"{graph.name}_kernel"
            return _wrap_return(nki_code, kernel_name, 'explorer', groups)
        except Exception as e:
            if verbose:
                print(f"  Explorer compilation failed: {e}")
                traceback.print_exc()

    # Phase 3b: partitioner schedules without search
    try:
        nki_code = _compile_optimized(graph, intents, verbose)
        kernel_name = f"{graph.name}_kernel"
        return _wrap_return(nki_code, kernel_name, 'partitioner')
    except Exception as e:
        if verbose:
            print(f"  Optimized compilation failed: {e}")
            traceback.print_exc()

    # Phase 4: Fallback to naive compiler
    if verbose:
        print(f"  Falling back to naive compiler")
    try:
        nki_code = _compile_naive(graph, intents)
        kernel_name = f"{graph.name}_kernel"
        return _wrap_return(nki_code, kernel_name, 'naive')
    except Exception as e:
        if verbose:
            print(f"  Naive compilation also failed: {e}")
            traceback.print_exc()
        raise


def _compile_explorer(graph: Graph, intents: dict, verbose: bool,
                       return_groups: bool = False):
    """Compile with the schedule search.

    1. The partitioner produces FusionGroups (P1) with initial Schedules.
    2. The explorer re-evaluates each group's loop order (P2), operand
       placement (P3) and memory tile sizes (T), plus overlap (O), and
       overrides the Schedule when it finds a better one.
    3. The emitter turns Schedules into NKI code and handles compute-tile
       details (dma_transpose, nc_matmul, tile shapes).
    """
    from .explore.schedule_explorer import explore_schedules
    from .partitioner import partition_graph
    from .analysis.mapping import apply_isa_mapping

    # Partitioner: P1 (fusion), dim analysis,
    # streaming detection, and initial schedule optimization.
    groups = partition_graph(graph, intents)

    if verbose:
        print(f"  [Explorer] Partitioner: {len(groups)} groups")

    # ISA mapping pass.
    # Detects ISA-fusible patterns and creates MappedTemplates.
    for i, group in enumerate(groups):
        try:
            template = apply_isa_mapping(group, graph)
            if template:
                group.mapped_template = template
                if verbose:
                    print(f"    [Mapping] Group {i}: {template.n_original_ops} ops → "
                          f"{len(template.ops)} mapped ops "
                          f"(reduction_chain={template.has_reduction_chain})")
        except Exception as e:
            if verbose:
                print(f"    [Mapping] Group {i}: failed ({e})")

    # The explorer re-evaluates schedules (P2+P3+T) for each group and
    # overrides loop ordering, placements, or tile sizes when it finds
    # a better configuration than the partitioner's schedule.
    groups = explore_schedules(groups, graph, intents, verbose)

    if verbose:
        for i, g in enumerate(groups):
            if g.schedule:
                order = g.schedule.loop_order_name
                dims = [(d.name, d.tile_size) for d in g.schedule.dim_order]
                print(f"    Group {i}: order={order}, dims={dims}")

    # The emitter handles all compute-tile details
    emitter = Emitter()
    nki_code = emitter.emit_kernel(groups, graph, intents)
    if return_groups:
        return nki_code, groups
    return nki_code


def _compile_pallas(graph: Graph, intents: dict, verbose: bool):
    """Partition, run the schedule search against the TPU table, emit Pallas."""
    from .explore.schedule_explorer import explore_schedules
    from .schedule import hardware, hardware_tpu
    from .codegen.pallas import PallasEmitter

    groups = partition_graph(graph, intents)
    if verbose:
        print(f"  [Explorer] Partitioner: {len(groups)} groups")
    with hardware.use(hardware_tpu):
        groups = explore_schedules(groups, graph, intents, verbose)
    if verbose:
        for i, g in enumerate(groups):
            if g.schedule:
                dims = [(d.name, d.tile_size) for d in g.schedule.dim_order]
                print(f"    Group {i}: dims={dims}")
    return PallasEmitter().emit_kernel(groups, graph, intents), groups


def _compile_optimized(graph: Graph, intents: dict, verbose: bool) -> str:
    """Compile using the optimized pipeline: partition → schedule → emit."""
    # Partition into fusion groups
    groups = partition_graph(graph, intents)

    if verbose:
        print(f"  Partitioned into {len(groups)} groups")
        for i, g in enumerate(groups):
            op_types = [n.op_type.name for n in g.nodes if not n.is_input()]
            print(f"    Group {i}: {op_types}")

    emitter = Emitter()
    nki_code = emitter.emit_kernel(groups, graph, intents)
    return nki_code


def _compile_naive(graph: Graph, intents: dict) -> str:
    """Compile using the naive fallback."""
    compiler = NaiveCompiler()
    return compiler.compile(graph, intents)


def generate_nki_code(func, input_specs, intents=None, verbose=False) -> Tuple[str, str]:
    """Public API: compile function to NKI code.

    Returns (nki_code_string, kernel_function_name).
    """
    return compile_function(func, input_specs, intents, verbose)


def _print_graph(graph: Graph):
    """Print graph for debugging."""
    for node in graph.topological_sort():
        if node.op_type == OpType.INPUT:
            print(f"    INPUT {node.name}: {node.shape} [{node.dtype}]")
        elif node.op_type == OpType.CONSTANT:
            print(f"    CONST {node.name}: {node.shape}")
        else:
            inputs_str = ", ".join(n.name for n in node.inputs)
            print(f"    {node.name} = {node.op_type.name}({inputs_str}) -> {node.shape}")
