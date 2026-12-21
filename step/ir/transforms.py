"""
Algebraic graph rewrites for STEP.

Runs AFTER tracing, BEFORE partitioning.
Fixed-point iteration of algebraic simplification rules.
"""

from typing import List, Dict, Set, Optional
from .graph import Graph, Node, OpType, ELEMENTWISE_OPS, COMPOUND_OPS


def optimize_transposes(graph: Graph, verbose: bool = False) -> Graph:
    """Run algebraic rewrite passes to fixed-point."""
    for iteration in range(50):
        changed = False
        changed |= _cancel_adjacent_transposes(graph, verbose)
        changed |= _eliminate_matmul_output_transpose(graph, verbose)
        changed |= _factor_binary_transposes(graph, verbose)
        changed |= _push_transpose_through_unary(graph, verbose)
        changed |= _fold_view_transpose(graph, verbose)
        changed |= _cancel_view_chains(graph, verbose)
        changed |= _push_transpose_through_concat(graph, verbose)
        changed |= _push_transpose_through_repeat_interleave(graph, verbose)
        changed |= _eliminate_singleton_batch_transpose(graph, verbose)
        if not changed:
            if verbose:
                print(f"  Transpose optimizer converged after {iteration + 1} iterations")
            break
        _remove_dead_nodes(graph)
    return graph


def _build_consumer_map(graph: Graph) -> Dict[int, List[Node]]:
    consumers: Dict[int, List[Node]] = {n.id: [] for n in graph.nodes}
    for node in graph.nodes:
        for inp in node.inputs:
            if inp.id in consumers:
                consumers[inp.id].append(node)
    return consumers


def _remove_dead_nodes(graph: Graph):
    """Remove nodes that are not reachable from outputs."""
    needed: Set[int] = set()
    def mark(node: Node):
        if node.id in needed:
            return
        needed.add(node.id)
        for inp in node.inputs:
            mark(inp)
    for out in graph.outputs:
        mark(out)
    for inp in graph.inputs:
        needed.add(inp.id)
    graph.nodes = [n for n in graph.nodes if n.id in needed]


def _replace_uses(graph: Graph, old_node: Node, new_node: Node):
    """Replace all uses of old_node with new_node."""
    for node in graph.nodes:
        node.inputs = [new_node if inp.id == old_node.id else inp for inp in node.inputs]
    for i, out in enumerate(graph.outputs):
        if out.id == old_node.id:
            graph.outputs[i] = new_node


def _cancel_adjacent_transposes(graph: Graph, verbose: bool) -> bool:
    """T(T(X)) -> X"""
    changed = False
    consumers = _build_consumer_map(graph)
    for node in list(graph.nodes):
        if node.op_type != OpType.TRANSPOSE:
            continue
        if node.params.get('transpose_dims'):
            continue  # Only handle last-2 swap
        inp = node.inputs[0]
        if inp.op_type != OpType.TRANSPOSE:
            continue
        if inp.params.get('transpose_dims'):
            continue
        # T(T(X)) = X
        original = inp.inputs[0]
        _replace_uses(graph, node, original)
        changed = True
        if verbose:
            print(f"  Cancel T(T({original.name}))")
    return changed


def _eliminate_matmul_output_transpose(graph: Graph, verbose: bool) -> bool:
    """T(MATMUL(A,B)) -> MATMUL(T(B), T(A))"""
    changed = False
    consumers = _build_consumer_map(graph)
    for node in list(graph.nodes):
        if node.op_type != OpType.TRANSPOSE:
            continue
        if node.params.get('transpose_dims'):
            continue
        matmul = node.inputs[0]
        if matmul.op_type != OpType.MATMUL:
            continue
        if matmul.id not in consumers or len(consumers[matmul.id]) != 1:
            continue
        a_node, b_node = matmul.inputs
        # Create T(B) and T(A)
        tb = graph.add_op(OpType.TRANSPOSE, [b_node],
                         name=f"transpose_{b_node.name}")
        ta = graph.add_op(OpType.TRANSPOSE, [a_node],
                         name=f"transpose_{a_node.name}")
        # Create new matmul: T(B) @ T(A)
        new_mm = graph.add_op(OpType.MATMUL, [tb, ta],
                             name=f"matmul_{graph._node_counter}")
        _replace_uses(graph, node, new_mm)
        changed = True
        if verbose:
            print(f"  Eliminate T(MATMUL({a_node.name},{b_node.name}))")
    return changed


def _factor_binary_transposes(graph: Graph, verbose: bool) -> bool:
    """OP(T(X), T(Y)) -> T(OP(X, Y)) when OP is elementwise binary."""
    changed = False
    consumers = _build_consumer_map(graph)
    binary_ops = {OpType.ADD, OpType.SUB, OpType.MUL, OpType.DIV, OpType.MAX, OpType.MIN}
    for node in list(graph.nodes):
        if node.op_type not in binary_ops:
            continue
        if len(node.inputs) != 2:
            continue
        lhs, rhs = node.inputs
        if lhs.op_type != OpType.TRANSPOSE or rhs.op_type != OpType.TRANSPOSE:
            continue
        if lhs.params.get('transpose_dims') or rhs.params.get('transpose_dims'):
            continue
        if lhs.id not in consumers or rhs.id not in consumers:
            continue
        if len(consumers[lhs.id]) != 1 or len(consumers[rhs.id]) != 1:
            continue
        # OP(T(X), T(Y)) -> T(OP(X, Y))
        x = lhs.inputs[0]
        y = rhs.inputs[0]
        new_op = graph.add_op(node.op_type, [x, y],
                             name=f"{node.op_type.name.lower()}_{graph._node_counter}")
        new_t = graph.add_op(OpType.TRANSPOSE, [new_op],
                            name=f"transpose_{new_op.name}")
        _replace_uses(graph, node, new_t)
        changed = True
        if verbose:
            print(f"  Factor T through {node.op_type.name}({x.name},{y.name})")
    return changed


def _push_transpose_through_unary(graph: Graph, verbose: bool) -> bool:
    """T(UNARY(X)) -> UNARY(T(X))"""
    changed = False
    consumers = _build_consumer_map(graph)
    unary_ops = {OpType.NEG, OpType.RELU, OpType.EXP, OpType.LOG, OpType.SQRT,
                 OpType.RSQRT, OpType.TANH, OpType.SIGMOID, OpType.GELU}
    for node in list(graph.nodes):
        if node.op_type != OpType.TRANSPOSE:
            continue
        if node.params.get('transpose_dims'):
            continue
        unary = node.inputs[0]
        if unary.op_type not in unary_ops:
            continue
        if unary.id not in consumers or len(consumers[unary.id]) != 1:
            continue
        x = unary.inputs[0]
        new_t = graph.add_op(OpType.TRANSPOSE, [x],
                            name=f"transpose_{x.name}")
        new_unary = graph.add_op(unary.op_type, [new_t],
                                name=f"{unary.op_type.name.lower()}_{graph._node_counter}")
        _replace_uses(graph, node, new_unary)
        changed = True
        if verbose:
            print(f"  Push T through {unary.op_type.name}({x.name})")
    return changed


def _fold_view_transpose(graph: Graph, verbose: bool) -> bool:
    """VIEW + TRANSPOSE(singleton) -> single VIEW with swapped shape."""
    changed = False
    consumers = _build_consumer_map(graph)
    for node in list(graph.nodes):
        if node.op_type != OpType.TRANSPOSE:
            continue
        if node.params.get('transpose_dims'):
            continue
        inp = node.inputs[0]
        if inp.op_type != OpType.VIEW:
            continue
        if inp.id not in consumers or len(consumers[inp.id]) != 1:
            continue
        in_shape = inp.shape
        if len(in_shape) >= 2 and (in_shape[-1] == 1 or in_shape[-2] == 1):
            new_shape = list(in_shape)
            new_shape[-1], new_shape[-2] = new_shape[-2], new_shape[-1]
            orig = inp.inputs[0]
            new_view = graph.add_op(OpType.VIEW, [orig],
                                   shape=tuple(new_shape), view_shape=tuple(new_shape),
                                   name=f"view_{orig.name}")
            _replace_uses(graph, node, new_view)
            changed = True
    return changed


def _cancel_view_chains(graph: Graph, verbose: bool) -> bool:
    """VIEW(VIEW(x,s1),s2) -> VIEW(x,s2), and identity VIEWs."""
    changed = False
    consumers = _build_consumer_map(graph)
    for node in list(graph.nodes):
        if node.op_type != OpType.VIEW:
            continue
        # Identity view
        if node.shape == node.inputs[0].shape:
            _replace_uses(graph, node, node.inputs[0])
            changed = True
            continue
        # Chain
        inp = node.inputs[0]
        if inp.op_type == OpType.VIEW and inp.id in consumers and len(consumers[inp.id]) == 1:
            node.inputs = [inp.inputs[0]]
            changed = True
    return changed


def _push_transpose_through_concat(graph: Graph, verbose: bool) -> bool:
    """T(CONCAT(a,b,d)) -> CONCAT(T(a),T(b),d')"""
    changed = False
    consumers = _build_consumer_map(graph)
    for node in list(graph.nodes):
        if node.op_type != OpType.TRANSPOSE:
            continue
        if node.params.get('transpose_dims'):
            continue
        concat = node.inputs[0]
        if concat.op_type != OpType.CONCAT:
            continue
        if concat.id not in consumers or len(consumers[concat.id]) != 1:
            continue
        ndim = len(concat.shape)
        axis = concat.params.get('axis', 0)
        new_axis = axis
        if axis == ndim - 1:
            new_axis = ndim - 2
        elif axis == ndim - 2:
            new_axis = ndim - 1
        new_inputs = []
        for inp in concat.inputs:
            t = graph.add_op(OpType.TRANSPOSE, [inp],
                           name=f"transpose_{inp.name}")
            new_inputs.append(t)
        new_shape = list(node.shape)
        result_node = graph.add_op(
            OpType.CONCAT, new_inputs,
            shape=tuple(new_shape), axis=new_axis,
            name=f"concat_{graph._node_counter}")
        _replace_uses(graph, node, result_node)
        changed = True
    return changed


def _push_transpose_through_repeat_interleave(graph: Graph, verbose: bool) -> bool:
    """T(RI(x,R,d)) -> RI(T(x),R,d')"""
    changed = False
    consumers = _build_consumer_map(graph)
    for node in list(graph.nodes):
        if node.op_type != OpType.TRANSPOSE:
            continue
        if node.params.get('transpose_dims'):
            continue
        ri = node.inputs[0]
        if ri.op_type != OpType.REPEAT_INTERLEAVE:
            continue
        if ri.id not in consumers or len(consumers[ri.id]) != 1:
            continue
        ndim = len(ri.shape)
        axis = ri.params.get('axis', 0)
        repeat_count = ri.params.get('repeat_count', 1)
        new_axis = axis
        if axis == ndim - 1:
            new_axis = ndim - 2
        elif axis == ndim - 2:
            new_axis = ndim - 1
        x = ri.inputs[0]
        t = graph.add_op(OpType.TRANSPOSE, [x],
                        name=f"transpose_{x.name}")
        out_shape = list(t.shape)
        out_shape[new_axis] *= repeat_count
        result_node = graph.add_op(
            OpType.REPEAT_INTERLEAVE, [t],
            shape=tuple(out_shape), axis=new_axis, repeat_count=repeat_count,
            name=f"repeat_interleave_{graph._node_counter}")
        _replace_uses(graph, node, result_node)
        changed = True
    return changed


def _eliminate_singleton_batch_transpose(graph: Graph, verbose: bool) -> bool:
    """Eliminate batch dim swaps where >=1 dim is size 1."""
    changed = False
    for node in list(graph.nodes):
        if node.op_type != OpType.TRANSPOSE:
            continue
        dims = node.params.get('transpose_dims')
        if not dims:
            continue
        d0, d1 = dims
        inp = node.inputs[0]
        if inp.shape[d0] == 1 or inp.shape[d1] == 1:
            new_shape = list(inp.shape)
            new_shape[d0], new_shape[d1] = new_shape[d1], new_shape[d0]
            if tuple(new_shape) == inp.shape:
                _replace_uses(graph, node, inp)
            else:
                new_view = graph.add_op(OpType.VIEW, [inp],
                                       shape=tuple(new_shape), view_shape=tuple(new_shape),
                                       name=f"view_{inp.name}")
                _replace_uses(graph, node, new_view)
            changed = True
    return changed


def simplify_graph(graph: Graph, verbose: bool = False) -> Graph:
    """Run algebraic simplification passes (non-transpose).

    Applies user-customizable rules from step/rules/simplify_rules.py.
    Each rule is a declarative pattern + action — no op-type branching here.
    """
    changed = False
    changed |= _apply_simplify_rules(graph, verbose)
    if changed:
        _remove_dead_nodes(graph)
    return graph


def _apply_simplify_rules(graph: Graph, verbose: bool) -> bool:
    """Apply all enabled rules from SIMPLIFY_RULES to the graph.

    Generic rule engine — reads declarative rule specs, matches patterns,
    and applies replacement actions. No op-type names appear in this function.
    """
    from ..rules.simplify_rules import SIMPLIFY_RULES

    changed = False
    consumers = _build_consumer_map(graph)

    # Build OpType lookup from string names
    op_lookup = {op.name: op for op in OpType}

    for rule in SIMPLIFY_RULES:
        if not rule.get('enabled', True):
            continue

        pattern = rule['pattern']
        anchor_op = op_lookup.get(pattern['op'])
        if anchor_op is None:
            continue

        for node in list(graph.nodes):
            if node.op_type != anchor_op:
                continue

            # Check anchor condition
            if not pattern['condition'](node):
                continue

            # If rule has consumer pattern, match downstream nodes
            consumer_spec = rule.get('consumers')
            if consumer_spec:
                consumer_op = op_lookup.get(consumer_spec['op'])
                if consumer_op is None:
                    continue

                for consumer in consumers.get(node.id, []):
                    if consumer.op_type != consumer_op:
                        continue
                    if not consumer_spec['condition'](node, consumer):
                        continue

                    # Apply action
                    action = rule['action']
                    if action['type'] == 'replace_consumer_with_input':
                        replacement = consumer.inputs[action['input_index']]
                        _replace_uses(graph, consumer, replacement)
                        changed = True
                        if verbose:
                            print(f"  Rule '{rule['name']}': "
                                  f"{node.name} → replaced {consumer.name}")
            else:
                # Rule without consumer pattern — direct node replacement
                action = rule['action']
                if action['type'] == 'replace_with_input':
                    replacement = node.inputs[action['input_index']]
                    _replace_uses(graph, node, replacement)
                    changed = True
                    if verbose:
                        print(f"  Rule '{rule['name']}': replaced {node.name}")

    return changed


def fuse_shared_input_matmuls(graph: Graph, verbose: bool = False) -> Graph:
    """Fuse add(matmul(X, A), matmul(X, B)) → matmul(X, add(A, B)).

    Uses X @ A + X @ B = X @ (A + B), which turns N matmuls and N-1 adds
    that share the LHS X into one weight add chain and one matmul. Runs to
    a fixed point; each pass folds one ADD of two matmuls, so
    sum(matmul(X, Wi)) chains of any length are handled.
    """
    for iteration in range(50):
        changed = _fuse_shared_input_matmuls_once(graph, verbose)
        if changed:
            _remove_dead_nodes(graph)
        else:
            if verbose and iteration > 0:
                print(f"  Matmul fusion converged after {iteration} iterations")
            break

    # After fusion, factor transposes out of the weight_sum chain.
    # ADD(T(A), T(B)) → T(ADD(A, B)) reduces HBM round-trips.
    # This is targeted: only applies to ADD nodes created by fusion
    # (named "weight_sum_*"), avoiding interference with other transposes.
    _factor_weight_sum_transposes(graph, verbose)

    return graph


def _factor_weight_sum_transposes(graph: Graph, verbose: bool) -> None:
    """Factor transposes out of weight_sum ADD nodes created by matmul fusion.

    Transforms: ADD(T(A), T(B)) → T(ADD(A, B))
    Only targets ADD nodes named "weight_sum_*" to avoid side effects.
    """
    changed = True
    while changed:
        changed = False
        consumers = _build_consumer_map(graph)
        for node in list(graph.nodes):
            if node.op_type != OpType.ADD or not node.name.startswith("weight_sum_"):
                continue
            if len(node.inputs) != 2:
                continue
            lhs, rhs = node.inputs
            if lhs.op_type != OpType.TRANSPOSE or rhs.op_type != OpType.TRANSPOSE:
                continue
            if lhs.params.get('transpose_dims') or rhs.params.get('transpose_dims'):
                continue
            if len(consumers.get(lhs.id, [])) != 1 or len(consumers.get(rhs.id, [])) != 1:
                continue
            # Factor: ADD(T(A), T(B)) → T(ADD(A, B))
            a = lhs.inputs[0]
            b = rhs.inputs[0]
            new_add = graph.add_op(OpType.ADD, [a, b],
                                   shape=a.shape, dtype=a.dtype,
                                   name=f"weight_sum_pre_{graph._node_counter}")
            new_t = graph.add_op(OpType.TRANSPOSE, [new_add],
                                name=f"transpose_{new_add.name}")
            _replace_uses(graph, node, new_t)
            changed = True
            if verbose:
                print(f"  Factor T out of weight_sum: {node.name} → T(ADD({a.name},{b.name}))")
            break  # restart after modification
        if changed:
            _remove_dead_nodes(graph)


def _fuse_shared_input_matmuls_once(graph: Graph, verbose: bool) -> bool:
    """Single pass: find ADD(MATMUL(X,A), MATMUL(X,B)) and fuse."""
    changed = False
    consumers = _build_consumer_map(graph)

    for node in list(graph.nodes):
        if node.op_type != OpType.ADD:
            continue
        if len(node.inputs) != 2:
            continue

        lhs, rhs = node.inputs
        if lhs.op_type != OpType.MATMUL or rhs.op_type != OpType.MATMUL:
            continue

        # Both matmuls must share the SAME LHS input (same node id)
        mm_lhs_a = lhs.inputs[0]  # X in matmul(X, A)
        mm_lhs_b = rhs.inputs[0]  # X in matmul(X, B)
        if mm_lhs_a.id != mm_lhs_b.id:
            continue

        mm_rhs_a = lhs.inputs[1]  # A in matmul(X, A)
        mm_rhs_b = rhs.inputs[1]  # B in matmul(X, B)

        # Contraction dim must match: A and B must have same shape
        # (so that A + B is valid and contraction dims align)
        if mm_rhs_a.shape != mm_rhs_b.shape:
            continue

        # Check that the individual matmuls are not used elsewhere
        # (if they have other consumers, we can't eliminate them)
        if len(consumers.get(lhs.id, [])) != 1:
            continue
        if len(consumers.get(rhs.id, [])) != 1:
            continue

        # Create ADD(A, B) — weight summation
        weight_sum = graph.add_op(
            OpType.ADD, [mm_rhs_a, mm_rhs_b],
            shape=mm_rhs_a.shape, dtype=mm_rhs_a.dtype,
            name=f"weight_sum_{graph._node_counter}")

        # Create MATMUL(X, A+B)
        fused_mm = graph.add_op(
            OpType.MATMUL, [mm_lhs_a, weight_sum],
            shape=lhs.shape, dtype=lhs.dtype,
            name=f"fused_matmul_{graph._node_counter}")

        # Replace the ADD node with the fused matmul
        _replace_uses(graph, node, fused_mm)
        changed = True

        if verbose:
            print(f"  Fuse matmul: ADD(MATMUL({mm_lhs_a.name},{mm_rhs_a.name}),"
                  f"MATMUL({mm_lhs_a.name},{mm_rhs_b.name})) → "
                  f"MATMUL({mm_lhs_a.name},ADD({mm_rhs_a.name},{mm_rhs_b.name}))")

    return changed


def decompose_reductions(graph: Graph, verbose: bool = False) -> Graph:
    """Replace SOFTMAX nodes with primitive ops: MAX_REDUCE→SUB→EXP→SUM→DIV→MUL.

    This is an algebraic identity, not an optimization decision.
    The optimizer/emitter decide whether to use online or offline execution.

    SOFTMAX(x, axis=-1) becomes:
        local_max   = MAX_REDUCE(x, axis=-1, keepdims=True)
        shifted     = SUB(x, local_max)
        exp_val     = EXP(shifted)
        local_sum   = SUM(exp_val, axis=-1, keepdims=True)
        inv_sum     = DIV(1.0, local_sum)
        result      = MUL(exp_val, inv_sum)
    """
    changed = False
    for node in list(graph.nodes):
        if node.op_type != OpType.SOFTMAX:
            continue

        x = node.inputs[0]
        axis = node.params.get('axis', -1)
        region = node.region_intent

        # Compute keepdims shape: same as x but axis dim = 1
        x_shape = x.shape
        ndim = len(x_shape)
        ax = axis if axis >= 0 else ndim + axis
        reduced_shape = list(x_shape)
        reduced_shape[ax] = 1
        reduced_shape = tuple(reduced_shape)

        # MAX_REDUCE(x, axis, keepdims=True)
        local_max = graph.add_op(
            OpType.MAX_REDUCE, [x],
            shape=reduced_shape, dtype='float32',
            name=f"softmax_max_{node.id}",
            axis=axis, keepdims=True)
        if region:
            local_max.region_intent = region.copy()

        # SUB(x, local_max) — shifted
        shifted = graph.add_op(
            OpType.SUB, [x, local_max],
            shape=x_shape,
            name=f"softmax_sub_{node.id}")
        if region:
            shifted.region_intent = region.copy()

        # EXP(shifted)
        exp_val = graph.add_op(
            OpType.EXP, [shifted],
            shape=x_shape,
            name=f"softmax_exp_{node.id}")
        if region:
            exp_val.region_intent = region.copy()

        # SUM(exp_val, axis, keepdims=True)
        local_sum = graph.add_op(
            OpType.SUM, [exp_val],
            shape=reduced_shape, dtype='float32',
            name=f"softmax_sum_{node.id}",
            axis=axis, keepdims=True)
        if region:
            local_sum.region_intent = region.copy()

        # Create constant 1.0 for DIV
        one_const = graph.add_constant(1.0, name=f"one_{node.id}")

        # DIV(1.0, local_sum) — inv_sum
        inv_sum = graph.add_op(
            OpType.DIV, [one_const, local_sum],
            shape=reduced_shape,
            name=f"softmax_inv_{node.id}")
        if region:
            inv_sum.region_intent = region.copy()

        # MUL(exp_val, inv_sum) — result
        result = graph.add_op(
            OpType.MUL, [exp_val, inv_sum],
            shape=x_shape,
            name=f"softmax_out_{node.id}")
        if region:
            result.region_intent = region.copy()

        # Replace all uses of the original SOFTMAX node
        _replace_uses(graph, node, result)
        changed = True

        if verbose:
            print(f"  Decomposed SOFTMAX {node.name} → "
                  f"MAX_REDUCE→SUB→EXP→SUM→DIV→MUL")

    if changed:
        _remove_dead_nodes(graph)

    return graph
