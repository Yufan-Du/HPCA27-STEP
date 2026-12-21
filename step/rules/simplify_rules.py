"""
User-customizable algebraic simplification rules for STEP graph rewrites.

Each rule is a declarative specification of a graph pattern to match and a
replacement action. Rules are applied by the generic simplification engine
in step/ir/transforms.py — no op-type branching exists in the core compiler.

To add a new rule: append a dict to SIMPLIFY_RULES with the required fields.
To disable a rule: set 'enabled': False or remove it from the list.

Rule specification:
    name        : Human-readable rule name (for logging)
    pattern     : What to match — a dict describing the node pattern:
        op       : OpType name (string) of the anchor node
        condition: A callable (node) -> bool that must return True
    consumers   : (optional) Pattern for downstream consumers:
        op       : OpType name (string) of the consumer
        condition: A callable (anchor_node, consumer_node) -> bool
    action      : What replacement to perform:
        type     : 'replace_consumer_with_input'  — replace the consumer
                   node with one of its own inputs
        input_index: Which input of the consumer to use as replacement
    enabled     : Whether this rule is active (default True)
"""


def _softmax_axis_size_one(node) -> bool:
    """softmax(x, axis=d) where x.shape[d] == 1 always outputs 1.0."""
    axis = node.params.get('axis', -1)
    ndim = len(node.shape)
    if ndim == 0:
        return False
    ax = axis if axis >= 0 else ndim + axis
    return ax < ndim and node.shape[ax] == 1


def _is_lhs_of_matmul(anchor, consumer) -> bool:
    """Check that anchor is the LHS (first input) of a MATMUL,
    and that the output shape matches the RHS shape (identity matmul)."""
    if len(consumer.inputs) < 2 or consumer.inputs[0].id != anchor.id:
        return False
    rhs = consumer.inputs[1]
    return consumer.shape == rhs.shape


# =========================================================================
# SIMPLIFY_RULES — user-customizable list of algebraic simplification rules
# =========================================================================

SIMPLIFY_RULES = [
    {
        'name': 'trivial_softmax_matmul',
        'description': (
            'softmax(x, axis=d) = 1.0 when x.shape[d] == 1. '
            'Therefore matmul(softmax(scores), V) = V when K=1. '
            'Eliminates dead Q/K/attention paths in single-token decode.'
        ),
        'pattern': {
            'op': 'SOFTMAX',
            'condition': _softmax_axis_size_one,
        },
        'consumers': {
            'op': 'MATMUL',
            'condition': _is_lhs_of_matmul,
        },
        'action': {
            'type': 'replace_consumer_with_input',
            'input_index': 1,  # Replace matmul with its RHS (V tensor)
        },
        'enabled': True,
    },
]
