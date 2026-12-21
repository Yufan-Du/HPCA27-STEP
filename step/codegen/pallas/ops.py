"""
Pallas operation tables.

Declarative mapping from OpType to the JAX expression evaluated on VMEM blocks inside a
Pallas kernel body. Operands are float32 values; ``{0}``, ``{1}`` are the operand
expressions.
"""

from ...ir.graph import OpType

UNARY = {
    OpType.NEG:     '(-{0})',
    OpType.RELU:    'jnp.maximum({0}, 0.0)',
    OpType.EXP:     'jnp.exp({0})',
    OpType.LOG:     'jnp.log({0})',
    OpType.SQRT:    'jnp.sqrt({0})',
    OpType.RSQRT:   'lax.rsqrt({0})',
    OpType.TANH:    'jnp.tanh({0})',
    OpType.SIGMOID: 'jax.nn.sigmoid({0})',
    OpType.GELU:    'jax.nn.gelu({0})',
}

BINARY = {
    OpType.ADD: '({0} + {1})',
    OpType.SUB: '({0} - {1})',
    OpType.MUL: '({0} * {1})',
    OpType.DIV: '({0} / {1})',
    OpType.MAX: 'jnp.maximum({0}, {1})',
    OpType.MIN: 'jnp.minimum({0}, {1})',
}

REDUCTION = {
    OpType.SUM:        'jnp.sum({0}, axis={axis}, keepdims=True)',
    OpType.MEAN:       'jnp.mean({0}, axis={axis}, keepdims=True)',
    OpType.MAX_REDUCE: 'jnp.max({0}, axis={axis}, keepdims=True)',
    OpType.MIN_REDUCE: 'jnp.min({0}, axis={axis}, keepdims=True)',
}

JNP_DTYPE = {
    'bfloat16': 'jnp.bfloat16',
    'float16': 'jnp.float16',
    'float32': 'jnp.float32',
    'int32': 'jnp.int32',
}
