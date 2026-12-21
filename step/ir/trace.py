"""
PyTorch Tracing for STEP.

Intercepts PyTorch operations via __torch_function__ and builds a Graph IR.
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Callable, List, Tuple, Dict, Any, Optional, Union
from inspect import signature

from .graph import Graph, Node, OpType
from . import region as _region_module


# =============================================================================
# Operation Registry
# =============================================================================

_TORCH_TO_OPTYPE: Dict[Callable, OpType] = {}


def _register(torch_func: Callable, op_type: OpType):
    _TORCH_TO_OPTYPE[torch_func] = op_type


def _register_all():
    # Arithmetic
    _register(torch.add, OpType.ADD)
    _register(torch.sub, OpType.SUB)
    _register(torch.subtract, OpType.SUB)
    _register(torch.mul, OpType.MUL)
    _register(torch.multiply, OpType.MUL)
    _register(torch.div, OpType.DIV)
    _register(torch.divide, OpType.DIV)
    _register(torch.neg, OpType.NEG)
    _register(torch.negative, OpType.NEG)

    # Max/Min elementwise
    _register(torch.maximum, OpType.MAX)
    _register(torch.minimum, OpType.MIN)

    # Matrix operations
    _register(torch.matmul, OpType.MATMUL)
    _register(torch.mm, OpType.MATMUL)
    _register(torch.bmm, OpType.MATMUL)

    # Math functions
    _register(torch.exp, OpType.EXP)
    _register(torch.log, OpType.LOG)
    _register(torch.sqrt, OpType.SQRT)
    _register(torch.tanh, OpType.TANH)
    _register(torch.sigmoid, OpType.SIGMOID)

    # Reductions
    _register(torch.sum, OpType.SUM)
    _register(torch.mean, OpType.MEAN)
    _register(torch.amax, OpType.MAX_REDUCE)

    # Activations
    _register(torch.relu, OpType.RELU)
    _register(F.relu, OpType.RELU)
    _register(F.gelu, OpType.GELU)
    _register(F.sigmoid, OpType.SIGMOID)
    _register(F.tanh, OpType.TANH)
    _register(F.softmax, OpType.SOFTMAX)
    _register(torch.softmax, OpType.SOFTMAX)


_register_all()


# =============================================================================
# Traced Tensor Class
# =============================================================================

_STR_TO_TORCH_DTYPE = {
    'float16': torch.float16, 'float32': torch.float32,
    'float64': torch.float64, 'bfloat16': torch.bfloat16,
    'int32': torch.int32, 'int64': torch.int64,
}


class TracedTensor:
    """Records operations into a Graph IR via __torch_function__."""

    __slots__ = ('_node', '_graph')

    def __init__(self, node: Node, graph: Graph):
        self._node = node
        self._graph = graph

    @property
    def node(self) -> Node:
        return self._node

    @property
    def shape(self) -> Tuple[int, ...]:
        return self._node.shape

    @property
    def dtype(self):
        return _STR_TO_TORCH_DTYPE.get(self._node.dtype, torch.float16)

    @property
    def device(self):
        return torch.device('cpu')

    @property
    def is_cuda(self):
        return False

    @property
    def is_cpu(self):
        return True

    @property
    def T(self):
        if len(self.shape) < 2:
            return self
        result_node = self._graph.add_op(
            OpType.TRANSPOSE, [self._node],
            name=f"transpose_{self._node.name}")
        return TracedTensor(result_node, self._graph)

    def size(self, dim=None):
        if dim is None:
            return torch.Size(self.shape)
        return self.shape[dim]

    def dim(self):
        return len(self.shape)

    def transpose(self, dim0: int, dim1: int):
        ndim = len(self.shape)
        d0 = dim0 % ndim
        d1 = dim1 % ndim
        if d0 == d1:
            return self
        if {d0, d1} == {ndim - 2, ndim - 1}:
            return self.T
        out_shape = list(self.shape)
        out_shape[d0], out_shape[d1] = out_shape[d1], out_shape[d0]
        result_node = self._graph.add_op(
            OpType.TRANSPOSE, [self._node],
            shape=tuple(out_shape),
            transpose_dims=(d0, d1),
            name=f"transpose_{d0}_{d1}_{self._node.name}")
        return TracedTensor(result_node, self._graph)

    def contiguous(self):
        return self

    def view(self, *shape):
        import math
        if len(shape) == 1 and isinstance(shape[0], (list, tuple)):
            shape = tuple(shape[0])
        total = math.prod(self.shape)
        neg_idx = None
        known = 1
        for i, d in enumerate(shape):
            if d == -1:
                neg_idx = i
            else:
                known *= d
        if neg_idx is not None:
            shape = list(shape)
            shape[neg_idx] = total // known
            shape = tuple(shape)
        if shape == self.shape:
            return self
        result_node = self._graph.add_op(
            OpType.VIEW, [self._node],
            shape=shape, view_shape=shape,
            name=f"view_{self._node.name}")
        return TracedTensor(result_node, self._graph)

    def reshape(self, *shape):
        return self.view(*shape)

    def repeat_interleave(self, repeats, dim=None):
        if dim is None:
            raise NotImplementedError("repeat_interleave without dim not supported")
        ndim = len(self.shape)
        d = dim % ndim
        out_shape = list(self.shape)
        out_shape[d] *= repeats
        result_node = self._graph.add_op(
            OpType.REPEAT_INTERLEAVE, [self._node],
            shape=tuple(out_shape), axis=d, repeat_count=repeats,
            name=f"repeat_interleave_{self._node.name}")
        return TracedTensor(result_node, self._graph)

    def scatter_(self, dim, index, src):
        input_nodes = [self._node]
        if isinstance(index, TracedTensor):
            input_nodes.append(index._node)
        if isinstance(src, TracedTensor):
            input_nodes.append(src._node)
        elif isinstance(src, (int, float)):
            input_nodes.append(self._graph.add_constant(src))
        ndim = len(self.shape)
        d = dim % ndim
        result_node = self._graph.add_op(
            OpType.SCATTER, input_nodes,
            shape=self.shape, dtype=self._node.dtype, gather_dim=d,
            name=f"scatter_{self._graph._node_counter}")
        return TracedTensor(result_node, self._graph)

    def sum(self, dim=None, keepdim=False):
        if dim is not None:
            ndim = len(self.shape)
            d = dim % ndim if dim < 0 else dim
            out_shape = list(self.shape)
            if keepdim:
                out_shape[d] = 1
            else:
                out_shape.pop(d)
            out_shape = tuple(out_shape)
        else:
            out_shape = () if not keepdim else tuple(1 for _ in self.shape)
        result_node = self._graph.add_op(
            OpType.SUM, [self._node],
            shape=out_shape, axis=dim, keepdims=keepdim,
            name=f"sum_{self._graph._node_counter}")
        return TracedTensor(result_node, self._graph)

    def mean(self, dim=None, keepdim=False):
        if dim is not None:
            ndim = len(self.shape)
            d = dim % ndim if dim < 0 else dim
            out_shape = list(self.shape)
            if keepdim:
                out_shape[d] = 1
            else:
                out_shape.pop(d)
            out_shape = tuple(out_shape)
        else:
            out_shape = () if not keepdim else tuple(1 for _ in self.shape)
        result_node = self._graph.add_op(
            OpType.MEAN, [self._node],
            shape=out_shape, axis=dim, keepdims=keepdim,
            name=f"mean_{self._graph._node_counter}")
        return TracedTensor(result_node, self._graph)

    def expand(self, *sizes):
        return self

    def unsqueeze(self, dim):
        ndim = len(self.shape)
        d = dim if dim >= 0 else ndim + 1 + dim
        new_shape = list(self.shape)
        new_shape.insert(d, 1)
        return self.view(*new_shape)

    def squeeze(self, dim=None):
        if dim is not None:
            ndim = len(self.shape)
            d = dim % ndim
            if self.shape[d] == 1:
                new_shape = list(self.shape)
                new_shape.pop(d)
                return self.view(*new_shape)
            return self
        new_shape = [d for d in self.shape if d != 1]
        if tuple(new_shape) == self.shape:
            return self
        return self.view(*new_shape)

    def _ensure_traced(self, other) -> 'TracedTensor':
        if isinstance(other, TracedTensor):
            return other
        elif isinstance(other, (int, float)):
            const_node = self._graph.add_constant(other)
            return TracedTensor(const_node, self._graph)
        elif isinstance(other, np.ndarray):
            const_node = self._graph.add_constant(other)
            return TracedTensor(const_node, self._graph)
        elif isinstance(other, torch.Tensor):
            arr = other.detach().cpu().numpy()
            const_node = self._graph.add_constant(arr)
            return TracedTensor(const_node, self._graph)
        raise TypeError(f"Cannot convert {type(other)} to TracedTensor")

    def _binary_op(self, other, op_type: OpType, name_prefix: str) -> 'TracedTensor':
        other = self._ensure_traced(other)
        result_node = self._graph.add_op(
            op_type, [self._node, other._node],
            name=f"{name_prefix}_{self._graph._node_counter}")
        return TracedTensor(result_node, self._graph)

    def _rbinary_op(self, other, op_type: OpType, name_prefix: str) -> 'TracedTensor':
        other = self._ensure_traced(other)
        result_node = self._graph.add_op(
            op_type, [other._node, self._node],
            name=f"{name_prefix}_{self._graph._node_counter}")
        return TracedTensor(result_node, self._graph)

    def __add__(self, other): return self._binary_op(other, OpType.ADD, "add")
    def __radd__(self, other): return self._rbinary_op(other, OpType.ADD, "add")
    def __sub__(self, other): return self._binary_op(other, OpType.SUB, "sub")
    def __rsub__(self, other): return self._rbinary_op(other, OpType.SUB, "sub")
    def __mul__(self, other): return self._binary_op(other, OpType.MUL, "mul")
    def __rmul__(self, other): return self._rbinary_op(other, OpType.MUL, "mul")
    def __truediv__(self, other): return self._binary_op(other, OpType.DIV, "div")
    def __rtruediv__(self, other): return self._rbinary_op(other, OpType.DIV, "div")
    def __matmul__(self, other): return self._binary_op(other, OpType.MATMUL, "matmul")
    def __rmatmul__(self, other): return self._rbinary_op(other, OpType.MATMUL, "matmul")

    def __pow__(self, other):
        if isinstance(other, (int, float)):
            if other == 2:
                return self * self
            elif other == 0.5:
                result_node = self._graph.add_op(
                    OpType.SQRT, [self._node],
                    name=f"sqrt_{self._graph._node_counter}")
                return TracedTensor(result_node, self._graph)
            else:
                log_node = self._graph.add_op(
                    OpType.LOG, [self._node],
                    name=f"log_{self._graph._node_counter}")
                log_t = TracedTensor(log_node, self._graph)
                return (log_t * other).exp()
        return NotImplemented

    def __neg__(self):
        result_node = self._graph.add_op(
            OpType.NEG, [self._node],
            name=f"neg_{self._graph._node_counter}")
        return TracedTensor(result_node, self._graph)

    def exp(self):
        result_node = self._graph.add_op(
            OpType.EXP, [self._node],
            name=f"exp_{self._graph._node_counter}")
        return TracedTensor(result_node, self._graph)

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            key = (key,)

        ndim = len(self.shape)
        expanded = []
        for k in key:
            if k is Ellipsis:
                n_explicit = sum(1 for kk in key if kk is not Ellipsis)
                n_remaining = ndim - n_explicit
                expanded.extend([slice(None)] * n_remaining)
            else:
                expanded.append(k)

        # Integer indexing (SELECT)
        for i, k in enumerate(expanded):
            if isinstance(k, int):
                out_shape = list(self.shape)
                out_shape.pop(i)
                out_shape = tuple(out_shape)
                result_node = self._graph.add_op(
                    OpType.SELECT, [self._node],
                    shape=out_shape, select_spec=(i, k),
                    name=f"select_{self._node.name}_dim{i}_idx{k}")
                return TracedTensor(result_node, self._graph)

        # Slice
        slice_axis = None
        slice_start = 0
        slice_end = None
        for i, k in enumerate(expanded):
            if isinstance(k, slice) and k != slice(None):
                slice_axis = i
                slice_start = k.start if k.start is not None else 0
                slice_end = k.stop if k.stop is not None else self.shape[i]
                break

        if slice_axis is None:
            return self

        out_shape = list(self.shape)
        out_shape[slice_axis] = slice_end - slice_start
        out_shape = tuple(out_shape)
        result_node = self._graph.add_op(
            OpType.SLICE, [self._node],
            shape=out_shape, slice_spec=(slice_axis, slice_start, slice_end),
            name=f"slice_{self._node.name}_{slice_start}_{slice_end}")
        return TracedTensor(result_node, self._graph)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}

        # Find graph from TracedTensor args
        graph = None
        def _find_graph(obj):
            if isinstance(obj, TracedTensor):
                return obj._graph
            if isinstance(obj, (list, tuple)):
                for item in obj:
                    g = _find_graph(item)
                    if g is not None:
                        return g
            return None
        for arg in args:
            graph = _find_graph(arg)
            if graph is not None:
                break
        if graph is None:
            raise RuntimeError("No TracedTensor found in args")

        # Check registry
        if func not in _TORCH_TO_OPTYPE:
            return cls._handle_special_op(func, args, kwargs, graph)

        op_type = _TORCH_TO_OPTYPE[func]

        def get_node(x):
            if isinstance(x, TracedTensor):
                return x._node
            elif isinstance(x, (int, float)):
                return graph.add_constant(x)
            elif isinstance(x, np.ndarray):
                return graph.add_constant(x)
            elif isinstance(x, torch.Tensor):
                return graph.add_constant(x.detach().cpu().numpy())
            return None

        input_nodes = []
        for arg in args:
            node = get_node(arg)
            if node is not None:
                input_nodes.append(node)

        # Reduction parameters
        extra_params = {}
        if op_type in (OpType.SUM, OpType.MEAN, OpType.MAX_REDUCE,
                       OpType.MIN_REDUCE, OpType.SOFTMAX):
            extra_params['axis'] = kwargs.get('dim', kwargs.get('axis', None))
            extra_params['keepdims'] = kwargs.get('keepdim', kwargs.get('keepdims', False))

        result_node = graph.add_op(
            op_type, input_nodes,
            name=f"{op_type.name.lower()}_{graph._node_counter}",
            **extra_params)
        return TracedTensor(result_node, graph)

    @classmethod
    def _handle_special_op(cls, func, args, kwargs, graph):
        func_name = getattr(func, '__name__', str(func))

        if func_name == 'sum':
            x = args[0]
            if isinstance(x, TracedTensor):
                axis = args[1] if len(args) > 1 else kwargs.get('dim', None)
                keepdims = kwargs.get('keepdim', False)
                result_node = graph.add_op(
                    OpType.SUM, [x._node], axis=axis, keepdims=keepdims,
                    name=f"sum_{graph._node_counter}")
                return TracedTensor(result_node, graph)

        elif func_name == 'mean':
            x = args[0]
            if isinstance(x, TracedTensor):
                axis = kwargs.get('dim', None)
                keepdims = kwargs.get('keepdim', False)
                result_node = graph.add_op(
                    OpType.MEAN, [x._node], axis=axis, keepdims=keepdims,
                    name=f"mean_{graph._node_counter}")
                return TracedTensor(result_node, graph)

        elif func_name == 'amax':
            x = args[0]
            if isinstance(x, TracedTensor):
                axis = args[1] if len(args) > 1 else kwargs.get('dim', None)
                keepdims = kwargs.get('keepdim', False)
                result_node = graph.add_op(
                    OpType.MAX_REDUCE, [x._node], axis=axis, keepdims=keepdims,
                    name=f"max_{graph._node_counter}")
                return TracedTensor(result_node, graph)

        elif func_name == 'gelu':
            x = args[0]
            if isinstance(x, TracedTensor):
                result_node = graph.add_op(
                    OpType.GELU, [x._node], name=f"gelu_{graph._node_counter}")
                return TracedTensor(result_node, graph)

        elif func_name == 'relu':
            x = args[0]
            if isinstance(x, TracedTensor):
                result_node = graph.add_op(
                    OpType.RELU, [x._node], name=f"relu_{graph._node_counter}")
                return TracedTensor(result_node, graph)

        elif func_name == 'silu':
            x = args[0]
            if isinstance(x, TracedTensor):
                sig_node = graph.add_op(
                    OpType.SIGMOID, [x._node],
                    name=f"sigmoid_{graph._node_counter}")
                mul_node = graph.add_op(
                    OpType.MUL, [x._node, sig_node],
                    name=f"silu_mul_{graph._node_counter}")
                return TracedTensor(mul_node, graph)

        elif func_name == 'sigmoid':
            x = args[0]
            if isinstance(x, TracedTensor):
                result_node = graph.add_op(
                    OpType.SIGMOID, [x._node], name=f"sigmoid_{graph._node_counter}")
                return TracedTensor(result_node, graph)

        elif func_name == 'tanh':
            x = args[0]
            if isinstance(x, TracedTensor):
                result_node = graph.add_op(
                    OpType.TANH, [x._node], name=f"tanh_{graph._node_counter}")
                return TracedTensor(result_node, graph)

        elif func_name == 'softmax':
            x = args[0]
            if isinstance(x, TracedTensor):
                axis = kwargs.get('dim', kwargs.get('axis', -1))
                if isinstance(args, tuple) and len(args) > 1 and isinstance(args[1], int):
                    axis = args[1]
                result_node = graph.add_op(
                    OpType.SOFTMAX, [x._node], axis=axis,
                    name=f"softmax_{graph._node_counter}")
                return TracedTensor(result_node, graph)

        elif func_name == 'max':
            x = args[0]
            if isinstance(x, TracedTensor):
                dim = kwargs.get('dim', None)
                if dim is None and len(args) > 1 and isinstance(args[1], int):
                    dim = args[1]
                if dim is not None:
                    keepdim = kwargs.get('keepdim', False)
                    result_node = graph.add_op(
                        OpType.MAX_REDUCE, [x._node], axis=dim, keepdims=keepdim,
                        name=f"max_reduce_{graph._node_counter}")
                    traced = TracedTensor(result_node, graph)
                    class MaxResult:
                        def __init__(self, values):
                            self.values = values
                            self.indices = None
                    return MaxResult(traced)

        elif func_name == 'pow':
            x = args[0]
            exp = args[1] if len(args) > 1 else kwargs.get('exponent', 2)
            if isinstance(x, TracedTensor):
                if isinstance(exp, (int, float)) and exp == 2:
                    mul_node = graph.add_op(
                        OpType.MUL, [x._node, x._node],
                        name=f"pow2_{graph._node_counter}")
                    return TracedTensor(mul_node, graph)
                elif isinstance(exp, (int, float)) and exp == 0.5:
                    sqrt_node = graph.add_op(
                        OpType.SQRT, [x._node],
                        name=f"sqrt_{graph._node_counter}")
                    return TracedTensor(sqrt_node, graph)
                else:
                    log_node = graph.add_op(
                        OpType.LOG, [x._node],
                        name=f"log_{graph._node_counter}")
                    log_t = TracedTensor(log_node, graph)
                    return (log_t * exp).exp()

        elif func_name == 'repeat_interleave':
            x = args[0]
            if isinstance(x, TracedTensor):
                repeats = args[1] if len(args) > 1 else kwargs.get('repeats', 1)
                dim = args[2] if len(args) > 2 else kwargs.get('dim', None)
                return x.repeat_interleave(repeats, dim=dim)

        elif func_name == 'cat':
            tensors = args[0]
            dim = kwargs.get('dim', 0)
            if len(args) > 1 and isinstance(args[1], int):
                dim = args[1]
            input_nodes = []
            for t in tensors:
                if isinstance(t, TracedTensor):
                    input_nodes.append(t._node)
            if input_nodes:
                out_shape = list(input_nodes[0].shape)
                concat_dim = dim if dim >= 0 else len(out_shape) + dim
                total = sum(n.shape[concat_dim] for n in input_nodes)
                out_shape[concat_dim] = total
                result_node = graph.add_op(
                    OpType.CONCAT, input_nodes,
                    shape=tuple(out_shape), axis=concat_dim,
                    name=f"concat_{graph._node_counter}")
                return TracedTensor(result_node, graph)

        elif func_name == 'topk':
            x = args[0]
            if isinstance(x, TracedTensor):
                k = args[1] if len(args) > 1 else kwargs.get('k')
                dim = args[2] if len(args) > 2 else kwargs.get('dim', -1)
                ndim = len(x.shape)
                dim = dim % ndim
                out_shape = list(x.shape)
                out_shape[dim] = k
                out_shape = tuple(out_shape)
                values_node = graph.add_op(
                    OpType.TOPK, [x._node],
                    shape=out_shape, dtype=x._node.dtype,
                    topk_k=k, topk_dim=dim, output_idx=0,
                    name=f"topk_values_{graph._node_counter}")
                indices_node = graph.add_op(
                    OpType.TOPK, [x._node],
                    shape=out_shape, dtype="int32",
                    topk_k=k, topk_dim=dim, output_idx=1,
                    paired_node_id=values_node.id,
                    name=f"topk_indices_{graph._node_counter}")
                values_node.params['paired_node_id'] = indices_node.id

                class TopkResult:
                    def __init__(self, values, indices):
                        self.values = values
                        self.indices = indices
                    def __iter__(self):
                        return iter((self.values, self.indices))
                    def __getitem__(self, idx):
                        return (self.values, self.indices)[idx]
                return TopkResult(
                    TracedTensor(values_node, graph),
                    TracedTensor(indices_node, graph))

        elif func_name == 'gather':
            x = args[0]
            dim = args[1] if len(args) > 1 else kwargs.get('dim')
            index = args[2] if len(args) > 2 else kwargs.get('index')
            if isinstance(x, TracedTensor) and isinstance(index, TracedTensor):
                ndim = len(x.shape)
                dim = dim % ndim
                result_node = graph.add_op(
                    OpType.GATHER, [x._node, index._node],
                    shape=index.shape, dtype=x._node.dtype, gather_dim=dim,
                    name=f"gather_{graph._node_counter}")
                return TracedTensor(result_node, graph)

        elif func_name == 'scatter_':
            self_tensor = args[0]
            dim = args[1] if len(args) > 1 else kwargs.get('dim')
            index = args[2] if len(args) > 2 else kwargs.get('index')
            src = args[3] if len(args) > 3 else kwargs.get('src')
            if isinstance(self_tensor, TracedTensor):
                input_nodes = [self_tensor._node]
                if isinstance(index, TracedTensor):
                    input_nodes.append(index._node)
                if isinstance(src, TracedTensor):
                    input_nodes.append(src._node)
                elif isinstance(src, (int, float)):
                    input_nodes.append(graph.add_constant(src))
                ndim = len(self_tensor.shape)
                dim = dim % ndim
                result_node = graph.add_op(
                    OpType.SCATTER, input_nodes,
                    shape=self_tensor.shape, dtype=self_tensor._node.dtype,
                    gather_dim=dim, name=f"scatter_{graph._node_counter}")
                return TracedTensor(result_node, graph)

        elif func_name == 'where':
            cond = args[0]
            x = args[1] if len(args) > 1 else kwargs.get('input')
            y = args[2] if len(args) > 2 else kwargs.get('other')
            if isinstance(cond, TracedTensor):
                if isinstance(x, TracedTensor) and isinstance(y, TracedTensor):
                    result_node = graph.add_op(
                        OpType.WHERE, [cond._node, x._node, y._node],
                        shape=x.shape, dtype=x._node.dtype,
                        name=f"where_{graph._node_counter}")
                    return TracedTensor(result_node, graph)

        elif func_name == 'zeros':
            if len(args) >= 1:
                if isinstance(args[0], (list, tuple)):
                    shape = tuple(args[0])
                elif isinstance(args[0], int):
                    shape = tuple(args)
                else:
                    shape = tuple(args)
                dtype = kwargs.get('dtype', torch.float16)
                np_dtype = {torch.float16: np.float16, torch.float32: np.float32,
                            torch.int32: np.int32, torch.int64: np.int64}.get(dtype, np.float16)
                arr = np.zeros(shape, dtype=np_dtype)
                const_node = graph.add_constant(arr, name=f"zeros_{graph._node_counter}")
                return TracedTensor(const_node, graph)

        elif func_name == 'full':
            if len(args) >= 2:
                shape = tuple(args[0])
                fill_value = args[1]
                dtype = kwargs.get('dtype', torch.float16)
                np_dtype = {torch.float16: np.float16, torch.float32: np.float32,
                            torch.int32: np.int32, torch.int64: np.int64}.get(dtype, np.float16)
                arr = np.full(shape, fill_value, dtype=np_dtype)
                const_node = graph.add_constant(arr, name=f"full_{graph._node_counter}")
                return TracedTensor(const_node, graph)

        elif func_name == 'stack':
            tensors = args[0]
            dim = args[1] if len(args) > 1 else kwargs.get('dim', 0)
            input_nodes = []
            for t in tensors:
                if isinstance(t, TracedTensor):
                    input_nodes.append(t._node)
            if input_nodes:
                base_shape = list(input_nodes[0].shape)
                if dim < 0:
                    dim = len(base_shape) + 1 + dim
                base_shape.insert(dim, len(input_nodes))
                out_shape = tuple(base_shape)
                result_node = graph.add_op(
                    OpType.STACK, input_nodes,
                    shape=out_shape, stack_dim=dim,
                    name=f"stack_{graph._node_counter}")
                return TracedTensor(result_node, graph)

        raise NotImplementedError(
            f"Operation {func_name} is not supported in STEP tracing. "
            f"Supported ops: {list(_TORCH_TO_OPTYPE.keys())}")


# =============================================================================
# Tracing API
# =============================================================================

def trace_function(func: Callable, *input_specs) -> Graph:
    """Trace a PyTorch function and build a Graph IR."""
    graph = Graph(name=func.__name__)

    param_names = list(signature(func).parameters.keys())
    traced_inputs = []

    for i, spec in enumerate(input_specs):
        if isinstance(spec, tuple) and len(spec) == 2 and isinstance(spec[0], tuple):
            shape, dtype = spec
        else:
            shape = spec
            dtype = "float16"

        name = param_names[i] if i < len(param_names) else f"input{i}"
        input_node = graph.add_input(name, shape, dtype)
        traced_inputs.append(TracedTensor(input_node, graph))

    _region_module._active_graph = graph

    try:
        result = func(*traced_inputs)
    finally:
        _region_module._active_graph = None

    if isinstance(result, TracedTensor):
        graph.set_output(result._node)
    elif isinstance(result, (list, tuple)):
        for r in result:
            if isinstance(r, TracedTensor):
                graph.set_output(r._node)
    else:
        raise ValueError(f"Unexpected return type: {type(result)}")

    return graph


def trace_with_tensors(func: Callable, *example_tensors: torch.Tensor) -> Graph:
    """Trace using example tensors for shape/dtype info."""
    input_specs = []
    for t in example_tensors:
        shape = tuple(t.shape)
        dtype_map = {
            torch.float16: "float16", torch.float32: "float32",
            torch.float64: "float64", torch.int32: "int32", torch.int64: "int64",
        }
        dtype = dtype_map.get(t.dtype, "float32")
        input_specs.append((shape, dtype))
    return trace_function(func, *input_specs)
