"""
Naive Compiler for STEP (fallback).

Every op gets its own HBM load/store — no fusion, no optimization.
Used as the last-resort compiler when the scheduled pipeline fails.
"""

import math
from typing import Dict, List, Optional
from ..ir.graph import Graph, Node, OpType, ELEMENTWISE_OPS
from ..schedule.hardware import (BLOCK_M, BLOCK_N, BLOCK_K, TILE_M, TILE_K,
                                  TILE_N, PMAX, MAX_ACC_TILES)
from .nki_ops import UNARY_MAP, BINARY_OPS, BINARY_SYM, REDUCTION_FUNC


class NaiveCompiler:
    """Naive compiler: every op gets HBM_Load -> Compute -> HBM_Store."""

    def __init__(self):
        self.lines: List[str] = []
        self.indent = 0
        self.buf_map: Dict[int, str] = {}
        self.intents: dict = {}

    def line(self, text: str = ""):
        if text:
            self.lines.append("    " * self.indent + text)
        else:
            self.lines.append("")

    def indent_in(self):
        self.indent += 1

    def indent_out(self):
        self.indent -= 1

    def compile(self, graph: Graph, intents: dict = None) -> str:
        self.intents = intents or {}
        self.lines = []
        self.buf_map = {}
        self.indent = 0

        self.line("import neuronxcc.nki as nki")
        self.line("import neuronxcc.nki.language as nl")
        self.line("import neuronxcc.nki.isa as nisa")
        self.line("import numpy as np")
        self.line()
        self.line()

        input_params = ", ".join(n.name for n in graph.inputs)
        self.line("@nki.jit")
        self.line(f"def {graph.name}_kernel({input_params}):")
        self.indent_in()
        self.line('"""Generated NKI kernel (STEP naive compiler fallback)."""')

        for n in graph.inputs:
            self.buf_map[n.id] = n.name

        # Handle constants
        for n in graph.nodes:
            if n.op_type == OpType.CONSTANT:
                val = n.params.get('value', 0)
                self.buf_map[n.id] = repr(val)

        topo = graph.topological_sort()
        op_nodes = [n for n in topo if n.op_type not in (OpType.INPUT, OpType.CONSTANT)]

        if not op_nodes:
            # No compute nodes — just return first input
            self.line(f"return {graph.inputs[0].name}")
            self.indent_out()
            return "\n".join(self.lines)

        out_node = graph.outputs[0]

        # Allocate HBM buffers for intermediates and output
        # For online softmax, allocate stats buffers
        has_online_softmax = False
        softmax_M = 0
        for node in op_nodes:
            if node.op_type == OpType.SOFTMAX:
                numerical = self.intents.get('numerical', {})
                if numerical.get('stability') == 'online':
                    has_online_softmax = True
                    softmax_M = node.shape[-2] if len(node.shape) >= 2 else 128

        if has_online_softmax:
            self.line(f"stats_max_hbm = nl.ndarray([{softmax_M}, 1], dtype=nl.float32, buffer=nl.shared_hbm)")
            self.line(f"stats_sum_hbm = nl.ndarray([{softmax_M}, 1], dtype=nl.float32, buffer=nl.shared_hbm)")

        shape_str = ", ".join(str(d) for d in out_node.shape)
        self.line(f"out = nl.ndarray([{shape_str}], dtype=nl.float16, buffer=nl.shared_hbm)")

        for node in op_nodes:
            if node.id == out_node.id:
                self.buf_map[node.id] = "out"
            elif node.id not in self.buf_map:
                buf = f"buf_{node.id}"
                ss = ", ".join(str(d) for d in node.shape)
                dt = "nl.float32" if node.dtype == "float32" else "nl.float16"
                self.line(f"{buf} = nl.ndarray([{ss}], dtype={dt}, buffer=nl.shared_hbm)")
                self.buf_map[node.id] = buf

        self.line()

        for node in op_nodes:
            self._emit_naive_op(node)

        self.line()
        self.line("return out")
        self.indent_out()
        self.line()

        return "\n".join(self.lines)

    def _emit_naive_op(self, node: Node):
        out_buf = self.buf_map.get(node.id, f"buf_{node.id}")
        if node.op_type == OpType.MATMUL:
            self._emit_naive_matmul(node, out_buf)
        elif node.op_type == OpType.TRANSPOSE:
            self._emit_naive_transpose(node, out_buf)
        elif node.op_type == OpType.SOFTMAX:
            self._emit_naive_softmax(node, out_buf)
        elif node.op_type in (OpType.MEAN, OpType.SUM, OpType.MAX_REDUCE, OpType.MIN_REDUCE):
            self._emit_naive_reduction(node, out_buf)
        elif node.op_type in UNARY_MAP:
            self._emit_naive_unary(node, out_buf)
        elif node.op_type in BINARY_OPS:
            self._emit_naive_binary(node, out_buf)
        elif node.op_type == OpType.VIEW:
            self._emit_naive_view(node, out_buf)
        elif node.op_type in (OpType.SLICE, OpType.SELECT, OpType.CONCAT,
                              OpType.REPEAT_INTERLEAVE, OpType.STACK):
            self._emit_naive_structural(node, out_buf)

    def _emit_naive_matmul(self, node: Node, out_buf: str):
        left = node.inputs[0]
        right = node.inputs[1]
        left_buf = self.buf_map[left.id]
        right_buf = self.buf_map[right.id]

        # Handle batched matmul
        left_shape = left.shape
        right_shape = right.shape

        # Get M, K, N from the last 2 dims
        M = left_shape[-2]
        K = left_shape[-1]
        N = right_shape[-1]

        # Batch dimensions
        batch_dims = left_shape[:-2]
        batch_prefix = ""
        batch_indent = 0
        batch_loops = []

        for bi, bs in enumerate(batch_dims):
            var = f"b{bi}"
            self.line(f"for {var} in nl.affine_range({bs}):")
            self.indent_in()
            batch_prefix += f"{var}, " if bi == 0 else f"{var}, "
            batch_loops.append(var)
            batch_indent += 1

        # Build batch prefix for indexing
        bp = ""
        if batch_loops:
            bp = ", ".join(batch_loops) + ", "

        bm = min(BLOCK_M, M)
        bn = min(BLOCK_N, N)
        bk = min(BLOCK_K, K)
        tiles_m = bm // PMAX
        tiles_k = bk // PMAX
        num_bm = M // bm
        num_bn = N // bn
        num_bk = K // bk

        # M-grouping
        total_m_tiles = num_bm * tiles_m
        if total_m_tiles > MAX_ACC_TILES:
            m_blocks_per_group = MAX_ACC_TILES // tiles_m
            while num_bm % m_blocks_per_group != 0 and m_blocks_per_group > 1:
                m_blocks_per_group -= 1
            num_m_groups = num_bm // m_blocks_per_group
            m_tiles_per_group = m_blocks_per_group * tiles_m
        else:
            num_m_groups = 1
            m_blocks_per_group = num_bm
            m_tiles_per_group = total_m_tiles

        self.line(f"# Naive matmul: ({M},{K}) @ ({K},{N}) -> ({M},{N})")
        self.line(f"for b_n in nl.affine_range({num_bn}):")
        self.indent_in()
        self.line(f"n_blk_start = b_n * {bn}")

        if num_m_groups > 1:
            self.line(f"for m_grp in nl.affine_range({num_m_groups}):")
            self.indent_in()

        self.line(f"acc_tiles = nl.zeros(({m_tiles_per_group}, nl.par_dim({PMAX}), {bn}), dtype=nl.float32, buffer=nl.sbuf)")

        self.line(f"for b_k in nl.sequential_range({num_bk}):")
        self.indent_in()
        self.line(f"k_blk_start = b_k * {bk}")

        self.line(f"rhs_tiles = nl.ndarray(({tiles_k}, nl.par_dim({PMAX}), {bn}), dtype={right_buf}.dtype, buffer=nl.sbuf)")
        self.line(f"for i_rhs in nl.affine_range({tiles_k}):")
        self.indent_in()
        self.line(f"rhs_k = k_blk_start + i_rhs * {PMAX}")
        self.line(f"rhs_tiles[i_rhs] = nl.load({right_buf}[{bp}rhs_k:rhs_k + {PMAX}, n_blk_start:n_blk_start + {bn}])")
        self.indent_out()

        self.line(f"for b_m in nl.affine_range({m_blocks_per_group}):")
        self.indent_in()
        if num_m_groups > 1:
            self.line(f"m_blk_start = (m_grp * {m_blocks_per_group} + b_m) * {bm}")
        else:
            self.line(f"m_blk_start = b_m * {bm}")

        self.line(f"lhs_tiles = nl.ndarray(({tiles_m}, nl.par_dim({PMAX}), {bk}), dtype={left_buf}.dtype, buffer=nl.sbuf)")
        self.line(f"for i_lhs in nl.affine_range({tiles_m}):")
        self.indent_in()
        self.line(f"lhs_m = m_blk_start + i_lhs * {PMAX}")
        self.line(f"lhs_tiles[i_lhs] = nl.load({left_buf}[{bp}lhs_m:lhs_m + {PMAX}, k_blk_start:k_blk_start + {bk}])")
        self.indent_out()

        self.line(f"for i_m in nl.affine_range({tiles_m}):")
        self.indent_in()
        self.line(f"psum_tile = nl.zeros(({PMAX}, {bn}), dtype=nl.float32, buffer=nl.psum)")
        self.line(f"for i_k in nl.affine_range({tiles_k}):")
        self.indent_in()
        self.line(f"lhs_tile = lhs_tiles[i_m, :, i_k * {PMAX}:(i_k + 1) * {PMAX}]")
        self.line(f"lhs_tile_T = nisa.nc_transpose(lhs_tile)")
        self.line(f"rhs_tile = rhs_tiles[i_k, :, :]")
        self.line(f"psum_tile += nisa.nc_matmul(lhs_tile_T, rhs_tile)")
        self.indent_out()
        self.line(f"acc_idx = b_m * {tiles_m} + i_m")
        self.line(f"acc_tiles[acc_idx] = nisa.tensor_tensor(data1=acc_tiles[acc_idx], data2=psum_tile, op=np.add)")
        self.indent_out()

        self.indent_out()  # b_m
        self.indent_out()  # b_k

        # Store
        self.line(f"for i_store in nl.affine_range({m_tiles_per_group}):")
        self.indent_in()
        self.line(f"s_m_blk = i_store // {tiles_m}")
        self.line(f"s_m_tile = i_store % {tiles_m}")
        if num_m_groups > 1:
            self.line(f"s_m_start = (m_grp * {m_blocks_per_group} + s_m_blk) * {bm} + s_m_tile * {PMAX}")
        else:
            self.line(f"s_m_start = s_m_blk * {bm} + s_m_tile * {PMAX}")
        self.line(f"nl.store({out_buf}[{bp}s_m_start:s_m_start + {PMAX}, n_blk_start:n_blk_start + {bn}], value=acc_tiles[i_store])")
        self.indent_out()

        if num_m_groups > 1:
            self.indent_out()  # m_grp
        self.indent_out()  # b_n

        # Close batch loops
        for _ in range(batch_indent):
            self.indent_out()
        self.line()

    def _emit_naive_transpose(self, node: Node, out_buf: str):
        inp = node.inputs[0]
        inp_buf = self.buf_map[inp.id]

        # Handle batch dimensions
        inp_shape = inp.shape
        batch_dims = inp_shape[:-2]
        batch_loops = []
        batch_indent = 0
        for bi, bs in enumerate(batch_dims):
            var = f"b{bi}"
            self.line(f"for {var} in nl.affine_range({bs}):")
            self.indent_in()
            batch_loops.append(var)
            batch_indent += 1
        bp = (", ".join(batch_loops) + ", ") if batch_loops else ""

        out_rows, out_cols = node.shape[-2], node.shape[-1]
        t_tile = min(128, out_rows, out_cols)
        bm = min(BLOCK_M, out_rows)
        bn = min(BLOCK_N, out_cols)

        self.line(f"# Naive transpose")
        self.line(f"for i_bm in nl.affine_range(0, {out_rows}, {bm}):")
        self.indent_in()
        self.line(f"for i_bn in nl.affine_range(0, {out_cols}, {bn}):")
        self.indent_in()
        self.line(f"for i_tm in nl.affine_range(0, {bm}, {t_tile}):")
        self.indent_in()
        self.line(f"for i_tn in nl.affine_range(0, {bn}, {t_tile}):")
        self.indent_in()
        gm = "(i_bm+i_tm)"
        gn = "(i_bn+i_tn)"
        self.line(f"tile = nl.load({inp_buf}[{bp}{gn}:{gn}+{t_tile}, {gm}:{gm}+{t_tile}])")
        self.line(f"tile_t = nisa.nc_transpose(tile)")
        self.line(f"nl.store({out_buf}[{bp}{gm}:{gm}+{t_tile}, {gn}:{gn}+{t_tile}], value=tile_t)")
        self.indent_out()
        self.indent_out()
        self.indent_out()
        self.indent_out()

        for _ in range(batch_indent):
            self.indent_out()
        self.line()

    def _emit_naive_softmax(self, node: Node, out_buf: str):
        numerical = self.intents.get('numerical', {})
        if numerical.get('stability') == 'online':
            self._emit_naive_softmax_online(node, out_buf)
        else:
            self._emit_naive_softmax_offline(node, out_buf)

    def _emit_naive_softmax_offline(self, node: Node, out_buf: str):
        inp = node.inputs[0]
        inp_buf = self.buf_map[inp.id]
        M, N = node.shape[-2], node.shape[-1]
        tile_m = min(128, M)

        self.line(f"# Naive softmax offline (dim=-1)")
        self.line(f"for i_m in nl.affine_range(0, {M}, {tile_m}):")
        self.indent_in()
        self.line(f"x_tile = nl.load({inp_buf}[i_m:i_m+{tile_m}, 0:{N}])")
        self.line(f"row_max = nl.max(x_tile, axis=1, keepdims=True)")
        self.line(f"shifted = nl.subtract(x_tile, row_max)")
        self.line(f"exp_val = nl.exp(shifted)")
        self.line(f"row_sum = nl.sum(exp_val, axis=1, keepdims=True)")
        self.line(f"normalized = nl.multiply(exp_val, nl.divide(1.0, row_sum))")
        self.line(f"nl.store({out_buf}[i_m:i_m+{tile_m}, 0:{N}], value=normalized)")
        self.indent_out()
        self.line()

    def _emit_naive_softmax_online(self, node: Node, out_buf: str):
        inp = node.inputs[0]
        inp_buf = self.buf_map[inp.id]
        M, N = node.shape[-2], node.shape[-1]
        tile_m = min(128, M)
        tile_n = min(512, N)

        self.line(f"# Naive softmax online 2-pass (dim=-1)")

        # Pass 1: compute running stats (HBM round-trip avoids scope leak)
        self.line(f"# Pass 1: compute running stats")
        self.line(f"for i_m in nl.affine_range(0, {M}, {tile_m}):")
        self.indent_in()
        self.line(f"init_max = nl.full(({tile_m}, 1), -65504.0, dtype=nl.float32, buffer=nl.sbuf)")
        self.line(f"init_sum = nl.zeros(({tile_m}, 1), dtype=nl.float32, buffer=nl.sbuf)")
        self.line(f"nl.store(stats_max_hbm[i_m:i_m+{tile_m}, :], value=init_max)")
        self.line(f"nl.store(stats_sum_hbm[i_m:i_m+{tile_m}, :], value=init_sum)")
        self.line(f"for i_n in nl.sequential_range(0, {N}, {tile_n}):")
        self.indent_in()
        self.line(f"running_max = nl.load(stats_max_hbm[i_m:i_m+{tile_m}, :])")
        self.line(f"running_sum = nl.load(stats_sum_hbm[i_m:i_m+{tile_m}, :])")
        self.line(f"x_tile = nl.load({inp_buf}[i_m:i_m+{tile_m}, i_n:i_n+{tile_n}])")
        self.line(f"local_max = nl.max(x_tile, axis=1, keepdims=True)")
        self.line(f"new_max = nl.maximum(running_max, local_max)")
        self.line(f"max_diff = nisa.tensor_tensor(data1=running_max, data2=new_max, op=np.subtract)")
        self.line(f"correction = nl.exp(max_diff)")
        self.line(f"new_sum = nisa.tensor_tensor(data1=running_sum, data2=correction, op=np.multiply)")
        self.line(f"shifted = nl.subtract(x_tile, new_max)")
        self.line(f"local_exp = nl.exp(shifted)")
        self.line(f"local_sum = nl.sum(local_exp, axis=1, keepdims=True)")
        self.line(f"new_sum = nisa.tensor_tensor(data1=new_sum, data2=local_sum, op=np.add)")
        self.line(f"nl.store(stats_max_hbm[i_m:i_m+{tile_m}, :], value=new_max)")
        self.line(f"nl.store(stats_sum_hbm[i_m:i_m+{tile_m}, :], value=new_sum)")
        self.indent_out()
        self.indent_out()

        # Pass 2: normalize
        self.line(f"# Pass 2: normalize")
        self.line(f"for i_m in nl.affine_range(0, {M}, {tile_m}):")
        self.indent_in()
        self.line(f"final_max = nl.load(stats_max_hbm[i_m:i_m+{tile_m}, :])")
        self.line(f"final_sum = nl.load(stats_sum_hbm[i_m:i_m+{tile_m}, :])")
        self.line(f"inv_sum = nl.divide(1.0, final_sum)")
        self.line(f"for i_n in nl.affine_range(0, {N}, {tile_n}):")
        self.indent_in()
        self.line(f"x_tile = nl.load({inp_buf}[i_m:i_m+{tile_m}, i_n:i_n+{tile_n}])")
        self.line(f"shifted = nl.subtract(x_tile, final_max)")
        self.line(f"exp_val = nl.exp(shifted)")
        self.line(f"normalized = nl.multiply(exp_val, inv_sum)")
        self.line(f"nl.store({out_buf}[i_m:i_m+{tile_m}, i_n:i_n+{tile_n}], value=normalized)")
        self.indent_out()
        self.indent_out()
        self.line()

    def _emit_naive_reduction(self, node: Node, out_buf: str):
        inp = node.inputs[0]
        inp_buf = self.buf_map[inp.id]
        inp_shape = inp.shape
        axis = node.params.get('axis', -1) if node.params.get('axis') is not None else -1
        if axis < 0:
            axis = len(inp_shape) + axis

        if len(inp_shape) != 2:
            self.line(f"# unsupported: reduction on non-2D tensor {inp_shape}")
            return

        M, N = inp_shape
        tile_m = min(128, M)

        reduce_fn = REDUCTION_FUNC.get(node.op_type, "nl.sum")

        if axis == 1:
            keepdims = node.params.get('keepdims', False)
            self.line(f"# Naive {node.op_type.name} over axis={axis}")
            self.line(f"for i_m in nl.affine_range(0, {M}, {tile_m}):")
            self.indent_in()
            self.line(f"x_tile = nl.load({inp_buf}[i_m:i_m+{tile_m}, 0:{N}])")
            self.line(f"reduced = {reduce_fn}(x_tile, axis=1, keepdims=True)")
            self.line(f"nl.store({out_buf}[i_m:i_m+{tile_m}, 0:1], value=reduced)")
            self.indent_out()
            self.line()
        elif axis == 0:
            self.line(f"# unsupported: naive reduction over axis=0")
            self.line()
        else:
            self.line(f"# unsupported: naive reduction over axis={axis}")
            self.line()

    def _emit_naive_unary(self, node: Node, out_buf: str):
        inp = node.inputs[0]
        inp_buf = self.buf_map[inp.id]

        if len(node.shape) < 2:
            self.line(f"# unsupported: unary on <2D tensor {node.shape}")
            return

        M, N = node.shape[-2], node.shape[-1]
        bm = min(BLOCK_M, M)
        bn = min(BLOCK_N, N)
        tm = min(TILE_M, bm)
        tn = min(TILE_N, bn)
        nki_op = UNARY_MAP[node.op_type]

        self.line(f"# Naive {node.op_type.name}")
        self.line(f"for i_bm in nl.affine_range(0, {M}, {bm}):")
        self.indent_in()
        self.line(f"for i_bn in nl.affine_range(0, {N}, {bn}):")
        self.indent_in()
        self.line(f"for i_tm in nl.affine_range(0, {bm}, {tm}):")
        self.indent_in()
        self.line(f"for i_tn in nl.affine_range(0, {bn}, {tn}):")
        self.indent_in()
        gm = "(i_bm+i_tm)"
        gn = "(i_bn+i_tn)"
        self.line(f"a = nl.load({inp_buf}[{gm}:{gm}+{tm}, {gn}:{gn}+{tn}])")
        self.line(f"result = {nki_op.format('a')}")
        self.line(f"nl.store({out_buf}[{gm}:{gm}+{tm}, {gn}:{gn}+{tn}], value=result)")
        self.indent_out()
        self.indent_out()
        self.indent_out()
        self.indent_out()
        self.line()

    def _emit_naive_binary(self, node: Node, out_buf: str):
        left = node.inputs[0]
        right = node.inputs[1]

        if len(node.shape) < 2:
            self.line(f"# unsupported: binary on <2D tensor {node.shape}")
            return

        M, N = node.shape[-2], node.shape[-1]
        bm = min(BLOCK_M, M)
        bn = min(BLOCK_N, N)
        tm = min(TILE_M, bm)
        tn = min(TILE_N, bn)

        op_sym = BINARY_SYM.get(node.op_type)

        def _load_expr(operand, var_name, gm, gn, tm_s, tn_s):
            if operand.op_type == OpType.CONSTANT:
                val = operand.params.get('value', 0)
                return str(val)
            buf = self.buf_map[operand.id]
            oshape = operand.shape
            if len(oshape) >= 2:
                om, on = oshape[-2], oshape[-1]
                if om == 1:
                    self.line(f"{var_name} = nl.load({buf}[0:1, {gn}:{gn}+{tn_s}])")
                    self.line(f"{var_name} = nl.broadcast_to({var_name}, shape=({tm_s}, {tn_s}))")
                    return var_name
                elif on == 1:
                    self.line(f"{var_name} = nl.load({buf}[{gm}:{gm}+{tm_s}, 0:1])")
                    return var_name
            self.line(f"{var_name} = nl.load({buf}[{gm}:{gm}+{tm_s}, {gn}:{gn}+{tn_s}])")
            return var_name

        self.line(f"# Naive {node.op_type.name}")
        self.line(f"for i_bm in nl.affine_range(0, {M}, {bm}):")
        self.indent_in()
        self.line(f"for i_bn in nl.affine_range(0, {N}, {bn}):")
        self.indent_in()
        self.line(f"for i_tm in nl.affine_range(0, {bm}, {tm}):")
        self.indent_in()
        self.line(f"for i_tn in nl.affine_range(0, {bn}, {tn}):")
        self.indent_in()
        gm = "(i_bm+i_tm)"
        gn = "(i_bn+i_tn)"

        left_expr = _load_expr(left, "a", gm, gn, tm, tn)
        right_expr = _load_expr(right, "b", gm, gn, tm, tn)

        if op_sym:
            self.line(f"result = {left_expr} {op_sym} {right_expr}")
        elif node.op_type == OpType.MAX:
            self.line(f"result = nl.maximum({left_expr}, {right_expr})")
        elif node.op_type == OpType.MIN:
            self.line(f"result = nl.minimum({left_expr}, {right_expr})")
        else:
            self.line(f"result = {left_expr} + {right_expr}")

        self.line(f"nl.store({out_buf}[{gm}:{gm}+{tm}, {gn}:{gn}+{tn}], value=result)")
        self.indent_out()
        self.indent_out()
        self.indent_out()
        self.indent_out()
        self.line()

    def _emit_naive_view(self, node: Node, out_buf: str):
        """VIEW is just a copy with shape change."""
        inp = node.inputs[0]
        inp_buf = self.buf_map[inp.id]
        # Just alias — VIEW doesn't change data
        self.buf_map[node.id] = inp_buf

    def _emit_naive_structural(self, node: Node, out_buf: str):
        """Structural ops alias the input buffer."""
        if node.inputs:
            inp = node.inputs[0]
            inp_buf = self.buf_map.get(inp.id, f"buf_{inp.id}")
            self.buf_map[node.id] = inp_buf
