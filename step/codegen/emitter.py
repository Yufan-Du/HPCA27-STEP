"""
Generic Code Emitter for STEP — Schedule-Driven RISC Architecture.

The emitter is a schedule interpreter. It reads:
  Schedule.dim_order   → loop structure
  Schedule.placements  → load positioning (hoist levels)
  FusionGroup.fused_edges  → SBUF vs HBM decisions

It never makes optimization decisions — it only translates the schedule into NKI code.

Low-level primitives (map 1:1 to NKI ISA):
  _p_loop     — tiled loop (affine or sequential)
  _p_load     — DMA HBM → SBUF
  _p_store    — DMA SBUF → HBM
  _p_compute  — expression from COMPUTE_TABLE
  _p_alloc    — on-chip buffer (SBUF/PSUM)
  _p_accum    — partial result accumulation
  _p_cast     — type conversion copy

Instruction formats (selected from ACCUMULATOR_SPEC table, NOT from op_type):
  spatial     — M×N tiling: elementwise, unary, transpose
  reduction   — M tiling + full-row load: sum, mean, max/min reduce
  contraction — N×M×K nested + PSUM accumulation: matmul

Op-specific knowledge lives ONLY in nki_ops.py tables.
"""

import math
from typing import List, Dict, Set, Tuple, Optional
from ..ir.graph import Graph, Node, OpType, STRUCTURAL_OPS
from ..partitioner import FusionGroup
from ..analysis.dimensions import DimRole
from ..schedule.hardware import (PMAX, TILE_M, TILE_K, TILE_N, BLOCK_M, BLOCK_N,
                                  MAX_ACC_TILES, SBUF_BUDGET, MAX_STREAM_TILE,
                                  SRAM_USABLE)
from .nki_ops import (COMPUTE_TABLE, ACCUMULATOR_SPEC, TILE_CONSTRAINTS,
                      INPUT_COORD_SWAP, derive_accumulator,
                      MASK_PREDICATE, MASK_EXPRESSION, CORRECTION_TABLE,
                      ONLINE_MERGE, ISA_ACTIVATION_REDUCE, ISA_POST_REDUCTION)
from .scheduled import emit_scheduled_group, USE_SCHEDULED


import re as _re


def _sbuf_tile_index(slices_str, orig_dims, pmax):
    """Convert HBM multi-dim slice to SBUF tiled index.

    Given a slice string like "0, s_m:s_m+128, 0:16" for original shape
    [1, 2048, 16], compute the tile index expression for the tiled SBUF
    shape (total_tiles, par_dim(128), free_dim).

    The partition dim (penultimate) is sliced as `expr:expr+PMAX`.
    We extract `expr` and compute `expr // PMAX` plus any batch offset.

    Returns: tile index expression string, or None if pattern doesn't match.
    """
    parts = [p.strip() for p in slices_str.split(',')]
    ndim = len(orig_dims)
    if len(parts) != ndim:
        return None

    # Partition dim is penultimate (index -2)
    par_slice = parts[ndim - 2]

    # Parse partition slice: "expr:expr+PMAX"
    m = _re.match(r'^(.+):(.+)\+(\d+)$', par_slice)
    if not m:
        # Try "start:end" where both are numeric
        m2 = _re.match(r'^(\d+):(\d+)$', par_slice)
        if m2:
            start_val = int(m2.group(1))
            end_val = int(m2.group(2))
            if end_val - start_val == pmax:
                tile_expr = str(start_val // pmax)
            else:
                return None
        else:
            return None
    else:
        start_expr = m.group(1)
        check_expr = m.group(2)
        stride = int(m.group(3))
        if stride != pmax:
            return None
        if start_expr != check_expr:
            return None
        try:
            val = int(start_expr)
            tile_expr = str(val // pmax)
        except ValueError:
            tile_expr = f"({start_expr}) // {pmax}"

    # Account for batch dimensions
    if len(orig_dims) > 2:
        batch_parts = parts[:-2]
        n_par_tiles = orig_dims[-2] // pmax
        batch_offset_parts = []
        stride = n_par_tiles
        for bi in range(len(batch_parts) - 1, -1, -1):
            bp = batch_parts[bi].strip()
            try:
                bv = int(bp)
                if bv != 0:
                    batch_offset_parts.append(f"{bv} * {stride}")
            except ValueError:
                batch_offset_parts.append(f"{bp} * {stride}")
            if bi > 0:
                stride *= orig_dims[bi]
        if batch_offset_parts:
            batch_offset = " + ".join(batch_offset_parts)
            tile_expr = f"{batch_offset} + {tile_expr}"

    return tile_expr


def _postprocess_nki(code: str, target_depth: int = None) -> str:
    """Post-process generated NKI code for readability.

    1. Eliminate trivial loops: `for x in nl.affine_range(1):` → inline body
    2. Eliminate trivial loops: `for x in nl.affine_range(0, N, N):` → inline body (x=0)
    3. Remove dead HBM allocations (allocated but never referenced in body)
    4. When target_depth==1: convert outermost affine_range to sequential_range+no_reorder
    """
    lines = code.split('\n')

    # --- Pass 1: Eliminate trivial loops ---
    changed = True
    while changed:
        changed = False
        new_lines = []
        i = 0
        while i < len(lines):
            line = lines[i]
            stripped = line.strip()

            # Match `for VAR in nl.affine_range(1):` or `nl.sequential_range(1):`
            m1 = _re.match(
                r'^(\s*)for\s+(\w+)\s+in\s+nl\.(affine_range|sequential_range)\(1\)\s*:',
                line
            )
            # Match `for VAR in nl.affine_range(0, N, N):` where both Ns are the same
            m2 = _re.match(
                r'^(\s*)for\s+(\w+)\s+in\s+nl\.affine_range\(0,\s*(\d+),\s*(\d+)\)\s*:',
                line
            )
            is_trivial = False
            loop_indent = ''
            loop_var = ''
            loop_val = '0'

            if m1:
                is_trivial = True
                loop_indent = m1.group(1)
                loop_var = m1.group(2)
                loop_val = '0'
            elif m2 and m2.group(3) == m2.group(4):
                is_trivial = True
                loop_indent = m2.group(1)
                loop_var = m2.group(2)
                loop_val = '0'

            if is_trivial:
                changed = True
                body_indent = loop_indent + '    '
                i += 1
                # Collect body lines (indented deeper than loop)
                while i < len(lines):
                    if not lines[i].strip():
                        # Blank line — keep but dedent
                        new_lines.append('')
                        i += 1
                        continue
                    if lines[i].startswith(body_indent):
                        # Body line: dedent by removing one indent level
                        dedented = loop_indent + lines[i][len(body_indent):]
                        # Replace loop variable with its value
                        dedented = _re.sub(
                            r'\b' + loop_var + r'\b', loop_val, dedented
                        )
                        new_lines.append(dedented)
                        i += 1
                    else:
                        break
            else:
                new_lines.append(line)
                i += 1
        lines = new_lines

    # --- Pass 2: Remove dead HBM allocations ---
    # Find all `VAR = nl.ndarray(..., buffer=nl.shared_hbm)` allocations
    # Check if VAR is used anywhere else in the code
    alloc_pattern = _re.compile(
        r'^(\s*)(\w+)\s*=\s*nl\.ndarray\(.*buffer=nl\.shared_hbm\)'
    )
    # First pass: find all HBM alloc vars
    alloc_vars = {}  # var_name → line_index
    for idx, line in enumerate(lines):
        m = alloc_pattern.match(line)
        if m:
            alloc_vars[m.group(2)] = idx

    # Second pass: check usage (excluding the allocation line itself)
    dead_lines = set()
    for var_name, alloc_idx in alloc_vars.items():
        used = False
        for idx, line in enumerate(lines):
            if idx == alloc_idx:
                continue
            if _re.search(r'\b' + _re.escape(var_name) + r'\b', line):
                used = True
                break
        if not used:
            dead_lines.add(alloc_idx)

    if dead_lines:
        lines = [l for i, l in enumerate(lines) if i not in dead_lines]

    # --- Pass 2b: Promote tiny HBM intermediates to SBUF ---
    # When an HBM intermediate buffer is small enough to fit entirely in SBUF
    # alongside other buffers, keep it in SBUF to avoid the HBM round-trip.
    # The buffer is re-shaped into tiled form: [n_tiles, nl.par_dim(PMAX), free]
    # and all load/store references are converted to tiled indexing.
    SBUF_INTERMEDIATE_THRESHOLD = 1 * 1024 * 1024  # 1 MB
    _PMAX = 128  # NKI partition dimension max
    _dtype_bytes_map = {'nl.float16': 2, 'nl.bfloat16': 2, 'nl.float32': 4,
                        'nl.int32': 4, 'nl.int64': 8}

    # Re-scan for HBM allocs (dead ones already removed)
    alloc_pattern2 = _re.compile(
        r'^(\s*)(\w+)\s*=\s*nl\.ndarray\(\[([^\]]+)\],\s*'
        r'dtype=(\w+\.\w+),\s*buffer=nl\.shared_hbm\)')
    hbm_allocs = {}  # var_name -> (line_idx, shape_str, dtype_str, indent, dims)
    for idx, line in enumerate(lines):
        m = alloc_pattern2.match(line)
        if m:
            try:
                dims = [int(d.strip()) for d in m.group(3).split(',')]
                hbm_allocs[m.group(2)] = (idx, m.group(3), m.group(4),
                                          m.group(1), dims)
            except (ValueError, TypeError):
                pass

    # Find return statement to identify output buffers
    return_vars = set()
    for line in lines:
        rm = _re.match(r'^\s*return\s+(.+)', line)
        if rm:
            for v in rm.group(1).split(','):
                return_vars.add(v.strip())

    # Identify promotable buffers: tiny, not output, not used with dma_transpose,
    # partition dim divisible by PMAX.
    # promote_info: var -> (dims, dtype_str, total_tiles, par_size, free_size)
    promote_info = {}
    for var_name, (alloc_idx, shape_str, dtype_str, indent, dims) in hbm_allocs.items():
        if var_name in return_vars:
            continue
        if len(dims) < 2:
            continue
        nbytes = 1
        for d in dims:
            nbytes *= d
        nbytes *= _dtype_bytes_map.get(dtype_str, 2)
        if nbytes > SBUF_INTERMEDIATE_THRESHOLD:
            continue
        par_dim_val = dims[-2]
        free_dim_val = dims[-1]
        if par_dim_val % _PMAX != 0:
            continue
        # Check not used with dma_transpose
        has_dma = False
        for line in lines:
            if _re.search(r'nisa\.dma_transpose\(\s*' + _re.escape(var_name) + r'\b', line):
                has_dma = True
                break
        if has_dma:
            continue
        n_tiles = par_dim_val // _PMAX
        batch_dims = dims[:-2]
        n_batch = 1
        for b in batch_dims:
            n_batch *= b
        total_tiles = n_batch * n_tiles
        promote_info[var_name] = (dims, dtype_str, total_tiles, _PMAX, free_dim_val)

    if promote_info:
        new_lines = []
        for idx, line in enumerate(lines):
            modified = False
            for var_name, info in promote_info.items():
                dims, dtype_str, total_tiles, par_size, free_size = info
                if modified:
                    break

                # Replace HBM declaration with tiled SBUF
                m = alloc_pattern2.match(line)
                if m and m.group(2) == var_name:
                    indent = m.group(1)
                    new_lines.append(
                        f"{indent}{var_name} = nl.ndarray("
                        f"({total_tiles}, nl.par_dim({par_size}), "
                        f"{free_size}), dtype={dtype_str}, "
                        f"buffer=nl.sbuf)")
                    modified = True
                    break

                # Replace nl.store(buf[slices], value=val)
                store_pat = _re.match(
                    r'^(\s*)nl\.store\(' + _re.escape(var_name) +
                    r'\[([^\]]+)\],\s*value=(.+)\)\s*$', line)
                if store_pat:
                    sindent = store_pat.group(1)
                    slices_str = store_pat.group(2)
                    val = store_pat.group(3)
                    tile_idx = _sbuf_tile_index(slices_str, dims, _PMAX)
                    if tile_idx is not None:
                        new_lines.append(
                            f"{sindent}{var_name}[{tile_idx}] = "
                            f"nl.copy({val}, dtype={dtype_str})")
                        modified = True
                        break

                # Replace var = nl.load(buf[slices])
                load_pat = _re.match(
                    r'^(\s*)(.+?)\s*=\s*nl\.load\(' + _re.escape(var_name) +
                    r'\[([^\]]+)\]\)\s*$', line)
                if load_pat:
                    lindent = load_pat.group(1)
                    lvar = load_pat.group(2)
                    lslices = load_pat.group(3)
                    tile_idx = _sbuf_tile_index(lslices, dims, _PMAX)
                    if tile_idx is not None:
                        new_lines.append(
                            f"{lindent}{lvar} = {var_name}[{tile_idx}]")
                        modified = True
                        break

            if not modified:
                new_lines.append(line)
        lines = new_lines

    # --- Pass 3: Clean up consecutive blank lines ---
    result = []
    prev_blank = False
    for line in lines:
        if not line.strip():
            if not prev_blank:
                result.append(line)
            prev_blank = True
        else:
            result.append(line)
            prev_blank = False
    lines = result

    # --- Pass 4: Convert outermost affine_range to sequential_range+no_reorder for d=1 ---
    if target_depth == 1:
        # Find the FIRST multi-iteration affine_range inside the kernel body
        # and convert it to sequential_range with no_reorder directive
        converted = False
        for idx, line in enumerate(lines):
            if converted:
                break
            # Skip lines that already use sequential_range or no_reorder
            if 'no_reorder' in line or 'sequential_range' in line:
                converted = True  # Already has depth control
                break
            m = _re.match(
                r'^(\s*)for\s+(\w+)\s+in\s+nl\.affine_range\((.+)\)\s*:',
                line
            )
            if m:
                indent = m.group(1)
                var = m.group(2)
                args = m.group(3)
                lines[idx] = (f"{indent}for {var} in nl.sequential_range("
                              f"{args}, directives=[ncc.no_reorder()]):")
                converted = True

    return '\n'.join(lines)


class Emitter:
    """Schedule-driven NKI code emitter. Table-driven, zero op-type branching."""

    def __init__(self):
        self.lines: List[str] = []
        self.indent = 0
        self.var_map: Dict[int, str] = {}   # node_id → variable name
        self.hbm_bufs: Dict[int, str] = {}  # node_id → HBM buffer name
        self.intents: dict = {}
        self._emitted: Set[int] = set()
        self._outer_batch: Optional[List[str]] = None
        self._outer_batch_shape: Optional[Tuple[int, ...]] = None
        self._pre_batch_lines: List[str] = []
        self._pre_batch_insert: int = 0
        self._global_hoisted: Dict[int, Tuple[str, int]] = {}  # src_id → (arr_var, n_col)
        self._batch_counter: int = 0  # unique suffix for inner batch vars

    # =================================================================
    # LOW-LEVEL PRIMITIVE 0: Line emission
    # =================================================================

    def _line(self, text: str = ""):
        self.lines.append("    " * self.indent + text if text else "")

    def _in(self):
        self.indent += 1

    def _out(self):
        self.indent -= 1

    # =================================================================
    # LOW-LEVEL PRIMITIVE 1: Loop
    # =================================================================

    def _p_loop(self, var, start, end, step, seq=False, no_reorder=False):
        """Emit a tiled loop. Affine (parallel) or sequential.
        no_reorder=True adds ncc.no_reorder() directive for depth=1 (sequential execution)."""
        fn = "nl.sequential_range" if seq else "nl.affine_range"
        if no_reorder and seq:
            self._line(f"for {var} in {fn}({start}, {end}, {step}, directives=[ncc.no_reorder()]):")
        else:
            self._line(f"for {var} in {fn}({start}, {end}, {step}):")
        self._in()

    def _p_loop_n(self, var, count, seq=False, unroll=False, no_reorder=False):
        """Emit a counted loop (0 to count).
        unroll=True uses Python range() for trace-time unrolling.
        no_reorder=True adds ncc.no_reorder() directive for depth=1."""
        if unroll:
            fn = "range"
            self._line(f"for {var} in {fn}({count}):")
        elif no_reorder and seq:
            fn = "nl.sequential_range"
            self._line(f"for {var} in {fn}({count}, directives=[ncc.no_reorder()]):")
        else:
            fn = "nl.sequential_range" if seq else "nl.affine_range"
            self._line(f"for {var} in {fn}({count}):")
        self._in()

    def _p_loop_indirect(self, idx_var, max_iters, count_var=None):
        """Data-dependent loop: iterate up to max_iters, optionally bounded by runtime count."""
        bound = count_var if count_var else str(max_iters)
        self._line(f"for {idx_var} in nl.sequential_range({bound}):")
        self._in()

    # =================================================================
    # LOW-LEVEL PRIMITIVE 2: Load (DMA HBM → SBUF)
    # =================================================================

    def _p_load(self, var, buf, slices):
        """Emit DMA load. Partition dim of slice must be ≤ PMAX."""
        self._line(f"{var} = nl.load({buf}[{slices}])")

    # =================================================================
    # LOW-LEVEL PRIMITIVE 3: Store (DMA SBUF → HBM)
    # =================================================================

    def _p_store(self, buf, slices, val):
        """Emit DMA store."""
        self._line(f"nl.store({buf}[{slices}], value={val})")

    # =================================================================
    # LOW-LEVEL PRIMITIVE 4: Compute (expression from table)
    # =================================================================

    def _p_compute(self, var, template, inputs):
        """Emit compute expression: var = template.format(*inputs)."""
        self._line(f"{var} = {template.format(*inputs)}")

    # =================================================================
    # LOW-LEVEL PRIMITIVE 5: Allocate (on-chip buffer)
    # =================================================================

    def _p_alloc(self, var, shape, dtype, buf):
        """Emit zero-initialized on-chip buffer."""
        self._line(f"{var} = nl.zeros(({shape}), dtype={dtype}, buffer={buf})")

    def _p_ndarray(self, var, shape, dtype, buf):
        """Emit uninitialized on-chip buffer."""
        self._line(f"{var} = nl.ndarray(({shape}), dtype={dtype}, buffer={buf})")

    # =================================================================
    # LOW-LEVEL PRIMITIVE 6: Accumulate
    # =================================================================

    def _p_accum(self, acc, val, op="np.add", slice_assign=None):
        """Emit tensor-tensor accumulation on SBUF.

        If slice_assign is provided (e.g., "0:128, 0:1"), uses slice assignment
        syntax to avoid creating a new NKI scope binding.
        """
        if slice_assign:
            self._line(f"{acc}[{slice_assign}] = nisa.tensor_tensor(data1={acc}, data2={val}, op={op})")
        else:
            self._line(f"{acc} = nisa.tensor_tensor(data1={acc}, data2={val}, op={op})")

    # =================================================================
    # LOW-LEVEL PRIMITIVE 7: Cast/Copy
    # =================================================================

    def _p_cast(self, var, src, dtype):
        """Emit type conversion copy (e.g., PSUM → SBUF float16)."""
        self._line(f"{var} = nl.copy({src}, dtype={dtype})")

    # =================================================================
    # LOW-LEVEL PRIMITIVE 8: Tile Mask Application
    # =================================================================

    def _apply_tile_mask(self, scores_var, mask_type, tile_m, tile_n,
                         m_start_expr, n_start_expr, mask_params=None):
        """Apply mask expression from MASK_EXPRESSION table to a tile of scores.

        Supports single template (str) or multi-step masks (list of str).
        Returns the variable name holding the masked scores.
        """
        mask_params = mask_params or {}
        template = MASK_EXPRESSION.get(mask_type)
        if template is None:
            return scores_var

        # Normalize to list of templates
        templates = template if isinstance(template, list) else [template]

        current_var = scores_var
        for i, tmpl in enumerate(templates):
            fmt_args = {
                'tile_m': tile_m,
                'tile_n': tile_n,
                'm_start': m_start_expr,
                'n_start': n_start_expr,
                'scores': current_var,
                **mask_params,
            }
            expr = tmpl.format(**fmt_args)
            if i == len(templates) - 1:
                masked_var = f"{scores_var}_masked"
            else:
                masked_var = f"{scores_var}_m{i}"
            self._line(f"{masked_var} = {expr}")
            current_var = masked_var
        return current_var

    # =================================================================
    # LOW-LEVEL PRIMITIVE 9: DMA Transpose Load
    # =================================================================

    def _emit_dma_transpose_load(self, tiles_var, idx_var, rbuf, rbp,
                                  k_var, tk, n_var, bn):
        """Load RHS tile using dma_transpose for absorbed TRANSPOSE.

        The source tensor is (N, K) in HBM. dma_transpose loads a
        (N_sub, K_sub) tile and transposes to (K_sub, N_sub) in SBUF.
        When bn > PMAX, decomposes into PMAX-sized sub-tiles along N.
        """
        n_sub = min(bn, PMAX)
        if n_sub < bn:
            n_sub_count = bn // n_sub
            self._p_loop_n("i_n_sub", n_sub_count)
            self._line(f"n_off = {n_var} + i_n_sub * {n_sub}")
            self._line(f"{tiles_var}[{idx_var}, 0:{tk}, "
                       f"i_n_sub*{n_sub}:(i_n_sub+1)*{n_sub}] = "
                       f"nisa.dma_transpose({rbuf}["
                       f"{rbp}n_off:n_off+{n_sub}, {k_var}:{k_var}+{tk}])")
            self._out()  # i_n_sub
        else:
            self._line(f"{tiles_var}[{idx_var}] = nisa.dma_transpose({rbuf}["
                       f"{rbp}{n_var}:{n_var}+{bn}, {k_var}:{k_var}+{tk}])")

    # =================================================================
    # TOP-LEVEL ENTRY POINT
    # =================================================================

    def emit_kernel(self, groups: List[FusionGroup], graph: Graph,
                    intents: dict = None) -> str:
        """Generate a complete NKI kernel from fusion groups."""
        self.lines = []
        self.var_map = {}
        self.hbm_bufs = {}
        self.intents = intents or {}
        self._emitted = set()

        # Determine target_depth from the groups' schedules for post-processing
        self._target_depth = None
        for g in groups:
            if g.schedule and getattr(g.schedule, 'target_depth', None) is not None:
                self._target_depth = g.schedule.target_depth
                break

        # --- Imports ---
        self._line("import neuronxcc.nki as nki")
        self._line("import neuronxcc.nki.language as nl")
        self._line("import neuronxcc.nki.isa as nisa")
        self._line("import neuronxcc.nki.compiler as ncc")
        self._line("import numpy as np")
        self._line()
        self._line()

        # --- Function header ---
        params = ", ".join(n.name for n in graph.inputs)
        self._line("@nki.jit")
        self._line(f"def {graph.name}_kernel({params}):")
        self._in()
        self._line('"""Generated NKI kernel (STEP)."""')

        # --- Register inputs ---
        for n in graph.inputs:
            if len(n.shape) == 1:
                alias = f"{n.name}_2d"
                self._line(f"{alias} = {n.name}.reshape((1, {n.shape[0]}))")
                self._reg(n, alias)
            else:
                self._reg(n, n.name)

        # --- Register constants ---
        for n in graph.nodes:
            if n.op_type == OpType.CONSTANT:
                self.var_map[n.id] = repr(n.params.get('value', 0))

        # --- Allocate HBM output buffers ---
        for oi, out_node in enumerate(graph.outputs):
            name = f"out_{oi}" if len(graph.outputs) > 1 else "out"
            self._line(f"{name} = nl.ndarray([{self._shape(out_node.shape)}], "
                       f"dtype=nl.float16, buffer=nl.shared_hbm)")
            self._reg(out_node, name)

        # --- Determine which nodes need HBM buffers ---
        # A node needs HBM only if it crosses a group boundary (consumed by
        # a different group) or is a graph output. Nodes inside a group are
        # fused by the emitter and stay in SBUF. Nodes inside a streaming loop
        # (except prologue) are also skipped.
        topo = graph.topological_sort()
        group_node_ids = [set(n.id for n in g.nodes) for g in groups]
        node_to_group_idx = {}
        for gi, g_ids_set in enumerate(group_node_ids):
            for nid in g_ids_set:
                node_to_group_idx[nid] = gi

        # Nodes that cross group boundaries
        cross_group_ids = set()
        for out in graph.outputs:
            cross_group_ids.add(out.id)
        for gi, g in enumerate(groups):
            g_ids = group_node_ids[gi]
            for n in g.nodes:
                for inp in n.inputs:
                    if not inp.is_input() and inp.id not in g_ids:
                        cross_group_ids.add(inp.id)

        # Nodes inside a recurrence: all fused inside recurrence loop, no HBM
        recurrence_inner_ids = set()
        for gi, g in enumerate(groups):
            if getattr(g, 'recurrence_info', None) is not None:
                ext_io_ids = {n.id for n in g.external_outputs}
                for n in g.nodes:
                    if n.id not in ext_io_ids:
                        recurrence_inner_ids.add(n.id)

        # Nodes inside a streaming loop: fused inside streaming loop, no HBM
        streaming_inner_ids = set()
        streaming_group_ids = set()
        for gi, g in enumerate(groups):
            has_streaming = any(
                d.role == DimRole.STREAMING for d in g.dims.values()
            )
            if has_streaming:
                streaming_group_ids.add(gi)
                ext_io_ids = set()
                for n in g.external_inputs:
                    ext_io_ids.add(n.id)
                for n in g.external_outputs:
                    ext_io_ids.add(n.id)
                # Find prologue nodes that need HBM buffers
                g_ids = group_node_ids[gi]
                prologue_ids = set()
                matmuls = [n for n in g.nodes if n.op_type == OpType.MATMUL]
                if matmuls:
                    mm_first = matmuls[0]
                    stack = []
                    for inp in mm_first.inputs:
                        if inp.id in g_ids and not inp.is_input():
                            stack.append(inp.id)
                    while stack:
                        nid = stack.pop()
                        if nid in prologue_ids or nid not in g_ids:
                            continue
                        nd = None
                        for n in g.nodes:
                            if n.id == nid:
                                nd = n
                                break
                        if nd is None or nd.is_input():
                            continue
                        if nd.op_type in (OpType.CONSTANT, OpType.VIEW):
                            continue
                        prologue_ids.add(nid)
                        for inp in nd.inputs:
                            stack.append(inp.id)
                for n in g.nodes:
                    if n.id not in ext_io_ids and n.id not in prologue_ids:
                        streaming_inner_ids.add(n.id)

        # Final set: need HBM if cross-group, but not inside a streaming loop.
        # Nodes inside a group only skip HBM if the emitter uses fused emission.
        # Fused emission (reduction pre/post, spatial, contraction epilogue)
        # keeps intermediates in SBUF. Standalone emission (mixed structural+
        # compute, multi-matmul) requires HBM for every node.
        #
        # Pre-compute which groups use fused vs standalone emission:
        fused_inner_ids = set()
        for gi, g in enumerate(groups):
            if gi in streaming_group_ids:
                continue  # Already handled by streaming_inner_ids
            g_topo = [n for n in topo if n.id in group_node_ids[gi]
                      and not n.is_input()
                      and n.op_type not in (OpType.CONSTANT, OpType.VIEW)]
            if not g_topo:
                continue
            has_structural = any(n.op_type in STRUCTURAL_OPS and n.op_type != OpType.VIEW
                                 for n in g_topo)
            has_softmax = any(n.op_type == OpType.SOFTMAX for n in g_topo)
            has_compute = any(n.op_type in COMPUTE_TABLE for n in g_topo)
            num_matmuls = sum(1 for n in g_topo if n.op_type == OpType.MATMUL)
            acc_config = derive_accumulator(g.nodes)

            if has_softmax:
                pass  # Standalone emission — needs HBM
            elif has_structural and has_compute:
                # Check if structural fusion is applicable (has CONCAT along last axis)
                concat_nodes = [n for n in g_topo if n.op_type == OpType.CONCAT]
                if concat_nodes:
                    # SLICE/CONCAT/NEG/MUL intermediates fused inline;
                    # only external outputs and TRANSPOSE inputs need HBM
                    transpose_inputs = set()
                    for n in g_topo:
                        if n.op_type == OpType.TRANSPOSE:
                            for inp in n.inputs:
                                transpose_inputs.add(inp.id)
                    for n in g_topo:
                        if n.id not in cross_group_ids and n.id not in transpose_inputs:
                            fused_inner_ids.add(n.id)
            elif acc_config and acc_config['type'] == 'psum' and num_matmuls == 1:
                # Contraction emission: fused prologue/epilogue
                # Prologue: trace from matmul inputs backward through
                # non-cross-group COMPUTE_TABLE nodes. Stops at cross-group
                # nodes (they have HBM, emitted standalone as side nodes).
                # Epilogue: TRANSPOSE always standalone → needs HBM.
                # Epilogue nodes consumed by TRANSPOSE also need HBM.
                mm_node = next(n for n in g_topo if n.op_type == OpType.MATMUL)
                mm_idx = g_topo.index(mm_node)
                g_id_set = set(group_node_ids[gi])

                # Prologue: trace backward from matmul inputs,
                # stop at cross-group or non-fusible nodes.
                prologue_fused = set()
                stack = list(mm_node.inputs)
                while stack:
                    inp = stack.pop()
                    if inp.id not in g_id_set or inp.id in prologue_fused:
                        continue
                    if inp.is_input() or inp.op_type in (OpType.CONSTANT, OpType.VIEW):
                        continue
                    if inp.id in cross_group_ids:
                        continue  # Cross-group → needs HBM
                    if inp.op_type not in COMPUTE_TABLE:
                        continue
                    if inp.op_type == OpType.TRANSPOSE and inp.params.get('transpose_dims'):
                        continue  # Non-simple TRANSPOSE needs HBM
                    prologue_fused.add(inp.id)
                    stack.extend(inp.inputs)
                fused_inner_ids.update(prologue_fused)

                # Epilogue: collect TRANSPOSE consumer inputs (need HBM
                # so standalone TRANSPOSE can read from them).
                transpose_consumer_inputs = set()
                for n in g_topo[mm_idx + 1:]:
                    if n.op_type == OpType.TRANSPOSE:
                        for inp in n.inputs:
                            transpose_consumer_inputs.add(inp.id)

                # When M < PMAX, epilogue is emitted standalone (not fused),
                # so all post-matmul nodes need HBM buffers.
                M_mm = mm_node.shape[-2]
                if M_mm >= PMAX:
                    for n in g_topo[mm_idx + 1:]:
                        if (n.op_type in COMPUTE_TABLE
                                and n.op_type != OpType.TRANSPOSE
                                and n.id not in cross_group_ids
                                and n.id not in transpose_consumer_inputs):
                            fused_inner_ids.add(n.id)

                # Matmul itself: fuse if inside the group, has fused epilogue,
                # and not directly consumed by standalone TRANSPOSE.
                has_fused_epilogue = any(
                    n for n in g_topo[mm_idx + 1:]
                    if n.op_type in COMPUTE_TABLE and n.op_type != OpType.TRANSPOSE
                    and n.id not in cross_group_ids)
                if (mm_node.id not in cross_group_ids
                        and has_fused_epilogue
                        and mm_node.id not in transpose_consumer_inputs
                        and M_mm >= PMAX):
                    fused_inner_ids.add(mm_node.id)
            elif (acc_config and acc_config['type'] == 'psum' and num_matmuls >= 3
                  and getattr(g, '_tile_fused', False)):
                # Tile-fused: all nodes are fused (intermediate stays in SBUF)
                # EXCEPTION: TRANSPOSE nodes always get HBM (conservative)
                # Also: tile-fused requires M >= PMAX; if M < PMAX, emitter
                # falls back to standalone and all nodes need HBM.
                _tf_M = max(n.shape[-2] for n in g_topo
                            if n.op_type == OpType.MATMUL)
                if _tf_M >= PMAX:
                    for n in g_topo:
                        if (n.id not in cross_group_ids
                                and n.op_type != OpType.VIEW
                                and n.op_type != OpType.TRANSPOSE):
                            fused_inner_ids.add(n.id)
                # Otherwise: standalone fallback, all nodes get HBM buffers
            elif (acc_config and acc_config['type'] == 'psum' and num_matmuls > 1
                  and getattr(g, '_merged_matmul', False)):
                # Merged matmul: all nodes inside the group are fused
                # (both matmuls, shared prologue, both epilogues, merge ops)
                # EXCEPTION: TRANSPOSE nodes always get HBM — phased emission
                # may emit them standalone, and merged contraction uses
                # dma_transpose from the original buffer anyway.
                for n in g_topo:
                    if (n.id not in cross_group_ids
                            and n.op_type != OpType.VIEW
                            and n.op_type != OpType.TRANSPOSE):
                        fused_inner_ids.add(n.id)
            elif acc_config and acc_config['type'] == 'psum' and num_matmuls > 1:
                pass  # Multi-matmul standalone — needs HBM
            elif acc_config and acc_config['type'] == 'sbuf':
                # Reduction emission: pre/post nodes are fused
                from .nki_ops import ACCUMULATOR_SPEC
                red_node = next((n for n in g_topo
                                 if ACCUMULATOR_SPEC.get(n.op_type, {}).get('type') == 'sbuf'),
                                None)
                if red_node:
                    red_idx = g_topo.index(red_node)
                    # The reduction node itself stays in SBUF (fused inline)
                    if red_node.id not in cross_group_ids:
                        fused_inner_ids.add(red_node.id)
                    for n in g_topo[:red_idx]:
                        if n.op_type in COMPUTE_TABLE and n.id not in cross_group_ids:
                            fused_inner_ids.add(n.id)
                    # Collect inputs consumed by post-reduction TRANSPOSE
                    # (they need HBM so standalone TRANSPOSE can load them)
                    transpose_consumer_inputs = set()
                    for n in g_topo[red_idx + 1:]:
                        if n.op_type == OpType.TRANSPOSE:
                            for inp in n.inputs:
                                transpose_consumer_inputs.add(inp.id)
                    for n in g_topo[red_idx + 1:]:
                        if (n.op_type in COMPUTE_TABLE
                                and n.op_type != OpType.TRANSPOSE
                                and n.id not in cross_group_ids
                                and n.id not in transpose_consumer_inputs):
                            fused_inner_ids.add(n.id)
            else:
                # Spatial emission: all compute nodes fused in one loop
                for n in g_topo:
                    if n.op_type in COMPUTE_TABLE and n.id not in cross_group_ids:
                        fused_inner_ids.add(n.id)

        needs_hbm = set()
        for node in topo:
            if node.is_input():
                continue
            if node.op_type in (OpType.CONSTANT, OpType.VIEW):
                continue
            if len(node.shape) == 0:
                continue
            if node.id in streaming_inner_ids:
                continue
            if node.id in recurrence_inner_ids:
                continue  # Fused in recurrence loop — no HBM needed
            if node.id in fused_inner_ids:
                continue  # Fused in group emission — no HBM needed
            needs_hbm.add(node.id)

        # --- HBM buffer reuse: nodes with non-overlapping lifetimes and the
        # same (shape, dtype) share a physical HBM buffer, reducing the number
        # of nl.ndarray declarations ---

        # Compute group emission order for liveness analysis
        _n_grps = len(groups)
        _gdeps = [set() for _ in range(_n_grps)]
        for _gi in range(_n_grps):
            _g_ids = group_node_ids[_gi]
            for _n in groups[_gi].nodes:
                for _inp in _n.inputs:
                    if _inp.id not in _g_ids and _inp.id in node_to_group_idx:
                        _dg = node_to_group_idx[_inp.id]
                        if _dg != _gi:
                            _gdeps[_gi].add(_dg)
        _indeg = [len(d) for d in _gdeps]
        _tidx = {n.id: i for i, n in enumerate(topo)}
        _gmintopo = [min(_tidx.get(n.id, 0) for n in g.nodes)
                     for g in groups]
        from collections import deque as _deque
        _q = _deque(sorted([gi for gi in range(_n_grps)
                            if _indeg[gi] == 0],
                           key=lambda gi: _gmintopo[gi]))
        _gorder = []
        while _q:
            _gi = _q.popleft()
            _gorder.append(_gi)
            for _other in range(_n_grps):
                if _gi in _gdeps[_other]:
                    _indeg[_other] -= 1
                    if _indeg[_other] == 0:
                        _q.append(_other)
            _q = _deque(sorted(_q, key=lambda gi: _gmintopo[gi]))
        for _gi in range(_n_grps):
            if _gi not in set(_gorder):
                _gorder.append(_gi)

        # Assign emission time to each node (fine-grained within groups)
        _emit_time = {}
        _cur_t = 0
        for _gi in _gorder:
            _g_ids = group_node_ids[_gi]
            for n in topo:
                if n.id not in _g_ids:
                    continue
                if n.is_input() or n.op_type in (OpType.CONSTANT, OpType.VIEW):
                    continue
                _emit_time[n.id] = _cur_t
                _cur_t += 1

        # Build consumer map
        _consumers = {}
        for n in topo:
            for inp in n.inputs:
                if inp.id not in _consumers:
                    _consumers[inp.id] = []
                _consumers[inp.id].append(n.id)

        # Compute liveness intervals [birth, death]
        # For nodes consumed by fused chains (e.g., SLICE→NEG→CONCAT),
        # trace through to find the ultimate non-fused consumer so the source
        # stays alive through the entire fused group emission.
        # VIEW nodes are transparent aliases — trace through them too.
        _view_ids = {n.id for n in topo if n.op_type == OpType.VIEW}

        def _effective_death(nid):
            """Find max emit_time of all transitive consumers, including
            through fused chains and VIEW aliases."""
            d = _emit_time.get(nid, 0)
            visited = set()
            stack = list(_consumers.get(nid, []))
            while stack:
                cid = stack.pop()
                if cid in visited:
                    continue
                visited.add(cid)
                if cid in _emit_time:
                    d = max(d, _emit_time[cid])
                # Trace through fused nodes and VIEW aliases
                if cid in fused_inner_ids or cid in _view_ids:
                    stack.extend(_consumers.get(cid, []))
            return d

        _intervals = {}
        for nid in needs_hbm:
            birth = _emit_time.get(nid, 0)
            death = _effective_death(nid)
            _intervals[nid] = (birth, death)

        # Group by (shape, dtype), greedy interval coloring
        _nmap = {n.id: n for n in topo}
        _shape_groups = {}
        for nid, (birth, death) in _intervals.items():
            nd = _nmap.get(nid)
            if nd is None:
                continue
            key = (tuple(nd.shape), nd.dtype)
            if key not in _shape_groups:
                _shape_groups[key] = []
            _shape_groups[key].append((birth, death, nid))

        _phys_map = {}  # node_id -> physical buffer name
        _buf_ctr = 0
        # Track which nodes are graph outputs (cannot be reused)
        _output_ids = {o.id for o in graph.outputs}
        for key, items in _shape_groups.items():
            items.sort()  # Sort by birth time
            # Greedy interval coloring: reuse buffers whose lifetime has ended
            # Each slot: (death_time, buffer_name)
            slots = []
            for birth, death, nid in items:
                # Graph outputs cannot reuse or be reused (they're returned)
                if nid in _output_ids:
                    pname = f"hbm_{_buf_ctr}"
                    _buf_ctr += 1
                    _phys_map[nid] = pname
                    continue
                # Find an expired slot to reuse
                reused = False
                for si, (slot_death, slot_name) in enumerate(slots):
                    if slot_death < birth:
                        _phys_map[nid] = slot_name
                        slots[si] = (death, slot_name)
                        reused = True
                        break
                if not reused:
                    pname = f"hbm_{_buf_ctr}"
                    _buf_ctr += 1
                    _phys_map[nid] = pname
                    slots.append((death, pname))

        # --- Allocate HBM intermediate buffers ---
        _declared = set()
        _reshape_cache = {}  # (inp_buf, out_shape_tuple) -> view_buf name
        for node in topo:
            if node.is_input() or node.id in self.var_map:
                continue
            if node.op_type == OpType.VIEW:
                if node.inputs:
                    inp_node = node.inputs[0]
                    inp_id = inp_node.id
                    # Skip if input has no HBM buffer (inside a recurrence or streaming loop)
                    if (inp_id not in self.hbm_bufs
                            and inp_id not in self.var_map
                            and not inp_node.is_input()):
                        continue
                    inp_buf = self._buf(inp_node)
                    inp_shape = inp_node.shape
                    out_shape = node.shape
                    if len(inp_shape) != len(out_shape):
                        # Different ndim: create a reshaped alias so
                        # downstream loads/stores use correct indexing.
                        # Deduplicate: reuse alias if same input+shape already reshaped.
                        cache_key = (inp_buf, tuple(out_shape))
                        if cache_key in _reshape_cache:
                            view_buf = _reshape_cache[cache_key]
                        else:
                            view_buf = f"{inp_buf}_v{node.id}"
                            shape_str = ", ".join(str(d) for d in out_shape)
                            self._line(
                                f"{view_buf} = {inp_buf}.reshape("
                                f"({shape_str}))")
                            _reshape_cache[cache_key] = view_buf
                        self.var_map[node.id] = view_buf
                        self.hbm_bufs[node.id] = view_buf
                    else:
                        self.var_map[node.id] = inp_buf
                        self.hbm_bufs[node.id] = inp_buf
                continue
            if node.op_type == OpType.CONSTANT or len(node.shape) == 0:
                continue
            if node.id not in needs_hbm:
                continue  # inside a group or streaming loop: no HBM
            buf = _phys_map.get(node.id, f"buf_{node.id}")
            if buf not in _declared:
                dt = "nl.float32" if node.dtype == "float32" else "nl.float16"
                self._line(f"{buf} = nl.ndarray([{self._shape(node.shape)}], "
                           f"dtype={dt}, buffer=nl.shared_hbm)")
                _declared.add(buf)
            self._reg(node, buf)

        # Mark position for late HBM buffer declarations (e.g., prologue
        # nodes that need HBM in small-M contraction paths).
        self._hbm_insert_pos = len(self.lines)

        # --- Softmax stats allocation (skip for streaming groups) ---
        self._softmax_stats(topo, streaming_inner_ids)
        self._line()

        # --- Emit groups in topological order ---
        # Reuse group_node_ids and node_to_group_idx from earlier analysis.
        node_to_group = node_to_group_idx

        # For each group, find which other groups it depends on
        n_groups = len(groups)
        group_deps = [set() for _ in range(n_groups)]
        for gi, g in enumerate(groups):
            g_ids = group_node_ids[gi]
            for n in g.nodes:
                for inp in n.inputs:
                    if inp.id not in g_ids and inp.id in node_to_group:
                        dep_gi = node_to_group[inp.id]
                        if dep_gi != gi:
                            group_deps[gi].add(dep_gi)

        # Kahn's algorithm for topological sort
        in_degree = [0] * n_groups
        for gi in range(n_groups):
            for dep in group_deps[gi]:
                in_degree[gi] += 1  # gi depends on dep

        # Use original topo order as tie-breaker
        topo_idx = {n.id: i for i, n in enumerate(topo)}
        group_min_topo = [min(topo_idx.get(n.id, 0) for n in g.nodes) for g in groups]

        from collections import deque
        queue = deque()
        for gi in range(n_groups):
            if in_degree[gi] == 0:
                queue.append(gi)
        # Sort initial queue by min topo index
        queue = deque(sorted(queue, key=lambda gi: group_min_topo[gi]))

        sorted_indices = []
        while queue:
            gi = queue.popleft()
            sorted_indices.append(gi)
            # Find groups that depend on gi
            for other in range(n_groups):
                if gi in group_deps[other]:
                    in_degree[other] -= 1
                    if in_degree[other] == 0:
                        queue.append(other)
            # Re-sort queue by min topo for deterministic ordering
            queue = deque(sorted(queue, key=lambda gi: group_min_topo[gi]))

        # Detect cyclic groups: emit all their nodes interleaved in global topo order
        cyclic_groups = set()
        if len(sorted_indices) < n_groups:
            in_sorted = set(sorted_indices)
            for gi in range(n_groups):
                if gi not in in_sorted:
                    cyclic_groups.add(gi)

        # Batch loop hoisting: if all non-cyclic groups share the same
        # batch shape, emit one outer batch loop wrapping all groups.
        # This allows NCC to pipeline DMA/compute across groups.
        def _group_batch_shape(g):
            for n in g.external_outputs:
                if len(n.shape) > 2:
                    return tuple(n.shape[:-2])
            for n in g.nodes:
                if len(n.shape) > 2 and not n.is_input():
                    return tuple(n.shape[:-2])
            return ()

        batch_shapes = set()
        has_batch_invariant_rhs = False
        for gi in sorted_indices:
            bs = _group_batch_shape(groups[gi])
            if bs:
                batch_shapes.add(bs)
            # Check if any group has MATMUL with batch-invariant RHS (2D weights).
            # Such groups benefit from N-outside-batch hoisting, which conflicts
            # with the shared outer batch loop.
            if any(d > 1 for d in bs) if bs else False:
                for n in groups[gi].nodes:
                    if n.op_type == OpType.MATMUL and len(n.inputs) >= 2:
                        rhs = n.inputs[1]
                        if len(rhs.shape) <= 2:
                            has_batch_invariant_rhs = True

        common_batch = None
        if len(batch_shapes) == 1:
            common_batch = batch_shapes.pop()

        if (common_batch and len(common_batch) > 0
                and len(sorted_indices) > 1 and not has_batch_invariant_rhs):
            self._outer_batch_shape = common_batch
            self._outer_batch = []
            self._pre_batch_lines = []
            self._pre_batch_insert = len(self.lines)
            for bi, bs in enumerate(common_batch):
                var = f"b{bi}"
                self._p_loop_n(var, bs)
                self._outer_batch.append(var)

        # Emit non-cyclic groups first in sorted order
        for gi in sorted_indices:
            self._emit_group(groups[gi], graph)

        if self._outer_batch is not None:
            for _ in self._outer_batch:
                self._out()
            # Splice batch-invariant pre-loads before the outer batch loop
            if self._pre_batch_lines:
                for i, line in enumerate(self._pre_batch_lines):
                    self.lines.insert(self._pre_batch_insert + i, line)
            self._outer_batch = None
            self._outer_batch_shape = None
            self._pre_batch_lines = []
            self._global_hoisted = {}

        # Emit all cyclic group nodes in global topo order (standalone)
        if cyclic_groups:
            cyclic_node_ids = set()
            cyclic_node_group = {}
            for gi in cyclic_groups:
                for n in groups[gi].nodes:
                    cyclic_node_ids.add(n.id)
                    cyclic_node_group[n.id] = gi
            for n in topo:
                if n.id not in cyclic_node_ids:
                    continue
                if n.is_input() or n.op_type in (OpType.CONSTANT, OpType.VIEW):
                    continue
                gi = cyclic_node_group[n.id]
                if n.op_type == OpType.SOFTMAX:
                    self._emit_softmax(n)
                elif n.op_type in STRUCTURAL_OPS and n.op_type != OpType.VIEW:
                    self._emit_structural(n)
                else:
                    self._emit_node_standalone(n, groups[gi])

        # --- Return ---
        self._line()
        if len(graph.outputs) > 1:
            outs = ", ".join(f"out_{i}" for i in range(len(graph.outputs)))
            self._line(f"return {outs}")
        else:
            self._line("return out")
        self._out()
        self._line()

        code = "\n".join(self.lines)
        return _postprocess_nki(code, target_depth=self._target_depth)

    # =================================================================
    # PHASE-SPLITTING EMISSION (barrier-aware)
    # =================================================================

    def _emit_group_phased(self, group: FusionGroup, graph: Graph):
        """Emit a fusion group with phase splits at barrier positions.

        When schedule.structural_config.barrier_positions is non-empty,
        the group's nodes are split into phases. Each phase is emitted
        as a separate tile loop nest with HBM intermediates between phases.

        This trades HBM traffic for reduced SBUF pressure (fewer tiles
        in-flight simultaneously), enabling higher overlapping depth
        within each phase.

        Generic: works for any group type (contraction, reduction, spatial).
        No op-type branching.
        """
        schedule = group.schedule
        if schedule is None:
            return
        sc = schedule.structural_config
        if sc is None or sc.is_fully_fused:
            return

        # Get phase boundaries from structural config
        phase_ranges = sc.phase_stages()  # [(start_stage, end_stage), ...]
        stage_node_map = sc.stage_node_map

        # Build node_id → Node lookup for this group
        group_node_map = {n.id: n for n in group.nodes}

        # Partition group nodes into phases using stage_node_map.
        # A node belongs to a phase if its corresponding stage falls
        # within that phase's [start, end) range.
        node_ids_set = {n.id for n in group.nodes}
        topo = graph.topological_sort()
        group_topo = [n for n in topo
                      if n.id in node_ids_set
                      and not n.is_input()
                      and n.op_type not in (OpType.CONSTANT, OpType.VIEW)]

        # Build node_id → stage_id reverse mapping
        node_to_stage = {}
        for stage_id, node_id in stage_node_map.items():
            if node_id is not None:
                node_to_stage[node_id] = stage_id

        # Partition nodes into phases
        phase_nodes = [[] for _ in phase_ranges]
        unassigned = []
        for node in group_topo:
            stage_id = node_to_stage.get(node.id)
            if stage_id is None:
                # Node not mapped to a stage (structural ops, etc.)
                # Assign to the phase of its first consumer that IS mapped
                unassigned.append(node)
                continue
            for pi, (ps, pe) in enumerate(phase_ranges):
                if ps <= stage_id < pe:
                    phase_nodes[pi].append(node)
                    break

        # Assign unassigned nodes: put them in the earliest phase where
        # any of their consumers live, or the first phase if no consumers found
        node_phase = {}
        for pi, nodes_in_phase in enumerate(phase_nodes):
            for n in nodes_in_phase:
                node_phase[n.id] = pi

        for node in unassigned:
            # Find consumers in the group
            best_phase = 0
            for other_node in group_topo:
                for inp in other_node.inputs:
                    if inp.id == node.id and other_node.id in node_phase:
                        best_phase = min(best_phase, node_phase[other_node.id]) if best_phase > 0 else node_phase[other_node.id]
            phase_nodes[best_phase].append(node)
            node_phase[node.id] = best_phase

        # Re-sort each phase's nodes in topological order
        topo_order = {n.id: i for i, n in enumerate(group_topo)}
        for pi in range(len(phase_nodes)):
            phase_nodes[pi].sort(key=lambda n: topo_order.get(n.id, 0))

        # Identify live-out tensors at each phase boundary:
        # produced in phase i, consumed in phase j > i
        phase_live_outs = []  # list of sets of node_ids
        for pi in range(len(phase_nodes)):
            live_out = set()
            phase_ids = {n.id for n in phase_nodes[pi]}
            later_ids = set()
            for pj in range(pi + 1, len(phase_nodes)):
                for n in phase_nodes[pj]:
                    later_ids.add(n.id)

            for pj in range(pi + 1, len(phase_nodes)):
                for n in phase_nodes[pj]:
                    for inp in n.inputs:
                        if inp.id in phase_ids or inp.id in node_phase and node_phase.get(inp.id) == pi:
                            live_out.add(inp.id)
                        # Also check if a node in this phase produces
                        # output consumed later
                    for inp in n.inputs:
                        if inp.id in phase_ids:
                            live_out.add(inp.id)
            phase_live_outs.append(live_out)

        ext_output_ids = {n.id for n in group.external_outputs}

        # Emit a header comment describing the phase structure
        n_phases = len(phase_nodes)
        _phased_start = len(self.lines)  # Mark for potential rollback
        self._line(f"# --- Phased emission: {n_phases} phases, "
                   f"barriers at stages {sc.barrier_positions} ---")

        # Allocate HBM intermediate buffers for live-out tensors between phases
        inter_hbm = {}  # node_id → hbm_buffer_name
        for pi in range(n_phases - 1):
            for nid in phase_live_outs[pi]:
                if nid in inter_hbm:
                    continue
                node = group_node_map.get(nid)
                if node is None:
                    # Try finding from inputs
                    for n in group.nodes:
                        for inp in n.inputs:
                            if inp.id == nid:
                                node = inp
                                break
                        if node:
                            break
                if node is None or not node.shape:
                    continue
                # Skip if already has an HBM buffer (external input/output)
                if nid in self.hbm_bufs:
                    inter_hbm[nid] = self.hbm_bufs[nid]
                    continue
                buf_name = f"phase_buf_{nid}"
                dt = node.dtype or 'float16'
                nki_dt = f"nl.{dt}" if not dt.startswith('nl.') else dt
                self._line(f"{buf_name} = nl.ndarray("
                           f"[{self._shape(node.shape)}], "
                           f"dtype={nki_dt}, buffer=nl.shared_hbm)")
                self.hbm_bufs[nid] = buf_name
                inter_hbm[nid] = buf_name

        # Emit each phase as a mini-group
        for pi, nodes_in_phase in enumerate(phase_nodes):
            if not nodes_in_phase:
                continue

            self._line()
            self._line(f"# --- Phase {pi}/{n_phases} ---")

            # Determine the "mini-group" for this phase:
            # external_inputs = group's external inputs UNION live-ins from previous phases
            # external_outputs = live-outs to later phases UNION group's external outputs in this phase

            phase_ext_output_ids = set()
            # Nodes that are live-out to later phases need HBM stores
            for nid in phase_live_outs[pi]:
                phase_ext_output_ids.add(nid)
            # Also include actual graph external outputs in this phase
            for n in nodes_in_phase:
                if n.id in ext_output_ids:
                    phase_ext_output_ids.add(n.id)

            # Emit this phase using the standard _emit_group dispatch.
            # A sub-group view with just these nodes is emitted by the
            # scheduled emitter or the pattern emitters.
            # The key: phase nodes have their inputs either from:
            #   1. Group external inputs (already in HBM)
            #   2. Inter-phase HBM buffers (allocated above)
            # So the existing load logic works unchanged.

            # For the last phase, include group external outputs
            is_last = (pi == n_phases - 1)

            # Use the scheduled emitter for each phase
            sched_topo = [n for n in nodes_in_phase
                          if n.op_type not in (OpType.VIEW,)]

            if not sched_topo:
                continue

            if USE_SCHEDULED:
                from .scheduled import emit_scheduled_group as _emit_sched
                success = _emit_sched(
                    self, group, graph, schedule,
                    sched_topo, phase_ext_output_ids,
                    explorer_active=self.intents.get('use_explorer', False))
                if success:
                    continue

            # Scheduled emitter can't handle this phase. If the phase has
            # a MATMUL or other complex node, phased emission can't split it
            # correctly (epilogue nodes would reference undefined HBM buffers).
            # Abandon phased emission: clear everything emitted so far and
            # fall back to the non-phased _emit_group path.
            has_matmul_in_phase = any(n.op_type == OpType.MATMUL for n in sched_topo)
            if has_matmul_in_phase:
                # Rollback phased output, re-emit without phased splitting.
                self.lines = self.lines[:_phased_start]
                schedule.structural_config = None
                self._emit_group(group, graph)
                return

            # Fallback: emit each node standalone with stores for live-outs
            for node in sched_topo:
                if node.op_type in STRUCTURAL_OPS and node.op_type != OpType.VIEW:
                    self._emit_structural(node)
                elif node.op_type == OpType.SOFTMAX:
                    self._emit_softmax(node)
                elif node.op_type in COMPUTE_TABLE:
                    self._emit_node_standalone(node, group)
                    # If this node is a live-out, store to inter-phase HBM
                    if node.id in phase_live_outs[pi] and node.id in inter_hbm:
                        if node.id in self.var_map:
                            var = self.var_map[node.id]
                            buf = inter_hbm[node.id]
                            self._p_store(buf, f"0:{node.shape[-2]}, 0:{node.shape[-1]}" if len(node.shape) >= 2 else "0:1, 0:1", var)

    # =================================================================
    # SCHEDULE-DRIVEN GROUP EMITTER
    # =================================================================

    def _emit_group(self, group: FusionGroup, graph: Graph):
        """Emit a fusion group. Dispatch by accumulator pattern (table-driven).

        recurrence  → STACK-anchored carry loop (Mamba SSM)
        streaming   → STREAMING dim groups with online reduction
        softmax     → compound multi-pass (un-decomposed graphs)
        structural  → data movement (separate handler)
        psum acc    → contraction format (matmul with prologue/epilogue fusion)
        sbuf acc    → reduction format (with pre/post fusion)
        no acc      → spatial format (elementwise fusion)
        """
        # Recurrence: STACK-anchored carry loop
        if getattr(group, 'recurrence_info', None) is not None:
            self._emit_group_recurrence(group, graph)
            return

        schedule = group.schedule
        if schedule is None:
            return

        # --- Phase-splitting gate ---
        # When structural_config has non-empty barrier_positions, emit the
        # group as multiple phases with HBM intermediates between them.
        # Skip phased emission for merged/tile-fused multi-matmul groups:
        # those have specialized emitters that handle all nodes inline.
        _is_multi_mm_fused = (getattr(group, '_merged_matmul', False)
                              or getattr(group, '_tile_fused', False))
        sc = schedule.structural_config
        if (sc is not None
                and not sc.is_fully_fused
                and sc.stage_node_map
                and not _is_multi_mm_fused):
            self._emit_group_phased(group, graph)
            return

        # --- Scheduled emitter gate ---
        # When USE_SCHEDULED is True, try the generic schedule-driven emitter
        # first. Falls back to the pattern emitters on failure.
        if USE_SCHEDULED:
            group_ids = {n.id for n in group.nodes}
            sched_topo = [n for n in graph.topological_sort()
                          if n.id in group_ids
                          and not n.is_input()
                          and n.op_type not in (OpType.CONSTANT, OpType.VIEW)]
            ext_output_ids = {n.id for n in group.external_outputs}
            if emit_scheduled_group(self, group, graph, schedule,
                                    sched_topo, ext_output_ids,
                                    explorer_active=self.intents.get('use_explorer', False)):
                return

        group_ids = {n.id for n in group.nodes}
        group_topo = [n for n in graph.topological_sort()
                      if n.id in group_ids
                      and not n.is_input()
                      and n.op_type not in (OpType.CONSTANT, OpType.VIEW)]

        if not group_topo:
            return

        # Groups with STREAMING dimensions: use streaming emission (online reduction)
        has_streaming = any(d.role == DimRole.STREAMING for d in group.dims.values())
        if has_streaming:
            ext_output_ids = {n.id for n in group.external_outputs}
            # Indirect K streaming: schedule-indexed K from dispatch
            if (group.dispatch_info is not None
                    and group.dispatch_info.get('dispatch_mode') == 'gather'):
                self._emit_group_streaming_indirect(
                    group, graph, schedule, group_topo, ext_output_ids)
                return
            self._emit_group_streaming(group, graph, schedule, group_topo, ext_output_ids)
            return

        # Groups with softmax (un-decomposed graphs):
        # emit all nodes standalone
        if any(n.op_type == OpType.SOFTMAX for n in group_topo):
            for n in group_topo:
                if n.op_type == OpType.SOFTMAX:
                    self._emit_softmax(n)
                else:
                    self._emit_node_standalone(n, group)
            return

        # Pure structural groups: data movement, not compute
        has_structural = any(n.op_type in STRUCTURAL_OPS and n.op_type != OpType.VIEW
                             for n in group_topo)
        has_compute = any(n.op_type in COMPUTE_TABLE for n in group_topo)
        if has_structural and not has_compute:
            for n in group_topo:
                if n.op_type in STRUCTURAL_OPS and n.op_type != OpType.VIEW:
                    self._emit_structural(n)
            return
        if has_structural and has_compute:
            # Check if structural fusion is applicable (has CONCAT)
            concat_nodes = [n for n in group_topo if n.op_type == OpType.CONCAT]
            if concat_nodes:
                ext_output_ids = {n.id for n in group.external_outputs}
                self._emit_group_structural_fused(group, graph, group_topo, ext_output_ids)
            else:
                # No CONCAT: structural ops get their handler, compute ops standalone
                for n in group_topo:
                    if n.op_type in STRUCTURAL_OPS and n.op_type != OpType.VIEW:
                        self._emit_structural(n)
                    elif n.op_type == OpType.SOFTMAX:
                        self._emit_softmax(n)
                    else:
                        self._emit_node_standalone(n, group)
            return

        # Derive accumulator pattern from table
        acc_config = derive_accumulator(group.nodes)
        ext_output_ids = {n.id for n in group.external_outputs}

        # Use group fusion for simple contraction groups (single matmul
        # with optional prologue/epilogue). Multi-matmul or complex
        # groups fall back to standalone emission for correctness.
        num_matmuls = sum(1 for n in group_topo if n.op_type == OpType.MATMUL)

        # Indirect K-loop: block-sparse contraction with schedule-indexed K
        has_indirect_k = (group.dispatch_info is not None
                          and group.dispatch_info.get('dispatch_mode') == 'gather'
                          and acc_config and acc_config['type'] == 'psum'
                          and num_matmuls == 1)
        if has_indirect_k:
            self._emit_group_contraction_indirect(group, graph, schedule,
                                                   group_topo, ext_output_ids)
            return

        if (acc_config and acc_config['type'] == 'psum' and num_matmuls >= 3
                and getattr(group, '_tile_fused', False)):
            self._emit_group_tile_fused(group, graph, schedule,
                                        group_topo, ext_output_ids)
        elif acc_config and acc_config['type'] == 'psum' and num_matmuls == 1:
            self._emit_group_contraction(group, graph, schedule, group_topo, ext_output_ids)
        elif (acc_config and acc_config['type'] == 'psum' and num_matmuls >= 2
              and getattr(group, '_merged_matmul', False)):
            self._emit_group_merged_contraction(group, graph, schedule,
                                                 group_topo, ext_output_ids)
        elif acc_config and acc_config['type'] == 'psum' and num_matmuls > 1:
            # Multi-matmul: standalone per-node emission
            for n in group_topo:
                self._emit_node_standalone(n, group)
        elif acc_config and acc_config['type'] == 'sbuf':
            self._emit_group_reduction(group, graph, schedule, group_topo, ext_output_ids)
        else:
            self._emit_group_spatial(group, graph, schedule, group_topo, ext_output_ids)

    # =================================================================
    # PROLOGUE CHAIN ANALYSIS
    # =================================================================

    def _find_prologue_chain(self, target_node: Node, group: FusionGroup,
                             stop_ids: set = None):
        """Find the compute chain from external inputs to target_node within group.

        Args:
            stop_ids: set of node IDs to treat as external (e.g., nodes with
                      HBM buffers that should be loaded directly, not computed
                      inline in the prologue chain).

        Returns (chain, externals):
          chain:     list of compute nodes in topo order (dependencies first)
          externals: list of external input nodes (outside the group)
        """
        group_ids = {n.id for n in group.nodes}
        chain = []
        externals = []
        visited = set()

        def visit(node):
            if node.id in visited:
                return
            visited.add(node.id)

            if node.id not in group_ids or node.is_input() or node.op_type == OpType.CONSTANT:
                if node not in externals:
                    externals.append(node)
                return

            # Stop at HBM-buffered nodes: treat as external
            if stop_ids and node.id in stop_ids:
                if node not in externals:
                    externals.append(node)
                return

            if node.op_type == OpType.VIEW:
                # If this VIEW has an HBM buffer (reshape alias), treat it
                # as external so callers use the reshaped buffer name.
                if node.id in (self.hbm_bufs or {}):
                    if node not in externals:
                        externals.append(node)
                    return
                if node.inputs:
                    visit(node.inputs[0])
                return

            for inp in node.inputs:
                visit(inp)

            if node.op_type in COMPUTE_TABLE:
                chain.append(node)

        visit(target_node)
        return chain, externals

    # =================================================================
    # INDIRECT CONTRACTION (block-sparse matmul with schedule-indexed K)
    # =================================================================

    def _emit_group_contraction_indirect(self, group, graph, schedule,
                                          group_topo, ext_output_ids):
        """Block-sparse contraction: K-loop indexed by runtime schedule.

        Pattern: Y = X @ W where only K_SPARSE of K_TOTAL K-blocks are non-zero.
        Schedule tensor provides which K-block indices to process.

        1. Reshape W to 3D: (K_TOTAL_BLOCKS, PMAX, N)
        2. Transpose X to HBM, reshape to 3D: (K_TOTAL_BLOCKS, PMAX, M)
        3. Sequential K-loop over schedule indices
        4. Load X/W at indirect K-block, accumulate matmul results
        """
        dispatch_info = group.dispatch_info
        schedule_name = dispatch_info['tile_map']
        k_sparse = dispatch_info.get('max_iterations')

        mm = next((n for n in group_topo if n.op_type == OpType.MATMUL), None)
        if mm is None:
            return

        left, right = mm.inputs[0], mm.inputs[1]
        M_total = mm.shape[-2]
        K_total = left.shape[-1]
        N_total = mm.shape[-1]

        num_k_blocks = K_total // PMAX
        num_m_blocks = max(1, M_total // PMAX)
        block_n = min(TILE_N, N_total)
        num_n_blocks = max(1, N_total // block_n)

        # Resolve input buffer names from var_map
        lbuf = self.var_map.get(left.id, left.name)
        rbuf = self.var_map.get(right.id, right.name)

        # Find schedule input node by name
        sched_buf = schedule_name
        for ext in group.external_inputs:
            if ext.name == schedule_name:
                sched_buf = self.var_map.get(ext.id, schedule_name)
                break

        # Find output buffer
        out_buf = self.hbm_bufs.get(mm.id, "out")
        for n in group.external_outputs:
            if n.id in ext_output_ids and n.id in self.hbm_bufs:
                out_buf = self.hbm_bufs[n.id]
                break

        self._line(f"# === Block-Sparse GEMM: ({M_total},{K_total}) @ ({K_total},{N_total}) -> ({M_total},{N_total}) ===")
        self._line(f"# K-blocks: {k_sparse} of {num_k_blocks}")

        # Reshape W to 3D for indirect K access
        self._line(f"{rbuf}_3d = {rbuf}.reshape(({num_k_blocks}, {PMAX}, {N_total}))")

        # Transpose X to HBM and reshape to 3D
        x_t_hbm = f"{lbuf}_T_hbm"
        self._line(f"{x_t_hbm} = nl.ndarray(({K_total}, {M_total}), "
                   f"dtype={lbuf}.dtype, buffer=nl.shared_hbm)")
        self._p_loop_n("b_m_pre", num_m_blocks)
        self._line(f"m_pre = b_m_pre * {PMAX}")
        self._p_loop_n("b_k_pre", num_k_blocks)
        self._line(f"k_pre = b_k_pre * {PMAX}")
        self._line(f"x_tile = nl.load({lbuf}[m_pre:m_pre + {PMAX}, k_pre:k_pre + {PMAX}])")
        self._line(f"x_tile_t = nisa.nc_transpose(x_tile)")
        self._line(f"nl.store({x_t_hbm}[k_pre:k_pre + {PMAX}, m_pre:m_pre + {PMAX}], value=x_tile_t)")
        self._out()  # b_k_pre
        self._out()  # b_m_pre
        x_t_3d = f"{lbuf}_T_3d"
        self._line(f"{x_t_3d} = {x_t_hbm}.reshape(({num_k_blocks}, {PMAX}, {M_total}))")
        self._line()

        # Step 3: Allocate accumulators for all (M, N) output tiles
        total_acc = num_m_blocks * num_n_blocks
        self._line(f"acc = nl.zeros(({total_acc}, nl.par_dim({PMAX}), {block_n}), "
                   f"dtype=nl.float32, buffer=nl.sbuf)")
        self._line()

        # Step 4: K-batch size — process multiple K-blocks per outer iteration
        # Must evenly divide k_sparse to avoid out-of-bounds schedule access
        k_batch = 1
        for candidate in [3, 2]:
            if k_sparse >= candidate and k_sparse % candidate == 0:
                k_batch = candidate
                break
        n_k_outer = k_sparse // k_batch

        self._line(f"# Block-sparse K-loop (batched x{k_batch}): "
                   f"{n_k_outer} sequential iters")
        self._p_loop_indirect("s_k_outer", n_k_outer)
        self._line(f"s_k_base = s_k_outer * {k_batch}")
        self._line()

        for sub in range(k_batch):
            self._line(f"# --- K-batch sub-block {sub} ---")
            # Load K-block index from schedule
            self._line(f"k_idx_tile_{sub} = nl.load({sched_buf}[0, "
                       f"s_k_base + {sub}:s_k_base + {sub + 1}], dtype=np.int32)")
            self._line(f"k_idx_{sub} = k_idx_tile_{sub}[0, 0]")

            # Load X.T and W at this K-block
            self._line(f"lhs_km_s{sub} = nl.load({x_t_3d}[k_idx_{sub}])")
            # Extract M-sub-tiles from lhs
            for im in range(num_m_blocks):
                m_start = im * PMAX
                m_end = m_start + PMAX
                self._line(f"lhs_tile_{im}_s{sub} = lhs_km_s{sub}[:, {m_start}:{m_end}]")

            self._line(f"rhs_full_s{sub} = nl.load({rbuf}_3d[k_idx_{sub}])")

            # Matmul for each (M-tile, N-tile) combination
            for bn in range(num_n_blocks):
                n_start = bn * block_n
                n_end = n_start + block_n
                rhs_var = f"rhs_tile_{bn}_s{sub}"
                self._line(f"{rhs_var} = rhs_full_s{sub}[:, {n_start}:{n_end}]")
                for im in range(num_m_blocks):
                    acc_idx = im * num_n_blocks + bn
                    psum_var = f"psum_{bn}_{im}_s{sub}"
                    self._line(f"{psum_var} = nisa.nc_matmul(lhs_tile_{im}_s{sub}, {rhs_var})")
                    self._line(f"acc[{acc_idx}] = nisa.tensor_tensor("
                               f"data1=acc[{acc_idx}], data2={psum_var}, op=np.add)")
            self._line()

        self._out()  # s_k_outer
        self._line()

        # Step 5: Store accumulated results
        for im in range(num_m_blocks):
            for bn in range(num_n_blocks):
                acc_idx = im * num_n_blocks + bn
                m_start = im * PMAX
                n_start = bn * block_n
                self._line(f"nl.store({out_buf}[{m_start}:{m_start + PMAX}, "
                           f"{n_start}:{n_start + block_n}], value=acc[{acc_idx}])")
        self._line()

    # =================================================================
    # CONTRACTION GROUP (matmul with prologue/epilogue fusion)
    # =================================================================

    def _emit_group_contraction(self, group, graph, schedule, group_topo,
                                ext_output_ids):
        """Contraction pattern: N→K→M blocked + PSUM accumulation.

        Prologue:  Compute ops BEFORE matmul are fused into the load phase.
        Epilogue:  Compute ops AFTER matmul are fused into the drain phase.
        Fused intermediates stay in SBUF — zero HBM round-trips.
        """
        # Find the matmul node and split into prologue/epilogue
        mm = next((n for n in group_topo if n.op_type == OpType.MATMUL), None)
        if mm is None:
            return
        mm_idx = group_topo.index(mm)

        left, right = mm.inputs[0], mm.inputs[1]
        M, K, N = mm.shape[-2], left.shape[-1], mm.shape[-1]

        # Filter epilogue: only include nodes that can be fused into the
        # drain phase. Exclude TRANSPOSE (changes tile layout, nc_transpose
        # limit 128) and nodes with external inputs exceeding PMAX.
        epilogue_candidates = [n for n in group_topo[mm_idx + 1:]
                               if n.op_type in COMPUTE_TABLE]
        epilogue_nodes = []
        epilogue_standalone = []
        fused_epilogue_ids = {mm.id}  # IDs whose output is in SBUF during drain
        for en in epilogue_candidates:
            # TRANSPOSE changes tile dimensions — emit standalone
            if en.op_type == OpType.TRANSPOSE:
                epilogue_standalone.append(en)
                continue
            compatible = True
            for inp in en.inputs:
                if inp.id in fused_epilogue_ids:
                    continue  # Already in SBUF, no load needed
                if inp.op_type == OpType.CONSTANT:
                    continue
                s = inp.shape
                if len(s) >= 2:
                    r = s[-2]
                    if r != M and r != 1 and r > PMAX:
                        compatible = False
                        break
            if compatible:
                epilogue_nodes.append(en)
                fused_epilogue_ids.add(en.id)
            else:
                epilogue_standalone.append(en)

        # --- Bias-init optimization: matmul + broadcast_add(bias) ---
        # If the first epilogue node is ADD and one operand is a broadcast-
        # compatible external (1D bias or row=1), fold it into acc init.
        # acc = bias instead of acc = zeros, skip the ADD in drain.
        acc_bias_node = None  # The external bias node to init acc with
        if (epilogue_nodes
                and epilogue_nodes[0].op_type == OpType.ADD
                and len(epilogue_nodes[0].inputs) == 2):
            add_node = epilogue_nodes[0]
            # One input must be the matmul output, other is external bias
            for inp in add_node.inputs:
                if inp.id == mm.id:
                    continue  # This is the matmul output
                s = inp.shape
                # Check: 1D tensor or 2D with row=1 (broadcast-compatible)
                if (len(s) == 1
                        or (len(s) >= 2 and s[-2] == 1)):
                    acc_bias_node = inp
                    break
            if acc_bias_node is not None:
                # Mark ADD as bias-folded; keep in epilogue_nodes so
                # side-node emission (epilogue_ids check) still skips it.
                # The drain phase will skip this node via acc_bias_node check.
                pass

        # Trace prologue chains for LHS and RHS.
        # Stop at group nodes that have HBM buffers (cross-group nodes):
        # they're pre-computed and stored to HBM, so load directly.
        hbm_stop_ids = {n.id for n in group.nodes
                        if n.id in self.hbm_bufs and not n.is_input()
                        and n.op_type not in (OpType.CONSTANT, OpType.VIEW)}
        lhs_chain, lhs_externals = self._find_prologue_chain(left, group,
                                                              stop_ids=hbm_stop_ids)
        rhs_chain, rhs_externals = self._find_prologue_chain(right, group,
                                                              stop_ids=hbm_stop_ids)

        # Detect TRANSPOSE in LHS chain.
        # When present: load from pre-transpose tensor with K as partition dim,
        # use nc_matmul directly (no nc_transpose). Elementwise ops commute
        # with transpose so removing it from the chain is algebraically correct.
        lhs_transposed = any(n.op_type == OpType.TRANSPOSE
                             and not n.params.get('transpose_dims')
                             for n in lhs_chain)
        if lhs_transposed:
            lhs_chain = [n for n in lhs_chain
                         if n.op_type != OpType.TRANSPOSE]

        # Detect TRANSPOSE in RHS chain.
        # Absorb into dma_transpose during RHS preload — loads (PMAX,PMAX)
        # sub-tiles from the original (N,K) weight with transposition,
        # avoiding an explicit HBM buffer for the transposed weight.
        rhs_transposed = False
        rhs_transpose_nodes = [n for n in rhs_chain
                               if n.op_type == OpType.TRANSPOSE
                               and not n.params.get('transpose_dims')]
        if rhs_transpose_nodes:
            remaining = [n for n in rhs_chain if n not in rhs_transpose_nodes]
            if not remaining:
                # TRANSPOSE is the entire RHS chain — absorb fully
                rhs_transposed = True
                rhs_chain = []
                # Use the original (pre-transpose) input as the external
                rhs_externals = [rhs_transpose_nodes[0].inputs[0]]
            elif (len(rhs_transpose_nodes) == 1
                  and rhs_chain[-1].id == rhs_transpose_nodes[0].id
                  and all(n.op_type in (OpType.ADD, OpType.SUB, OpType.MUL,
                                        OpType.DIV, OpType.NEG)
                          for n in remaining)):
                # TRANSPOSE is the LAST op in a pure elementwise chain
                # (e.g., ADD..ADD..T). Strip it: the remaining ops will be
                # pre-computed to HBM in original layout, and dma_transpose
                # absorbs the transposition during RHS preload. Saves one
                # full HBM transpose loop.
                # Not stripped when the chain contains reductions (MEAN, SUM,
                # etc.); those use the SBUF-resident reduction path, which
                # applies nc_transpose inline.
                rhs_transposed = True
                rhs_chain = remaining
                rhs_transpose_nodes = []  # Already absorbed
            else:
                rhs_transpose_nodes = []  # Don't absorb

        # Also absorb TRANSPOSE when it appears as an external input
        # (outside the group). This happens when the TRANSPOSE node is
        # in a different group — its HBM buffer would never be written.
        # Instead, use dma_transpose to load from the pre-transpose input.
        if (not rhs_transposed and not rhs_chain and rhs_externals
                and len(rhs_externals) == 1
                and rhs_externals[0].op_type == OpType.TRANSPOSE
                and not rhs_externals[0].params.get('transpose_dims')
                and rhs_externals[0].inputs):
            rhs_transposed = True
            rhs_externals = [rhs_externals[0].inputs[0]]

        # Pre-compute prologue chains whose external inputs exceed PMAX.
        # Three strategies (chosen by cost comparison):
        #   1. Factored: (x*w)@W / rms — no HBM for x_norm, rms applied at end
        #   2. ISA-fused: activation_reduce + scalar_tensor_tensor → HBM
        #   3. Fallback: emit_scheduled_group → HBM
        _precomputed_ids = set()  # Track nodes handled by oversized prologue
        _deferred_rc = []  # Deferred reduction chains
        _factored_lhs = None  # Factored prologue config for LHS
        _factored_rhs = None  # Factored prologue config for RHS

        # Check for factored prologue opportunity (from mapping pass)
        _mapped = getattr(group, 'mapped_template', None)
        _factored_prologues = (_mapped.factored_prologues
                                if _mapped and hasattr(_mapped, 'factored_prologues')
                                else [])
        _factored_lhs = None
        _factored_rhs = None
        _use_factored_lhs = False
        _use_sbuf_rhs = False

        for chain_name, chain, externals, is_transposed in [
                ('lhs', lhs_chain, lhs_externals, lhs_transposed),
                ('rhs', rhs_chain, rhs_externals, rhs_transposed)]:
            if not chain:
                continue
            # Check if any external exceeds PMAX in partition dim
            oversized = any(len(e.shape) >= 2 and e.shape[-2] > PMAX
                            for e in externals if not e.is_input()
                            and e.op_type not in (OpType.CONSTANT,))
            oversized = oversized or any(
                len(e.shape) >= 2 and e.shape[-2] > PMAX
                for e in externals if e.is_input())
            if not oversized:
                continue

            # Strategy 1: Check if factored prologue is available and beneficial
            # Factored prologue only for LHS: per-row rms factors out of matmul.
            # RHS would need per-column correction — different optimization.
            fp = (next((fp for fp in _factored_prologues
                        if fp.chain_side == chain_name), None)
                  if chain_name == 'lhs' else None)
            if fp and fp.original_input is not None:
                from ..explore.engine_cost import factored_prologue_saves_dma
                fp_orig = fp.original_input
                fp_M = fp_orig.shape[-2] if len(fp_orig.shape) >= 2 else M
                fp_K = fp.reduction_dim
                savings = factored_prologue_saves_dma(fp_M, fp_K,
                    fp_orig.dtype or 'float16')
                if savings > 0:
                    # Factored is cheaper — skip HBM allocation for this chain.
                    # Set externals to the ORIGINAL input (not chain output).
                    if chain_name == 'lhs':
                        _factored_lhs = fp
                        lhs_chain = []
                        lhs_externals = [fp.original_input]
                    else:
                        _factored_rhs = fp
                        rhs_chain = []
                        rhs_externals = [fp.original_input]
                    _precomputed_ids.update(n.id for n in chain)
                    continue  # Skip to next chain — no HBM needed

            # Strategy 2: ISA-fused reduction chain
            rc_config, rc_remaining = self._detect_reduction_chain_in_prologue(chain)
            if rc_config:
                rc_output = rc_config['post_large'][-1]

                # Placement decision: can the chain output stay in SBUF?
                # Check final output shape (after TRANSPOSE if present).
                final_node = rc_remaining[-1] if rc_remaining else rc_output
                final_shape = final_node.shape
                from ..explore.engine_cost import sbuf_prologue_saves_dma
                sbuf_savings = sbuf_prologue_saves_dma(
                    final_shape, SBUF_BUDGET - 8 * 1024 * 1024,
                    final_node.dtype or 'float16')

                if sbuf_savings > 0 and chain_name == 'rhs':
                    # SBUF-resident RHS: compute chain into SBUF array,
                    # matmul reads directly from it (no HBM round-trip).
                    _use_sbuf_rhs = True
                    _rc_chain_nodes = [n for n in chain
                                       if n.op_type != OpType.TRANSPOSE
                                       and n.op_type in COMPUTE_TABLE]
                    _deferred_rc.append((rc_config, rc_output, rc_remaining,
                                        _rc_chain_nodes, True))  # True = sbuf
                    _precomputed_ids.update(n.id for n in chain)
                    rhs_chain = []
                    rhs_externals = [right]
                    continue

                # HBM placement: allocate HBM for chain output
                if rc_output.id not in self.hbm_bufs:
                    buf = f"pre_{rc_output.id}"
                    dt = "nl.float32" if rc_output.dtype == "float32" else "nl.float16"
                    decl = (f"    {buf} = nl.ndarray([{self._shape(rc_output.shape)}], "
                            f"dtype={dt}, buffer=nl.shared_hbm)")
                    self.lines.insert(self._hbm_insert_pos, decl)
                    self._hbm_insert_pos += 1
                    self._reg(rc_output, buf)

                for rn in rc_remaining:
                    if rn.id not in self.hbm_bufs and rn.shape:
                        buf2 = f"pre_{rn.id}"
                        dt2 = "nl.float32" if rn.dtype == "float32" else "nl.float16"
                        decl2 = (f"    {buf2} = nl.ndarray([{self._shape(rn.shape)}], "
                                 f"dtype={dt2}, buffer=nl.shared_hbm)")
                        self.lines.insert(self._hbm_insert_pos, decl2)
                        self._hbm_insert_pos += 1
                        self._reg(rn, buf2)

                _rc_chain_nodes = [n for n in chain
                                   if n.op_type != OpType.TRANSPOSE
                                   and n.op_type in COMPUTE_TABLE]
                _deferred_rc.append((rc_config, rc_output, rc_remaining,
                                    _rc_chain_nodes, False))  # False = HBM
            else:
                # Fallback: emit chain output to HBM, then clear chain for matmul.
                chain_output = chain[-1] if chain else None
                if chain_output and chain_output.id not in self.hbm_bufs:
                    buf = f"pre_{chain_output.id}"
                    dt = "nl.float32" if chain_output.dtype == "float32" else "nl.float16"
                    decl = (f"    {buf} = nl.ndarray([{self._shape(chain_output.shape)}], "
                            f"dtype={dt}, buffer=nl.shared_hbm)")
                    self.lines.insert(self._hbm_insert_pos, decl)
                    self._hbm_insert_pos += 1
                    self._reg(chain_output, buf)
                # Emit the full chain as a fused spatial group
                chain_ext_ids = {chain_output.id} if chain_output else set()
                from .scheduled import emit_scheduled_group as _emit_chain
                chain_topo = [n for n in group_topo if n.id in {c.id for c in chain}]
                if chain_topo:
                    success = _emit_chain(self, group, graph, schedule,
                                          chain_topo, chain_ext_ids,
                                          explorer_active=False)
                    if not success:
                        # Fallback: emit each node standalone
                        for cn in chain:
                            if cn.id not in self.hbm_bufs and cn.shape:
                                buf2 = f"pre_{cn.id}"
                                dt2 = "nl.float32" if cn.dtype == "float32" else "nl.float16"
                                decl2 = (f"    {buf2} = nl.ndarray([{self._shape(cn.shape)}], "
                                         f"dtype={dt2}, buffer=nl.shared_hbm)")
                                self.lines.insert(self._hbm_insert_pos, decl2)
                                self._hbm_insert_pos += 1
                                self._reg(cn, buf2)
                            self._emit_node_standalone(cn, group)

            # Track all chain nodes before clearing (for side-node exclusion)
            _precomputed_ids.update(n.id for n in chain)
            # Clear the chain — matmul will load from HBM.
            # When rhs_transposed is set and the chain was pre-computed,
            # point rhs_externals at the chain output (pre-transpose data)
            # so dma_transpose loads from the correct HBM buffer.
            chain_output_node = chain[-1] if chain else None
            if chain_name == 'lhs':
                lhs_chain = []
                lhs_externals = [left]
            else:
                rhs_chain = []
                if rhs_transposed and chain_output_node:
                    rhs_externals = [chain_output_node]
                else:
                    rhs_externals = [right]

        # Emit "side nodes": group members not in any chain, not the matmul,
        # not epilogue. These are independent computations (e.g., sigmoid(C))
        # that epilogue nodes may depend on. Must be computed before the
        # contraction loop so their HBM buffers are populated.
        chain_ids = {n.id for n in lhs_chain} | {n.id for n in rhs_chain}
        chain_ids |= _precomputed_ids  # Include oversized prologue nodes
        chain_ids |= {n.id for n in rhs_transpose_nodes} if rhs_transpose_nodes else set()
        epilogue_ids = {n.id for n in epilogue_nodes}
        epilogue_standalone_ids = {n.id for n in epilogue_standalone}
        for n in group_topo:
            if (n.id != mm.id
                    and n.id not in chain_ids
                    and n.id not in epilogue_ids
                    and n.id not in epilogue_standalone_ids
                    and n.op_type != OpType.TRANSPOSE):
                self._emit_node_standalone(n, group)

        # Determine HBM buffers for direct (non-fused) loads
        lbuf = self._buf(lhs_externals[0]) if (not lhs_chain and lhs_externals
                                                and not _use_factored_lhs) else None
        rbuf = self._buf(rhs_externals[0]) if (not rhs_chain and rhs_externals
                                                and not _use_sbuf_rhs) else None

        # Matmul template: with or without nc_transpose depending on LHS layout
        if lhs_transposed:
            mm_template = "nisa.nc_matmul({0}, {1})"
        else:
            mm_template = COMPUTE_TABLE[OpType.MATMUL][1]

        # Batch handling: check if batch can be deferred for weight hoisting
        batch_shape = mm.shape[:-2]
        has_multi_batch = any(d > 1 for d in batch_shape) if batch_shape else False
        rhs_no_batch = len(right.shape) <= 2
        _defer_batch = has_multi_batch and rhs_no_batch and M >= PMAX
        if not _defer_batch:
            batch = self._open_batch(batch_shape)
        else:
            batch = []  # deferred — will open after N-loop + RHS preload
        obp = self._bpf(batch)

        # Emit deferred reduction chains inside the batch loop.
        _use_sbuf_rhs = False
        _sbuf_rhs_n_tiles = 0
        if _deferred_rc:
            _large_rc = []
            _small_rc = []
            _sbuf_rc = []
            for item in _deferred_rc:
                _rc_cfg, _rc_out, _rc_rem, _rc_chain, _is_sbuf = item
                if _is_sbuf:
                    _sbuf_rc.append(item)
                else:
                    _rc_orig = _rc_cfg['original_input']
                    _rc_N = _rc_orig.shape[-1] if len(_rc_orig.shape) >= 2 else 1
                    if _rc_N > PMAX:
                        _large_rc.append(item)
                    else:
                        _small_rc.append(item)

            # SBUF-resident RHS: compute RMSNorm+transpose into SBUF array.
            # Array persists for the matmul phase — no HBM.
            for _rc_cfg, _rc_out, _rc_rem, _rc_chain, _ in _sbuf_rc:
                _rc_orig = _rc_cfg['original_input']
                _rc_M = _rc_orig.shape[-2]
                _rc_K = _rc_orig.shape[-1] if len(_rc_orig.shape) >= 2 else 1
                n_tiles = _rc_M // PMAX
                has_transpose = any(rn.op_type == OpType.TRANSPOSE for rn in _rc_rem)
                ar = _rc_cfg['ar_entry']
                scale = _rc_cfg['scale_factor']
                eps = _rc_cfg['eps_value']
                weight = _rc_cfg['weight_node']

                self._p_ndarray("_sbuf_rhs",
                                 f"{n_tiles}, nl.par_dim({PMAX}), {PMAX}",
                                 "nl.float16", "nl.sbuf")

                # Hoist weight
                if weight is not None:
                    w_buf = self._buf(weight)
                    ws = weight.shape
                    if len(ws) <= 1:
                        self._line(f"_sr_w_raw = nl.load({w_buf}[0:1, 0:{_rc_K}])")
                    else:
                        wbp = self._bp(batch, ws)
                        self._line(f"_sr_w_raw = nl.load({w_buf}[{wbp}0:1, 0:{_rc_K}])")
                    self._line(f"_sr_w_bc = nl.broadcast_to(_sr_w_raw, "
                               f"shape=({PMAX}, {_rc_K}))")

                orig_buf = self._buf(_rc_orig)
                ibp = self._bp(batch, _rc_orig.shape)

                self._p_loop_n("_sr_i", n_tiles)
                self._line(f"_sr_m = _sr_i * {PMAX}")
                self._line(f"_sr_tile = nl.load({orig_buf}[{ibp}"
                           f"_sr_m:_sr_m+{PMAX}, 0:{_rc_K}])")
                self._line(f"_sr_sq = nl.zeros((nl.par_dim({PMAX}), 1), "
                           f"dtype=nl.float32, buffer=nl.sbuf)")
                self._line(f"_ = nisa.activation_reduce(op={ar['op']}, "
                           f"data=_sr_tile, reduce_op={ar['reduce_op']}, "
                           f"reduce_res=_sr_sq)")
                self._line(f"_sr_rms = nl.rsqrt(nisa.tensor_scalar(data=_sr_sq, "
                           f"op0=np.multiply, operand0={scale}) + {eps})")
                self._line(f"_sr_rms_bc = nl.broadcast_to(_sr_rms, "
                           f"shape=({PMAX}, {_rc_K}))")
                if weight is not None:
                    self._line(f"_sr_normed = nl.copy(_sr_tile * _sr_rms_bc * _sr_w_bc, "
                               f"dtype=nl.float16)")
                else:
                    self._line(f"_sr_normed = nl.copy(_sr_tile * _sr_rms_bc, "
                               f"dtype=nl.float16)")
                if has_transpose:
                    self._line(f"_sbuf_rhs[_sr_i] = nisa.nc_transpose(_sr_normed)")
                else:
                    self._line(f"_sbuf_rhs[_sr_i] = _sr_normed")
                self._out()  # _sr_i

                _use_sbuf_rhs = True
                _sbuf_rhs_n_tiles = n_tiles

            # Large chains: ISA-fused K-blocking
            for _rc_cfg, _rc_out, _rc_rem, _rc_chain, _ in _large_rc:
                _rc_orig = _rc_cfg['original_input']
                _rc_M = _rc_orig.shape[-2]
                _rc_N = _rc_orig.shape[-1]
                _rc_tm = self._find_tile(_rc_M, PMAX)
                self._emit_reduction_chain(group, _rc_cfg, _rc_M, _rc_N,
                                           _rc_tm, ext_output_ids,
                                           store_nodes=[_rc_out], batch=batch)
                for _rn in _rc_rem:
                    self._emit_node_standalone_with_batch(_rn, group, batch)

            # Small chains: merge into one M-loop
            if _small_rc:
                self._emit_merged_prologue_chains(_small_rc, batch)

        # Small M (M < PMAX): no fusion, delegate to standalone emission
        if M < PMAX:
            # Emit prologue chain nodes as standalone so they get HBM buffers.
            # Small-M can't fuse prologue into the K-loop (no SBUF tiling).
            all_prologue = ([n for n in lhs_chain if n.op_type != OpType.TRANSPOSE]
                            + [n for n in rhs_chain if n.op_type != OpType.TRANSPOSE])
            for n in all_prologue:
                if n.id not in self.hbm_bufs:
                    buf = f"hbm_{n.id}"
                    dt = "nl.float32" if n.dtype == "float32" else "nl.float16"
                    decl = (f"    {buf} = nl.ndarray([{self._shape(n.shape)}], "
                            f"dtype={dt}, buffer=nl.shared_hbm)")
                    self.lines.insert(self._hbm_insert_pos, decl)
                    self._hbm_insert_pos += 1
                    self._reg(n, buf)
                self._emit_node_standalone(n, group)
            if lbuf is None:
                lbuf = self._buf(left)
            if rbuf is None:
                rbuf = self._buf(right)
            lbp = self._bp(batch, left.shape)
            rbp = self._bp(batch, right.shape)
            self._fmt_contraction_small(mm, COMPUTE_TABLE[OpType.MATMUL][1],
                                         lbuf, rbuf,
                                         M, K, N, lbp, rbp, obp,
                                         rhs_transposed=rhs_transposed)
            # Close batch before epilogue — each standalone node opens its own
            self._close_batch(batch)
            # Small-M epilogue: emit individually after matmul
            for en in epilogue_nodes:
                self._emit_node_standalone(en, group)
            # Standalone epilogue nodes outside batch: emit as-is
            for en in epilogue_standalone:
                self._emit_node_standalone(en, group)
            return

        # --- Blocking ---
        _target_bm = schedule.memory_tile_m if (schedule and schedule.memory_tile_m) else BLOCK_M
        _target_bn = schedule.memory_tile_n if (schedule and schedule.memory_tile_n) else BLOCK_N
        bn = self._find_tile(N, _target_bn)
        n_bn = max(1, N // bn)
        bk = self._find_tile(K, 1024)
        tk = self._find_tile(bk, PMAX)
        tiles_k = max(1, bk // tk)

        # SBUF-resident RHS: override N-blocking to match SBUF tile size.
        # Each SBUF tile is (PMAX, PMAX), so BN=PMAX, n_bn = N/PMAX.
        if _use_sbuf_rhs:
            bn = PMAX
            n_bn = max(1, N // PMAX)

        bm = self._find_tile(M, _target_bm)
        if bm > PMAX and bm % PMAX != 0:
            bm = (bm // PMAX) * PMAX
            if M % bm != 0:
                bm = PMAX
        tiles_m = max(1, bm // PMAX)
        # SBUF guard: if factored prologue + acc + rhs would overflow, shrink bm.
        # Factored LHS: tiles_m * K/PMAX subtiles of (PMAX, PMAX) = tiles_m * K/PMAX * PMAX * PMAX * 2
        # Acc: tiles_m * PMAX * bn * 4, RHS: K/tk * tk * bn * 2
        total_rhs_tiles_check = max(1, K // (self._find_tile(self._find_tile(K, 1024), PMAX)))
        _sbuf_check = (tiles_m * total_rhs_tiles_check * PMAX * PMAX * 2  # lhs_subtiles
                        + tiles_m * PMAX * bn * 4                         # acc
                        + total_rhs_tiles_check * PMAX * bn * 2)          # rhs
        if _sbuf_check > SBUF_BUDGET and bm > BLOCK_M:
            bm = self._find_tile(M, BLOCK_M)
            if bm > PMAX and bm % PMAX != 0:
                bm = (bm // PMAX) * PMAX
                if M % bm != 0:
                    bm = PMAX
            tiles_m = max(1, bm // PMAX)
        n_bm = max(1, M // bm)
        n_bk = max(1, K // bk)

        # --- NKM_INTERLEAVED: N outer, M inner, per-M-block acc ---
        # Use interleaved pattern: smaller acc frees SBUF for full-K preloads,
        # eliminating sequential barriers. RHS preloaded at N level (above M),
        # LHS preloaded at M level.
        n_mg = 1
        mt_pg = tiles_m  # Per M-block acc (small)

        # --- Full preload check ---
        total_rhs_tiles = max(1, K // tk)
        rhs_sbuf = total_rhs_tiles * tk * bn * 2
        lhs_sbuf = tiles_m * PMAX * K * 2
        acc_sbuf = tiles_m * PMAX * bn * 4
        total_sbuf = rhs_sbuf + lhs_sbuf + acc_sbuf

        if (total_sbuf <= SBUF_BUDGET and not rhs_chain):
            use_full_preload = True
            mg = 1
            # M-outer vs N-outer: read from schedule's dim_order.
            # The explorer/simulator already evaluated permutations and chose
            # the best ordering. The emitter should faithfully follow it.
            # Find the two SPATIAL dims in the schedule. The matmul's M dim
            # corresponds to the LHS partition dim, N to the RHS free dim.
            # In the schedule, dims are named by the analyzer; we identify
            # M vs N by matching against the matmul's input shapes.
            m_outer = False
            if schedule and schedule.dim_order:
                from ..analysis.dimensions import DimRole
                spatial_dims = [ds for ds in schedule.dim_order
                                if ds.role == DimRole.SPATIAL]
                if len(spatial_dims) >= 2:
                    # First spatial in schedule = outer loop dim.
                    # Check if it's the M dim (matches LHS partition = mm.shape[-2])
                    # or the N dim (matches RHS free = mm.shape[-1]).
                    # Use dim NAME matching against group's dim analysis.
                    first_spatial_name = spatial_dims[0].name
                    # In the dim analysis, M-dim appears in LHS shape, N-dim in RHS
                    m_dim_names = set()
                    n_dim_names = set()
                    for dname, dinfo in group.dims.items():
                        if dinfo.role != DimRole.SPATIAL:
                            continue
                        # Check which matmul operand this dim appears in
                        if any(s == dinfo.size for s in left.shape[-2:-1]):
                            m_dim_names.add(dname)
                        if any(s == dinfo.size for s in right.shape[-1:]):
                            n_dim_names.add(dname)
                    # If first spatial is an M-dim, use M-outer
                    if first_spatial_name in m_dim_names:
                        m_outer = True
                    elif first_spatial_name in n_dim_names:
                        m_outer = False
                    else:
                        # Fallback: use schedule order (first spatial = outer)
                        m_outer = True
            # Fallback: M-outer when there's a lhs_chain (prologue hoisting)
            if not m_outer and bool(lhs_chain):
                m_outer = True
            if lhs_transposed or not lhs_chain:
                mm_template = "nisa.nc_matmul({0}, {1})"
        else:
            use_full_preload = False
            m_outer = False
            mg = n_bm

        # Stream LHS: when N-outer and LHS+RHS preload exceeds 80% of
        # SRAM_USABLE, skip the LHS preload and load one tile at a time via
        # dma_transpose inside the K-loop, freeing SBUF for double-buffering.
        _stream_lhs = False
        if (use_full_preload and not m_outer and not lhs_chain
                and not _use_factored_lhs and _factored_lhs is None):
            # N-outer: check SBUF pressure from simultaneous LHS+RHS preload
            stream_sbuf = rhs_sbuf + PMAX * PMAX * 2 + acc_sbuf  # just 1 LHS tile
            if total_sbuf > SRAM_USABLE * 0.80 and stream_sbuf <= SRAM_USABLE:
                _stream_lhs = True

        _rhs_full_preload = False  # Set to True when ALL RHS tiles preloaded
        _direct_store = False      # Set to True when tiles_k==1 (no K-acc needed)
        # _use_factored_lhs and _use_sbuf_rhs already initialized above
        # Resolve deferred batch: if condition not met, open batch now
        n_outside_batch = (_defer_batch and use_full_preload and not m_outer)
        if _defer_batch and not n_outside_batch:
            batch = self._open_batch(batch_shape)
            obp = self._bpf(batch)

        if use_full_preload:
            if m_outer:
                # Check if ALL RHS tiles (across all N-blocks) fit in SBUF.
                # If so, preload them all BEFORE the M-loop — each LHS tile
                # is loaded once and used against all N-blocks.
                all_rhs_sbuf = n_bn * total_rhs_tiles * tk * bn * 2
                _rhs_full_preload = (all_rhs_sbuf + lhs_sbuf <= SBUF_BUDGET
                                     and not rhs_chain and not _use_sbuf_rhs
                                     and n_bn > 1 and tk >= PMAX
                                     and total_rhs_tiles == 1)

                if _rhs_full_preload:
                    # Full RHS preload: ALL N-blocks loaded before M-loop
                    _rbuf = rbuf or self._buf(right)
                    _rbp = self._bp(batch, (rhs_externals[0] if rhs_externals else right).shape)
                    self._p_ndarray("rhs_pre",
                                     f"{n_bn}, nl.par_dim({tk}), {bn}",
                                     "nl.float16", "nl.sbuf")
                    self._p_loop_n("i_rhs_pre", n_bn)
                    if rhs_transposed:
                        if bn > PMAX:
                            # dma_transpose requires both dims ≤ 128; split into PMAX-wide subtiles
                            n_sub = bn // PMAX
                            self._p_loop_n("i_rhs_sub", n_sub)
                            self._line(f"rhs_pre[i_rhs_pre, 0:{tk}, i_rhs_sub*{PMAX}:(i_rhs_sub+1)*{PMAX}]"
                                       f" = nisa.dma_transpose({_rbuf}["
                                       f"{_rbp}i_rhs_pre*{bn}+i_rhs_sub*{PMAX}:i_rhs_pre*{bn}+i_rhs_sub*{PMAX}+{PMAX}"
                                       f", 0:{tk}])")
                            self._out()  # i_rhs_sub
                        else:
                            self._line(f"rhs_pre[i_rhs_pre] = nisa.dma_transpose({_rbuf}["
                                       f"{_rbp}0:{tk}, i_rhs_pre*{bn}:i_rhs_pre*{bn}+{bn}])")
                    else:
                        self._line(f"rhs_pre[i_rhs_pre] = nl.load({_rbuf}["
                                   f"{_rbp}0:{tk}, i_rhs_pre*{bn}:i_rhs_pre*{bn}+{bn}])")
                    self._out()  # i_rhs_pre

                # M outer loop
                self._p_loop_n("b_m", n_bm)
                self._line(f"m_start = b_m * {bm}")
            else:
                # N outer: RHS preloaded at outermost level
                self._p_loop_n("b_n", n_bn)
                self._line(f"n_start = b_n * {bn}")

                if not _use_sbuf_rhs:
                    # RHS preload at N level (before batch when hoisting)
                    self._p_ndarray("rhs_tiles",
                                     f"{total_rhs_tiles}, nl.par_dim({tk}), {bn}",
                                     "nl.float16", "nl.sbuf")
                    _rbuf = rbuf or self._buf(right)
                    _rbp = self._bp(batch, (rhs_externals[0] if rhs_externals else right).shape)
                    self._p_loop_n("i_rhs", total_rhs_tiles)
                    self._line(f"rhs_k = i_rhs * {tk}")
                    if rhs_transposed:
                        self._emit_dma_transpose_load(
                            "rhs_tiles", "i_rhs", _rbuf, _rbp,
                            "rhs_k", tk, "n_start", bn)
                    else:
                        self._line(f"rhs_tiles[i_rhs] = nl.load({_rbuf}["
                                   f"{_rbp}rhs_k:rhs_k+{tk}, n_start:n_start+{bn}])")
                self._out()  # i_rhs

                # Open batch INSIDE N-loop when hoisting weights
                if n_outside_batch:
                    batch = self._open_batch(batch_shape)
                    obp = self._bpf(batch)

                # M loop (inner)
                self._p_loop_n("b_m", n_bm)
                self._line(f"m_start = b_m * {bm}")

            # Factored prologue: compute x_w_t = nc_transpose(x * weight) in SBUF.
            # No HBM for x_norm. rms_inv stored for post-matmul correction.
            _use_factored_lhs = (_factored_lhs is not None and not lhs_chain)

            if _use_factored_lhs:
                fp = _factored_lhs
                _fp_orig_buf = self._buf(fp.original_input)
                _fp_orig_shape = fp.original_input.shape
                _fp_obp = self._bp(batch, _fp_orig_shape)
                _fp_K = fp.reduction_dim

                # Hoist weight tiles if not already done
                _fp_single_k = (total_rhs_tiles == 1)  # K fits in one PMAX tile
                if fp.weight_node is not None:
                    _fp_w_buf = self._buf(fp.weight_node)
                    ws = fp.weight_node.shape
                    if _fp_single_k:
                        # Single K-tile: direct load + broadcast (no indexed buffer)
                        if len(ws) <= 1:
                            self._line(f"_fp_w_raw = nl.load({_fp_w_buf}.reshape((1, {_fp_K}))[0:1, 0:{_fp_K}])")
                        else:
                            self._line(f"_fp_w_raw = nl.load({_fp_w_buf}[0:1, 0:{_fp_K}])")
                        self._line(f"_fp_w_bc = nl.broadcast_to(_fp_w_raw, "
                                   f"shape=({PMAX}, {_fp_K}))")
                    else:
                        if len(ws) <= 1:
                            self._line(f"_fp_w_2d = {_fp_w_buf}.reshape((1, {_fp_K}))")
                            _fp_w_ref = "_fp_w_2d"
                        else:
                            _fp_w_ref = _fp_w_buf
                        # Pre-broadcast weight tiles
                        self._p_ndarray("_fp_w_bc",
                                         f"{total_rhs_tiles}, nl.par_dim(1), {PMAX}",
                                         "nl.float16", "nl.sbuf")
                        self._p_loop_n("_fp_wk", total_rhs_tiles)
                        self._line(f"_fp_w_bc[_fp_wk] = nl.load({_fp_w_ref}[0:1, "
                                   f"_fp_wk*{PMAX}:_fp_wk*{PMAX}+{PMAX}])")
                        self._out()

                # x_w_t subtiles + rms_invs in SBUF
                total_lhs_subtiles = tiles_m * total_rhs_tiles
                self._p_ndarray("lhs_subtiles",
                                 f"{tiles_m if _fp_single_k else total_lhs_subtiles}, nl.par_dim({PMAX}), {PMAX}",
                                 "nl.float16", "nl.sbuf")
                self._p_ndarray("_fp_rms_invs",
                                 f"{tiles_m}, nl.par_dim({PMAX}), 1",
                                 "nl.float32", "nl.sbuf")

                # Compute x*weight + rms for each M-tile
                self._p_loop_n("i_mt", tiles_m)
                self._line(f"_fp_m = m_start + i_mt * {PMAX}")
                self._emit_load_or_compute(
                    "_fp_x", fp.original_input, batch,
                    f"_fp_m:_fp_m+{PMAX}", f"0:{_fp_K}")

                # Full-width activation_reduce for rms
                self._line(f"_fp_rms_acc = nl.zeros((nl.par_dim({PMAX}), 1), "
                           f"dtype=nl.float32, buffer=nl.sbuf)")
                self._line(f"_ = nisa.activation_reduce(op=nl.square, data=_fp_x, "
                           f"reduce_op=nl.add, reduce_res=_fp_rms_acc)")
                self._line(f"_fp_rms_invs[i_mt] = nl.rsqrt("
                           f"nisa.tensor_scalar(data=_fp_rms_acc, op0=np.multiply, "
                           f"operand0={fp.scale_factor}) + {fp.eps_value})")

                if _fp_single_k:
                    # Single K-tile: no inner loop, direct operations
                    if fp.weight_node is not None:
                        self._line(f"_fp_xw = nisa.tensor_tensor(data1=_fp_x, "
                                   f"data2=_fp_w_bc, op=np.multiply)")
                    else:
                        self._line(f"_fp_xw = _fp_x")
                    self._line(f"lhs_subtiles[i_mt] = "
                               f"nisa.nc_transpose(nl.copy(_fp_xw, dtype=nl.float16))")
                else:
                    # x * weight + nc_transpose per K-subtile
                    self._p_loop_n("_fp_ik", total_rhs_tiles)
                    self._line(f"_fp_x_sub = _fp_x[0:{PMAX}, _fp_ik*{PMAX}:_fp_ik*{PMAX}+{PMAX}]")
                    if fp.weight_node is not None:
                        self._line(f"_fp_w_sub = nl.broadcast_to(_fp_w_bc[_fp_ik], "
                                   f"shape=({PMAX}, {PMAX}))")
                        self._line(f"_fp_xw = nisa.tensor_tensor(data1=_fp_x_sub, "
                                   f"data2=_fp_w_sub, op=np.multiply)")
                    else:
                        self._line(f"_fp_xw = _fp_x_sub")
                    self._line(f"lhs_subtiles[i_mt * {total_rhs_tiles} + _fp_ik] = "
                               f"nisa.nc_transpose(nl.copy(_fp_xw, dtype=nl.float16))")
                    self._out()  # _fp_ik
                self._out()  # i_mt

            # Preload LHS at M level (standard path — skip if factored or streaming).
            # When there's a prologue chain or LHS is already transposed:
            #   pre-decompose into PMAX×PMAX subtiles via dma_transpose.
            # When n_bn > 1 (multiple N-blocks): subtile preload amortizes
            #   the transpose cost across N-blocks, removing VectorE
            #   nc_transpose from the K-inner-loop critical path.
            # Only use large tiles when n_bn == 1 (single N-block, no reuse).
            # When _stream_lhs: skip preload entirely; LHS loaded inline in K-loop.
            use_large_lhs = (not _use_factored_lhs and not lhs_chain
                             and not lhs_transposed and not _stream_lhs
                             and (n_bn <= 1 or K < PMAX))
            if _stream_lhs:
                pass  # LHS will be loaded inline in the K-loop (dma_transpose per tile)
            elif _use_factored_lhs:
                pass  # LHS already computed above (x*weight → nc_transpose)
            elif use_large_lhs:
                # Large tile preload: tiles_m tiles of (PMAX, K)
                _lbuf = lbuf or self._buf(left)
                _lbp = self._bp(batch, (lhs_externals[0] if lhs_externals else left).shape)
                self._p_ndarray("lhs_tiles",
                                 f"{tiles_m}, nl.par_dim({PMAX}), {K}",
                                 "nl.float16", "nl.sbuf")
                self._p_loop_n("i_lhs", tiles_m)
                self._line(f"lhs_m = m_start + i_lhs * {PMAX}")
                self._line(f"lhs_tiles[i_lhs] = nl.load({_lbuf}["
                           f"{_lbp}lhs_m:lhs_m+{PMAX}, 0:{K}])")
                self._out()  # i_lhs
                # Use nc_transpose template for compute
                mm_template = "nisa.nc_matmul(nisa.nc_transpose({0}), {1})"
            else:
                # Pre-decomposed subtile preload
                total_lhs_subtiles = tiles_m * total_rhs_tiles
                self._p_ndarray("lhs_subtiles",
                                 f"{total_lhs_subtiles}, nl.par_dim({PMAX}), {PMAX}",
                                 "nl.float16", "nl.sbuf")
                self._p_loop_n("i_m_pre", tiles_m)
                self._p_loop_n("i_k_pre", total_rhs_tiles)
                self._line(f"lhs_m = m_start + i_m_pre * {PMAX}")
                self._line(f"lhs_k = i_k_pre * {PMAX}")
                self._line(f"lhs_idx = i_m_pre * {total_rhs_tiles} + i_k_pre")

            # Fill subtiles (only when using pre-decomposed path, skip for factored/streaming)
            if not use_large_lhs and not _use_factored_lhs and not _stream_lhs:
                if lhs_chain:
                    # Prologue chain fused into LHS preload: load externals, compute
                    ext_vars = {}
                    for ext in lhs_externals:
                        if ext.op_type == OpType.CONSTANT:
                            ext_vars[ext.id] = repr(float(ext.params.get('value', 0)))
                            continue
                        var = f"t_ext_{ext.id}_lhs"
                        buf = self._buf(ext)
                        s = ext.shape
                        ebp = self._bp(batch, s)
                        if len(s) >= 2:
                            r, c = s[-2], s[-1]
                            if lhs_transposed:
                                re = f"lhs_k:lhs_k+{PMAX}" if r > 1 else "0:1"
                                ce = f"lhs_m:lhs_m+{PMAX}" if c > 1 else "0:1"
                            else:
                                re = f"lhs_m:lhs_m+{PMAX}" if r > 1 else "0:1"
                                ce = f"lhs_k:lhs_k+{PMAX}" if c > 1 else "0:1"
                            self._p_load(var, buf, f"{ebp}{re}, {ce}")
                            if r == 1 or c == 1:
                                self._line(f"{var} = nl.broadcast_to({var}, "
                                           f"shape=({PMAX}, {PMAX}))")
                        elif len(s) == 1:
                            self._p_load(var, buf, f"0:1, 0:{s[0]}")
                            self._line(f"{var} = nl.broadcast_to({var}, "
                                       f"shape=({PMAX}, {PMAX}))")
                        ext_vars[ext.id] = var

                    transpose_aliases = {}
                    for n in group.nodes:
                        if (n.op_type == OpType.TRANSPOSE
                                and not n.params.get('transpose_dims')
                                and n.inputs):
                            transpose_aliases[n.id] = n.inputs[0].id
                            if n.inputs[0].id in ext_vars and n.id not in ext_vars:
                                ext_vars[n.id] = ext_vars[n.inputs[0].id]

                    chain_vars = {}
                    for cn in lhs_chain:
                        entry = COMPUTE_TABLE.get(cn.op_type)
                        if entry is None:
                            continue
                        num_inputs, tmpl = entry
                        ivars = []
                        for inp in cn.inputs[:num_inputs]:
                            iid = inp.id
                            if iid in transpose_aliases:
                                iid = transpose_aliases[iid]
                            if iid in chain_vars:
                                ivars.append(chain_vars[iid])
                            elif inp.op_type == OpType.CONSTANT:
                                ivars.append(repr(float(inp.params.get('value', 0))))
                            elif iid in ext_vars:
                                ivars.append(ext_vars[iid])
                            elif inp.id in chain_vars:
                                ivars.append(chain_vars[inp.id])
                            elif inp.id in ext_vars:
                                ivars.append(ext_vars[inp.id])
                            else:
                                ivars.append("0")
                        rv = f"v_chain_{cn.id}"
                        self._p_compute(rv, tmpl, ivars)
                        chain_vars[cn.id] = rv

                    final_var = chain_vars.get(lhs_chain[-1].id, "0")
                    self._line(f"lhs_subtiles[lhs_idx] = {final_var}")

                elif lhs_transposed:
                    _lbuf = lbuf or self._buf(left)
                    _lbp = self._bp(batch, (lhs_externals[0] if lhs_externals else left).shape)
                    self._line(f"lhs_subtiles[lhs_idx] = nl.load({_lbuf}["
                               f"{_lbp}lhs_k:lhs_k+{PMAX}, lhs_m:lhs_m+{PMAX}])")
                else:
                    _lbuf = lbuf or self._buf(left)
                    _lbp = self._bp(batch, (lhs_externals[0] if lhs_externals else left).shape)
                    self._line(f"lhs_subtiles[lhs_idx] = nisa.dma_transpose({_lbuf}["
                               f"{_lbp}lhs_m:lhs_m+{PMAX}, lhs_k:lhs_k+{PMAX}])")

            if not use_large_lhs and not _use_factored_lhs and not _stream_lhs:
                self._out()  # i_k_pre
                self._out()  # i_m_pre

            # In full preload, K iteration covers ALL tiles
            tiles_k = total_rhs_tiles

            # Determine direct PSUM store early (needed for acc allocation)
            _direct_store = (tiles_k == 1 and not acc_bias_node
                            and bn <= TILE_N)  # disable when N-compute splitting active

            if m_outer:
                # N inner loop
                self._p_loop_n("b_n", n_bn)
                self._line(f"n_start = b_n * {bn}")

                if _use_sbuf_rhs:
                    pass  # RHS already in _sbuf_rhs from deferred emission
                elif not _rhs_full_preload:
                    # Per-N-block RHS preload (fallback)
                    self._p_ndarray("rhs_tiles",
                                     f"{total_rhs_tiles}, nl.par_dim({tk}), {bn}",
                                     "nl.float16", "nl.sbuf")
                    _rbuf = rbuf or self._buf(right)
                    _rbp = self._bp(batch, (rhs_externals[0] if rhs_externals else right).shape)
                    self._p_loop_n("i_rhs", total_rhs_tiles)
                    self._line(f"rhs_k = i_rhs * {tk}")
                    if rhs_transposed:
                        self._emit_dma_transpose_load(
                            "rhs_tiles", "i_rhs", _rbuf, _rbp,
                            "rhs_k", tk, "n_start", bn)
                    else:
                        self._line(f"rhs_tiles[i_rhs] = nl.load({_rbuf}["
                                   f"{_rbp}rhs_k:rhs_k+{tk}, n_start:n_start+{bn}])")
                    self._out()  # i_rhs

            # Acc (declared after LHS for optimal SBUF layout)
            # Skip when using direct PSUM store (no acc needed)
            if not _direct_store:
                if acc_bias_node is not None:
                    self._emit_acc_bias_init("acc", mt_pg, PMAX, bn,
                                             acc_bias_node, batch, M, N, "n_start")
                else:
                    self._p_alloc("acc", f"{mt_pg}, nl.par_dim({PMAX}), {bn}",
                                   "nl.float32", "nl.sbuf")

        if not use_full_preload:
            # N loop (outer) for standard path
            self._p_loop_n("b_n", n_bn)
            self._line(f"n_start = b_n * {bn}")

            # Standard path: M-grouping to fit within MAX_ACC_TILES
            total_mt = n_bm * tiles_m
            if total_mt > MAX_ACC_TILES:
                mg = MAX_ACC_TILES // tiles_m
                while n_bm % mg != 0 and mg > 1:
                    mg -= 1
                n_mg = n_bm // mg
                mt_pg = mg * tiles_m
            else:
                n_mg = 1
                mg = n_bm
                mt_pg = total_mt

            # --- M-group loop (if needed) ---
            if n_mg > 1:
                self._p_loop_n("m_grp", n_mg)

            # --- Accumulator allocation ---
            if acc_bias_node is not None:
                self._emit_acc_bias_init("acc", mt_pg, PMAX, bn,
                                         acc_bias_node, batch, M, N, "n_start")
            else:
                self._p_alloc("acc", f"{mt_pg}, nl.par_dim({PMAX}), {bn}",
                               "nl.float32", "nl.sbuf")

            # --- K loop (sequential for accumulation) ---
            k_seq = n_bk > 1
            self._p_loop_n("b_k", n_bk, seq=k_seq)
            self._line(f"k_start = b_k * {bk}")

            # --- Load RHS tiles (with RHS prologue if any) ---
            self._p_ndarray("rhs_tiles",
                             f"{tiles_k}, nl.par_dim({tk}), {bn}",
                             "nl.float16", "nl.sbuf")
            if rhs_chain:
                self._emit_prologue_load("rhs_tiles", tiles_k, tk, bn,
                                          rhs_chain, rhs_externals,
                                          "rhs_k", K, "n_start", N,
                                          batch, "rhs")
            else:
                _rbuf = rbuf or self._buf(right)
                _rbp = self._bp(batch, (rhs_externals[0] if rhs_externals else right).shape)
                self._p_loop_n("i_rhs", tiles_k)
                self._line(f"rhs_k = k_start + i_rhs * {tk}")
                if rhs_transposed:
                    self._emit_dma_transpose_load(
                        "rhs_tiles", "i_rhs", _rbuf, _rbp,
                        "rhs_k", tk, "n_start", bn)
                else:
                    self._line(f"rhs_tiles[i_rhs] = nl.load({_rbuf}["
                               f"{_rbp}rhs_k:rhs_k+{tk}, n_start:n_start+{bn}])")
                self._out()  # i_rhs

        # --- M loop ---
        if not use_full_preload:
            self._p_loop_n("b_m", mg)
            if n_mg > 1:
                self._line(f"m_start = (m_grp * {mg} + b_m) * {bm}")
            else:
                self._line(f"m_start = b_m * {bm}")

        # --- Load LHS tiles (standard path only; full preload loads at M level above) ---
        if use_full_preload:
            pass  # LHS already loaded in full preload section
        elif lhs_transposed:
            # Transposed LHS: external data is (K, M). Load (PMAX, PMAX)
            # subtiles with K as partition dim. nc_matmul(tile, rhs)
            # computes tile^T @ rhs directly — no nc_transpose needed.
            total_lhs = tiles_m * tiles_k
            self._p_ndarray("lhs_subtiles",
                             f"{total_lhs}, nl.par_dim({PMAX}), {PMAX}",
                             "nl.float16", "nl.sbuf")
            if lhs_chain:
                # Prologue chain (TRANSPOSE removed): load externals with
                # swapped coords, apply remaining elementwise ops
                self._p_loop_n("i_m_pre", tiles_m)
                self._p_loop_n("i_k_pre", tiles_k)
                self._line(f"lhs_m = m_start + i_m_pre * {PMAX}")
                self._line(f"lhs_k = k_start + i_k_pre * {PMAX}")
                self._line(f"lhs_idx = i_m_pre * {tiles_k} + i_k_pre")

                ext_vars = {}
                for ext in lhs_externals:
                    if ext.op_type == OpType.CONSTANT:
                        ext_vars[ext.id] = repr(float(ext.params.get('value', 0)))
                        continue
                    var = f"t_ext_{ext.id}_lhs"
                    buf = self._buf(ext)
                    s = ext.shape
                    ebp = self._bp(batch, s)
                    if len(s) >= 2:
                        r, c = s[-2], s[-1]
                        # External is (K, M): K in first dim, M in second
                        re = f"lhs_k:lhs_k+{PMAX}" if r > 1 else "0:1"
                        ce = f"lhs_m:lhs_m+{PMAX}" if c > 1 else "0:1"
                        self._p_load(var, buf, f"{ebp}{re}, {ce}")
                        if r == 1 or c == 1:
                            self._line(f"{var} = nl.broadcast_to({var}, "
                                       f"shape=({PMAX}, {PMAX}))")
                    elif len(s) == 1:
                        self._p_load(var, buf, f"0:1, 0:{s[0]}")
                        self._line(f"{var} = nl.broadcast_to({var}, "
                                   f"shape=({PMAX}, {PMAX}))")
                    ext_vars[ext.id] = var

                # Register removed TRANSPOSE nodes as aliases for their
                # inputs in ext_vars. The loaded tile already has the
                # correct layout (K, M), so TRANSPOSE is a no-op.
                # Build a mapping from removed TRANSPOSE IDs to their input IDs
                # so chain computation can resolve references.
                transpose_alias = {}
                for n in group.nodes:
                    if (n.op_type == OpType.TRANSPOSE
                            and not n.params.get('transpose_dims')
                            and n.inputs):
                        if n.inputs[0].id in ext_vars and n.id not in ext_vars:
                            ext_vars[n.id] = ext_vars[n.inputs[0].id]
                        transpose_alias[n.id] = n.inputs[0].id

                # Compute remaining chain ops
                chain_vars = {}
                for cn in lhs_chain:
                    entry = COMPUTE_TABLE.get(cn.op_type)
                    if entry is None:
                        continue
                    num_inputs, tmpl = entry
                    ivars = []
                    for inp in cn.inputs[:num_inputs]:
                        # Resolve TRANSPOSE aliases (removed from chain)
                        iid = inp.id
                        if iid in transpose_alias:
                            iid = transpose_alias[iid]
                        if iid in chain_vars:
                            ivars.append(chain_vars[iid])
                        elif inp.id in chain_vars:
                            ivars.append(chain_vars[inp.id])
                        elif inp.op_type == OpType.CONSTANT:
                            ivars.append(repr(float(inp.params.get('value', 0))))
                        elif iid in ext_vars:
                            ivars.append(ext_vars[iid])
                        elif inp.id in ext_vars:
                            ivars.append(ext_vars[inp.id])
                        else:
                            ivars.append("0")
                    rv = f"v_chain_{cn.id}"
                    self._p_compute(rv, tmpl, ivars)
                    chain_vars[cn.id] = rv

                final_var = chain_vars.get(lhs_chain[-1].id, "0")
                self._line(f"lhs_subtiles[lhs_idx] = {final_var}")
                self._out()  # i_k_pre
                self._out()  # i_m_pre
            else:
                # Direct load from external with K as partition, M as free
                _lbuf = self._buf(lhs_externals[0]) if lhs_externals else self._buf(left)
                _lbp = self._bp(batch, (lhs_externals[0] if lhs_externals else left).shape)
                self._p_loop_n("i_m_pre", tiles_m)
                self._p_loop_n("i_k_pre", tiles_k)
                self._line(f"lhs_m = m_start + i_m_pre * {PMAX}")
                self._line(f"lhs_k = k_start + i_k_pre * {PMAX}")
                self._line(f"lhs_idx = i_m_pre * {tiles_k} + i_k_pre")
                self._line(f"lhs_subtiles[lhs_idx] = nl.load({_lbuf}["
                           f"{_lbp}lhs_k:lhs_k+{PMAX}, lhs_m:lhs_m+{PMAX}])")
                self._out()  # i_k_pre
                self._out()  # i_m_pre
        else:
            # Standard LHS: external data is (M, K). Load (PMAX, bk) tiles.
            self._p_ndarray("lhs_tiles",
                             f"{tiles_m}, nl.par_dim({PMAX}), {bk}",
                             "nl.float16", "nl.sbuf")
            if lhs_chain:
                self._emit_prologue_load("lhs_tiles", tiles_m, PMAX, bk,
                                          lhs_chain, lhs_externals,
                                          "lhs_m", M, "k_start", K,
                                          batch, "lhs")
            else:
                _lbuf = lbuf or self._buf(left)
                _lbp = self._bp(batch, (lhs_externals[0] if lhs_externals else left).shape)
                self._p_loop_n("i_lhs", tiles_m)
                self._line(f"lhs_m = m_start + i_lhs * {PMAX}")
                self._line(f"lhs_tiles[i_lhs] = nl.load({_lbuf}["
                           f"{_lbp}lhs_m:lhs_m+{PMAX}, k_start:k_start+{bk}])")
                self._out()  # i_lhs

        # --- Tile-level matmul ---
        # N-compute splitting: psum/nc_matmul HW limit is PMAX×TILE_N (128×512).
        # When bn > TILE_N, split into TILE_N-wide chunks with an inner loop.
        _n_compute_chunks = max(1, bn // TILE_N) if bn > TILE_N else 1
        _nc_width = TILE_N if bn > TILE_N else bn

        self._p_loop_n("i_m", tiles_m)
        if _n_compute_chunks > 1:
            self._p_loop_n("i_nc", _n_compute_chunks)
        self._p_alloc("psum_tile", f"{PMAX}, {_nc_width}",
                       "nl.float32", "nl.psum")
        self._p_loop_n("i_k", tiles_k)

        if _stream_lhs:
            # Stream LHS: load one tile inline via dma_transpose (N-outer, SBUF-tight)
            _lbuf = lbuf or self._buf(left)
            _lbp = self._bp(batch, (lhs_externals[0] if lhs_externals else left).shape)
            self._line(f"lhs_tile = nisa.dma_transpose({_lbuf}["
                       f"{_lbp}m_start + i_m * {PMAX}:m_start + i_m * {PMAX} + {PMAX}"
                       f", i_k * {PMAX}:i_k * {PMAX} + {PMAX}])")
        elif use_full_preload and use_large_lhs:
            # Large tile path: slice and nc_transpose during compute
            _lhs_k_slice = min(tk, K)
            self._line(f"lhs_tile = lhs_tiles[i_m, :, i_k*{_lhs_k_slice}:(i_k+1)*{_lhs_k_slice}]")
        elif (use_full_preload or lhs_transposed) and _use_factored_lhs and tiles_k == 1:
            # Single K-tile factored: direct indexing by i_m
            self._line(f"lhs_tile = lhs_subtiles[i_m]")
        elif use_full_preload or lhs_transposed:
            self._line(f"lhs_tile = lhs_subtiles[i_m * {tiles_k} + i_k]")
        else:
            self._line(f"lhs_tile = lhs_tiles[i_m, :, i_k*{tk}:(i_k+1)*{tk}]")
        if _use_sbuf_rhs:
            self._line(f"rhs_tile = _sbuf_rhs[b_n]")
        elif _rhs_full_preload:
            self._line(f"rhs_tile = rhs_pre[b_n]")
        else:
            self._line(f"rhs_tile = rhs_tiles[i_k]")
        if _n_compute_chunks > 1:
            self._line(f"rhs_slice = rhs_tile[:, i_nc*{TILE_N}:(i_nc+1)*{TILE_N}]")
            self._line(f"psum_tile += {mm_template.format('lhs_tile', 'rhs_slice')}")
        else:
            self._line(f"psum_tile += {mm_template.format('lhs_tile', 'rhs_tile')}")

        self._out()  # i_k

        if _direct_store:
            # Direct PSUM → HBM: apply epilogue inline and store immediately.
            # i_m loop stays open — drain phase will close it after the store.
            self._line(f"s_m = m_start + i_m * {PMAX}")
        else:
            # Accumulate across K blocks into SBUF acc
            if use_full_preload:
                self._line(f"acc_idx = i_m")
            else:
                self._line(f"acc_idx = b_m * {tiles_m} + i_m")
            if _n_compute_chunks > 1:
                self._p_accum(f"acc[acc_idx, :, i_nc*{TILE_N}:(i_nc+1)*{TILE_N}]", "psum_tile")
                self._out()  # i_nc
            else:
                self._p_accum(f"acc[acc_idx]", "psum_tile")

            self._out()  # i_m

        # --- DRAIN PHASE: cast, apply epilogue, store ---

        # Pre-collect all store targets.
        standalone_input_ids = set()
        for en in epilogue_standalone:
            for inp in en.inputs:
                standalone_input_ids.add(inp.id)

        possible_gvar_ids = {mm.id} | {en.id for en in epilogue_nodes}
        store_node_ids = []
        seen_store = set()
        for out_node in group.external_outputs:
            if (out_node.id in self.hbm_bufs
                    and out_node.id in possible_gvar_ids
                    and out_node.id not in seen_store):
                store_node_ids.append(out_node.id)
                seen_store.add(out_node.id)
        for nid in standalone_input_ids:
            if (nid not in seen_store and nid in self.hbm_bufs
                    and nid in possible_gvar_ids):
                store_node_ids.append(nid)
                seen_store.add(nid)

        if _direct_store:
            # --- DIRECT PSUM STORE: epilogue + store inside i_m loop ---
            # i_m loop is still open (s_m already computed above).
            # PSUM → nl.copy → epilogue → nl.store, no SBUF acc needed.
            gvar = {mm.id: "nl.copy(psum_tile, dtype=nl.float32)"}

            for epi_node in epilogue_nodes:
                entry = COMPUTE_TABLE.get(epi_node.op_type)
                if entry is None:
                    continue
                num_inputs, tmpl = entry
                ivars = []
                for inp in epi_node.inputs[:num_inputs]:
                    if inp.op_type == OpType.CONSTANT:
                        ivars.append(repr(float(inp.params.get('value', 0))))
                    elif inp.id in gvar:
                        ivars.append(gvar[inp.id])
                    else:
                        var = f"t_{inp.id}_{epi_node.id}"
                        buf = self._buf(inp)
                        s = inp.shape
                        if len(s) >= 2:
                            r, c = s[-2], s[-1]
                            ibp = self._bp(batch, s)
                            re = self._sx("s_m", PMAX, r, M)
                            ce = self._sx("n_start", bn, c, N)
                            self._p_load(var, buf, f"{ibp}{re}, {ce}")
                            if r == 1 and PMAX > 1:
                                self._line(f"{var} = nl.broadcast_to({var}, "
                                           f"shape=({PMAX}, {bn}))")
                        elif len(s) == 1:
                            self._load_1d(var, buf, s[0], M, N, PMAX, bn,
                                          m_var="s_m", n_var="n_start")
                        else:
                            var = "0"
                        ivars.append(var)
                rv = f"v_{epi_node.id}"
                self._p_compute(rv, tmpl, ivars)
                gvar[epi_node.id] = rv

            # Factored prologue correction: multiply by rms_inv before store
            if _use_factored_lhs:
                final_var = gvar.get(store_node_ids[0]) if store_node_ids else None
                if final_var:
                    self._line(f"_fp_rms_bc = nl.broadcast_to("
                               f"_fp_rms_invs[i_m], shape=({PMAX}, {bn}))")
                    corrected = f"_fp_corrected"
                    self._line(f"{corrected} = {final_var} * _fp_rms_bc")
                    gvar[store_node_ids[0]] = corrected

            # Store directly from PSUM/epilogue result
            if store_node_ids and store_node_ids[0] in gvar:
                first_nid = store_node_ids[0]
                self._p_store(self.hbm_bufs[first_nid],
                              f"{obp}s_m:s_m+{PMAX}, n_start:n_start+{bn}",
                              gvar[first_nid])

            self._out()  # i_m

        else:
            # --- ACC-BASED DRAIN: separate store loop ---
            n_store_tiles = tiles_m if use_full_preload else mt_pg
            extra_caches = {}
            if len(store_node_ids) > 1:
                for ci, nid in enumerate(store_node_ids[1:], 1):
                    cache_name = f"_drain_c{ci}"
                    self._p_ndarray(cache_name,
                                    f"{n_store_tiles}, nl.par_dim({PMAX}), {bn}",
                                    "nl.float32", "nl.sbuf")
                    extra_caches[nid] = cache_name

            if use_full_preload:
                self._p_loop_n("i_store", tiles_m)
                self._line(f"s_m = m_start + i_store * {PMAX}")
            else:
                self._out()  # b_m
                self._out()  # b_k
                self._p_loop_n("i_store", mt_pg)
                self._line(f"s_m_blk = i_store // {tiles_m}")
                self._line(f"s_m_tile = i_store % {tiles_m}")
                if n_mg > 1:
                    self._line(f"s_m = (m_grp * {mg} + s_m_blk) * {bm} + s_m_tile * {PMAX}")
                else:
                    self._line(f"s_m = s_m_blk * {bm} + s_m_tile * {PMAX}")

            gvar = {mm.id: "acc[i_store]"}
            if acc_bias_node is not None:
                add_candidates = [n for n in group_topo[mm_idx + 1:]
                                  if n.op_type == OpType.ADD
                                  and any(i.id == mm.id for i in n.inputs)]
                if add_candidates:
                    gvar[add_candidates[0].id] = "acc[i_store]"

            _bias_folded_ids = set()
            if acc_bias_node is not None and add_candidates:
                _bias_folded_ids.add(add_candidates[0].id)

            for epi_node in epilogue_nodes:
                if epi_node.id in _bias_folded_ids:
                    continue
                entry = COMPUTE_TABLE.get(epi_node.op_type)
                if entry is None:
                    continue
                num_inputs, tmpl = entry
                ivars = []
                for inp in epi_node.inputs[:num_inputs]:
                    if inp.op_type == OpType.CONSTANT:
                        ivars.append(repr(float(inp.params.get('value', 0))))
                    elif inp.id in gvar:
                        ivars.append(gvar[inp.id])
                    else:
                        var = f"t_{inp.id}_{epi_node.id}"
                        buf = self._buf(inp)
                        s = inp.shape
                        if len(s) >= 2:
                            r, c = s[-2], s[-1]
                            ibp = self._bp(batch, s)
                            re = self._sx("s_m", PMAX, r, M)
                            ce = self._sx("n_start", bn, c, N)
                            self._p_load(var, buf, f"{ibp}{re}, {ce}")
                            if r == 1 and PMAX > 1:
                                self._line(f"{var} = nl.broadcast_to({var}, "
                                           f"shape=({PMAX}, {bn}))")
                        elif len(s) == 1:
                            self._load_1d(var, buf, s[0], M, N, PMAX, bn,
                                          m_var="s_m", n_var="n_start")
                        else:
                            var = "0"
                        ivars.append(var)
                rv = f"v_{epi_node.id}"
                self._p_compute(rv, tmpl, ivars)
                gvar[epi_node.id] = rv

            # Factored prologue correction in acc-drain path
            if _use_factored_lhs and store_node_ids:
                final_var = gvar.get(store_node_ids[0])
                if final_var:
                    self._line(f"_fp_rms_bc = nl.broadcast_to("
                               f"_fp_rms_invs[i_store], shape=({PMAX}, {bn}))")
                    self._line(f"_fp_corrected = {final_var} * _fp_rms_bc")
                    gvar[store_node_ids[0]] = "_fp_corrected"

            if store_node_ids and store_node_ids[0] in gvar:
                first_nid = store_node_ids[0]
                self._p_store(self.hbm_bufs[first_nid],
                              f"{obp}s_m:s_m+{PMAX}, n_start:n_start+{bn}",
                              gvar[first_nid])

            for nid in store_node_ids[1:]:
                if nid in gvar and nid in extra_caches:
                    self._line(f"{extra_caches[nid]}[i_store] = {gvar[nid]}")

            self._out()  # i_store

            for nid in store_node_ids[1:]:
                if nid not in extra_caches:
                    continue
                if use_full_preload:
                    self._p_loop_n("i_store", tiles_m)
                    self._line(f"s_m = m_start + i_store * {PMAX}")
                else:
                    self._p_loop_n("i_store", n_store_tiles)
                    self._line(f"s_m_blk = i_store // {tiles_m}")
                    self._line(f"s_m_tile = i_store % {tiles_m}")
                    if n_mg > 1:
                        self._line(f"s_m = (m_grp * {mg} + s_m_blk) * {bm} + s_m_tile * {PMAX}")
                    else:
                        self._line(f"s_m = s_m_blk * {bm} + s_m_tile * {PMAX}")
                self._p_store(self.hbm_bufs[nid],
                              f"{obp}s_m:s_m+{PMAX}, n_start:n_start+{bn}",
                              f"{extra_caches[nid]}[i_store]")
                self._out()  # i_store

        if use_full_preload:
            if m_outer:
                self._out()  # b_n (inner)
                self._out()  # b_m (outer)
            elif n_outside_batch:
                self._out()  # b_m (inner)
                self._close_batch(batch)  # batch inside N
                self._out()  # b_n (outermost)
                batch = []  # already closed
            else:
                self._out()  # b_m (inner)
                self._out()  # b_n (outer)
        else:
            if n_mg > 1:
                self._out()  # m_grp
            self._out()  # b_n
        self._line()

        # Close batch before standalone epilogue — each opens its own batch
        self._close_batch(batch)

        # Emit epilogue nodes that couldn't be fused (incompatible dimensions)
        for en in epilogue_standalone:
            self._emit_node_standalone(en, group)

    def _emit_prologue_load(self, tiles_var, n_tiles, tile_par, tile_free,
                             chain, externals, par_var, par_dim,
                             free_var, free_dim, batch, side):
        """Load tiles with prologue chain computation.

        For each tile: load external inputs → compute chain → store in tiles array.
        """
        idx_var = f"i_{side}"
        pos_var = f"{side}_pos"

        self._p_loop_n(idx_var, n_tiles)
        if side == "lhs":
            self._line(f"{pos_var} = m_start + {idx_var} * {tile_par}")
        else:
            self._line(f"{pos_var} = k_start + {idx_var} * {tile_par}")

        # Load external inputs
        ext_vars = {}
        for ext in externals:
            if ext.op_type == OpType.CONSTANT:
                ext_vars[ext.id] = repr(float(ext.params.get('value', 0)))
                continue
            var = f"t_ext_{ext.id}_{side}"
            buf = self._buf(ext)
            s = ext.shape
            if len(s) >= 2:
                r, c = s[-2], s[-1]
                ebp = self._bp(batch, s)
                re = self._sx(pos_var, tile_par, r, par_dim)
                ce = self._sx(free_var, tile_free, c, free_dim)
                self._p_load(var, buf, f"{ebp}{re}, {ce}")
                if r == 1 and tile_par > 1:
                    self._line(f"{var} = nl.broadcast_to({var}, "
                               f"shape=({tile_par}, {tile_free}))")
            elif len(s) == 1:
                # 1D broadcast
                if s[0] == free_dim:
                    self._p_load(var, buf, f"0:1, {free_var}:{free_var}+{tile_free}")
                    self._line(f"{var} = nl.broadcast_to({var}, "
                               f"shape=({tile_par}, {tile_free}))")
                elif s[0] == par_dim:
                    self._p_load(var, buf, f"0:1, {pos_var}:{pos_var}+{tile_par}")
                else:
                    self._p_load(var, buf, f"0:1, 0:{s[0]}")
            ext_vars[ext.id] = var

        # Compute chain
        chain_vars = {}
        for cn in chain:
            entry = COMPUTE_TABLE.get(cn.op_type)
            if entry is None:
                continue
            num_inputs, tmpl = entry
            ivars = []
            for inp in cn.inputs[:num_inputs]:
                if inp.id in chain_vars:
                    ivars.append(chain_vars[inp.id])
                elif inp.op_type == OpType.CONSTANT:
                    ivars.append(repr(float(inp.params.get('value', 0))))
                elif inp.id in ext_vars:
                    ivars.append(ext_vars[inp.id])
                else:
                    ivars.append(ext_vars.get(inp.id, "0"))
            rv = f"v_chain_{cn.id}"
            self._p_compute(rv, tmpl, ivars)
            chain_vars[cn.id] = rv

        # Store chain result in tiles array
        final_var = chain_vars.get(chain[-1].id, "0") if chain else "0"
        self._line(f"{tiles_var}[{idx_var}] = {final_var}")

        self._out()  # i_side

    # =================================================================
    # SPATIAL GROUP (elementwise with SBUF fusion)
    # =================================================================

    def _emit_group_spatial(self, group, graph, schedule, group_topo,
                            ext_output_ids):
        """Spatial pattern: shared M×N tiled loop, fused SBUF intermediates.

        All compute nodes in the group share ONE loop nest.
        Fused intermediates stay as SBUF variables — zero HBM round-trips.
        Only external outputs are stored to HBM.
        """
        out_shape = (group.external_outputs[0].shape
                     if group.external_outputs else
                     max((n.shape for n in group_topo), key=len, default=()))
        if len(out_shape) < 2:
            for n in group_topo:
                self._emit_node_standalone(n, group)
            return

        # Non-final-dim TRANSPOSE needs different loop structure — fall back
        for n in group_topo:
            tdims = n.params.get('transpose_dims') if n.op_type in INPUT_COORD_SWAP else None
            if tdims and (tdims[0] < len(n.shape) - 2 or tdims[1] < len(n.shape) - 2):
                for gn in group_topo:
                    self._emit_node_standalone(gn, group)
                return

        M, N = out_shape[-2], out_shape[-1]

        # Tile constraints: use the tightest constraint across all nodes
        max_par = PMAX
        max_free = TILE_N
        for n in group_topo:
            tc = TILE_CONSTRAINTS.get(n.op_type)
            if tc:
                max_par = min(max_par, tc[0])
                max_free = min(max_free, tc[1])
        tile_m = self._find_tile(M, max_par)
        tile_n = self._find_tile(N, max_free)

        batch = self._open_batch(out_shape[:-2])
        self._p_loop("i_m", 0, M, tile_m)
        self._p_loop("i_n", 0, N, tile_n)

        # Process all nodes in topo order, keeping results in SBUF
        gvar = {}  # node_id → SBUF variable name
        loaded = {}  # (inp_id, is_swap) → variable name for external input loads

        for node in group_topo:
            entry = COMPUTE_TABLE.get(node.op_type)
            if entry is None:
                continue
            num_inputs, template = entry
            is_swap = node.op_type in INPUT_COORD_SWAP

            ivars = []
            for inp in node.inputs[:num_inputs]:
                if inp.op_type == OpType.CONSTANT:
                    ivars.append(repr(float(inp.params.get('value', 0))))
                elif inp.id in gvar:
                    # Fused intermediate — use SBUF variable directly
                    ivars.append(gvar[inp.id])
                elif (inp.id, is_swap) in loaded:
                    # Already loaded this external input with same coord mapping
                    ivars.append(loaded[(inp.id, is_swap)])
                else:
                    # External input — load from HBM
                    var = f"t_{inp.id}_{node.id}"
                    buf = self._buf(inp)
                    s = inp.shape
                    if len(s) >= 2:
                        r, c = s[-2], s[-1]
                        ibp = self._bp(batch, s)
                        if is_swap:
                            re = self._sx("i_n", tile_n, r, N)
                            ce = self._sx("i_m", tile_m, c, M)
                        else:
                            re = self._sx("i_m", tile_m, r, M)
                            ce = self._sx("i_n", tile_n, c, N)
                        self._p_load(var, buf, f"{ibp}{re}, {ce}")
                        if not is_swap and r == 1 and tile_m > 1:
                            self._line(f"{var} = nl.broadcast_to({var}, "
                                       f"shape=({tile_m}, {tile_n}))")
                    elif len(s) == 1:
                        self._load_1d(var, buf, s[0], M, N, tile_m, tile_n)
                    else:
                        var = "0"
                    loaded[(inp.id, is_swap)] = var
                    ivars.append(var)

            rv = f"v_{node.id}"
            self._p_compute(rv, template, ivars)
            gvar[node.id] = rv

        # Store only external outputs
        for out_node in group.external_outputs:
            if out_node.id in gvar and out_node.id in self.hbm_bufs:
                obp = self._bp(batch, out_node.shape)
                self._p_store(self.hbm_bufs[out_node.id],
                              f"{obp}i_m:i_m+{tile_m}, i_n:i_n+{tile_n}",
                              gvar[out_node.id])

        self._out()  # i_n
        self._out()  # i_m
        self._line()
        self._close_batch(batch)

    # =================================================================
    # STRUCTURAL+COMPUTE FUSION (SLICE/CONCAT + elementwise)
    # =================================================================

    def _emit_group_structural_fused(self, group, graph, group_topo,
                                      ext_output_ids):
        """Fused emission for groups with SLICE/CONCAT + elementwise ops.

        SLICE → resolved as load offset (no separate copy)
        CONCAT → drives section-based emission (one loop per section)
        Compute ops → inline spatial using COMPUTE_TABLE
        TRANSPOSE → emitted standalone after fused section loops

        Replaces N standalone loops with K section loops (K = CONCAT arity),
        keeping all intermediates in SBUF and reducing loop nests and HBM
        buffers for patterns such as RoPE.
        """
        group_ids = {n.id for n in group.nodes}

        # 1. Build SLICE alias map: slice_id -> (source_node, axis, offset)
        slice_alias = {}
        for n in group_topo:
            if n.op_type == OpType.SLICE:
                spec = n.params.get('slice_spec')
                if spec:
                    axis, start, end = spec
                    ndim_src = len(n.inputs[0].shape)
                    if axis < 0:
                        axis = ndim_src + axis
                    slice_alias[n.id] = (n.inputs[0], axis, start)

        # 2. Find CONCAT node
        concat_node = None
        for n in group_topo:
            if n.op_type == OpType.CONCAT:
                concat_node = n
                break

        if not concat_node:
            for n in group_topo:
                self._emit_node_standalone(n, group)
            return

        concat_idx = group_topo.index(concat_node)

        # 3. Separate pre-CONCAT, post-CONCAT compute, and post-structural
        pre_concat_nodes = group_topo[:concat_idx]
        post_concat_nodes = group_topo[concat_idx + 1:]
        post_compute = [n for n in post_concat_nodes
                        if n.op_type in COMPUTE_TABLE
                        and n.op_type != OpType.TRANSPOSE]
        post_structural = [n for n in post_concat_nodes
                           if (n.op_type in STRUCTURAL_OPS
                               and n.op_type != OpType.VIEW)
                           or n.op_type == OpType.TRANSPOSE]

        # 4. Determine output dimensions
        final_compute = post_compute[-1] if post_compute else concat_node
        out_shape = final_compute.shape
        if len(out_shape) < 2:
            for n in group_topo:
                self._emit_node_standalone(n, group)
            return
        M = out_shape[-2]
        N_total = out_shape[-1]
        tile_m = self._find_tile(M, PMAX)

        # 5. Determine CONCAT axis (only last-axis supported)
        concat_dim = concat_node.params.get('axis', -1)
        ndim = len(concat_node.shape)
        if concat_dim < 0:
            concat_dim = ndim + concat_dim

        if concat_dim != ndim - 1:
            for n in group_topo:
                if n.op_type in STRUCTURAL_OPS and n.op_type != OpType.VIEW:
                    self._emit_structural(n)
                else:
                    self._emit_node_standalone(n, group)
            return

        # 6. Detect VIEW→TRANSPOSE (and REPEAT_INTERLEAVE→TRANSPOSE→VIEW)
        # nodes that will be resolved as preloaded strided accesses.
        # Must be detected before _trace_section_ops so they're excluded.
        transpose_resolved_ids = set()
        # repeat_resolved: REPEAT_INTERLEAVE nodes wrapping resolved TRANSPOSEs
        # Maps node_id → (transpose_node, repeat_factor)
        repeat_resolved = {}
        for n in pre_concat_nodes:
            if n.op_type != OpType.TRANSPOSE:
                continue
            t_inp = n.inputs[0]
            tdims = n.params.get('transpose_dims')
            if not tdims:
                continue
            if (t_inp.op_type == OpType.VIEW and t_inp.inputs
                    and len(t_inp.inputs[0].shape) < len(t_inp.shape)):
                orig = t_inp.inputs[0]
                view_shape = t_inp.shape
                if (orig.shape[:-1] == view_shape[:len(orig.shape) - 1]
                        and len(view_shape) >= 2
                        and view_shape[-2] * view_shape[-1] == orig.shape[-1]):
                    transpose_resolved_ids.add(n.id)

        # Detect REPEAT_INTERLEAVE wrapping a resolved TRANSPOSE (GQA pattern:
        # matmul → VIEW → TRANSPOSE → REPEAT_INTERLEAVE → SLICE → RoPE)
        for n in pre_concat_nodes:
            if n.op_type != OpType.REPEAT_INTERLEAVE:
                continue
            ri_inp = n.inputs[0]
            if ri_inp.id in transpose_resolved_ids:
                for ax in range(len(n.shape)):
                    if n.shape[ax] != ri_inp.shape[ax]:
                        repeat_factor = n.shape[ax] // ri_inp.shape[ax]
                        repeat_resolved[n.id] = (ri_inp, repeat_factor)
                        break

        # 6b. Build pre-CONCAT compute chains per section
        pre_compute_ids = {n.id for n in pre_concat_nodes
                           if n.op_type in COMPUTE_TABLE}

        def _trace_section_ops(root_id):
            """Trace backward from root to find pre-CONCAT compute ops."""
            visited = set()
            stack = [root_id]
            while stack:
                nid = stack.pop()
                if nid in visited:
                    continue
                visited.add(nid)
                for n in pre_concat_nodes:
                    if n.id == nid:
                        for inp in n.inputs:
                            if inp.id in pre_compute_ids or inp.id in slice_alias:
                                stack.append(inp.id)
            return [n for n in pre_concat_nodes
                    if n.id in visited
                    and n.op_type in COMPUTE_TABLE
                    and n.id not in transpose_resolved_ids]

        # 6c. Identify "floating" pre-CONCAT compute ops — those NOT
        # reachable from any CONCAT section but consumed by post-CONCAT ops.
        # Example: in RoPE, x*cos has full-size inputs and is not
        # section-specific; it is computed per section with section-offset
        # loading.
        all_section_ids = set()
        for ci in concat_node.inputs:
            traced = _trace_section_ops(ci.id)
            all_section_ids.update(n.id for n in traced)

        consumed_by_post = set()
        worklist = list(post_compute)
        while worklist:
            n = worklist.pop()
            for inp in n.inputs:
                if inp.id in pre_compute_ids and inp.id not in consumed_by_post:
                    consumed_by_post.add(inp.id)
                    for pn in pre_concat_nodes:
                        if pn.id == inp.id:
                            worklist.append(pn)

        floating_pre = [n for n in pre_concat_nodes
                        if n.id in consumed_by_post
                        and n.id not in all_section_ids
                        and n.id not in transpose_resolved_ids
                        and n.op_type in COMPUTE_TABLE]

        # 7. Emit section loops
        # Check if all sections fit in single tiles (enables merged M loop
        # with pre-loaded shared inputs — eliminates redundant HBM reads)
        all_sections_flat = all(
            ci.shape[-1] <= TILE_N for ci in concat_node.inputs)

        # 7a. Scan pre-loadable sources (before batch loops for hoisting)
        preload_srcs = {}
        _hoisted = {}
        if all_sections_flat and len(concat_node.inputs) > 1:
            compute_ids = {n.id for n in group_topo if n.op_type in COMPUTE_TABLE}
            for _ci in concat_node.inputs:
                _pc = _trace_section_ops(_ci.id)
                _cc = floating_pre + _pc + post_compute
                for _nd in _cc:
                    _ent = COMPUTE_TABLE.get(_nd.op_type)
                    if not _ent:
                        continue
                    for _inp in _nd.inputs[:_ent[0]]:
                        if _inp.op_type == OpType.CONSTANT:
                            continue
                        if _inp.id in slice_alias:
                            _src = slice_alias[_inp.id][0]
                            if len(_src.shape) >= 2:
                                preload_srcs[_src.id] = _src
                        elif (len(_inp.shape) >= 2
                              and _inp.shape[-1] == N_total
                              and N_total != _ci.shape[-1]
                              and _inp.id not in compute_ids
                              and _inp.op_type not in STRUCTURAL_OPS):
                            preload_srcs[_inp.id] = _inp
                # Also check CONCAT input itself (SLICE with no pre_chain)
                if _ci.id in slice_alias and not _pc:
                    _src = slice_alias[_ci.id][0]
                    if len(_src.shape) >= 2:
                        preload_srcs[_src.id] = _src

            # Remove TRANSPOSE-resolved and REPEAT_INTERLEAVE-resolved nodes
            # from preload_srcs — they'll be preloaded via strided access
            resolved_ids = transpose_resolved_ids | set(repeat_resolved.keys())
            if resolved_ids:
                preload_srcs = {sid: sn for sid, sn in preload_srcs.items()
                                if sid not in resolved_ids}

            # Hoist batch-invariant sources into SBUF arrays before batch loops
            out_n_batch = len(out_shape) - 2
            batch_inv = {sid: sn for sid, sn in preload_srcs.items()
                         if len(sn.shape) - 2 < out_n_batch}
            total_batch = 1
            for bs in out_shape[:-2]:
                total_batch *= bs
            n_m_tiles = M // tile_m if tile_m > 0 else 0

            if batch_inv and total_batch > 1 and n_m_tiles > 0:
                hoist_bytes = sum(
                    n_m_tiles * tile_m * sn.shape[-1] * 2
                    for sn in batch_inv.values())
                if hoist_bytes <= SBUF_BUDGET // 3:
                    # When outer batch loop is active, redirect pre-loads
                    # to pre-batch buffer so they go before the batch loop.
                    use_pre_batch = self._outer_batch is not None
                    if use_pre_batch:
                        saved_lines = self.lines
                        saved_indent = self.indent
                        self.lines = self._pre_batch_lines
                        self.indent = saved_indent - len(self._outer_batch)
                    for src_id, src_node in batch_inv.items():
                        if src_id in self._global_hoisted:
                            _hoisted[src_id] = self._global_hoisted[src_id]
                            continue  # already hoisted by a previous group
                        arr_var = f"pre_arr_{src_id}"
                        s = src_node.shape
                        n_col = s[-1]
                        self._line(
                            f"{arr_var} = nl.ndarray(({n_m_tiles}, "
                            f"nl.par_dim({tile_m}), {n_col}), "
                            f"dtype=nl.float16, buffer=nl.sbuf)")
                        self._p_loop_n("i_pre", n_m_tiles)
                        buf = self._buf(src_node)
                        self._line(
                            f"{arr_var}[i_pre] = nl.load("
                            f"{buf}[i_pre * {tile_m}:i_pre * {tile_m} + {tile_m}, "
                            f"0:{n_col}])")
                        self._out()
                        _hoisted[src_id] = (arr_var, n_col)
                        self._global_hoisted[src_id] = (arr_var, n_col)
                    if use_pre_batch:
                        self.lines = saved_lines
                        self.indent = saved_indent

        batch = self._open_batch(out_shape[:-2])

        if all_sections_flat and len(concat_node.inputs) > 1:
            # === MERGED PATH: single M loop, pre-load shared inputs ===

            # 7b. Open single M loop
            if _hoisted:
                n_m_tiles = M // tile_m
                self._p_loop_n("i_m_tile", n_m_tiles)
                self._line(f"i_m = i_m_tile * {tile_m}")
            else:
                self._p_loop("i_m", 0, M, tile_m)

            # 7c. Pre-load shared sources into SBUF
            preloaded = {}  # src_node_id -> (variable_name, last_dim)
            for src_id, src_node in preload_srcs.items():
                if src_id in _hoisted:
                    arr_var, last_dim = _hoisted[src_id]
                    var = f"pre_{src_id}"
                    self._line(f"{var} = {arr_var}[i_m_tile]")
                    preloaded[src_id] = (var, last_dim)
                else:
                    var = f"pre_{src_id}"
                    buf = self._buf(src_node)
                    s = src_node.shape
                    ibp = self._bp(batch, s)
                    re = self._sx("i_m", tile_m, s[-2], M)
                    self._p_load(var, buf, f"{ibp}{re}, 0:{s[-1]}")
                    preloaded[src_id] = (var, s[-1])

            # 7c2. Resolve TRANSPOSE nodes: preload from original buffer
            # via strided access (VIEW→TRANSPOSE pattern)
            # Skip TRANSPOSEs that are consumed by repeat_resolved nodes
            # (those are handled by step 7c3 with repeat factor)
            repeat_consumed_transpose_ids = {t.id for t, _ in repeat_resolved.values()}
            for t_node in pre_concat_nodes:
                if t_node.op_type != OpType.TRANSPOSE:
                    continue
                if t_node.id in preloaded:
                    continue
                if t_node.id in repeat_consumed_transpose_ids:
                    continue
                t_inp = t_node.inputs[0]
                tdims = t_node.params.get('transpose_dims')
                if not tdims:
                    continue
                d0, d1 = tdims
                # VIEW→TRANSPOSE: VIEW splits last dim into (G, H),
                # TRANSPOSE swaps a batch dim with G
                if (t_inp.op_type == OpType.VIEW and t_inp.inputs
                        and len(t_inp.inputs[0].shape) < len(t_inp.shape)):
                    orig = t_inp.inputs[0]
                    orig_shape = orig.shape
                    view_shape = t_inp.shape
                    if (orig_shape[:-1] == view_shape[:len(orig_shape) - 1]
                            and len(view_shape) >= 2
                            and view_shape[-2] * view_shape[-1] == orig_shape[-1]):
                        H = view_shape[-1]
                        g_dim_in_view = len(view_shape) - 2
                        if d1 == g_dim_in_view:
                            g_dim_in_output = d0
                        elif d0 == g_dim_in_view:
                            g_dim_in_output = d1
                        else:
                            continue
                        if g_dim_in_output >= len(batch):
                            continue
                        g_var = batch[g_dim_in_output]
                        # Build source batch prefix (excluding g_var)
                        orig_n_batch = len(orig_shape) - 2
                        src_parts = []
                        for bv in batch:
                            if bv == g_var:
                                continue
                            src_parts.append(bv)
                            if len(src_parts) >= orig_n_batch:
                                break
                        src_bp = (", ".join(src_parts) + ", ") if src_parts else ""
                        var = f"t_pre_{t_node.id}"
                        buf = self._buf(orig)
                        re = self._sx("i_m", tile_m, orig_shape[-2], M)
                        self._p_load(var, buf,
                                     f"{src_bp}{re}, "
                                     f"{g_var}*{H}:{g_var}*{H}+{H}")
                        preloaded[t_node.id] = (var, H)

            # 7c3. Resolve REPEAT_INTERLEAVE → TRANSPOSE → VIEW chains
            # (GQA pattern: K/V have fewer heads, repeated to match Q heads)
            for ri_node_id, (t_node, rfactor) in repeat_resolved.items():
                if ri_node_id in preloaded:
                    continue
                # t_node is the resolved TRANSPOSE, trace to original buffer
                t_inp = t_node.inputs[0]
                tdims = t_node.params.get('transpose_dims')
                if not tdims or t_inp.op_type != OpType.VIEW or not t_inp.inputs:
                    continue
                d0, d1 = tdims
                orig = t_inp.inputs[0]
                view_shape = t_inp.shape
                H = view_shape[-1]
                g_dim_in_view = len(view_shape) - 2
                if d1 == g_dim_in_view:
                    g_dim_in_output = d0
                elif d0 == g_dim_in_view:
                    g_dim_in_output = d1
                else:
                    continue
                if g_dim_in_output >= len(batch):
                    continue
                g_var = batch[g_dim_in_output]
                orig_n_batch = len(orig.shape) - 2
                src_parts = []
                for bv in batch:
                    if bv == g_var:
                        continue
                    src_parts.append(bv)
                    if len(src_parts) >= orig_n_batch:
                        break
                src_bp = (", ".join(src_parts) + ", ") if src_parts else ""
                var = f"t_pre_{ri_node_id}"
                buf = self._buf(orig)
                re = self._sx("i_m", tile_m, orig.shape[-2], M)
                # Apply repeat factor: g_var // rfactor maps repeated head
                # back to original head index
                g_expr = f"{g_var}//{rfactor}" if rfactor > 1 else g_var
                self._p_load(var, buf,
                             f"{src_bp}{re}, "
                             f"{g_expr}*{H}:{g_expr}*{H}+{H}")
                preloaded[ri_node_id] = (var, H)

            # 7d. Wide-store optimization: when all sections tile the full
            # output width within SBUF limits, buffer results and emit one
            # wide DMA store instead of multiple narrow stores per section.
            # This is a generic DMA coalescing optimization.
            wide_store_bufs = {}  # out_node_id -> (var_name, out_node)
            post_structural_ids = {n.id for n in post_structural}
            if N_total <= TILE_N:
                # Identify output nodes that will be stored per-section
                for out_node in list(group.external_outputs) + [final_compute]:
                    if (out_node.id in self.hbm_bufs
                            and out_node.id not in wide_store_bufs
                            and out_node.id not in post_structural_ids):
                        o_shape = out_node.shape
                        if len(o_shape) >= 2 and o_shape[-1] == N_total:
                            rvar = f"result_acc_{out_node.id}"
                            self._line(
                                f"{rvar} = nl.ndarray("
                                f"(nl.par_dim({tile_m}), {N_total}), "
                                f"dtype=nl.float16, buffer=nl.sbuf)")
                            wide_store_bufs[out_node.id] = (rvar, out_node)

            # 7d2. Emit sections inline within the single M loop
            n_offset = 0
            for sec_idx, concat_inp in enumerate(concat_node.inputs):
                sec_n = concat_inp.shape[-1]

                pre_chain = _trace_section_ops(concat_inp.id)
                compute_chain = floating_pre + pre_chain + post_compute

                gvar = {}

                # Handle CONCAT input that's a SLICE with no pre-chain
                if concat_inp.id in slice_alias and not pre_chain:
                    src_node, axis, offset = slice_alias[concat_inp.id]
                    var = f"t_sec{sec_idx}_src"
                    if src_node.id in preloaded:
                        pvar, _ = preloaded[src_node.id]
                        if axis == ndim - 1:
                            self._line(f"{var} = {pvar}"
                                       f"[:, {offset}:{offset + sec_n}]")
                        else:
                            self._line(f"{var} = {pvar}"
                                       f"[{offset}:{offset + tile_m}, :]")
                    else:
                        buf = self._buf(src_node)
                        s = src_node.shape
                        ibp = self._bp(batch, s)
                        if axis == ndim - 1:
                            re = self._sx("i_m", tile_m, s[-2], M)
                            self._p_load(var, buf,
                                         f"{ibp}{re}, {offset}:{offset + sec_n}")
                        elif axis == ndim - 2:
                            self._p_load(var, buf,
                                         f"{ibp}{offset}+i_m:{offset}+i_m+{tile_m}, 0:{sec_n}")
                    gvar[concat_inp.id] = var
                    gvar[concat_node.id] = var
                elif not pre_chain:
                    # CONCAT input is an external buffer — load directly
                    var = f"t_sec{sec_idx}_src"
                    s = concat_inp.shape
                    if len(s) >= 2:
                        buf = self._buf(concat_inp)
                        ibp = self._bp(batch, s)
                        re = self._sx("i_m", tile_m, s[-2], M)
                        self._p_load(var, buf,
                                     f"{ibp}{re}, 0:{s[-1]}")
                    gvar[concat_inp.id] = var
                    gvar[concat_node.id] = var

                for node in compute_chain:
                    entry = COMPUTE_TABLE.get(node.op_type)
                    if entry is None:
                        continue
                    num_inputs, template = entry
                    is_swap = node.op_type in INPUT_COORD_SWAP

                    ivars = []
                    for inp in node.inputs[:num_inputs]:
                        if inp.op_type == OpType.CONSTANT:
                            ivars.append(repr(float(inp.params.get('value', 0))))
                        elif inp.id in gvar:
                            ivars.append(gvar[inp.id])
                        elif inp.id == concat_node.id:
                            if pre_chain:
                                ivars.append(gvar.get(pre_chain[-1].id, "0"))
                            else:
                                ivars.append(gvar.get(concat_inp.id, "0"))
                        elif inp.id in slice_alias:
                            src_node, axis, offset = slice_alias[inp.id]
                            var = f"t_{inp.id}_{node.id}_s{sec_idx}"
                            if src_node.id in preloaded:
                                pvar, _ = preloaded[src_node.id]
                                if axis == ndim - 1:
                                    self._line(f"{var} = {pvar}"
                                               f"[:, {offset}:{offset + sec_n}]")
                                else:
                                    self._line(f"{var} = {pvar}"
                                               f"[{offset}:{offset + tile_m}, :]")
                            else:
                                buf = self._buf(src_node)
                                s = src_node.shape
                                ibp = self._bp(batch, s)
                                if axis == ndim - 1:
                                    re = self._sx("i_m", tile_m, s[-2], M)
                                    self._p_load(var, buf,
                                                 f"{ibp}{re}, {offset}:{offset + sec_n}")
                                elif axis == ndim - 2:
                                    self._p_load(var, buf,
                                                 f"{ibp}{offset}+i_m:{offset}+i_m+{tile_m}, 0:{sec_n}")
                            gvar[inp.id] = var
                            ivars.append(var)
                        else:
                            var = f"t_{inp.id}_{node.id}_s{sec_idx}"
                            buf = self._buf(inp)
                            s = inp.shape
                            if len(s) >= 2:
                                r, c = s[-2], s[-1]
                                if inp.id in preloaded:
                                    pvar, _ = preloaded[inp.id]
                                    if c == N_total and c != sec_n:
                                        self._line(f"{var} = {pvar}"
                                                   f"[:, {n_offset}:{n_offset + sec_n}]")
                                    else:
                                        self._line(f"{var} = {pvar}")
                                else:
                                    ibp = self._bp(batch, s)
                                    re = self._sx("i_m", tile_m, r, M)
                                    if c == N_total and c != sec_n:
                                        ce = f"{n_offset}:{n_offset + sec_n}"
                                    else:
                                        ce = f"0:{c}"
                                    if is_swap:
                                        re, ce = ce, re
                                    self._p_load(var, buf, f"{ibp}{re}, {ce}")
                                    if not is_swap and r == 1 and tile_m > 1:
                                        self._line(
                                            f"{var} = nl.broadcast_to({var}, "
                                            f"shape=({tile_m}, {sec_n}))")
                            elif len(s) == 1:
                                if inp.id in preloaded:
                                    pvar, _ = preloaded[inp.id]
                                    self._line(f"{var} = {pvar}"
                                               f"[:, {n_offset}:{n_offset + sec_n}]")
                                elif s[0] == N_total and s[0] != sec_n:
                                    self._p_load(
                                        var, buf,
                                        f"0:1, {n_offset}:{n_offset + sec_n}")
                                    self._line(
                                        f"{var} = nl.broadcast_to({var}, "
                                        f"shape=({tile_m}, {sec_n}))")
                                else:
                                    self._load_1d(var, buf, s[0], M, sec_n,
                                                  tile_m, sec_n)
                            else:
                                var = "0"
                            ivars.append(var)

                    rv = f"v_{node.id}_s{sec_idx}"
                    self._p_compute(rv, template, ivars)
                    gvar[node.id] = rv

                    if node in pre_chain and node.id == concat_inp.id:
                        gvar[concat_node.id] = rv

                # Map last pre-chain result as CONCAT value if needed
                if pre_chain and concat_node.id not in gvar:
                    gvar[concat_node.id] = gvar.get(pre_chain[-1].id, "0")

                # Buffer or store external output(s) with section offset
                stored = set()
                for out_node in list(group.external_outputs) + [final_compute]:
                    if out_node.id in stored:
                        continue
                    if out_node.id not in gvar or out_node.id not in self.hbm_bufs:
                        continue
                    if out_node.id in wide_store_bufs:
                        # Buffer into result_acc for deferred wide store
                        rvar, _ = wide_store_bufs[out_node.id]
                        self._line(
                            f"{rvar}[:, {n_offset}:{n_offset + sec_n}] = "
                            f"{gvar[out_node.id]}")
                    else:
                        obp = self._bp(batch, out_node.shape)
                        o_shape = out_node.shape
                        if len(o_shape) >= 2 and o_shape[-1] == N_total:
                            self._p_store(
                                self.hbm_bufs[out_node.id],
                                f"{obp}i_m:i_m+{tile_m}, "
                                f"{n_offset}:{n_offset + sec_n}",
                                gvar[out_node.id])
                        else:
                            self._p_store(
                                self.hbm_bufs[out_node.id],
                                f"{obp}i_m:i_m+{tile_m}, 0:{sec_n}",
                                gvar[out_node.id])
                    stored.add(out_node.id)

                n_offset += sec_n

            # Emit deferred wide stores (one full-width store per output)
            for out_id, (rvar, out_node) in wide_store_bufs.items():
                obp = self._bp(batch, out_node.shape)
                self._p_store(
                    self.hbm_bufs[out_id],
                    f"{obp}i_m:i_m+{tile_m}, 0:{N_total}",
                    rvar)

            self._out()  # i_m
            self._line()
            self._close_batch(batch)

            # Emit post-structural ops (TRANSPOSE etc.) standalone
            for n in post_structural:
                if n.op_type == OpType.TRANSPOSE:
                    self._emit_node_standalone(n, group)
                else:
                    self._emit_structural(n)
            return

        # === FALLBACK: separate M loop per section ===
        n_offset = 0

        for sec_idx, concat_inp in enumerate(concat_node.inputs):
            sec_n = concat_inp.shape[-1]
            tile_n = self._find_tile(sec_n, TILE_N)

            pre_chain = _trace_section_ops(concat_inp.id)
            compute_chain = floating_pre + pre_chain + post_compute

            self._p_loop("i_m", 0, M, tile_m)
            self._p_loop("i_n", 0, sec_n, tile_n)

            gvar = {}

            # If CONCAT input is a SLICE with no pre-chain, load directly
            if concat_inp.id in slice_alias and not pre_chain:
                src_node, axis, offset = slice_alias[concat_inp.id]
                var = f"t_sec{sec_idx}_src"
                buf = self._buf(src_node)
                s = src_node.shape
                if len(s) >= 2:
                    ibp = self._bp(batch, s)
                    if axis == ndim - 1:
                        re = self._sx("i_m", tile_m, s[-2], M)
                        self._p_load(var, buf,
                                     f"{ibp}{re}, {offset}+i_n:{offset}+i_n+{tile_n}")
                    elif axis == ndim - 2:
                        ce = self._sx("i_n", tile_n, s[-1], sec_n)
                        self._p_load(var, buf,
                                     f"{ibp}{offset}+i_m:{offset}+i_m+{tile_m}, {ce}")
                gvar[concat_inp.id] = var
                gvar[concat_node.id] = var
            elif not pre_chain:
                # CONCAT input is an external buffer — load directly
                var = f"t_sec{sec_idx}_src"
                s = concat_inp.shape
                if len(s) >= 2:
                    buf = self._buf(concat_inp)
                    ibp = self._bp(batch, s)
                    re = self._sx("i_m", tile_m, s[-2], M)
                    ce = self._sx("i_n", tile_n, s[-1], sec_n)
                    self._p_load(var, buf, f"{ibp}{re}, {ce}")
                gvar[concat_inp.id] = var
                gvar[concat_node.id] = var

            for node in compute_chain:
                entry = COMPUTE_TABLE.get(node.op_type)
                if entry is None:
                    continue
                num_inputs, template = entry
                is_swap = node.op_type in INPUT_COORD_SWAP

                ivars = []
                for inp in node.inputs[:num_inputs]:
                    if inp.op_type == OpType.CONSTANT:
                        ivars.append(repr(float(inp.params.get('value', 0))))
                    elif inp.id in gvar:
                        ivars.append(gvar[inp.id])
                    elif inp.id == concat_node.id:
                        if pre_chain:
                            ivars.append(gvar.get(pre_chain[-1].id, "0"))
                        else:
                            ivars.append(gvar.get(concat_inp.id, "0"))
                    elif inp.id in slice_alias:
                        src_node, axis, offset = slice_alias[inp.id]
                        var = f"t_{inp.id}_{node.id}"
                        buf = self._buf(src_node)
                        s = src_node.shape
                        if len(s) >= 2:
                            ibp = self._bp(batch, s)
                            if axis == ndim - 1:
                                re = self._sx("i_m", tile_m, s[-2], M)
                                self._p_load(var, buf,
                                             f"{ibp}{re}, {offset}+i_n:{offset}+i_n+{tile_n}")
                            elif axis == ndim - 2:
                                ce = self._sx("i_n", tile_n, s[-1], sec_n)
                                self._p_load(var, buf,
                                             f"{ibp}{offset}+i_m:{offset}+i_m+{tile_m}, {ce}")
                        gvar[inp.id] = var
                        ivars.append(var)
                    else:
                        var = f"t_{inp.id}_{node.id}"
                        buf = self._buf(inp)
                        s = inp.shape
                        if len(s) >= 2:
                            r, c = s[-2], s[-1]
                            ibp = self._bp(batch, s)
                            re = self._sx("i_m", tile_m, r, M)
                            if c == N_total and c != sec_n:
                                ce = (f"{n_offset}+i_n:"
                                      f"{n_offset}+i_n+{tile_n}")
                            else:
                                ce = self._sx("i_n", tile_n, c, sec_n)
                            if is_swap:
                                re, ce = ce, re
                            self._p_load(var, buf, f"{ibp}{re}, {ce}")
                            if not is_swap and r == 1 and tile_m > 1:
                                self._line(
                                    f"{var} = nl.broadcast_to({var}, "
                                    f"shape=({tile_m}, {tile_n}))")
                        elif len(s) == 1:
                            if s[0] == N_total and s[0] != sec_n:
                                self._p_load(
                                    var, buf,
                                    f"0:1, {n_offset}+i_n:"
                                    f"{n_offset}+i_n+{tile_n}")
                                self._line(
                                    f"{var} = nl.broadcast_to({var}, "
                                    f"shape=({tile_m}, {tile_n}))")
                            else:
                                self._load_1d(var, buf, s[0], M, sec_n,
                                              tile_m, tile_n)
                        else:
                            var = "0"
                        ivars.append(var)

                rv = f"v_{node.id}"
                self._p_compute(rv, template, ivars)
                gvar[node.id] = rv

                if node in pre_chain and node.id == concat_inp.id:
                    gvar[concat_node.id] = rv

            # Map last pre-chain result as CONCAT value if needed
            if pre_chain and concat_node.id not in gvar:
                gvar[concat_node.id] = gvar.get(pre_chain[-1].id, "0")

            # Store external output(s) with section offset
            stored = set()
            for out_node in list(group.external_outputs) + [final_compute]:
                if out_node.id in stored:
                    continue
                if out_node.id not in gvar or out_node.id not in self.hbm_bufs:
                    continue
                obp = self._bp(batch, out_node.shape)
                o_shape = out_node.shape
                if len(o_shape) >= 2 and o_shape[-1] == N_total:
                    self._p_store(
                        self.hbm_bufs[out_node.id],
                        f"{obp}i_m:i_m+{tile_m}, "
                        f"{n_offset}+i_n:{n_offset}+i_n+{tile_n}",
                        gvar[out_node.id])
                else:
                    self._p_store(
                        self.hbm_bufs[out_node.id],
                        f"{obp}i_m:i_m+{tile_m}, i_n:i_n+{tile_n}",
                        gvar[out_node.id])
                stored.add(out_node.id)

            self._out()  # i_n
            self._out()  # i_m
            self._line()

            n_offset += sec_n

        self._close_batch(batch)

        # Emit post-structural ops (TRANSPOSE etc.) standalone
        for n in post_structural:
            if n.op_type == OpType.TRANSPOSE:
                self._emit_node_standalone(n, group)
            else:
                self._emit_structural(n)

    # =================================================================
    # PROLOGUE CHAIN FUSED EMISSION (high-level, single M-loop)
    # =================================================================

    def _emit_merged_prologue_chains(self, chains_info, batch):
        """Emit multiple prologue chains merged into ONE M-loop with ISA fusion.

        Uses nisa.activation_reduce + tensor_scalar + rsqrt + scalar_tensor_tensor
        for reduction chains. All chains with
        the same M-dimension are interleaved in a single loop.

        Args:
            chains_info: List of (rc_config, rc_output, rc_remaining, chain_nodes)
            batch: Current batch context (loop variables)
        """
        if not chains_info:
            return

        # Find M dimension (should be same for all chains)
        first_cfg = chains_info[0][0]
        first_orig = first_cfg['original_input']
        M = first_orig.shape[-2] if len(first_orig.shape) >= 2 else 1
        tile_m = self._find_tile(M, PMAX)

        self._p_loop("pc_m", 0, M, tile_m)

        # Process each chain within the same M-tile
        for ci, (_rc_cfg, _rc_out, _rc_rem, _rc_chain) in enumerate(chains_info):
            ar = _rc_cfg['ar_entry']
            pa = _rc_cfg['pa_entry']
            scale = _rc_cfg['scale_factor']
            eps = _rc_cfg['eps_value']
            orig = _rc_cfg['original_input']
            weight = _rc_cfg['weight_node']
            N_red = orig.shape[-1] if len(orig.shape) >= 2 else 1
            pfx = f"pc{ci}"

            orig_buf = self._buf(orig)
            ibp = self._bp(batch, orig.shape)

            # Load input tile
            self._line(f"{pfx}_tile = nl.load({orig_buf}[{ibp}"
                       f"pc_m:pc_m+{tile_m}, 0:{N_red}])")

            # Phase 1: activation_reduce (square + sum)
            self._line(f"{pfx}_sq = nl.zeros((nl.par_dim({tile_m}), 1), "
                       f"dtype=nl.float32, buffer=nl.sbuf)")
            self._line(f"_ = nisa.activation_reduce(op={ar['op']}, "
                       f"data={pfx}_tile, reduce_op={ar['reduce_op']}, "
                       f"reduce_res={pfx}_sq)")

            # Phase 2: mean + rsqrt
            self._line(f"{pfx}_ms = nisa.tensor_scalar(data={pfx}_sq, "
                       f"op0=np.multiply, operand0={scale})")
            self._line(f"{pfx}_rms = {pa['isa_op']}({pfx}_ms + {eps})")

            # Phase 3: normalize × weight via broadcast multiply
            self._line(f"{pfx}_rms_bc = nl.broadcast_to({pfx}_rms, "
                       f"shape=({tile_m}, {N_red}))")
            if weight is not None:
                w_buf = self._buf(weight)
                ws = weight.shape
                if len(ws) >= 2:
                    wbp = self._bp(batch, ws)
                    self._line(f"{pfx}_w = nl.load({w_buf}[{wbp}0:1, 0:{N_red}])")
                else:
                    self._line(f"{pfx}_w = nl.load({w_buf}[0:1, 0:{N_red}])")
                self._line(f"{pfx}_w_bc = nl.broadcast_to({pfx}_w, "
                           f"shape=({tile_m}, {N_red}))")
                self._line(f"{pfx}_normed = nl.copy({pfx}_tile * {pfx}_rms_bc "
                           f"* {pfx}_w_bc, dtype=nl.float16)")
            else:
                self._line(f"{pfx}_normed = nl.copy({pfx}_tile * {pfx}_rms_bc, "
                           f"dtype=nl.float16)")

            # Check if TRANSPOSE consumes the output inline
            _has_inline_transpose = any(
                rn.op_type == OpType.TRANSPOSE
                and rn.inputs and rn.inputs[0].id == _rc_out.id
                for rn in _rc_rem)

            # Store chain output (skip if TRANSPOSE consumes it inline)
            if not _has_inline_transpose:
                out_buf = self.hbm_bufs.get(_rc_out.id)
                if out_buf:
                    obp = self._bp(batch, _rc_out.shape)
                    self._p_store(out_buf,
                                  f"{obp}pc_m:pc_m+{tile_m}, 0:{N_red}",
                                  f"{pfx}_normed")

            # Emit TRANSPOSE inline (if present in remaining)
            for rn in _rc_rem:
                if rn.op_type == OpType.TRANSPOSE:
                    t_inp = rn.inputs[0] if rn.inputs else None
                    if t_inp and t_inp.id == _rc_out.id:
                        t_var = f"{pfx}_t"
                        self._line(f"{t_var} = nisa.nc_transpose({pfx}_normed)")
                        t_buf = self.hbm_bufs.get(rn.id)
                        if t_buf:
                            t_obp = self._bp(batch, rn.shape)
                            t_shape = rn.shape
                            self._p_store(t_buf,
                                          f"{t_obp}0:{t_shape[-2]}, "
                                          f"pc_m:pc_m+{tile_m}",
                                          t_var)
                    else:
                        self._emit_node_standalone_with_batch(rn, None, batch)

        self._out()  # pc_m
        self._line()

    def _emit_prologue_chain_fused(self, chain, batch, store_node):
        """Emit a prologue chain with all ops fused into one M-loop body.

        All ops stay in SBUF with no per-op HBM round-trips. Used when the
        chain's reduction dim fits in one tile (N_red <= PMAX), where
        high-level nl.* ops avoid the double load required by
        activation_reduce + scalar_tensor_tensor.
        """
        from ..ir.graph import REDUCTION_OPS

        # Find original input: first external input of the chain
        chain_ids = {n.id for n in chain}
        orig = None
        for n in chain:
            for inp in n.inputs:
                if inp.id not in chain_ids and inp.op_type != OpType.CONSTANT:
                    orig = inp
                    break
            if orig is not None:
                break
        if orig is None:
            return

        M = orig.shape[-2] if len(orig.shape) >= 2 else 1
        tile_m = self._find_tile(M, PMAX)
        out_buf = self.hbm_bufs.get(store_node.id)
        if not out_buf:
            return

        self._p_loop("pc_m", 0, M, tile_m)

        gvar = {}   # node_id → SBUF variable
        loaded = {}  # input_id → variable name

        for node in chain:
            entry = COMPUTE_TABLE.get(node.op_type)
            if entry is None:
                continue
            num_inputs, template = entry
            ivars = []
            for inp in node.inputs[:num_inputs]:
                if inp.op_type == OpType.CONSTANT:
                    ivars.append(repr(float(inp.params.get('value', 0))))
                elif inp.id in gvar:
                    ivars.append(gvar[inp.id])
                elif inp.id in loaded:
                    ivars.append(loaded[inp.id])
                else:
                    var = f"pc_{inp.id}"
                    buf = self._buf(inp)
                    s = inp.shape
                    bp_inp = self._bp(batch, s)
                    if len(s) >= 2:
                        re = self._sx("pc_m", tile_m, s[-2], M)
                        self._p_load(var, buf, f"{bp_inp}{re}, 0:{s[-1]}")
                        if s[-2] == 1 and tile_m > 1:
                            self._line(f"{var} = nl.broadcast_to({var}, "
                                       f"shape=({tile_m}, {s[-1]}))")
                    elif len(s) == 1:
                        self._p_load(var, buf, f"0:1, 0:{s[0]}")
                        if tile_m > 1:
                            self._line(f"{var} = nl.broadcast_to({var}, "
                                       f"shape=({tile_m}, {s[0]}))")
                    else:
                        var = "0"
                    loaded[inp.id] = var
                    ivars.append(var)
            rv = f"pcv_{node.id}"
            self._p_compute(rv, template, ivars)
            gvar[node.id] = rv

        # Store to HBM
        if store_node.id in gvar:
            obp = self._bp(batch, store_node.shape)
            re = self._sx("pc_m", tile_m, store_node.shape[-2], M)
            self._p_store(out_buf,
                          f"{obp}{re}, 0:{store_node.shape[-1]}",
                          gvar[store_node.id])

        self._out()  # pc_m
        self._line()

    # =================================================================
    # REDUCTION CHAIN (ISA-fused K-blocked reduction)
    # =================================================================

    def _detect_reduction_chain(self, pre_nodes, red_node, post_nodes, N_red):
        """Detect if a reduction group matches an ISA-fusible ReductionChain.

        Returns a config dict if the pattern matches, None otherwise.
        Pattern: pre-elementwise → reduction → scalar-post → large-dim-post
        where each stage maps to a fused ISA operation.
        """
        # Check pre-reduction: self-multiply pattern (x * x → square)
        # The MUL may be preceded by other elementwise ops (e.g., MEAN+SUB
        # for layernorm centering), so check the LAST pre_node.
        # But the MUL's input must NOT itself be a computed pre_node
        # (otherwise the factored prologue can't load it from HBM).
        pre_pattern = None
        pre_mul = pre_nodes[-1] if pre_nodes else None
        pre_ids = {n.id for n in pre_nodes}
        if (pre_mul is not None
                and pre_mul.op_type == OpType.MUL
                and len(pre_mul.inputs) >= 2
                and pre_mul.inputs[0].id == pre_mul.inputs[1].id
                and pre_mul.inputs[0].id not in pre_ids):
            pre_pattern = 'self_mul'

        if pre_pattern is None:
            return None

        ar_entry = ISA_ACTIVATION_REDUCE.get(pre_pattern)
        if ar_entry is None:
            return None

        # Split post-reduction into scalar chain (reduced dim) and large-dim chain
        post_scalar = []
        post_large = []
        for n in post_nodes:
            out_last = n.shape[-1] if len(n.shape) >= 2 else 1
            if out_last <= 1:
                post_scalar.append(n)
            else:
                post_large.append(n)

        # Require at least one post-large node (the normalize/weight op).
        # Without it, the chain is just a scalar reduction with no K-tiled
        # output phase, and the inversion (SQRT→RSQRT) would be incorrect.
        if not post_large:
            return None

        # Check if scalar chain matches ISA_POST_REDUCTION table
        post_scalar_key = tuple(n.op_type for n in post_scalar)
        pa_entry = ISA_POST_REDUCTION.get(post_scalar_key)
        if pa_entry is None:
            return None

        # Extract epsilon constant from the ADD node in scalar chain
        eps_value = 0.0
        for n in post_scalar:
            if n.op_type == OpType.ADD:
                for inp in n.inputs:
                    if inp.op_type == OpType.CONSTANT:
                        eps_value = float(inp.params.get('value', 0))

        # Compute scale factor: 1/N for MEAN (converts SUM→MEAN), 1.0 for SUM
        scale_factor = (1.0 / N_red) if red_node.op_type == OpType.MEAN else 1.0

        # Original input tensor (the x in x*x)
        original_input = pre_mul.inputs[0]

        # Find weight tensor in post-large chain (external input that isn't
        # the original data or any intermediate within the chain)
        chain_ids = ({n.id for n in pre_nodes} | {red_node.id}
                     | {n.id for n in post_scalar} | {n.id for n in post_large})
        weight_node = None
        for n in post_large:
            for inp in n.inputs:
                if (inp.id not in chain_ids
                        and inp.id != original_input.id
                        and inp.op_type != OpType.CONSTANT):
                    weight_node = inp

        return {
            'ar_entry': ar_entry,
            'pa_entry': pa_entry,
            'scale_factor': scale_factor,
            'eps_value': eps_value,
            'original_input': original_input,
            'weight_node': weight_node,
            'post_large': post_large,
        }

    def _detect_reduction_chain_in_prologue(self, chain):
        """Detect reduction chain pattern in a prologue chain.

        Returns (config, remaining_nodes) where config is the reduction chain
        config dict (or None), and remaining_nodes are nodes not part of the
        reduction chain (e.g., TRANSPOSE).
        """
        from ..ir.graph import REDUCTION_OPS

        # Find reduction node in chain
        red_node = None
        red_idx = -1
        for i, n in enumerate(chain):
            if n.op_type in REDUCTION_OPS:
                red_node = n
                red_idx = i
                break

        if red_node is None:
            return None, chain

        # Split into pre, red, post (exclude TRANSPOSE from post)
        pre_nodes = [n for n in chain[:red_idx] if n.op_type in COMPUTE_TABLE]
        post_nodes = []
        remaining = []
        for n in chain[red_idx + 1:]:
            if n.op_type == OpType.TRANSPOSE:
                remaining.append(n)
            elif n.op_type in COMPUTE_TABLE:
                post_nodes.append(n)

        # Get N_red from the reduction input shape
        inp0 = red_node.inputs[0]
        N_red = inp0.shape[-1] if len(inp0.shape) >= 2 else 1

        config = self._detect_reduction_chain(pre_nodes, red_node, post_nodes, N_red)
        if config:
            return config, remaining
        return None, chain

    def _emit_reduction_chain(self, group, config, M, N_red, tile_m,
                               ext_output_ids, store_nodes=None, batch=None):
        """Emit K-blocked ISA-fused ReductionChain.

        Three phases per M-tile:
          1. Sequential K-blocking: activation_reduce accumulation
          2. Scalar post-reduction: nisa.activation (fused scale + bias)
          3. Parallel K-blocking: scalar_tensor_tensor (normalize × weight)

        Args:
            store_nodes: Optional list of nodes to store output to.
                If None, stores to group.external_outputs.
            batch: Optional existing batch context (list of loop vars).
                If provided, uses it instead of opening a new batch loop.
        """
        ar = config['ar_entry']         # {'op': 'nl.square', 'reduce_op': 'nl.add'}
        pa = config['pa_entry']         # {'isa_op': 'nl.rsqrt', 'inverts': True}
        scale = config['scale_factor']
        eps = config['eps_value']
        orig = config['original_input']
        weight = config['weight_node']

        # K block size: largest power-of-two divisor of N_red up to 1024
        BK = min(1024, N_red)
        while N_red % BK != 0 and BK > PMAX:
            BK //= 2
        if N_red % BK != 0:
            BK = N_red  # Fallback: no K-blocking
        NUM_BK = N_red // BK

        orig_buf = self._buf(orig)
        inp_shape = orig.shape

        _own_batch = batch is None
        if _own_batch:
            batch = self._open_batch(inp_shape[:-2] if len(inp_shape) > 2 else ())
        bp = self._bpf(batch)
        ibp = self._bp(batch, inp_shape)

        self._line(f"# === ReductionChain: ({M},{N_red}) ===")
        self._line(f"RC_BK = {BK}")
        self._line(f"RC_NUM_BK = {NUM_BK}")

        self._p_loop("rc_i_m", 0, M, tile_m)

        # Phase 1: Sequential K-blocking — activation_reduce accumulation
        self._p_alloc("rc_acc", f"{tile_m}, 1", "nl.float32", "nl.sbuf")
        self._p_loop_n("rc_b_k", NUM_BK, seq=True)
        self._line(f"rc_k_start = rc_b_k * RC_BK")
        self._line(f"rc_chunk = nl.load({orig_buf}[{ibp}"
                   f"rc_i_m:rc_i_m+{tile_m}, rc_k_start:rc_k_start+RC_BK])")
        self._p_alloc("rc_partial", f"{tile_m}, 1", "nl.float32", "nl.sbuf")
        self._line(f"_ = nisa.activation_reduce(op={ar['op']}, data=rc_chunk, "
                   f"reduce_op={ar['reduce_op']}, reduce_res=rc_partial)")
        self._line(f"rc_acc[0:{tile_m}, 0:1] = nisa.tensor_tensor("
                   f"data1=rc_acc, data2=rc_partial, op=np.add)")
        self._out()  # rc_b_k

        # Phase 2: Scalar post-reduction — nisa.activation (fused scale + bias)
        self._line(f"rc_scale = nl.full(({tile_m}, 1), fill_value={scale}, "
                   f"dtype=nl.float32, buffer=nl.sbuf)")
        self._line(f"rc_bias = nl.full(({tile_m}, 1), fill_value={eps}, "
                   f"dtype=nl.float32, buffer=nl.sbuf)")
        self._line(f"rc_scalar = nisa.activation(op={pa['isa_op']}, data=rc_acc, "
                   f"scale=rc_scale, bias=rc_bias)")

        # Phase 3: Parallel K-blocking — normalize × weight
        if weight is not None and len(config['post_large']) >= 2:
            # Two-op post-large: normalize × weight → scalar_tensor_tensor
            w_buf = self._buf(weight)
            self._p_loop_n("rc_b_k2", NUM_BK)
            self._line(f"rc_k2_start = rc_b_k2 * RC_BK")
            self._line(f"rc_x2 = nl.load({orig_buf}[{ibp}"
                       f"rc_i_m:rc_i_m+{tile_m}, rc_k2_start:rc_k2_start+RC_BK])")
            # Load weight chunk
            ws = weight.shape
            if len(ws) >= 2:
                wbp = self._bp(batch, ws)
                self._line(f"rc_w = nl.load({w_buf}[{wbp}0:1, "
                           f"rc_k2_start:rc_k2_start+RC_BK])")
            else:
                # 1D weight: load as (1, BK) slice
                self._line(f"rc_w = nl.load({w_buf}[0:1, "
                           f"rc_k2_start:rc_k2_start+RC_BK])")
            self._line(f"rc_w = nl.broadcast_to(rc_w, shape=({tile_m}, RC_BK))")
            self._line(f"rc_out = nisa.scalar_tensor_tensor(data=rc_x2, "
                       f"op0=nl.multiply, operand0=rc_scalar, "
                       f"op1=nl.multiply, operand1=rc_w)")
            # Store
            _rc_targets = store_nodes if store_nodes is not None else group.external_outputs
            for out_node in _rc_targets:
                if out_node.id in self.hbm_bufs:
                    obuf = self.hbm_bufs[out_node.id]
                    obp = self._bp(batch, out_node.shape)
                    self._p_store(obuf,
                                  f"{obp}rc_i_m:rc_i_m+{tile_m}, "
                                  f"rc_k2_start:rc_k2_start+RC_BK",
                                  "rc_out")
            self._out()  # rc_b_k2
        elif len(config['post_large']) == 1:
            # Single post-large op: just normalize (no weight)
            self._p_loop_n("rc_b_k2", NUM_BK)
            self._line(f"rc_k2_start = rc_b_k2 * RC_BK")
            self._line(f"rc_x2 = nl.load({orig_buf}[{ibp}"
                       f"rc_i_m:rc_i_m+{tile_m}, rc_k2_start:rc_k2_start+RC_BK])")
            self._line(f"rc_broad = nl.broadcast_to(rc_scalar, "
                       f"shape=({tile_m}, RC_BK))")
            self._line(f"rc_out = rc_x2 * rc_broad")
            _rc_targets = store_nodes if store_nodes is not None else group.external_outputs
            for out_node in _rc_targets:
                if out_node.id in self.hbm_bufs:
                    obuf = self.hbm_bufs[out_node.id]
                    obp = self._bp(batch, out_node.shape)
                    self._p_store(obuf,
                                  f"{obp}rc_i_m:rc_i_m+{tile_m}, "
                                  f"rc_k2_start:rc_k2_start+RC_BK",
                                  "rc_out")
            self._out()  # rc_b_k2

        self._out()  # rc_i_m
        self._line()
        if _own_batch:
            self._close_batch(batch)

    # =================================================================
    # MERGED CONTRACTION GROUP (N matmuls sharing LHS)
    # =================================================================

    def _emit_group_merged_contraction(self, group, graph, schedule,
                                        group_topo, ext_output_ids):
        """Merged matmul pattern: N matmuls sharing the same LHS.

        Structure:
        1. M-outer: preload shared LHS (dma_transpose)
        2. N-inner: preload all RHS arrays
        3. K-loop: compute all psum accumulators with shared lhs_tile
        4. Epilogue: fuse post-matmul ops, store results
        """
        matmuls = [n for n in group_topo if n.op_type == OpType.MATMUL]
        if len(matmuls) < 2:
            for n in group_topo:
                self._emit_node_standalone(n, group)
            return
        n_mm = len(matmuls)

        # Trace through VIEW/TRANSPOSE to find actual LHS source
        def _trace_src(n):
            while n.op_type in (OpType.VIEW, OpType.TRANSPOSE) and n.inputs:
                n = n.inputs[0]
            return n

        # Verify all matmuls share the same LHS
        lhs_src = _trace_src(matmuls[0].inputs[0])
        for mm in matmuls[1:]:
            if _trace_src(mm.inputs[0]).id != lhs_src.id:
                for n in group_topo:
                    self._emit_node_standalone(n, group)
                return

        # Collect RHS info for each matmul
        rhs_info = []  # [(orig_rhs_node, is_transposed)]
        for mm in matmuls:
            right = mm.inputs[1]
            is_t = (right.op_type == OpType.TRANSPOSE
                    and not right.params.get('transpose_dims'))
            orig = right.inputs[0] if is_t else right
            rhs_info.append((orig, is_t))

        # Shapes
        M = matmuls[0].shape[-2]
        K = matmuls[0].inputs[0].shape[-1]
        N = matmuls[0].shape[-1]  # Assume all same N for blocking

        # Build dependency map for epilogue classification
        mm_id_set = {mm.id for mm in matmuls}
        rhs_id_set = set()
        for mm in matmuls:
            r = mm.inputs[1]
            rhs_id_set.add(r.id)
            if r.inputs:
                rhs_id_set.add(r.inputs[0].id)

        node_deps = {}
        for mm in matmuls:
            node_deps[mm.id] = {mm.id}

        last_mm_idx = max(group_topo.index(mm) for mm in matmuls)
        first_mm_idx = min(group_topo.index(mm) for mm in matmuls)

        # Classify post-matmul nodes by dependency
        epilogue_per_mm = {mm.id: [] for mm in matmuls}
        merged_epilogue = []
        for n in group_topo[first_mm_idx + 1:]:
            if n.id in mm_id_set or n.id in rhs_id_set:
                continue
            if n.op_type in (OpType.VIEW, OpType.TRANSPOSE):
                if n.id in rhs_id_set:
                    continue
            deps = set()
            for inp in n.inputs:
                if inp.id in node_deps:
                    deps |= node_deps[inp.id]
            node_deps[n.id] = deps
            if n.op_type not in COMPUTE_TABLE:
                continue
            if len(deps) == 1:
                mm_dep_id = next(iter(deps))
                if mm_dep_id in epilogue_per_mm:
                    epilogue_per_mm[mm_dep_id].append(n)
            elif len(deps) > 1:
                merged_epilogue.append(n)

        # LHS buffer
        lhs_buf = self._buf(lhs_src)

        # Blocking
        _target_bm = schedule.memory_tile_m if (schedule and schedule.memory_tile_m) else BLOCK_M
        _target_bn = schedule.memory_tile_n if (schedule and schedule.memory_tile_n) else BLOCK_N
        bn = self._find_tile(N, _target_bn)
        bm = self._find_tile(M, _target_bm)
        if bm > PMAX and bm % PMAX != 0:
            bm = (bm // PMAX) * PMAX
            if M % bm != 0:
                bm = PMAX
        tk = PMAX
        tiles_m = max(1, bm // PMAX)
        total_k_tiles = max(1, K // tk)
        # SBUF guard: merged contraction needs LHS subtiles + RHS + n_mm accumulators.
        # If total exceeds SBUF budget, fall back to BLOCK_M.
        _mc_lhs_sbuf = tiles_m * total_k_tiles * PMAX * PMAX * 2
        _mc_rhs_sbuf = total_k_tiles * PMAX * bn * 2 * len(matmuls)
        _mc_acc_sbuf = tiles_m * PMAX * bn * 4 * len(matmuls)
        if _mc_lhs_sbuf + _mc_rhs_sbuf + _mc_acc_sbuf > SBUF_BUDGET:
            bm = self._find_tile(M, BLOCK_M)
            if bm > PMAX and bm % PMAX != 0:
                bm = (bm // PMAX) * PMAX
                if M % bm != 0:
                    bm = PMAX
            tiles_m = max(1, bm // PMAX)
        n_bm = max(1, M // bm)
        n_bn = max(1, N // bn)

        # Batch handling: check if RHS is batch-invariant for hoisting
        batch_shape = matmuls[0].shape[:-2]
        has_multi_batch = any(d > 1 for d in batch_shape) if batch_shape else False
        all_rhs_no_batch = all(len(orig.shape) <= 2 for orig, _ in rhs_info)
        _mc_defer_batch = has_multi_batch and all_rhs_no_batch and M >= PMAX
        _mc_n_tiled = False  # N-tiling disabled for merged contraction

        if not _mc_defer_batch:
            batch = self._open_batch(batch_shape)
        else:
            batch = []

        obp = self._bpf(batch)

        # When batch-invariant RHS: N-outer, RHS preload, then batch, then M
        # When normal: batch, M-outer, N-inner
        if _mc_defer_batch:
            # N-outer loop (before batch)
            self._p_loop_n("b_n", n_bn)
            self._line(f"n_start = b_n * {bn}")

            # RHS preload at N level (before batch — batch-invariant)
            rhs_names = []
            for i, (orig_rhs, is_t) in enumerate(rhs_info):
                rname = f"rhs_{i}"
                rhs_names.append(rname)
                rbuf = self._buf(orig_rhs)
                rbp = ""  # no batch prefix yet
                self._p_ndarray(rname,
                                 f"{total_k_tiles}, nl.par_dim({tk}), {bn}",
                                 "nl.float16", "nl.sbuf")
                self._p_loop_n("i_rhs", total_k_tiles)
                self._line(f"rhs_k = i_rhs * {tk}")
                if is_t:
                    self._emit_dma_transpose_load(
                        rname, "i_rhs", rbuf, rbp,
                        "rhs_k", tk, "n_start", bn)
                else:
                    self._line(f"{rname}[i_rhs] = nl.load({rbuf}["
                               f"{rbp}rhs_k:rhs_k+{tk}, n_start:n_start+{bn}])")
                self._out()  # i_rhs

            # Open batch INSIDE N-loop
            batch = self._open_batch(batch_shape)
            obp = self._bpf(batch)

            # M loop inside batch
            self._p_loop_n("b_m", n_bm)
            self._line(f"m_start = b_m * {bm}")

            # Preload shared LHS via dma_transpose
            total_lhs = tiles_m * total_k_tiles
            self._p_ndarray("lhs_subtiles",
                             f"{total_lhs}, nl.par_dim({PMAX}), {PMAX}",
                             "nl.float16", "nl.sbuf")
            self._p_loop_n("i_m_pre", tiles_m)
            self._p_loop_n("i_k_pre", total_k_tiles)
            self._line(f"lhs_m = m_start + i_m_pre * {PMAX}")
            self._line(f"lhs_k = i_k_pre * {PMAX}")
            self._line(f"lhs_idx = i_m_pre * {total_k_tiles} + i_k_pre")
            self._line(f"lhs_subtiles[lhs_idx] = nisa.dma_transpose({lhs_buf}["
                       f"{obp}lhs_m:lhs_m+{PMAX}, lhs_k:lhs_k+{PMAX}])")
            self._out()  # i_k_pre
            self._out()  # i_m_pre
            _mc_use_large_lhs = False

        else:
            # Normal path: M-outer, N-inner
            self._p_loop_n("b_m", n_bm)
            self._line(f"m_start = b_m * {bm}")

            # Preload shared LHS via dma_transpose
            total_lhs = tiles_m * total_k_tiles
            self._p_ndarray("lhs_subtiles",
                             f"{total_lhs}, nl.par_dim({PMAX}), {PMAX}",
                             "nl.float16", "nl.sbuf")
            self._p_loop_n("i_m_pre", tiles_m)
            self._p_loop_n("i_k_pre", total_k_tiles)
            self._line(f"lhs_m = m_start + i_m_pre * {PMAX}")
            self._line(f"lhs_k = i_k_pre * {PMAX}")
            self._line(f"lhs_idx = i_m_pre * {total_k_tiles} + i_k_pre")
            self._line(f"lhs_subtiles[lhs_idx] = nisa.dma_transpose({lhs_buf}["
                       f"{obp}lhs_m:lhs_m+{PMAX}, lhs_k:lhs_k+{PMAX}])")
            self._out()  # i_k_pre
            self._out()  # i_m_pre

            # N-inner loop
            self._p_loop_n("b_n", n_bn)
            self._line(f"n_start = b_n * {bn}")
            rhs_names = None  # will be set below

        # RHS preload for each matmul (skip if already preloaded above)
        if not _mc_defer_batch:
            rhs_names = []
            for i, (orig_rhs, is_t) in enumerate(rhs_info):
                rname = f"rhs_{i}"
                rhs_names.append(rname)
                rbuf = self._buf(orig_rhs)
                rbp = self._bp(batch, orig_rhs.shape)
                self._p_ndarray(rname,
                                 f"{total_k_tiles}, nl.par_dim({tk}), {bn}",
                                 "nl.float16", "nl.sbuf")
                self._p_loop_n("i_rhs", total_k_tiles)
                self._line(f"rhs_k = i_rhs * {tk}")
                if is_t:
                    self._emit_dma_transpose_load(
                        rname, "i_rhs", rbuf, rbp,
                        "rhs_k", tk, "n_start", bn)
                else:
                    self._line(f"{rname}[i_rhs] = nl.load({rbuf}["
                               f"{rbp}rhs_k:rhs_k+{tk}, n_start:n_start+{bn}])")
                self._out()  # i_rhs

        # Accumulators for all matmuls
        acc_names = []
        for i in range(n_mm):
            aname = f"acc_{i}"
            acc_names.append(aname)
            self._line(f"{aname} = nl.zeros(({tiles_m}, nl.par_dim({PMAX}), {bn}), "
                       f"dtype=nl.float32, buffer=nl.sbuf)")

        # Compute: M-tiles × K-tiles
        # N-compute splitting: psum/nc_matmul HW limit is PMAX×TILE_N (128×512).
        _mc_n_chunks = max(1, bn // TILE_N) if bn > TILE_N else 1
        _mc_nc_width = TILE_N if bn > TILE_N else bn

        self._p_loop_n("i_m", tiles_m)
        if _mc_n_chunks > 1:
            self._p_loop_n("i_nc", _mc_n_chunks)
        psum_names = []
        for i in range(n_mm):
            pname = f"psum_{i}"
            psum_names.append(pname)
            self._line(f"{pname} = nl.zeros(({PMAX}, {_mc_nc_width}), "
                       f"dtype=nl.float32, buffer=nl.psum)")
        self._p_loop_n("i_k", total_k_tiles)
        self._line(f"lhs_tile = lhs_subtiles[i_m * {total_k_tiles} + i_k]")
        if _mc_n_chunks > 1:
            for i in range(n_mm):
                self._line(f"{psum_names[i]} += nisa.nc_matmul(lhs_tile, "
                           f"{rhs_names[i]}[i_k, :, i_nc*{TILE_N}:(i_nc+1)*{TILE_N}])")
        else:
            for i in range(n_mm):
                self._line(f"{psum_names[i]} += nisa.nc_matmul(lhs_tile, {rhs_names[i]}[i_k])")
        self._out()  # i_k

        # Drain PSUM → SBUF accumulator
        if _mc_n_chunks > 1:
            for i in range(n_mm):
                self._line(f"{acc_names[i]}[i_m, :, i_nc*{TILE_N}:(i_nc+1)*{TILE_N}] = nisa.tensor_tensor("
                           f"data1={acc_names[i]}[i_m, :, i_nc*{TILE_N}:(i_nc+1)*{TILE_N}], "
                           f"data2={psum_names[i]}, op=np.add)")
            self._out()  # i_nc
        else:
            for i in range(n_mm):
                self._line(f"{acc_names[i]}[i_m] = nisa.tensor_tensor("
                           f"data1={acc_names[i]}[i_m], data2={psum_names[i]}, op=np.add)")
        self._out()  # i_m

        # Epilogue: fuse post-matmul ops and store
        self._p_loop_n("i_store", tiles_m)
        self._line(f"store_m_start = m_start + i_store * {PMAX}")

        gvar = {}
        for i, mm in enumerate(matmuls):
            gvar[mm.id] = f"{acc_names[i]}[i_store]"

        # Emit epilogue ops in topological order
        all_epilogue = []
        for mm in matmuls:
            all_epilogue.extend(epilogue_per_mm[mm.id])
        all_epilogue.extend(merged_epilogue)
        for node in all_epilogue:
            entry = COMPUTE_TABLE.get(node.op_type)
            if entry is None:
                continue
            num_inputs, template = entry
            ivars = []
            for inp in node.inputs[:num_inputs]:
                if inp.op_type == OpType.CONSTANT:
                    ivars.append(repr(float(inp.params.get('value', 0))))
                elif inp.id in gvar:
                    ivars.append(gvar[inp.id])
                else:
                    var = f"epi_{inp.id}"
                    if var not in gvar:
                        buf = self._buf(inp)
                        ibp = self._bp(batch, inp.shape)
                        self._p_load(var, buf,
                                     f"{ibp}store_m_start:store_m_start+{PMAX}, "
                                     f"n_start:n_start+{bn}")
                        gvar[inp.id] = var
                    ivars.append(gvar[inp.id])
            rv = f"mepi_{node.id}"
            self._p_compute(rv, template, ivars)
            gvar[node.id] = rv

        # Store external outputs and matmul outputs that need HBM
        stored = set()
        for out_node in group.external_outputs:
            if out_node.id in gvar and out_node.id in self.hbm_bufs:
                self._p_store(
                    self.hbm_bufs[out_node.id],
                    f"{obp}store_m_start:store_m_start+{PMAX}, "
                    f"n_start:n_start+{bn}",
                    gvar[out_node.id])
                stored.add(out_node.id)
        # Store matmul outputs that aren't external outputs but have HBM bufs
        for mm in matmuls:
            if mm.id not in stored and mm.id in self.hbm_bufs:
                self._p_store(
                    self.hbm_bufs[mm.id],
                    f"{obp}store_m_start:store_m_start+{PMAX}, "
                    f"n_start:n_start+{bn}",
                    gvar[mm.id])
                stored.add(mm.id)
        # Store any remaining epilogue nodes with HBM bufs
        for node in all_epilogue:
            if node.id not in stored and node.id in self.hbm_bufs:
                self._p_store(
                    self.hbm_bufs[node.id],
                    f"{obp}store_m_start:store_m_start+{PMAX}, "
                    f"n_start:n_start+{bn}",
                    gvar[node.id])

        self._out()  # i_store
        if _mc_defer_batch:
            self._out()  # b_m (inner)
            self._close_batch(batch)  # batch inside N
            self._out()  # b_n (outermost)
            batch = []  # already closed
        else:
            self._out()  # b_n
            self._out()  # b_m
        self._line()
        self._close_batch(batch)

    # =================================================================
    # TILE-FUSED STREAMING (produce-consume: merged matmul → contraction)
    # =================================================================

    def _emit_group_tile_fused(self, group, graph, schedule,
                                group_topo, ext_output_ids):
        """Tile-fused streaming: produce intermediate in SBUF, consume immediately.

        Structure:
        1. Preload shared LHS (e.g., RMSNorm output) via dma_transpose
        2. Init consume accumulator for final output
        3. Sequential loop over I-chunks (streaming dim):
           a. Produce: swapped matmuls W[I_sub,K] @ x[K,M] per I-sub
           b. Element-wise epilogue (e.g., SiLU * up) → hidden in SBUF
           c. Consume: hidden @ W_down → PSUM accumulate
        4. Drain: acc + residual → store

        Key: intermediate stays in SBUF — zero HBM round-trip.
        Produce matmuls use swapped operands (weight on LHS, activation on RHS)
        so output orientation matches consume LHS without nc_transpose.
        """
        matmuls = [n for n in group_topo if n.op_type == OpType.MATMUL]
        if len(matmuls) < 3:
            # Fallback to standalone
            for n in group_topo:
                self._emit_node_standalone(n, group)
            return

        # Check M dimension — tile-fused streaming requires M >= PMAX
        # (dma_transpose needs PMAX-sized M tiles). Fall back for small M.
        _M_check = matmuls[0].shape[-2]
        if _M_check < PMAX:
            for n in group_topo:
                self._emit_node_standalone(n, group)
            return

        # --- Classify matmuls into produce vs consume ---
        def _trace_src(n):
            while n.op_type in (OpType.VIEW, OpType.TRANSPOSE) and n.inputs:
                n = n.inputs[0]
            return n

        # Group matmuls by their LHS source
        lhs_groups = {}
        for mm in matmuls:
            src = _trace_src(mm.inputs[0])
            lhs_groups.setdefault(src.id, []).append(mm)

        # Produce = group with most matmuls sharing LHS; consume = the other
        sorted_groups = sorted(lhs_groups.values(), key=len, reverse=True)
        produce_mms = sorted_groups[0]
        consume_mms = [mm for mm in matmuls if mm not in produce_mms]

        if len(consume_mms) != 1 or len(produce_mms) < 2:
            for n in group_topo:
                self._emit_node_standalone(n, group)
            return

        consume_mm = consume_mms[0]
        shared_lhs_src = _trace_src(produce_mms[0].inputs[0])
        n_prod = len(produce_mms)

        # --- Dimensions ---
        M = produce_mms[0].shape[-2]
        K = produce_mms[0].inputs[0].shape[-1]  # Shared LHS K-dim
        I_dim = produce_mms[0].shape[-1]         # Produce output N = intermediate dim
        N_out = consume_mm.shape[-1]             # Consume output N

        # Tiling constants
        tk = PMAX  # 128
        tiles_k = max(1, K // tk)
        i_sub_size = tk  # Each I-sub is 128 wide
        total_i_subs = max(1, I_dim // i_sub_size)
        bn_out = self._find_tile(N_out, BLOCK_N)
        n_bn_out = max(1, N_out // bn_out)

        # Chunk size: trades sequential barriers against NCC scheduling complexity.
        chunk_size = min(8, total_i_subs)
        n_chunks = max(1, total_i_subs // chunk_size)
        full_materialize = False

        # --- Collect produce RHS info (weight matrices) ---
        prod_rhs_info = []  # [(orig_node, is_transposed)]
        for mm in produce_mms:
            right = mm.inputs[1]
            is_t = (right.op_type == OpType.TRANSPOSE
                    and not right.params.get('transpose_dims'))
            orig = right.inputs[0] if is_t else right
            prod_rhs_info.append((orig, is_t))

        # --- Collect consume RHS info ---
        cons_right = consume_mm.inputs[1]
        cons_is_t = (cons_right.op_type == OpType.TRANSPOSE
                     and not cons_right.params.get('transpose_dims'))
        cons_orig = cons_right.inputs[0] if cons_is_t else cons_right
        cons_rbuf = self._buf(cons_orig)

        # --- Build epilogue chain (elementwise ops between produce and consume) ---
        mm_ids = {mm.id for mm in matmuls}
        node_deps = {}
        for mm in produce_mms:
            node_deps[mm.id] = {mm.id}
        first_mm_idx = min(group_topo.index(mm) for mm in produce_mms)
        consume_mm_idx = group_topo.index(consume_mm)

        # Epilogue: nodes between produce matmuls and consume matmul
        epilogue_nodes = []
        for n in group_topo[first_mm_idx + 1:consume_mm_idx]:
            if n.id in mm_ids:
                continue
            if n.op_type not in COMPUTE_TABLE:
                continue
            deps = set()
            for inp in n.inputs:
                if inp.id in node_deps:
                    deps |= node_deps[inp.id]
            node_deps[n.id] = deps
            epilogue_nodes.append(n)

        # Post-consume epilogue (e.g., residual add)
        post_consume_nodes = []
        node_deps[consume_mm.id] = {consume_mm.id}
        for n in group_topo[consume_mm_idx + 1:]:
            if n.op_type not in COMPUTE_TABLE:
                continue
            deps = set()
            for inp in n.inputs:
                if inp.id in node_deps:
                    deps |= node_deps[inp.id]
            node_deps[n.id] = deps
            post_consume_nodes.append(n)

        # --- Emit code ---
        batch_shape = produce_mms[0].shape[:-2]
        batch = self._open_batch(batch_shape)
        obp = self._bpf(batch)

        n_bm = max(1, M // PMAX)
        tiles_m = 1  # Per M-block = PMAX

        self._line(f"# === TileFusedStreaming: {n_prod} produce + 1 consume, "
                   f"stream_dim={I_dim}, M={M}, K={K}, N_out={N_out} ===")

        self._p_loop_n("tf_i_m", n_bm)
        self._line(f"tf_m_start = tf_i_m * {PMAX}")
        self._line()

        # 1. Preload shared LHS via dma_transpose: (tiles_k, par_dim(PMAX), PMAX)
        lhs_buf = self._buf(shared_lhs_src)
        self._line(f"# Load LHS (shared x) into SBUF via dma_transpose")
        self._p_ndarray("tf_lhs",
                        f"{tiles_k}, nl.par_dim({PMAX}), {PMAX}",
                        "nl.float16", "nl.sbuf")
        self._p_loop_n("tf_lhs_k", tiles_k)
        self._line(f"tf_lhs_k_off = tf_lhs_k * {PMAX}")
        self._line(f"tf_lhs[tf_lhs_k] = nisa.dma_transpose({lhs_buf}["
                   f"{obp}tf_m_start:tf_m_start+{PMAX}, "
                   f"tf_lhs_k_off:tf_lhs_k_off+{PMAX}])")
        self._out()  # tf_lhs_k
        self._line()

        # 2. Init consume accumulator: (n_bn_out, par_dim(PMAX), bn_out)
        self._line(f"# Init consume accumulator ({PMAX},{N_out})")
        self._line(f"tf_acc = nl.zeros(({n_bn_out}, nl.par_dim({PMAX}), {bn_out}), "
                   f"dtype=nl.float32, buffer=nl.sbuf)")
        self._line()

        # 3. Produce + Consume phases
        self._line(f"for tf_i_chunk in nl.sequential_range({n_chunks}):")
        self._in()
        self._line(f"# Phase 1: Produce hidden states (affine pipelining)")
        self._p_ndarray("tf_hidden_batch",
                        f"{chunk_size}, nl.par_dim({PMAX}), {PMAX}",
                        "nl.float16", "nl.sbuf")
        self._p_loop_n("tf_i_local", chunk_size)
        self._line(f"tf_i_sub = tf_i_chunk * {chunk_size} + tf_i_local")
        self._line(f"tf_i_start = tf_i_sub * {PMAX}")
        self._line()

        # Produce swapped matmuls: W[I_sub,K] @ x[K,M] → (PMAX, PMAX) per I-sub
        gvar = {}  # node_id → variable name in SBUF
        for pi, mm in enumerate(produce_mms):
            orig_rhs, is_t = prod_rhs_info[pi]
            rbuf = self._buf(orig_rhs)
            self._line(f"# Produce stage {pi}: swapped matmul W[K,I_sub]@x[K,M]")
            psum_var = f"tf_psum_{pi}"
            self._line(f"{psum_var} = nl.zeros(({PMAX}, {PMAX}), "
                       f"dtype=nl.float32, buffer=nl.psum)")
            self._p_loop_n(f"tf_k_{pi}", tiles_k)
            self._line(f"tf_rhs_k_off_{pi} = tf_k_{pi} * {PMAX}")

            # Load weight tile with dma_transpose.
            # Produce uses swapped matmul: W[I_sub,K] @ x[K,M] → (I_sub, M)
            # dma_transpose(src[rows, cols]) transposes to (par_dim=cols, rows) in SBUF.
            # We need (par_dim=K_sub, I_sub), so load W[I_sub, K_sub].
            if is_t:
                # Graph TRANSPOSE absorbed: orig is (I_dim, K), load as (I_sub, K_sub)
                self._line(f"tf_rhs_k_{pi} = nisa.dma_transpose({rbuf}["
                           f"tf_i_start:tf_i_start+{PMAX}, "
                           f"tf_rhs_k_off_{pi}:tf_rhs_k_off_{pi}+{PMAX}])")
            else:
                # Weight is (K, I_dim), load as (K_sub, I_sub) — already in correct order
                self._line(f"tf_rhs_k_{pi} = nisa.dma_transpose({rbuf}["
                           f"tf_rhs_k_off_{pi}:tf_rhs_k_off_{pi}+{PMAX}, "
                           f"tf_i_start:tf_i_start+{PMAX}])")

            self._line(f"tf_x_tile = tf_lhs[tf_k_{pi}]")
            self._line(f"{psum_var} += nisa.nc_matmul(tf_rhs_k_{pi}, tf_x_tile)")
            self._out()  # tf_k

            # Copy PSUM to SBUF
            scores_var = f"tf_scores_{pi}"
            self._line(f"{scores_var} = nl.copy({psum_var}, dtype=nl.float32)")
            gvar[mm.id] = scores_var
            self._line()

        # 3b. Epilogue: compute elementwise ops (e.g., sigmoid, mul) in SBUF
        for node in epilogue_nodes:
            entry = COMPUTE_TABLE.get(node.op_type)
            if entry is None:
                continue
            num_inputs, template = entry
            ivars = []
            for inp in node.inputs[:num_inputs]:
                if inp.op_type == OpType.CONSTANT:
                    ivars.append(repr(float(inp.params.get('value', 0))))
                elif inp.id in gvar:
                    ivars.append(gvar[inp.id])
                else:
                    ivars.append(repr(0))
            rv = f"tf_epi_{node.id}"
            self._p_compute(rv, template, ivars)
            gvar[node.id] = rv

        # Store produce result into tf_hidden_batch
        # Find the node that feeds consume_mm's LHS (the last epilogue output)
        consume_lhs = consume_mm.inputs[0]
        while consume_lhs.op_type in (OpType.VIEW, OpType.TRANSPOSE) and consume_lhs.inputs:
            consume_lhs = consume_lhs.inputs[0]

        hidden_src = gvar.get(consume_lhs.id)
        if hidden_src is None:
            # If the consume LHS is directly from a produce matmul output
            for mm in produce_mms:
                if mm.id == consume_lhs.id:
                    hidden_src = gvar[mm.id]
                    break
        if hidden_src is None:
            # Last epilogue node
            if epilogue_nodes:
                hidden_src = gvar.get(epilogue_nodes[-1].id, f"tf_scores_0")
            else:
                hidden_src = f"tf_scores_0"

        self._line(f"tf_hidden_batch[tf_i_local] = nl.copy({hidden_src}, dtype=nl.float16)")
        self._out()  # tf_i_local
        self._line()

        # 3c. Consume phase: hidden @ W_down → accumulate
        self._line(f"# Phase 2: Consume with PSUM accumulation")
        self._p_loop_n("tf_bn", n_bn_out)
        self._line(f"tf_n_start = tf_bn * {bn_out}")

        # PSUM for this N-block
        self._line(f"tf_psum_c = nl.zeros(({PMAX}, {bn_out}), "
                   f"dtype=nl.float32, buffer=nl.psum)")

        self._p_loop_n("tf_ci", chunk_size)
        self._line(f"tf_i_sub = tf_i_chunk * {chunk_size} + tf_ci")
        self._line(f"tf_i_start = tf_i_sub * {PMAX}")
        self._line(f"tf_lhs_f16 = tf_hidden_batch[tf_ci]")

        # Load consume RHS (W_down) tile with dma_transpose
        n_sub = min(bn_out, PMAX)
        n_sub_count = max(1, bn_out // n_sub)
        self._p_ndarray("tf_c_rhs",
                        f"nl.par_dim({PMAX}), {bn_out}",
                        "nl.float16", "nl.sbuf")
        self._p_loop_n("tf_c_nsub", n_sub_count)

        # Consume RHS: need (par_dim=I_sub, N_sub) in SBUF.
        # dma_transpose(src[R,C]) → (par_dim=C, R).
        # So load (N_sub, I_sub) → dma_transpose → (par_dim=I_sub, N_sub).
        if cons_is_t:
            # Graph TRANSPOSE absorbed: cons_orig is (N_out, I_dim).
            # Load (N_sub, I_sub) → dma_transpose → (par_dim=I_sub, N_sub)
            self._line(f"tf_c_n = tf_n_start + tf_c_nsub * {n_sub}")
            self._line(f"tf_c_rhs[:, tf_c_nsub*{n_sub}:(tf_c_nsub+1)*{n_sub}] = "
                       f"nisa.dma_transpose({cons_rbuf}["
                       f"tf_c_n:tf_c_n+{n_sub}, "
                       f"tf_i_start:tf_i_start+{PMAX}])")
        else:
            # Weight is (I_dim, N_out) (already transposed).
            # Weight is (I_dim, N_out): load an (N_sub, I_sub) slice via
            # dma_transpose → (par_dim=I_sub, N_sub)
            self._line(f"tf_c_n = tf_n_start + tf_c_nsub * {n_sub}")
            self._line(f"tf_c_rhs[:, tf_c_nsub*{n_sub}:(tf_c_nsub+1)*{n_sub}] = "
                       f"nisa.dma_transpose({cons_rbuf}["
                       f"tf_c_n:tf_c_n+{n_sub}, "
                       f"tf_i_start:tf_i_start+{PMAX}])")
        self._out()  # tf_c_nsub

        self._line(f"tf_psum_c += nisa.nc_matmul(tf_lhs_f16, tf_c_rhs)")
        self._out()  # tf_ci (consume inner)

        # Streaming: accumulate partial PSUM into tf_acc across chunks
        self._line(f"tf_acc[tf_bn, 0:{PMAX}, 0:{bn_out}] = "
                   f"nisa.tensor_tensor(data1=tf_acc[tf_bn], data2=tf_psum_c, op=np.add)")
        self._out()  # tf_bn
        self._out()  # tf_i_chunk (sequential streaming loop)
        self._line()

        # 4. Drain: finalize + store
        self._p_loop_n("tf_fin_bn", n_bn_out)
        self._line(f"tf_fin_n = tf_fin_bn * {bn_out}")

        # Post-consume epilogue (e.g., residual add)
        drain_var = f"nl.copy(tf_acc[tf_fin_bn], dtype=nl.float16)"
        if post_consume_nodes:
            self._line(f"tf_drain = {drain_var}")
            drain_gvar = {consume_mm.id: "tf_drain"}
            for node in post_consume_nodes:
                entry = COMPUTE_TABLE.get(node.op_type)
                if entry is None:
                    continue
                num_inputs, template = entry
                ivars = []
                for inp in node.inputs[:num_inputs]:
                    if inp.op_type == OpType.CONSTANT:
                        ivars.append(repr(float(inp.params.get('value', 0))))
                    elif inp.id in drain_gvar:
                        ivars.append(drain_gvar[inp.id])
                    else:
                        # External input: load from HBM
                        var = f"tf_epi_ext_{inp.id}"
                        if var not in drain_gvar:
                            buf = self._buf(inp)
                            ibp = self._bp(batch, inp.shape)
                            self._p_load(var, buf,
                                         f"{ibp}tf_m_start:tf_m_start+{PMAX}, "
                                         f"tf_fin_n:tf_fin_n+{bn_out}")
                            drain_gvar[inp.id] = var
                        ivars.append(drain_gvar[inp.id])
                rv = f"tf_post_{node.id}"
                self._p_compute(rv, template, ivars)
                drain_gvar[node.id] = rv

            # Store the last post-consume node
            store_var = None
            for out_node in group.external_outputs:
                if out_node.id in drain_gvar and out_node.id in self.hbm_bufs:
                    store_var = drain_gvar[out_node.id]
                    self._p_store(self.hbm_bufs[out_node.id],
                                  f"{obp}tf_m_start:tf_m_start+{PMAX}, "
                                  f"tf_fin_n:tf_fin_n+{bn_out}",
                                  store_var)
            if store_var is None:
                # No post-consume epilogue matched — store consume output
                self._p_store(self.hbm_bufs.get(consume_mm.id, "out"),
                              f"{obp}tf_m_start:tf_m_start+{PMAX}, "
                              f"tf_fin_n:tf_fin_n+{bn_out}",
                              "tf_drain")
        else:
            self._line(f"tf_drain = {drain_var}")
            out_buf = self.hbm_bufs.get(consume_mm.id, "out")
            for out_node in group.external_outputs:
                if out_node.id in self.hbm_bufs:
                    out_buf = self.hbm_bufs[out_node.id]
                    break
            self._p_store(out_buf,
                          f"{obp}tf_m_start:tf_m_start+{PMAX}, "
                          f"tf_fin_n:tf_fin_n+{bn_out}",
                          "tf_drain")

        self._out()  # tf_fin_bn
        self._out()  # tf_i_m
        self._line()
        self._close_batch(batch)

    # =================================================================
    # REDUCTION GROUP (with pre/post elementwise fusion)
    # =================================================================

    def _emit_group_reduction(self, group, graph, schedule, group_topo,
                              ext_output_ids):
        """Reduction pattern: M-loop, full-row load, with pre/post fusion.

        Pre-reduction elementwise ops are fused (computed before reduce).
        Post-reduction elementwise ops are fused (computed after reduce).
        """
        # Find the reduction node
        red_node = next((n for n in group_topo
                         if ACCUMULATOR_SPEC.get(n.op_type, {}).get('type') == 'sbuf'),
                        None)
        if red_node is None:
            for n in group_topo:
                self._emit_node_standalone(n, group)
            return

        red_idx = group_topo.index(red_node)
        pre_nodes = [n for n in group_topo[:red_idx] if n.op_type in COMPUTE_TABLE]
        # Exclude TRANSPOSE from post-reduction fusion — it changes tile layout
        # and must be emitted standalone (same logic as contraction epilogue).
        post_transpose = []
        post_nodes = []
        for n in group_topo[red_idx + 1:]:
            if n.op_type not in COMPUTE_TABLE:
                continue
            if n.op_type == OpType.TRANSPOSE:
                post_transpose.append(n)
            else:
                post_nodes.append(n)

        inp0 = red_node.inputs[0]
        inp_shape = inp0.shape
        if len(inp_shape) < 2:
            for n in group_topo:
                self._emit_node_standalone(n, group)
            return

        M, N_red = inp_shape[-2], inp_shape[-1]
        requested_tile_m = getattr(schedule, "memory_tile_m", None)
        if requested_tile_m and requested_tile_m > 0:
            requested_tile_m = min(int(requested_tile_m), M, PMAX)
            tile_m = requested_tile_m if M % requested_tile_m == 0 else self._find_tile(M, requested_tile_m)
        else:
            tile_m = self._find_tile(M, PMAX)

        # Check for ISA-fusible ReductionChain pattern (K-blocked ISA emission)
        chain = self._detect_reduction_chain(pre_nodes, red_node, post_nodes, N_red)
        if chain and N_red > PMAX:
            self._emit_reduction_chain(group, chain, M, N_red, tile_m,
                                        ext_output_ids)
            return

        batch = self._open_batch(inp_shape[:-2] if len(inp_shape) > 2 else ())
        bp = self._bpf(batch)

        self._p_loop("i_m", 0, M, tile_m)

        gvar = {}  # node_id → SBUF variable
        loaded = {}  # inp_id → variable name for external input loads

        # Pre-reduction nodes
        for node in pre_nodes:
            entry = COMPUTE_TABLE.get(node.op_type)
            if entry is None:
                continue
            num_inputs, template = entry
            ivars = []
            for inp in node.inputs[:num_inputs]:
                if inp.op_type == OpType.CONSTANT:
                    ivars.append(repr(float(inp.params.get('value', 0))))
                elif inp.id in gvar:
                    ivars.append(gvar[inp.id])
                elif inp.id in loaded:
                    ivars.append(loaded[inp.id])
                else:
                    var = f"t_{inp.id}_{node.id}"
                    buf = self._buf(inp)
                    s = inp.shape
                    ibp = self._bp(batch, s)
                    if len(s) >= 2:
                        re = self._sx("i_m", tile_m, s[-2], M)
                        self._p_load(var, buf, f"{ibp}{re}, 0:{s[-1]}")
                        if s[-2] == 1 and tile_m > 1:
                            self._line(f"{var} = nl.broadcast_to({var}, "
                                       f"shape=({tile_m}, {s[-1]}))")
                    elif len(s) == 1:
                        self._p_load(var, buf, f"0:1, 0:{s[0]}")
                        if tile_m > 1:
                            self._line(f"{var} = nl.broadcast_to({var}, "
                                       f"shape=({tile_m}, {s[0]}))")
                    else:
                        var = "0"
                    loaded[inp.id] = var
                    ivars.append(var)
            rv = f"v_{node.id}"
            self._p_compute(rv, template, ivars)
            gvar[node.id] = rv

        # Reduction node: load input (may be fused)
        red_entry = COMPUTE_TABLE[red_node.op_type]
        if inp0.id in gvar:
            red_input_var = gvar[inp0.id]
        elif inp0.id in loaded:
            red_input_var = loaded[inp0.id]
        else:
            red_input_var = f"t_{inp0.id}_{red_node.id}"
            buf = self._buf(inp0)
            ibp = self._bp(batch, inp0.shape)
            if len(inp0.shape) >= 2:
                re = self._sx("i_m", tile_m, inp0.shape[-2], M)
                self._p_load(red_input_var, buf, f"{ibp}{re}, 0:{inp0.shape[-1]}")
            else:
                self._p_load(red_input_var, buf, f"0:1, 0:{inp0.shape[0]}")
            loaded[inp0.id] = red_input_var

        rv = f"v_{red_node.id}"
        self._p_compute(rv, red_entry[1], [red_input_var])
        gvar[red_node.id] = rv

        # Post-reduction nodes
        # Detect inline activation_reduce: self_mul MUL consumed by MEAN/SUM
        _ar_skip = set()   # MUL node IDs fused into activation_reduce
        _ar_fuse = {}      # reduction node ID → (mul_node, ar_entry)
        for pn in post_nodes:
            if pn.op_type in (OpType.MEAN, OpType.SUM) and len(pn.inputs) >= 1:
                mul_inp = pn.inputs[0]
                if (mul_inp.op_type == OpType.MUL
                        and len(mul_inp.inputs) >= 2
                        and mul_inp.inputs[0].id == mul_inp.inputs[1].id):
                    ar_e = ISA_ACTIVATION_REDUCE.get('self_mul')
                    if ar_e:
                        _ar_fuse[pn.id] = (mul_inp, ar_e)
                        _ar_skip.add(mul_inp.id)

        for node in post_nodes:
            if node.id in _ar_skip:
                continue  # Fused into activation_reduce below

            # Inline activation_reduce fusion (self_mul + reduction)
            if node.id in _ar_fuse:
                mul_node, ar_e = _ar_fuse[node.id]
                data_node = mul_node.inputs[0]
                data_var = gvar.get(data_node.id) or loaded.get(data_node.id)
                if data_var:
                    rv = f"v_{node.id}"
                    self._p_alloc(rv, f"{tile_m}, 1", "nl.float32", "nl.sbuf")
                    self._line(f"_ = nisa.activation_reduce(op={ar_e['op']}, "
                               f"data={data_var}, reduce_op={ar_e['reduce_op']}, "
                               f"reduce_res={rv})")
                    if node.op_type == OpType.MEAN:
                        inp_s = data_node.shape
                        N_r = inp_s[-1] if len(inp_s) >= 2 else 1
                        self._line(f"{rv} = nisa.tensor_scalar(data={rv}, "
                                   f"op0=np.multiply, operand0={1.0 / N_r})")
                    gvar[node.id] = rv
                    continue

            entry = COMPUTE_TABLE.get(node.op_type)
            if entry is None:
                continue
            num_inputs, template = entry
            ivars = []
            for inp in node.inputs[:num_inputs]:
                if inp.op_type == OpType.CONSTANT:
                    ivars.append(repr(float(inp.params.get('value', 0))))
                elif inp.id in gvar:
                    ivars.append(gvar[inp.id])
                elif inp.id in loaded:
                    ivars.append(loaded[inp.id])
                else:
                    var = f"t_{inp.id}_{node.id}"
                    buf = self._buf(inp)
                    s = inp.shape
                    ibp = self._bp(batch, s)
                    if len(s) >= 2:
                        re = self._sx("i_m", tile_m, s[-2], M)
                        c = s[-1]
                        self._p_load(var, buf, f"{ibp}{re}, 0:{c}")
                        if s[-2] == 1 and tile_m > 1:
                            self._line(f"{var} = nl.broadcast_to({var}, "
                                       f"shape=({tile_m}, {c}))")
                    elif len(s) == 1:
                        self._p_load(var, buf, f"0:1, 0:{s[0]}")
                        if tile_m > 1:
                            self._line(f"{var} = nl.broadcast_to({var}, "
                                       f"shape=({tile_m}, {s[0]}))")
                    else:
                        var = "0"
                    loaded[inp.id] = var
                    ivars.append(var)
            rv = f"v_{node.id}"
            self._p_compute(rv, template, ivars)
            gvar[node.id] = rv

        # Collect node IDs that need HBM stores: external outputs +
        # nodes consumed by post-reduction TRANSPOSE (standalone emission)
        _transpose_input_ids = set()
        for n in post_transpose:
            for inp in n.inputs:
                _transpose_input_ids.add(inp.id)

        # Store external outputs and TRANSPOSE-consumed intermediates
        _stored = set()
        for out_node in group.external_outputs:
            if out_node.id in gvar and out_node.id in self.hbm_bufs:
                obp = self._bp(batch, out_node.shape)
                os = out_node.shape
                if len(os) >= 2:
                    store_slice = f"{obp}i_m:i_m+{tile_m}, 0:{os[-1]}"
                else:
                    store_slice = f"0:1, 0:1"
                self._p_store(self.hbm_bufs[out_node.id], store_slice,
                              gvar[out_node.id])
                _stored.add(out_node.id)

        # Store intermediates consumed by standalone TRANSPOSE
        for nid in _transpose_input_ids:
            if nid in _stored:
                continue
            if nid in gvar and nid in self.hbm_bufs:
                node = next((n for n in group_topo if n.id == nid), None)
                if node and len(node.shape) >= 2:
                    obp = self._bp(batch, node.shape)
                    store_slice = f"{obp}i_m:i_m+{tile_m}, 0:{node.shape[-1]}"
                    self._p_store(self.hbm_bufs[nid], store_slice, gvar[nid])

        self._out()  # i_m
        self._line()
        self._close_batch(batch)

        # Emit TRANSPOSE nodes standalone (excluded from fused loop)
        for n in post_transpose:
            self._emit_node_standalone(n, group)

    # =================================================================
    # STREAMING GROUP (online reduction with correction table)
    # =================================================================

    def _emit_group_streaming_indirect(self, group, graph, schedule,
                                         group_topo, ext_output_ids):
        """Schedule-indexed streaming: K-loop driven by runtime schedule.

        Used for bucketed attention where each M-block attends to a subset
        of K-blocks determined by a schedule tensor. Each K iteration loads
        one (PMAX, D) K-tile and V-tile at the schedule-provided index.

        Pattern:
          K_3d = K.reshape((NUM_S, PMAX, D))
          V_3d = V.reshape((NUM_S, PMAX, D))
          for i_m in affine_range(NUM_M):
            Q_T = dma_transpose(Q[m_block])
            Q_T *= scale
            for i_k in sequential_range(K_BLOCKS):
              k_idx = load(schedule[i_m, i_k])
              K_tile = load(K_3d[k_idx])
              V_tile = load(V_3d[k_idx])
              scores = Q_T @ nc_transpose(K_tile)
              [optional: scores += score_mask]
              online softmax (correction, activation_reduce)
              acc += exp_scores @ V_tile
            result = acc / running_sum
            store(out[m_block])
        """
        dispatch_info = group.dispatch_info

        # Find matmul nodes
        matmuls = [n for n in group_topo if n.op_type == OpType.MATMUL]
        if len(matmuls) < 2:
            for n in group_topo:
                self._emit_node_standalone(n, group)
            return

        mm_scores = matmuls[0]  # Q @ K.T → scores
        mm_output = matmuls[1]  # exp_scores @ V → output

        left_scores = mm_scores.inputs[0]   # Q
        right_scores = mm_scores.inputs[1]  # K.T or K
        right_output = mm_output.inputs[1]  # V

        # Resolve transposes
        group_ids = {n.id for n in group_topo}
        q_source = left_scores
        if left_scores.op_type == OpType.TRANSPOSE and left_scores.id in group_ids:
            q_source = left_scores.inputs[0]

        k_source = right_scores
        if right_scores.op_type == OpType.TRANSPOSE and right_scores.id in group_ids:
            k_source = right_scores.inputs[0]

        v_source = right_output
        if right_output.op_type == OpType.TRANSPOSE and right_output.id in group_ids:
            v_source = right_output.inputs[0]

        M = mm_scores.shape[-2]
        D = q_source.shape[-1]      # Head dim
        N_out = mm_output.shape[-1]  # V dim
        K_total = k_source.shape[-2] if k_source.shape[-2] != D else k_source.shape[-1]
        # K_total is the full S dimension
        num_s = K_total // PMAX      # Total K-blocks
        num_m = max(1, M // PMAX)    # M-blocks
        k_blocks = dispatch_info.get('max_iterations', num_s)

        q_buf = self._buf(q_source)
        k_buf = self._buf(k_source)
        v_buf = self._buf(v_source)

        # Resolve schedule and score_mask buffers
        sched_name = dispatch_info.get('tile_map', 'k_schedule')
        sched_buf = sched_name
        score_mask_buf = None
        for ext in group.external_inputs:
            if ext.name == sched_name:
                sched_buf = self.var_map.get(ext.id, sched_name)
            sm_name = dispatch_info.get('score_mask')
            if sm_name and ext.name == sm_name:
                score_mask_buf = self.var_map.get(ext.id, sm_name)

        has_variable_length = dispatch_info.get('variable_length', False)

        # Find output
        out_buf = self.hbm_bufs.get(mm_output.id, "out")
        for n in group.external_outputs:
            if n.id in ext_output_ids and n.id in self.hbm_bufs:
                out_buf = self.hbm_bufs[n.id]
                break

        # Detect scale factor (DIV or MUL by constant between mm_scores and softmax)
        q_scale_factor = None
        for n in group_topo:
            if n.op_type == OpType.DIV and len(n.inputs) == 2:
                if n.inputs[0].id == mm_scores.id:
                    c = n.inputs[1]
                    if c.op_type == OpType.CONSTANT and c.params.get('value') is not None:
                        val = float(c.params['value'])
                        if val > 0:
                            q_scale_factor = 1.0 / val
            elif n.op_type == OpType.MUL and len(n.inputs) == 2:
                for i, inp in enumerate(n.inputs):
                    if inp.id == mm_scores.id:
                        other = n.inputs[1 - i]
                        if other.op_type == OpType.CONSTANT and other.params.get('value') is not None:
                            q_scale_factor = float(other.params['value'])

        # === Emit code ===
        self._line(f"# === Bucketed Attention: ({M},{D}) @ ({K_total},{D}).T "
                   f"-> ({M},{K_total}) softmax @ ({K_total},{N_out}) -> ({M},{N_out}) ===")
        self._line(f"# K-blocks: {k_blocks} of {num_s} (schedule-indexed)")
        self._line()

        # Reshape K, V to 3D
        self._line(f"{k_buf}_3d = {k_buf}.reshape(({num_s}, {PMAX}, {D}))")
        self._line(f"{v_buf}_3d = {v_buf}.reshape(({num_s}, {PMAX}, {N_out}))")
        self._line()

        # M-loop
        self._p_loop_n("s_i_m", num_m)
        self._line(f"s_m_start = s_i_m * {PMAX}")
        self._line()

        # Step 3: Load Q and pre-scale
        self._line(f"s_lhs = nl.ndarray((1, nl.par_dim({PMAX}), {PMAX}), "
                   f"dtype=nl.float16, buffer=nl.sbuf)")
        self._line(f"s_lhs[0] = nisa.dma_transpose("
                   f"{q_buf}[s_m_start:s_m_start + {PMAX}, 0:{D}])")
        if q_scale_factor is not None:
            self._line(f"s_lhs[0] = s_lhs[0] * {q_scale_factor}")
        self._line()

        # Step 4: Init running state
        self._line(f"s_running_max = nl.full((nl.par_dim({PMAX}), 1), "
                   f"fill_value=-1e30, dtype=nl.float32, buffer=nl.sbuf)")
        self._line(f"s_running_sum = nl.zeros((nl.par_dim({PMAX}), 1), "
                   f"dtype=nl.float32, buffer=nl.sbuf)")
        self._line(f"s_acc = nl.zeros((nl.par_dim({PMAX}), {N_out}), "
                   f"dtype=nl.float32, buffer=nl.sbuf)")
        self._line()

        # Step 5: K-loop (sequential, schedule-indexed)
        self._line(f"# K-scheduled: iterate {k_blocks} K-blocks per M-block")
        self._p_loop_indirect("s_i_s", k_blocks)

        # Load schedule index
        self._line(f"s_k_idx_tile = nl.load({sched_buf}[s_i_m, "
                   f"s_i_s:s_i_s + 1], dtype=np.int32)")
        self._line(f"s_k_idx = s_k_idx_tile[0, 0]")

        # Prefetch V
        self._line(f"s_v_tile = nl.load({v_buf}_3d[s_k_idx])")
        self._line()

        # Stage 1: Produce scores
        self._line(f"# Stage 1: scores = Q.T @ K_tile.T")
        self._line(f"s_k_raw = nl.load({k_buf}_3d[s_k_idx])")
        self._line(f"s_k_t = nisa.nc_transpose(s_k_raw)")
        self._line(f"s_psum = nl.zeros(({PMAX}, {PMAX}), dtype=nl.float32, buffer=nl.psum)")
        self._line(f"s_psum += nisa.nc_matmul(s_lhs[0], s_k_t)")
        self._line(f"s_scores = nl.copy(s_psum, dtype=nl.float32)")

        # Variable-length: apply score_mask
        if has_variable_length and score_mask_buf:
            self._line(f"# Variable-length: additive mask (0.0=valid, -65504.0=invalid)")
            self._line(f"s_vl_mask_off = (s_i_m * {k_blocks} + s_i_s) * {PMAX}")
            self._line(f"s_vl_mask_col = nl.load({score_mask_buf}"
                       f"[s_vl_mask_off:s_vl_mask_off + {PMAX}, 0:1])")
            self._line(f"s_vl_mask_bcast = nl.broadcast_to(s_vl_mask_col, "
                       f"shape=({PMAX}, {PMAX}))")
            self._line(f"s_scores = s_scores + s_vl_mask_bcast")
        self._line()

        # Stage 2: Online softmax
        self._line(f"# Stage 2: online softmax")
        self._line(f"s_tile_max = nl.max(s_scores, axis=1, keepdims=True)")
        self._line(f"s_old_max = nl.copy(s_running_max, dtype=nl.float32)")
        self._line(f"s_new_max = nl.maximum(s_running_max, s_tile_max)")
        self._line(f"s_running_max[0:{PMAX}, 0:1] = s_new_max")
        self._line(f"s_correction = nl.exp(s_old_max - s_running_max)")
        self._line(f"s_running_sum[0:{PMAX}, 0:1] = s_running_sum * s_correction")
        self._line(f"s_corr_bcast = nl.broadcast_to(s_correction, shape=({PMAX}, {N_out}))")
        self._line(f"s_acc[0:{PMAX}, 0:{N_out}] = s_acc * s_corr_bcast")
        self._line(f"s_neg_max = nisa.tensor_scalar(s_running_max, "
                   f"op0=nl.multiply, operand0=-1.0)")
        self._line(f"s_tile_sum = nl.zeros((nl.par_dim({PMAX}), 1), "
                   f"dtype=nl.float32, buffer=nl.sbuf)")
        self._line(f"s_exp = nisa.activation_reduce(op=nl.exp, data=s_scores, "
                   f"reduce_op=nl.add, reduce_res=s_tile_sum, bias=s_neg_max)")
        self._line(f"s_running_sum[0:{PMAX}, 0:1] = s_running_sum + s_tile_sum")
        self._line()

        # Stage 3: Consume — exp_scores @ V
        self._line(f"# Stage 3: acc += exp_scores @ V_tile")
        self._line(f"s_exp_f16 = nl.copy(s_exp, dtype=nl.float16)")
        self._line(f"s_exp_t = nisa.nc_transpose(s_exp_f16)")
        self._line(f"s_psum_v = nl.zeros(({PMAX}, {N_out}), dtype=nl.float32, buffer=nl.psum)")
        self._line(f"s_psum_v += nisa.nc_matmul(s_exp_t, s_v_tile)")
        self._line(f"s_acc[0:{PMAX}, 0:{N_out}] = nisa.tensor_tensor("
                   f"data1=s_acc, data2=s_psum_v, op=np.add)")
        self._line()

        self._out()  # K-loop
        self._line()

        # Finalize: normalize by running_sum
        self._line(f"# Finalize: normalize by softmax sum")
        self._line(f"s_inv_sum = nl.divide(1.0, s_running_sum)")
        self._line(f"s_inv_bcast = nl.broadcast_to(s_inv_sum, shape=({PMAX}, {N_out}))")
        self._line(f"s_acc = s_acc * s_inv_bcast")
        self._line(f"nl.store({out_buf}[s_m_start:s_m_start + {PMAX}, 0:{N_out}], value=s_acc)")
        self._line()

        self._out()  # M-loop
        self._line()

    def _emit_group_recurrence(self, group, graph):
        """Emit STACK-anchored recurrence using tensor_tensor_scan HW instruction.

        Pattern (Mamba SSM): h[t] = exp(delta*A) * h[t-1] + delta*B*u[t]
        Uses nki.isa.tensor_tensor_scan to process L timesteps in hardware,
        instead of L sequential VectorE steps.

        Layout: data is (PMAX, L) with scan along L (free dim).
        For each state dimension, compute deltaA, deltaBu, scan, C*scan, accumulate.
        """
        ri = group.recurrence_info
        L = ri['L']
        carry_shape = ri['carry_shape']      # e.g., (1, 256, 16)
        output_shape = ri['output_shape']     # e.g., (1, 16, 256)
        timestep_inputs = ri['timestep_inputs']
        loop_invariant = ri['loop_invariant_inputs']
        precomputed_inputs = ri.get('precomputed_inputs', {})
        stack_node = ri['stack_node']

        PMAX = 128

        # Determine D dimension (the one to tile) and N dimension (state)
        B_batch = carry_shape[0] if len(carry_shape) == 3 else 1
        D = carry_shape[1] if len(carry_shape) == 3 else carry_shape[0]
        N = carry_shape[2] if len(carry_shape) == 3 else carry_shape[1]
        n_d_tiles = (D + PMAX - 1) // PMAX
        n_l_blocks = max(1, L // PMAX)  # L-blocks for transpose loading

        # Output buffer — scan output is (D, L), transposed from (L, D)
        out_buf = self.var_map.get(stack_node.id, f"out")

        # Identify input buffers from timestep_inputs and loop_invariant.
        # Mamba pattern: Delta(D-indexed), B(N-indexed, in carry update),
        # C(N-indexed, in output), A(loop-invariant).
        #
        # To distinguish B from C: analyze t0 compute graph.
        # B is used in the MUL chain that feeds the carry ADD.
        # C is used in the MUL that feeds the output SUM.
        delta_buf = None
        a_buf = None
        n_indexed_inputs = {}  # name -> buf
        for name, info in timestep_inputs.items():
            buf = self.var_map.get(info['node'].id, name)
            shape = info['shape']
            last_dim = shape[-1]
            if last_dim == D:
                delta_buf = buf
            elif last_dim == N:
                n_indexed_inputs[name] = buf
        for name, node in loop_invariant.items():
            a_buf = self.var_map.get(node.id, name)

        # Identify B vs C from compute graph structure.
        # B feeds the carry chain (its node feeds MUL → ... → carry ADD).
        # C feeds the output chain (its node feeds MUL → SUM).
        carry_node = ri['carry_node']
        compute_nodes = ri['compute_nodes']
        t0_nodes = ri['t0_nodes']

        # Walk backwards from carry_node to find which N-indexed input is B
        def _find_n_input_ancestor(node, visited=None):
            """Find timestep_inputs name of N-indexed ancestor."""
            if visited is None:
                visited = set()
            if node.id in visited:
                return None
            visited.add(node.id)
            if node.op_type == OpType.INPUT and node.name in n_indexed_inputs:
                return node.name
            if node.op_type == OpType.SELECT:
                src = node.inputs[0]
                if src.op_type == OpType.INPUT and src.name in n_indexed_inputs:
                    return src.name
            if node.op_type == OpType.VIEW:
                src = node.inputs[0]
                r = _find_n_input_ancestor(src, visited)
                if r:
                    return r
            for inp in node.inputs:
                r = _find_n_input_ancestor(inp, visited)
                if r:
                    return r
            return None

        b_name = _find_n_input_ancestor(carry_node)
        c_name = None
        for name in n_indexed_inputs:
            if name != b_name:
                c_name = name
                break

        b_buf = n_indexed_inputs.get(b_name)
        c_buf = n_indexed_inputs.get(c_name)

        if b_buf is None or c_buf is None:
            # Fallback: use order
            names = list(n_indexed_inputs.keys())
            b_buf = n_indexed_inputs[names[0]]
            c_buf = n_indexed_inputs[names[1]] if len(names) > 1 else b_buf

        # Precomputed input (x_inner from input projection)
        pc_buf = None
        for key, info in precomputed_inputs.items():
            pc_node = info['node']
            pc_buf = self.var_map.get(pc_node.id) or self.hbm_bufs.get(pc_node.id)
            if pc_buf is None:
                pc_buf = self._buf(pc_node)

        self._line(f"# === Recurrence (tensor_tensor_scan): L={L}, D={D}, N_state={N} ===")
        self._line()

        # Outer D-tile loop
        self._p_loop_n("i_d", n_d_tiles, seq=False)
        self._line(f"ch_start = i_d * {PMAX}")

        # Accumulator for sum across N_state dimensions: (PMAX, L)
        self._line(f"scanC_accum = nl.zeros((nl.par_dim({PMAX}), {L}), dtype=nl.float32, buffer=nl.sbuf)")
        self._line()

        # Hoist state-invariant loads OUTSIDE i_state loop:
        # Delta and u_tile depend only on i_d (D-channel), not i_state.
        # Load Delta tile: (PMAX, L) — Delta is [1, L, D], need transpose
        self._line(f"delta_tile = nl.ndarray((nl.par_dim({PMAX}), {L}), dtype=nl.float16, buffer=nl.sbuf)")
        for i_l in range(n_l_blocks):
            l_off = i_l * PMAX
            self._line(f"delta_tile[:, {l_off}:{l_off + PMAX}] = nisa.nc_transpose("
                       f"nl.load({delta_buf}[0, {l_off}:{l_off + PMAX}, ch_start:ch_start+{PMAX}]))")

        # Load u (x_inner[ch, L]) — same transpose pattern, also state-invariant
        if pc_buf:
            self._line(f"u_tile = nl.ndarray((nl.par_dim({PMAX}), {L}), dtype=nl.float16, buffer=nl.sbuf)")
            for i_l in range(n_l_blocks):
                l_off = i_l * PMAX
                self._line(f"u_tile[:, {l_off}:{l_off + PMAX}] = nisa.nc_transpose("
                           f"nl.load({pc_buf}[0, {l_off}:{l_off + PMAX}, ch_start:ch_start+{PMAX}]))")

        # Precompute deltaU = delta * u outside state loop (state-invariant)
        if pc_buf:
            self._line(f"deltaU = nisa.tensor_tensor(delta_tile, u_tile, op=nl.multiply)")
        self._line()

        # Inner state loop
        self._p_loop_n("i_state", N, seq=False)

        # Load A[ch, state] — single column (state-dependent)
        self._line(f"A_col = nl.load({a_buf}[ch_start:ch_start+{PMAX}, i_state])")

        # deltaA = exp(delta * A)
        self._line(f"A_f32 = nl.copy(A_col, dtype=nl.float32)")
        self._line(f"deltaA = nisa.activation(op=nl.exp, data=delta_tile, scale=A_f32)")
        self._line()

        # Load B[state, L] — B is [1, L, N_state] (state-dependent)
        self._line(f"B_tile = nl.ndarray((nl.par_dim(1), {L}), dtype=nl.float16, buffer=nl.sbuf)")
        for i_l in range(n_l_blocks):
            l_off = i_l * PMAX
            self._line(f"B_tile[:, {l_off}:{l_off + PMAX}] = nisa.nc_transpose("
                       f"nl.load({b_buf}[0, {l_off}:{l_off + PMAX}, i_state:i_state+1]))")

        # deltaBu = deltaU * B (deltaU hoisted, B is state-dependent)
        if not pc_buf:
            self._line(f"deltaU = delta_tile")
        self._line(f"B_bcast = B_tile.broadcast_to(({PMAX}, {L}))")
        self._line(f"deltaBu = nisa.tensor_tensor(deltaU, B_bcast, op=nl.multiply)")
        self._line()

        # Associative scan: h[t] = deltaA[t] * h[t-1] + deltaBu[t]
        self._line(f"scan_res = nisa.tensor_tensor_scan(deltaA, deltaBu, initial=0, "
                   f"op0=np.multiply, op1=np.add)")
        self._line()

        # Load C[state, L]
        self._line(f"C_tile = nl.ndarray((nl.par_dim(1), {L}), dtype=nl.float16, buffer=nl.sbuf)")
        for i_l in range(n_l_blocks):
            l_off = i_l * PMAX
            self._line(f"C_tile[:, {l_off}:{l_off + PMAX}] = nisa.nc_transpose("
                       f"nl.load({c_buf}[0, {l_off}:{l_off + PMAX}, i_state:i_state+1]))")

        # scanC = scan_res * C, accumulate
        self._line(f"C_bcast = C_tile.broadcast_to(({PMAX}, {L}))")
        self._line(f"scanC = nisa.tensor_tensor(scan_res, C_bcast, op=nl.multiply)")
        self._line(f"scanC_accum[0:{PMAX}, 0:{L}] += scanC")

        self._line()
        self._out()  # i_state loop

        # Store scan output back to out_buf in (L, D) layout.
        # scanC_accum is (PMAX, L), need to transpose and store at out_buf[0, l, ch].
        self._line(f"scanC_f16 = nl.copy(scanC_accum, dtype=nl.float16)")
        for i_l in range(n_l_blocks):
            l_off = i_l * PMAX
            self._line(f"nl.store({out_buf}[0, {l_off}:{l_off + PMAX}, ch_start:ch_start+{PMAX}], "
                       f"value=nisa.nc_transpose(scanC_f16[:, {l_off}:{l_off + PMAX}]))")

        self._out()  # i_d loop
        self._line()

    def _emit_group_streaming(self, group, graph, schedule, group_topo,
                               ext_output_ids):
        """Streaming pattern: STREAMING K dimension with online reduction.

        Groups with a STREAMING dimension use running accumulators that
        maintain state across sequential iterations. Corrections for
        running statistics changes are read from CORRECTION_TABLE.

        Pattern:
          for i_m in affine_range(M):
            init running_max, running_sum, acc
            for i_k in sequential_range(K):   # STREAMING
              Stage 1: Produce scores (upstream matmul)
              Stage 2: Online reduction (decomposed softmax primitives)
              Stage 3: Consume (downstream matmul)
            Finalize: normalize by running_sum
            Store result
        """
        # Find streaming dimension
        streaming_dim = None
        for d in group.dims.values():
            if d.role == DimRole.STREAMING:
                streaming_dim = d
                break
        if streaming_dim is None:
            # Fallback: emit nodes standalone
            for n in group_topo:
                self._emit_node_standalone(n, group)
            return

        # Find matmul nodes (upstream producer, downstream consumer)
        matmuls = [n for n in group_topo if n.op_type == OpType.MATMUL]
        if len(matmuls) < 2:
            # Not a full streaming pattern, emit standalone
            for n in group_topo:
                self._emit_node_standalone(n, group)
            return

        mm_scores = matmuls[0]  # Q @ K^T -> scores
        mm_output = matmuls[1]  # weights @ V -> output

        # Determine dimensions
        left_scores = mm_scores.inputs[0]  # Q (or T(Q))
        right_scores = mm_scores.inputs[1]  # K^T (or K)
        right_output = mm_output.inputs[1]  # V

        # Resolve TRANSPOSE nodes in the group to their actual HBM-backed sources.
        # When a matmul input is a fused TRANSPOSE, its HBM buffer is never populated.
        # We trace through to the real source and adjust load coordinates.
        group_ids = {n.id for n in group_topo}
        q_transposed = False
        q_source = left_scores
        if left_scores.op_type == OpType.TRANSPOSE and left_scores.id in group_ids:
            q_source = left_scores.inputs[0]
            q_transposed = True

        k_transposed = False
        k_source = right_scores
        if right_scores.op_type == OpType.TRANSPOSE and right_scores.id in group_ids:
            k_source = right_scores.inputs[0]
            k_transposed = True

        v_transposed = False
        v_source = right_output
        if right_output.op_type == OpType.TRANSPOSE and right_output.id in group_ids:
            v_source = right_output.inputs[0]
            v_transposed = True

        # Resolve REPEAT_INTERLEAVE on K/V sources (GQA pattern):
        # Look through to original source, track repeat factor for batch indexing.
        k_repeat_factor = 1
        k_repeat_axis = -1
        if k_source.op_type == OpType.REPEAT_INTERLEAVE:
            k_repeat_factor = k_source.params.get('repeat_count', 1)
            k_repeat_axis = k_source.params.get('axis', 0)
            k_source = k_source.inputs[0]
        v_repeat_factor = 1
        v_repeat_axis = -1
        if v_source.op_type == OpType.REPEAT_INTERLEAVE:
            v_repeat_factor = v_source.params.get('repeat_count', 1)
            v_repeat_axis = v_source.params.get('axis', 0)
            v_source = v_source.inputs[0]

        # Detect Q flat source: when Q goes through VIEW(flat→heads) +
        # non-final-dim TRANSPOSE(head_swap), read from the flat source
        # with head offset, avoiding the batch indexing mismatch.
        q_flat_buf = None
        q_flat_shape = None
        q_chain = left_scores
        if q_chain.op_type == OpType.TRANSPOSE:
            tdims = q_chain.params.get('transpose_dims')
            if tdims:
                ndim_q = len(q_chain.shape)
                d0, d1 = tdims
                if d0 < 0: d0 += ndim_q
                if d1 < 0: d1 += ndim_q
                if {d0, d1} != {ndim_q - 2, ndim_q - 1}:
                    q_view = q_chain.inputs[0] if q_chain.inputs else None
                    if (q_view and q_view.op_type == OpType.VIEW
                            and q_view.inputs):
                        q_flat_node = q_view.inputs[0]
                        flat_last = q_flat_node.shape[-1]
                        view_last2 = q_view.shape[-2:]
                        if flat_last == view_last2[0] * view_last2[1]:
                            q_flat_buf = self._buf(q_flat_node)
                            q_flat_shape = q_flat_node.shape
                            q_source = q_flat_node
                            q_transposed = False

        # Detect V flat source: when V goes through VIEW(flat→heads) +
        # non-final-dim TRANSPOSE(head_swap), we can read directly from
        # the flat matmul output with head offset, avoiding the batch
        # indexing mismatch of the non-final-dim transpose.
        v_flat_buf = None
        v_flat_shape = None
        v_chain = right_output
        if v_chain.op_type == OpType.TRANSPOSE:
            tdims = v_chain.params.get('transpose_dims')
            if tdims:
                ndim_v = len(v_chain.shape)
                d0, d1 = tdims
                if d0 < 0: d0 += ndim_v
                if d1 < 0: d1 += ndim_v
                if {d0, d1} != {ndim_v - 2, ndim_v - 1}:
                    # Non-final-dim transpose → check for VIEW→flat chain
                    v_view = v_chain.inputs[0] if v_chain.inputs else None
                    if (v_view and v_view.op_type == OpType.VIEW
                            and v_view.inputs):
                        v_flat_node = v_view.inputs[0]
                        flat_last = v_flat_node.shape[-1]
                        view_last2 = v_view.shape[-2:]
                        if flat_last == view_last2[0] * view_last2[1]:
                            v_flat_buf = self._buf(v_flat_node)
                            v_flat_shape = v_flat_node.shape
                            # Override: read from flat source, no transpose
                            v_source = v_flat_node
                            v_transposed = False

        M = mm_scores.shape[-2]
        K = streaming_dim.size
        N_scores = mm_scores.shape[-1]  # K dim of attention
        N_out = mm_output.shape[-1]     # V dim
        D_q = left_scores.shape[-1]     # Head dim (Q dimension for matmul)

        # M < 2 yields degenerate tiles (par_dim(1), 1-row dma_transpose),
        # which are not supported; fall back to standalone emission.
        if M < 2:
            for n in group_topo:
                self._emit_node_standalone(n, group)
            return

        # Tile sizes
        tm = self._find_tile(M, PMAX)
        # Streaming tile: prefer full K (n_k=1) when total SBUF fits.
        # Full-K avoids online softmax overhead and enables NCC pipelining
        # across M tiles. Only cap when SBUF truly overflows.
        _max_stream = MAX_STREAM_TILE
        # Check if full-K scores + preloaded K/V + working set fits in SBUF
        _full_k_scores_bytes = tm * K * 4  # scores buffer (float32)
        _full_k_exp_bytes = tm * K * 2     # exp_scores buffer (float16)
        _q_bytes = max(1, D_q // PMAX) * PMAX * tm * 2  # Q subtiles
        _acc_bytes = tm * N_out * 4        # accumulator (float32)
        # K preload: (K/TILE_N) tiles of (PMAX, TILE_N)
        _k_pre_sub_est = min(K, TILE_N)
        _n_k_pre_est = max(1, K // _k_pre_sub_est)
        _k_pre_bytes_est = _n_k_pre_est * PMAX * _k_pre_sub_est * 2
        # V preload: (K/PMAX) tiles of (PMAX, N_out)
        _n_v_pre_est = max(1, K // PMAX)
        _v_pre_bytes_est = _n_v_pre_est * min(PMAX, K) * N_out * 2
        _total_sbuf_est = (_full_k_scores_bytes + _full_k_exp_bytes +
                           _q_bytes + _acc_bytes +
                           _k_pre_bytes_est + _v_pre_bytes_est)
        if _total_sbuf_est > SBUF_BUDGET and K > TILE_N:
            # Full-K doesn't fit: cap streaming tile to reduce SBUF pressure
            _max_stream = min(MAX_STREAM_TILE, max(TILE_N, (256 * 1024) // (tm * 4)))
        # The compiler allocates the scores buffer (tm × tk × 4 bytes) per
        # head×M-tile iteration; cap tk so the total stays under 2GB
        # (compiler tensor size limit).
        _n_batch_iters = 1
        for d in group.dims.values():
            if d.role == DimRole.BATCH:
                _n_batch_iters *= d.size
        _n_m_iters = max(1, M // tm)
        _ncc_total_scores = _n_batch_iters * _n_m_iters * tm * K * 4
        if _ncc_total_scores > 2 * 1024**3:  # > 2GB
            # Cap streaming tile to keep NCC allocation under 2GB
            _safe_k = (2 * 1024**3) // (_n_batch_iters * _n_m_iters * tm * 4)
            _safe_k = max(TILE_N, (_safe_k // TILE_N) * TILE_N)  # align to TILE_N
            _max_stream = min(_max_stream, _safe_k)
        tk = self._find_tile(K, _max_stream)
        tn_scores = self._find_tile(N_scores, PMAX)
        tn_out = self._find_tile(N_out, PMAX)
        n_k = max(1, K // tk)
        # Number of sub-matmul chunks within one streaming tile
        n_sub = max(1, tk // TILE_N)  # e.g. 2048/512 = 4 sub-matmuls

        # Get HBM buffers (from resolved sources, not fused transposes)
        q_buf = self._buf(q_source)
        k_buf = self._buf(k_source)
        v_buf = self._buf(v_source)

        # Override Q buf if flat source detected (same as V flat handling)
        if q_flat_buf:
            q_buf = q_flat_buf

        # Emit prologue: if Q (or K/V) source is computed within the group,
        # no prior group populates its HBM buffer. Emit the upstream chain
        # as standalone nodes before the streaming loop.
        emitted_prologue = set()
        for src in (q_source, k_source, v_source):
            if src.id in group_ids and not src.is_input():
                # Collect all upstream nodes within the group
                prologue_ids = set()
                stack = [src.id]
                while stack:
                    nid = stack.pop()
                    if nid in prologue_ids or nid not in group_ids:
                        continue
                    nd = None
                    for n in group_topo:
                        if n.id == nid:
                            nd = n
                            break
                    if nd is None or nd.is_input():
                        continue
                    if nd.op_type in (OpType.CONSTANT, OpType.VIEW):
                        continue
                    prologue_ids.add(nid)
                    for inp in nd.inputs:
                        stack.append(inp.id)
                # Emit in topological order, skip already-emitted
                for n in group_topo:
                    if n.id in prologue_ids and n.id not in emitted_prologue:
                        emitted_prologue.add(n.id)
                        if n.op_type in STRUCTURAL_OPS and n.op_type != OpType.VIEW:
                            self._emit_structural(n)
                        else:
                            self._emit_node_standalone(n, group)

        # Find mask info for tile skipping
        mask_info = group.mask_info
        mask_type = mask_info.get('mask_type') if mask_info else None

        # Batch handling
        batch = self._open_batch(mm_output.shape[:-2])
        obp = self._bpf(batch)

        # RHS preloading: hoist K and V loads outside the M-loop when they
        # fit in SBUF. This eliminates redundant HBM reads in the K-loop.
        # K preload: transpose K from (S, D) to 3D (n_k_tiles, D, sub_n)
        # where sub_n = TILE_N for k_d_on_partition, PMAX otherwise.
        # V preload: 3D (n_v_total, PMAX, V_n)
        kbp = self._bp_repeat(batch, k_source.shape, k_repeat_factor, k_repeat_axis)
        vbp = self._bp_repeat(batch, v_source.shape, v_repeat_factor, v_repeat_axis)
        V_actual_n = right_output.shape[-1]

        # V flat source: compute head offset and batch prefix for flat buffer.
        # The flat source has fewer batch dims than the streaming group
        # (e.g., (1,512,4096) vs streaming batch (1,32)). The head dim
        # is encoded in the last dim, accessed via head offset variable.
        if v_flat_buf:
            flat_ndim_batch = len(v_flat_shape) - 2
            if flat_ndim_batch > 0:
                vbp = ", ".join(batch[:flat_ndim_batch]) + ", "
            else:
                vbp = ""
            self._line(f"vl_n_v = ({batch[-1]}) * {V_actual_n}")
            v_buf = v_flat_buf

        # Determine K source layout
        k_src_shape = k_source.shape
        k_src_last2 = k_src_shape[-2:]
        if k_transposed:
            k_d_on_partition = (k_src_last2[-1] == K)
        else:
            k_d_on_partition = (k_src_last2[-1] == K and k_src_last2[-2] != K)
        k_needs_transpose = not k_d_on_partition

        # Calculate preload tile sizes and counts
        # K pre-tile: (D, k_pre_sub) where k_pre_sub = TILE_N.
        # When K is (S, D), we compose each (D, TILE_N) tile from
        # TILE_N/PMAX transposed (PMAX, D) HBM blocks.
        k_pre_sub = min(tk, TILE_N)  # Free dim per K pre-tile (512)
        n_k_pre_per_stream = max(1, tk // k_pre_sub)  # K pre-tiles per streaming tile
        n_k_pre_total = n_k * n_k_pre_per_stream       # Total K pre-tiles
        # Number of PMAX-blocks per K pre-tile (for composed transpose)
        k_blocks_per_tile = max(1, k_pre_sub // PMAX)

        v_pre_chunk = min(PMAX, tk)  # Actual V partition size (clamped for tk < PMAX)
        n_v_pre_per_stream = max(1, tk // PMAX)  # V sub-tiles per streaming tile
        n_v_pre_total = n_k * n_v_pre_per_stream  # Total V pre-tiles

        # SBUF cost: K pre-tiles + V pre-tiles + working set
        k_pre_bytes = n_k_pre_total * PMAX * k_pre_sub * 2  # float16
        v_pre_bytes = n_v_pre_total * v_pre_chunk * V_actual_n * 2  # float16
        # Reserve ~4MB for Q, scores, acc, running stats, exp, etc.
        preload_fits = ((k_pre_bytes + v_pre_bytes) < (SBUF_BUDGET - 4 * 1024 * 1024)
                        and D_q == PMAX)

        if preload_fits:
            # Pre-load K tiles into 3D SBUF ndarray: (n_total, D, k_pre_sub)
            self._line(f"# Pre-load K: {n_k_pre_total} tiles of ({PMAX}, {k_pre_sub})")
            self._line(f"k_pre = nl.ndarray(({n_k_pre_total}, nl.par_dim({PMAX}), {k_pre_sub}), "
                       f"dtype=nl.float16, buffer=nl.sbuf)")
            if k_d_on_partition:
                # K is (D, S): load (D, sub_n) directly
                self._p_loop_n("i_kp", n_k_pre_total)
                self._line(f"kp_start = i_kp * {k_pre_sub}")
                self._line(f"k_pre[i_kp] = nl.load("
                           f"{k_buf}[{kbp}0:{D_q}, kp_start:kp_start+{k_pre_sub}])")
                self._out()
            else:
                # K is (S, D): compose (D, k_pre_sub) tiles from transposed blocks.
                # Load (PMAX, D), transpose to (D, PMAX), place at free-dim offset.
                self._p_loop_n("i_kp", n_k_pre_total)
                self._line(f"kp_base = i_kp * {k_pre_sub}")
                if k_blocks_per_tile == 1:
                    self._line(f"k_pre[i_kp] = nisa.dma_transpose("
                               f"{k_buf}[{kbp}kp_base:kp_base+{PMAX}, 0:{D_q}])")
                else:
                    self._p_loop_n("i_kb", k_blocks_per_tile)
                    self._line(f"kb_off = i_kb * {PMAX}")
                    self._line(f"k_pre[i_kp, :, kb_off:kb_off+{PMAX}] = nisa.dma_transpose("
                               f"{k_buf}[{kbp}kp_base+kb_off:kp_base+kb_off+{PMAX}, 0:{D_q}])")
                    self._out()
                self._out()

            # Pre-load V tiles into 3D SBUF ndarray
            self._line(f"# Pre-load V: {n_v_pre_total} tiles of ({v_pre_chunk}, {V_actual_n})")
            self._line(f"v_pre = nl.ndarray(({n_v_pre_total}, nl.par_dim({v_pre_chunk}), {V_actual_n}), "
                       f"dtype=nl.float16, buffer=nl.sbuf)")
            if v_transposed:
                self._p_loop_n("i_vp", n_v_pre_total)
                self._line(f"vp_start = i_vp * {v_pre_chunk}")
                self._line(f"v_pre[i_vp] = nisa.dma_transpose("
                           f"{v_buf}[{vbp}0:{V_actual_n}, vp_start:vp_start+{v_pre_chunk}])")
                self._out()
            else:
                v_col = "vl_n_v" if v_flat_buf else "0"
                self._p_loop_n("i_vp", n_v_pre_total)
                self._line(f"vp_start = i_vp * {v_pre_chunk}")
                self._line(f"v_pre[i_vp] = nl.load("
                           f"{v_buf}[{vbp}vp_start:vp_start+{v_pre_chunk}, {v_col}:{v_col}+{V_actual_n}])")
                self._out()

        # Outer M loop: use sequential_range when n_k==1 (no K-section loop)
        # to enable NCC pipelining across M tiles. When n_k>1 (online softmax),
        # use affine_range since the sequential K-loop already provides depth.
        m_sequential = (n_k == 1 and M > tm)
        self._p_loop("i_m", 0, M, tm, seq=m_sequential)

        # Initialize running statistics and accumulator
        # acc must hold the full output row (tm x N_out), not just a tile
        if n_k > 1:
            self._line(f"running_max = nl.full(({tm}, 1), -65504.0, "
                       f"dtype=nl.float32, buffer=nl.sbuf)")
            self._p_alloc("running_sum", f"{tm}, 1", "nl.float32", "nl.sbuf")
        self._p_alloc("acc", f"{tm}, {N_out}", "nl.float32", "nl.sbuf")

        # Detect scale factor (DIV/MUL by constant) between scores matmul
        # and softmax. Hoist it to Q pre-multiply to save per-tile division.
        q_scale_factor = None
        self._hoisted_scale_id = None
        scores_check_id = mm_scores.id
        for n in group_topo:
            if n.op_type in (OpType.MATMUL, OpType.TRANSPOSE, OpType.SOFTMAX,
                             OpType.CONSTANT, OpType.VIEW):
                continue
            if scores_check_id not in {inp.id for inp in n.inputs}:
                continue
            if n.op_type == OpType.DIV and len(n.inputs) >= 2:
                const_inp = n.inputs[1] if n.inputs[0].id == scores_check_id else None
                if const_inp and const_inp.op_type == OpType.CONSTANT:
                    val = const_inp.params.get('value', 1.0)
                    q_scale_factor = 1.0 / val
                    self._hoisted_scale_id = n.id
            elif n.op_type == OpType.MUL and len(n.inputs) >= 2:
                const_inp = None
                for inp in n.inputs:
                    if inp.op_type == OpType.CONSTANT and inp.id != scores_check_id:
                        const_inp = inp
                if const_inp:
                    q_scale_factor = const_inp.params.get('value', 1.0)
                    self._hoisted_scale_id = n.id
            scores_check_id = n.id
            break  # Only hoist the first scale op

        # Load Q tile (hoisted outside K loop)
        n_d_tiles = max(1, D_q // PMAX)
        if q_flat_buf:
            # Q comes from flat [B, S, H*Dh] source; use head offset like V
            flat_ndim_batch = len(q_flat_shape) - 2
            if flat_ndim_batch > 0:
                qbp = ", ".join(batch[:flat_ndim_batch]) + ", "
            else:
                qbp = ""
            Q_actual_d = D_q  # head dim
            self._line(f"ql_d_q = ({batch[-1]}) * {Q_actual_d}")
        else:
            qbp = self._bp(batch, q_source.shape)

        # Q buffer: double-buffer when M-loop is sequential for NCC overlap.
        # NCC can overlap DMA load of Q(next tile) with compute of current tile.
        n_q_buf = 2 if m_sequential else 1
        self._line(f"lhs_subtiles = nl.ndarray(({n_q_buf * n_d_tiles}, nl.par_dim({PMAX}), {tm}), "
                   f"dtype=nl.float16, buffer=nl.sbuf)")
        if m_sequential:
            self._line(f"_q_slot = ((i_m // {tm}) % {n_q_buf}) * {n_d_tiles}")
        if D_q > PMAX:
            self._p_loop_n("i_pre", n_d_tiles)
            self._line(f"d_start = i_pre * {PMAX}")
            q_idx = "_q_slot + i_pre" if m_sequential else "i_pre"
            if q_transposed:
                self._line(f"lhs_subtiles[{q_idx}] = nl.load("
                           f"{q_buf}[{qbp}d_start:d_start+{PMAX}, i_m:i_m+{tm}])")
            elif q_flat_buf:
                self._line(f"lhs_subtiles[{q_idx}] = nisa.dma_transpose("
                           f"{q_buf}[{qbp}i_m:i_m+{tm}, ql_d_q+d_start:ql_d_q+d_start+{PMAX}])")
            else:
                self._line(f"lhs_subtiles[{q_idx}] = nisa.dma_transpose("
                           f"{q_buf}[{qbp}i_m:i_m+{tm}, d_start:d_start+{PMAX}])")
            if q_scale_factor is not None:
                self._line(f"lhs_subtiles[{q_idx}] = lhs_subtiles[{q_idx}] * {q_scale_factor}")
            self._out()
        else:
            q_idx = "_q_slot + 0" if m_sequential else "0"
            if D_q < PMAX:
                # D < PMAX: pad Q to PMAX partition dim for nc_matmul
                self._line(f"lhs_subtiles[{q_idx}] = nl.zeros(({PMAX}, {tm}), "
                           f"dtype=nl.float16, buffer=nl.sbuf)")
                if q_transposed:
                    self._line(f"lhs_subtiles[{q_idx}, 0:{D_q}, :] = nl.load("
                               f"{q_buf}[{qbp}0:{D_q}, i_m:i_m+{tm}])")
                elif q_flat_buf:
                    self._line(f"lhs_subtiles[{q_idx}, 0:{D_q}, :] = nisa.dma_transpose("
                               f"{q_buf}[{qbp}i_m:i_m+{tm}, ql_d_q:ql_d_q+{D_q}])")
                else:
                    self._line(f"lhs_subtiles[{q_idx}, 0:{D_q}, :] = nisa.dma_transpose("
                               f"{q_buf}[{qbp}i_m:i_m+{tm}, 0:{D_q}])")
            else:
                if q_transposed:
                    self._line(f"lhs_subtiles[{q_idx}] = nl.load("
                               f"{q_buf}[{qbp}0:{D_q}, i_m:i_m+{tm}])")
                elif q_flat_buf:
                    self._line(f"lhs_subtiles[{q_idx}] = nisa.dma_transpose("
                               f"{q_buf}[{qbp}i_m:i_m+{tm}, ql_d_q:ql_d_q+{D_q}])")
                else:
                    self._line(f"lhs_subtiles[{q_idx}] = nisa.dma_transpose("
                               f"{q_buf}[{qbp}i_m:i_m+{tm}, 0:{D_q}])")
            if q_scale_factor is not None:
                self._line(f"lhs_subtiles[{q_idx}] = lhs_subtiles[{q_idx}] * {q_scale_factor}")

        # Sequential K loop (streaming)
        # When n_k == 1, emit inline (variables defined inside a single-iteration
        # NKI loop are not visible outside it)
        use_k_loop = (n_k > 1)
        if use_k_loop:
            self._p_loop_n("i_k", n_k, seq=True)
            self._line(f"k_start = i_k * {tk}")
        else:
            self._line("k_start = 0")

        # Stage 1: Compute scores = Q @ K^T
        # nc_matmul(stationary, moving) = stationary.T @ moving
        # Q is in lhs_subtiles as (n_d_tiles, D_chunk, tm) — stationary form.
        # K is either pre-loaded (k_pre) or loaded from HBM.
        n_d_tiles = max(1, D_q // PMAX)

        # Q stationary reference (use double-buffer slot when sequential)
        if D_q <= PMAX:
            q_stat = f"lhs_subtiles[{q_idx}]" if m_sequential else "lhs_subtiles[0]"

        if preload_fits and D_q <= PMAX:
            # Use preloaded K: k_pre[idx] is (D, k_pre_sub)
            self._line(f"scores = nl.ndarray((nl.par_dim({tm}), {tk}), "
                       f"dtype=nl.float32, buffer=nl.sbuf)")
            self._p_loop_n("i_sub", n_k_pre_per_stream)
            if use_k_loop:
                self._line(f"k_idx = i_k * {n_k_pre_per_stream} + i_sub")
            else:
                self._line(f"k_idx = i_sub")
            self._line(f"sub_psum = nl.zeros(({tm}, {k_pre_sub}), "
                       f"dtype=nl.float32, buffer=nl.psum)")
            self._line(f"sub_psum += nisa.nc_matmul({q_stat}, k_pre[k_idx])")
            self._line(f"scores[:, i_sub*{k_pre_sub}:(i_sub+1)*{k_pre_sub}] = "
                       f"nl.copy(sub_psum, dtype=nl.float32)")
            self._out()
        elif tk <= PMAX and D_q <= PMAX and tm <= PMAX:
            # Small streaming tile: single matmul, scores in PSUM then copy
            if k_d_on_partition:
                self._p_load("k_raw", k_buf,
                             f"{kbp}0:{D_q}, k_start:k_start+{tk}")
            else:
                self._p_load("k_raw", k_buf,
                             f"{kbp}k_start:k_start+{tk}, 0:{D_q}")
            self._line(f"scores = nl.zeros(({tm}, {tk}), dtype=nl.float32, buffer=nl.psum)")
            if k_needs_transpose:
                self._line(f"k_tile = nisa.dma_transpose(k_raw)")
                self._line(f"scores += nisa.nc_matmul({q_stat}, k_tile)")
            else:
                self._line(f"scores += nisa.nc_matmul({q_stat}, k_raw)")
            self._line(f"scores = nl.copy(scores, dtype=nl.float32)")
        elif tk > PMAX and D_q <= PMAX:
            # Large streaming tile, no preload: sub-matmul decomposition
            if k_d_on_partition:
                sub_n = min(tk, TILE_N)
            else:
                sub_n = PMAX
            n_sub_actual = max(1, tk // sub_n)
            self._line(f"scores = nl.ndarray((nl.par_dim({tm}), {tk}), "
                       f"dtype=nl.float32, buffer=nl.sbuf)")
            self._p_loop_n("i_sub", n_sub_actual)
            self._line(f"sub_k_start = k_start + i_sub * {sub_n}")
            if k_d_on_partition:
                if D_q < PMAX:
                    # Pad K tile from (D_q, sub_n) to (PMAX, sub_n)
                    self._line(f"k_sub_raw = nl.zeros(({PMAX}, {sub_n}), "
                               f"dtype=nl.float16, buffer=nl.sbuf)")
                    self._line(f"k_sub_raw[0:{D_q}, :] = nl.load("
                               f"{k_buf}[{kbp}0:{D_q}, sub_k_start:sub_k_start+{sub_n}])")
                else:
                    self._p_load("k_sub_raw", k_buf,
                                 f"{kbp}0:{D_q}, sub_k_start:sub_k_start+{sub_n}")
            else:
                if D_q < PMAX:
                    # Load (sub_n, D_q), transpose to (D_q, sub_n), pad to (PMAX, sub_n)
                    self._line(f"k_sub_raw = nl.zeros(({PMAX}, {sub_n}), "
                               f"dtype=nl.float16, buffer=nl.sbuf)")
                    self._line(f"k_sub_raw[0:{D_q}, :] = nisa.dma_transpose("
                               f"{k_buf}[{kbp}sub_k_start:sub_k_start+{sub_n}, 0:{D_q}])")
                else:
                    self._p_load("k_sub_raw", k_buf,
                                 f"{kbp}sub_k_start:sub_k_start+{sub_n}, 0:{D_q}")
            self._line(f"sub_psum = nl.zeros(({tm}, {sub_n}), "
                       f"dtype=nl.float32, buffer=nl.psum)")
            if k_needs_transpose and D_q >= PMAX:
                self._line(f"k_sub = nisa.dma_transpose(k_sub_raw)")
                self._line(f"sub_psum += nisa.nc_matmul({q_stat}, k_sub)")
            else:
                self._line(f"sub_psum += nisa.nc_matmul({q_stat}, k_sub_raw)")
            self._line(f"scores[:, i_sub*{sub_n}:(i_sub+1)*{sub_n}] = "
                       f"nl.copy(sub_psum, dtype=nl.float32)")
            self._out()
        else:
            # D > PMAX: use preloaded Q subtiles from lhs_subtiles 3D array
            if tk <= PMAX:
                self._line(f"scores = nl.zeros(({tm}, {tk}), dtype=nl.float32, buffer=nl.psum)")
                self._p_loop_n("i_d", n_d_tiles)
                self._line(f"d_start = i_d * {PMAX}")
                self._line(f"lhs_tile = lhs_subtiles[i_d]")
                if k_d_on_partition:
                    self._p_load("k_sub", k_buf,
                                 f"{kbp}d_start:d_start+{PMAX}, k_start:k_start+{tk}")
                else:
                    self._p_load("k_sub_raw", k_buf,
                                 f"{kbp}k_start:k_start+{tk}, d_start:d_start+{PMAX}")
                    self._line(f"k_sub = nisa.dma_transpose(k_sub_raw)")
                self._line(f"scores += nisa.nc_matmul(lhs_tile, k_sub)")
                self._out()
                self._line(f"scores = nl.copy(scores, dtype=nl.float32)")
            else:
                # D > PMAX AND tk > PMAX: sub-matmul over both D and K chunks
                if k_d_on_partition:
                    sub_n = min(tk, TILE_N)
                else:
                    sub_n = PMAX
                n_sub_both = max(1, tk // sub_n)
                self._line(f"scores = nl.ndarray((nl.par_dim({tm}), {tk}), "
                           f"dtype=nl.float32, buffer=nl.sbuf)")
                self._p_loop_n("i_sub", n_sub_both)
                self._line(f"sub_k_start = k_start + i_sub * {sub_n}")
                self._line(f"sub_psum = nl.zeros(({tm}, {sub_n}), "
                           f"dtype=nl.float32, buffer=nl.psum)")
                self._p_loop_n("i_d", n_d_tiles)
                self._line(f"d_start = i_d * {PMAX}")
                self._line(f"lhs_tile = lhs_subtiles[i_d]")
                if k_d_on_partition:
                    self._p_load("k_sub", k_buf,
                                 f"{kbp}d_start:d_start+{PMAX}, sub_k_start:sub_k_start+{sub_n}")
                else:
                    self._p_load("k_sub_raw", k_buf,
                                 f"{kbp}sub_k_start:sub_k_start+{sub_n}, d_start:d_start+{PMAX}")
                    self._line(f"k_sub = nisa.dma_transpose(k_sub_raw)")
                self._line(f"sub_psum += nisa.nc_matmul(lhs_tile, k_sub)")
                self._out()  # i_d
                self._line(f"scores[:, i_sub*{sub_n}:(i_sub+1)*{sub_n}] = "
                           f"nl.copy(sub_psum, dtype=nl.float32)")
                self._out()  # i_sub

        # Apply any intermediate ops between score matmul and softmax.
        # Scale factors (DIV/MUL by constant) are already hoisted to Q pre-multiply
        # (see q_scale_factor above). Remaining ops applied to scores.
        scores_var = "scores"
        scores_node_id = mm_scores.id
        for n in group_topo:
            if n.op_type in (OpType.MATMUL, OpType.TRANSPOSE, OpType.SOFTMAX,
                             OpType.CONSTANT, OpType.VIEW):
                continue
            if scores_node_id not in {inp.id for inp in n.inputs}:
                continue
            # Skip scale ops that were hoisted to Q pre-multiply
            if n.id == self._hoisted_scale_id:
                scores_node_id = n.id
                continue
            entry = COMPUTE_TABLE.get(n.op_type)
            if not entry:
                continue
            n_inputs, fmt = entry
            operands = []
            for inp in n.inputs[:n_inputs]:
                if inp.id == scores_node_id:
                    operands.append(scores_var)
                elif inp.op_type == OpType.CONSTANT:
                    operands.append(str(inp.params.get('value', 1.0)))
                else:
                    operands.append(self._buf(inp))
            self._line(f"{scores_var} = {fmt.format(*operands)}")
            scores_node_id = n.id

        # Apply mask if present (partial tiles)
        if mask_type and mask_type in MASK_EXPRESSION:
            mask_params = {}
            if mask_info:
                for k in ('window_size', 'bandwidth'):
                    if k in mask_info:
                        mask_params[k] = mask_info[k]
            scores_var = self._apply_tile_mask(
                scores_var, mask_type, tm, tk,
                "i_m", "k_start", mask_params)

        # Stage 2: Softmax reduction
        NC_FMAX = TILE_N

        if n_k == 1:
            # Full-row softmax (single stream): no online correction needed
            self._line(f"row_max = nl.max({scores_var}, axis=1, keepdims=True)")
            self._line(f"neg_max = nisa.tensor_scalar(row_max, op0=nl.multiply, operand0=-1.0)")
            self._line(f"local_sum = nl.zeros((nl.par_dim({tm}), 1), dtype=nl.float32, buffer=nl.sbuf)")
            self._line(f"exp_scores = nisa.activation_reduce(op=nl.exp, data={scores_var}, "
                       f"reduce_op=nl.add, reduce_res=local_sum, bias=neg_max)")
        else:
            # Online softmax reduction with running correction
            # Order: max → correction → correct sum & acc → fused exp+sum
            self._line(f"local_max = nl.max({scores_var}, axis=1, keepdims=True)")
            self._line("new_max = nl.maximum(running_max, local_max)")
            self._line("correction = nl.exp(nisa.tensor_tensor("
                       "data1=running_max, data2=new_max, op=np.subtract))")
            self._line(f"running_sum[0:{tm}, 0:1] = nisa.tensor_tensor("
                       "data1=running_sum, data2=correction, op=np.multiply)")
            self._line(f"running_max[0:{tm}, 0:1] = new_max")
            if N_out > NC_FMAX:
                vo_chunk = NC_FMAX
                self._p_loop("i_vc", 0, N_out, vo_chunk)
                self._line(f"correction_broad = nl.broadcast_to(correction, "
                           f"shape=({tm}, {vo_chunk}))")
                self._line(f"acc[0:{tm}, i_vc:i_vc+{vo_chunk}] = nisa.tensor_tensor("
                           f"data1=acc[0:{tm}, i_vc:i_vc+{vo_chunk}], data2=correction_broad, op=np.multiply)")
                self._out()
            else:
                self._line(f"correction_broad = nl.broadcast_to(correction, "
                           f"shape=({tm}, {N_out}))")
                self._line(f"acc[0:{tm}, 0:{N_out}] = nisa.tensor_tensor("
                           "data1=acc, data2=correction_broad, op=np.multiply)")
            self._line(f"neg_max = nisa.tensor_scalar(running_max, op0=nl.multiply, operand0=-1.0)")
            self._line(f"local_sum = nl.zeros((nl.par_dim({tm}), 1), dtype=nl.float32, buffer=nl.sbuf)")
            self._line(f"exp_scores = nisa.activation_reduce(op=nl.exp, data={scores_var}, "
                       f"reduce_op=nl.add, reduce_res=local_sum, bias=neg_max)")
            self._line(f"running_sum[0:{tm}, 0:1] = nisa.tensor_tensor("
                       "data1=running_sum, data2=local_sum, op=np.add)")

        # Stage 3: Compute exp_scores @ V, accumulate into acc
        # exp_scores is (tm, tk), V is (tk, N_out), result = (tm, N_out)
        # nc_matmul(stationary, moving) = stationary.T @ moving
        NC_FMAX = TILE_N
        n_tk_tiles = max(1, tk // PMAX)

        # nc_transpose requires float16 — cast before transposing for nc_matmul
        self._line("exp_f16 = nl.copy(exp_scores, dtype=nl.float16)")

        # Effective V contraction chunk: clamp to actual tk when tk < PMAX
        v_tk = min(PMAX, tk)

        if preload_fits:
            # Use preloaded V: v_pre[idx] is (v_tk, V_actual_n)
            self._line(f"attn_psum = nl.zeros(({tm}, {tn_out}), dtype=nl.float32, buffer=nl.psum)")
            self._p_loop_n("i_tk", n_v_pre_per_stream)
            if use_k_loop:
                self._line(f"v_idx = i_k * {n_v_pre_per_stream} + i_tk")
            else:
                self._line(f"v_idx = i_tk")
            self._line(f"exp_sub = nisa.nc_transpose(exp_f16[:, i_tk*{v_tk}:(i_tk+1)*{v_tk}])")
            self._line(f"attn_psum += nisa.nc_matmul(exp_sub, v_pre[v_idx])")
            self._out()
            if n_k == 1:
                self._line(f"acc[0:{tm}, 0:{tn_out}] = nl.copy(attn_psum, dtype=nl.float32)")
            else:
                self._line(f"acc[0:{tm}, 0:{tn_out}] = nisa.tensor_tensor(data1=acc, data2=attn_psum, op=np.add)")
        elif tk <= PMAX and V_actual_n <= NC_FMAX:
            # Simple case: single matmul
            v_col_rt = "vl_n_v" if v_flat_buf else "0"
            if v_transposed:
                self._p_load("v_raw", v_buf,
                             f"{vbp}0:{V_actual_n}, k_start:k_start+{tk}")
                self._line("v_tile = nisa.dma_transpose(v_raw)")
            else:
                self._p_load("v_tile", v_buf,
                             f"{vbp}k_start:k_start+{tk}, {v_col_rt}:{v_col_rt}+{V_actual_n}")
            self._line(f"attn_psum = nl.zeros(({tm}, {tn_out}), dtype=nl.float32, buffer=nl.psum)")
            self._line(f"exp_t = nisa.nc_transpose(exp_f16)")
            self._line(f"attn_psum += nisa.nc_matmul(exp_t, v_tile)")
            if n_k == 1:
                self._line(f"acc[0:{tm}, 0:{tn_out}] = nl.copy(attn_psum, dtype=nl.float32)")
            else:
                self._line(f"acc[0:{tm}, 0:{tn_out}] = nisa.tensor_tensor(data1=acc, data2=attn_psum, op=np.add)")
        elif tk > PMAX and V_actual_n <= NC_FMAX:
            # Large streaming tile: decompose contraction dim
            v_col_rt = "vl_n_v" if v_flat_buf else "0"
            self._line(f"attn_psum = nl.zeros(({tm}, {tn_out}), dtype=nl.float32, buffer=nl.psum)")
            self._p_loop_n("i_tk", n_tk_tiles)
            self._line(f"tk_off = k_start + i_tk * {PMAX}")
            if v_transposed:
                self._p_load("v_sub_raw", v_buf,
                             f"{vbp}0:{V_actual_n}, tk_off:tk_off+{PMAX}")
                self._line("v_sub = nisa.dma_transpose(v_sub_raw)")
            else:
                self._p_load("v_sub", v_buf,
                             f"{vbp}tk_off:tk_off+{PMAX}, {v_col_rt}:{v_col_rt}+{V_actual_n}")
            self._line(f"exp_sub = nisa.nc_transpose(exp_f16[:, i_tk*{PMAX}:(i_tk+1)*{PMAX}])")
            self._line(f"attn_psum += nisa.nc_matmul(exp_sub, v_sub)")
            self._out()
            if n_k == 1:
                self._line(f"acc[0:{tm}, 0:{tn_out}] = nl.copy(attn_psum, dtype=nl.float32)")
            else:
                self._line(f"acc[0:{tm}, 0:{tn_out}] = nisa.tensor_tensor(data1=acc, data2=attn_psum, op=np.add)")
        else:
            # N_out too large for single nc_matmul — tile along V output dimension
            vo_chunk = min(V_actual_n, NC_FMAX)
            self._p_loop("i_vo", 0, V_actual_n, vo_chunk)
            if v_tk < PMAX:
                # Degenerate streaming (tk < PMAX): use broadcast multiply
                # instead of nc_matmul which needs PMAX partition dimension
                if v_transposed:
                    self._p_load("v_sub_raw", v_buf,
                                 f"{vbp}i_vo:i_vo+{vo_chunk}, k_start:k_start+{v_tk}")
                    self._line("v_sub = nisa.dma_transpose(v_sub_raw)")
                else:
                    self._p_load("v_sub", v_buf,
                                 f"{vbp}k_start:k_start+{v_tk}, i_vo:i_vo+{vo_chunk}")
                self._line(f"v_f32 = nl.copy(v_sub, dtype=nl.float32)")
                self._line(f"exp_broad = nl.broadcast_to(exp_f16, shape=({tm}, {vo_chunk}))")
                self._line(f"v_broad = nl.broadcast_to(v_f32, shape=({tm}, {vo_chunk}))")
                self._line(f"attn_result = nisa.tensor_tensor("
                           f"data1=exp_broad, data2=v_broad, op=np.multiply)")
                self._line(f"acc[0:{tm}, i_vo:i_vo+{vo_chunk}] = nisa.tensor_tensor("
                           f"data1=acc[0:{tm}, i_vo:i_vo+{vo_chunk}], data2=attn_result, op=np.add)")
            else:
                self._line(f"attn_psum = nl.zeros(({tm}, {vo_chunk}), dtype=nl.float32, buffer=nl.psum)")
                self._p_loop_n("i_tk", n_tk_tiles)
                self._line(f"tk_off = k_start + i_tk * {PMAX}")
                if v_transposed:
                    self._p_load("v_sub_raw", v_buf,
                                 f"{vbp}i_vo:i_vo+{vo_chunk}, tk_off:tk_off+{PMAX}")
                    self._line("v_sub = nisa.dma_transpose(v_sub_raw)")
                else:
                    self._p_load("v_sub", v_buf,
                                 f"{vbp}tk_off:tk_off+{PMAX}, i_vo:i_vo+{vo_chunk}")
                self._line(f"exp_sub = nisa.nc_transpose(exp_f16[:, i_tk*{PMAX}:(i_tk+1)*{PMAX}])")
                self._line(f"attn_psum += nisa.nc_matmul(exp_sub, v_sub)")
                self._out()  # i_tk
                self._line(f"acc[0:{tm}, i_vo:i_vo+{vo_chunk}] = nisa.tensor_tensor("
                           f"data1=acc[0:{tm}, i_vo:i_vo+{vo_chunk}], data2=attn_psum, op=np.add)")
            self._out()  # i_vo

        if use_k_loop:
            self._out()  # i_k (streaming)

        # Finalize: result = acc / softmax_sum
        # Use local_sum for single stream, running_sum for online multi-stream
        sum_var = "local_sum" if n_k == 1 else "running_sum"
        self._line(f"inv_sum = nl.divide(1.0, {sum_var})")

        # Build per-output store info. When the external output is a TRANSPOSE
        # with transpose_dims (batch-spatial swap), compute permuted coordinates
        # so the store writes to the transposed buffer correctly.
        out_stores = []  # list of (buf, store_slice_fn)
        for out_node in group.external_outputs:
            if out_node.id not in self.hbm_bufs:
                continue
            ob = self.hbm_bufs[out_node.id]
            tdims = out_node.params.get('transpose_dims')
            if tdims and out_node.op_type == OpType.TRANSPOSE:
                d0_t, d1_t = tdims
                ndim_o = len(out_node.shape)
                perm = list(range(ndim_o))
                perm[d0_t], perm[d1_t] = perm[d1_t], perm[d0_t]
                inv_perm = [0] * ndim_o
                for i in range(ndim_o):
                    inv_perm[perm[i]] = i
                inp_n_batch = ndim_o - 2

                def _make_slice(tm_v, n_slice, batch_v=batch,
                                inv_p=inv_perm, ndim=ndim_o, nb=inp_n_batch):
                    parts = []
                    for od in range(ndim):
                        ind = inv_p[od]
                        if ind < nb:
                            parts.append(batch_v[ind])
                        elif ind == ndim - 2:
                            parts.append(f"i_m:i_m+{tm_v}")
                        else:
                            parts.append(n_slice)
                    return ", ".join(parts)
                out_stores.append((ob, _make_slice))
            else:
                def _make_slice_default(tm_v, n_slice, _obp=obp):
                    return f"{_obp}i_m:i_m+{tm_v}, {n_slice}"
                out_stores.append((ob, _make_slice_default))

        if N_out > NC_FMAX:
            vo_chunk = NC_FMAX
            self._p_loop("i_vn", 0, N_out, vo_chunk)
            self._line(f"inv_broad = nl.broadcast_to(inv_sum, shape=({tm}, {vo_chunk}))")
            self._line(f"acc[0:{tm}, i_vn:i_vn+{vo_chunk}] = nisa.tensor_tensor("
                       f"data1=acc[0:{tm}, i_vn:i_vn+{vo_chunk}], data2=inv_broad, op=np.multiply)")
            for ob, sfn in out_stores:
                s = sfn(tm, f"i_vn:i_vn+{vo_chunk}")
                self._p_store(ob, s, f"acc[0:{tm}, i_vn:i_vn+{vo_chunk}]")
            self._out()
        else:
            self._line(f"inv_broad = nl.broadcast_to(inv_sum, shape=({tm}, {N_out}))")
            self._line(f"acc = nisa.tensor_tensor(data1=acc, data2=inv_broad, op=np.multiply)")
            for ob, sfn in out_stores:
                s = sfn(tm, f"0:{N_out}")
                self._p_store(ob, s, "acc")

        self._out()  # i_m
        self._line()
        self._close_batch(batch)

    # =================================================================
    # STANDALONE NODE EMISSION (fallback for unfused nodes)
    # =================================================================

    def _emit_node_standalone(self, node: Node, group: FusionGroup):
        """Emit a single node with its own loops (no fusion). Fallback path."""
        self._emit_node_standalone_with_batch(node, group, batch=None)

    def _emit_node_standalone_with_batch(self, node: Node, group: FusionGroup,
                                          batch=None):
        """Emit a single node with optional external batch context."""
        entry = COMPUTE_TABLE.get(node.op_type)
        if entry is None:
            return
        num_inputs, template = entry
        acc_spec = ACCUMULATOR_SPEC.get(node.op_type)
        tc = TILE_CONSTRAINTS.get(node.op_type)
        swap = node.op_type in INPUT_COORD_SWAP

        shape = node.shape
        if len(shape) < 2:
            return

        # Non-final-dim TRANSPOSE: swaps batch dim with spatial dim.
        # Handled separately since nc_transpose only works on last-two dims.
        tdims = node.params.get('transpose_dims') if swap else None
        if tdims:
            d0, d1 = tdims
            ndim = len(shape)
            if d0 < ndim - 2 or d1 < ndim - 2:
                self._emit_transpose_batch_spatial(node, d0, d1)
                return

        M, N = shape[-2], shape[-1]
        tile_m = self._find_tile(M, tc[0] if tc else PMAX)
        tile_n = self._find_tile(N, tc[1] if tc else TILE_N)

        _own_batch = batch is None
        if _own_batch:
            batch = self._open_batch(shape[:-2])

        if acc_spec and acc_spec['type'] == 'psum':
            K = node.inputs[0].shape[-1] if len(node.inputs) >= 2 else 0
            left, right = node.inputs[0], node.inputs[1]
            lbuf = self._buf(left)
            rbuf = self._buf(right)
            lbp = self._bp(batch, left.shape)
            rbp = self._bp(batch, right.shape)
            obp = self._bpf(batch)
            if M < PMAX:
                self._fmt_contraction_small(node, template, lbuf, rbuf,
                                             M, K, N, lbp, rbp, obp)
            else:
                self._fmt_contraction_standalone(node, template, M, K, N, batch)
        elif acc_spec and acc_spec['type'] == 'sbuf':
            self._fmt_reduction_standalone(node, template, M, N, tile_m, batch)
        else:
            self._fmt_spatial_standalone(node, template, num_inputs, M, N,
                                         tile_m, tile_n, swap, batch)

        if _own_batch:
            self._close_batch(batch)

    def _emit_transpose_batch_spatial(self, node, d0, d1):
        """Emit TRANSPOSE that swaps batch and spatial dimensions.

        Handles VIEW→TRANSPOSE where VIEW splits the last dim into (G, H)
        and TRANSPOSE swaps a batch dim with the group dim G.
        Emits as a strided copy from the pre-VIEW source.
        Falls back to permuted-batch copy for pure batch permutations.
        """
        inp = node.inputs[0]
        out_shape = node.shape
        ndim = len(out_shape)
        out_buf = self.hbm_bufs.get(node.id)
        if not out_buf:
            return
        # Check for VIEW→TRANSPOSE pattern: VIEW splits last dim into (G, H)
        if (inp.op_type == OpType.VIEW and inp.inputs
                and len(inp.inputs[0].shape) < len(inp.shape)):
            orig = inp.inputs[0]
            orig_shape = orig.shape
            view_shape = inp.shape
            # Verify VIEW splits last dim: orig (..., G*H) → view (..., G, H)
            if (orig_shape[:-1] == view_shape[:len(orig_shape) - 1]
                    and view_shape[-2] * view_shape[-1] == orig_shape[-1]):
                G = view_shape[-2]
                H = view_shape[-1]
                src_buf = self._buf(orig)
                M_out = out_shape[-2]
                tile_m = self._find_tile(M_out, PMAX)

                batch = self._open_batch(out_shape[:-2])
                self._p_loop("i_m", 0, M_out, tile_m)

                # Find which output batch dim corresponds to G
                g_dim_in_view = len(view_shape) - 2
                if d1 == g_dim_in_view:
                    g_dim_in_output = d0
                elif d0 == g_dim_in_view:
                    g_dim_in_output = d1
                else:
                    self._out()
                    self._close_batch(batch)
                    self._line()
                    return

                g_var = batch[g_dim_in_output]

                # Build source batch prefix (original has fewer batch dims)
                orig_n_batch = len(orig_shape) - 2
                src_parts = []
                for bv in batch:
                    if bv == g_var:
                        continue
                    src_parts.append(bv)
                    if len(src_parts) >= orig_n_batch:
                        break
                src_bp = (", ".join(src_parts) + ", ") if src_parts else ""

                self._line(
                    f"tile = nl.load({src_buf}["
                    f"{src_bp}"
                    f"i_m:i_m+{tile_m}, "
                    f"{g_var}*{H}:{g_var}*{H}+{H}])")

                obp = self._bpf(batch)
                self._line(
                    f"nl.store({out_buf}["
                    f"{obp}"
                    f"i_m:i_m+{tile_m}, 0:{H}], value=tile)")

                self._out()  # i_m
                self._close_batch(batch)
                self._line()
                return

        # Fallback: iterate INPUT's batch dims, store with permuted indices.
        # E.g., input (1, 32, 512, 128) TRANSPOSE(1,2) → output (1, 512, 32, 128)
        # Iterate: b0∈[0,1), b1∈[0,32), i_m∈[0,512,128)
        # Load: input[b0, b1, i_m:i_m+128, 0:128]
        # Store: output[b0, i_m:i_m+128, b1, 0:128]
        inp_shape = inp.shape
        src_buf = self._buf(inp)
        M_in = inp_shape[-2]
        N_in = inp_shape[-1]
        tile_m = self._find_tile(M_in, PMAX)

        batch = self._open_batch(inp_shape[:-2])
        self._p_loop("i_m", 0, M_in, tile_m)

        ibp = self._bpf(batch)
        self._line(
            f"tile = nl.load({src_buf}["
            f"{ibp}i_m:i_m+{tile_m}, 0:{N_in}])")

        # Build permuted output coordinates
        perm = list(range(ndim))
        perm[d0], perm[d1] = perm[d1], perm[d0]
        inv_perm = [0] * ndim
        for i in range(ndim):
            inv_perm[perm[i]] = i

        inp_n_batch = len(inp_shape) - 2
        out_idx_parts = []
        for out_dim in range(ndim):
            in_dim = inv_perm[out_dim]
            if in_dim < inp_n_batch:
                out_idx_parts.append(batch[in_dim])
            elif in_dim == ndim - 2:
                out_idx_parts.append(f"i_m:i_m+{tile_m}")
            else:
                out_idx_parts.append(f"0:{N_in}")

        out_idx = ", ".join(out_idx_parts)
        self._line(f"nl.store({out_buf}[{out_idx}], value=tile)")

        self._out()  # i_m
        self._close_batch(batch)
        self._line()

    def _fmt_spatial_standalone(self, node, template, num_inputs, M, N,
                                tile_m, tile_n, swap, batch):
        """Spatial format for standalone (unfused) node emission."""
        self._p_loop("i_m", 0, M, tile_m)
        self._p_loop("i_n", 0, N, tile_n)

        ivars = []
        for inp in node.inputs[:num_inputs]:
            if inp.op_type == OpType.CONSTANT:
                ivars.append(repr(float(inp.params.get('value', 0))))
                continue
            var = f"t_{inp.id}_{node.id}"
            buf = self._buf(inp)
            s = inp.shape
            if len(s) >= 2:
                r, c = s[-2], s[-1]
                ibp = self._bp(batch, s)
                if swap:
                    re = self._sx("i_n", tile_n, r, N)
                    ce = self._sx("i_m", tile_m, c, M)
                else:
                    re = self._sx("i_m", tile_m, r, M)
                    ce = self._sx("i_n", tile_n, c, N)
                self._p_load(var, buf, f"{ibp}{re}, {ce}")
                if not swap and r == 1 and tile_m > 1:
                    self._line(f"{var} = nl.broadcast_to({var}, "
                               f"shape=({tile_m}, {tile_n}))")
            elif len(s) == 1:
                self._load_1d(var, buf, s[0], M, N, tile_m, tile_n)
            else:
                ivars.append("0")
                continue
            ivars.append(var)

        rv = f"v_{node.id}"
        self._p_compute(rv, template, ivars)

        if node.id in self.hbm_bufs:
            obp = self._bp(batch, node.shape)
            self._p_store(self.hbm_bufs[node.id],
                          f"{obp}i_m:i_m+{tile_m}, i_n:i_n+{tile_n}", rv)

        self._out()  # i_n
        self._out()  # i_m
        self._line()

    def _fmt_reduction_standalone(self, node, template, M, N, tile_m, batch):
        """Reduction format for standalone (unfused) node emission."""
        self._p_loop("i_m", 0, M, tile_m)

        inp = node.inputs[0]
        var = f"t_{inp.id}_{node.id}"
        buf = self._buf(inp)
        ibp = self._bp(batch, inp.shape)

        if len(inp.shape) >= 2:
            r = inp.shape[-2]
            c = inp.shape[-1]
            re = self._sx("i_m", tile_m, r, M)
            self._p_load(var, buf, f"{ibp}{re}, 0:{c}")
        else:
            self._p_load(var, buf, f"0:1, 0:{inp.shape[0]}")

        rv = f"v_{node.id}"
        self._p_compute(rv, template, [var])

        if node.id in self.hbm_bufs:
            obp = self._bp(batch, node.shape)
            self._p_store(self.hbm_bufs[node.id],
                          f"{obp}i_m:i_m+{tile_m}, 0:1", rv)

        self._out()  # i_m
        self._line()

    def _fmt_contraction_standalone(self, node, template, M, K, N, batch):
        """Contraction format for standalone (unfused) node emission.

        Uses dma_transpose to pre-transpose LHS tiles (PMAX×PMAX subtiles)
        so nc_matmul receives (K_sub, M_sub) tiles directly — no nc_transpose
        needed at compute time. This avoids the 128-limit on nc_transpose.
        """
        left, right = node.inputs[0], node.inputs[1]
        lbuf = self._buf(left)
        rbuf = self._buf(right)
        lbp = self._bp(batch, left.shape)
        rbp = self._bp(batch, right.shape)
        obp = self._bpf(batch)

        bn = self._find_tile(N, BLOCK_N)
        bm = self._find_tile(M, BLOCK_M)
        if bm > PMAX and bm % PMAX != 0:
            bm = (bm // PMAX) * PMAX
            if M % bm != 0:
                bm = PMAX
        bk = self._find_tile(K, 1024)
        tk = min(PMAX, bk)  # Subtile K for PMAX×PMAX transpose blocks
        tiles_m = max(1, bm // PMAX)
        tiles_k = max(1, bk // tk)
        total_rhs_tiles = max(1, K // tk)
        n_bm = max(1, M // bm)
        n_bn = max(1, N // bn)
        n_bk = max(1, K // bk)

        total_mt = n_bm * tiles_m
        if total_mt > MAX_ACC_TILES:
            mg = MAX_ACC_TILES // tiles_m
            while n_bm % mg != 0 and mg > 1:
                mg -= 1
            n_mg = n_bm // mg
            mt_pg = mg * tiles_m
        else:
            n_mg = 1
            mg = n_bm
            mt_pg = total_mt

        self._p_loop_n("b_n", n_bn)
        self._line(f"n_start = b_n * {bn}")

        if n_mg > 1:
            self._p_loop_n("m_grp", n_mg)

        self._p_alloc("acc", f"{mt_pg}, nl.par_dim({PMAX}), {bn}",
                       "nl.float32", "nl.sbuf")

        k_seq = n_bk > 1
        self._p_loop_n("b_k", n_bk, seq=k_seq)
        self._line(f"k_start = b_k * {bk}")

        self._p_ndarray("rhs_tiles",
                         f"{tiles_k}, nl.par_dim({tk}), {bn}",
                         f"{rbuf}.dtype", "nl.sbuf")
        self._p_loop_n("i_rhs", tiles_k)
        self._line(f"rhs_k = k_start + i_rhs * {tk}")
        self._line(f"rhs_tiles[i_rhs] = nl.load({rbuf}["
                   f"{rbp}rhs_k:rhs_k+{tk}, n_start:n_start+{bn}])")
        self._out()

        self._p_loop_n("b_m", mg)
        if n_mg > 1:
            self._line(f"m_start = (m_grp * {mg} + b_m) * {bm}")
        else:
            self._line(f"m_start = b_m * {bm}")

        # Pre-transpose LHS into PMAX×PMAX subtiles using dma_transpose.
        # LHS data is (M, K). We load (PMAX, PMAX) blocks and transpose
        # via DMA to get (K_sub, M_sub) layout. nc_matmul then takes
        # the pre-transposed tile directly — no nc_transpose needed.
        total_lhs = tiles_m * tiles_k
        self._p_ndarray("lhs_subtiles",
                         f"{total_lhs}, nl.par_dim({PMAX}), {PMAX}",
                         f"{lbuf}.dtype", "nl.sbuf")
        self._p_loop_n("i_m_pre", tiles_m)
        self._p_loop_n("i_k_pre", tiles_k)
        self._line(f"lhs_m = m_start + i_m_pre * {PMAX}")
        self._line(f"lhs_k = k_start + i_k_pre * {PMAX}")
        self._line(f"lhs_idx = i_m_pre * {tiles_k} + i_k_pre")
        self._line(f"lhs_subtiles[lhs_idx] = nisa.dma_transpose({lbuf}["
                   f"{lbp}lhs_m:lhs_m+{PMAX}, lhs_k:lhs_k+{PMAX}])")
        self._out()  # i_k_pre
        self._out()  # i_m_pre

        self._p_loop_n("i_m", tiles_m)
        self._p_alloc("psum_tile", f"{PMAX}, {bn}",
                       "nl.float32", "nl.psum")
        self._p_loop_n("i_k", tiles_k)

        self._line(f"lhs_tile = lhs_subtiles[i_m * {tiles_k} + i_k]")
        self._line(f"rhs_tile = rhs_tiles[i_k]")
        # Use nc_matmul directly — LHS is already transposed
        self._line(f"psum_tile += nisa.nc_matmul(lhs_tile, rhs_tile)")

        self._out()

        self._line(f"acc_idx = b_m * {tiles_m} + i_m")
        self._p_accum(f"acc[acc_idx]", "psum_tile")

        self._out()
        self._out()
        self._out()

        self._p_loop_n("i_store", mt_pg)
        self._line(f"s_m_blk = i_store // {tiles_m}")
        self._line(f"s_m_tile = i_store % {tiles_m}")
        if n_mg > 1:
            self._line(f"s_m = (m_grp * {mg} + s_m_blk) * {bm} + s_m_tile * {PMAX}")
        else:
            self._line(f"s_m = s_m_blk * {bm} + s_m_tile * {PMAX}")

        rv = f"v_{node.id}"
        self._p_cast(rv, "acc[i_store]", "nl.float16")

        if node.id in self.hbm_bufs:
            self._p_store(self.hbm_bufs[node.id],
                          f"{obp}s_m:s_m+{PMAX}, n_start:n_start+{bn}", rv)

        self._out()

        if n_mg > 1:
            self._out()
        self._out()
        self._line()

    def _fmt_contraction_small(self, node, template, lbuf, rbuf,
                                M, K, N, lbp, rbp, obp,
                                rhs_transposed=False):
        """Contraction when M < PMAX: pad LHS to PMAX for valid nc_matmul."""
        bn = self._find_tile(N, PMAX)
        n_bn = max(1, N // bn)
        tk = self._find_tile(K, PMAX)
        tiles_k = max(1, K // tk)

        self._p_loop_n("b_n", n_bn)
        self._line(f"n_start = b_n * {bn}")
        self._p_alloc("acc_buf", f"1, nl.par_dim({PMAX}), {bn}",
                       "nl.float32", "nl.sbuf")

        k_seq = tiles_k > 1
        if k_seq:
            self._p_loop_n("i_k", tiles_k, seq=True)
            self._line(f"k_start = i_k * {tk}")
        else:
            self._line("k_start = 0")

        self._p_alloc("lhs_pad", f"{PMAX}, {tk}",
                       f"{lbuf}.dtype", "nl.sbuf")
        self._line(f"lhs_pad[0:{M}, 0:{tk}] = nl.load({lbuf}["
                   f"{lbp}0:{M}, k_start:k_start+{tk}])")

        self._line(f"lhs_T = nisa.nc_transpose(lhs_pad)")
        if rhs_transposed:
            # RHS is (N, K) in HBM — load with dma_transpose to get (K, N) in SBUF
            n_sub = min(bn, PMAX)
            if n_sub < bn:
                self._line(f"rhs_tile = nl.ndarray((nl.par_dim({tk}), {bn}), "
                           f"dtype=nl.float16, buffer=nl.sbuf)")
                n_sub_count = bn // n_sub
                self._p_loop_n("i_n_sub", n_sub_count)
                self._line(f"n_off = n_start + i_n_sub * {n_sub}")
                self._line(f"rhs_tile[:, i_n_sub*{n_sub}:(i_n_sub+1)*{n_sub}] = "
                           f"nisa.dma_transpose({rbuf}["
                           f"{rbp}n_off:n_off+{n_sub}, k_start:k_start+{tk}])")
                self._out()
            else:
                self._line(f"rhs_tile = nisa.dma_transpose({rbuf}["
                           f"{rbp}n_start:n_start+{bn}, k_start:k_start+{tk}])")
        else:
            self._p_load("rhs_tile", rbuf,
                         f"{rbp}k_start:k_start+{tk}, n_start:n_start+{bn}")
        self._line(f"mm_result = nisa.nc_matmul(lhs_T, rhs_tile)")
        self._p_cast("mm_sbuf", "mm_result", "nl.float32")
        self._p_accum("acc_buf[0]", "mm_sbuf")

        if k_seq:
            self._out()  # i_k

        rv = f"v_{node.id}"
        self._p_cast(rv, "acc_buf[0]", f"{lbuf}.dtype")

        if node.id in self.hbm_bufs:
            self._p_store(self.hbm_bufs[node.id],
                          f"{obp}0:{M}, n_start:n_start+{bn}",
                          f"{rv}[0:{M}, 0:{bn}]")

        self._out()  # b_n
        self._line()

    # =================================================================
    # COMPOUND OP: SOFTMAX (decomposed into primitives)
    # =================================================================

    def _emit_softmax(self, node: Node):
        """Softmax = multi-pass algorithm. Not a single COMPUTE_TABLE entry.

        Standalone SOFTMAX nodes always use the offline (SBUF-only) path.
        The online streaming algorithm is only used inside the streaming
        group emitter (_emit_group_streaming), which handles softmax inline
        as part of the fused Q@K->softmax->attn@V pipeline. Standalone
        softmax with HBM stats round-trips is not supported by the compiler.
        """
        self._softmax_offline(node)

    def _softmax_offline(self, node):
        inp = node.inputs[0]
        ibuf = self._buf(inp)
        obuf = self._buf(node)
        if len(node.shape) < 2:
            return
        M, N = node.shape[-2], node.shape[-1]
        tm = self._find_tile(M, PMAX)
        batch = self._open_batch(node.shape[:-2])
        bp = self._bpf(batch)

        self._p_loop("i_m", 0, M, tm)
        self._p_load("x_tile", ibuf, f"{bp}i_m:i_m+{tm}, 0:{N}")
        self._line("row_max = nl.max(x_tile, axis=1, keepdims=True)")
        self._line("neg_max = nisa.tensor_scalar(data=row_max, op0=np.multiply, operand0=-1.0)")
        # Use separate exp + sum instead of activation_reduce for softmax.
        # activation_reduce fuses exp+sum on ScalarE which constrains NCC's
        # scheduling freedom. Separate ops let NCC overlap exp (ScalarE) with
        # sum (VectorE) across tile partitions.
        self._line("exp_val = nisa.activation(op=nl.exp, data=x_tile, bias=neg_max)")
        self._line("row_sum = nl.sum(exp_val, axis=1, keepdims=True)")
        self._line("inv_sum = nisa.reciprocal(data=row_sum)")
        self._line("normalized = nisa.tensor_scalar(data=exp_val, "
                   "op0=np.multiply, operand0=inv_sum)")
        self._p_store(obuf, f"{bp}i_m:i_m+{tm}, 0:{N}", "normalized")
        self._out()
        self._line()
        self._close_batch(batch)

    def _softmax_online(self, node):
        inp = node.inputs[0]
        ibuf = self._buf(inp)
        obuf = self._buf(node)
        if len(node.shape) < 2:
            return
        M, N = node.shape[-2], node.shape[-1]
        tm = self._find_tile(M, PMAX)
        tn = self._find_tile(N, 512)
        batch = self._open_batch(node.shape[:-2])
        bp = self._bpf(batch)
        smax = f"stats_max_{node.id}"
        ssum = f"stats_sum_{node.id}"

        # Single i_m loop: stats accumulation + finalize together.
        # Keeping both passes in the same affine_range iteration ensures
        # the NKI compiler cannot reorder the stats write (pass 1) and
        # stats read (pass 2) across loop iterations.
        self._p_loop("i_m", 0, M, tm)

        # Pass 1: running statistics
        self._line(f"init_max = nl.full(({tm}, 1), -65504.0, "
                   f"dtype=nl.float32, buffer=nl.sbuf)")
        self._p_alloc("init_sum", f"{tm}, 1", "nl.float32", "nl.sbuf")
        self._p_store(smax, f"{bp}i_m:i_m+{tm}, :", "init_max")
        self._p_store(ssum, f"{bp}i_m:i_m+{tm}, :", "init_sum")

        self._p_loop("i_n", 0, N, tn, seq=True)
        self._p_load("run_max", smax, f"{bp}i_m:i_m+{tm}, :")
        self._p_load("run_sum", ssum, f"{bp}i_m:i_m+{tm}, :")
        self._p_load("x_tile", ibuf, f"{bp}i_m:i_m+{tm}, i_n:i_n+{tn}")
        self._line("loc_max = nl.max(x_tile, axis=1, keepdims=True)")
        self._line("new_max = nl.maximum(run_max, loc_max)")
        self._line("max_diff = nisa.tensor_tensor(data1=run_max, "
                   "data2=new_max, op=np.subtract)")
        self._line("correction = nl.exp(max_diff)")
        self._line("new_sum = nisa.tensor_tensor(data1=run_sum, "
                   "data2=correction, op=np.multiply)")
        self._line("neg_max = nisa.tensor_scalar(data=new_max, op0=np.multiply, operand0=-1.0)")
        self._line(f"loc_sum = nl.zeros((nl.par_dim({tm}), 1), "
                   f"dtype=nl.float32, buffer=nl.sbuf)")
        self._line("loc_exp = nisa.activation_reduce(op=nl.exp, data=x_tile, "
                   "reduce_op=nl.add, reduce_res=loc_sum, bias=neg_max)")
        self._line("new_sum = nisa.tensor_tensor(data1=new_sum, "
                   "data2=loc_sum, op=np.add)")
        self._p_store(smax, f"{bp}i_m:i_m+{tm}, :", "new_max")
        self._p_store(ssum, f"{bp}i_m:i_m+{tm}, :", "new_sum")
        self._out()  # i_n

        # Pass 2: normalize (same i_m iteration — HBM stats are committed)
        self._p_load("final_max", smax, f"{bp}i_m:i_m+{tm}, :")
        self._p_load("final_sum", ssum, f"{bp}i_m:i_m+{tm}, :")
        self._line("neg_fmax = nisa.tensor_scalar(data=final_max, op0=np.multiply, operand0=-1.0)")
        self._p_loop("i_n", 0, N, tn)
        self._p_load("x_tile", ibuf, f"{bp}i_m:i_m+{tm}, i_n:i_n+{tn}")
        self._line("exp_val = nisa.activation(op=nl.exp, data=x_tile, bias=neg_fmax)")
        self._line("inv_fsum = nisa.reciprocal(data=final_sum)")
        self._line("normalized = nisa.tensor_scalar(data=exp_val, "
                   "op0=np.multiply, operand0=inv_fsum)")
        self._p_store(obuf, f"{bp}i_m:i_m+{tm}, i_n:i_n+{tn}", "normalized")
        self._out()  # i_n

        self._out()  # i_m
        self._line()
        self._close_batch(batch)

    # =================================================================
    # DATA MOVEMENT: STRUCTURAL OPS (coordinate-transform copies)
    # =================================================================

    def _emit_structural(self, node: Node):
        """Structural ops are data movement, not compute."""
        if node.op_type == OpType.SLICE:
            self._dm_slice(node)
        elif node.op_type == OpType.CONCAT:
            self._dm_concat(node)
        elif node.op_type == OpType.SELECT:
            self._dm_select(node)
        elif node.op_type == OpType.REPEAT_INTERLEAVE:
            self._dm_repeat(node)
        elif node.op_type == OpType.STACK:
            self._dm_concat(node)

    def _dm_slice(self, node):
        inp = node.inputs[0]
        ibuf = self._buf(inp)
        obuf = self._buf(node)
        spec = node.params.get('slice_spec')
        if not spec or len(node.shape) < 2:
            return
        axis, start, end = spec
        ndim = len(inp.shape)
        if axis < 0:
            axis = ndim + axis
        M, N = node.shape[-2], node.shape[-1]
        tm = self._find_tile(M, TILE_M)
        tn = self._find_tile(N, TILE_N)

        batch = self._open_batch(node.shape[:-2])
        obp = self._bpf(batch)
        ibp = self._bp(batch, inp.shape)

        self._p_loop("i_m", 0, M, tm)
        self._p_loop("i_n", 0, N, tn)
        if axis == ndim - 1:
            self._p_load("tile", ibuf,
                         f"{ibp}i_m:i_m+{tm}, {start}+i_n:{start}+i_n+{tn}")
        elif axis == ndim - 2:
            self._p_load("tile", ibuf,
                         f"{ibp}{start}+i_m:{start}+i_m+{tm}, i_n:i_n+{tn}")
        else:
            adj = self._adj_bp(batch, axis, str(start))
            self._p_load("tile", ibuf, f"{adj}i_m:i_m+{tm}, i_n:i_n+{tn}")
        self._p_store(obuf, f"{obp}i_m:i_m+{tm}, i_n:i_n+{tn}", "tile")
        self._out()
        self._out()
        self._line()
        self._close_batch(batch)

    def _dm_concat(self, node):
        obuf = self._buf(node)
        concat_dim = node.params.get('axis', -1)
        ndim = len(node.shape)
        if concat_dim < 0:
            concat_dim = ndim + concat_dim
        if len(node.shape) < 2:
            return
        M, N = node.shape[-2], node.shape[-1]
        tm = self._find_tile(M, TILE_M)

        batch = self._open_batch(node.shape[:-2])
        bp = self._bpf(batch)

        if concat_dim == ndim - 1:
            self._p_loop("i_m", 0, M, tm)
            offset = 0
            for inp in node.inputs:
                ib = self._buf(inp)
                c = inp.shape[-1]
                tc = self._find_tile(c, TILE_N)
                ibp = self._bp(batch, inp.shape)
                self._p_loop("i_n", 0, c, tc)
                self._p_load("tile", ib, f"{ibp}i_m:i_m+{tm}, i_n:i_n+{tc}")
                self._p_store(obuf,
                              f"{bp}i_m:i_m+{tm}, {offset}+i_n:{offset}+i_n+{tc}",
                              "tile")
                self._out()
                offset += c
            self._out()
        elif concat_dim == ndim - 2:
            offset = 0
            for inp in node.inputs:
                ib = self._buf(inp)
                im = inp.shape[-2]
                ic = inp.shape[-1]
                itm = self._find_tile(im, TILE_M)
                itc = self._find_tile(ic, TILE_N)
                ibp = self._bp(batch, inp.shape)
                self._p_loop("i_m", 0, im, itm)
                self._p_loop("i_n", 0, ic, itc)
                self._p_load("tile", ib, f"{ibp}i_m:i_m+{itm}, i_n:i_n+{itc}")
                self._p_store(obuf,
                              f"{bp}{offset}+i_m:{offset}+i_m+{itm}, i_n:i_n+{itc}",
                              "tile")
                self._out()
                self._out()
                offset += im
        else:
            offset = 0
            for inp in node.inputs:
                ib = self._buf(inp)
                im = inp.shape[-2] if len(inp.shape) >= 2 else 1
                ic = inp.shape[-1] if len(inp.shape) >= 1 else 1
                itm = self._find_tile(im, TILE_M)
                itc = self._find_tile(ic, TILE_N)
                ibd = inp.shape[concat_dim]
                ibp = self._bp(batch, inp.shape)
                self._p_loop("i_m", 0, im, itm)
                self._p_loop("i_n", 0, ic, itc)
                self._p_load("tile", ib, f"{ibp}i_m:i_m+{itm}, i_n:i_n+{itc}")
                adj = self._adj_bp_off(batch, concat_dim, offset)
                self._p_store(obuf, f"{adj}i_m:i_m+{itm}, i_n:i_n+{itc}",
                              "tile")
                self._out()
                self._out()
                offset += ibd
        self._line()
        self._close_batch(batch)

    def _dm_select(self, node):
        inp = node.inputs[0]
        ibuf = self._buf(inp)
        obuf = self._buf(node)
        spec = node.params.get('select_spec')
        if not spec or len(node.shape) < 2:
            return
        axis, index = spec
        ndim_inp = len(inp.shape)
        if axis < 0:
            axis = ndim_inp + axis
        M, N = node.shape[-2], node.shape[-1]
        tm = self._find_tile(M, TILE_M)
        tn = self._find_tile(N, TILE_N)

        batch = self._open_batch(node.shape[:-2])
        obp = self._bpf(batch)

        parts = []
        oi = 0
        for i in range(ndim_inp - 2):
            if i == axis:
                parts.append(str(index))
            else:
                if oi < len(batch):
                    parts.append(batch[oi])
                    oi += 1
        ibp = (", ".join(parts) + ", ") if parts else ""

        self._p_loop("i_m", 0, M, tm)
        self._p_loop("i_n", 0, N, tn)
        self._p_load("tile", ibuf, f"{ibp}i_m:i_m+{tm}, i_n:i_n+{tn}")
        self._p_store(obuf, f"{obp}i_m:i_m+{tm}, i_n:i_n+{tn}", "tile")
        self._out()
        self._out()
        self._line()
        self._close_batch(batch)

    def _dm_repeat(self, node):
        inp = node.inputs[0]
        ibuf = self._buf(inp)
        obuf = self._buf(node)
        axis = node.params.get('axis', 0)
        rc = node.params.get('repeat_count', 1)
        if len(node.shape) < 2:
            return
        M, N = node.shape[-2], node.shape[-1]
        tm = self._find_tile(M, TILE_M)
        tn = self._find_tile(N, TILE_N)

        batch = self._open_batch(node.shape[:-2])
        obp = self._bpf(batch)

        parts = []
        for bi in range(len(inp.shape) - 2):
            if bi == axis:
                parts.append(f"{batch[bi]} // {rc}")
            elif bi < len(batch):
                parts.append(batch[bi])
        ibp = (", ".join(parts) + ", ") if parts else ""

        self._p_loop("i_m", 0, M, tm)
        self._p_loop("i_n", 0, N, tn)
        self._p_load("tile", ibuf, f"{ibp}i_m:i_m+{tm}, i_n:i_n+{tn}")
        self._p_store(obuf, f"{obp}i_m:i_m+{tm}, i_n:i_n+{tn}", "tile")
        self._out()
        self._out()
        self._line()
        self._close_batch(batch)

    # =================================================================
    # HELPERS
    # =================================================================

    def _reg(self, node: Node, name: str):
        """Register a node's HBM buffer in both maps."""
        self.var_map[node.id] = name
        self.hbm_bufs[node.id] = name

    def _buf(self, node: Node) -> str:
        """Get HBM buffer name for a node."""
        return self.hbm_bufs.get(node.id) or self.var_map.get(node.id) or node.name

    def _has_hbm(self, node: Node) -> bool:
        """Check if a node has an HBM buffer (is an input or has been stored)."""
        return (node.id in self.hbm_bufs or node.id in self.var_map
                or node.is_input())

    def _emit_load_or_compute(self, var_name: str, node: Node, batch,
                               par_slice: str, free_slice: str):
        """Emit a load from HBM or compute an intermediate on the fly.

        For input nodes: emits nl.load(buf[batch, par_slice, free_slice]).
        For intermediate elementwise nodes (e.g. ADD of two inputs):
          loads each input and applies the elementwise op in SBUF.
        """
        from ..ir.graph import OpType
        if self._has_hbm(node):
            buf = self._buf(node)
            bp = self._bp(batch, node.shape)
            self._line(f"{var_name} = nl.load({buf}[{bp}{par_slice}, {free_slice}])")
        elif node.op_type in (OpType.ADD, OpType.SUB, OpType.MUL):
            # Elementwise binary intermediate: load both inputs, combine
            lhs_inp = node.inputs[0]
            rhs_inp = node.inputs[1]
            np_op = {OpType.ADD: 'np.add', OpType.SUB: 'np.subtract',
                     OpType.MUL: 'np.multiply'}[node.op_type]
            self._emit_load_or_compute(f"{var_name}_lhs", lhs_inp, batch,
                                       par_slice, free_slice)
            self._emit_load_or_compute(f"{var_name}_rhs", rhs_inp, batch,
                                       par_slice, free_slice)
            self._line(f"{var_name} = nisa.tensor_tensor("
                       f"data1={var_name}_lhs, data2={var_name}_rhs, op={np_op})")
        else:
            # Fallback: load from the HBM buffer named after the node
            buf = node.name
            bp = self._bp(batch, node.shape)
            self._line(f"{var_name} = nl.load({buf}[{bp}{par_slice}, {free_slice}])")

    def _shape(self, shape: Tuple[int, ...]) -> str:
        """Format shape tuple for NKI ndarray declaration."""
        if len(shape) == 1:
            return f"1, {shape[0]}"
        return ", ".join(str(d) for d in shape)

    def _find_tile(self, dim: int, max_tile: int) -> int:
        """Find the largest tile size ≤ max_tile that evenly divides dim."""
        tile = min(max_tile, dim)
        if dim % tile == 0:
            return tile
        # Find the largest exact divisor ≤ max_tile using O(sqrt(dim))
        best = 1
        for t in range(1, int(dim ** 0.5) + 1):
            if dim % t == 0:
                if t <= max_tile:
                    best = max(best, t)
                comp = dim // t
                if comp <= max_tile:
                    best = max(best, comp)
        return best

    def _find_tile_ceil(self, dim: int, max_tile: int) -> Tuple[int, int, int]:
        """Find tile allowing non-divisible remainder (ceil-division).

        Returns (tile, n_tiles, remainder) where:
          tile = tile size (may not divide dim evenly)
          n_tiles = ceil(dim / tile)
          remainder = dim % tile (0 means no masking needed)

        NKI DMA handles partial tiles: loads zero-pad, stores clip to bounds.
        Falls back to exact-division tile if one exists at ≥ half of max_tile.
        """
        exact = self._find_tile(dim, max_tile)
        # If exact tile is at least half of max_tile, use it (no remainder handling)
        if exact >= max_tile // 2 or exact >= dim:
            return exact, max(1, dim // exact), 0
        # Use max_tile with ceil-division — partial last tile
        tile = min(max_tile, dim)
        n_tiles = (dim + tile - 1) // tile
        remainder = dim % tile
        return tile, n_tiles, remainder

    def _emit_acc_bias_init(self, acc_name, n_tiles, par_dim, free_dim,
                            bias_node, batch, M, N, n_var):
        """Initialize accumulator with broadcast bias instead of zeros.

        Folds matmul + add(bias) into acc = bias, eliminating the separate add.
        """
        buf = self._buf(bias_node)
        s = bias_node.shape
        self._p_ndarray(acc_name,
                        f"{n_tiles}, nl.par_dim({par_dim}), {free_dim}",
                        "nl.float32", "nl.sbuf")
        self._p_loop_n("_bi", n_tiles)
        if len(s) == 1:
            # 1D bias — load as (1, N), broadcast to (par_dim, free_dim)
            self._line(f"_bias = nl.load({buf}[0:1, {n_var}:{n_var}+{free_dim}])")
            self._line(f"_bias = _bias.astype(nl.float32)")
            self._line(f"_bias = nl.broadcast_to(_bias, shape=({par_dim}, {free_dim}))")
        else:
            # 2D with row=1 — load and broadcast
            ibp = self._bp(batch, s)
            self._line(f"_bias = nl.load({buf}[{ibp}0:1, {n_var}:{n_var}+{free_dim}])")
            self._line(f"_bias = _bias.astype(nl.float32)")
            self._line(f"_bias = nl.broadcast_to(_bias, shape=({par_dim}, {free_dim}))")
        self._line(f"{acc_name}[_bi] = _bias")
        self._out()  # _bi

    def _sx(self, loop_var: str, tile_size: int,
            axis_dim: int, loop_dim: int) -> str:
        """Slice expression for one axis of a tile load."""
        if axis_dim == 1:
            return "0:1"
        if axis_dim == loop_dim:
            return f"{loop_var}:{loop_var}+{tile_size}"
        return f"0:{axis_dim}"

    def _open_batch(self, batch_shape: Tuple[int, ...]) -> List[str]:
        """Open batch dimension loops, return loop variable names.

        If an outer batch loop is already open and matches, reuse it.
        When an outer batch is active but shapes differ (e.g. GQA inner K/V
        batch vs outer Q batch), use unique variable names to avoid shadowing.
        """
        if (self._outer_batch is not None
                and self._outer_batch_shape == batch_shape):
            return list(self._outer_batch)  # reuse, don't emit new loops
        loops = []
        for bi, bs in enumerate(batch_shape):
            if self._outer_batch is not None:
                var = f"ib{bi}_{self._batch_counter}"
                self._batch_counter += 1
            else:
                var = f"b{bi}"
            self._p_loop_n(var, bs)
            loops.append(var)
        return loops

    def _close_batch(self, batch: List[str]):
        """Close batch loops (skip if they are the outer batch loop)."""
        if self._outer_batch is not None and batch == self._outer_batch:
            return  # outer batch loop; closed by emit_kernel
        for _ in batch:
            self._out()

    def _bpf(self, batch: List[str]) -> str:
        """Batch prefix from loop vars (flat)."""
        return (", ".join(batch) + ", ") if batch else ""

    def _bp(self, batch: List[str], shape: Tuple[int, ...]) -> str:
        """Batch prefix adjusted for a specific tensor's batch dims."""
        if not batch:
            return ""
        ndim_batch = len(shape) - 2
        if ndim_batch <= 0:
            return ""
        skip = len(batch) - ndim_batch
        if skip < 0:
            skip = 0
        used = batch[skip:]
        return (", ".join(used) + ", ") if used else ""

    def _bp_repeat(self, batch: List[str], shape, repeat_factor: int, repeat_axis: int) -> str:
        """Batch prefix with repeat_interleave resolution.

        When repeat_factor > 1, divides the batch variable at repeat_axis
        by repeat_factor, mapping from expanded (Q-head) index back to
        original (KV-head) index.
        """
        if repeat_factor <= 1:
            return self._bp(batch, shape)
        if not batch:
            return ""
        ndim_batch = len(shape) - 2
        if ndim_batch <= 0:
            return ""
        skip = len(batch) - ndim_batch
        if skip < 0:
            skip = 0
        used = list(batch[skip:])
        adj_axis = repeat_axis - skip
        if 0 <= adj_axis < len(used):
            used[adj_axis] = f"{used[adj_axis]} // {repeat_factor}"
        return (", ".join(used) + ", ") if used else ""

    def _adj_bp(self, batch: List[str], axis: int, offset: str) -> str:
        """Adjust batch prefix with offset at a specific axis."""
        parts = []
        for bi in range(len(batch)):
            if bi == axis:
                parts.append(f"{offset}+{batch[bi]}")
            else:
                parts.append(batch[bi])
        return (", ".join(parts) + ", ") if parts else ""

    def _adj_bp_off(self, batch: List[str], axis: int, offset: int) -> str:
        """Adjust batch prefix with integer offset at a specific axis."""
        parts = []
        for bi in range(len(batch)):
            if bi == axis:
                parts.append(f"{offset}+{batch[bi]}")
            else:
                parts.append(batch[bi])
        return (", ".join(parts) + ", ") if parts else ""

    def _load_1d(self, var, buf, size, M, N, tile_m, tile_n,
                 m_var="i_m", n_var="i_n"):
        """Load a 1D tensor into a 2D tiled context with broadcast."""
        if size == N:
            self._p_load(var, buf, f"0:1, {n_var}:{n_var}+{tile_n}")
            self._line(f"{var} = nl.broadcast_to({var}, "
                       f"shape=({tile_m}, {tile_n}))")
        elif size == M:
            self._p_load(var, buf, f"0:1, {m_var}:{m_var}+{tile_m}")
        elif size == 1:
            self._p_load(var, buf, "0:1, 0:1")
        else:
            self._p_load(var, buf, f"0:1, {n_var}:{n_var}+{tile_n}")

    def _softmax_stats(self, topo: List[Node], skip_ids=None):
        """Allocate HBM stat buffers for online softmax nodes.

        Skip allocation for softmax nodes in streaming groups (they use
        SBUF running_max/running_sum instead of HBM stats).
        """
        skip_ids = skip_ids or set()
        numerical = self.intents.get('numerical', {})
        online = numerical.get('stability') == 'online'
        for n in topo:
            if n.op_type == OpType.SOFTMAX:
                if n.id in skip_ids:
                    continue  # Streaming group handles stats in SBUF
                N = n.shape[-1] if len(n.shape) >= 1 else 128
                if online or N > 512:
                    ss = list(n.shape[:-1]) + [1]
                    if len(ss) < 2:
                        ss = [1, 1]
                    s = ", ".join(str(d) for d in ss)
                    self._line(f"stats_max_{n.id} = nl.ndarray("
                               f"[{s}], dtype=nl.float32, buffer=nl.shared_hbm)")
                    self._line(f"stats_sum_{n.id} = nl.ndarray("
                               f"[{s}], dtype=nl.float32, buffer=nl.shared_hbm)")
