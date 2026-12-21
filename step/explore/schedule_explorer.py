"""
Schedule explorer over loop permutation, placement and tiling.

For each fusion group, explores:
  P2 (Permutation): all valid loop orderings
  P3 (Placement): multiple operand hoist-level combinations
  T (Tiling): multiple tile size candidates

Produces Schedule objects consumed by the scheduled emitter.
The partitioner's optimizer tries a few orderings; this explores the full
combinatorial space.

For a matmul group with 3 operands: ~4 permutations × ~27 placements × ~4
tile configs = ~432 candidates evaluated.
"""

import copy
import dataclasses
import math
import itertools
import random
from typing import List, Dict, Tuple, Optional, Set

from ..ir.graph import Graph, Node, OpType
from ..partitioner import FusionGroup
from ..analysis.dimensions import DimRole, DimInfo
from ..schedule.types import DimSchedule, OperandPlacement, Schedule
from ..schedule import hardware as _hardware
from ..schedule.hardware import (PMAX, TILE_N, BLOCK_M, BLOCK_N, SBUF_BUDGET,
                                  SBUF_CAPACITY, SRAM_USABLE, MEM_TILE_MIN, MEM_TILE_MAX,
                                  dtype_bytes)

# When set to a list, every candidate evaluated by the schedule search is appended to it
# as {'group', 'key', 'candidate', 'schedule', 'model_us'}, and the chosen candidate of each
# group as {'group', 'selected_key'}. After a group's selection is made, the seed
# configurations (the enumerated P2 x T space) the search did not evaluate are scored as
# well, so the log covers the whole enumerated space. Used by scripts/accuracy.py.
CANDIDATE_LOG = None


def explore_schedules(groups: List[FusionGroup], graph: Graph,
                      intents: dict, verbose: bool = False) -> List[FusionGroup]:
    """Re-evaluate schedules for each fusion group.

    Enumerates the full P2 × P3 × T space. For each candidate Schedule,
    computes DMA cost and keeps the best. Overrides group.schedule when
    the explorer finds a lower-cost configuration.

    When 'use_overlap_explorer' intent is set, additionally runs the O+T
    inner loop with kernel-level cross-group SBUF accounting.
    """
    # Clear CP caches between workloads
    try:
        from .cp_bridge import cp_clear_cache, _cp_eval_cache
        cp_clear_cache()
        _cp_eval_cache.clear()
    except Exception:
        pass

    use_overlap = intents.get('use_overlap_explorer', _hardware.active().EXPLORE_OVERLAP)
    explore_engines = intents.get('explore_engine_alternatives', True)
    target_depth = intents.get('target_depth', None)
    spatial_only = intents.get('spatial_only', False)
    temporal_only = intents.get('temporal_only', False)
    no_mapping = intents.get('no_mapping', False)
    search_method = intents.get('search_method', _hardware.active().SEARCH_METHOD)
    search_seed = intents.get('search_seed', 42)

    for i, group in enumerate(groups):
        if not temporal_only:
            best = _explore_group(group, graph, verbose,
                                  search_method=search_method,
                                  search_seed=search_seed)
            if best is not None:
                old_cost = group.schedule.total_dma() if group.schedule else float('inf')
                new_cost = best.total_dma()
                if verbose:
                    print(f"    [Explorer] Group {i}: explored "
                          f"order={best.loop_order_name}, "
                          f"DMA={new_cost} (was {old_cost})")
                group.schedule = best

    # O+T inner loop: engine-aware overlapping exploration with
    # kernel-level cross-group SBUF accounting
    if use_overlap:
        if spatial_only:
            # Spatial-only: run overlap exploration with forced depth=1
            # to get a d=1 predicted makespan for comparison
            _explore_overlap_kernel_level(
                groups, verbose,
                explore_engines=False,
                target_depth=1,
            )
            # Set target_depth=1 on schedules so emitter uses no_reorder
            for g in groups:
                if g.schedule is not None:
                    g.schedule.target_depth = 1
        else:
            _explore_overlap_kernel_level(
                groups, verbose,
                explore_engines=explore_engines and not no_mapping,
                target_depth=target_depth,
            )

    return groups


def _explore_overlap_kernel_level(groups: List[FusionGroup],
                                   verbose: bool,
                                   explore_engines: bool = True,
                                   target_depth: Optional[int] = None) -> None:
    """Run overlapping exploration with kernel-level cross-group SBUF accounting.

    NCC allocates SBUF across ALL groups simultaneously. Each group's broadcast
    inputs (weights, biases) occupy SBUF for the group's lifetime. This function
    computes the total static SBUF footprint, then explores each group with the
    reduced available SBUF budget.
    """
    from .engine_cost import (
        build_stages_from_group, explore_overlap_kernel,
        build_stages_from_mapped_template,
    )
    from ..schedule.types import StructuralConfig
    from ..schedule.hardware import SRAM_USABLE

    # Phase 1: Build stage info for all explorable groups
    group_infos = []    # Per-group stage info for explore_overlap_kernel
    group_indices = []  # Maps info index back to group index
    stage_node_maps = []  # Stage-to-node maps for StructuralConfig

    for i, group in enumerate(groups):
        # Overlap explorer uses DES which requires standard stage structure.
        # Skip groups with streaming/recurrence for overlap (their depth is
        # determined by the spatial exploration + emitter, not barrier placement).
        if any(d.role == DimRole.STREAMING for d in group.dims.values()):
            continue
        if getattr(group, 'recurrence_info', None) is not None:
            continue

        dims = group.dims
        m_size = 0
        for dname, dinfo in dims.items():
            if dinfo.role == DimRole.SPATIAL:
                m_size = dinfo.size
                break
        if m_size == 0:
            m_size = max((d.size for d in dims.values()), default=128)

        tile_m = PMAX
        tile_n = TILE_N
        if group.schedule and group.schedule.dim_order:
            for ds in group.schedule.dim_order:
                if ds.role == DimRole.SPATIAL:
                    if tile_m == PMAX:
                        tile_m = ds.tile_size
                    else:
                        tile_n = ds.tile_size
        # No tile_m clamping — larger tiles reduce loop overhead

        dtype_str = 'bfloat16'
        if group.nodes:
            dtype_str = group.nodes[0].dtype or 'bfloat16'

        try:
            stages, per_tile_sbuf, batch_total, broadcast_sbuf, snm = \
                build_stages_from_group(group, tile_m, tile_n, dtype_str)
        except Exception as e:
            if verbose:
                print(f"    [Overlap] Group {i}: stage build failed: {e}")
            continue

        if len(stages) < 3:
            continue

        n_tiles = math.ceil(m_size / tile_m) * batch_total
        if n_tiles < 2:
            continue

        group_infos.append({
            'stages': stages,
            'per_tile_sbuf': per_tile_sbuf,
            'n_tiles': n_tiles,
            'broadcast_sbuf': broadcast_sbuf,
        })
        group_indices.append(i)
        stage_node_maps.append(snm)

    if not group_infos:
        return

    # Phase 2: Run kernel-level exploration with cross-group SBUF accounting
    kernel_result = explore_overlap_kernel(
        group_infos,
        sbuf_capacity=SRAM_USABLE,
        max_barriers=3,
        verbose=verbose,
        target_depth=target_depth,
        explore_engines=explore_engines,
    )

    # Phase 3: Attach results to groups
    for j, (gi, result) in enumerate(zip(group_indices, kernel_result.group_results)):
        group = groups[gi]
        snm = stage_node_maps[j]
        stages = group_infos[j]['stages']

        if verbose:
            profile = result.profile
            print(f"    [Overlap] Group {gi}: "
                  f"best_config={result.best_config}, "
                  f"makespan={result.best_makespan:.2f}us, "
                  f"d_eff={result.best_d_eff}, "
                  f"bottleneck={profile.bottleneck_engine if profile else '?'}")
            if profile:
                print(f"      TensorE={profile.tensor_us:.2f}us, "
                      f"VectorE={profile.vector_us:.2f}us, "
                      f"ScalarE={profile.scalar_us:.2f}us, "
                      f"DMA={profile.dma_load_us + profile.dma_store_us:.2f}us")

        if group.schedule is not None:
            group.schedule.overlap_depth = result.best_d_eff
            group.schedule.structural_config = StructuralConfig(
                barrier_positions=result.best_config,
                num_stages=len(stages),
                stage_node_map=snm)
            # STEP framework fields
            group.schedule.predicted_makespan_us = result.best_makespan
            group.schedule.effective_depth = result.best_d_eff
            if target_depth is not None:
                group.schedule.target_depth = target_depth

        group.overlap_result = result


def _explore_overlap_for_group(group: FusionGroup, group_idx: int,
                                verbose: bool) -> None:
    """Run overlapping exploration (O+T inner loop) for one group.

    Per-group variant of the kernel-level exploration, without cross-group
    SBUF accounting.
    """
    from .engine_cost import (
        build_stages_from_group, explore_overlap,
        estimate_engine_profile,
    )
    from ..schedule.types import StructuralConfig

    dims = group.dims
    m_size = 0
    for dname, dinfo in dims.items():
        if dinfo.role == DimRole.SPATIAL:
            m_size = dinfo.size
            break
    if m_size == 0:
        m_size = max((d.size for d in dims.values()), default=128)

    tile_m = PMAX
    tile_n = TILE_N
    if group.schedule and group.schedule.dim_order:
        for ds in group.schedule.dim_order:
            if ds.role == DimRole.SPATIAL:
                if tile_m == PMAX:
                    tile_m = ds.tile_size
                else:
                    tile_n = ds.tile_size
    # Clamp tile_m to PMAX for non-matmul (NKI partition dim limit)
    if not group.has_contractions:
        tile_m = min(tile_m, PMAX)

    dtype_str = 'bfloat16'
    if group.nodes:
        dtype_str = group.nodes[0].dtype or 'bfloat16'

    try:
        stages, per_tile_sbuf, batch_total, _bcast, stage_node_map = build_stages_from_group(
            group, tile_m, tile_n, dtype_str)
    except Exception as e:
        if verbose:
            print(f"    [Overlap] Group {group_idx}: stage build failed: {e}")
        return

    if len(stages) < 3:
        return

    n_tiles = math.ceil(m_size / tile_m) * batch_total
    if n_tiles < 2:
        return

    result = explore_overlap(
        stages, n_tiles, per_tile_sbuf,
        max_barriers=min(3, len(stages) - 2),
        verbose=verbose)

    if verbose:
        profile = result.profile
        print(f"    [Overlap] Group {group_idx}: "
              f"best_config={result.best_config}, "
              f"makespan={result.best_makespan:.2f}us, "
              f"d_eff={result.best_d_eff}, "
              f"bottleneck={profile.bottleneck_engine if profile else '?'}")
        if profile:
            print(f"      TensorE={profile.tensor_us:.2f}us, "
                  f"VectorE={profile.vector_us:.2f}us, "
                  f"ScalarE={profile.scalar_us:.2f}us, "
                  f"DMA={profile.dma_load_us + profile.dma_store_us:.2f}us")

    if group.schedule is not None:
        group.schedule.overlap_depth = result.best_d_eff
        group.schedule.structural_config = StructuralConfig(
            barrier_positions=result.best_config,
            num_stages=len(stages),
            stage_node_map=stage_node_map)

    group.overlap_result = result


def des_makespan_cost(group: FusionGroup, schedule: 'Schedule',
                      hardware_params: Optional[Dict] = None,
                      _stage_cache: Optional[Dict] = None) -> float:
    """Compute CP-SAT makespan for a schedule applied to a fusion group.

    Placement-aware: uses the schedule's operand placements to distinguish
    hoisted DMA (loaded once, amortized) from per-tile DMA (loaded every tile).
    Uses CP-SAT + arithmetic steady-state extension for accurate temporal evaluation.

    Args:
        group: FusionGroup with nodes, dims, etc.
        schedule: Schedule object (used for tile sizes AND placements)
        hardware_params: Optional dict overriding hardware constants.
        _stage_cache: Optional dict for caching build_stages_from_group results
                     keyed by (tile_m, tile_n).

    Returns:
        CP-SAT makespan in microseconds. Returns float('inf') on failure.
    """
    from .engine_cost import build_stages_from_group, _dma_latency_us
    from .tile_scheduler import Stage, OoOTileScheduler
    from ..schedule.hardware import SRAM_USABLE as _SRAM_USABLE

    hw = hardware_params or {}
    sbuf_capacity = hw.get('sbuf_capacity', _SRAM_USABLE)

    dims = group.dims
    m_size = 0
    n_size = 0
    for dname, dinfo in dims.items():
        if dinfo.role == DimRole.SPATIAL:
            if m_size == 0:
                m_size = dinfo.size
            else:
                n_size = dinfo.size
    if m_size == 0:
        m_size = max((d.size for d in dims.values()), default=128)

    # Extract tile sizes from schedule
    tile_m = PMAX
    tile_n = TILE_N
    if schedule and schedule.dim_order:
        for ds in schedule.dim_order:
            if ds.role == DimRole.SPATIAL:
                if tile_m == PMAX:
                    tile_m = ds.tile_size
                else:
                    tile_n = ds.tile_size
    # Clamp tile_m to PMAX for non-matmul (NKI partition dim limit)
    if not group.has_contractions:
        tile_m = min(tile_m, PMAX)

    dtype_str = 'bfloat16'
    if group.nodes:
        dtype_str = group.nodes[0].dtype or 'bfloat16'

    # Cache stage building: same (tile_m, tile_n) always produces same stages
    cache_key = (tile_m, tile_n)
    if _stage_cache is not None and cache_key in _stage_cache:
        stages, per_tile_sbuf, batch_total, broadcast_sbuf = _stage_cache[cache_key]
    else:
        try:
            stages, per_tile_sbuf, batch_total, broadcast_sbuf, _snm = \
                build_stages_from_group(group, tile_m, tile_n, dtype_str)
        except Exception:
            return float('inf')
        if _stage_cache is not None:
            _stage_cache[cache_key] = (stages, per_tile_sbuf, batch_total, broadcast_sbuf)

    if len(stages) < 3:
        return float('inf')

    n_tiles_m = math.ceil(m_size / tile_m)
    n_tiles_n = math.ceil(n_size / tile_n) if n_size > 0 else 1
    n_tiles = n_tiles_m * n_tiles_n * batch_total
    if n_tiles < 1:
        return float('inf')

    # Placement-aware DMA adjustment
    adjusted_stages = list(stages)
    if schedule and schedule.placements:
        total_dma_bytes = schedule.total_dma()
        if total_dma_bytes > 0 and n_tiles > 0:
            per_tile_dma_bytes = total_dma_bytes / n_tiles
            for i, s in enumerate(adjusted_stages):
                if s.engine.name == 'DMA_READ':
                    adjusted_stages[i] = Stage(
                        stage_id=s.stage_id,
                        engine=s.engine,
                        latency_us=_dma_latency_us(int(per_tile_dma_bytes)),
                        sbuf_bytes=s.sbuf_bytes,
                        name=s.name,
                    )
                    break

    result = OoOTileScheduler(
        adjusted_stages, n_tiles,
        sbuf_capacity=sbuf_capacity,
        per_tile_sbuf=per_tile_sbuf,
        barrier_positions=[],
        record_timeline=False,
    ).schedule()

    if result.makespan <= 0.0:
        return float('inf')
    return result.makespan


def _should_explore(group: FusionGroup) -> bool:
    """Always returns True: all groups go through exploration.

    Streaming, dispatch, and recurrence groups participate in the full
    P2 x T x P3 x M exploration. STREAMING dims are treated as sequential
    (like CONTRACTION) for permutation/tiling. The emitter dispatch
    (streaming vs recurrence vs spatial) is unchanged — exploration only
    determines the schedule, not the emitter path.
    """
    return True


def _pipeline_depth_cost(schedule: Schedule, dims: Dict[str, DimInfo],
                         has_contraction: bool) -> float:
    """Pipeline-depth-aware cost model for schedule selection.

    Terms:
    - Pipeline depth = product of all loop iteration counts
    - Contraction (K) not innermost: massive PSUM save/restore penalty
    - Smaller K tiles: more accumulation overhead
    - Larger free-dim tiles: better amortization of DMA/loop overhead

    Lower cost = better schedule.
    """
    # Compute iteration counts and identify dimension roles
    iters = {}
    tile_sizes = {}
    dim_roles = {}
    contraction_innermost = True

    for ds in schedule.dim_order:
        n_iters = math.ceil(ds.size / ds.tile_size) if ds.tile_size > 0 else 1
        iters[ds.name] = n_iters
        tile_sizes[ds.name] = ds.tile_size
        dim_roles[ds.name] = ds.role

    # Check if contraction is innermost (last in the order)
    core_dims = [ds for ds in schedule.dim_order if ds.role != DimRole.BATCH]
    if has_contraction and core_dims:
        last_core = core_dims[-1]
        if last_core.role != DimRole.CONTRACTION:
            contraction_innermost = False

    # Pipeline depth = total iterations (product of all iter counts)
    pipeline_depth = 1
    for n in iters.values():
        pipeline_depth *= n

    # Base cost = pipeline depth (more iterations = less overlap per tile)
    cost = float(pipeline_depth)

    # Penalty: contraction NOT innermost (K-non-innermost ordering)
    # PSUM must be saved/restored between iterations → massive overhead
    # On hardware N_M_K is several times slower than M_N_K for matmul workloads
    if has_contraction and not contraction_innermost:
        # Find K iteration count — penalty scales with it
        for ds in core_dims:
            if ds.role == DimRole.CONTRACTION:
                k_iters = math.ceil(ds.size / ds.tile_size)
                cost *= k_iters * 3.5  # PSUM save/restore overhead per K iter
                break

    # Penalty: small contraction tiles (K=64 vs K=128)
    # More PSUM accumulations, more instruction overhead
    for ds in core_dims:
        if ds.role == DimRole.CONTRACTION:
            if ds.tile_size < PMAX:
                cost *= 2.2  # penalty for K tiles below PMAX
            break

    # Penalty: PSUM congestion when partition dimension is the inner loop.
    # Partition dim = SPATIAL with tile ≤ PMAX. Free dim = other SPATIAL.
    # When partition is inner, concurrent tiles each hold PSUM[P×free_tile].
    # Larger free tiles → fewer concurrent tiles in PSUM → worse overlap.
    # When free dim is inner, PSUM is sequentially reused → no congestion.
    if has_contraction and contraction_innermost and len(core_dims) >= 2:
        inner_non_k = core_dims[-2]  # innermost non-K dim
        # Identify partition (tile ≤ PMAX) and free (the other SPATIAL)
        spatial_dims = [ds for ds in core_dims if ds.role == DimRole.SPATIAL]
        par_dim = None
        free_dim = None
        for ds in spatial_dims:
            if ds.tile_size <= PMAX:
                par_dim = ds
            else:
                free_dim = ds
        # If both are ≤ PMAX, first is partition, second is free
        if par_dim is not None and free_dim is None and len(spatial_dims) == 2:
            free_dim = [ds for ds in spatial_dims if ds.name != par_dim.name][0]
        if par_dim is not None and free_dim is not None:
            if inner_non_k.name == par_dim.name:
                # Partition is inner → PSUM congestion from free dim
                n_psum_blocks = math.ceil(free_dim.tile_size / PMAX)
                if n_psum_blocks > 1:
                    cost *= n_psum_blocks

    return cost


def _explore_group(group: FusionGroup, graph: Graph,
                   verbose: bool,
                   search_method: str = 'deterministic',
                   search_seed: int = 42) -> Optional[Schedule]:
    """Explore P2 × T × P3 × M for one group via feedback-directed beam search.

    Single unified method:
      - Seeds from P2 × T enumeration (analytical pruning)
      - Feedback beam search with 4-dimensional mutations (T, P2, P3, M)
      - eval_fn builds and returns the complete Schedule
      - Best Schedule is directly usable by emitter — no reconstruction

    search_method:
      - 'deterministic': current feedback beam search (default)
      - 'random': generate random SearchCandidates, evaluate with same eval_fn
      - 'hybrid': deterministic beam search + 5 random candidates per round
      - 'exhaustive': every tile pair and loop order (for targets with few legal tiles)
    """
    from .engine_cost import build_stages_from_group, _dma_latency_us
    from .tile_scheduler import Stage, OoOTileScheduler
    from .cp_bridge import cp_evaluate
    from .feedback import (
        SearchCandidate, extract_feedback, extract_feedback_from_cp,
        feedback_beam_search,
    )

    hw = _hardware.active()
    dims = group.dims
    operand_specs = _build_operand_specs(group)
    has_contraction = group.has_contractions

    m_size = n_size = 0
    for dname, dinfo in dims.items():
        if dinfo.role == DimRole.SPATIAL:
            if m_size == 0:
                m_size = dinfo.size
            else:
                n_size = dinfo.size
    if m_size == 0:
        m_size = max((d.size for d in dims.values()), default=128)

    perms = _enumerate_permutations(dims, has_contraction)
    perm_names = [pn for pn, _ in perms]
    default_perm = perm_names[0] if perm_names else ""
    dtype_str = group.nodes[0].dtype if group.nodes else 'bfloat16'

    # ── Generate seed candidates from P2 × T enumeration ──
    # Collect per-perm seeds, then put the first seed from each perm at
    # the front to ensure all perms get evaluated in the initial beam.
    # Without this, beam_width=20 fills entirely with the first perm's
    # tile variants, starving other perms of evaluation.
    per_perm_seeds = {pn: [] for pn, _ in perms}
    seen = set()
    for perm_name, core_perm in perms:
        tile_configs = _enumerate_tile_configs(core_perm, dims, has_contraction)
        for tile_config in tile_configs:
            dim_order = _build_dim_order(dims, core_perm, tile_config)
            placements = _enumerate_placements(dim_order, operand_specs)

            tm, tn = hw.PMAX, hw.TILE_N
            for ds in dim_order:
                if ds.role == DimRole.SPATIAL:
                    if tm == hw.PMAX:
                        tm = ds.tile_size
                    else:
                        tn = ds.tile_size
            # No tile_m clamping -- larger tiles reduce loop overhead
            key = (tm, tn, perm_name)
            if key in seen:
                continue
            seen.add(key)
            per_perm_seeds[perm_name].append(SearchCandidate(
                tile_m=tm, tile_n=tn,
                perm_name=perm_name,
                tile_config=dict(tile_config),
                mutation=f"seed({tm},{tn},{perm_name})",
            ))

    # Interleave: first seed from each perm at front (perm diversity),
    # then remaining seeds in perm order (tile diversity).
    seeds = []
    seen_in_seeds = set()
    for pn, _ in perms:
        if per_perm_seeds[pn]:
            seeds.append(per_perm_seeds[pn][0])
            seen_in_seeds.add(id(per_perm_seeds[pn][0]))
    for pn, _ in perms:
        for s in per_perm_seeds[pn]:
            if id(s) not in seen_in_seeds:
                seeds.append(s)

    if verbose:
        print(f"    [Explorer] {len(seeds)} seed candidates")

    if not seeds:
        return group.schedule

    # ── Single eval_fn: builds Schedule, sweeps placements, runs DES ──
    # Returns (makespan, feedback, stages, snm, schedule).
    _schedule_cache = {}  # candidate.key() → Schedule (for retrieval)

    def eval_fn(candidate):
        perm_core = None
        for pn, pc in perms:
            if pn == candidate.perm_name:
                perm_core = pc
                break
        if perm_core is None:
            perm_core = perms[0][1]

        tc = candidate.tile_config
        if tc is None:
            tile_configs = _enumerate_tile_configs(perm_core, dims, has_contraction)
            tc = tile_configs[0] if tile_configs else {}
        tile_m, tile_n = candidate.tile_m, candidate.tile_n
        if hw.TILES_FROM_CANDIDATE:
            tc = _candidate_tile_config(dims, tile_m, tile_n)
            tile_m, tile_n = _effective_tiles(dims, tc, tile_m, tile_n)
        variants = hw.tile_variants(group, tc) if hw.tile_variants is not None else [(tc, {})]
        if hw.tile_legal is not None:
            variants = [(v, low) for v, low in variants if hw.tile_legal(group, v, low)]
        if not variants:
            raise ValueError(f"tile configuration {tc} is not legal on this target")

        best_ms = float('inf')
        best_sched = None
        best_cp_eval = None
        best_adjusted = None
        best_parts = None
        for vtc, lowering in variants:
            dim_order = _build_dim_order(dims, perm_core, vtc)
            if hw.block_placements is not None:
                placement_combos = hw.block_placements(group, dim_order, operand_specs,
                                                       lowering)
            else:
                placement_combos = _enumerate_placements(dim_order, operand_specs)
            if not placement_combos:
                placement_combos = [[]]

            # Build stages once (same for all placements of this candidate)
            stage_tiles = vtc if hw.TILES_FROM_CANDIDATE else None
            stages, per_tile_sbuf, batch_total, broadcast_sbuf, snm = \
                build_stages_from_group(
                    group, tile_m, tile_n, dtype_str,
                    engine_overrides=candidate.engine_overrides or None,
                    tiles=stage_tiles, lowering=lowering or None,
                    order=[ds.name for ds in dim_order] if stage_tiles else None)
            n_tiles = math.ceil(m_size / tile_m) * batch_total
            sbuf_capacity = max(hw.SRAM_USABLE - broadcast_sbuf, 0)
            stages, per_tile_sbuf, n_tiles, step_us = _pipeline_units(
                group, stages, per_tile_sbuf, n_tiles, tile_m, tile_n, stage_tiles)

            # Sweep ALL placements and keep best (this IS the hoisting exploration)
            # CP-SAT evaluates each placement's DMA-adjusted stages
            for placements in placement_combos:
                schedule = Schedule(
                    dim_order=dim_order,
                    placements=placements,
                    loop_order_name=candidate.perm_name,
                    lowering=dict(lowering),
                )
                # Note: total_sbuf() overcounts fused intermediates (10-30x).
                # CP's SRAM parameter handles real feasibility. No filter here.

                # DMA adjustment from placement
                adjusted = list(stages)
                total_dma = schedule.total_dma()
                if total_dma > 0 and n_tiles > 0:
                    per_tile_dma = total_dma / n_tiles
                    for i, s in enumerate(adjusted):
                        if s.engine.name == 'DMA_READ':
                            # Ensure minimum DMA latency for CP solver stability
                            dma_us = max(0.1, _dma_latency_us(int(per_tile_dma)))
                            adjusted[i] = Stage(
                                stage_id=s.stage_id, engine=s.engine,
                                latency_us=dma_us,
                                sbuf_bytes=s.sbuf_bytes, name=s.name)
                            break
                adjusted = _with_step_overhead(adjusted, step_us)

                # CP-SAT on up to 4 tiles; results cached by stage signature
                sram_mb = (sbuf_capacity + broadcast_sbuf) / (1024 * 1024)
                cp_eval = cp_evaluate(
                    adjusted, per_tile_sbuf, n_tiles,
                    sram_mb=sram_mb,
                    broadcast_sbuf_bytes=broadcast_sbuf,
                    n_cp=min(4, n_tiles),
                    timeout_s=5,
                )
                if cp_eval is not None and cp_eval.makespan > 0:
                    ms = cp_eval.makespan
                else:
                    ms = float('inf')

                if ms > 0 and ms < best_ms:
                    best_ms = ms
                    best_sched = schedule
                    best_adjusted = adjusted
                    best_cp_eval = cp_eval
                    best_parts = (stages, snm, sbuf_capacity)
            if best_parts is None:
                best_parts = (stages, snm, sbuf_capacity)
        stages, snm, sbuf_capacity = best_parts

        if best_sched is None:
            best_sched = Schedule(dim_order=dim_order,
                                  placements=placement_combos[0],
                                  loop_order_name=candidate.perm_name)
            best_ms = float('inf')

        # Cache the Schedule so we can retrieve it at the end
        _schedule_cache[candidate.key()] = best_sched

        # Extract feedback from CP evaluation
        if best_cp_eval is not None:
            feedback = extract_feedback_from_cp(
                best_cp_eval, best_adjusted or stages, sbuf_capacity)
        else:
            from ..codegen.nki_ops import Engine as _Eng
            from .feedback import BottleneckFeedback, SignalType
            feedback = BottleneckFeedback(
                makespan=best_ms, d_eff=0, sram_utilization=0,
                depth_limited=False, engine_utils={},
                bottleneck_engine=_Eng.VECTOR, idle_engines=[],
                imbalance_ratio=1.0, ii_actual=0, ii_theoretical=0,
                stall_ratio=1.0, dma_utilization=0.0, signal=SignalType.GOOD)

        # Permutation switching cost: the temporal model can't capture
        # all effects of loop order (NCC compilation, fusion data flow).
        # Apply a 2% penalty for non-default perms UNLESS the DMA savings
        # from this permutation are significant (>2x reduction), in which
        # case the loop reordering is justified by real data reuse benefits.
        if (candidate.perm_name != default_perm and
                candidate.perm_name and default_perm):
            # Check if this permutation significantly reduces DMA
            dma_this = best_sched.total_dma() if best_sched else float('inf')
            # Build a schedule with the default perm for DMA comparison
            default_core = None
            for pn, pc in perms:
                if pn == default_perm:
                    default_core = pc
                    break
            if default_core is not None and dma_this > 0:
                tc_default = candidate.tile_config or {}
                try:
                    do_default = _build_dim_order(dims, default_core, tc_default)
                    pl_default = _enumerate_placements(do_default, operand_specs)
                    if pl_default:
                        s_default = Schedule(dim_order=do_default,
                                             placements=pl_default[0],
                                             loop_order_name=default_perm)
                        dma_default = s_default.total_dma()
                        dma_ratio = dma_default / max(dma_this, 1)
                    else:
                        dma_ratio = 1.0
                except Exception:
                    dma_ratio = 1.0
            else:
                dma_ratio = 1.0

            # Only waive penalty if DMA savings are large AND the group
            # doesn't have norm+matmul fusion. Norm+matmul groups suffer from
            # N-outer because normalization is recomputed per N-block.
            has_norm = any(n.op_type.name in ('MEAN', 'SQRT', 'DIV', 'RSQRT')
                          for n in group.nodes)
            has_matmul = any(n.op_type.name == 'MATMUL' for n in group.nodes)
            has_prologue = any(n.op_type.name in ('ADD', 'TRANSPOSE')
                              for n in group.nodes) and has_matmul
            is_sensitive = (has_norm and has_matmul) or has_prologue

            if is_sensitive or dma_ratio < 2.0:
                best_ms *= hw.PERM_SWITCH_PENALTY
                feedback.makespan = best_ms
            # When DMA savings are large (>2x) and group is pure matmul
            # without norm or activation, the penalty is already waived.

        # SBUF pressure penalty for matmul groups: the emitter pre-loads
        # both LHS and RHS when using full preload. With M-outer, both
        # are pre-loaded simultaneously. When this exceeds ~80% of SBUF,
        # NCC can't double-buffer effectively, degrading pipeline depth.
        # With N-outer, LHS is streamed inline (one tile at a time),
        # freeing SBUF for better pipelining.
        if has_contraction and best_sched is not None and best_ms < float('inf'):
            k_size = 0
            for dname, dinfo in dims.items():
                if dinfo.role == DimRole.CONTRACTION:
                    k_size = dinfo.size
                    break
            if k_size > 0:
                first_spatial = None
                second_spatial_tile = 0
                for ds in best_sched.dim_order:
                    if ds.role == DimRole.SPATIAL:
                        if first_spatial is None:
                            first_spatial = ds.name
                        else:
                            second_spatial_tile = ds.tile_size
                            break
                if first_spatial is not None and second_spatial_tile > 0:
                    emitter_block = min(hw.BLOCK_M, m_size)
                    inner_tile = max(second_spatial_tile, hw.BLOCK_N)
                    lhs_preload = emitter_block * k_size * 2
                    rhs_preload = k_size * inner_tile * 2
                    acc_size = emitter_block * inner_tile * 4
                    # Identify M dim (first spatial by convention)
                    m_dim_name = None
                    for dname, dinfo in dims.items():
                        if dinfo.role == DimRole.SPATIAL:
                            if m_dim_name is None:
                                m_dim_name = dname
                    if first_spatial == m_dim_name:
                        total_emitter_sbuf = lhs_preload + rhs_preload + acc_size
                    else:
                        streaming_lhs = hw.PMAX * hw.PMAX * 2
                        total_emitter_sbuf = rhs_preload + streaming_lhs + acc_size
                    sbuf_ratio = total_emitter_sbuf / hw.SRAM_USABLE
                    if sbuf_ratio > 0.80:
                        excess = min(sbuf_ratio - 0.80, 0.20) / 0.20
                        penalty = 1.0 + hw.PRELOAD_PRESSURE_PENALTY * excess
                        best_ms *= penalty
                        feedback.makespan = best_ms

        # DMA tiebreaker: add a tiny DMA-proportional term to break ties
        # when CP-SAT makespans are nearly identical between perms.
        if best_sched is not None and best_ms < float('inf'):
            dma_bytes = best_sched.total_dma()
            dma_penalty_us = dma_bytes / (1024.0 * 1024.0) * 0.001
            best_ms += dma_penalty_us
            feedback.makespan = best_ms

        if CANDIDATE_LOG is not None:
            CANDIDATE_LOG.append({
                'group': group, 'key': candidate.key(), 'candidate': copy.deepcopy(candidate),
                'schedule': copy.deepcopy(best_sched), 'model_us': best_ms})

        return best_ms, feedback, stages, snm

    # ── Run search based on method ──
    if search_method == 'exhaustive':
        result = _exhaustive_search(eval_fn, perms, dims, verbose)
    elif search_method == 'random':
        result = _random_search(
            group=group,
            eval_fn=eval_fn,
            seeds=seeds,
            perms=perms,
            dims=dims,
            m_size=m_size,
            n_size=n_size,
            has_contraction=has_contraction,
            seed=search_seed,
            verbose=verbose,
        )
    else:
        random_per_round = 5 if search_method == 'hybrid' else 0
        result = feedback_beam_search(
            group=group,
            eval_fn=eval_fn,
            initial_candidates=seeds,
            beam_width=20,
            available_perms=perm_names,
            max_rounds=5,
            max_m=m_size,
            max_n=max(n_size, 512),
            verbose=verbose,
            random_per_round=random_per_round,
            random_seed=search_seed,
        )

    if result is None or result.best_candidate is None:
        return group.schedule

    # ── Refinement: re-rank the best few candidates with CP-SAT ──
    from .feedback import BottleneckFeedback
    beam = getattr(result, '_final_beam', None)
    if beam is None:
        # Fallback: just use the best candidate
        beam = [result.best_candidate]

    # Collect unique top candidates (up to 5)
    top_candidates = []
    seen_keys = set()
    for c in ([result.best_candidate] + (beam if beam else [])):
        if c and c.key() not in seen_keys and c.feedback is not None:
            top_candidates.append(c)
            seen_keys.add(c.key())
        if len(top_candidates) >= 5:
            break

    # Re-evaluate top candidates with CP-SAT
    cp_best_ms = float('inf')
    cp_best_candidate = result.best_candidate
    for c in top_candidates:
        sched = _schedule_cache.get(c.key())
        if sched is None:
            continue
        # Rebuild stages for this candidate
        try:
            c_tm, c_tn = c.tile_m, c.tile_n
            c_tiles = None
            if hw.TILES_FROM_CANDIDATE:
                c_tm, c_tn = _effective_tiles(dims, _candidate_tile_config(dims, c_tm, c_tn),
                                              c_tm, c_tn)
                c_tiles = {ds.name: ds.tile_size for ds in sched.dim_order
                           if ds.role != DimRole.BATCH}
            stg, pts, bt, bcast, _ = build_stages_from_group(
                group, c_tm, c_tn, dtype_str,
                engine_overrides=c.engine_overrides or None,
                tiles=c_tiles, lowering=sched.lowering or None,
                order=[ds.name for ds in sched.dim_order] if c_tiles else None)
            nt = math.ceil(m_size / c_tm) * bt
            sc = max(hw.SRAM_USABLE - bcast, 0)
            stg, pts, nt, c_step_us = _pipeline_units(group, stg, pts, nt, c_tm, c_tn, c_tiles)
            # DMA-adjusted stages
            adj = list(stg)
            td = sched.total_dma()
            if td > 0 and nt > 0:
                ptd = td / nt
                for i, s in enumerate(adj):
                    if s.engine.name == 'DMA_READ':
                        ptd_us = _dma_latency_us(int(ptd))
                        adj[i] = Stage(stage_id=s.stage_id, engine=s.engine,
                                       latency_us=ptd_us,
                                       sbuf_bytes=s.sbuf_bytes, name=s.name)
                        break
            adj = _with_step_overhead(adj, c_step_us)
            smb = (sc + bcast) / (1024 * 1024)
            cp = cp_evaluate(adj, pts, nt, sram_mb=smb,
                             broadcast_sbuf_bytes=bcast,
                             n_cp=min(4, nt), timeout_s=5)
            if cp and cp.makespan > 0 and cp.makespan < cp_best_ms:
                cp_best_ms = cp.makespan
                cp_best_candidate = c
        except Exception:
            pass

    best = cp_best_candidate
    best_schedule = _schedule_cache.get(best.key())
    if best_schedule is None:
        # Not cached: re-evaluate to populate the cache
        eval_fn(best)
        best_schedule = _schedule_cache.get(best.key(), group.schedule)

    if CANDIDATE_LOG is not None:
        CANDIDATE_LOG.append({'group': group, 'selected_key': best.key()})
        for seed in seeds:
            if seed.key() not in _schedule_cache:
                eval_fn(seed)

    apply_engine_mapping(group, best, best_schedule)
    if not hw.EXPLORE_OVERLAP and best_schedule is not None and cp_best_ms < float('inf'):
        best_schedule.predicted_makespan_us = cp_best_ms

    if verbose:
        print(f"    [Explorer] {result.rounds} rounds, "
              f"{result.all_evaluated} evals, "
              f"best={result.best_makespan:.1f}us "
              f"{best.describe()}")

    return best_schedule


def apply_engine_mapping(group: FusionGroup, candidate, schedule: Optional[Schedule]) -> None:
    """Record the candidate's per-stage engine overrides on its schedule."""
    from .engine_cost import build_stages_from_group
    if not candidate.engine_overrides or not schedule:
        return
    dtype_str = group.nodes[0].dtype if group.nodes else 'bfloat16'
    _, _, _, _, snm = build_stages_from_group(
        group, candidate.tile_m, candidate.tile_n, dtype_str,
        engine_overrides=candidate.engine_overrides)
    mapping = {}
    for stage_id, node_id in snm.items():
        if node_id in candidate.engine_overrides:
            mapping[stage_id] = candidate.engine_overrides[node_id].name
    if mapping:
        schedule.stage_engine_mapping = mapping


# =========================================================================
# EXHAUSTIVE SEARCH
# =========================================================================

def _exhaustive_search(eval_fn, perms, dims, verbose=False):
    """Evaluate every (tile_m, tile_n, loop order) candidate; returns the model's best.

    Tiles are the multiples of 128 that divide a dimension, plus the whole dimension.
    """
    from .feedback import SearchCandidate, BeamSearchResult

    lane = _hardware.active().PMAX

    def options(sizes):
        largest = max(sizes)
        opts = {s for s in sizes}
        t = lane
        while t < largest:
            if any(s % t == 0 for s in sizes):
                opts.add(t)
            t *= 2
        return sorted(opts)

    spatial = [n for n, d in dims.items() if d.role == DimRole.SPATIAL]
    inner = spatial[1:] + [n for n, d in dims.items()
                           if d.role in (DimRole.CONTRACTION, DimRole.STREAMING)]
    tms = options([dims[spatial[0]].size]) if spatial else [lane]
    tns = options([dims[n].size for n in inner]) if inner else [lane]

    best, best_ms, n_evals = None, float('inf'), 0
    for pn, _ in perms:
        for tm in tms:
            for tn in tns:
                c = SearchCandidate(tile_m=tm, tile_n=tn, perm_name=pn,
                                    mutation=f"grid({tm},{tn},{pn})")
                try:
                    ms, fb, _, _ = eval_fn(c)
                except Exception:
                    continue
                n_evals += 1
                c.feedback = fb
                if ms < best_ms:
                    best, best_ms = c, ms
    if verbose and best is not None:
        print(f"    [Exhaustive] {n_evals} evals, best={best_ms:.1f}us {best.describe()}")
    return BeamSearchResult(best_candidate=best, best_makespan=best_ms, rounds=1,
                            history=[{"round": 0, "evals": n_evals, "best_makespan": best_ms}],
                            all_evaluated=n_evals)


# =========================================================================
# RANDOM SEARCH
# =========================================================================

def _random_search(group, eval_fn, seeds, perms, dims, m_size, n_size,
                   has_contraction, seed=42, verbose=False):
    """Random search: sample random configs, evaluate with same eval_fn, return best.

    Uses the same evaluation budget as the deterministic beam search
    (beam_width=20 * max_rounds=5 = ~100 evaluations).

    Returns a BeamSearchResult-compatible object.
    """
    from .feedback import SearchCandidate, BeamSearchResult, BottleneckFeedback, SignalType
    from ..codegen.nki_ops import Engine

    rng = random.Random(seed)
    perm_names = [pn for pn, _ in perms]

    valid_tms = [t for t in [128, 192, 256, 384, 512, 768, 1024] if t <= max(m_size, 128)]
    valid_tns = [t for t in [128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 4096]
                 if t <= max(n_size, 512)]
    if not valid_tms:
        valid_tms = [128]
    if not valid_tns:
        valid_tns = [128]

    # Total eval budget: match deterministic (seeds + beam_width * rounds)
    n_evals = max(len(seeds), 100)

    best_ms = float('inf')
    best_candidate = None
    total_evals = 0
    _schedule_cache_random = {}

    # Also evaluate all seeds (same as deterministic gets)
    candidates = list(seeds)

    # Add random candidates
    for i in range(n_evals):
        tm = rng.choice(valid_tms)
        tn = rng.choice(valid_tns)
        pn = rng.choice(perm_names)
        hd = rng.choice([-1, 0, 0, 0, 1])  # bias toward 0
        c = SearchCandidate(
            tile_m=tm,
            tile_n=tn,
            perm_name=pn,
            hoist_delta=hd,
            mutation=f"random_{i}",
        )
        candidates.append(c)

    # Deduplicate
    seen_keys = set()
    unique_candidates = []
    for c in candidates:
        k = (c.tile_m, c.tile_n, c.perm_name, c.hoist_delta)
        if k not in seen_keys:
            seen_keys.add(k)
            unique_candidates.append(c)

    for c in unique_candidates:
        try:
            ms, fb, stages, snm = eval_fn(c)
            total_evals += 1
            if ms < best_ms:
                best_ms = ms
                best_candidate = c
                c.feedback = fb
        except Exception:
            total_evals += 1

    if best_candidate is None and seeds:
        best_candidate = seeds[0]

    if verbose and best_candidate:
        print(f"    [Random] {total_evals} evals, "
              f"best={best_ms:.1f}us {best_candidate.describe()}")

    return BeamSearchResult(
        best_candidate=best_candidate,
        best_makespan=best_ms,
        rounds=1,
        history=[{"round": 0, "evals": total_evals, "best_makespan": best_ms}],
        all_evaluated=total_evals,
    )


# =========================================================================
# P2: PERMUTATION ENUMERATION
# =========================================================================

def _enumerate_permutations(dims: Dict[str, DimInfo],
                            has_contraction: bool
                            ) -> List[Tuple[str, List[str]]]:
    """Enumerate all valid loop orderings.

    Rules:
      - Batch dims are always outermost (fixed, not permuted)
      - For contraction (matmul): K must be innermost (PSUM accumulation)
        → permute spatial dims freely above K
      - For reduction: reduction dim innermost (accumulator)
        → permute spatial dims freely above it
      - For pure elementwise: all dims permuted freely
    """
    batch_names = sorted(n for n, d in dims.items() if d.role == DimRole.BATCH)
    core = {n: d for n, d in dims.items() if d.role != DimRole.BATCH}

    if not core:
        return [("trivial", [])]

    # Separate sequential (must be innermost) from spatial (freely permuted)
    # STREAMING dims are treated as sequential for permutation purposes
    sequential = [n for n, d in core.items()
                  if d.role in (DimRole.CONTRACTION, DimRole.REDUCTION, DimRole.STREAMING)]
    spatial = [n for n, d in core.items()
               if d.role not in (DimRole.CONTRACTION, DimRole.REDUCTION, DimRole.STREAMING)]

    if not spatial:
        # Only sequential dims — no permutation freedom
        return [("seq_only", sequential)]

    results = []

    # All permutations of spatial dims, with sequential pinned innermost
    for perm in itertools.permutations(spatial):
        core_order = list(perm) + sequential
        name = "_".join(core_order)
        results.append((name, core_order))

    # Also try interleaved: sequential between spatial dims
    # (e.g., [M, K, N] for matmul — K between M and N)
    if len(spatial) >= 2 and len(sequential) == 1 and not _hardware.active().SEQUENTIAL_INNERMOST:
        for i in range(1, len(spatial)):
            for perm in itertools.permutations(spatial):
                core_order = list(perm[:i]) + sequential + list(perm[i:])
                name = "_".join(core_order) + "_interleaved"
                # Deduplicate
                if not any(c[1] == core_order for c in results):
                    results.append((name, core_order))

    return results


# =========================================================================
# T: TILE SIZE ENUMERATION
# =========================================================================

def _enumerate_tile_configs(core_perm: List[str],
                            dims: Dict[str, DimInfo],
                            has_contraction: bool
                            ) -> List[Dict[str, int]]:
    """Enumerate MEMORY tile size candidates for each dimension.

    Memory tiles define loop iteration granularity (how much data per iteration).
    Compute tiles are fixed by the hardware (128x128x512 for TensorE) and formed
    within each instruction. Larger memory tiles amortize DMA/loop overhead but use more SBUF.

    Tile ranges:
      - SPATIAL dims: {128, 256, 512, 1024, 2048, min(4096, dim_size)}
      - CONTRACTION dims: {512, 1024, 2048, min(4096, dim_size)}
        (K is the memory tile for the K-loop; nc_matmul tiles it to 128)
      - REDUCTION dims: {512, 1024, min(dim_size, 4096)}
    All configs are filtered by SBUF feasibility at the end.
    """
    hw = _hardware.active()
    candidates = [{}]

    for name in core_perm:
        d = dims[name]
        new_candidates = []

        if d.role == DimRole.CONTRACTION:
            # K: memory tile for the contraction loop. Include smaller tiles
            # for workloads with small K (e.g., K=128).
            tiles = _unique_tiles([
                min(128, d.size),
                min(256, d.size),
                min(512, d.size),
                min(1024, d.size),
                min(2048, d.size),
                min(4096, d.size),
            ], d.size)
        elif d.role == DimRole.STREAMING:
            # Streaming dim: more granular tiling for SBUF-sensitive workloads
            tiles = _unique_tiles([
                min(128, d.size),
                min(256, d.size),
                min(512, d.size),
                min(1024, d.size),
                min(2048, d.size),
                min(4096, d.size),
            ], d.size)
        elif d.role == DimRole.REDUCTION:
            # Reduction: memory tile for the reduction loop.
            tiles = _unique_tiles([
                min(hw.TILE_N, d.size),    # 512
                min(1024, d.size),
                min(d.size, 4096),
            ], d.size)
        elif d.role == DimRole.SPATIAL:
            if d.size <= hw.PMAX:
                # Small spatial: only one tile size
                tiles = [d.size]
            else:
                # Spatial: memory tile controls how many rows loaded per iteration.
                # Compute tiles (128-row chunks) are formed within each instruction.
                tiles = _unique_tiles([
                    min(hw.PMAX, d.size),       # 128 (minimum, = compute tile)
                    min(256, d.size),
                    min(hw.BLOCK_M, d.size),    # 512
                    min(1024, d.size),
                    min(2048, d.size),
                    min(4096, d.size),
                ], d.size)
        else:
            tiles = [min(hw.PMAX, d.size)]

        for base in candidates:
            for t in tiles:
                new = dict(base)
                new[name] = t
                new_candidates.append(new)
        candidates = new_candidates

    # SBUF feasibility filter: reject configs where estimated SBUF > capacity.
    # For contraction (matmul): SBUF = LHS(M×K) + RHS(K×N) + ACC(M×N).
    # For reduction/spatial: SBUF = input(M×N) + output(M×N).
    feasible = []
    for config in candidates:
        tile_sizes = [config.get(name, dims[name].size) for name in core_perm]
        if has_contraction and len(tile_sizes) >= 3:
            # Matmul: sum of 2D faces, not 3D volume
            # Identify spatial (M, N) and contraction (K) tiles
            spatial_tiles = []
            contraction_tile = 0
            for name in core_perm:
                t = config.get(name, dims[name].size)
                if dims[name].role == DimRole.CONTRACTION:
                    contraction_tile = t
                else:
                    spatial_tiles.append(t)
            if len(spatial_tiles) >= 2 and contraction_tile > 0:
                m_t, n_t = spatial_tiles[0], spatial_tiles[1]
                # LHS(M×K) + RHS(K×N) in float16 + ACC(M×N) in float32
                estimated_sbuf = (m_t * contraction_tile * 2
                                  + contraction_tile * n_t * 2
                                  + m_t * n_t * 4)
            else:
                estimated_sbuf = 1
                for t in tile_sizes:
                    estimated_sbuf *= t
                estimated_sbuf *= 6
        else:
            # Non-contraction: input + output buffers
            estimated_sbuf = 1
            for t in tile_sizes:
                estimated_sbuf *= t
            estimated_sbuf *= 4  # input + output at 2B each
        if estimated_sbuf <= hw.SRAM_USABLE:
            feasible.append(config)

    return feasible if feasible else candidates[:1]  # Always return at least one


def _pipeline_units(group, stages, per_tile_sbuf, n_tiles, tile_m, tile_n, tiles=None):
    """(stages, buffer bytes, unit count, per-unit loop overhead) of the pipelined unit.

    The unit is one M tile, or with ``PIPELINE_GRID_STEPS`` one step of the generated
    kernel's grid (the kernel overlaps block copies with compute from step to step), in
    which case an M tile's work is divided evenly over its steps.
    """
    from .engine_cost import grid_steps_per_tile
    hw = _hardware.active()
    if not (hw.GRID_STEP_US or hw.PIPELINE_GRID_STEPS):
        return stages, per_tile_sbuf, n_tiles, 0.0
    steps = grid_steps_per_tile(group, tile_m, tile_n, tiles)
    if not hw.PIPELINE_GRID_STEPS or steps <= 1:
        return stages, per_tile_sbuf, n_tiles, hw.GRID_STEP_US * steps
    stages = [dataclasses.replace(s, latency_us=s.latency_us / steps) for s in stages]
    return stages, per_tile_sbuf // steps, n_tiles * steps, hw.GRID_STEP_US


def _with_step_overhead(stages, step_us: float):
    """Charge the fixed cost of one loop iteration to the unit's busiest compute engine.

    The per-iteration work of a generated loop (block-copy issue and waits, pipeline
    bookkeeping) runs in the same instruction stream as the iteration's compute, so it
    lengthens the critical engine instead of overlapping with it.
    """
    from .tile_scheduler import Stage
    if not step_us:
        return stages
    busy = {}
    for s in stages:
        if 'DMA' not in s.engine.name:
            busy[s.engine] = busy.get(s.engine, 0.0) + s.latency_us
    if not busy:
        return stages
    engine = max(busy, key=busy.get)
    return list(stages) + [Stage(stage_id=max(s.stage_id for s in stages) + 1, engine=engine,
                                 latency_us=step_us, name="grid_step")]


def _candidate_tile_config(dims: Dict[str, DimInfo], tile_m: int, tile_n: int) -> Dict[str, int]:
    """Tile configuration of a search candidate.

    The first spatial dimension is tiled by ``tile_m``; the second spatial dimension and the
    contraction and streaming dimensions by ``tile_n`` (the tiles the cost model assumes in
    ``build_stages_from_group``). Reduction dimensions stay whole.
    """
    config = {}
    first_spatial = True
    for name, d in dims.items():
        if d.role == DimRole.SPATIAL:
            config[name] = min(tile_m if first_spatial else tile_n, d.size)
            first_spatial = False
        elif d.role in (DimRole.CONTRACTION, DimRole.STREAMING):
            config[name] = min(tile_n, d.size)
        elif d.role == DimRole.REDUCTION:
            config[name] = d.size
    return config


def _effective_tiles(dims: Dict[str, DimInfo], config: Dict[str, int],
                     tile_m: int, tile_n: int) -> Tuple[int, int]:
    """(tile_m, tile_n) as realized by ``config``, for the stage builder."""
    spatial = [n for n, d in dims.items() if d.role == DimRole.SPATIAL]
    inner = spatial[1:] + [n for n, d in dims.items()
                           if d.role in (DimRole.CONTRACTION, DimRole.STREAMING,
                                         DimRole.REDUCTION)]
    if spatial:
        tile_m = config[spatial[0]]
    if inner:
        tile_n = config[inner[0]]
    return tile_m, tile_n


def _unique_tiles(raw: List[int], dim_size: int) -> List[int]:
    """Deduplicate tile sizes and ensure they divide the dim cleanly."""
    seen = set()
    result = []
    for t in raw:
        t = max(1, t)
        # Prefer tiles that divide evenly
        if dim_size % t != 0:
            # Try nearby clean divisors
            for adj in [t, t - t % 64 if t > 64 else t]:
                if adj > 0 and dim_size % adj == 0:
                    t = adj
                    break
        if t not in seen:
            seen.add(t)
            result.append(t)
    return result if result else [min(PMAX, dim_size)]


# =========================================================================
# P3: PLACEMENT ENUMERATION
# =========================================================================

def _enumerate_placements(dim_order: List[DimSchedule],
                          operand_specs: List[Dict]
                          ) -> List[List[OperandPlacement]]:
    """Enumerate operand placement (hoist level) combinations.

    For each non-fused operand, compute valid hoist levels:
      - Minimum: outermost loop that touches operand's dims (algebraic optimal)
      - Maximum: innermost loop level
      - Also try one level deeper than optimal (trade SBUF for less reloading)

    Returns Cartesian product of per-operand hoist levels.
    """
    n_levels = len(dim_order)
    if n_levels == 0:
        # No loops → all at level 0
        return [[OperandPlacement(
            producer_id=op['producer_id'],
            consumer_id=op['consumer_id'],
            dims=op.get('dims', set()),
            block_bytes=op.get('block_bytes', 0),
            hoist_level=0,
            is_fused=op.get('is_fused', False),
            axis_map=op.get('axis_map', {}),
        ) for op in operand_specs]]

    # For each operand, compute candidate hoist levels
    per_operand_levels = []
    for op in operand_specs:
        if op.get('is_fused', False):
            # Fused operands stay in SBUF — no HBM load, fixed at 0
            per_operand_levels.append([0])
            continue

        op_dims = op.get('dims', set())

        # Algebraic optimal: outermost level touching operand's dims
        min_level = 0
        for ds in dim_order:
            if ds.name in op_dims:
                min_level = ds.nest_level
                break

        # Max level: innermost
        max_level = n_levels - 1

        # Generate candidate levels: min, min+1, max (if different)
        levels = sorted(set([
            min_level,
            min(min_level + 1, max_level),
            max_level,
        ]))
        per_operand_levels.append(levels)

    # Cartesian product (with cap to avoid explosion)
    total = 1
    for levels in per_operand_levels:
        total *= len(levels)

    # If too many combinations, reduce to top-5 operands varied
    if total > 500:
        # Only vary the 5 operands with largest block_bytes
        sizes = [(i, op.get('block_bytes', 0))
                 for i, op in enumerate(operand_specs)]
        sizes.sort(key=lambda x: -x[1])
        vary_set = {idx for idx, _ in sizes[:5]}
        for i in range(len(per_operand_levels)):
            if i not in vary_set:
                per_operand_levels[i] = per_operand_levels[i][:1]

    combos = list(itertools.product(*per_operand_levels))

    result = []
    for combo in combos:
        placements = []
        for i, op in enumerate(operand_specs):
            hoist = combo[i]
            # Compute block bytes with tile config from dim_order
            tile_config = {ds.name: ds.tile_size for ds in dim_order}
            if callable(op.get('block_bytes_fn')):
                block_bytes = op['block_bytes_fn'](tile_config)
            else:
                block_bytes = op.get('block_bytes', 0)

            placements.append(OperandPlacement(
                producer_id=op['producer_id'],
                consumer_id=op['consumer_id'],
                dims=op.get('dims', set()),
                block_bytes=block_bytes,
                hoist_level=hoist,
                is_fused=op.get('is_fused', False),
                axis_map=op.get('axis_map', {}),
            ))
        result.append(placements)

    return result


# =========================================================================
# SCHEDULE CONSTRUCTION
# =========================================================================

def _build_dim_order(dims: Dict[str, DimInfo],
                     core_perm: List[str],
                     tile_config: Dict[str, int]) -> List[DimSchedule]:
    """Convert permutation + tile config → List[DimSchedule]."""
    dim_order = []
    level = 0

    # Batch dims first (outermost)
    for name in sorted(n for n, d in dims.items() if d.role == DimRole.BATCH):
        d = dims[name]
        dim_order.append(DimSchedule(
            name=name, size=d.size, tile_size=d.size,
            nest_level=level, iteration='affine', role=DimRole.BATCH))
        level += 1

    # Core dims in permutation order
    for name in core_perm:
        d = dims[name]
        tile = tile_config.get(name, d.size)
        dim_order.append(DimSchedule(
            name=name, size=d.size, tile_size=tile,
            nest_level=level, iteration=d.iteration, role=d.role,
            access=d.access,
            schedule_input=getattr(d, 'schedule_input', None),
            count_input=getattr(d, 'count_input', None)))
        level += 1

    return dim_order


# =========================================================================
# OPERAND SPEC BUILDER (reuses partitioner logic)
# =========================================================================

def _build_operand_specs(group: FusionGroup) -> List[Dict]:
    """Build operand specifications for placement enumeration.

    Replicates _build_operand_specs from partitioner.py but simplified:
    we only need producer_id, consumer_id, dims, block_bytes, is_fused.
    """
    from ..analysis.liveness import find_fused_edges
    from ..schedule.hardware import dtype_bytes as _dtype_bytes

    operands = []
    node_ids = {n.id for n in group.nodes}
    fused_ids = {pid for pid, cid in group.fused_edges}
    dims = group.dims

    seen = set()  # (producer_id, consumer_id) dedup

    for node in group.nodes:
        for inp in node.inputs:
            key = (inp.id, node.id)
            if key in seen:
                continue
            seen.add(key)

            is_fused = (inp.id, node.id) in group.fused_edges
            inp_dims = _infer_operand_dims(inp, dims)

            def make_bytes_fn(shape, dt):
                def fn(tile_config):
                    return _compute_block_bytes(shape, dt, dims, tile_config)
                return fn

            operands.append({
                'producer_id': inp.id,
                'consumer_id': node.id,
                'dims': inp_dims,
                'block_bytes_fn': make_bytes_fn(inp.shape, inp.dtype),
                'block_bytes': _tensor_bytes(inp.shape, inp.dtype),
                'is_fused': is_fused,
                'axis_map': {},
            })

    return operands


def _infer_operand_dims(node: Node, dims: Dict[str, DimInfo]) -> Set[str]:
    """Infer which schedule dims an operand depends on.

    Uses positional matching for M/N/K dims (same as partitioner):
      - M matches shape[-2], N matches shape[-1], K matches either
    Falls back to size matching for other dims.
    This avoids false dependencies when M and N have the same size.
    """
    result = set()
    shape = node.shape
    if not shape:
        return result
    ndim = len(shape)

    for dname, dinfo in dims.items():
        if dinfo.role == DimRole.BATCH:
            # Batch dims: present if tensor has enough dimensions
            if ndim > 2:
                result.add(dname)
        elif dname == 'M':
            # M matches shape[-2] by position
            if ndim >= 2 and shape[-2] == dinfo.size:
                result.add('M')
        elif dname == 'N':
            # N matches shape[-1] by position
            if ndim >= 1 and shape[-1] == dinfo.size:
                result.add('N')
        elif dname == 'K':
            # K appears in either position for matmul inputs
            if ndim >= 2 and (shape[-1] == dinfo.size or shape[-2] == dinfo.size):
                result.add('K')
        else:
            # Generic dimension: match by size
            for s in shape:
                if s == dinfo.size and s > 1:
                    result.add(dname)
                    break
    return result


def _compute_block_bytes(shape, dtype, dims, tile_config):
    """Compute bytes for one tile block of a tensor."""
    if not shape:
        return 0
    dbytes = dtype_bytes(dtype)
    block = dbytes
    for s in shape:
        # Find matching dim and use its tile size
        matched = False
        for dname, dinfo in dims.items():
            if dinfo.size == s and s > 1 and dname in tile_config:
                block *= tile_config[dname]
                matched = True
                break
        if not matched:
            block *= s
    return block


def _tensor_bytes(shape, dtype):
    """Full tensor size in bytes."""
    if not shape:
        return 0
    result = dtype_bytes(dtype)
    for s in shape:
        result *= s
    return result


# =========================================================================
# FEEDBACK-DIRECTED BEAM SEARCH (Coarse-to-Fine Refinement)
# =========================================================================

def feedback_refine_group(group: FusionGroup, graph: Graph,
                          verbose: bool = False,
                          beam_width: int = 20,
                          max_rounds: int = 5) -> Optional['BeamSearchResult']:
    """Run bottleneck-directed beam search on a fusion group.

    This is an optional refinement step AFTER _explore_group() has found
    a good initial schedule. It uses DES feedback signals (SRAM pressure,
    engine imbalance, pipeline stalls) to apply directed mutations.

    Args:
        group: FusionGroup with existing schedule from _explore_group()
        graph: Full IR graph
        verbose: Print per-round details
        beam_width: Max candidates per round
        max_rounds: Max refinement rounds

    Returns:
        BeamSearchResult, or None if refinement is not applicable.
    """
    from .engine_cost import build_stages_from_group, _dma_latency_us
    from .tile_scheduler import Stage, OoOTileScheduler
    from .feedback import (
        SearchCandidate, extract_feedback, feedback_beam_search,
    )

    dims = group.dims
    m_size = 0
    n_size = 0
    for dname, dinfo in dims.items():
        if dinfo.role == DimRole.SPATIAL:
            if m_size == 0:
                m_size = dinfo.size
            else:
                n_size = dinfo.size
    if m_size == 0:
        return None

    # Get available permutations (P2 exploration)
    perm_list = _enumerate_permutations(dims, group.has_contractions)
    perm_names = [name for name, _ in perm_list]
    operand_specs = _build_operand_specs(group)

    # Current schedule's config
    base_tile_m = PMAX
    base_tile_n = TILE_N
    base_perm = perm_names[0] if perm_names else ""
    if group.schedule and group.schedule.dim_order:
        for ds in group.schedule.dim_order:
            if ds.role == DimRole.SPATIAL:
                if base_tile_m == PMAX:
                    base_tile_m = ds.tile_size
                else:
                    base_tile_n = ds.tile_size
        base_perm = group.schedule.loop_order_name or base_perm

    # Build initial candidates spanning all 4 dimensions
    initial = []
    initial.append(SearchCandidate(tile_m=base_tile_m, tile_n=base_tile_n,
                                    perm_name=base_perm, mutation="baseline"))
    # Tile variations
    for tm_scale in [0.5, 2.0]:
        tm = max(128, min(m_size, int(base_tile_m * tm_scale)))
        if tm != base_tile_m:
            initial.append(SearchCandidate(tile_m=tm, tile_n=base_tile_n,
                                            perm_name=base_perm,
                                            mutation=f"seed_tm={tm}"))
    for tn_scale in [0.5, 2.0]:
        tn = max(128, min(max(n_size, 512), int(base_tile_n * tn_scale)))
        if tn != base_tile_n:
            initial.append(SearchCandidate(tile_m=base_tile_m, tile_n=tn,
                                            perm_name=base_perm,
                                            mutation=f"seed_tn={tn}"))
    # Add one candidate per alternative permutation
    for pn in perm_names:
        if pn != base_perm:
            initial.append(SearchCandidate(tile_m=base_tile_m, tile_n=base_tile_n,
                                            perm_name=pn,
                                            mutation=f"seed_perm={pn}"))

    dtype_str = group.nodes[0].dtype if group.nodes else 'bfloat16'

    # Eval function: builds Schedule from candidate fields, runs DES.
    # Hoisting: hoist_delta adjusts the base placement hoist levels.
    def eval_fn(candidate):
        # Resolve permutation → dim_order + placements
        perm_core = None
        for pn, pc in perm_list:
            if pn == candidate.perm_name:
                perm_core = pc
                break
        if perm_core is None:
            perm_core = perm_list[0][1]

        tile_configs = _enumerate_tile_configs(perm_core, dims,
                                                group.has_contractions)
        # Find best matching tile config
        best_tc = tile_configs[0] if tile_configs else {}
        for tc in tile_configs:
            # Match tile_m and tile_n
            vals = list(tc.values())
            if len(vals) >= 2 and vals[0] == candidate.tile_m and vals[1] == candidate.tile_n:
                best_tc = tc
                break

        dim_order = _build_dim_order(dims, perm_core, best_tc)
        placement_combos = _enumerate_placements(dim_order, operand_specs)

        # Apply hoist_delta: shift non-fused placement hoist levels
        placements = placement_combos[0] if placement_combos else []
        if candidate.hoist_delta != 0 and placement_combos:
            # Pick a placement combo with adjusted hoist levels
            target_idx = max(0, min(len(placement_combos) - 1,
                                     len(placement_combos) // 2 + candidate.hoist_delta))
            placements = placement_combos[target_idx]

        schedule = Schedule(
            dim_order=dim_order,
            placements=placements,
            loop_order_name=candidate.perm_name,
        )

        # Build stages and run DES
        stages, per_tile_sbuf, batch_total, broadcast_sbuf, snm = \
            build_stages_from_group(
                group, candidate.tile_m, candidate.tile_n, dtype_str,
                engine_overrides=candidate.engine_overrides or None)

        # Apply placement-aware DMA adjustment
        n_tiles = math.ceil(m_size / candidate.tile_m) * batch_total
        sbuf_capacity = SRAM_USABLE - broadcast_sbuf
        sbuf_capacity = max(sbuf_capacity, 0)

        adjusted_stages = list(stages)
        if schedule.placements:
            total_dma = schedule.total_dma()
            if total_dma > 0 and n_tiles > 0:
                per_tile_dma = total_dma / n_tiles
                for i, s in enumerate(adjusted_stages):
                    if s.engine.name == 'DMA_READ':
                        adjusted_stages[i] = Stage(
                            stage_id=s.stage_id, engine=s.engine,
                            latency_us=_dma_latency_us(int(per_tile_dma)),
                            sbuf_bytes=s.sbuf_bytes, name=s.name)
                        break

        sram_mb = (sbuf_capacity + broadcast_sbuf) / (1024 * 1024)
        cp_eval = cp_evaluate(
            adjusted_stages, per_tile_sbuf, n_tiles,
            sram_mb=sram_mb,
            broadcast_sbuf_bytes=broadcast_sbuf,
            n_cp=min(4, n_tiles),
            timeout_s=2,
        )
        if cp_eval is not None and cp_eval.makespan > 0:
            feedback = extract_feedback_from_cp(cp_eval, adjusted_stages, sbuf_capacity)
            return cp_eval.makespan, feedback, stages, snm
        else:
            from ..codegen.nki_ops import Engine as _Eng
            from .feedback import BottleneckFeedback, SignalType
            feedback = BottleneckFeedback(
                makespan=float('inf'), d_eff=0, sram_utilization=0,
                depth_limited=False, engine_utils={},
                bottleneck_engine=_Eng.VECTOR, idle_engines=[],
                imbalance_ratio=1.0, ii_actual=0, ii_theoretical=0,
                stall_ratio=1.0, dma_utilization=0.0, signal=SignalType.GOOD)
            return float('inf'), feedback, stages, snm

    result = feedback_beam_search(
        group=group,
        eval_fn=eval_fn,
        initial_candidates=initial,
        beam_width=beam_width,
        available_perms=perm_names,
        max_rounds=max_rounds,
        max_m=m_size,
        max_n=max(n_size, 512),
        verbose=verbose,
    )

    # Apply best candidate's engine overrides to the group's schedule
    # so the emitter can use alternative NKI templates.
    if (result and result.best_candidate and
            result.best_candidate.engine_overrides and group.schedule):
        # Build stage_id → engine_name mapping from node_id overrides
        # using the structural_config's stage_node_map (inverted)
        if group.schedule.structural_config:
            snm = group.schedule.structural_config.stage_node_map
            mapping = {}
            for stage_id, node_id in snm.items():
                if node_id in result.best_candidate.engine_overrides:
                    eng = result.best_candidate.engine_overrides[node_id]
                    mapping[stage_id] = eng.name
            if mapping:
                group.schedule.stage_engine_mapping = mapping

    return result
