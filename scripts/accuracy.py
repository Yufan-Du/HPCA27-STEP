#!/usr/bin/env python3
"""Latency estimation accuracy: estimated vs measured latency of kernels from STEP's schedule space.

For each workload the schedule space of every fusion group (loop permutation x memory
tiles x operand placement) is enumerated and ``--samples`` configurations are drawn
uniformly at random (seed ``--seed``). Each sampled configuration is emitted as a kernel
with that group's schedule fixed to it (the other groups keep the partitioner's schedule).
Kernels are deduplicated by their code (comments ignored); together with the kernel STEP
selects, each distinct kernel is compiled and timed with ``nki.benchmark``
(``measured_us``) and estimated from its NEFF (``estimated_us``).

    python scripts/accuracy.py --out results/raw/accuracy.json [--case rope] [--samples 24]
"""

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import step_compile as driver  # noqa: E402
from step.analysis.dimensions import DimRole  # noqa: E402
from step.analysis.mapping import apply_isa_mapping  # noqa: E402
from step.codegen.emitter import Emitter  # noqa: E402
from step.explore.schedule_explorer import (  # noqa: E402
    _build_dim_order, _build_operand_specs, _enumerate_permutations, _enumerate_placements,
    _enumerate_tile_configs, _should_explore)
from step.ir.trace import trace_function  # noqa: E402
from step.ir.transforms import (  # noqa: E402
    fuse_shared_input_matmuls, optimize_transposes, simplify_graph)
from step.partitioner import partition_graph  # noqa: E402
from step.schedule.hardware import PMAX, TILE_N  # noqa: E402
from step.schedule.types import Schedule  # noqa: E402

WORKLOADS = ["rope", "layernorm", "attention_core", "gqa", "mha_qkv_proj", "norm_qkproj",
             "qknorm", "ffn_block", "matmul_add_relu", "mamba"]


def partition(func, specs, intents):
    """Traced, simplified and partitioned graph, as in ``step.compiler.compile_function``."""
    graph = trace_function(func, *specs)
    passes = [optimize_transposes]
    if not intents.get('no_algebraic_rewrites', False):
        passes += [fuse_shared_input_matmuls, optimize_transposes]
    passes.append(simplify_graph)
    for p in passes:
        try:
            graph = p(graph, verbose=False)
        except Exception:
            pass
    groups = partition_graph(graph, intents)
    for g in groups:
        try:
            template = apply_isa_mapping(g, graph)
            if template:
                g.mapped_template = template
        except Exception:
            pass
    return graph, groups


def tile_mn(tile_config, dim_order):
    """Memory tile sizes of the M and N dimensions."""
    for m, n in (('M', 'N'), ('m', 'n')):
        if m in tile_config and n in tile_config:
            return tile_config[m], tile_config[n]
    tile_m, tile_n = PMAX, TILE_N
    for ds in dim_order:
        if ds.role == DimRole.SPATIAL:
            if tile_m == PMAX:
                tile_m = ds.tile_size
            else:
                tile_n = ds.tile_size
    return tile_m, tile_n


def configurations(groups):
    """Every (group, permutation, tile configuration, placement) of the schedule space."""
    out = []
    for gi, g in enumerate(groups):
        if not _should_explore(g) or getattr(g, 'recurrence_info', None) is not None:
            continue
        specs = _build_operand_specs(g)
        for perm_name, core in _enumerate_permutations(g.dims, g.has_contractions):
            for tc in _enumerate_tile_configs(core, g.dims, g.has_contractions):
                dim_order = _build_dim_order(g.dims, core, tc)
                n_place = len(_enumerate_placements(dim_order, specs) or [[]])
                for pi in range(n_place):
                    out.append({'group': gi, 'perm': perm_name,
                                'tiles': {str(k): int(v) for k, v in tc.items()},
                                'placement': pi})
    return out


def fixed_schedule(group, cfg):
    core = dict(_enumerate_permutations(group.dims, group.has_contractions))[cfg['perm']]
    dim_order = _build_dim_order(group.dims, core, cfg['tiles'])
    placements = _enumerate_placements(dim_order, _build_operand_specs(group)) or [[]]
    tile_m, tile_n = tile_mn(cfg['tiles'], dim_order)
    return Schedule(dim_order=dim_order,
                    placements=placements[min(cfg['placement'], len(placements) - 1)],
                    loop_order_name=cfg['perm'], memory_tile_m=tile_m, memory_tile_n=tile_n)


def emit_fixed(func, specs, intents, cfg):
    graph, groups = partition(func, specs, intents)
    groups[cfg['group']].schedule = fixed_schedule(groups[cfg['group']], cfg)
    return Emitter().emit_kernel(groups, graph, intents)


def fingerprint(code):
    text = '\n'.join(line.rstrip() for line in code.splitlines()
                     if not line.strip().startswith('#'))
    return hashlib.sha256(text.encode()).hexdigest()


def measure(kernel_file, kernel_name, specs, workdir, timeout_s):
    os.makedirs(workdir, exist_ok=True)
    cmd = [sys.executable, str(REPO / 'scripts' / 'measure_kernel.py'), str(kernel_file),
           kernel_name, json.dumps(specs)]
    try:
        p = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return {'error': f'timeout after {timeout_s}s'}
    for line in reversed(p.stdout.strip().splitlines()):
        if line.startswith('{'):
            return json.loads(line)
    tail = (p.stdout + p.stderr).strip().splitlines()[-3:]
    return {'error': ' | '.join(tail)[-300:] or f'exit {p.returncode}'}


def run_workload(name, samples, seed, workdir, timeout_s):
    files = driver.discover_input_files(driver.DEFAULT_INPUT_DIR, name)
    tc = driver.parse_input_file(files[0], driver.DEFAULT_INPUT_DIR)[0]
    compiled = driver.compile_test(tc, Path(workdir) / 'selected')
    if not compiled:
        return [{'workload': name, 'error': 'compilation failed'}]
    code, _, kernel_name = compiled

    flatten = getattr(tc, '_flatten_map', {})
    specs = []
    for i, (shape, dtype) in enumerate(tc.input_specs):
        if i in flatten:
            shape = (math.prod(shape[:-1]), shape[-1])
        specs.append((tuple(shape), dtype))

    _, groups = partition(tc.pytorch_func, specs, tc.intents)
    space = configurations(groups)
    picks = random.Random(seed).sample(space, min(samples, len(space)))

    kernels = {fingerprint(code): ('selected', code)}
    failed = []
    for cfg in picks:
        desc = (f"group {cfg['group']} perm={cfg['perm']} tiles={cfg['tiles']} "
                f"placement={cfg['placement']}")
        try:
            k = emit_fixed(tc.pytorch_func, specs, tc.intents, cfg)
        except Exception as e:  # recorded as a codegen failure
            failed.append({'workload': name, 'config': desc,
                           'error': f'codegen: {type(e).__name__}: {e}'})
            continue
        kernels.setdefault(fingerprint(k), (desc, k))
    print(f'   {len(space)} configurations, {len(picks)} sampled, {len(kernels)} distinct kernels',
          flush=True)

    rows = []
    for ki, (desc, kcode) in enumerate(kernels.values()):
        row = {'workload': name, 'kernel': ki, 'selected': ki == 0, 'config': desc,
               'configurations': len(space), 'sampled': len(picks),
               'distinct_kernels': len(kernels)}
        kdir = Path(workdir) / f'kernel{ki:02d}'
        kdir.mkdir(parents=True, exist_ok=True)
        kfile = kdir / 'kernel.py'
        kfile.write_text(kcode)
        t0 = time.time()
        row.update(measure(kfile, kernel_name, [[list(s), d] for s, d in specs], kdir, timeout_s))
        row['measure_s'] = round(time.time() - t0, 1)
        est = row.get("estimated_us")
        est = f'{est:.1f}' if isinstance(est, (int, float)) else '-'
        print(f'   kernel {ki:2d}: measured {row.get("measured_us", "-")} us, '
              f'estimated {est} us {row.get("error", "")}', flush=True)
        rows.append(row)
    return rows + failed


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--case', action='append', help='workload (repeatable; default: all 10)')
    ap.add_argument('--samples', type=int, default=24, help='sampled configurations per workload')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workdir', default=str(REPO / 'output' / 'accuracy'))
    ap.add_argument('--timeout', type=int, default=1800, help='per-kernel timeout (s)')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    out = Path(args.out)
    done = json.loads(out.read_text()) if out.exists() else []
    finished = {r['workload'] for r in done}
    for name in args.case or WORKLOADS:
        if name in finished:
            continue
        print(f'== {name}', flush=True)
        try:
            rows = run_workload(name, args.samples, args.seed,
                                os.path.join(os.path.abspath(args.workdir), name), args.timeout)
        except Exception as e:
            rows = [{'workload': name, 'error': f'{type(e).__name__}: {e}'}]
        done.extend(rows)
        out.write_text(json.dumps(done, indent=1))


if __name__ == '__main__':
    main()
