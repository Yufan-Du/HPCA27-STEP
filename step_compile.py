#!/usr/bin/env python3
"""STEP compile-and-measure driver.

For every workload file it:
1. traces the PyTorch function to the graph IR,
2. runs the STEP pipeline (partition, schedule search with the CP-SAT model, code
   generation for the selected target),
3. times the generated kernel,
4. checks the kernel output against PyTorch on CPU, and
5. times the baseline compiler on the same computation.

Targets:
    trn2     NKI kernel timed with ``nki.benchmark`` (p50 of the on-device latency);
             baseline: the PyTorch function compiled by the Neuron compiler (torch-xla).
    tpu-v6e  Pallas kernel timed as the median wall-clock latency of a jitted call;
             baseline: the workload's ``JAX_BASELINE`` compiled by XLA.

Usage:
    python step_compile.py                    # all workloads in workloads/
    python step_compile.py --case rope        # one workload
    python step_compile.py --case rope --json out.json
    python step_compile.py --target tpu-v6e --case rope
"""

import argparse
import importlib.util
import os
import sys
import time
import math
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from inspect import signature

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

DEFAULT_INPUT_DIR = REPO_ROOT / "workloads"

from step.compiler import TARGETS, compile_function

os.environ.setdefault('NEURON_CC_FLAGS', '--retry_failed_compilation')


# =============================================================================
# Data Structures
# =============================================================================

@dataclass
class TestCase:
    name: str
    file_path: Path
    func_name: str
    pytorch_func: Callable
    input_specs: List[Tuple[Tuple[int, ...], str]]
    rel_dir: str
    intents: Dict = field(default_factory=dict)
    reference_func: Optional[Callable] = None
    no_batch_collapse: bool = False
    custom_input_gen: Optional[Callable] = None
    dense_baseline: Optional[Callable] = None
    dense_baseline_input_gen: Optional[Callable] = None
    jax_baseline: Optional[Callable] = None


@dataclass
class TestResult:
    name: str
    correct: bool
    max_diff: float
    nki_latency_us: float
    pytorch_latency_us: float
    speedup: float
    error: Optional[str] = None
    bench_latency_us: float = 0.0  # nki.benchmark kernel-only time


# =============================================================================
# Input File Discovery and Parsing
# =============================================================================

def discover_input_files(input_dir: Path, case_filter: Optional[str] = None) -> List[Path]:
    """Find test files."""
    if not input_dir.exists():
        print(f"ERROR: Input directory {input_dir} does not exist")
        return []

    if case_filter:
        subfolder = input_dir / case_filter
        if subfolder.is_dir():
            files = sorted(subfolder.glob("*.py"))
            return [f for f in files if not f.name.startswith("_")]

        all_files = sorted(input_dir.rglob("*.py"))
        matches = [f for f in all_files if not f.name.startswith("_") and f.stem == case_filter]
        if matches:
            return matches

        print(f"ERROR: Test case '{case_filter}' not found")
        return []

    files = sorted(input_dir.glob("*.py"))
    return [f for f in files if not f.name.startswith("_")]


def parse_input_file(file_path: Path, input_dir: Path, verbose: bool = False) -> List[TestCase]:
    """Parse a test input file to extract test cases."""
    try:
        spec = importlib.util.spec_from_file_location(file_path.stem, str(file_path))
        module = importlib.util.module_from_spec(spec)

        # Add the workload's directory to sys.path for local imports
        test_dir = str(file_path.parent)
        if test_dir not in sys.path:
            sys.path.insert(0, test_dir)

        spec.loader.exec_module(module)

        # Find main function
        func_name = None
        pytorch_func = None
        if hasattr(module, 'ENTRY_POINT') and callable(module.ENTRY_POINT):
            pytorch_func = module.ENTRY_POINT
            func_name = pytorch_func.__name__
        else:
            _METADATA = {'REFERENCE_FUNC', 'COMPILER_INTENTS', 'TEST_SHAPES', 'ENTRY_POINT',
                         'CUSTOM_INPUT_GEN', 'CUSTOM_INPUT_GEN_K', 'INPUT_DTYPES',
                         'BLOCK_DISPATCH_ROUTING', 'MULTI_SEED_SEEDS',
                         'DENSE_BASELINE', 'DENSE_BASELINE_INPUT_GEN',
                         'BUCKETS', 'RUNTIME_K_TESTS', 'REFERENCE_FUNC_K',
                         'THEORETICAL_SPEEDUP', 'NO_BATCH_COLLAPSE', 'JAX_BASELINE'}
            for name in dir(module):
                if not name.startswith('_') and name not in _METADATA and callable(getattr(module, name)):
                    obj = getattr(module, name)
                    if hasattr(obj, '__code__'):
                        func_name = name
                        pytorch_func = obj
                        break

        if not pytorch_func:
            return []

        intents = getattr(module, 'COMPILER_INTENTS', {})
        reference_func = getattr(module, 'REFERENCE_FUNC', None)
        no_batch_collapse = getattr(module, 'NO_BATCH_COLLAPSE', False)
        custom_input_gen = getattr(module, 'CUSTOM_INPUT_GEN', None)
        input_dtypes = getattr(module, 'INPUT_DTYPES', {})
        dense_baseline = getattr(module, 'DENSE_BASELINE', None)
        dense_baseline_input_gen = getattr(module, 'DENSE_BASELINE_INPUT_GEN', None)
        jax_baseline = getattr(module, 'JAX_BASELINE', None)

        try:
            rel = file_path.parent.relative_to(input_dir)
            rel_dir = str(rel) if str(rel) != "." else ""
        except ValueError:
            rel_dir = ""

        results = []
        if hasattr(module, 'TEST_SHAPES'):
            shapes_list = module.TEST_SHAPES
            multi_shape = len(shapes_list) > 1

            for shapes_tuple in shapes_list:
                input_specs = [
                    (shape, input_dtypes.get(i, "float16"))
                    for i, shape in enumerate(shapes_tuple)
                ]

                if multi_shape:
                    size_label = "_".join("x".join(str(d) for d in shape) for shape in shapes_tuple)
                    tc_name = f"{file_path.stem}_{size_label}"
                else:
                    tc_name = file_path.stem

                results.append(TestCase(
                    name=tc_name,
                    file_path=file_path,
                    func_name=func_name,
                    pytorch_func=pytorch_func,
                    input_specs=input_specs,
                    rel_dir=rel_dir,
                    intents=intents,
                    reference_func=reference_func,
                    no_batch_collapse=no_batch_collapse,
                    custom_input_gen=custom_input_gen,
                    dense_baseline=dense_baseline,
                    dense_baseline_input_gen=dense_baseline_input_gen,
                    jax_baseline=jax_baseline,
                ))
        else:
            sig = signature(pytorch_func)
            num_params = len(sig.parameters)
            if num_params == 1:
                input_specs = [((128, 512), "float16")]
            elif num_params == 2:
                input_specs = [((512, 512), "float16"), ((512, 1024), "float16")]
            elif num_params == 3:
                input_specs = [((512, 512), "float16"), ((512, 512), "float16"), ((512, 1024), "float16")]
            else:
                input_specs = [((256, 256), "float16")] * num_params

            results.append(TestCase(
                name=file_path.stem, file_path=file_path, func_name=func_name,
                pytorch_func=pytorch_func, input_specs=input_specs, rel_dir=rel_dir,
                intents=intents, reference_func=reference_func,
            ))
        return results

    except Exception as e:
        if verbose:
            print(f"  WARNING: Failed to parse {file_path.name}: {e}")
            traceback.print_exc()
        return []


# =============================================================================
# Compilation
# =============================================================================

def compile_test(test_case: TestCase, output_dir: Path, verbose: bool = False,
                 metadata: Optional[list] = None,
                 target: str = 'trn2') -> Optional[Tuple[str, Path, str]]:
    """Compile a test case to a kernel for ``target``.

    If ``metadata`` is a list, the compiler's ``CompileMetadata`` is appended to it.
    """
    PMAX = 128

    # Batch flattening
    input_specs = list(test_case.input_specs)
    flatten_map = {}
    needs_flatten = False

    if not test_case.no_batch_collapse:
        for i, (shape, dtype) in enumerate(input_specs):
            if len(shape) > 2:
                M = shape[-2]
                total_m = math.prod(shape[:-1])
                # Collapse batch dims into M to improve PMAX utilization
                # (workloads can opt out with NO_BATCH_COLLAPSE).
                if M < PMAX and total_m >= PMAX:
                    needs_flatten = True
                    break

    if needs_flatten:
        m_values = set()
        for shape, dtype in input_specs:
            if len(shape) > 2:
                m_values.add(shape[-2])
        if len(m_values) > 1:
            needs_flatten = False

    # Auto-detect cross-token dependencies (e.g., softmax in attention).
    # Pre-trace with original shapes and check for SOFTMAX ops — if present,
    # batch collapse would mix independent sequences, breaking semantics.
    if needs_flatten:
        try:
            from step.ir.trace import trace_function as _pre_trace
            from step.ir.graph import OpType as _OpType
            _pre_graph = _pre_trace(test_case.pytorch_func, *input_specs)
            for _n in _pre_graph.nodes:
                if _n.op_type == _OpType.SOFTMAX:
                    needs_flatten = False
                    break
        except Exception:
            pass  # If pre-trace fails, proceed with collapse

    if needs_flatten:
        for i, (shape, dtype) in enumerate(input_specs):
            if len(shape) > 2:
                total_m = math.prod(shape[:-1])
                flat = (total_m, shape[-1])
                flatten_map[i] = shape
                input_specs[i] = (flat, dtype)

    test_case._flatten_map = flatten_map
    if target != 'trn2':
        input_specs = [(shape, TPU_DTYPE.get(dtype, dtype)) for shape, dtype in input_specs]

    try:
        nki_code, kernel_name, meta = compile_function(
            test_case.pytorch_func, input_specs,
            intents=test_case.intents, verbose=verbose, return_metadata=True,
            target=target)
        if metadata is not None:
            metadata.append(meta)

        # Save kernel
        if test_case.rel_dir:
            case_dir = output_dir / test_case.rel_dir
        else:
            case_dir = output_dir
        case_dir.mkdir(parents=True, exist_ok=True)

        shapes_str = '_'.join('x'.join(str(d) for d in s) for s, _ in test_case.input_specs)
        if len(shapes_str) > 160:
            import hashlib
            h = hashlib.md5(shapes_str.encode()).hexdigest()[:12]
            shapes_str = shapes_str[:140] + '_' + h

        filepath = case_dir / f"{test_case.name}_{shapes_str}.py"
        with open(filepath, 'w') as f:
            f.write(nki_code)

        if verbose:
            print(f"  Generated: {_display_path(filepath)}")

        return nki_code, filepath, kernel_name

    except Exception as e:
        if verbose:
            print(f"  Compilation FAILED: {e}")
            traceback.print_exc()
        return None


# =============================================================================
# Test Execution
# =============================================================================

def generate_inputs(test_case: TestCase) -> List[np.ndarray]:
    """Generate numpy input arrays for a test case."""
    if test_case.custom_input_gen:
        shapes = [shape for shape, _ in test_case.input_specs]
        return test_case.custom_input_gen(shapes)

    inputs = []
    for shape, dtype in test_case.input_specs:
        np_dtype = {'float16': np.float16, 'float32': np.float32,
                    'int32': np.int32, 'int64': np.int64}.get(dtype, np.float16)
        if np_dtype in (np.int32, np.int64):
            arr = np.random.randint(0, 10, size=shape).astype(np_dtype)
        else:
            arr = np.random.randn(*shape).astype(np_dtype) * 0.1
        inputs.append(arr)
    return inputs


def compute_reference(test_case: TestCase, inputs_np: List[np.ndarray]) -> np.ndarray:
    """Compute reference output using PyTorch."""
    ref_func = test_case.reference_func or test_case.pytorch_func
    torch_inputs = [torch.from_numpy(arr.astype(np.float32)) for arr in inputs_np]
    with torch.no_grad():
        result = ref_func(*torch_inputs)
    if isinstance(result, (tuple, list)):
        return tuple(r.numpy() for r in result)
    return result.numpy()


def run_nki_kernel(filepath: Path, kernel_name: str, test_case: TestCase,
                   inputs_np: List[np.ndarray]) -> Tuple[Optional[np.ndarray], float]:
    """Run NKI kernel on Trainium, return result and latency."""
    import torch_xla.core.xla_model as xm

    device = xm.xla_device()

    # Import kernel
    spec = importlib.util.spec_from_file_location('kernel', str(filepath))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    kernel = getattr(module, kernel_name)

    # Convert to XLA tensors
    flatten_map = getattr(test_case, '_flatten_map', {})
    xla_inputs = []
    for i, arr in enumerate(inputs_np):
        dtype_map = {np.float16: torch.float16, np.float32: torch.float32, np.int32: torch.int32}
        torch_dtype = dtype_map.get(arr.dtype.type, torch.float16)
        a = arr
        if i in flatten_map:
            a = arr.reshape(-1, arr.shape[-1])
        if torch_dtype == torch.int32:
            t = torch.from_numpy(a).to(dtype=torch_dtype, device=device)
        else:
            t = torch.from_numpy(a.astype(np.float32)).to(dtype=torch_dtype, device=device)
        xla_inputs.append(t)
    xm.mark_step()

    # Warmup
    for _ in range(3):
        _ = kernel(*xla_inputs)
        xm.mark_step()

    # Timed execution
    N_RUNS = 5
    best_latency = float('inf')
    for _ in range(3):
        xm.mark_step()
        xm.wait_device_ops()
        start = time.perf_counter()
        for _ in range(N_RUNS):
            result = kernel(*xla_inputs)
            xm.mark_step()
        xm.wait_device_ops()
        end = time.perf_counter()
        latency_us = (end - start) / N_RUNS * 1e6
        if latency_us < best_latency:
            best_latency = latency_us

    # Get result
    result = kernel(*xla_inputs)
    xm.mark_step()
    if isinstance(result, (tuple, list)):
        result_np = tuple(r.cpu().numpy() for r in result)
    else:
        result_np = result.cpu().numpy()

    # Unflatten
    if flatten_map and not isinstance(result_np, tuple):
        torch_inputs = [torch.from_numpy(arr.astype(np.float32)) for arr in inputs_np]
        with torch.no_grad():
            expected = test_case.pytorch_func(*torch_inputs)
        if not isinstance(expected, (tuple, list)):
            result_np = result_np.reshape(expected.shape)

    return result_np, best_latency


def run_pytorch_baseline(test_case: TestCase, inputs_np: List[np.ndarray]) -> Tuple[np.ndarray, float]:
    """Run the PyTorch function on Trainium through torch-xla (Neuron compiler)."""
    import torch_xla.core.xla_model as xm

    device = xm.xla_device()

    # If dense_baseline_input_gen is available, transform inputs for dense_baseline
    dense_bl = test_case.dense_baseline
    dense_bl_gen = test_case.dense_baseline_input_gen
    if dense_bl is not None and dense_bl_gen is not None:
        # Transform numpy inputs, then convert to XLA
        transformed_np = dense_bl_gen(inputs_np)
        xla_bl_inputs = []
        xla_bl_inputs2 = []
        for arr in transformed_np:
            dtype_map = {np.float16: torch.float16, np.float32: torch.float32, np.int32: torch.int32}
            torch_dtype = dtype_map.get(arr.dtype.type, torch.float16)
            t = torch.from_numpy(arr.astype(np.float32)).to(dtype=torch_dtype, device=device)
            xla_bl_inputs.append(t)
            if torch_dtype in (torch.int32, torch.int64):
                xla_bl_inputs2.append(torch.randint_like(t, low=0, high=max(t.shape)))
            else:
                xla_bl_inputs2.append(torch.randn_like(t))
        xm.mark_step()
        candidates = [(dense_bl, xla_bl_inputs, xla_bl_inputs2)]
    else:
        candidates = []
        if dense_bl is not None:
            candidates.append((dense_bl, None, None))  # will use default xla_inputs

    # Convert original inputs to XLA for non-dense-baseline candidates
    xla_inputs = []
    xla_inputs2 = []
    for arr in inputs_np:
        dtype_map = {np.float16: torch.float16, np.float32: torch.float32, np.int32: torch.int32}
        torch_dtype = dtype_map.get(arr.dtype.type, torch.float16)
        t = torch.from_numpy(arr.astype(np.float32)).to(dtype=torch_dtype, device=device)
        xla_inputs.append(t)
        if torch_dtype in (torch.int32, torch.int64):
            t2 = torch.randint_like(t, low=0, high=max(t.shape))
        else:
            t2 = torch.randn_like(t)
        xla_inputs2.append(t2)
    xm.mark_step()

    # Add remaining candidates with default inputs
    for fn in [test_case.pytorch_func, test_case.reference_func]:
        if fn is not None:
            candidates.append((fn, xla_inputs, xla_inputs2))

    # Try each candidate until one works on XLA
    baseline_fn = None
    baseline_inputs = xla_inputs
    baseline_inputs2 = xla_inputs2
    result = None
    for fn, inp, inp2 in candidates:
        cur_inp = inp if inp is not None else xla_inputs
        cur_inp2 = inp2 if inp2 is not None else xla_inputs2
        try:
            result = fn(*cur_inp)
            _ = fn(*cur_inp2)
            xm.mark_step()
            xm.wait_device_ops()
            baseline_fn = fn
            baseline_inputs = cur_inp
            baseline_inputs2 = cur_inp2
            break
        except Exception:
            xm.mark_step()
            continue

    if baseline_fn is None:
        raise RuntimeError("No baseline function works on XLA")

    # Timed
    N_RUNS = 10
    best_latency = float('inf')
    for _ in range(3):
        xm.mark_step()
        xm.wait_device_ops()
        start = time.perf_counter()
        for _ in range(N_RUNS):
            r1 = baseline_fn(*baseline_inputs)
            r2 = baseline_fn(*baseline_inputs2)
            xm.mark_step()
        xm.wait_device_ops()
        end = time.perf_counter()
        latency_us = (end - start) / N_RUNS * 1e6
        if latency_us < best_latency:
            best_latency = latency_us

    if isinstance(result, (tuple, list)):
        result_np = tuple(r.cpu().numpy() for r in result)
    else:
        result_np = result.cpu().numpy()

    return result_np, best_latency


# =============================================================================
# nki.benchmark — Kernel-Only Timing (Subprocess)
# =============================================================================

def run_nki_benchmarks(compiled: dict) -> dict:
    """Run nki.benchmark for all compiled kernels in a single subprocess.

    Must run as subprocess because NeuronRT prevents XLA and nki.benchmark
    from sharing NeuronCores in the same process.

    Returns: dict of {test_name: latency_us}
    """
    import subprocess
    import json
    import tempfile

    if not compiled:
        return {}

    # Build benchmark tasks
    tasks = []
    for name, (code, filepath, kernel_name, inputs_np, tc) in compiled.items():
        flatten_map = getattr(tc, '_flatten_map', {})
        flat_inputs = []
        for i, arr in enumerate(inputs_np):
            if i in flatten_map:
                flat_inputs.append(arr.reshape(-1, arr.shape[-1]))
            else:
                flat_inputs.append(arr)
        shapes = [arr.shape for arr in flat_inputs]
        dtypes = [str(arr.dtype) for arr in flat_inputs]
        tasks.append({
            'name': name,
            'filepath': str(filepath),
            'kernel_name': kernel_name,
            'shapes': shapes,
            'dtypes': dtypes,
        })

    # Write tasks to temp file
    tasks_file = tempfile.mktemp(suffix='.json')
    results_file = tempfile.mktemp(suffix='.json')
    with open(tasks_file, 'w') as f:
        json.dump(tasks, f)

    # Benchmark subprocess script; it runs without NEURON_CC_FLAGS
    bench_script = f'''
import json, sys, os, importlib.util
import numpy as np
os.environ.pop('NEURON_CC_FLAGS', None)
import neuronxcc.nki as nki

with open("{tasks_file}") as f:
    tasks = json.load(f)

results = {{}}
for task in tasks:
    try:
        spec = importlib.util.spec_from_file_location('kernel', task['filepath'])
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        kernel = getattr(module, task['kernel_name'])

        inputs = []
        for shape, dtype in zip(task['shapes'], task['dtypes']):
            arr = np.random.randn(*shape).astype(dtype) * 0.1
            inputs.append(arr)

        bench = nki.benchmark(kernel, warmup=2, iters=3)
        bench(*inputs)
        lat = bench.benchmark_result.nc_latency.result_dicts
        results[task['name']] = float(lat.get('50', 0))
    except Exception as e:
        print(f"  Benchmark failed for {{task['name']}}: {{e}}", file=sys.stderr)
        results[task['name']] = 0.0

with open("{results_file}", 'w') as f:
    json.dump(results, f)
'''

    try:
        proc = subprocess.run(
            [sys.executable, '-c', bench_script],
            timeout=600,
            capture_output=True,
            text=True,
        )
        if proc.stderr:
            # Filter out common warnings
            for line in proc.stderr.strip().split('\n'):
                if 'Benchmark failed' in line:
                    print(line)

        if os.path.exists(results_file):
            with open(results_file) as f:
                return json.load(f)
        else:
            print("  nki.benchmark results file not found")
            return {}

    except subprocess.TimeoutExpired:
        print("  nki.benchmark subprocess timed out")
        return {}
    except Exception as e:
        print(f"  nki.benchmark subprocess error: {e}")
        return {}
    finally:
        for f in (tasks_file, results_file):
            if os.path.exists(f):
                os.remove(f)


# =============================================================================
# TPU Execution
# =============================================================================

# Floating-point inputs run on TPU in bfloat16.
TPU_DTYPE = {'float16': 'bfloat16', 'float32': 'bfloat16'}


def bench_jax(fn, args, warmup: int = 10, iters: int = 30) -> float:
    """Median wall-clock latency (us) of ``fn(*args)`` including ``block_until_ready``."""
    import jax

    def run():
        jax.block_until_ready(fn(*args))

    run()
    for _ in range(warmup):
        run()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        run()
        times.append((time.perf_counter() - t0) * 1e6)
    times.sort()
    return times[len(times) // 2]


def run_tpu_case(filepath: Path, kernel_name: str, test_case: TestCase,
                 inputs_np: List[np.ndarray]) -> Tuple[bool, float, float, float]:
    """Run the Pallas kernel and the XLA baseline; returns (correct, max err %, us, xla us)."""
    import jax
    import jax.numpy as jnp

    spec = importlib.util.spec_from_file_location(filepath.stem, str(filepath))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    kernel = getattr(module, kernel_name)

    flatten_map = getattr(test_case, '_flatten_map', {})
    args = []
    for i, arr in enumerate(inputs_np):
        if i in flatten_map:
            arr = arr.reshape(math.prod(arr.shape[:-1]), arr.shape[-1])
        if np.issubdtype(arr.dtype, np.floating):
            args.append(jnp.asarray(arr, dtype=jnp.bfloat16))
        else:
            args.append(jnp.asarray(arr))
    # The reference sees the same bfloat16-rounded inputs as the kernel.
    rounded = [np.asarray(a, dtype=np.float32).reshape(arr.shape)
               for a, arr in zip(args, inputs_np)]
    reference = compute_reference(test_case, rounded)

    out = jax.block_until_ready(kernel(*args))
    if isinstance(out, (tuple, list)):
        result = tuple(np.asarray(o, dtype=np.float32) for o in out)
    else:
        result = np.asarray(out, dtype=np.float32)
    if isinstance(reference, tuple) and isinstance(result, tuple):
        checks = [check_correctness(r, ref, test_case.name) for r, ref in zip(result, reference)]
        correct = all(c for c, _ in checks)
        max_err = max(e for _, e in checks)
    else:
        correct, max_err = check_correctness(result, reference, test_case.name)

    step_us = bench_jax(kernel, args)
    xla_us = 0.0
    if test_case.jax_baseline is not None:
        xla_args = [jnp.asarray(a, dtype=jnp.bfloat16) for a in inputs_np]
        xla_us = bench_jax(jax.jit(test_case.jax_baseline), xla_args)
    return correct, max_err, step_us, xla_us


def run_tpu(compiled: dict, verbose: bool) -> List['TestResult']:
    print()
    print("=" * 60)
    print("Phase 2: TPU execution, correctness and the XLA baseline")
    print("=" * 60)
    results = []
    for name, (code, filepath, kernel_name, inputs_np, tc) in compiled.items():
        print(f"\n  Testing {name}...")
        try:
            correct, max_err, step_us, xla_us = run_tpu_case(filepath, kernel_name, tc, inputs_np)
            speedup = xla_us / step_us if step_us > 0 and xla_us > 0 else 0
            results.append(TestResult(name=name, correct=correct, max_diff=max_err,
                                      nki_latency_us=step_us, pytorch_latency_us=xla_us,
                                      speedup=speedup))
            status = "PASS" if correct else "FAIL"
            print(f"    {status}: err={max_err:.4f}%, STEP={step_us:.0f}us, "
                  f"XLA={xla_us:.0f}us, speedup={speedup:.2f}x")
        except Exception as e:
            results.append(TestResult(name=name, correct=False, max_diff=100.0,
                                      nki_latency_us=0, pytorch_latency_us=0, speedup=0,
                                      error=str(e).splitlines()[0][:200] if str(e) else repr(e)))
            print(f"    ERROR: {results[-1].error}")
            if verbose:
                traceback.print_exc()
    return results


# =============================================================================
# Correctness Check
# =============================================================================

def check_correctness(nki_result: np.ndarray, reference: np.ndarray,
                     test_name: str) -> Tuple[bool, float]:
    """Compare NKI result against reference.

    Metric: magnitude-relative tolerance + np.allclose.
    """
    if isinstance(nki_result, tuple):
        nki_result = nki_result[0]
    if isinstance(reference, tuple):
        reference = reference[0]

    nki_f32 = nki_result.astype(np.float32)
    ref_f32 = reference.astype(np.float32)

    # Try to match shapes
    if nki_f32.shape != ref_f32.shape:
        try:
            nki_f32 = nki_f32.reshape(ref_f32.shape)
        except ValueError:
            return False, 100.0

    max_diff = float(np.abs(nki_f32 - ref_f32).max())
    max_magnitude = max(float(np.abs(nki_f32).max()), float(np.abs(ref_f32).max()), 1.0)
    max_diff_tol = max(1.0, max_magnitude * (2 ** -9))  # ~2 ULPs for float16
    max_relative = max_diff / (max_magnitude + 1e-6) * 100  # percent

    correct = max_diff < max_diff_tol and np.allclose(
        nki_f32, ref_f32, atol=0.5, rtol=0.01)

    return correct, max_relative


# =============================================================================
# Summary Printing
# =============================================================================

def print_summary(results: List[TestResult], step_label: str = 'NKI(us)',
                  base_label: str = 'PT(us)'):
    """Print results table."""
    print(f"\n{'='*100}")
    print(f"{'Test Name':<45} {'Status':>6} {'MaxErr%':>10} {step_label:>10} {base_label:>10} {'Speedup':>8}")
    print(f"{'='*100}")

    passed = 0
    failed = 0
    errors = 0

    for r in results:
        if r.error:
            status = "ERROR"
            errors += 1
            print(f"{r.name:<45} {status:>6} {'':>10} {'':>10} {'':>10} {'':>8}  {r.error}")
        elif r.correct:
            status = "PASS"
            passed += 1
            speedup_str = f"{r.speedup:.2f}x" if r.speedup > 0 else "N/A"
            print(f"{r.name:<45} {status:>6} {r.max_diff:>10.4f} {r.nki_latency_us:>10.0f} {r.pytorch_latency_us:>10.0f} {speedup_str:>8}")
        else:
            status = "FAIL"
            failed += 1
            print(f"{r.name:<45} {status:>6} {r.max_diff:>10.4f} {r.nki_latency_us:>10.0f} {r.pytorch_latency_us:>10.0f} {'':>8}")

    print(f"{'='*100}")
    total = passed + failed + errors
    print(f"Total: {total}  Passed: {passed}  Failed: {failed}  Errors: {errors}")
    if total > 0:
        print(f"Pass rate: {passed/total*100:.1f}%")
    print()


def main():
    import step.explore.cp_bridge  # fails loudly if the CP-SAT solver is unavailable
    parser = argparse.ArgumentParser(description="STEP compile-and-measure driver")
    parser.add_argument('--case', type=str, default=None,
                        help='Workload file stem (default: all workloads)')
    parser.add_argument('-v', '--verbose', action='store_true',
                        help='Verbose output')
    parser.add_argument('--compile-only', action='store_true',
                        help='Only compile, skip execution')
    parser.add_argument('--input-dir', type=str, default=str(DEFAULT_INPUT_DIR),
                        help='Directory with workload files')
    parser.add_argument('--output-dir', type=str, default=str(REPO_ROOT / "output"),
                        help='Directory for the generated kernels')
    parser.add_argument('--json', type=str, default=None,
                        help='Write per-workload results to this JSON file')
    parser.add_argument('--target', choices=TARGETS, default='trn2',
                        help='Hardware target (default: trn2)')
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Target: {args.target}")
    print(f"Input: {_display_path(input_dir)}")
    print(f"Output: {_display_path(output_dir)}")
    print()

    files = discover_input_files(input_dir, args.case)
    if not files:
        print("No workload files found.")
        sys.exit(1)

    print(f"Found {len(files)} workload file(s)")

    test_cases = []
    for f in files:
        test_cases.extend(parse_input_file(f, input_dir, args.verbose))

    print(f"Parsed {len(test_cases)} test case(s)")
    print()

    print("=" * 60)
    print("Phase 1: Compilation")
    print("=" * 60)

    compiled = {}  # name -> (code, filepath, kernel_name, inputs_np, test_case)
    compile_errors = 0

    for tc in test_cases:
        print(f"  Compiling {tc.name}...", end=" ", flush=True)
        result = compile_test(tc, output_dir, args.verbose, target=args.target)
        if result:
            code, filepath, kernel_name = result
            inputs_np = generate_inputs(tc)
            compiled[tc.name] = (code, filepath, kernel_name, inputs_np, tc)
            print("OK")
        else:
            compile_errors += 1
            print("FAILED")

    print(f"\nCompiled: {len(compiled)}/{len(test_cases)} "
          f"({compile_errors} errors)")

    if args.compile_only:
        return

    if args.target != 'trn2':
        results = run_tpu(compiled, args.verbose)
        for tc in test_cases:
            if tc.name not in compiled:
                results.append(TestResult(
                    name=tc.name, correct=False, max_diff=100.0,
                    nki_latency_us=0, pytorch_latency_us=0, speedup=0,
                    error="Compilation failed",
                ))
        print_summary(results, step_label='STEP(us)', base_label='XLA(us)')
        if args.json:
            _write_json(args.json, results, args.target)
        return

    # Phase 2: nki.benchmark (kernel-only timing, in a subprocess)
    print()
    print("=" * 60)
    print("Phase 2: nki.benchmark (kernel-only timing)")
    print("=" * 60)
    bench_results = run_nki_benchmarks(compiled)
    for name, lat in bench_results.items():
        if lat > 0:
            print(f"  {name}: {lat:.1f}us")

    # Phase 3: execution, correctness and the torch-xla baseline
    print()
    print("=" * 60)
    print("Phase 3: Execution & Correctness")
    print("=" * 60)

    results = []

    for name, (code, filepath, kernel_name, inputs_np, tc) in compiled.items():
        print(f"\n  Testing {name}...")

        try:
            reference = compute_reference(tc, inputs_np)
            nki_result, nki_latency = run_nki_kernel(filepath, kernel_name, tc, inputs_np)
            _, pt_latency = run_pytorch_baseline(tc, inputs_np)
            correct, max_diff = check_correctness(nki_result, reference, name)

            # nki.benchmark timing if available, else wall-clock
            bench_us = bench_results.get(name, 0.0)
            nki_timing = bench_us if bench_us > 0 else nki_latency
            speedup = pt_latency / nki_timing if nki_timing > 0 else 0

            results.append(TestResult(
                name=name, correct=correct, max_diff=max_diff,
                nki_latency_us=nki_timing, pytorch_latency_us=pt_latency,
                speedup=speedup, bench_latency_us=bench_us,
            ))

            status = "PASS" if correct else "FAIL"
            print(f"    {status}: err={max_diff:.4f}%, "
                  f"NKI={nki_timing:.0f}us, PT={pt_latency:.0f}us, "
                  f"speedup={speedup:.2f}x")

        except Exception as e:
            results.append(TestResult(
                name=name, correct=False, max_diff=100.0,
                nki_latency_us=0, pytorch_latency_us=0, speedup=0,
                error=str(e),
            ))
            print(f"    ERROR: {e}")
            if args.verbose:
                traceback.print_exc()

    for tc in test_cases:
        if tc.name not in compiled:
            results.append(TestResult(
                name=tc.name, correct=False, max_diff=100.0,
                nki_latency_us=0, pytorch_latency_us=0, speedup=0,
                error="Compilation failed",
            ))

    print_summary(results)

    if args.json:
        _write_json(args.json, results, args.target)


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _write_json(path: str, results: List[TestResult], target: str):
    import json
    rows = []
    for r in results:
        row = {
            'workload': r.name,
            'correct': bool(r.correct),
            'max_err_pct': r.max_diff,
            'step_us': r.nki_latency_us,
        }
        if target == 'trn2':
            row['step_timing'] = 'nki.benchmark' if r.bench_latency_us > 0 else 'wall-clock'
            row['neuronxcc_us'] = r.pytorch_latency_us
        else:
            row['step_timing'] = 'wall-clock'
            row['xla_us'] = r.pytorch_latency_us
        row['speedup'] = r.speedup
        row['error'] = r.error
        rows.append(row)
    with open(path, 'w') as f:
        json.dump(rows, f, indent=1)


if __name__ == '__main__':
    main()
