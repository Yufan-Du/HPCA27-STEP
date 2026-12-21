#!/usr/bin/env python3
"""Time one generated NKI kernel and estimate its latency from its NEFF.

    python scripts/measure_kernel.py <kernel.py> <kernel_name> '<[[shape, dtype], ...]>'

Run with the working directory where the NEFF should be written. Prints one JSON line:
``measured_us`` (``nki.benchmark`` p50 with the same warmup/iteration counts as
``step_compile.py``), ``estimated_us`` (estimated from the compiled kernel) and the estimator's
per-engine busy time.
"""

import json
import os
import sys

import numpy as np

os.environ.pop('NEURON_CC_FLAGS', None)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))


def main():
    kernel_file, kernel_name, specs = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
    import neuronxcc.nki as nki
    from step.estimate import estimate
    import importlib.util

    spec = importlib.util.spec_from_file_location('kernel', kernel_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    kernel = getattr(module, kernel_name)

    rng = np.random.default_rng(0)
    inputs = [(rng.standard_normal(shape) * 0.1).astype(dtype) for shape, dtype in specs]
    bench = nki.benchmark(kernel, warmup=2, iters=3, save_neff_name='kernel.neff')
    bench(*inputs)
    measured = float(bench.benchmark_result.nc_latency.result_dicts.get('50', 0))

    r = estimate('kernel.neff')
    print(json.dumps({'measured_us': measured, 'estimated_us': r['latency_us'],
                      'estimated_busy_us': r['busy_us'], 'estimate_status': r['status'],
                      'neff_instructions': r['instructions'], 'undecoded': r['undecoded'][:5]}))


if __name__ == '__main__':
    main()
