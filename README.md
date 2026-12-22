<div align="center">

# HPCA27-STEP

### Composable Performance Modeling for Coupled Program Transformation and Kernel Scheduling on Multi-Engine NPUs

[![HPCA 2027](https://img.shields.io/badge/HPCA-2027-1f6feb.svg)](#citation)
[![arXiv](https://img.shields.io/badge/arXiv-2612.32631-b31b1b.svg)](https://arxiv.org/abs/2612.32631)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**This is the official code repository for STEP (HPCA 2027).**

Yufan Du, Chengyue Wang, Zifan He, and Jason Cong · University of California, Los Angeles

</div>

---

**STEP** is a compiler framework for multi-engine NPUs that searches **program
transformations and kernel schedules together**. On NPUs such as AWS Trainium and Google TPU, the
compiler, not the hardware, decides how DMA, a software-managed scratchpad, and the tensor,
vector and scalar engines overlap. The best schedule depends on the transformation (tiling,
loop order, hoisting, engine mapping), and the best transformation depends on how it can be
scheduled. STEP evaluates every candidate transformation by the schedule it actually
admits, using a **composable performance model** instead of compiling and profiling it, and
uses the **attributed bottleneck** of that schedule to decide the next transformation.
A **shared optimization core** supports **AWS Trainium 2** and **Google TPU** through compact
performance-and-constraints tables and thin code-generation backends: this repository takes
PyTorch input to **NKI** kernels on Trainium 2 and to **Pallas** kernels on TPU v6e with the
same search, scheduling and performance model.

> **Key idea.** Transformation rankings change with the schedule. On Trainium 2, legal
> schedules of a single transformation span 3.3x in latency. A compiler that scores
> transformations without scheduling them picks the wrong ones; a compiler that profiles every
> transformation and schedule pair is too slow. STEP schedules and models every candidate in
> milliseconds, so the search can be both schedule-aware and fast.

<p align="center">
  <img src="docs/assets/coupling.png" width="55%" alt="Transformation and scheduling coupling">
</p>
<p align="center"><em>
Coarser tiles improve locality but raise per-tile scratchpad residency and limit overlap; finer
tiles expose overlap but add movement and dispatch. STEP picks the transformation whose
schedule balances both under scratchpad capacity.
</em></p>

## Highlights

- 🚀 **Faster than vendor compilers.** STEP outperforms production compilers by **2.1x** on
  AWS Trainium 2 and **1.4x / 1.3x** on Google TPU v5e / v6e (geometric mean).
- 🏆 **Faster than academic optimizers.** On Trainium 2, STEP outperforms NKI-ported Ansor,
  TileFlow, Twill, Roller and Autocomp by **1.4x, 1.4x, 1.2x, 2.0x and 2.5x**.
- ⚡ **Fast, schedule-aware search.** The composable model evaluates a candidate
  **859x faster than profiling** (geometric mean, 485-1,642x), with no code generation,
  compilation or device execution in the loop.
- 🎯 **Bottleneck-guided.** Every modeled operation keeps its transformation provenance, so
  the limiting engine, DMA queue or buffer maps directly to the transformation to change.
- 🧩 **Coupling matters.** Selecting transformations before scheduling loses **1.3x** against
  STEP's joint search.
- 🌐 **End to end.** On full-model Qwen-8B serving on Trainium 2, STEP improves TTFT by up to
  **2.3x** and decode throughput by up to **1.8x** over the vendor deployment path.

<p align="center">
  <img src="docs/assets/performance.png" width="100%" alt="Normalized performance">
</p>
<p align="center"><em>
Normalized performance on AWS Trainium 2 and Google TPU v5e / v6e against academic optimizers,
production compilers and expert-written kernels.
</em></p>

## How it works

<p align="center">
  <img src="docs/assets/overview.png" width="80%" alt="STEP architecture">
</p>

STEP has a shared optimization core and thin hardware backends.

- **Program transformation.** A PyTorch function is traced into a graph and partitioned into
  fused stages. For each stage, STEP searches **loop order, memory-tile shape, load hoisting
  and engine mapping**.
- **Kernel scheduling.** Each transformation is lowered to a DAG of DMA and compute
  operations, and a **CP-SAT** model synthesizes a legal multi-engine schedule under
  dependency, engine and scratchpad constraints. Repeated tile pipelines are solved on a
  reduced window and composed, which keeps each solve small.
- **Composable performance model.** Latency, per-engine utilization, DMA serialization and
  live-buffer pressure are composed from a compact **performance-and-constraints table** of
  pre-characterized operation costs.
- **Bottleneck feedback.** The model attributes the schedule's bottleneck to operations and
  buffers, and feedback rules turn it into the next transformation update (re-tile, reorder,
  hoist, re-map).
- **Code generation.** The selected transformation and schedule are emitted as an **NKI**
  kernel (Trainium 2) or a **Pallas** kernel (TPU v6e) and checked against PyTorch.

Both targets run the same pipeline: tracing and graph rewrites, partitioning, the
transformation search, CP-SAT scheduling, the composable performance model and bottleneck
feedback. A target contributes only its performance-and-constraints table
(`step/schedule/hardware.py` for Trainium 2, `step/schedule/hardware_tpu.py` for TPU v6e) and
its code generator (`step/codegen/` for NKI, `step/codegen/pallas/` for Pallas), selected with
`--target`. On TPU the table maps the model's engines to the MXU, the VPU, the EUP and the
HBM-VMEM copies of the Pallas pipeline, and limits tiles to blocks that fit in VMEM; the Pallas
generator turns the loop order and memory tiles into the grid and block specifications of a
`pallas_call`.

<p align="center">
  <img src="docs/assets/feedback_demo.png" width="100%" alt="Bottleneck feedback on a Trainium 2 matmul">
</p>
<p align="center"><em>
Bottleneck feedback on a Trainium 2 matrix multiplication: each diagnosed bottleneck selects
a transformation, the kernel gets faster at every step (1884 to 919 us measured), and the
model tracks the measured latency throughout.
</em></p>

This repository contains the complete Trainium 2 flow, from PyTorch input to NKI kernel,
with the 10 evaluated workloads: RoPE, LayerNorm, MHA, GQA, QKV projection, Norm+QK
projection, QK-Norm, SwiGLU FFN, MatMul+ReLU and Mamba SSM, and the TPU v6e flow, from the
same PyTorch input to Pallas kernel, for the first nine of them. It also includes
`step/estimate`, which estimates a compiled kernel's latency from its NEFF with a
discrete-event model of the NeuronCore engines and DMA queues.

## Results of this repository

The Trainium experiments run with one command each on a `trn2.48xlarge`, the TPU experiment
with one command on a TPU v6e-1 (see [Getting started](#getting-started)); the committed
results and console logs are in [`results/`](results/).

**STEP vs NeuronXCC** ([`results/speedup.md`](results/speedup.md)). Every STEP kernel is
checked against PyTorch.

| Workload | NeuronXCC (us) | STEP (us) | Speedup |
|---|---:|---:|---:|
| RoPE | 3141.8 | 387.0 | 8.12x |
| LayerNorm | 559.0 | 60.0 | 9.32x |
| MHA | 7433.0 | 3740.0 | 1.99x |
| GQA | 7216.4 | 3269.0 | 2.21x |
| QKV Proj | 3984.0 | 1439.0 | 2.77x |
| Norm+QKProj | 3085.3 | 1331.0 | 2.32x |
| QKNorm | 3300.8 | 2069.0 | 1.60x |
| SwiGLU FFN | 10370.2 | 7697.0 | 1.35x |
| MatMul+ReLU | 3289.5 | 2580.0 | 1.28x |
| Mamba SSM | 88539.3 | 1292.0 | 68.53x |

**STEP vs XLA on TPU v6e** ([`results/speedup_tpu.md`](results/speedup_tpu.md)). The baseline
is the same computation written in JAX and compiled by XLA (`JAX_BASELINE` in each workload
file). Both run in bfloat16 and are timed as the median latency of 30 jitted calls; every
STEP kernel is checked against PyTorch.

| Workload | XLA (us) | STEP (us) | Speedup |
|---|---:|---:|---:|
| RoPE | 336.0 | 288.2 | 1.17x |
| LayerNorm | 165.2 | 163.7 | 1.01x |
| MHA | 626.2 | 307.5 | 2.04x |
| GQA | 595.0 | 376.2 | 1.58x |
| QKV Proj | 453.7 | 256.1 | 1.77x |
| Norm+QKProj | 366.2 | 317.2 | 1.15x |
| QKNorm | 376.4 | 357.0 | 1.05x |
| SwiGLU FFN | 1058.5 | 862.0 | 1.23x |
| MatMul+ReLU | 415.0 | 397.6 | 1.04x |

Geometric mean over the 9 workloads: **1.30x**.

**Latency estimation accuracy** ([`results/accuracy.md`](results/accuracy.md)). Kernels
emitted from random points of STEP's schedule space, compiled, measured on the device and
estimated from their NEFF: **Spearman 0.971** and median error **6.2%** over 95 kernels,
up to **0.989** within a workload (MatMul+ReLU).

## Getting started

### Install

A Trainium 2 instance (`trn2.*`) with the Neuron SDK: `neuronx-cc` 2.27,
`torch-neuronx` / `torch-xla` 2.9 and `aws-neuronx-tools`. In the Neuron PyTorch
environment:

```
pip install -r requirements.txt
```

Smoke check (CPU only, no device needed): `python step_compile.py --compile-only` compiles
all 10 workloads into `output/`.

For TPU, a TPU v6e VM with Python 3.12 and `jax[tpu]` 0.12.2 (jaxlib 0.12.2, libtpu 0.0.55),
plus PyTorch (the CPU build is enough; it is used for tracing and the reference) and the
packages in `requirements.txt`. `python step_compile.py --target tpu-v6e --compile-only` emits the Pallas
kernels without a device.

### Reproducing the results

```
scripts/run_speedup.sh      # STEP vs NeuronXCC, 10 workloads   -> results/speedup.{csv,md}
scripts/run_accuracy.sh     # estimated vs measured latency     -> results/accuracy.{csv,md}
scripts/run_speedup_tpu.sh  # STEP vs XLA on TPU v6e, 9 workloads -> results/speedup_tpu.{csv,md}
```

Set `NEURON_RT_VISIBLE_CORES` to choose the NeuronCore. The Trainium scripts stop with an
error if no Neuron device or SDK is found, the TPU script if JAX sees no TPU.

Results of a full run: [results/speedup.md](results/speedup.md),
[results/accuracy.md](results/accuracy.md), [results/speedup_tpu.md](results/speedup_tpu.md);
console logs in [results/logs/](results/logs/).

## Repository layout

```
step/ir/                     PyTorch tracing and graph IR
step/partitioner.py          operator fusion into stages
step/explore/                transformation search, CP-SAT scheduling (cp_bridge.py,
                             decoupled_scheduler.py), cost model (engine_cost.py),
                             bottleneck feedback (feedback.py)
step/schedule/hardware.py    Trainium 2 performance-and-constraints table
step/schedule/hardware_tpu.py
                             TPU v6e performance-and-constraints table
step/codegen/                NKI code generation
step/codegen/pallas/         Pallas code generation (emitter.py; attention.py for the
                             attention kernel body; ops.py operation table)
step/estimate/               latency estimation from the compiled kernel (NEFF)
step_compile.py              compile, run, check and time workloads
workloads/                   the 10 evaluated workloads
scripts/                     one-command experiments
results/                     results and console logs of a full run
```

## Environment

The committed results were produced with:

- Instance: trn2.48xlarge
- OS: Ubuntu 24.04.4 LTS
- Python: 3.12.3
- Neuron SDK: 2.32.0
- neuronx-cc: 2.27.5334.0
- NKI: 0.6.0
- torch-neuronx: 2.9.0.2.15.32035
- torch-xla: 2.9.0
- torch: 2.9.1
- ortools: 9.15.6755

The committed TPU results were produced with:

- Accelerator: TPU v6e-1 (one TPU v6 lite chip)
- OS: Ubuntu 22.04.5 LTS
- Python: 3.12.16
- jax / jaxlib: 0.12.2
- libtpu: 0.0.55
- torch: 2.16.0 (CPU)
- ortools: 9.15.6755

## License

Apache License 2.0. See [LICENSE](LICENSE).

## Citation

If you find STEP useful in your research, please cite our paper:

```bibtex
@inproceedings{du2027step,
  title     = {Composable Performance Modeling for Coupled Program Transformation and Kernel Scheduling on Multi-Engine {NPUs}},
  author    = {Du, Yufan and Wang, Chengyue and He, Zifan and Cong, Jason},
  booktitle = {Proceedings of the IEEE International Symposium on High-Performance Computer Architecture (HPCA)},
  year      = {2027},
  note      = {arXiv:2612.32631}
}
```
