"""Schedule search for STEP.

For every fusion group produced by the partitioner (P1), the explorer searches loop
permutations (P2), operand load/store placements (P3) and memory tile sizes (T) with a
feedback-directed beam search whose candidates are scored by the CP-SAT kernel-scheduling
model (``cp_bridge``, ``decoupled_scheduler``); the overlap exploration (O) then chooses
pipeline barriers and engine assignments per group under a kernel-wide SBUF budget
(``engine_cost``, ``tile_scheduler``).
"""
