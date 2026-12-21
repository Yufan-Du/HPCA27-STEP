"""
Schedule types for STEP.

DimSchedule, OperandPlacement, Schedule — universal data structures
for describing loop nests and operand placement.
"""

import math
from dataclasses import dataclass, field
from typing import List, Dict, Set, Optional, Tuple
from ..analysis.dimensions import DimRole, DimInfo


@dataclass
class DimSchedule:
    """One dimension in a loop nest.

    tile_size is the MEMORY tile size — the loop iteration granularity that
    determines how much data is loaded/stored per outer loop iteration.
    This is NOT the compute tile size (which is fixed by HW: 128x128x512 for
    TensorE matmul). NKI APIs handle compute-level tiling themselves.
    Examples: matmul M_tile=512 means load 512 rows per iteration, compute
    in ceil(512/128)=4 compute tiles. Attention K_CHUNK=2048 means load 2048
    columns per K iteration.
    """
    name: str
    size: int
    tile_size: int           # MEMORY tile size (loop granularity, not compute tile)
    nest_level: int          # 0 = outermost
    iteration: str           # 'affine' | 'sequential'
    role: DimRole
    # Indirect access metadata (propagated from DimInfo)
    access: str = 'direct'
    schedule_input: Optional[str] = None
    count_input: Optional[str] = None

    @property
    def num_iterations(self) -> int:
        return math.ceil(self.size / self.tile_size)

    @property
    def is_indirect(self) -> bool:
        return self.access in ('indirect', 'data_dependent')


@dataclass
class OperandPlacement:
    """Where an operand is loaded in the loop nest."""
    producer_id: int
    consumer_id: int
    dims: Set[str]           # Dimensions this operand depends on
    block_bytes: int         # Bytes per tile block
    hoist_level: int         # Loop level where it's loaded
    is_fused: bool = False   # True if intermediate stays in SBUF
    axis_map: Dict[str, int] = field(default_factory=dict)  # dim_name → tensor_axis_index

    def reloads(self, dim_order: List[DimSchedule]) -> int:
        """How many times this operand is loaded from HBM."""
        if self.is_fused:
            return 0
        count = 1
        for ds in dim_order:
            if ds.nest_level < self.hoist_level:
                count *= ds.num_iterations
        return count


@dataclass
class StructuralConfig:
    """Structural configuration for overlapping-aware code generation.

    Defines where HBM barriers (phase splits) are inserted in the stage
    sequence. Each barrier forces all tiles in the current phase to complete
    before the next phase begins, creating separate loop nests with HBM
    intermediates between them.

    Examples for a 5-stage sequence (DMA_load → matmul1 → rmsnorm → matmul2 → DMA_store):
      - barrier_positions=[]         → fully fused, single loop (max overlap)
      - barrier_positions=[2]        → split after rmsnorm (two phases)
      - barrier_positions=[1,3]      → split after matmul1 and matmul2 (three phases)
      - barrier_positions=[1,2,3]    → split at every stage (minimal overlap)
    """
    barrier_positions: List[int] = field(default_factory=list)  # Stage indices after which to insert HBM barriers
    num_stages: int = 0  # Total number of stages in the sequence
    stage_node_map: Dict[int, Optional[int]] = field(default_factory=dict)  # stage_id → node_id (None for DMA stages)
    phase_depths: Optional[List[int]] = None    # Per-phase target depth
    phase_ii_us: Optional[List[float]] = None   # Per-phase initiation interval

    @property
    def num_phases(self) -> int:
        """Number of execution phases (= num_barriers + 1)."""
        return len(self.barrier_positions) + 1

    @property
    def is_fully_fused(self) -> bool:
        return len(self.barrier_positions) == 0

    @property
    def is_fully_sequential(self) -> bool:
        return self.num_stages > 0 and len(self.barrier_positions) == self.num_stages - 1

    def phase_stages(self) -> List[Tuple[int, int]]:
        """Return (start, end) stage indices for each phase."""
        boundaries = [0] + [b + 1 for b in sorted(self.barrier_positions)] + [self.num_stages]
        return [(boundaries[i], boundaries[i+1]) for i in range(len(boundaries) - 1)]


@dataclass
class Schedule:
    """Complete execution schedule for a fusion group."""
    dim_order: List[DimSchedule] = field(default_factory=list)
    placements: List[OperandPlacement] = field(default_factory=list)
    loop_order_name: str = "NKM"
    # Overlapping-aware fields (None = no overlap exploration)
    overlap_depth: Optional[int] = None  # Effective overlapping depth (derived, not input)
    structural_config: Optional[StructuralConfig] = None  # Phase split configuration
    memory_tile_m: Optional[int] = None         # Explorer's memory tile M
    memory_tile_n: Optional[int] = None         # Explorer's memory tile N
    # Overlap targets and predictions
    target_depth: Optional[int] = None          # Target pipeline depth d
    target_ii_us: Optional[float] = None        # Target initiation interval
    stage_engine_mapping: Optional[Dict[int, str]] = None  # Per-stage engine override (stage_id → engine name)
    predicted_makespan_us: Optional[float] = None  # Simulator-predicted makespan
    effective_depth: Optional[int] = None       # Actual achieved pipeline depth
    # Lowering parameters of the target's code generator chosen with the tiles
    # (hardware.tile_variants), e.g. the key sub-block of an attention kernel body
    lowering: Dict[str, int] = field(default_factory=dict)

    def total_dma(self) -> int:
        """Total DMA traffic in bytes."""
        return sum(p.reloads(self.dim_order) * p.block_bytes
                  for p in self.placements if not p.is_fused)

    def total_sbuf(self) -> int:
        """Total SBUF usage in bytes (operands below their hoist level)."""
        total = 0
        for p in self.placements:
            if p.is_fused:
                total += p.block_bytes
                continue
            blocks_below = 1
            for ds in self.dim_order:
                if ds.name in p.dims and ds.nest_level > p.hoist_level:
                    blocks_below *= ds.num_iterations
            total += blocks_below * p.block_bytes
        return total

    def placements_at_level(self, level: int) -> List[OperandPlacement]:
        return [p for p in self.placements if p.hoist_level == level and not p.is_fused]
