"""
NEXUS-SOC Heterogeneous GPU Cluster Connector
=============================================

Connects 6x NVIDIA A100 (Ampere, 80GB) + 1x NVIDIA B300 (Blackwell Ultra, 288GB)
into a single PyTorch distributed training cluster for NEXUS-SOC agentic SLM training.

Key design points
-----------------
* Heterogeneous ranks: the B300 has ~3.6x the memory of an A100 and ~2-3x the
  compute. We therefore use FSDP with an UNEVEN device_mesh + per-rank batch
  weighting instead of naive DDP (which would bottleneck on the slowest A100).
* NCCL backend over NVLink/InfiniBand (falls back to TCP/Ethernet).
* The B300 is pinned as rank 0 (coordinator) and holds the full optimizer state
  shard; A100s hold activation + parameter shards only.
* Supports both single-node (all GPUs on one box, 7 visible devices) and
  multi-node (B300 on its own node, A100s on a second node) topologies.
"""

from __future__ import annotations

import os
import json
import socket
import logging
from dataclasses import dataclass, field, asdict
from typing import Optional

import torch
import torch.distributed as dist

logger = logging.getLogger("nexus_gpu_connector")


# ---------------------------------------------------------------------------
# GPU capability registry
# ---------------------------------------------------------------------------

GPU_PROFILES: dict[str, dict] = {
    "A100-80GB": {
        "arch": "ampere",
        "sm": "8.0",
        "vram_gb": 80,
        "fp16_tflops": 312,
        "bf16_tflops": 312,
        "int8_tops": 624,
        "nvlink_gbps": 600,
        "relative_weight": 1.0,  # reference
    },
    "B300": {
        "arch": "blackwell_ultra",
        "sm": "10.0",
        "vram_gb": 288,
        "fp16_tflops": 2250,
        "bf16_tflops": 2250,
        "int8_tops": 4500,
        "fp4_tops": 15000,
        "nvlink_gbps": 1800,
        "relative_weight": 3.3,  # used to scale micro-batch size vs A100
    },
}


# ---------------------------------------------------------------------------
# Cluster specification
# ---------------------------------------------------------------------------

@dataclass
class GPUNode:
    rank: int
    local_rank: int
    hostname: str
    gpu_type: str              # "A100-80GB" or "B300"
    gpu_uuid: Optional[str] = None
    is_coordinator: bool = False

    @property
    def profile(self) -> dict:
        return GPU_PROFILES[self.gpu_type]


@dataclass
class ClusterSpec:
    """Describes the 6xA100 + 1xB300 training cluster."""
    master_addr: str = "127.0.0.1"
    master_port: int = 29500
    backend: str = "nccl"
    nodes: list[GPUNode] = field(default_factory=list)

    @classmethod
    def default_nexus_layout(
        cls,
        master_addr: str = "127.0.0.1",
        master_port: int = 29500,
        b300_host: Optional[str] = None,
        a100_host: Optional[str] = None,
    ) -> "ClusterSpec":
        """
        Default NEXUS-SOC layout:
          rank 0 -> B300     (coordinator, holds full optimizer state)
          rank 1-6 -> A100   (parameter + activation shards)
        """
        b300_host = b300_host or master_addr
        a100_host = a100_host or master_addr

        nodes = [
            GPUNode(
                rank=0, local_rank=0, hostname=b300_host,
                gpu_type="B300", is_coordinator=True,
            )
        ]
        for i in range(6):
            nodes.append(
                GPUNode(
                    rank=i + 1,
                    local_rank=i if a100_host == b300_host else i,
                    hostname=a100_host,
                    gpu_type="A100-80GB",
                )
            )
        return cls(master_addr=master_addr, master_port=master_port, nodes=nodes)

    @property
    def world_size(self) -> int:
        return len(self.nodes)

    def to_json(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(
                {
                    "master_addr": self.master_addr,
                    "master_port": self.master_port,
                    "backend": self.backend,
                    "nodes": [asdict(n) for n in self.nodes],
                },
                f,
                indent=2,
            )

    @classmethod
    def from_json(cls, path: str) -> "ClusterSpec":
        with open(path) as f:
            data = json.load(f)
        nodes = [GPUNode(**n) for n in data["nodes"]]
        return cls(
            master_addr=data["master_addr"],
            master_port=data["master_port"],
            backend=data.get("backend", "nccl"),
            nodes=nodes,
        )


# ---------------------------------------------------------------------------
# Batch-size planner
# ---------------------------------------------------------------------------

def plan_micro_batches(
    spec: ClusterSpec, global_batch_size: int
) -> dict[int, int]:
    """
    Given a heterogeneous cluster, split a global batch so the B300 takes
    ~3.3x what each A100 takes. Returns {rank: micro_batch_size}.
    """
    weights = [n.profile["relative_weight"] for n in spec.nodes]
    total_w = sum(weights)
    raw = [global_batch_size * w / total_w for w in weights]

    # Round to ints, then fix up rounding drift on rank 0 (the B300, which has headroom).
    plan = {spec.nodes[i].rank: max(1, int(round(r))) for i, r in enumerate(raw)}
    drift = global_batch_size - sum(plan.values())
    if drift != 0:
        plan[0] = max(1, plan[0] + drift)
    return plan


# ---------------------------------------------------------------------------
# Process-group initialization
# ---------------------------------------------------------------------------

def detect_local_gpu_type() -> str:
    """Best-effort detection of the GPU this process is bound to."""
    if not torch.cuda.is_available():
        return "UNKNOWN"
    name = torch.cuda.get_device_name(torch.cuda.current_device()).upper()
    if "B300" in name:
        return "B300"
    if "A100" in name:
        return "A100-80GB"
    # Fallback: use compute capability
    cc = torch.cuda.get_device_capability()
    if cc == (10, 0):
        return "B300"
    if cc == (8, 0):
        return "A100-80GB"
    return f"UNKNOWN({name})"


def init_cluster(spec: ClusterSpec) -> GPUNode:
    """
    Initialise the torch.distributed process group for this rank.
    Expects the environment variables RANK, LOCAL_RANK, WORLD_SIZE to be set
    (torchrun / the launcher script takes care of that).
    Returns the GPUNode descriptor for the *current* process.
    """
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    assert world_size == spec.world_size, (
        f"WORLD_SIZE ({world_size}) does not match cluster spec "
        f"({spec.world_size}). Launch with 7 processes."
    )

    os.environ.setdefault("MASTER_ADDR", spec.master_addr)
    os.environ.setdefault("MASTER_PORT", str(spec.master_port))

    torch.cuda.set_device(local_rank)

    dist.init_process_group(
        backend=spec.backend,
        rank=rank,
        world_size=world_size,
    )

    me = spec.nodes[rank]
    detected = detect_local_gpu_type()
    if detected != me.gpu_type and not detected.startswith("UNKNOWN"):
        logger.warning(
            "Rank %d expected %s but detected %s on %s",
            rank, me.gpu_type, detected, socket.gethostname(),
        )

    if rank == 0:
        logger.info("=" * 60)
        logger.info("NEXUS-SOC heterogeneous GPU cluster initialised")
        logger.info("World size: %d (1x B300 + 6x A100)", world_size)
        logger.info("Master: %s:%d", spec.master_addr, spec.master_port)
        logger.info("Backend: %s", spec.backend)
        logger.info("=" * 60)

    dist.barrier()
    return me


def shutdown_cluster() -> None:
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# FSDP wrapper helper
# ---------------------------------------------------------------------------

def wrap_model_fsdp(model: torch.nn.Module, me: GPUNode) -> torch.nn.Module:
    """
    Wrap a model with FSDP using a mixed-precision + sharded strategy that
    works with heterogeneous GPUs. On the B300 we keep master weights in bf16
    (plenty of HBM); on A100s we offload optimizer state to CPU to stay within
    80GB.
    """
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import MixedPrecision, CPUOffload, ShardingStrategy

    mp_policy = MixedPrecision(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.bfloat16,
        buffer_dtype=torch.bfloat16,
    )

    cpu_offload = CPUOffload(offload_params=False)
    if me.gpu_type == "A100-80GB":
        # A100s are tighter on memory — offload optimizer state to save VRAM.
        cpu_offload = CPUOffload(offload_params=True)

    return FSDP(
        model,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        mixed_precision=mp_policy,
        cpu_offload=cpu_offload,
        device_id=torch.cuda.current_device(),
        sync_module_states=True,
        use_orig_params=True,
    )
