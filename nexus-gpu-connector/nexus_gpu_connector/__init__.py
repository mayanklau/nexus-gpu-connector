"""NEXUS-SOC heterogeneous GPU cluster connector (6x A100 + 1x B300)."""
from .cluster import (
    GPU_PROFILES,
    GPUNode,
    ClusterSpec,
    plan_micro_batches,
    init_cluster,
    shutdown_cluster,
    wrap_model_fsdp,
    detect_local_gpu_type,
)

__version__ = "0.1.0"
__all__ = [
    "GPU_PROFILES",
    "GPUNode",
    "ClusterSpec",
    "plan_micro_batches",
    "init_cluster",
    "shutdown_cluster",
    "wrap_model_fsdp",
    "detect_local_gpu_type",
]
