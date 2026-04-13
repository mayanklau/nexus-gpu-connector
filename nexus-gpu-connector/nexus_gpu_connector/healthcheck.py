"""
Health check: verify every rank can talk to every other rank and report
per-GPU memory / compute.
Run with:  torchrun --nproc_per_node=7 -m nexus_gpu_connector.healthcheck
"""
from __future__ import annotations

import os
import socket
import torch
import torch.distributed as dist

from .cluster import ClusterSpec, init_cluster, shutdown_cluster, detect_local_gpu_type


def main() -> None:
    spec = ClusterSpec.default_nexus_layout(
        master_addr=os.environ.get("MASTER_ADDR", "127.0.0.1"),
        master_port=int(os.environ.get("MASTER_PORT", 29500)),
    )
    me = init_cluster(spec)

    gpu = detect_local_gpu_type()
    free, total = torch.cuda.mem_get_info()
    info = {
        "rank": me.rank,
        "host": socket.gethostname(),
        "gpu_expected": me.gpu_type,
        "gpu_detected": gpu,
        "vram_free_gb": round(free / 1024**3, 1),
        "vram_total_gb": round(total / 1024**3, 1),
    }

    # All-gather basic info
    gathered = [None] * spec.world_size
    dist.all_gather_object(gathered, info)

    # Quick NCCL bandwidth probe (1 GB allreduce)
    x = torch.ones(1024 * 1024 * 256, dtype=torch.float32, device="cuda")
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True); end = torch.cuda.Event(enable_timing=True)
    start.record()
    dist.all_reduce(x)
    end.record()
    torch.cuda.synchronize()
    ms = start.elapsed_time(end)
    gb_per_s = (x.numel() * 4 / 1024**3) / (ms / 1000)

    if me.rank == 0:
        print("\n=== NEXUS-SOC cluster health ===")
        for row in gathered:
            print(f"  rank {row['rank']:>1} | {row['host']:<20} | "
                  f"{row['gpu_detected']:<12} | "
                  f"{row['vram_free_gb']:>5} / {row['vram_total_gb']:>5} GB free")
        print(f"\nAllreduce bandwidth (1 GB, float32): {gb_per_s:.1f} GB/s")
        print("================================\n")

    shutdown_cluster()


if __name__ == "__main__":
    main()
