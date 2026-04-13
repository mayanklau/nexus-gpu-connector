"""
Minimal end-to-end training example for a NEXUS-SOC SLM on the
6x A100 + 1x B300 heterogeneous cluster.

Launch (single node, all 7 GPUs on one box):
    torchrun --nproc_per_node=7 examples/train_slm.py

Launch (two nodes: B300 on node A, A100s on node B):
    # On B300 node:
    torchrun --nnodes=2 --nproc_per_node=1 --node_rank=0 \
             --master_addr=<b300_ip> --master_port=29500 examples/train_slm.py
    # On A100 node:
    torchrun --nnodes=2 --nproc_per_node=6 --node_rank=1 \
             --master_addr=<b300_ip> --master_port=29500 examples/train_slm.py
"""
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from nexus_gpu_connector import (
    ClusterSpec,
    init_cluster,
    shutdown_cluster,
    wrap_model_fsdp,
    plan_micro_batches,
)


def build_toy_slm(hidden: int = 1024, layers: int = 12, vocab: int = 32000) -> nn.Module:
    """Stand-in for a NEXUS-SOC SLM — replace with your real model."""
    return nn.Sequential(
        nn.Embedding(vocab, hidden),
        *[nn.TransformerEncoderLayer(hidden, 16, batch_first=True) for _ in range(layers)],
        nn.Linear(hidden, vocab),
    )


def main() -> None:
    spec = ClusterSpec.default_nexus_layout(
        master_addr=os.environ.get("MASTER_ADDR", "127.0.0.1"),
        master_port=int(os.environ.get("MASTER_PORT", 29500)),
    )
    me = init_cluster(spec)

    # Per-rank micro-batch (B300 gets ~3.3x an A100)
    GLOBAL_BATCH = 128
    batch_plan = plan_micro_batches(spec, GLOBAL_BATCH)
    my_batch = batch_plan[me.rank]
    if me.rank == 0:
        print(f"[plan] batch distribution: {batch_plan}")

    # Fake data — replace with your SOC telemetry tokeniser output
    x = torch.randint(0, 32000, (my_batch * 50, 128))
    y = torch.randint(0, 32000, (my_batch * 50, 128))
    loader = DataLoader(TensorDataset(x, y), batch_size=my_batch, shuffle=True)

    model = build_toy_slm().cuda()
    model = wrap_model_fsdp(model, me)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    for step, (xb, yb) in enumerate(loader):
        xb, yb = xb.cuda(non_blocking=True), yb.cuda(non_blocking=True)
        logits = model(xb)
        loss = loss_fn(logits.reshape(-1, 32000), yb.reshape(-1))
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

        if me.rank == 0 and step % 10 == 0:
            print(f"step {step:>4}  loss={loss.item():.4f}")

    shutdown_cluster()


if __name__ == "__main__":
    main()
