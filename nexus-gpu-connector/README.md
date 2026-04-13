# NEXUS-SOC GPU Connector — 6× A100 + 1× B300

A small Python package that stitches **six NVIDIA A100 80GB GPUs** and **one NVIDIA B300 (Blackwell Ultra, 288 GB)** into a single PyTorch training cluster for NEXUS-SOC SLM training.

The B300 is ~3.3× larger and ~3× faster than an A100, so treating them as identical (plain DDP) wastes the B300. This connector does three things for you:

1. **Pins the B300 as rank 0** (coordinator) and the 6 A100s as ranks 1–6.
2. **Splits each global batch unevenly** — B300 takes a bigger slice so no GPU sits idle.
3. **Wraps your model with FSDP** using a memory policy that fits each GPU: the A100s offload optimizer state to CPU, the B300 keeps everything on-device.

---

## Install (one-time, on each machine)

```bash
# From the unzipped folder:
pip install -e .

# PyTorch must be a CUDA 12.8+ build so it knows about Blackwell (sm_100):
pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/cu128
```

## Step 1 — Health check (always run this first)

Confirms all 7 GPUs see each other, reports free VRAM, and measures NCCL bandwidth.

**Single machine with all 7 GPUs in one box:**
```bash
bash scripts/launch_single_node.sh -m nexus_gpu_connector.healthcheck
```

**Two machines (B300 on one, A100s on the other):**
```bash
# Edit scripts/launch_multi_node.sh and set MASTER_ADDR=<B300 box IP>
# Then run this SAME command on BOTH machines:
bash scripts/launch_multi_node.sh -m nexus_gpu_connector.healthcheck
```

You should see a table listing all 7 GPUs and a bandwidth line like `Allreduce bandwidth (1 GB, float32): 420.3 GB/s`.

## Step 2 — Run the example training job

```bash
# Single node:
bash scripts/launch_single_node.sh examples/train_slm.py

# Two nodes (run on both):
bash scripts/launch_multi_node.sh examples/train_slm.py
```

Rank 0 prints the batch split so you can confirm the B300 is getting a bigger share, e.g.:
```
[plan] batch distribution: {0: 46, 1: 14, 2: 14, 3: 14, 4: 14, 5: 13, 6: 13}
```

## Step 3 — Plug in your real NEXUS-SOC model

Open `examples/train_slm.py` and replace `build_toy_slm()` with your actual SLM (CRVM-SLM, triage SLM, etc.). The three lines that matter are:

```python
from nexus_gpu_connector import ClusterSpec, init_cluster, wrap_model_fsdp, plan_micro_batches

spec = ClusterSpec.default_nexus_layout()
me = init_cluster(spec)               # sets up the process group
model = wrap_model_fsdp(model, me)    # heterogeneous-aware FSDP
```

Everything else (data loader, optimizer, loss) is your normal PyTorch code.

---

## What each file does

| File | Purpose |
|---|---|
| `nexus_gpu_connector/cluster.py` | Core connector: cluster spec, batch planner, init, FSDP wrapper. |
| `nexus_gpu_connector/healthcheck.py` | Verifies all 7 GPUs can talk + measures NCCL bandwidth. |
| `examples/train_slm.py` | Minimal end-to-end training loop to copy from. |
| `scripts/launch_single_node.sh` | `torchrun` wrapper for one machine with 7 GPUs. |
| `scripts/launch_multi_node.sh` | `torchrun` wrapper for B300-box + A100-box topology. Auto-detects which box it's on. |
| `configs/cluster_default.json` | Default rank layout — edit if your topology differs. |

## Troubleshooting

- **`NCCL error: unhandled system error`** → usually a firewall blocking port 29500. Open it between the two boxes.
- **B300 detected as `UNKNOWN`** → your PyTorch build predates sm_100. Reinstall with the CUDA 12.8 nightly (see Install).
- **B300 not at GPU index 0** → on the B300 box, prefix with `CUDA_VISIBLE_DEVICES=<b300_index>,<other_indices>`.
- **OOM on an A100** → lower `GLOBAL_BATCH` in `train_slm.py`; the planner will shrink every rank's share proportionally.
