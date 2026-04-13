#!/usr/bin/env bash
# Single-node launcher: all 7 GPUs (1x B300 + 6x A100) visible on one machine.
# Rank 0 must map to the B300; set CUDA_VISIBLE_DEVICES accordingly.
#
# Example: on a machine where nvidia-smi lists the B300 as GPU index 0 and
# the A100s as indices 1..6, you can just run:
#     bash scripts/launch_single_node.sh
#
# If the B300 is at a different index (say index 3), remap it to rank 0:
#     CUDA_VISIBLE_DEVICES=3,0,1,2,4,5,6 bash scripts/launch_single_node.sh

set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29500}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
# B300 + A100 mixed topology: prefer NVLink, fall back to PCIe/IB
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-NVL}"

SCRIPT="${1:-examples/train_slm.py}"
shift || true

torchrun \
    --standalone \
    --nnodes=1 \
    --nproc_per_node=7 \
    "$SCRIPT" "$@"
