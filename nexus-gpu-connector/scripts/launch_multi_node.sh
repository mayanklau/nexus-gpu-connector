#!/usr/bin/env bash
# Multi-node launcher: B300 on node 0, 6x A100 on node 1.
#
# Fill in B300_IP below (or pass MASTER_ADDR=... as an env var) and run this
# script on BOTH machines. The script auto-detects which node it is by
# checking whether the local machine has a B300.

set -euo pipefail

MASTER_ADDR="${MASTER_ADDR:-REPLACE_WITH_B300_IP}"
MASTER_PORT="${MASTER_PORT:-29500}"
SCRIPT="${1:-examples/train_slm.py}"
shift || true

export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-0}"         # use IB if available
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eth0}" # change if your NIC differs

# Auto-detect: does this box have a B300?
if nvidia-smi --query-gpu=name --format=csv,noheader | grep -qi "B300"; then
    echo "[launcher] This node has a B300 — running as node_rank=0 (1 GPU)"
    torchrun \
        --nnodes=2 \
        --nproc_per_node=1 \
        --node_rank=0 \
        --master_addr="$MASTER_ADDR" \
        --master_port="$MASTER_PORT" \
        "$SCRIPT" "$@"
else
    echo "[launcher] This node has A100s — running as node_rank=1 (6 GPUs)"
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5}"
    torchrun \
        --nnodes=2 \
        --nproc_per_node=6 \
        --node_rank=1 \
        --master_addr="$MASTER_ADDR" \
        --master_port="$MASTER_PORT" \
        "$SCRIPT" "$@"
fi
