#!/bin/bash
# Copy the working tree to the cluster (code only; data, checkpoints and local
# environments stay where they are). Usage: cluster/explorer/sync.sh [host] [dest]
set -euo pipefail
HOST=${1:-explorer-xfer}
DEST=${2:-perceptnet}
cd "$(dirname "$0")/../.."
rsync -az --delete \
    --exclude '.git/' --exclude '.venv/' --exclude '.venv-cluster/' --exclude '__pycache__/' \
    --exclude '.pytest_cache/' --exclude '*.egg-info/' --exclude '.DS_Store' \
    --exclude '/data/' --exclude '/outputs/' --exclude '/checkpoints/' --exclude '/mlruns/' \
    --exclude '/logs/' --exclude '.claude/' \
    ./ "$HOST:$DEST/"
echo "synced to $HOST:$DEST"
