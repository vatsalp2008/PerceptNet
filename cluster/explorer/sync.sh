#!/bin/bash
# Copy the working tree to the cluster (code only; data, checkpoints and local
# environments stay where they are). Usage: cluster/explorer/sync.sh [host] [dest]
set -euo pipefail
HOST=${1:-explorer-xfer}
DEST=${2:-perceptnet}
cd "$(dirname "$0")/../.."
# paths listed in this clone's own .git/info/exclude are local-only: they stay on the laptop
LOCAL_ONLY=()
[ -f .git/info/exclude ] && LOCAL_ONLY=(--exclude-from .git/info/exclude)
rsync -az --delete \
    --exclude '.git/' --exclude '.venv/' --exclude '.venv-cluster/' --exclude '__pycache__/' \
    --exclude '.pytest_cache/' --exclude '*.egg-info/' --exclude '.DS_Store' \
    --exclude '/data/' --exclude '/outputs/' --exclude '/checkpoints/' --exclude '/mlruns/' \
    --exclude '/logs/' --exclude '.claude/' ${LOCAL_ONLY[@]+"${LOCAL_ONLY[@]}"} \
    ./ "$HOST:$DEST/"
echo "synced to $HOST:$DEST"
