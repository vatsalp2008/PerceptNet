#!/bin/bash
# A release's weights, installed from its assets the way users install them, reproduce the
# published val AP (results/eval/val.json) and the recorded fixture outputs (ADR-011).
#   RELEASE_DIR=/path/to/assets sbatch -A <account> cluster/explorer/release_check.sbatch
# Without RELEASE_DIR the assets are downloaded from the GitHub release. Scoring val here is an
# equality check (it selects nothing), logged like every val use (ADR-009).
#SBATCH --job-name=pn_release_check
#SBATCH --partition=sharing
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:58:00
#SBATCH --output=logs/%x_%j.out
source cluster/explorer/common.sh
set -euo pipefail
# the published numbers were computed without TF32 (V100s): keep Ampere GPUs from using it
export NVIDIA_TF32_OVERRIDE=0
RELEASE=$(python -c 'import json; print(json.load(open("perceptnet/weights_manifest.json"))["release"])')
python scripts/download_weights.py ${RELEASE_DIR:+--base-url "file://$RELEASE_DIR"}
python scripts/download_weights.py --check
python -m pytest -m release -q -p no:cacheprovider tests/test_release.py
python scripts/evaluate.py --data-root "$DATA_ROOT" --modalities lidar_only fusion \
    --lidar-checkpoint checkpoints/pointpillars/pointpillars.pth --fusion-checkpoint checkpoints/fusion/fusion_head.pth \
    --final --reason "release check: the $RELEASE assets reproduce results/eval/val.json" \
    --out "outputs/eval/release_check_$RELEASE.json"
python - "$RELEASE" <<'PY'
import json, sys
release = sys.argv[1]
published = json.load(open("results/eval/val.json"))["results"]
got = json.load(open(f"outputs/eval/release_check_{release}.json"))["results"]
worst = 0.0
for modality in ("lidar_only", "fusion"):
    for metric in ("3d", "bev"):
        for cls, levels in published[modality][metric].items():
            for level in ("easy", "moderate", "hard"):
                a, b = published[modality][metric][cls][level]["R40"], got[modality][metric][cls][level]["R40"]
                worst = max(worst, abs(a - b))
                if level == "moderate" and metric == "3d":
                    print(f"{modality:10s} {cls:10s} published {a:6.2f}  release assets {b:6.2f}  diff {b - a:+.3f}")
print(f"largest difference over modalities, metrics, classes and difficulties: {worst:.3f} AP")
sys.exit(0 if worst <= 0.01 else 1)
PY
echo "release $RELEASE reproduces its published results"
