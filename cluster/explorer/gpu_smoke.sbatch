#!/bin/bash
# GPU sanity check before spending real GPU hours (no KITTI needed):
#   1. the CUDA training path overfits the fixture and scores ~100 AP,
#   2. step time on the FULL KITTI grid (fp32 and AMP), the number that sets epoch length.
# Submit: sbatch -A <account> cluster/explorer/gpu_smoke.sbatch
#SBATCH --job-name=pn_smoke
#SBATCH --partition=courses-gpu   # course GPUs only: the general gpu partition is left to other projects
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x_%j.out
source cluster/explorer/common.sh
python scripts/train_lidar.py --fixture --overfit 2 --epochs 100 --eval-every 0 --workers 0 --device cuda \
    --checkpoint-dir "$RUNS/smoke_overfit"
python -c "import json; r=json.load(open('$RUNS/smoke_overfit/last_eval.json')); print('OVERFIT mAP3d', r['mAP3d_mod_R40'])"
for amp in "" "--amp"; do
  echo "=== full-grid timing ${amp:-fp32}"
  python scripts/train_lidar.py --fixture --pc-range 0 -40 -3 70.4 40 1 --epochs 1 --max-steps 1 --eval-every 0 \
      --workers 0 --device cuda --batch-size 2 $amp --checkpoint-dir "$RUNS/smoke_timing" >/dev/null
  python - <<PY
import time, torch, yaml
from perceptnet.models.lidar_branch import PointPillars
from perceptnet.training import build_pointpillars_config
cfg = build_pointpillars_config(yaml.safe_load(open("configs/kitti_pointpillars.yaml"))["model"])
m = PointPillars(cfg).cuda().train()
opt = torch.optim.AdamW(m.parameters(), 1e-3)
amp = "${amp}" == "--amp"
scaler = torch.amp.GradScaler("cuda", enabled=amp)
clouds = [(torch.rand(20000, 4) * torch.tensor([70.0, 80.0, 4.0, 1.0]) - torch.tensor([0, 40, 3, 0])) for _ in range(4)]
for i in range(25):
    if i == 5: torch.cuda.synchronize(); t = time.time()
    with torch.autocast("cuda", enabled=amp):
        out = m([c.cuda() for c in clouds]); loss = sum(v.float().mean() for k, v in out.items() if k != "bev_features")
    opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
torch.cuda.synchronize()
dt = (time.time() - t) / 20
print(f"batch 4 full grid: {dt:.3f} s/step -> {dt * 928 / 60:.1f} min/epoch (3712 frames), "
      f"{dt * 928 * 80 / 3600:.1f} h for 80 epochs; peak mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
PY
done
