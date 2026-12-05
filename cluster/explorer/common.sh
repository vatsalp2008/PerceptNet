# Sourced by the sbatch scripts: environment, paths, and a GPU banner.
set -euo pipefail
REPO=${REPO:-$HOME/perceptnet}
DATA_ROOT=${DATA_ROOT:-/scratch/$USER/kitti}
RUNS=${RUNS:-/scratch/$USER/perceptnet_runs}
cd "$REPO"
source "$REPO/.venv-cluster/bin/activate"
export PYTHONUNBUFFERED=1
# NumPy's OpenBLAS sizes its pool to the job's CPUs, and its spinning workers starve PyTorch's
# pool on the same cores (the ROS node's scans took 81 ms instead of 33 on an A5000, plan P1);
# the NumPy products here are small, so one thread is enough
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export MLFLOW_TRACKING_URI=${MLFLOW_TRACKING_URI:-file:$RUNS/mlruns}
mkdir -p "$RUNS" logs
echo "job $SLURM_JOB_ID on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
