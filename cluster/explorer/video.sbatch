#!/bin/bash
# Demo video: a KITTI tracking drive with the tracks track.sbatch wrote, rendered by
# scripts/render_tracks_video.py (camera view + bird's-eye view) into an MP4 of the whole drive
# and an animated WebP clip for the README. CPU only; ffmpeg (with libwebp) comes from the
# cluster's FFmpeg module.
#   sbatch -A <account> cluster/explorer/video.sbatch
# Env: SEQ (default 0015), TRACKS (tracking run: fusion, lidar, ...; default fusion),
#      TRACK_ROOT (default /scratch/$USER/kitti_tracking), CLIP_FRAMES ("START COUNT", default "0 100").
#SBATCH --job-name=pn_video
#SBATCH --partition=courses
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
source cluster/explorer/common.sh
set +u                                             # the module scripts read unset variables
source /etc/profile.d/modules.sh && module load FFmpeg/7.1.1
set -u
SEQ=${SEQ:-0015}
TRACKS=${TRACKS:-fusion}
OUT=outputs/videos
mkdir -p "$OUT"
python scripts/render_tracks_video.py --root "${TRACK_ROOT:-/scratch/$USER/kitti_tracking}" --seq "$SEQ" \
    --results "$RUNS/tracking/$TRACKS/data" --summary "outputs/tracking/$TRACKS.json" \
    --frames-dir "$RUNS/videos/${TRACKS}_$SEQ" --out "$OUT/tracks_${TRACKS}_$SEQ.mp4" \
    --webp "$OUT/tracks_${TRACKS}_$SEQ.webp" --gif-frames ${CLIP_FRAMES:-0 100} --gif-width 1280
ls -la "$OUT"
