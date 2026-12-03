#!/bin/bash
# Download + unpack KITTI archives into $DATA_ROOT (run on the transfer node).
#
# KITTI requires accepting its license with your own account at cvlibs.net; the
# download links shown after login share one prefix, passed as KITTI_BASE_URL.
# wget -c resumes interrupted downloads; rerunning skips archives already unpacked.
#
#   3D object benchmark (default):
#     KITTI_BASE_URL=... DATA_ROOT=/scratch/$USER/kitti bash download_kitti.sh
#   tracking benchmark:
#     KITTI_BASE_URL=... DATA_ROOT=/scratch/$USER/kitti_tracking SET=tracking bash download_kitti.sh
#   detached:  nohup setsid bash download_kitti.sh > ~/perceptnet/logs/download_kitti.log 2>&1 < /dev/null &
set -euo pipefail
: "${KITTI_BASE_URL:?set KITTI_BASE_URL to the download-link prefix from cvlibs.net}"
SET=${SET:-object}
if [ "$SET" = tracking ]; then
  DATA_ROOT=${DATA_ROOT:-/scratch/$USER/kitti_tracking}
  FILES=${FILES:-"data_tracking_calib.zip data_tracking_label_2.zip data_tracking_oxts.zip data_tracking_image_2.zip data_tracking_velodyne.zip"}
else
  DATA_ROOT=${DATA_ROOT:-/scratch/$USER/kitti}
  FILES=${FILES:-"data_object_calib.zip data_object_label_2.zip data_object_image_2.zip data_object_velodyne.zip"}
fi
mkdir -p "$DATA_ROOT" && cd "$DATA_ROOT"
for f in $FILES; do
  [ -f "$f.done" ] && { echo "$f already unpacked"; continue; }
  wget -c -nv --tries=20 --timeout=60 "$KITTI_BASE_URL/$f"
  unzip -q -o "$f" && rm -f "$f" && touch "$f.done"
done
for d in training/*; do
  printf "%-22s %s entries\n" "$d" "$(ls "$d" | wc -l)"
done
