#!/bin/bash
# Score KITTI-format val predictions with KITTI's official C++ object devkit, as an
# independent check of perceptnet/evaluation/kitti_eval.py (results/eval/KITTI_DEVKIT_CROSSCHECK.md).
#
#   bash cluster/explorer/kitti_devkit.sh lidar_only=$RUNS/kitti_results/lidar_only fusion=$RUNS/kitti_results/fusion
#
# Each directory holds <frame_id>.txt for the val split (scripts/evaluate.py --save-dir).
# The devkit (devkit_object.zip, KITTI's own download) and Boost headers are fetched into
# $DEVKIT_HOME on first use: run once on explorer-xfer, where downloads are fast, then on a
# compute node (srun -p courses ...). evaluate_object.cpp is compiled unmodified except for
# its image count (7518 test frames -> the val split's 3769); val frames are renumbered
# 000000.. in split order for labels and predictions alike. The devkit writes precision at
# 41 recall points; AP R40 is the mean of points 1..40 (the leaderboard's definition) and R11
# the mean of points 0, 4, .., 40. It works on copies in $DEVKIT_HOME/run, because it deletes
# results/<name> when an evaluation fails.
set -euo pipefail
DEVKIT_HOME=${DEVKIT_HOME:-/scratch/$USER/kitti_devkit}
DATA_ROOT=${DATA_ROOT:-/scratch/$USER/kitti}
DEVKIT_URL=${DEVKIT_URL:-https://s3.eu-central-1.amazonaws.com/avg-kitti/devkit_object.zip}
BOOST_URL=${BOOST_URL:-https://archives.boost.io/release/1.84.0/source/boost_1_84_0.tar.bz2}
SPLIT=$(cd "$(dirname "$0")/../.." && pwd)/perceptnet/data/splits/val.txt
mkdir -p "$DEVKIT_HOME" && cd "$DEVKIT_HOME"
if [ ! -f devkit/cpp/evaluate_object.cpp ]; then
  curl -sSL --max-time 300 -o devkit_object.zip "$DEVKIT_URL" && unzip -q -o devkit_object.zip -d devkit
fi
if [ ! -f boost_1_84_0/boost/geometry.hpp ]; then   # headers only: the devkit uses uBLAS and Boost.Geometry
  curl -sSL --max-time 1800 -o boost.tar.bz2 "$BOOST_URL" && tar -xjf boost.tar.bz2 boost_1_84_0/boost && rm boost.tar.bz2
fi
[ $# -gt 0 ] || { echo "devkit ready in $DEVKIT_HOME; pass NAME=DIR pairs to evaluate"; exit 0; }

W=$DEVKIT_HOME/run
mkdir -p "$W/data/object/label_2" "$W/results"
cd "$W"
N=$(wc -w < "$SPLIT")
if [ ! -x evaluate_object ] || [ "$(cat n_images 2>/dev/null)" != "$N" ]; then
  sed "s/^const int32_t N_TESTIMAGES = 7518;/const int32_t N_TESTIMAGES = $N;/" \
      "$DEVKIT_HOME/devkit/cpp/evaluate_object.cpp" > evaluate_object_val.cpp
  [ "$(diff "$DEVKIT_HOME/devkit/cpp/evaluate_object.cpp" evaluate_object_val.cpp | grep -c '^[<>]')" -eq 2 ] \
      || { echo "unexpected devkit source: the image-count patch did not apply" >&2; exit 1; }
  cp "$DEVKIT_HOME/devkit/cpp/mail.h" .
  g++ -O3 -DNDEBUG -w -I "$DEVKIT_HOME/boost_1_84_0" -o evaluate_object evaluate_object_val.cpp
  echo "$N" > n_images
fi
i=0
for id in $(cat "$SPLIT"); do
  cp "$DATA_ROOT/training/label_2/$id.txt" "data/object/label_2/$(printf %06d $i).txt"
  i=$((i + 1))
done
for spec in "$@"; do
  name=${spec%%=*}; src=${spec#*=}
  rm -rf "results/$name"; mkdir -p "results/$name/data"
  i=0
  for id in $(cat "$SPLIT"); do
    cp "$src/$id.txt" "results/$name/data/$(printf %06d $i).txt"
    i=$((i + 1))
  done
  ./evaluate_object "$name" > "results/${name}_devkit.log" 2>&1 || true
  [ -d "results/$name/plot" ] || { echo "$name: devkit failed, see results/${name}_devkit.log" >&2; continue; }
  echo "== $name (official devkit): AP R40 / R11 for Easy, Moderate, Hard"
  for kind in detection_3d detection_ground; do
    for cls in car pedestrian cyclist; do
      f="results/$name/plot/${cls}_${kind}.txt"
      [ -f "$f" ] || continue
      awk -v c="$cls" -v k="$kind" '{for (j = 2; j <= 4; j++) { p[NR - 1, j] = $j }}
        END { for (j = 2; j <= 4; j++) { r40 = 0; r11 = 0
                for (i = 1; i <= 40; i++) r40 += p[i, j]
                for (i = 0; i <= 40; i += 4) r11 += p[i, j]
                out = out sprintf(" %6.2f/%6.2f", r40 / 40 * 100, r11 / 11 * 100) }
              printf "%-17s %-10s%s\n", k, c, out }' "$f"
    done
  done
done
