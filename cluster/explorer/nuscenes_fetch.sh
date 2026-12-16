#!/bin/bash
# Download + unpack nuScenes v1.0-trainval into $DEST (run on the transfer node).
#
# nuScenes requires accepting its terms with your own account at nuscenes.org. The download
# page gives each archive its own signed link, which carries an access token and expires, so the
# links live in a file outside the repository (one per line, `chmod 600`). This script never
# prints, logs or passes them on a command line (curl reads each one from stdin, so `ps` does not
# show it): only the archive names appear. Rerunning resumes a partial download and skips
# archives already unpacked; if a link has expired, put fresh links in the file and rerun.
#
# Steps:
#   1. Log in at nuscenes.org, accept the terms (CC BY-NC-SA 4.0, non-commercial) and open the
#      download page. Under "Full dataset (v1.0)", "Trainval", copy the US link of the metadata
#      and of each of the 10 "File blobs" parts (11 links; about 300 GB). The test set, CAN bus,
#      map expansion and lidarseg are not needed. The page's buttons make each link on click, so
#      a saved page holds none: start each download in the browser and copy its address from the
#      downloads list. Some links point at S3, others at a CloudFront host serving the same files
#      (same paths, sizes and ETags); from the cluster CloudFront was about 4x faster (26 against
#      7 MB/s), so use its host for every link.
#   2. On the cluster: `umask 077; cat > ~/.nuscenes_links`, paste the links, Ctrl-D.
#   3. On the transfer node, start this script detached (below) and follow fetch.log.
#   4. /scratch is purged monthly: keep the data in use, or copy it to /projects to keep it.
#
#   cluster/explorer/nuscenes_fetch.sh                  # links in ~/.nuscenes_links
#   detached:  nohup setsid cluster/explorer/nuscenes_fetch.sh > /dev/null 2>&1 < /dev/null &
#   progress:  tail -f /scratch/$USER/nuscenes_trainval/fetch.log
#
# Env: LINKS (default ~/.nuscenes_links), DEST (default /scratch/$USER/nuscenes_trainval),
#      KEEP_ARCHIVES=1 keeps each .tgz after unpacking (needs about twice the space).
set -euo pipefail
umask 077
LINKS=${LINKS:-$HOME/.nuscenes_links}
DEST=${DEST:-/scratch/$USER/nuscenes_trainval}
NEED_GB=${NEED_GB:-450}

[ -f "$LINKS" ] || { echo "no links file at $LINKS: see the steps at the top of $0" >&2; exit 1; }
if [ -n "$(find "$LINKS" -perm /077 2>/dev/null)" ]; then
  echo "$LINKS can be read by others: run chmod 600 $LINKS first" >&2
  exit 1
fi
mkdir -p "$DEST/archives"
LOG="$DEST/fetch.log"
exec 9> "$DEST/.fetch.lock"
flock -n 9 || { echo "another nuscenes_fetch.sh is already running for $DEST" >&2; exit 1; }
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

free_gb=$(df -BG --output=avail "$DEST" | tail -1 | tr -dc 0-9)
[ "$free_gb" -ge "$NEED_GB" ] || { log "only ${free_gb} GB free in $DEST, need about $NEED_GB"; exit 1; }

# archive name = last path part of the link, before its query string
name_of() { local p=${1%%\?*}; echo "${p##*/}"; }

mapfile -t urls < <(grep -vE '^\s*(#|$)' "$LINKS" | tr -d '\r' | sed 's/^[[:space:]]*//; s/[[:space:]]*$//')
[ "${#urls[@]}" -gt 0 ] || { log "no links in $LINKS"; exit 1; }
names=()
for u in "${urls[@]}"; do
  n=$(name_of "$u")
  [[ "$n" =~ ^v1\.0-[A-Za-z0-9_.-]+\.tgz$ ]] || { log "a link in $LINKS does not end in a v1.0-*.tgz archive name"; exit 1; }
  names+=("$n")
done
log "start: ${#urls[@]} archives into $DEST (${free_gb} GB free): ${names[*]}"

failed=0
for i in "${!urls[@]}"; do
  n=${names[$i]}
  part="$DEST/archives/$n"
  [ -f "$part.done" ] && { log "$n: already unpacked"; continue; }
  if [ ! -f "$part.complete" ]; then
    t0=$(date +%s)
    ok=0 fails=0 rc=0
    # the archive's size, from a 1-byte request (the link again on stdin)
    total=$(printf 'url = "%s"\n' "${urls[$i]}" | curl -K - -sS --fail --location -r 0-0 -D - -o /dev/null \
              2>> "$LOG" | tr -d '\r' | sed -n 's#^[Cc]ontent-[Rr]ange: bytes 0-0/##p' | tail -1) || true
    size() { [ -f "$part" ] && stat -c %s "$part" || echo 0; }
    while :; do
      before=$(size)
      [ -n "$total" ] && [ "$before" = "$total" ] && { ok=1; break; }
      log "$n: downloading ($((before / 1000000)) of $(( ${total:-0} / 1000000 )) MB)"
      # the link goes to curl on stdin as a config line, never as an argument; -C - resumes. A
      # connection lasts at most CONN_S: a long one can slow to a crawl while a new one runs at
      # full speed (seen from the cluster: 1 MB/s against 170-200)
      rc=0
      printf 'url = "%s"\n' "${urls[$i]}" | curl -K - -sS --fail --location -C - --max-time "${CONN_S:-300}" \
          --connect-timeout 60 --speed-limit 102400 --speed-time 120 -o "$part" 2>> "$LOG" || rc=$?
      [ "$rc" = 0 ] && { ok=1; break; }
      [ -n "$total" ] && [ "$(size)" = "$total" ] && { ok=1; break; }
      # 22: the server refused (403 = the link expired, 404 = a wrong link); retrying will not help
      [ "$rc" = 22 ] && break
      [ "$(size)" -gt "$before" ] && continue          # it got further: reconnect at once
      fails=$((fails + 1))
      [ "$fails" -ge "${ATTEMPTS:-20}" ] && break
      sleep 30
    done
    if [ "$ok" != 1 ]; then
      log "$n: download failed (curl exit $rc; 22 means refused: put fresh links in $LINKS, rerun)"
      failed=$((failed + 1))
      continue
    fi
    touch "$part.complete"
    log "$n: $(du -BG "$part" | cut -f1) in $(( ($(date +%s) - t0) / 60 )) min"
  fi
  log "$n: unpacking"
  if ! tar -xzf "$part" -C "$DEST" 2>> "$LOG"; then
    log "$n: unpacking failed (the archive is damaged): deleting it so a rerun downloads it again"
    rm -f "$part" "$part.complete"
    failed=$((failed + 1))
    continue
  fi
  [ "${KEEP_ARCHIVES:-0}" = 1 ] || rm -f "$part"
  rm -f "$part.complete"
  touch "$part.done"
  log "$n: unpacked"
done

# what a complete trainval holds: 850 scenes, 34,149 keyframes (28,130 train + 6,019 val)
if [ -d "$DEST/v1.0-trainval" ]; then
  log "metadata tables: $(ls "$DEST/v1.0-trainval" | tr '\n' ' ')"
fi
for d in samples/LIDAR_TOP samples/CAM_FRONT sweeps/LIDAR_TOP; do
  [ -d "$DEST/$d" ] && log "$d: $(find "$DEST/$d" -type f | wc -l) files"
done
log "keyframes expected in samples/LIDAR_TOP and in each samples/CAM_*: 34149"
if [ "$failed" -gt 0 ]; then
  log "done with $failed archive(s) failed: fix and rerun"
  exit 1
fi
log "done: all ${#urls[@]} archives unpacked"
