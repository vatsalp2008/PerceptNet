#!/usr/bin/env bash
# Publish site/ (the project page, the 3D viewer and their data) to the gh-pages branch, which
# GitHub Pages serves. The viewer's data is derived from KITTI and never committed to main: it is
# built locally (make web-scene) and only lands on gh-pages, one commit per publish.
#   scripts/publish_site.sh            # build, commit to gh-pages, push
#   DRY_RUN=1 scripts/publish_site.sh  # build and list what would be published
set -euo pipefail

repo=$(git rev-parse --show-toplevel)
cd "$repo"
[ -f site/index.html ] || { echo "site/index.html missing"; exit 1; }
for d in site/data/[0-9]*/; do
  [ -f "$d/scene.json" ] || { echo "no scene.json in $d (make web-scene)"; exit 1; }
done
for f in site/data/media/explainer.mp4 site/data/explainer/stages/photo.jpg; do
  [ -f "$f" ] || { echo "missing $f (see site/explainer/index.html)"; exit 1; }
done

build=$(mktemp -d)
wt=$(mktemp -d)
trap 'git worktree remove --force "$wt" >/dev/null 2>&1 || true; rm -rf "$build" "$wt"' EXIT

# the explainer composition and its frame sequences only make the video (data/media/explainer.mp4):
# publish its still pictures (data/explainer/stages), not the rest
rsync -aL --exclude '.DS_Store' --exclude '/explainer/' --include '/data/explainer/' \
  --include '/data/explainer/stages/***' --exclude '/data/explainer/*' site/ "$build/"   # -L: data folders may be links
touch "$build/.nojekyll"                                   # serve files as they are
echo "site: $(du -sh "$build" | cut -f1), $(find "$build" -type f | wc -l | tr -d ' ') files"
if [ -n "${DRY_RUN:-}" ]; then
  (cd "$build" && find . -maxdepth 3 -type d | sort)
  exit 0
fi

if git ls-remote --exit-code --heads origin gh-pages >/dev/null 2>&1; then
  git fetch -q origin gh-pages
  git worktree add -q --detach "$wt" origin/gh-pages
else                                                       # first publish: an orphan branch
  git worktree add -q --detach "$wt"
  (cd "$wt" && git checkout -q --orphan gh-pages && git rm -rqf .)
fi
rsync -a --delete --exclude .git "$build/" "$wt/"
cd "$wt"
git add -A
if git diff --cached --quiet; then
  echo "gh-pages is already up to date"
  exit 0
fi
git commit -q -m "Site from main at $(git -C "$repo" rev-parse --short HEAD)"
git push -q origin HEAD:gh-pages
echo "published: $(git rev-parse --short HEAD) on gh-pages"
