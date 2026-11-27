#!/usr/bin/env bash
# Download COCO val2017 photos listed in a file (one file name per line) into data/raw/coco_val2017/, e.g. the photos
# of an annotation page:  bash tools/fetch_coco_images.sh [LIST]   (default LIST: runs/human_facing/files.txt)
# Source: http://images.cocodataset.org/val2017/<name>, the official COCO image host. Photos already here are skipped,
# so the script can simply be run again after a network hiccup. Nothing is uploaded anywhere.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
LIST=${1:-runs/human_facing/files.txt}
[ -s "$LIST" ] || { echo "no list: $LIST"; exit 1; }
DST=data/raw/coco_val2017
mkdir -p "$DST"
total=$(grep -c . "$LIST"); have=0; got=0; bad=0
while read -r f; do
  [ -n "$f" ] || continue
  case "$f" in *[!0-9A-Za-z._-]*) echo "skipping odd name: $f"; continue ;; esac
  if [ -s "$DST/$f" ]; then have=$((have + 1)); continue; fi
  if curl -fsS --retry 2 --connect-timeout 15 -o "$DST/$f.part" "http://images.cocodataset.org/val2017/$f"; then
    mv "$DST/$f.part" "$DST/$f"; got=$((got + 1)); printf '.'
  else
    bad=$((bad + 1)); printf '\nfailed: %s\n' "$f"
  fi
done < "$LIST"
echo
echo "photos: $got downloaded, $have already here, $bad failed (of $total) -> $DST"
[ "$bad" -eq 0 ] || echo "run the same command again to retry the failed ones"
