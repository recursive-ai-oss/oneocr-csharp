#!/usr/bin/env bash
# doc_diff.sh CAND BASE -- pages of CAND whose sidecar differs from BASE (timing files ignored); the pages of CAND not in BASE are listed too.
cd ~/oneocr/refine
for g in v4 v5 fin ms; do
  n=0; c=0; m=0
  for f in $1/$g/*/*.json; do
    r=${f#$1/}
    case $r in */timing.json) continue;; esac
    if [ ! -f $2/$r ]; then m=$((m+1)); continue; fi
    n=$((n+1)); if ! cmp -s $f $2/$r; then c=$((c+1)); echo "CHANGED $r"; fi
  done
  echo "$g compared $n changed $c (not in base: $m)"
done
