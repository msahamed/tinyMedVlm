#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../stage1"
py=../.venv/bin/python
out=../stage2/results
pairs=../stage2/pairs
test -s "$out/trained.json"
mkdir -p "$out/predictions" "$out/analysis"
for arm in S1 A B C; do
  ck="$out/best-$arm.pt"
  if [[ $arm == S1 ]]; then ck=checkpoints/aligned-256.pt; fi
  metrics="$out/metrics/$arm"
  for split in validation test; do
    for source in "datasets/roco/$split-lesion-negative-pairs.jsonl" "$pairs/$split-silver.jsonl"; do
      slug=$(basename "$source" .jsonl)
      if ! compgen -G "$metrics/*paired-loss-$slug-256/pair-losses.jsonl" >/dev/null; then
        "$py" scripts/09_pair_loss.py "$source" --tokens 256 --checkpoint "$ck" --data-root datasets/roco --metrics-dir "$metrics"
      fi
    done
  done
  for dataset in vqa slake; do
    answers="$out/predictions/$dataset-$arm.jsonl"
    if [[ ! -s $answers ]]; then
      "$py" scripts/05_experiment.py evaluate "data/$dataset/test.jsonl" --cache-missing --tokens 256 --checkpoint "$ck" --metrics-dir "$metrics" > "$answers.tmp"
      mv "$answers.tmp" "$answers"
    fi
  done
  if [[ ! -s "$out/predictions/caption-metrics-$arm.json" ]]; then
    "$py" scripts/10_batch_captions.py --tokens 256 --checkpoint "$ck" --label "$arm" --out "$out/predictions" --metrics-dir "$metrics"
  fi
done
"$py" scripts/11_caption_quality.py --labels S1 A B C --predictions "$out/predictions" --out "$out/analysis"
"$py" ../stage2/report.py
