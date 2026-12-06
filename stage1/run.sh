#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py=${PYTHON:-../.venv/bin/python}
mkdir -p checkpoints predictions
roco=${ROCO_DIR:-datasets/roco}
vqa=${VQA_DIR:-data/vqa}
for n in 256 512 1024; do
  if [[ ! -s checkpoints/aligned-$n.pt ]]; then
    "$py" scripts/05_experiment.py train "$roco/train.jsonl" --validation "$roco/validation.jsonl" --cache-missing --tokens "$n" --output "checkpoints/aligned-$n.pt"
  fi
  "$py" scripts/05_experiment.py evaluate "$vqa/test.jsonl" --cache-missing --tokens "$n" --checkpoint "checkpoints/aligned-$n.pt" > "predictions/zero-shot-vqa-$n.jsonl.tmp"
  mv "predictions/zero-shot-vqa-$n.jsonl.tmp" "predictions/zero-shot-vqa-$n.jsonl"
  "$py" scripts/05_experiment.py evaluate "$roco/test.jsonl" --online-vision --max-new-tokens 128 --tokens "$n" --checkpoint "checkpoints/aligned-$n.pt" > "predictions/captions-$n.jsonl.tmp"
  mv "predictions/captions-$n.jsonl.tmp" "predictions/captions-$n.jsonl"
  "$py" - "$n" <<'PY'
import json
import sys
from pathlib import Path

from sacrebleu.metrics import BLEU, CHRF

budget = sys.argv[1]
rows = [json.loads(line) for line in Path(f"predictions/captions-{budget}.jsonl").read_text().splitlines()]
predictions = [r["prediction"] for r in rows]
references = [[r["answer"] for r in rows]]
scores = {"examples": len(rows)}
for metric in (BLEU(), CHRF()):
    result = metric.corpus_score(predictions, references)
    scores[result.name] = {"score": result.score, "signature": str(metric.get_signature())}
Path(f"predictions/caption-metrics-{budget}.json").write_text(json.dumps(scores, indent=2))
PY
done
