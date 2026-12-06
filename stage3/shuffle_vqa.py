"""Write the fixed within-dataset image permutation used for VQA grounding."""
import json
import random
from collections import defaultdict
from pathlib import Path

data = Path(__file__).resolve().parent / "data"
rows = [json.loads(s) for s in (data / "test.jsonl").read_text().splitlines()]
def dataset(row):
    return "pathvqa" if row["source"] == "path-lesion" else row["source"]

groups = defaultdict(set)
for row in rows:
    groups[dataset(row)].add(row["image"])

rng = random.Random(42)
mapping = {}
for name, images in sorted(groups.items()):
    images = sorted(images)
    if len(images) < 2:
        raise ValueError(f"Need at least two distinct images for {name}")
    rng.shuffle(images)
    mapping[name] = dict(zip(images, images[1:] + images[:1]))

with (data / "test-shuffled.jsonl").open("w") as output:
    for row in rows:
        other = mapping[dataset(row)][row["image"]]
        print(json.dumps(dict(row, image=other, original_image=row["image"])), file=output)
