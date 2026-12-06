"""Download one dataset and write local image files and JSONL manifests."""

import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

from datasets import load_dataset

REPOS = {"roco": "eltorio/ROCOv2-radiology", "vqa": "flaviagiammarino/vqa-rad"}


def prepare_roco(out, split):
    """Preserve encoded source images and the published shard/row order."""
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    source = Path(snapshot_download(REPOS["roco"], repo_type="dataset",
                                    allow_patterns=[f"data/{split}-*.parquet"]))
    root = out / "roco"
    images = root / "images"
    images.mkdir(parents=True, exist_ok=True)
    shards = sorted((source / "data").glob(f"{split}-*.parquet"))
    if not shards:
        raise ValueError("No ROCO shards downloaded")
    temp = root / f"encoded-{split}.tmp"
    with temp.open("w") as manifest:
        for shard in shards:
            for batch in pq.ParquetFile(shard).iter_batches(batch_size=32,
                                                           columns=["image", "caption"]):
                for item in batch.to_pylist():
                    encoded = item["image"]["bytes"]
                    digest = hashlib.sha256(encoded).hexdigest()
                    relative = Path("images") / digest
                    target = root / relative
                    if not target.exists():
                        target.write_bytes(encoded)
                    print(json.dumps({"image": relative.as_posix(), "answer": item["caption"]}),
                          file=manifest)
    temp.replace(root / f"{split}.jsonl")


def prepare_slake(out):
    repo = "thienvok4/SLAKE-vqa-english"
    root = out / "slake"
    (root / "images").mkdir(parents=True, exist_ok=True)
    with (root / "test.tmp").open("w") as stream:
        for item in load_dataset(repo, split="test", streaming=True):
            image = item["image"].convert("RGB")
            digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
            relative = Path("images") / f"{digest}.png"
            if not (root / relative).exists():
                image.save(root / relative)
            print(json.dumps(dict(image=str(relative), question=item["question"],
                                  answer=str(item["answer"]))), file=stream)
    (root / "test.tmp").replace(root / "test.jsonl")


def prepare(name, out, split="train"):
    if name == "roco":
        return prepare_roco(out, split)
    if name == "slake":
        return prepare_slake(out)
    root = out / name
    (root / "images").mkdir(parents=True, exist_ok=True)
    splits = ("train", "test")
    with ExitStack() as stack:
        outputs = {
            split: stack.enter_context((root / f"{split}.jsonl.tmp").open("w"))
            for split in splits
        }
        for source_split in splits:
            dataset = load_dataset(REPOS[name], split=source_split, streaming=True)
            for item in dataset:
                image = item["image"].convert("RGB")
                digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
                relative = Path("images") / f"{digest}.png"
                if not (root / relative).exists():
                    image.save(root / relative)
                row = {"image": relative.as_posix()}
                # The official QA splits share images. Group by decoded image.
                split = "test" if int(digest[:8], 16) % 5 == 0 else "train"
                row.update(question=item["question"], answer=item["answer"])
                print(json.dumps(row), file=outputs[split])
    for split in splits:
        (root / f"{split}.jsonl.tmp").replace(root / f"{split}.jsonl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=[*REPOS, "slake"])
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--roco-split", choices=["train", "validation", "test"], default="train")
    args = parser.parse_args()
    prepare(args.dataset, args.out, args.roco_split)
