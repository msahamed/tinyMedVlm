"""Stage the two pretrained snapshots on the host running this script."""

from argparse import ArgumentParser
from pathlib import Path

from huggingface_hub import snapshot_download


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("models"))
    args = parser.parse_args()
    for repo in ("google/medsiglip-448", "Qwen/Qwen3-0.6B"):
        snapshot_download(
            repo,
            local_dir=args.out / repo.split("/")[1],
            allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"],
        )


if __name__ == "__main__":
    main()
