"""GPU entry point. Run from the stage1 with python scripts/05_experiment.py."""

from concurrent.futures import ThreadPoolExecutor
from importlib import import_module

import argparse
import json
import random
import math
import shutil
import time

from run_metrics import RunMetrics
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoTokenizer

vlm = import_module("03_vlm")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["cache", "train", "evaluate"])
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--tokens", type=int,
                        choices=[256, 512, 1024], default=512)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=Path("projector.pt"))
    parser.add_argument("--metrics-dir", type=Path, default=Path("runs"))
    parser.add_argument("--cache-missing", action="store_true",
                        help="Extract missing patches during training or evaluation")
    parser.add_argument("--online-vision", action="store_true",
                        help="Encode missing images without writing patches to disk")
    parser.add_argument("--no-image", action="store_true", help="Evaluate questions with the visual prefix omitted")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--vision-batch-size", type=int, default=4)
    parser.add_argument("--validation", type=Path, help="ROCO validation manifest beside the training manifest")
    args = parser.parse_args()
    if args.validation and (args.stage != "train" or args.validation.parent != args.manifest.parent):
        parser.error("Validation requires training and manifests in the same data directory")
    if args.no_image and args.stage != "evaluate":
        parser.error("--no-image requires evaluate")
    if args.vision_batch_size < 1:
        parser.error("--vision-batch-size must be positive")
    if args.stage == "evaluate" and not args.checkpoint:
        parser.error("Evaluation needs --checkpoint")
    with RunMetrics(args) as metrics:
        run(args, metrics)


def run(args, metrics):
    rows = [json.loads(line) for line in args.manifest.read_text(
    ).splitlines() if line.strip()]
    root = args.manifest.parent
    cache = root / "patches"

    vision = processor = None

    def read_batch(batch):
        loaded = []
        for row in batch:
            name = row["image"]
            target = cache / (Path(name).stem + ".pt")
            if target.exists():
                loaded.append((target, torch.load(target, weights_only=True)))
            elif args.cache_missing or args.online_vision or args.stage == "cache":
                with Image.open(root / name) as image:
                    loaded.append((target, image.convert("RGB")))
            else:
                raise FileNotFoundError(target)
        return loaded

    def features(items, save_patches=True):
        nonlocal vision, processor
        size = args.vision_batch_size
        with ThreadPoolExecutor(max_workers=1) as reader:
            pending = reader.submit(read_batch, items[:size])
            for offset in range(0, len(items), size):
                batch = pending.result()
                following = items[offset+size:offset+2*size]
                if following:
                    pending = reader.submit(read_batch, following)
                missing = [(i, value) for i, (_, value) in enumerate(batch)
                           if isinstance(value, Image.Image)]
                if missing:
                    if vision is None:
                        vision, processor = vlm.load_vision("models/medsiglip-448", "cuda")
                    pixels = processor(images=[im for _, im in missing], return_tensors="pt").pixel_values
                    with torch.no_grad():
                        patches = vision(pixels.cuda()).last_hidden_state.half()
                    for j, (i, _) in enumerate(missing):
                        target = batch[i][0]
                        feature = patches[j:j+1]
                        if save_patches and not args.online_vision:
                            cache.mkdir(exist_ok=True)
                            torch.save(feature.cpu(), target.with_suffix(".tmp"))
                            target.with_suffix(".tmp").replace(target)
                        batch[i] = (target, feature)
                for _, feature in batch:
                    yield feature.cuda()

    if args.stage == "cache":
        names = dict.fromkeys(row["image"] for row in rows)
        rows = [{"image": name} for name in names if not (cache / (Path(name).stem + ".pt")).exists()]
        stream = features(rows)
        for row in rows:
            started = time.perf_counter()
            patches = next(stream)
            metrics.record(started, row["image"], visual=patches.shape[1])
        return

    torch.manual_seed(42)
    path = "models/Qwen3-0.6B"
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    language = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, local_files_only=True)
    model = vlm.MedicalVLM(language, args.tokens).cuda()
    if args.checkpoint:
        saved = torch.load(args.checkpoint, weights_only=True)
        vlm.load_alignment(model,saved)
    if args.stage == "train":
        random.Random(42).shuffle(rows)
        optimizer = torch.optim.AdamW(model.projector.parameters(), lr=1e-4)

    if args.validation:
        heldout = [json.loads(line) for line in args.validation.read_text().splitlines() if line.strip()]
        monitor = random.Random(42).sample(heldout, min(512, len(heldout)))
        if not monitor:
            raise ValueError("Empty validation manifest")
        best_loss = float("inf")
        misses = 0
        best_path = metrics.folder / "best.pt"
        caption_prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": "Describe the radiological findings in this image."}],
            enable_thinking=False, add_generation_prompt=True, return_tensors="pt").cuda()

    @torch.inference_mode()
    def validate(items, step, scope):
        total = count = 0
        for row, patches in zip(items, features(items, save_patches=scope == "monitor")):
            ids = tokenizer.encode(row["answer"], add_special_tokens=False) + [tokenizer.eos_token_id]
            answer = torch.tensor([ids], device="cuda")
            total += model(patches, caption_prompt, answer).item() * len(ids)
            count += len(ids)
        value = total / count
        if not math.isfinite(value):
            raise ValueError("Non-finite validation loss")
        record = dict(step=step, scope=scope, examples=len(items), target_tokens=count,
                      validation_loss=value, perplexity=math.exp(value))
        with (metrics.folder / "validation.jsonl").open("a") as out:
            print(json.dumps(record), file=out)
        return value

    stream = features(rows)
    for step, row in enumerate(rows, 1):
        started = time.perf_counter()
        patches = None if args.no_image else next(stream)
        question = row.get(
            "question", "Describe the radiological findings in this image.")
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": question}],
                                               enable_thinking=False, add_generation_prompt=True, return_tensors="pt").cuda()
        if args.stage == "train":
            ids = tokenizer.encode(row["answer"], add_special_tokens=False)
            answer = torch.tensor(
                [ids + [tokenizer.eos_token_id]], device="cuda")
            optimizer.zero_grad()
            loss = model(patches, prompt, answer)
            loss.backward()
            optimizer.step()
            metrics.record(started, row["image"], prompt=prompt.shape[1], answer=answer.shape[1],
                           visual=args.tokens, loss=loss.item())
            if args.validation and (step % 1000 == 0 or step == len(rows)):
                value = validate(monitor, step, "monitor")
                if value < best_loss:
                    best_loss, best_step, misses = value, step, 0
                    torch.save({"tokens": args.tokens, "step": step,
                                "validation_loss": value, "projector": model.projector.state_dict()},
                               best_path.with_suffix(".tmp"))
                    best_path.with_suffix(".tmp").replace(best_path)
                else:
                    misses += 1
                    if misses >= 3:
                        break
        else:
            if args.no_image:
                result = language.generate(inputs_embeds=language.get_input_embeddings()(prompt),
                                           do_sample=False, max_new_tokens=args.max_new_tokens, use_cache=True)
            else:
                result = model.predict(patches, prompt, args.max_new_tokens)
            prediction = tokenizer.decode(
                result[0], skip_special_tokens=True).strip()
            correct = prediction.casefold() == row["answer"].strip().casefold()
            metrics.record(started, row["image"], prompt=prompt.shape[1], answer=result.shape[1],
                           visual=0 if args.no_image else args.tokens, correct=correct)
            print(json.dumps(dict(row, prediction=prediction, exact_match=correct)))
    if args.validation:
        model.projector.load_state_dict(torch.load(best_path, weights_only=True)["projector"])
        validate(heldout, best_step, "full-best")
        metrics.summary.update(best_step=best_step, best_monitor_loss=best_loss, early_stopped=step < len(rows))
        shutil.copyfile(best_path, args.output.with_suffix(".tmp"))
        args.output.with_suffix(".tmp").replace(args.output)
    elif args.stage == "train":
        torch.save({"tokens": args.tokens,
                   "projector": model.projector.state_dict()}, args.output)


if __name__ == "__main__":
    main()
