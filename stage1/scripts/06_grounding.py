"""Paired ROCO caption evaluation using a fixed random cycle of distinct images."""
import argparse
import hashlib
import json
import random
import time
from importlib import import_module
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoTokenizer

from run_metrics import RunMetrics

vlm = import_module("03_vlm")


@torch.inference_mode()
def evaluate(args, metrics):
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines()]
    images = sorted({row["image"] for row in rows})
    if len(images) < 2:
        raise ValueError("Grounding needs at least two distinct images")
    random.Random(42).shuffle(images)
    shuffled = dict(zip(images, images[1:] + images[:1]))
    saved = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if saved["tokens"] != args.tokens:
        raise ValueError("Wrong projector token budget")
    lm_path = "models/Qwen3-0.6B"
    tokenizer = AutoTokenizer.from_pretrained(lm_path, local_files_only=True)
    language = AutoModelForCausalLM.from_pretrained(lm_path, dtype=torch.bfloat16, local_files_only=True)
    model = vlm.MedicalVLM(language, args.tokens).cuda().eval()
    model.projector.load_state_dict(saved["projector"])
    vision, processor = vlm.load_vision("models/medsiglip-448", "cuda")
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Describe the radiological findings in this image."}],
        enable_thinking=False, add_generation_prompt=True, return_tensors="pt").cuda()

    def encode(name):
        with Image.open(args.manifest.parent / name) as image:
            pixels = processor(images=image.convert("RGB"), return_tensors="pt").pixel_values
        return vision(pixels.cuda()).last_hidden_state.half()

    # Prime GPU kernels before timing. Measured latency includes file read through decoding.
    tokenizer.decode(model.predict(encode(images[0]), prompt, 4)[0], skip_special_tokens=True)
    torch.cuda.synchronize()
    metrics.summary.update(checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                           shuffle_seed=42, unique_images=len(images))
    metrics.save()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".tmp")
    with tmp.open("w") as out:
        for row in rows:
            image = row["image"]
            ids = tokenizer.encode(row["answer"], add_special_tokens=False)
            # Same caption target for every condition and every projector budget.
            limit = vlm.CONTEXT - 1024 - prompt.shape[1] - 1
            answer = torch.tensor([ids[:limit] + [tokenizer.eos_token_id]], device="cuda")
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            patches = encode(image)
            generated = model.predict(patches, prompt, 128)
            prediction = tokenizer.decode(generated[0], skip_special_tokens=True).strip()
            torch.cuda.synchronize()
            latency = time.perf_counter() - started
            peak = torch.cuda.max_memory_allocated()
            correct = model(patches, prompt, answer).item()
            other = shuffled[image]
            shuffled_loss = model(encode(other), prompt, answer).item()
            labels = torch.cat((torch.full_like(prompt, -100), answer), dim=1)
            text_loss = language(input_ids=torch.cat((prompt, answer), dim=1),
                                 labels=labels, use_cache=False).loss.item()
            print(json.dumps(dict(row, shuffled_image=other, correct_loss=correct,
                                  shuffled_loss=shuffled_loss, text_loss=text_loss,
                                  reference_tokens=answer.shape[1], truncated=len(ids)>limit,
                                  prediction=prediction, generated_tokens=generated.shape[1],
                                  latency_s=latency, inference_peak_allocated_bytes=peak)), file=out)
            metrics.record(started, image, prompt=prompt.shape[1], visual=args.tokens,
                           answer=generated.shape[1])
    tmp.replace(args.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("--tokens", required=True, type=int, choices=vlm.BUDGETS)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--metrics-dir", type=Path, default=Path("runs"))
    args = p.parse_args()
    args.stage = "grounding-" + args.manifest.stem
    with RunMetrics(args) as metrics:
        evaluate(args, metrics)
