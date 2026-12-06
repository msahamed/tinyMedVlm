"""Score the fixed lesion pairs with frozen projectors. Run once per split and budget."""
import argparse
import hashlib
import json
import math
import time
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from run_metrics import RunMetrics

vlm = import_module("03_vlm")


def summarize(rows):
    n = np.array([r["target_tokens"] for r in rows])
    pos = np.array([r["correct_loss"] for r in rows])
    neg = np.array([r["shuffled_loss"] for r in rows])
    _, group = np.unique([r["image"] for r in rows], return_inverse=True)
    weights = np.bincount(group, weights=n)
    gaps = np.bincount(group, weights=n*(neg-pos))
    rng = np.random.default_rng(42)
    samples = rng.integers(len(weights), size=(2000, len(weights)))
    ci = np.quantile(gaps[samples].sum(1)/weights[samples].sum(1), [.025,.975])
    correct, shuffled = np.average(pos, weights=n), np.average(neg, weights=n)
    return dict(pairs=len(rows), target_images=len(weights), correct_loss=correct,
                shuffled_loss=shuffled, delta_loss=shuffled-correct, ci95=ci.tolist(),
                correct_perplexity=math.exp(correct), shuffled_perplexity=math.exp(shuffled),
                correct_lower_fraction=float(np.mean(pos<neg)))


@torch.inference_mode()
def evaluate(args, metrics):
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines()]
    if any(r["image"] == r["negative_image"] for r in rows):
        raise ValueError("Found a self-pair")
    lm = AutoModelForCausalLM.from_pretrained("models/Qwen3-0.6B", dtype=torch.bfloat16,
                                              local_files_only=True)
    tok = AutoTokenizer.from_pretrained("models/Qwen3-0.6B", local_files_only=True)
    model = vlm.MedicalVLM(lm, args.tokens).cuda().eval()
    path = args.checkpoint or Path(f"checkpoints/aligned-{args.tokens}.pt")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    vlm.load_alignment(model,ckpt)
    prompt = tok.apply_chat_template([{"role":"user","content":"Describe the radiological findings in this image."}],
                                     enable_thinking=False, add_generation_prompt=True)
    targets = {r["caption"]: None for r in rows}
    for caption in targets:
        targets[caption] = tok.encode(caption, add_special_tokens=False) + [tok.eos_token_id]
    if max(map(len, targets.values())) + len(prompt) + 1024 > vlm.CONTEXT:
        raise ValueError("Caption exceeds the common context budget")
    keys = {(r[side],r["caption"]) for r in rows for side in ("image","negative_image")}
    images = sorted({image for image,_ in keys})
    features = {}
    for start in range(0, len(images), 8):
        names = images[start:start+8]
        patches = torch.cat([torch.load((args.data_root or args.manifest.parent)/"patches"/(Path(i).stem+".pt"),
                                        weights_only=True) for i in names]).cuda()
        vec = model.projector(vlm.compress(patches.float(), args.tokens)).bfloat16().cpu()
        features.update(zip(names,vec))
    work = sorted(keys, key=lambda k: (len(targets[k[1]]), k))
    scores = {}
    batch_ids = {}
    batch_size = 24
    def score(batch):
        answers = [targets[c] for _,c in batch]
        width = max(map(len,answers))
        targets_gpu = torch.tensor([a+[-100]*(width-len(a)) for a in answers],device="cuda")
        ids = torch.tensor([prompt+a+[tok.eos_token_id]*(width-len(a)) for a in answers],device="cuda")
        visual = torch.stack([features[i] for i,_ in batch]).cuda()
        embeddings = torch.cat((visual,lm.get_input_embeddings()(ids)), dim=1)
        # Right padding comes after every scored token in this causal model.
        hidden = lm.model(inputs_embeds=embeddings,use_cache=False).last_hidden_state
        start = args.tokens + len(prompt)-1
        logits = lm.lm_head(hidden[:,start:start+width]).float()
        loss = F.cross_entropy(logits.transpose(1,2),targets_gpu,reduction="none")
        return (loss.sum(1)/(targets_gpu!=-100).sum(1)).tolist()
    start = 0
    while start < len(work):
        batch = work[start:start+batch_size]
        try:
            began = time.time()
            tick = time.perf_counter()
            losses = score(batch)  # .tolist() synchronizes the GPU before timing ends
            seconds = time.perf_counter() - tick
        except torch.OutOfMemoryError:
            if batch_size == 1:
                raise
            batch_size //= 2
            continue
        scores.update(zip(batch,losses))
        batch_ids.update(dict.fromkeys(batch, start))
        tokens = sum(args.tokens + len(prompt) + len(targets[c]) for _, c in batch)
        print(json.dumps(dict(batch_id=start, start_unix_s=began, duration_s=seconds,
                              scored_examples=len(batch), tokens=tokens,
                              examples_per_s=len(batch)/seconds, tokens_per_s=tokens/seconds,
                              allocated_bytes=torch.cuda.memory_allocated(),
                              reserved_bytes=torch.cuda.memory_reserved())), file=metrics.steps)
        start += len(batch)
        metrics.rows += len(batch)
        metrics.tokens += tokens
    for r in rows:
        c = r["caption"]
        r.update(correct_loss=scores[r["image"],c], shuffled_loss=scores[r["negative_image"],c],
                 target_tokens=len(targets[c]), correct_batch_id=batch_ids[r["image"],c],
                 shuffled_batch_id=batch_ids[r["negative_image"],c])
        r["delta_loss"] = r["shuffled_loss"]-r["correct_loss"]
    with (metrics.folder/"pair-losses.jsonl").open("w") as f:
        for r in rows:
            print(json.dumps(r),file=f)
    metrics.summary.update(batch_size=batch_size, best_step=ckpt.get("step"),
                           checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                           all_pairs=summarize(rows), by_type={k:summarize([r for r in rows if r.get("type","caption_conflict")==k])
                           for k in sorted({r.get("type","caption_conflict") for r in rows})})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("--tokens",type=int,choices=vlm.BUDGETS,required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--data-root", type=Path)
    p.add_argument("--metrics-dir", type=Path, default=Path("runs"))
    args = p.parse_args()
    args.stage = "paired-loss-" + args.manifest.stem
    with RunMetrics(args) as metrics:
        evaluate(args,metrics)
