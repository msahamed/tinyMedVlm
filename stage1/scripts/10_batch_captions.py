"""Finish a partially written ROCO caption run with batched greedy decoding."""
import argparse
import json
import time
from importlib import import_module
from pathlib import Path

import torch
from PIL import Image
from sacrebleu.metrics import BLEU, CHRF
from transformers import AutoModelForCausalLM, AutoTokenizer

from run_metrics import RunMetrics

vlm = import_module("03_vlm")


@torch.inference_mode()
def run(args, metrics):
    rows = [json.loads(x) for x in args.manifest.read_text().splitlines()]
    output = args.out / f"captions-{args.label}.jsonl"
    pending = output.with_suffix(".batched.tmp")
    previous = output.with_suffix(".jsonl.tmp")
    if output.exists():
        raise FileExistsError(output)
    tok = AutoTokenizer.from_pretrained("models/Qwen3-0.6B", local_files_only=True)
    lm = AutoModelForCausalLM.from_pretrained("models/Qwen3-0.6B", dtype=torch.bfloat16,
                                              local_files_only=True)
    model = vlm.MedicalVLM(lm,args.tokens).cuda().eval()
    ckpt = torch.load(args.checkpoint or f"checkpoints/aligned-{args.tokens}.pt",map_location="cpu",weights_only=True)
    vlm.load_alignment(model, ckpt)
    vision, processor = vlm.load_vision("models/medsiglip-448","cuda")
    prompt = tok.apply_chat_template([{"role":"user","content":"Describe the radiological findings in this image."}],
                                     enable_thinking=False,add_generation_prompt=True,return_tensors="pt").cuda()
    def predict(group):
        images = []
        for row in group:
            with Image.open(args.manifest.parent / row["image"]) as im:
                images.append(im.convert("RGB"))
        pixels = processor(images=images,return_tensors="pt").pixel_values.cuda()
        patches = vision(pixels).last_hidden_state.half()
        emb = model.prefix(patches,prompt.expand(len(group),-1))
        ids = lm.generate(inputs_embeds=emb,attention_mask=torch.ones(emb.shape[:2],dtype=torch.long,device="cuda"),
                          do_sample=False,max_new_tokens=128,use_cache=True)
        predictions = tok.batch_decode(ids,skip_special_tokens=True)
        lengths = []
        for seq in ids.tolist():
            lengths.append(seq.index(tok.eos_token_id)+1 if tok.eos_token_id in seq else len(seq))
        return predictions, lengths
    start = 0
    with pending.open("w") as out:
        with (previous if previous.exists() else Path("/dev/null")).open() as source:
            for line in source:
                if not line.endswith("\n"):
                    break
                r = json.loads(line)
                if any(r[k] != v for k,v in rows[start].items()):
                    raise ValueError("Existing caption prefix does not match the manifest")
                out.write(line)
                start += 1
        metrics.summary["preserved_serial_captions"] = start
        metrics.save()
        batch_size = 16
        while start < len(rows):
            # Keep the first 512 captions comparable across checkpoints for latency.
            if start == 512 and args.tokens == 256:
                batch_size = 64
                torch.set_num_threads(2)
            group = rows[start:start+batch_size]
            tick = time.perf_counter()
            try:
                predictions, lengths = predict(group)
            except torch.OutOfMemoryError:
                if batch_size == 1:
                    raise
                batch_size //= 2
                continue
            for row, pred in zip(group,predictions):
                pred = pred.strip()
                print(json.dumps(dict(row,prediction=pred,
                      exact_match=pred.casefold()==row["answer"].strip().casefold())),file=out)
            out.flush()
            metrics.rows += len(group)
            metrics.tokens += len(group)*(args.tokens+prompt.shape[1])+sum(lengths)
            start += len(group)
            print(json.dumps(dict(completed=start,batch=len(group),
                                  captions_per_s=len(group)/(time.perf_counter()-tick))),
                  file=metrics.steps)
    results = [json.loads(x) for x in pending.read_text().splitlines()]
    assert len(results)==len(rows)
    scores = {"examples":len(rows)}
    for metric in (BLEU(),CHRF()):
        score = metric.corpus_score([r["prediction"] for r in results],[[r["answer"] for r in results]])
        scores[score.name] = dict(score=score.score,signature=str(metric.get_signature()))
    pending.replace(output)
    dest = args.out / f"caption-metrics-{args.label}.json"
    dest.with_suffix(".tmp").write_text(json.dumps(scores,indent=2))
    dest.with_suffix(".tmp").replace(dest)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokens", type=int, default=1024)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--out", type=Path, default=Path("predictions"))
    p.add_argument("--metrics-dir", type=Path, default=Path("runs"))
    p.add_argument("--label")
    args = p.parse_args()
    args.label = args.label or str(args.tokens)
    args.manifest = Path("datasets/roco/test.jsonl")
    args.stage = "batched-caption"
    args.out.mkdir(parents=True, exist_ok=True)
    with RunMetrics(args) as metrics:
        run(args,metrics)
