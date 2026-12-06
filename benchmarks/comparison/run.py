"""Evaluate one frozen checkpoint on the shared Stage 3 test manifest."""
import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import torch
import transformers
from PIL import Image

MODELS = {
    "wnkh/llava-med-v1.5-mistral-7b-hf": "6bb90191732148f41181232ead642392d4819c12",
    "ZJU-AI4H/Hulu-Med-7B": "8c058d478b781ea8313658d82db8bf040501437d",
    "sabber/tinyMedVlm": "df8585570e6e65fd53316e5c8071e33b71d49ac3",
    "OpenMed/Qwen3.5-2B-MedVL": "9bfe30c4a41211d382b37249d283972547283ea2",
    "OpenMed/Qwen2.5-3B-MedVL": "6370f5828f259d64a850d7bad0b423770583a66c",
    "google/medgemma-4b-it": "290cda5eeccbee130f987c4ad74a59ae6f196408",
    "google/medgemma-1.5-4b-it": "91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b",
    "google/medgemma-2-E4B-it": "394ee9f08c07a240872abc64a7b63e0bb8cbc13b"
}


def predictor(name):
    revision = MODELS[name]
    if name == "sabber/tinyMedVlm":
        from tinymedvlm import TinyMedVLM
        model = TinyMedVLM(revision=revision)
        def predict_tiny(group):
            if len(group) == 1:
                return [model.answer(*group[0], max_new_tokens=64)]
            images, questions = zip(*group)
            pixels = model.processor(images=list(images), return_tensors="pt").pixel_values.to(model.device)
            patches = model.vision(pixels).last_hidden_state.half()
            prompts = model.tok.apply_chat_template(
                [[dict(role="user", content=q)] for q in questions],
                enable_thinking=False, add_generation_prompt=True)
            embeddings = [model.model.prefix(patch[None], torch.tensor([ids], device=model.device))[0]
                          for patch, ids in zip(patches, prompts)]
            padded = torch.nn.utils.rnn.pad_sequence(embeddings, batch_first=True, padding_side="left")
            lengths = torch.tensor([len(e) for e in embeddings], device=model.device)
            mask = torch.arange(padded.shape[1], device=model.device) >= padded.shape[1] - lengths[:, None]
            ids = model.model.language.generate(inputs_embeds=padded, attention_mask=mask.long(),
                                                do_sample=False, num_beams=1, max_new_tokens=64)
            return model.tok.batch_decode(ids, skip_special_tokens=True)
        return predict_tiny, model.model.language, [model.model, model.vision]
    from huggingface_hub import snapshot_download
    path = snapshot_download(name, revision=revision, local_files_only=True)
    if name == "ZJU-AI4H/Hulu-Med-7B":
        processor = transformers.AutoProcessor.from_pretrained(path, trust_remote_code=True)
        model = transformers.AutoModelForCausalLM.from_pretrained(
            path, trust_remote_code=True, torch_dtype=torch.bfloat16,
            attn_implementation="sdpa", device_map="cuda").eval()
        tokenizer = processor.tokenizer
        tokenizer.padding_side = "left"

        def predict_hulu(group):
            samples = []
            for image, question in group:
                chat = [dict(role="user", content=[dict(type="image"), dict(type="text", text=question)])]
                samples.append(processor(conversation=chat, images=[("image", image)],
                                         add_system_prompt=True, add_generation_prompt=True, return_tensors="pt"))
            inputs = tokenizer.pad([dict(input_ids=s.input_ids[0].tolist()) for s in samples],
                                   padding=True, return_tensors="pt").to("cuda")
            for key in ("pixel_values", "grid_sizes", "merge_sizes"):
                inputs[key] = torch.cat([s[key] for s in samples]).to("cuda")
            inputs["pixel_values"] = inputs["pixel_values"].bfloat16()
            ids = model.generate(**inputs, modals=["image"] * len(group), do_sample=False,
                                 num_beams=1, max_new_tokens=64, use_cache=True)
            return processor.batch_decode(ids, skip_special_tokens=True, use_think=False)
        return predict_hulu, model, [model]
    processor = transformers.AutoProcessor.from_pretrained(path)
    processor.tokenizer.padding_side = "left"
    cls = transformers.AutoModelForMultimodalLM if "medgemma-2-" in name else transformers.AutoModelForImageTextToText
    model = cls.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda").eval()

    if name.startswith("wnkh/llava-med"):
        processor.patch_size = model.config.vision_config.patch_size
        processor.vision_feature_select_strategy = model.config.vision_feature_select_strategy
        processor.num_additional_image_tokens = 1  # CLIP class token

    def predict(group):
        if name.startswith("wnkh/llava-med"):
            prompts = [processor.apply_chat_template(
                [dict(role="user", content="<image>\n" + question)], tokenize=False)
                for _, question in group]
            inputs = processor(text=prompts, images=[im for im, _ in group], padding=True,
                               add_special_tokens=False, return_tensors="pt").to("cuda", torch.bfloat16)
        else:
            chats = [[dict(role="user",content=[dict(type="image",image=im),dict(type="text",text=q)])] for im,q in group]
            inputs = processor.apply_chat_template(chats, tokenize=True, add_generation_prompt=True,
                        enable_thinking=False, return_tensors="pt", return_dict=True, padding=True).to("cuda",torch.bfloat16)
        tokens = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=64)
        return processor.batch_decode(tokens[:,inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return predict, model, [model]


def accuracy(rows):
    counts = {}
    for r in rows:
        name = r["source"] if not r["source"].startswith("path") else "pathvqa"
        for group in ("overall", r["type"]):
            v = counts.setdefault(name,{}).setdefault(group, [0,0])
            v[0] += r["correct"]
            v[1] += 1
    return {n:{k:dict(correct=h, questions=t, accuracy=h/t) for k,(h,t) in g.items()} for n,g in counts.items()}


@torch.inference_mode()
def run(args):
    data = args.data
    rows = list(map(json.loads,(data/"test.jsonl").open()))
    assert len(rows)==7547
    train = {r["key"] for r in map(json.loads,(data/"train.jsonl").open())}
    assert not train.intersection(r["key"] for r in rows)
    predict,lm,modules = predictor(args.model)
    dest = args.out/args.model.split("/")[1]
    dest.mkdir(parents=True,exist_ok=True)
    config = dict(model=args.model,revision=MODELS[args.model],test_sha256=hashlib.sha256((data/"test.jsonl").read_bytes()).hexdigest(),
                  torch=torch.__version__,transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),
                  prompt="verbatim question",decoding="greedy; 64 new tokens; thinking disabled", normalization="strip and casefold",
                  sft_train_image_overlap=0, closed_definition="reference is yes or no", count_by_source=dict(Counter(r["source"] for r in rows)))
    (dest/"config.json").write_text(json.dumps(config,indent=2))
    def generate(batch):
        group=[]
        for r in batch:
            with Image.open(data/r["image"]) as im: group.append((im.convert("RGB"),r["question"]))
        return predict(group)
    from profile_gpu import profile
    if not (dest/"efficiency.json").exists():
        profile(predict,lm,modules,data,rows,dest)
    p=dest/"predictions.jsonl"
    done=list(map(json.loads,p.open())) if p.exists() else []
    for i,r in enumerate(done):
        assert (r["key"],r["question"],r["answer"])==(rows[i]["key"],rows[i]["question"],rows[i]["answer"])
    start=len(done);size=args.batch
    candidates = sorted({max(1, size//2), size, size*2, size*4}) if args.auto_batch else [size]
    next_probe = start
    rates = {}
    observations = []
    probing = False
    with p.open("a",buffering=1) as f:
        while start<len(rows):
            if args.auto_batch and start >= next_probe:
                rates.clear()
                observations.clear()
                size = candidates[0]
                probing = True
                next_probe = start + 2048
            batch=rows[start:start+size]
            began = time.perf_counter()
            try: answers=generate(batch)
            except torch.OutOfMemoryError:
                if size==1:raise
                candidates = [n for n in candidates if n < size] or [max(1, size//2)]
                size = max(candidates, key=lambda n: rates.get(n, 0))
                probing = False
                print(f"Memory limit at row {start}, retrying batch {size}", flush=True)
                continue
            for r,a in zip(batch,answers,strict=True):
                ref=r["answer"].strip().casefold()
                out=dict(r,prediction=a.strip(),correct=a.strip().casefold()==ref,type="closed" if ref in ("yes","no") else "open")
                print(json.dumps(out),file=f)
                done.append(out)
            start+=len(batch)
            if probing and len(batch) == size:
                observations.append(time.perf_counter() - began)
                if len(observations) == 3:
                    rates[size] = 3 * size / sum(observations)
                    print(f"Batch {size}: {rates[size]:.2f} questions/s at row {start}", flush=True)
                    observations.clear()
                    larger = [n for n in candidates if n > size]
                    if larger:
                        size = larger[0]
                    else:
                        size = max(rates, key=rates.get)
                        probing = False
                        print(f"Selected batch {size} at row {start}", flush=True)
    (dest/"scores.json").write_text(json.dumps(accuracy(done),indent=2))
    print("Completed",args.model,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("model",choices=MODELS)
    parser.add_argument("--data",type=Path,default=Path("/workspace/tinyMedVlm/stage3/data"))
    parser.add_argument("--out",type=Path,default=Path("/workspace/comparison"))
    parser.add_argument("--batch",type=int,default=16)
    parser.add_argument("--auto-batch", action="store_true")
    run(parser.parse_args())
