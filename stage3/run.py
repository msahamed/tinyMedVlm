"""Stage 3: prepare instruction data, train alignment/control, then fine-tune on QA."""
import argparse
import hashlib
import json
import random
import numpy as np
import re
import sys
import subprocess
import time
from importlib import import_module
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"stage2"))
from pilot import Engine, ROOT, S1, read, save
from run_metrics import RunMetrics
OUT = HERE/"results"
OUT.mkdir(exist_ok=True)
DATA = HERE/"data"
LESION = re.compile(r"\b(lesions?|nodules?|mass(?:es)?|tumou?rs?|neoplasms?|carcinomas?|cysts?|metasta(?:ses|sis))\b", re.I)


def prepare():
    data = {s:[] for s in ("train","validation","test")}
    (DATA/"images").mkdir(parents=True,exist_ok=True)
    for split in ("train","test"):
        for r in read(S1/f"data/vqa/{split}.jsonl"):
            key=Path(r["image"]).stem
            dest="validation" if split=="train" and int(key[8:16],16)%10==0 else split
            target=DATA/r["image"]
            if not target.exists():target.symlink_to(S1/"data/vqa"/r["image"])
            data[dest].append(dict(r,source="vqa",key=key))
    repos=[("slake","thienvok4/SLAKE-vqa-english","a466dfa9398ccecf277dc594da1df539531ca33d"),
           ("pathvqa","flaviagiammarino/path-vqa","1685832883334b5bb5beaf4e4b333fdeecaa4ad9")]
    for name,repo,revision in repos:
        for split in data:
            for r in load_dataset(repo,revision=revision,split=split,streaming=True):
                source="path-lesion" if name=="pathvqa" and LESION.search(r["question"]) else name
                im=r["image"].convert("RGB")
                key=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
                path=Path("images")/(key+".png")
                if not (DATA/path).exists(): im.save(DATA/path)
                data[split].append(dict(image=str(path),key=key,source=source,question=r["question"],answer=r["answer"]))
    # Also protect every existing SLAKE test image under its decoded-image ID.
    reserved={Path(r["image"]).stem for r in read(S1/"data/slake/test.jsonl")}
    held=set()
    for split in ("test","validation","train"):
        seen=set()
        kept=[]
        for r in data[split]:
            identity=(r["key"],r["question"].casefold().strip(),r["answer"].casefold().strip())
            if r["key"] in held or identity in seen: continue
            kept.append(r); seen.add(identity)
        held.update(r["key"] for r in kept)
        if split=="test": held.update(reserved)
        dest=DATA/f"{split}.jsonl"
        dest.with_suffix(".tmp").write_text("".join(json.dumps(r)+"\n" for r in kept))
        dest.with_suffix(".tmp").replace(dest)
        print(split,{src:sum(r["source"]==src for r in kept) for src in ("vqa","slake","pathvqa","path-lesion")},flush=True)


def train(stage, arm, metrics):
    torch.manual_seed(42)
    e=Engine()
    m=e.models["A"]
    path=HERE.parent/f"stage2/results/best-{arm}.pt"
    m.projector.load_state_dict(torch.load(path,weights_only=True)["projector"])
    sft=stage=="sft"
    adapter=stage!="control"
    config=dict(r=16,lora_alpha=32,lora_dropout=.05,target_modules=["q_proj","k_proj","v_proj","o_proj"])
    if adapter:
        e.lm.model=get_peft_model(e.lm.model,LoraConfig(**config))
    if sft:
        chosen=json.loads((OUT/"alignment-selection.json").read_text())["checkpoint"]
        ck=torch.load(OUT/f"{chosen}.pt",weights_only=True)
        assert ck["source_arm"]==arm
        m.projector.load_state_dict(ck["projector"])
        set_peft_model_state_dict(e.lm.model,ck["lora"])
    params=[p for p in m.parameters() if p.requires_grad]
    assert all("projector" in n or "lora_" in n for n,p in m.named_parameters() if p.requires_grad)
    opt=torch.optim.AdamW(params,lr=1e-5)
    rows=read((DATA if sft else ROOT)/"train.jsonl")
    random.Random(42).shuffle(rows)
    valid=read((DATA if sft else ROOT)/"validation.jsonl")
    valid=random.Random(42).sample(valid,min(512,len(valid)))
    if arm!="A": raise ValueError("This caption-only protocol uses validation-selected arm A")
    def batches(group):
        if sft:
            for r in group:
                e.prompt=e.tok.apply_chat_template([dict(role="user",content=r["question"])],enable_thinking=False,add_generation_prompt=True)
                root=S1/"data/vqa" if r["source"]=="vqa" else DATA
                yield [r],e.features([r["image"]],root)
        else:
            for i in range(0,len(group),4):
                chunk=group[i:i+4]
                yield chunk,e.features([r["image"] for r in chunk])
    latest=OUT/f"{stage}-latest.pt"
    offset=0
    best=float("inf")
    misses=0
    end_limit=len(rows)
    if stage=="align":
        end_limit=json.loads((OUT/"control-done.json").read_text())["examples"]
    resume=latest
    if stage=="extend":
        matched=json.loads((OUT/"align-done.json").read_text())["examples"]
        next_epoch=rows.copy()
        random.Random(43).shuffle(next_epoch)
        end_limit=2*len(rows)
        rows=rows+next_epoch
        if not latest.exists(): resume=OUT/"align-latest.pt"
    if resume.exists():
        state=torch.load(resume,weights_only=True)
        assert state["source_arm"]==arm
        m.projector.load_state_dict(state["projector"])
        if adapter:set_peft_model_state_dict(e.lm.model,state["lora"])
        opt.load_state_dict(state["opt"])
        torch.cuda.set_rng_state(state["rng"].cpu())
        offset,best,misses=state["examples"],state["best"],state["misses"]
    if stage=="extend" and resume!=latest:
        assert offset==matched
        save(torch.load(OUT/"align.pt",weights_only=True),OUT/"extend.pt")
        misses=0
    state_step=state["step"] if resume.exists() else 0
    end=offset
    for start in range(offset,end_limit,8):
        tick=time.perf_counter()
        group=rows[start:min(start+8,end_limit)]
        token_count=sum(len(e.targets(r["answer"])) for r in group)
        opt.zero_grad(set_to_none=True)
        cap=0.
        if adapter:e.lm.model.train()
        for chunk,features in batches(group):
            texts=[r["answer"] for r in chunk]
            sums,_=e.losses("A",features,texts)
            loss=sums.sum()/token_count
            cap+=loss.item()
            loss.backward()
        opt.step()
        end=start+len(group); step=(state_step+(start-offset)//8+1)
        elapsed=time.perf_counter()-tick
        metrics.rows+=len(group)
        metrics.tokens+=token_count
        record=dict(step=step,examples=end,train_caption_loss=cap,duration_s=elapsed,
                    examples_per_s=len(group)/elapsed,answer_tokens_per_s=token_count/elapsed)
        if step==1 or step%(50 if sft else 250)==0 or end==end_limit:
            e.lm.eval()
            total=tokens=0
            with torch.inference_mode():
                for chunk,features in batches(valid):
                    s,c=e.losses("A",features,[r["answer"] for r in chunk])
                    total+=s.sum().item();tokens+=c.sum().item()
            val=total/tokens
            record["validation_loss"]=val
            misses=0 if val<best else misses+1
            state=dict(tokens=256,step=step,source_arm=arm,projector=m.projector.state_dict(),
                       lora_config=config,lora=get_peft_model_state_dict(e.lm.model) if adapter else {},
                       validation_loss=val)
            if val<best:
                best=val
                save(state,OUT/f"{stage}.pt")
            save(dict(state,opt=opt.state_dict(),rng=torch.cuda.get_rng_state(),examples=end,best=best,misses=misses),latest)
        print(json.dumps(record),file=metrics.steps)
        if stage not in ("align","extend") and misses>=3:break
    (OUT/f"{stage}-done.json").write_text(json.dumps(dict(examples=end,best_validation_loss=best)))

def evaluate(stage):
    if not stage: raise ValueError("Choose the checkpoint to evaluate")
    ck=OUT/f"{stage}.pt"
    metrics=OUT/"metrics"/stage
    def call(script,args,stream=None):
        subprocess.run([sys.executable,str(S1/"scripts"/script),*map(str,args)],cwd=S1,stdout=stream,check=True)
    for split in ("validation","test"):
        for source in (ROOT/f"{split}-lesion-negative-pairs.jsonl", HERE.parent/f"stage2/pairs/{split}-silver.jsonl"):
            if not list(metrics.glob(f"*paired-loss-{source.stem}-256/pair-losses.jsonl")):
                call("09_pair_loss.py",[source,"--tokens",256,"--checkpoint",ck,"--data-root",ROOT,"--metrics-dir",metrics])
    grounding={}
    for path in sorted(metrics.glob("*paired-loss*/pair-losses.jsonl")):
        pairs=read(path)
        groups={"overall":pairs, **{label:[r for r in pairs if re.search(pattern,r["caption"],re.I)]
                               for label,pattern in (("lesion",r"\blesions?\b"),("nodule",r"\bnodules?\b"))}}
        grounding[path.parent.name.split("paired-loss-")[-1]]={
            label:import_module("09_pair_loss").summarize(rows) if rows else {"pairs":0}
            for label,rows in groups.items()}
    (OUT/f"{stage}-grounding.json").write_text(json.dumps(grounding,indent=2))
    target=OUT/f"{stage}-qa.jsonl"
    if not target.exists():
        with target.with_suffix(".tmp").open("w") as f:
            call("05_experiment.py",["evaluate",DATA/"test.jsonl","--cache-missing","--tokens",256,
                                    "--checkpoint",ck,"--metrics-dir",metrics],f)
        target.with_suffix(".tmp").replace(target)
    rows=read(target)
    scores={s:np.mean([r["exact_match"] for r in rows if r["source"]==s]) for s in sorted({r["source"] for r in rows})}
    (OUT/f"{stage}-qa-scores.json").write_text(json.dumps(scores,indent=2))
    if stage=="extend":
        baseline="align"
        def validation(label):
            loss=torch.load(OUT/f"{label}.pt",map_location="cpu",weights_only=True)["validation_loss"]
            groups=json.loads((OUT/f"{label}-grounding.json").read_text())
            history=groups["validation-lesion-negative-pairs-256"]
            silver=groups["validation-silver-256"]["overall"]
            return dict(loss=loss,preference=silver["correct_lower_fraction"],
                        lesion_gap=history["lesion"]["delta_loss"],nodule_gap=history["nodule"]["delta_loss"])
        a,b=validation(baseline),validation(stage)
        use=b["loss"]<a["loss"] and all(b[k]>=a[k] for k in ("preference","lesion_gap","nodule_gap"))
        (OUT/"alignment-selection.json").write_text(json.dumps(dict(checkpoint=stage if use else baseline,
                align=a,extend=b),indent=2))
        # Both checkpoints finish grounding and QA before the longer caption evaluation.
        captions=OUT/"captions"
        for label in ("control","align","extend"):
            if not (captions/f"caption-metrics-{label}.json").exists():
                call("10_batch_captions.py",["--tokens",256,"--checkpoint",OUT/f"{label}.pt",
                    "--out",captions,"--label",label,"--metrics-dir",OUT/"metrics"/label])
        call("11_caption_quality.py",["--labels","control","align","extend","--predictions",captions,
                                      "--out",OUT/"caption-quality"])


def select():
    root=HERE.parent/"stage2/results"
    losses=json.loads((root/"trained.json").read_text())["best"]
    outcomes={}
    for arm in ("A","B","C"):
        path,=(root/"metrics"/arm).glob("*paired-loss-validation-silver-256/pair-losses.jsonl")
        rows=read(path)
        outcomes[arm]={(r["image"],r["negative_image"],r["caption"]):int(r["delta_loss"]>0) for r in rows}
    keys=sorted(outcomes["A"])
    assert all(set(v)==set(keys) for v in outcomes.values())
    # The provisional validation set contains one pairing per target image.
    assert len({k[0] for k in keys})==len(keys)
    sample=np.random.default_rng(42).integers(len(keys),size=(4000,len(keys)))
    result={}
    selected="A"
    for arm in outcomes:
        hit=np.array([outcomes[arm][k] for k in keys])
        delta=hit-np.array([outcomes["A"][k] for k in keys])
        low,high=np.quantile(delta[sample].mean(1),[.025,.975])
        result[arm]=dict(preference=hit.mean(),difference_ci=[low,high],caption_val_loss=losses[arm])
        if low>0 and losses[arm]<=losses["A"]+.01 and hit.mean()>result[selected]["preference"]:
            selected=arm
    (OUT/"selection.json").write_text(json.dumps(dict(arm=selected,validation=result),indent=2))
    print(selected)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["prepare","select","control","align","extend","sft","evaluate"])
    p.add_argument("--checkpoint", choices=["control","align","extend","sft"])
    a=p.parse_args()
    if a.stage=="prepare":prepare()
    elif a.stage=="select":select()
    elif a.stage=="evaluate":
        if a.checkpoint=="align" and not (OUT/"extend-done.json").exists():
            subprocess.run([sys.executable,__file__,"extend"],check=True)
        evaluate(a.checkpoint)
        if a.checkpoint=="align":evaluate("extend")
    else:
        a.manifest=(DATA if a.stage=="sft" else ROOT)/"train.jsonl"
        a.metrics_dir=OUT/"metrics"/"training"
        a.tokens=256
        with RunMetrics(a) as metrics:
            train(a.stage,json.loads((OUT/"selection.json").read_text())["arm"],metrics)
