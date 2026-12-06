"""Matched Stage 2 arms. Only each arm's linear projector is optimized."""
import json
import random
import sys
import time
from importlib import import_module
from pathlib import Path

import torch
from PIL import Image
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE=Path(__file__).resolve().parent
S1=HERE.parent/"stage1"
sys.path.insert(0,str(S1/"scripts"))
vlm=import_module("03_vlm")
ROOT=S1/"datasets/roco"
OUT=HERE/"results"
OUT.mkdir(exist_ok=True)
ARMS=("A","B","C")
MARGIN, WEIGHT = 0.1, 0.25


def read(p): return [json.loads(x) for x in p.read_text().splitlines()]

def save(obj,path):
    tmp=path.with_suffix(".tmp")
    torch.save(obj,tmp)
    tmp.replace(path)


class Engine:
    def __init__(self):
        path=S1/"models/Qwen3-0.6B"
        self.tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
        self.lm=AutoModelForCausalLM.from_pretrained(path,dtype=torch.bfloat16,local_files_only=True).cuda().eval().requires_grad_(False)
        ck=torch.load(S1/"checkpoints/aligned-256.pt",map_location="cpu",weights_only=True)
        self.models={}
        for arm in ("S1",*ARMS):
            m=vlm.MedicalVLM(self.lm,256).cuda().eval()
            m.projector.load_state_dict(ck["projector"])
            self.models[arm]=m
        self.vision,self.proc=vlm.load_vision(S1/"models/medsiglip-448","cuda")
        self.prompt=self.tok.apply_chat_template([dict(role="user",content="Describe the radiological findings in this image.")],
            enable_thinking=False,add_generation_prompt=True)
        self.ids={}
    @torch.no_grad()
    def pixels(self,paths):
        images=[]
        for path in paths:
            with Image.open(path) as im: images.append(im.convert("RGB"))
        x=self.proc(images=images,return_tensors="pt").pixel_values.cuda()
        return self.vision(x).last_hidden_state.half()
    @torch.no_grad()
    def features(self,names,root=ROOT):
        found={}; missing=[]
        for name in dict.fromkeys(names):
            cache=root/"patches"/(Path(name).stem+".pt")
            if cache.exists():
                found[name]=torch.load(cache,weights_only=True)[0]
            else: missing.append(name)
        for i in range(0,len(missing),4):
            group=missing[i:i+4]
            found.update(zip(group,self.pixels([root/n for n in group]).cpu()))
        return torch.stack([found[n] for n in names]).cuda()
    def targets(self,text):
        if text not in self.ids:self.ids[text]=self.tok.encode(text,add_special_tokens=False)+[self.tok.eos_token_id]
        return self.ids[text]
    def losses(self,arm,patches,texts):
        answers=[self.targets(t) for t in texts]
        length=max(map(len,answers))
        ids=torch.tensor([self.prompt+a+[0]*(length-len(a)) for a in answers],device="cuda")
        labels=torch.tensor([a+[-100]*(length-len(a)) for a in answers],device="cuda")
        emb=self.models[arm].prefix(patches,ids)
        h=self.lm.model(inputs_embeds=emb,use_cache=False).last_hidden_state
        start=256+len(self.prompt)-1
        valid=labels!=-100
        token_states=h[:,start:start+length][valid]
        target=labels[valid]
        def token_loss(states,ids):
            return torch.nn.functional.cross_entropy(self.lm.lm_head(states).float(),ids,reduction="none")
        losses=[]
        for states,ids in zip(token_states.split(128),target.split(128)):
            losses.append(checkpoint(token_loss,states,ids,use_reentrant=False) if torch.is_grad_enabled()
                          else token_loss(states,ids))
        result=h.new_zeros(len(texts),dtype=torch.float32)
        return result.index_add(0,valid.nonzero()[:,0],torch.cat(losses)),valid.sum(1)


def train():
    torch.manual_seed(42)
    eng=Engine()
    rows=read(ROOT/"train.jsonl")
    random.Random(42).shuffle(rows)
    val=random.Random(42).sample(read(ROOT/"validation.jsonl"),512)
    hard=read(HERE/"pairs/train-silver.jsonl")
    randoms={r["pair_id"]:r for r in read(HERE/"pairs/train-random-controls.jsonl")}
    pairs={(r["image"],r["caption"]):(randoms[r["pair_id"]]["negative_image"],r["negative_image"]) for r in hard}
    opt={a:torch.optim.AdamW(eng.models[a].projector.parameters(),lr=1e-5) for a in ARMS}
    statefile=OUT/"resume.pt"
    best={a:float("inf") for a in ARMS}
    offset=misses=0
    if statefile.exists():
        ck=torch.load(statefile,weights_only=True)
        offset,best,misses=ck["offset"],ck["best"],ck["misses"]
        for a in ARMS:
            eng.models[a].projector.load_state_dict(ck[a][0]);opt[a].load_state_dict(ck[a][1])
    with (OUT/"train.jsonl").open("a",buffering=1) as log:
        for start in range(offset,len(rows),8):
            group=rows[start:start+8]
            total=sum(len(eng.targets(r["answer"])) for r in group)
            matched=sum((r["image"],r["answer"]) in pairs for r in group)
            values={a:[0.,0.] for a in ARMS}
            for o in opt.values():o.zero_grad(set_to_none=True)
            tick=time.perf_counter()
            for i in range(0,len(group),4):
                chunk=group[i:i+4]
                texts=[r["answer"] for r in chunk]
                x=eng.features([r["image"] for r in chunk])
                inds=[j for j,r in enumerate(chunk) if (r["image"],r["answer"]) in pairs]
                for a in ARMS:
                    sums,counts=eng.losses(a,x,texts)
                    cap=sums.sum()/total
                    h=cap.new_zeros(())
                    if inds and a!="A":
                        names=[pairs[(chunk[j]["image"],texts[j])][0 if a=="B" else 1] for j in inds]
                        ns,nc=eng.losses(a,eng.features(names),[texts[j] for j in inds])
                        h=(MARGIN+sums[inds]/counts[inds]-ns/nc).relu().sum()/matched
                    (cap+WEIGHT*h).backward()
                    values[a][0]+=cap.item(); values[a][1]+=h.item()
            for a in ARMS:opt[a].step()
            end=start+len(group)
            rec=dict(step=start//8+1,examples=end,grounding_examples=matched,caption_and_margin_loss=values,
                     duration_s=time.perf_counter()-tick,peak_cuda_bytes=torch.cuda.max_memory_allocated())
            if start==0 or end%2000==0 or end==len(rows):
                accum={a:0. for a in ARMS}; tokens=0
                with torch.inference_mode():
                    for i in range(0,len(val),8):
                        chunk=val[i:i+8]; texts=[r["answer"] for r in chunk]
                        x=eng.features([r["image"] for r in chunk])
                        for a in ARMS:
                            sums,counts=eng.losses(a,x,texts);accum[a]+=sums.sum().item()
                        tokens+=counts.sum().item()
                losses={a:v/tokens for a,v in accum.items()}
                rec["validation_loss"]=losses
                misses=0 if losses["A"]<best["A"] else misses+1
                for a in ARMS:
                    if losses[a]<best[a]:
                        best[a]=losses[a]
                        save(dict(projector=eng.models[a].projector.state_dict(),step=rec["step"],tokens=256,
                                  validation_loss=best[a]),OUT/f"best-{a}.pt")
                save(dict(offset=end,best=best,misses=misses,**{a:(eng.models[a].projector.state_dict(),opt[a].state_dict()) for a in ARMS}),statefile)
            print(json.dumps(rec),file=log)
            if misses>=3:break
    (OUT/"trained.json").write_text(json.dumps(dict(best=best,examples=end,matched_train_pool=len(pairs)),indent=2))


if __name__=="__main__": train()
