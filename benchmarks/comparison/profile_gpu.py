"""Batch-one profiling. All times include image preprocessing and host transfers."""
import ctypes
import json
import os
import random
import statistics
import time
from pathlib import Path

import psutil
import torch
from PIL import Image


def cache_bytes(cache):
    """Deduplicate tensor backing stores, including sliding and recurrent cache states."""
    seen, storage = set(), {}
    def walk(x):
        if id(x) in seen: return
        seen.add(id(x))
        if torch.is_tensor(x):
            s=x.untyped_storage()
            storage[(str(x.device),s.data_ptr())]=s.nbytes()
        elif isinstance(x,(tuple,list,dict)):
            for y in (x.values() if isinstance(x,dict) else x): walk(y)
        elif hasattr(x,"__dict__") and not isinstance(x,torch.nn.Module):
            for y in vars(x).values(): walk(y)
    walk(cache)
    return sum(storage.values())


class Timing:
    def __init__(self):
        self.first=None
        self.n=0
        self.prefill=None

    def put(self,ids):
        if self.prefill is None:
            self.prefill=ids.numel()
            return
        if self.first is None:self.first=time.perf_counter()
        self.n+=ids.numel()

    def end(self):pass


def energy_meter():
    try:
        lib=ctypes.CDLL("libnvidia-ml.so.1")
        device=ctypes.c_void_p()
        assert lib.nvmlInit_v2()==0 and lib.nvmlDeviceGetHandleByIndex_v2(0,ctypes.byref(device))==0
        def read():
            value=ctypes.c_ulonglong()
            if lib.nvmlDeviceGetTotalEnergyConsumption(device,ctypes.byref(value))==0:
                return value.value/1000
        return read
    except (OSError,AttributeError,AssertionError):
        return lambda:None


def profile(predict,lm,modules,data,rows,dest):
    rng=random.Random(42)
    probes=[]
    for source in ("vqa","slake","pathvqa"):
        pool=[r for r in rows if (r["source"]==source or source=="pathvqa" and r["source"]=="path-lesion")]
        probes.extend(rng.sample(pool,10))
    def run(r):
        with Image.open(data/r["image"]) as f:im=f.convert("RGB")
        return predict([(im,r["question"])])
    run(probes[0])
    torch.cuda.synchronize()
    resident=torch.cuda.memory_allocated()
    ptrs={p.untyped_storage().data_ptr():p.untyped_storage().nbytes() for m in modules for p in m.parameters()}
    energy=energy_meter()
    raw=[]
    generate=lm.generate
    for r in probes:
        timing=Timing()
        state={}
        def collect(_,args,kwargs,output):
            cache=getattr(output,"past_key_values",None)
            if cache is not None:state["cache"]=cache
            if "context" not in state:
                for key in ("inputs_embeds","input_ids"):
                    x=kwargs.get(key)
                    if x is not None:state["context"]=x.shape[1];break
        handle=lm.register_forward_hook(collect,with_kwargs=True)
        lm.generate=lambda *args,**kw:generate(*args,**kw,streamer=timing)
        torch.cuda.reset_peak_memory_stats()
        e=energy(); start=time.perf_counter()
        try:run(r);torch.cuda.synchronize();end=time.perf_counter()
        finally:
            handle.remove()
            lm.generate=generate
        energy_end=energy()
        kv=cache_bytes(state.pop("cache",None))
        raw.append(dict(image=r["key"],question=r["question"],source=r["source"],context_tokens=state.get("context"),
                        generated_tokens=timing.n,seconds=end-start,ttft_s=timing.first-start if timing.first else None,
                        decode_s=end-timing.first if timing.first else None,cache_storage_bytes=kv or None,
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                        host_rss_bytes=psutil.Process().memory_info().rss,energy_j=energy_end-e if None not in (energy_end,e) else None))
        del state
    (dest/"batch1.jsonl").write_text("".join(json.dumps(x)+"\n" for x in raw))
    def quant(k,q):return float(torch.tensor([r[k] for r in raw if r[k] is not None],dtype=torch.float64).quantile(q))
    seconds=sum(r["seconds"] for r in raw)
    summary=dict(batch=1,questions=len(raw),resident_allocated_bytes=resident,parameter_storage_bytes=sum(ptrs.values()),
                 p50_latency_s=quant("seconds",.5),p95_latency_s=quant("seconds",.95),
                 p50_ttft_s=quant("ttft_s",.5),p95_ttft_s=quant("ttft_s",.95),
                 questions_per_s=len(raw)/seconds,generated_tokens_per_s=sum(r["generated_tokens"] for r in raw)/seconds,
                 decode_tokens_per_s=sum(max(0,r["generated_tokens"]-1) for r in raw)/sum(r["decode_s"] for r in raw),
                 peak_allocated_bytes=max(r["peak_allocated_bytes"] for r in raw),peak_reserved_bytes=max(r["peak_reserved_bytes"] for r in raw),
                 max_observed_final_cache_bytes=max((r["cache_storage_bytes"] for r in raw if r["cache_storage_bytes"]),default=None),
                 mean_board_j_per_question=statistics.mean(r["energy_j"] for r in raw) if all(r["energy_j"] is not None for r in raw) else None)
    (dest/"efficiency.json").write_text(json.dumps(summary,indent=2))
