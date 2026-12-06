"""Compare matched budgets on held-out ROCO swaps. Bootstrap target images together."""
import csv
import itertools
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

out = Path("analysis")
out.mkdir(exist_ok=True)
arms = np.array([256,512,1024])
patterns = {"Lesion term":r"lesions?", "Nodule term":r"nodules?",
            "Tumor or named neoplasm":r"tumou?rs?|neoplasms?|carcinomas?|adenomas?|meningiomas?|gliomas?|lymphomas?|h[ae]+mangiomas?|melanomas?|schwannomas?|sarcomas?|lipomas?|metasta(?:sis|ses)"}
# Caption-reviewed largest stated lesion dimension in mm; exclude indirect measurements.
small = {"2f98714283":9,"ef0b80cb83":4,"aadc47b0a8":5,"623b97d2ad":10,
         "4918ed29b4":5.3,"f6ffd1e159":7,"ca7c8371eb":10,"ba90c796d2":7,
         "6aa9567284":8.8,"aa838c6cb4":4,"cfdae56f70":3.7,"375fb212c6":6,
         "473362dc7a":5,"b22fd50f31":6,"16522d4469":10,"8634ad89fc":8.6,"2737a98a14":10}
tables, contrasts, routing = [], [], []
learned = {}
for split in ("validation","test"):
    frames = []
    for n in arms:
        paths = list(Path("runs").glob(f"*paired-loss-{split}-lesion-negative-pairs-{n}/pair-losses.jsonl"))
        assert len(paths)==1
        frames.append(pd.read_json(paths[0],lines=True,precise_float=True))
    data = frames[0]
    keys = ["image","negative_image","caption","target_tokens","type","modality"]
    assert len(data)==6000 and not data.duplicated(["image","negative_image"]).any()
    for other in frames[1:]:
        assert data[keys].equals(other[keys])
    pos,neg = (np.column_stack([f[k] for f in frames]) for k in ("correct_loss","shuffled_loss"))
    gap = neg-pos
    w = data.target_tokens.to_numpy()
    categories = {"Overall":np.ones(len(data),dtype=bool)}
    for name,pattern in patterns.items():
        categories[name]=data.caption.str.contains(r"\b(?:"+pattern+r")\b",case=False).to_numpy()
    for col in ("modality","type"):
        for name in sorted(data[col].unique()):
            categories[name]=(data[col]==name).to_numpy()
    measured=data.image.str[-10:].map(small)
    categories["Explicit size <=10 mm"]=measured.notna().to_numpy()
    data.loc[measured.notna(),["image","caption"]].assign(largest_reported_mm=measured).drop_duplicates().to_csv(out/f"{split}-size-audit.csv",index=False)
    detail=data[keys].copy()
    for j,n in enumerate(arms):
        for name,values in (("positive",pos),("negative",neg),("gap",gap)):
            detail[f"{name}_{n}"]=values[:,j]
    detail["max_gap_budget"]=arms[gap.argmax(1)]
    detail["min_positive_loss_budget"]=arms[pos.argmin(1)]
    for name in patterns:
        detail[name]=categories[name]
    detail.to_csv(out/f"{split}-pair-results.csv.gz",index=False)
    for name,mask in categories.items():
        ids=np.flatnonzero(mask)
        if not len(ids): continue
        weights=w[ids]
        _,groups=np.unique(data.image.to_numpy()[ids],return_inverse=True)
        size=groups.max()+1
        counts=np.bincount(groups)
        totals=np.bincount(groups,weights=weights)
        sample=np.random.default_rng(42).integers(size,size=(2000,size))
        den=totals[sample].sum(1)
        boot=[]
        for j,n in enumerate(arms):
            g=gap[ids,j]
            positive,negative=np.average(pos[ids,j],weights=weights),np.average(neg[ids,j],weights=weights)
            mean=negative-positive
            b=np.bincount(groups,weights=weights*g)[sample].sum(1)/den
            acc=(g>0)
            ab=np.bincount(groups,weights=acc)[sample].sum(1)/counts[sample].sum(1)
            bound=[]
            for values in (pos[ids,j],neg[ids,j]):
                b_loss=np.bincount(groups,weights=weights*values)[sample].sum(1)/den
                bound.extend(np.quantile(b_loss,[.025,.975]))
            lo,hi=np.quantile(b,[.025,.975])
            alo,ahi=np.quantile(ab,[.025,.975])
            tables.append(dict(split=split,category=name,pairs=len(ids),images=size,budget=n,
                positive=positive,negative=negative,positive_lo=bound[0],positive_hi=bound[1],negative_lo=bound[2],negative_hi=bound[3],gap=mean,lo=lo,hi=hi,accuracy=acc.mean(),
                accuracy_lo=alo,accuracy_hi=ahi,ties=int((g==0).sum()),
                **dict(zip(("p05","p25","median","p75","p95"),np.quantile(g,[.05,.25,.5,.75,.95])))))
            boot.append(b)
        for i,j in itertools.combinations(range(3),2):
            diff=gap[ids,i]-gap[ids,j]
            lo,hi=np.quantile(boot[i]-boot[j],[.025,.975])
            contrasts.append(dict(split=split,category=name,comparison=f"{arms[i]} minus {arms[j]}",
                gap_difference=np.average(diff,weights=weights),lo=lo,hi=hi))
        for name2,utility in (("higher grounding gap",gap),("lower positive loss",-pos)):
            values=utility[ids]
            fixed=np.average(values,axis=0,weights=weights)
            wins=values.argmax(1)
            oracle=np.average(values.max(1),weights=weights)
            routing.append(dict(split=split,category=name,objective=name2,best_fixed=arms[fixed.argmax()],
                fixed_value=abs(fixed.max()) if name2.startswith("lower") else fixed.max(),
                oracle_value=abs(oracle) if name2.startswith("lower") else oracle,
                oracle_gain=oracle-fixed.max(),tied_best=int(((values==values.max(1)[:,None]).sum(1)>1).sum()),
                **{f"win_share_{n}":(wins==j).mean() for j,n in enumerate(arms)}))
    anchor=pd.DataFrame(gap*w[:,None],columns=arms).assign(image=data.image,caption=data.caption)
    sums=anchor.groupby(["image","caption"])[list(arms)].sum()
    print(split,"single-budget-per-target oracle",sums.max(axis=1).sum()/w.sum())
    for mod in sorted(data.modality.unique()):
        mask=categories[mod]
        if split=="validation":
            learned[mod]=int(np.average(gap[mask],axis=0,weights=w[mask]).argmax())
    if split=="test":
        chosen=np.array([learned[m] for m in data.modality])
        print("Validation-selected modality policy", {k:int(arms[v]) for k,v in learned.items()},
              "test gap",np.average(gap[np.arange(len(data)),chosen],weights=w))
for rows,file in [(tables,"subgroups"),(contrasts,"paired-contrasts"),(routing,"routing")]:
    pd.DataFrame(rows).to_csv(out/f"{file}.csv",index=False)

import matplotlib.pyplot as plt
pairs=pd.read_csv(out/"test-pair-results.csv.gz")
fig,ax=plt.subplots(figsize=(7.2,4.2),layout="constrained")
for n,color in zip(arms,["#007266","#b65016","#5555a8"]):
    values=np.sort(pairs[f"gap_{n}"])
    ax.step(values,np.arange(1,len(values)+1)/len(values),where="post",label=f"{n} tokens",color=color)
ax.axvline(0,color="0.4",lw=1,ls="--")
ax.set(xlim=(-.35,.75),ylim=(0,1),xlabel="Swapped minus correct caption loss (nats per target token)",
       ylabel="Cumulative share of pairs",title="Grounding gaps across 6,000 held-out image swaps")
ax.legend(frameon=False)
ax.grid(axis="y",alpha=.2)
fig.savefig(out/"test-gap-distribution.png",dpi=180)

# Report caption quality once per generated caption, even when it has multiple swaps.
if all((out/f"caption-scores-{n}.jsonl").exists() for n in arms):
    quality=[]
    for n in arms:
        captions=pd.read_json(out/f"caption-scores-{n}.jsonl",lines=True)
        assert len(captions)==9927
        for name,mask in {"All generated captions":None,**categories}.items():
            subset=captions if mask is None else captions[captions.image.isin(data.image[mask])]
            # Cluster by source image, preserving multiple references if present.
            a=subset.groupby("image")[["tp","fp","fn","rougeL","bertscore"]].sum()
            a["rows"]=subset.groupby("image").size()
            z=a.to_numpy()
            def metrics(v):
                return np.stack((2*v[...,0]/np.maximum(1,2*v[...,0]+v[...,1]+v[...,2]),
                                 v[...,3]/v[...,5],v[...,4]/v[...,5]),axis=-1)
            rng=np.random.default_rng(42)
            draws=[]
            for _ in range(32):
                index=rng.integers(len(z),size=(64,len(z)))
                draws.append(metrics(z[index].sum(1)))
            lo,hi=np.quantile(np.vstack(draws),[.025,.975],axis=0)
            for label,x,l,h in zip(("clinical_entity_f1","rougeL","bertscore"),metrics(z.sum(0)),lo,hi):
                quality.append(dict(category=name,budget=n,metric=label,value=x,lo=l,hi=h,images=len(z)))
    pd.DataFrame(quality).to_csv(out/"caption-subgroups.csv",index=False)
