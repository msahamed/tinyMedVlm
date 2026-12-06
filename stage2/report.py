"""Summarize matched comparisons, with percentile CIs clustered by target image."""
import json
import re
import zipfile
from pathlib import Path
import numpy as np

out=Path(__file__).resolve().parent/"results"
pred=out/"predictions"
arms=("S1","A","B","C")
report={}
def read(path): return [json.loads(x) for x in path.read_text().splitlines()]
def summarize(name,groups,values,weights):
    if not groups:return
    _,index=np.unique(groups,return_inverse=True)
    totals=np.bincount(index,weights)
    rng=np.random.default_rng(42)
    # The same resampled images apply to all arms and contrasts.
    sums=np.column_stack([np.bincount(index,weights*np.asarray(values[a])) for a in arms])
    point=sums.sum(0)/totals.sum()
    draws=[]
    for _ in range(32):
        sample=rng.integers(len(totals),size=(64,len(totals)))
        draws.extend(sums[sample].sum(1)/totals[sample].sum(1)[:,None])
    draws=np.array(draws)
    metrics=dict(zip(arms,point))
    for j,a in enumerate(("A","B"),1):
        delta=draws[:,3]-draws[:,j]
        metrics["C-minus-"+a]=dict(value=point[3]-point[j],ci95=np.quantile(delta,[.025,.975]).tolist())
    report[name]=dict(rows=len(groups),images=len(totals),metrics=metrics)

for split in ("validation","test"):
    for slug in (split+"-lesion-negative-pairs",split+"-silver"):
        data={a:read(next((out/"metrics"/a).glob(f"*paired-loss-{slug}-256/pair-losses.jsonl"))) for a in arms}
        key=lambda r:(r["image"],r["negative_image"],r["caption"])
        assert all([key(r) for r in data[a]]==[key(r) for r in data["S1"]] for a in arms)
        for label,pattern in (("all",""),("lesions",r"\blesions?\b"),("nodules",r"\bnodules?\b")):
            ids=[i for i,r in enumerate(data["S1"]) if re.search(pattern,r["caption"],re.I)]
            groups=[data["S1"][i]["image"] for i in ids]
            for metric in ("correct_loss","shuffled_loss","delta_loss","preference"):
                vals={a:[data[a][i]["delta_loss"]>0 if metric=="preference" else data[a][i][metric] for i in ids] for a in arms}
                w=np.array([1 if metric=="preference" else data["S1"][i]["target_tokens"] for i in ids])
                summarize(f"{slug}/{label}/{metric}",groups,vals,w)
for ds in ("vqa","slake"):
    rows={a:read(pred/f"{ds}-{a}.jsonl") for a in arms}
    assert all([(r["image"],r["question"],r["answer"]) for r in rows[a]]==
               [(r["image"],r["question"],r["answer"]) for r in rows["S1"]] for a in arms)
    for name,pattern in (("all",""),("lesion_questions",r"\b(?:lesions?|nodules?|masses|mass|tumou?rs?)\b")):
        ids=[i for i,r in enumerate(rows["S1"]) if re.search(pattern,r["question"],re.I)]
        summarize(ds+"/"+name,[rows["S1"][i]["image"] for i in ids],
                  {a:[rows[a][i]["exact_match"] for i in ids] for a in arms},np.ones(len(ids)))
report["caption_quality"]=json.loads((out/"analysis/caption-quality.json").read_text())
for a in arms:
    run=next((out/"metrics"/a).glob("*batched-caption*"))
    with zipfile.ZipFile(run/"telemetry.zip") as archive:
        batches=[json.loads(x) for x in archive.read("steps.jsonl").splitlines()][1:]
        batches=[b for b in batches if b["completed"]<=512 and b["batch"]==16]
        assert len(batches)==31, "Expected matched latency window after one warm-up batch"
    seconds=sum(b["batch"]/b["captions_per_s"] for b in batches)
    report["caption_quality"][a]["wall_seconds_per_caption_at_batch_16"]=seconds/sum(b["batch"] for b in batches)
(out/"analysis/comparison.json").write_text(json.dumps(report,indent=2))
