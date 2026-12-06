"""Score paired ROCO records and write per-split comparison tables."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from bert_score import BERTScorer
from rouge_score.rouge_scorer import RougeScorer
from transformers import pipeline


def grounding(rows):
    weights = np.array([r["reference_tokens"] for r in rows])
    losses = np.array([[r[k] for k in ("correct_loss", "shuffled_loss", "text_loss")] for r in rows])
    means = np.average(losses, weights=weights, axis=0)
    result = dict(zip(("caption_loss", "shuffled_loss", "text_loss"), means))
    result["perplexity"] = math.exp(means[0])
    _, groups = np.unique([r["image"] for r in rows], return_inverse=True)
    counts = np.bincount(groups, weights)
    for i, key in enumerate(["shuffled_minus_correct", "text_minus_correct"], 1):
        totals = np.bincount(groups, weights*(losses[:, i]-losses[:, 0]))
        rng = np.random.default_rng(42)
        bootstrap = []
        for _ in range(2000):
            sample = rng.integers(len(counts), size=len(counts))
            bootstrap.append(totals[sample].sum()/counts[sample].sum())
        result[key] = means[i]-means[0]
        result[key+"_ci95_low"], result[key+"_ci95_high"] = np.quantile(bootstrap, [.025,.975])
    return result


def findings(text, annotations):
    return {(ent["entity_group"], " ".join(text[ent["start"]:ent["end"]].casefold().split()))
            for ent in annotations if ent["entity_group"] in {"Disease_disorder", "Sign_symptom"}}


def score(source, dest):
    rows = [json.loads(x) for x in source.read_text().splitlines()]
    result = grounding(rows)
    refs = [r["answer"] for r in rows]
    preds = [r["prediction"] for r in rows]
    bert = BERTScorer(model_type="models/roberta-large", num_layers=17, device="cuda",
                      batch_size=8, idf=False, rescale_with_baseline=False)
    _, _, semantic = bert.score(preds, refs, batch_size=8)
    ner = pipeline("token-classification", model="models/clinical-ner", device=0,
                   aggregation_strategy="simple", stride=32)
    rouge = RougeScorer(["rougeL"], use_stemmer=True)
    tp = fp = fn = 0
    rouge_scores = []
    with dest.with_suffix(".entities.jsonl").open("w") as stream:
        for start in range(0, len(rows), 16):
            pairs = list(zip(refs[start:start+16], preds[start:start+16]))
            texts = [t for pair in pairs for t in pair]
            annotations = ner(texts, batch_size=8)
            for j,(ref,pred) in enumerate(pairs):
                expected = findings(ref, annotations[2*j])
                actual = findings(pred, annotations[2*j+1])
                tp += len(expected & actual)
                fp += len(actual - expected)
                fn += len(expected - actual)
                rouge_scores.append(rouge.score(ref,pred)["rougeL"].fmeasure)
                print(json.dumps(dict(image=rows[start+j]["image"], reference=sorted(expected),
                                      prediction=sorted(actual), rougeL=rouge_scores[-1],
                                      bertscore_f1=semantic[start+j].item())), file=stream)
    latency = [r["latency_s"] for r in rows]
    result.update(examples=len(rows), reference_tokens=sum(r["reference_tokens"] for r in rows),
                  truncated_captions=sum(r["truncated"] for r in rows),
                  rougeL_f1=np.mean(rouge_scores), bertscore_f1=semantic.mean().item(),
                  clinical_entity_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                  entity_tp=tp, entity_fp=fp, entity_fn=fn, latency_median_s=np.median(latency),
                  latency_p95_s=np.quantile(latency,.95),
                  peak_gpu_allocated_mib=max(r["inference_peak_allocated_bytes"] for r in rows)/2**20)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False))
    tmp.replace(dest)


def table(directory, split):
    arms = {}
    for n in (256,512,1024):
        p = directory / f"{split}-{n}.summary.json"
        arms[n] = json.loads(p.read_text()) if p.exists() else {}
    fields = list(dict.fromkeys(k for arm in arms.values() for k in arm))
    dest = directory / f"{split}-comparison.csv"
    with dest.open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["metric", *arms])
        for k in fields:
            writer.writerow([k, *(arm.get(k) for arm in arms.values())])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("split")
    p.add_argument("budget", type=int)
    args = p.parse_args()
    stem = args.directory / f"{args.split}-{args.budget}"
    score(stem.with_suffix(".jsonl"), stem.with_suffix(".summary.json"))
    table(args.directory, args.split)
