"""Score saved test generations; share references and entity extraction across arms."""
import argparse
import json
from pathlib import Path
from importlib import import_module
from transformers import pipeline
from bert_score import BERTScorer
from rouge_score.rouge_scorer import RougeScorer

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--out", type=Path, default=Path("analysis"))
p.add_argument("--predictions", type=Path, default=Path("predictions"))
p.add_argument("--labels", nargs="+", default=["256","512","1024"])
args = p.parse_args()
out = args.out
out.mkdir(exist_ok=True)
arms = {n:[json.loads(s) for s in (args.predictions/f"captions-{n}.jsonl").read_text().splitlines()] for n in args.labels}
refs = [(r["image"],r["answer"]) for r in arms[args.labels[0]]]
assert len(refs)==9927 and all([(r["image"],r["answer"]) for r in rows]==refs for rows in arms.values())
texts = sorted({t for rows in arms.values() for r in rows for t in (r["answer"],r["prediction"])},key=len)
ner = pipeline("token-classification",model="models/clinical-ner",device=0,aggregation_strategy="simple",stride=32)
extract = import_module("07_score").findings
entities = {}
for i in range(0,len(texts),64):
    chunk = texts[i:i+64]
    for t,ann in zip(chunk,ner(chunk,batch_size=32)):
        entities[t]=extract(t,ann)
bert = BERTScorer(model_type="models/roberta-large",num_layers=17,device="cuda",batch_size=16)
rouge = RougeScorer(["rougeL"],use_stemmer=True)
summary = {}
for n, rows in arms.items():
    predictions = [r["prediction"] for r in rows]
    _,_,semantic = bert.score(predictions,[t for _,t in refs],batch_size=16)
    tp=fp=fn=0
    total=0
    with (out/f"caption-scores-{n}.jsonl").open("w") as f:
        for i,(r,p) in enumerate(zip(rows,predictions)):
            ref = r["answer"]
            a,b = entities[ref],entities[p]
            hit,extra,miss=len(a&b),len(b-a),len(a-b)
            tp+=hit
            fp+=extra
            fn+=miss
            score=rouge.score(ref,p)["rougeL"].fmeasure
            total+=score
            print(json.dumps(dict(image=r["image"],rougeL=score,bertscore=semantic[i].item(),tp=hit,fp=extra,fn=miss)),file=f)
    saved=json.loads((args.predictions/f"caption-metrics-{n}.json").read_text())
    summary[n]=dict(examples=len(rows),BLEU=saved["BLEU"]["score"],chrF2=saved["chrF2"]["score"],
                    rougeL=total/len(rows),bertscore=semantic.mean().item(),clinical_entity_f1=2*tp/(2*tp+fp+fn),
                    tp=tp,fp=fp,fn=fn)
    (out/"caption-quality.json").write_text(json.dumps(summary,indent=2))
