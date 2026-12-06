"""Create a fixed image-disjoint review pool and matched random controls."""
import hashlib
import itertools
import json
import random
import re
import sys
from collections import defaultdict
from importlib import import_module
from pathlib import Path

S1 = Path(__file__).resolve().parents[1] / "stage1"
sys.path.insert(0, str(S1 / "scripts"))
rules = import_module("08_negative_pairs")
root = S1 / "datasets/roco"
out = Path(__file__).resolve().parent / "pairs"
out.mkdir(exist_ok=True)


def read(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def write(name, rows):
    dest = out / name
    content = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
    if dest.exists() and dest.read_text() != content:
        raise ValueError(f"Refusing to replace frozen selection {dest}")
    dest.write_text(content)


splits = {s: read(root/f"{s}.jsonl") for s in ("train","validation","test")}
image_sets = [{r["image"] for r in rows} for rows in splits.values()]
assert all(not a.intersection(b) for a,b in itertools.combinations(image_sets,2))
for split, rows in splits.items():
    rng = random.Random(42)
    groups = defaultdict(lambda: defaultdict(list))
    prior = set()
    if split != "train":
        prior = {frozenset((p["image"],p["negative_image"])) for p in read(root/f"{split}-lesion-negative-pairs.jsonl")}
    for i,row in enumerate(rows):
        text = row["answer"]
        mods, organs = rules.matches(text,rules.MODALITIES), rules.matches(text,rules.ANATOMY)
        for broad,specific in (("head","brain"),("chest","lung"),("abdomen","liver"),("abdomen","kidney"),("abdomen","pancreas")):
            if specific in organs: organs.pop(broad,None)
        if len(mods)!=1 or len(organs)!=1 or re.search(r"\b(prior|previously|suspected|possible|history of|resolved)\b",text,re.I):
            continue
        attributes = set(rules.attributes(text))
        # Explicit positive/absent lesion mentions, requiring clinical review.
        for noun in ("pulmonary nodule","lung nodule","nodule","mass","cyst","abscess"):
            for value, phrase in (("absent",r"(?:no(?: evidence of)?|without|absence of) (?:an? )?"),
                                  ("present",r"(?:shows?|showing|demonstrates?|reveals?|presence of) (?:an? )?(?:(?:small|large|solid|solitary|multiple|cystic) )?")):
                hit = re.search(r"\b"+phrase+noun+r"(?:s|es)?\b",text,re.I)
                if hit: attributes.add(("presence",noun,value,hit.group()))
        for kind,attr,val,evidence in sorted(attributes):
            if kind in ("presence","severity","lesion_attribute"):
                groups[next(iter(mods)),next(iter(organs)),kind,attr][val].append((i,evidence))
    choices=defaultdict(list)
    for (mod,organ,kind,attr),values in sorted(groups.items()):
        for a,b in itertools.permutations(sorted(values),2):
            for i,ev in values[a]:
                for j,other in rng.sample(values[b],min(12,len(values[b]))):
                    p,n=rows[i],rows[j]
                    if p["image"]==n["image"] or p["answer"]==n["answer"] or frozenset((p["image"],n["image"])) in prior: continue
                    choices[i].append(dict(image=p["image"],caption=p["answer"],negative_image=n["image"],
                        negative_caption=n["answer"],modality=mod,anatomy=organ,attribute=attr,
                        positive_evidence=ev,negative_evidence=other,review_status="pending"))
    anchors=list(choices)
    rng.shuffle(anchors)
    hard=[]; controls=[]; questions=[]
    for i in anchors[:5000]:
        row=rng.choice(choices[i]); p=rows[i]
        row["pair_id"]=hashlib.sha256((split+"|"+p["image"]+"|"+row["negative_image"]+"|"+p["answer"]).encode()).hexdigest()
        hard.append(row)
        if split=="train":
            neg=rng.choice(rows)
            while neg["image"] in (p["image"],row["negative_image"]) or neg["answer"]==p["answer"]:
                neg=rng.choice(rows)
            controls.append(dict(pair_id=row["pair_id"],image=p["image"],caption=p["answer"],negative_image=neg["image"]))
        elif row["attribute"] in ("nodule","pulmonary nodule","lung nodule","mass","cyst","abscess"):
            for side in ("image","negative_image"):
                questions.append(dict(pair_id=row["pair_id"],image=row[side],question=f"Does this image show a {row['attribute']}?",
                                      answer=None,review_status="pending"))
    write(f"{split}-review.jsonl",hard)
    if split=="train": write("train-random-controls.jsonl",controls)
    else: write(f"{split}-questions-review.jsonl",questions)
    # Drop qualifiers and scopes that frequently reverse or dilute the mined conflict.
    mixed=r"\b(?:mixed|predominantly|partially|appears?|possibly|suspect(?:ed)?|cannot exclude|indeterminate|history of|previously|resolved|follow.up|postoperative|preoperative|mass effect)\b|solid.{0,16}cystic|cystic.{0,16}solid"
    silver=[dict(r,label_source="caption rules",clinical_verification=False)
            for r in hard if not any(re.search(mixed,r[k],re.I) for k in ("caption","negative_caption"))]
    write(f"{split}-silver.jsonl",silver)
    print("provisional",split,len(silver))
    print(split,len(hard),"unique caption anchors;",len(questions),"question candidates")
