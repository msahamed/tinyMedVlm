"""Mine reproducible within-split image swaps. Captions remain verbatim."""
import json
import random
import re
from collections import defaultdict, Counter
from pathlib import Path
from itertools import combinations

MODALITIES = {"CT": r"ct|computed tomography|computed tomographic", "MRI": r"mri|mr|magnetic resonance", "X-ray": r"x[ -]?ray|radiographs?|radiograph(?:ic|y)", "US": r"ultrasound|ultrasonography|sonogram"}
ANATOMY = {"brain": r"brain|cerebr(?:al|um)|intracranial|cerebell(?:ar|um)|brainstem",
           "lung": r"lung[s]?|pulmonary|pleural", "chest": r"chest|thorax", "abdomen": r"abdom(?:en|inal)",
           "liver": r"liver|hepatic", "kidney": r"kidneys?|renal", "pancreas": r"pancreas|pancreatic",
           "heart": r"heart|cardiac|ventricular septum", "spine": r"spine|spinal|vertebr(?:a|al|ae)",
           "knee": r"knee|patella", "hip": r"hip|acetabulum", "shoulder": r"shoulder|glenoid",
           "ankle": r"ankle", "pelvis": r"pelvis|pelvic", "orbit": r"orbit|orbital",
           "breast": r"breast", "head": r"head|skull", "neck": r"neck|cervical soft tissues"}
VIEWS = {"axial": r"axial|transaxial", "coronal": r"coronal", "sagittal": r"sagittal",
         "lateral": r"lateral (?:view|radiograph|projection)", "AP": r"anteroposterior|ap (?:view|radiograph|projection)",
         "PA": r"posteroanterior|pa (?:view|radiograph|projection)"}
FINDINGS = r"pleural effusion|pneumothorax|hydrocephalus|hydronephrosis|pulmonary embolism|pericardial effusion|ascites|midline shift"
LESION = (r"lesions?|masses|mass|nodules?|tumou?rs?|neoplasms?|cysts?|abscess(?:es)?|"
         r"metasta(?:sis|ses)|carcinomas?|adenomas?|meningiomas?|gliomas?|lymphomas?|"
         r"hemangiomas?|haemangiomas?|melanomas?|schwannomas?|sarcomas?|lipomas?")
def matches(text, rules):
    return {key: m.group() for key, rule in rules.items()
            if (m := re.search(r"\b(?:" + rule + r")\b", text, re.I))}

def attributes(text):
    # Bind the conflicting adjective to the lesion noun itself.
    for attr, rule in {
        "attenuation": r"(?P<value>hypodense|hyperdense)",
        "echo": r"(?P<value>hypoechoic|hyperechoic)",
        "number": r"(?P<value>solitary|single|multiple)",
        "enhancement": r"(?P<value>non[- ]?enhancing|enhancing)",
        "composition": r"(?P<value>solid|cystic)",
    }.items():
        pattern = r"\b" + rule + r"\s+(?P<noun>lesions?|masses|mass|nodules?|cysts?|tumou?rs?)\b"
        hits = list(re.finditer(pattern, text, re.I))
        if len(hits) == 1 and not re.search(r"\b(no|without|partially|predominantly|mixed|previously|possible)\b|solid.cystic|cystic.solid", text, re.I):
            m = hits[0]
            noun = m["noun"].lower().replace("masses","mass").replace("tumour","tumor")
            noun = noun if noun == "mass" else noun.rstrip("s")
            value = m["value"].lower().replace("solitary","single").replace("-","").replace(" ","")
            yield "lesion_attribute", noun + "_" + attr, value, m.group()
    # Distinct named lesions can coexist. Retain these as review candidates only.
    lesion_classes = matches(text, {
        "cyst": r"cysts?", "nodule": r"nodules?", "abscess": r"abscess(?:es)?",
        "metastasis": r"metasta(?:sis|ses)", "carcinoma": r"carcinomas?",
        "adenoma": r"adenomas?", "meningioma": r"meningiomas?", "glioma": r"gliomas?",
        "lymphoma": r"lymphomas?", "hemangioma": r"h(?:a)?emangiomas?",
        "schwannoma": r"schwannomas?", "lipoma": r"lipomas?",
    })
    if len(lesion_classes) == 1:
        label, phrase = next(iter(lesion_classes.items()))
        yield "different_lesion_candidate", "lesion_name", label, phrase
    yield "matched_swap_candidate", "matched_swap", "", ""
    view = matches(text, VIEWS)
    if len(view) == 1:
        name, evidence = next(iter(view.items()))
        yield "view", "acquisition_view", name, evidence
    for finding in re.findall(r"\b(?:" + FINDINGS + r")\b", text.lower()):
        absent = re.search(r"\b(?:no(?: evidence of)?|absence of|without) (?:an? )?" + finding + r"\b", text, re.I)
        positive = re.search(r"\b(?:shows?|showing|demonstrates?|demonstrating|reveals?|revealing|with|presence of) (?:an? )?(?:(?:large|small|moderate|severe|mild|massive|right|left|bilateral) ){0,2}" + finding + r"\b", text, re.I)
        if bool(absent) != bool(positive):
            yield "presence", finding, "absent" if absent else "present", (absent or positive).group()
        grade = matches(text, {g: g + " " + finding for g in ("mild", "severe")})
        if len(grade) == 1 and not re.search(r"\b(no|without|previously|resolved|improved|progressed)\b", text, re.I):
            name, evidence = next(iter(grade.items()))
            yield "severity", finding, name, evidence

def generate(root, split, limit):
    rng = random.Random(42)
    rows = [json.loads(x) for x in (root / f"{split}.jsonl").read_text().splitlines()]
    groups = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(rows):
        text = row["answer"]
        if not re.search(r"\b(?:" + LESION + r")\b", text, re.I):
            continue
        mods, organs = matches(text, MODALITIES), matches(text, ANATOMY)
        for broad, specific in (("head","brain"), ("chest","lung"), ("abdomen","liver"), ("abdomen","kidney"), ("abdomen","pancreas")):
            if specific in organs:
                organs.pop(broad, None)
        if len(mods) != 1 or len(organs) != 1 or re.search(r"\b(previously|prior|prior to|compared with|history of|suspected|possible|cannot exclude)\b", text, re.I):
            continue
        for kind, feature, value, evidence in sorted(set(attributes(text))):
            groups[next(iter(mods)), next(iter(organs)), kind, feature][value].append((i, evidence))
    candidates = defaultdict(list)
    for key, values in sorted(groups.items()):
        contrasts = [("", "")] if key[2] == "matched_swap_candidate" else combinations(sorted(values), 2)
        for a,b in contrasts:
            for left,right in ((a,b),(b,a)):
                for i, evidence in values[left]:
                    pool = values[right]
                    for j, other in rng.sample(pool, min(len(pool), 24)):
                        if rows[i]["image"] != rows[j]["image"] and rows[i]["answer"] != rows[j]["answer"]:
                            candidates[key[2]].append((i,j,key,left,right,evidence,other))
    output = root / f"{split}-lesion-negative-pairs.jsonl"
    seen, uses, types = set(), Counter(), Counter()
    with output.with_suffix(".tmp").open("w") as out:
        for kind in ("lesion_attribute","presence","severity","different_lesion_candidate","view","matched_swap_candidate"):
            pool = candidates[kind]
            rng.shuffle(pool)
            for i,j,key,left,right,ev,other in pool:
                image,neg = rows[i]["image"],rows[j]["image"]
                if len(seen) >= limit or (image,neg) in seen or uses[image] >= 12:
                    continue
                seen.add((image,neg))
                uses[image] += 1
                types[kind] += 1
                print(json.dumps(dict(split=split, image=image, negative_image=neg,
                      caption=rows[i]["answer"], negative_image_caption=rows[j]["answer"],
                      modality=key[0], anatomy=key[1], type=kind, attribute=key[3],
                      requires_conflict_review=kind.endswith("_candidate"), positive_value=left, negative_value=right,
                      positive_evidence=ev, negative_evidence=other)), file=out)
    output.with_suffix(".tmp").replace(output)
    print(split, len(seen), "pairs,", len(uses), "target images,", dict(types))

if __name__ == "__main__":
    for split in ("validation","test"):
        generate(Path("datasets/roco"), split, 6000)
