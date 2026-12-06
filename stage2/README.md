# Stage 2 projector pilot

Run from the GPU project’s `stage2/` folder with the existing environment. A, B, and C start from the 256-token Stage 1 projector. Both backbones stay frozen.

| Arm | Objective |
|---|---|
| A | Next-token caption loss |
| B | Caption loss plus a margin loss on a random image |
| C | Caption loss plus the same margin loss on a caption-supported conflicting image |

The training pool is the published 59,962-example ROCOv2 training split. The 607 selected caption anchors each have one hard and one random alternative. Only the selected anchors contribute a contrastive term. Their provisional labels come from caption evidence and have no clinician sign-off. Patient identifiers are unavailable; preparation checks split disjointness by image ID. The new evaluation pairs exclude the unordered image pairs used in the earlier grounding benchmark.

The pilot uses margin 0.1 nats per target token, grounding weight 0.25, AdamW at 1e-5, and an effective batch of eight captions accumulated as two microbatches of four. All arms use the same seeded order and optimizer-update count. Validation uses a fixed 512-caption sample. The best caption-loss projector is saved per arm. Three consecutive checks without improvement in A stop the common training schedule. The shared resume checkpoint also preserves all three projectors at the same update.

`pairs/` contains the source and candidate image IDs, fixed caption, candidate caption and matching evidence. The silver manifests are the filtered, provisional subsets. `results/train.jsonl` records all arms together. `results/analysis/comparison.json` is produced after the evaluation queue finishes.

Primary exploratory endpoint: correct-image preference on the locked caption-supported test pairs, with C minus A and C minus B intervals clustered by target image. Also report positive and swapped loss, gap, the historical 6,000 pairs per split, independent VQA-RAD and English SLAKE answers (including explicitly lesion-worded questions), clinical entity F1, caption metrics, and batch-matched caption inference time. Report observed caption and latency changes; formal non-inferiority margins and expert-reviewed lesion-recognition labels have not been established.
