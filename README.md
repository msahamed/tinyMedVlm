# tinyMedVlm

## Experiment aims

1. **Build a small medical VLM for on-device use.** Can a compact model answer medical image questions accurately enough for a chosen task while responding faster and fitting within the target device’s memory? This release measures held-out task accuracy. End-to-end latency and peak memory on the target device remain to be measured.
2. **Find out when more visual tokens help.** Compare 256, 512 and 1,024 visual tokens to see whether retaining more image detail improves captioning and visual grounding enough to justify the extra computation. The 256-token model had the largest grounding gap in Stage 1. Only that configuration advanced to instruction tuning, so the effect of token count on final VQA accuracy remains open.
3. **Test whether specialization can outperform a general-purpose VLM.** Medical VQA and lesion-specific questions let us ask whether a small model trained for these tasks can outperform a general-purpose model on the same images and questions. This release provides the specialist’s scores. A head-to-head comparison using the same splits, prompts and scoring is still needed.

| Stage | Work | Location |
|---|---|---|
| 1 | Projector alignment, evaluation, and analysis | [Guide](stage1/README.md) · [Results](stage1/analysis/) · [Scripts](stage1/scripts/) |
| 2 | Contrastive projector training | [Stage 2](stage2/) |
| 3 | Joint alignment and instruction fine-tuning with Qwen LoRA | [Stage 3 entry point](stage3/run.py) |

Stage 1 checkpoints and generated captions live under `stage1/checkpoints/` and `stage1/predictions/` on the GPU. Each experiment stores its metrics under `stage1/runs/`. The local results are in `stage1/analysis/`.

See the [training checklist](TRAINING_CHECKLIST.md) before starting a new experiment.

## Model release

tinyMedVlm takes one medical image and a question. A linear projector maps the frozen MedSigLIP patch features into Qwen3-0.6B's embedding space. The final VQA checkpoint is `stage3/sft.pt`. The model repository contains the trained projectors and, where applicable, the Qwen attention adapters. Download the two base models separately. [Checkpoints](https://huggingface.co/sabber/tinyMedVlm) · [MedSigLIP access and terms](https://huggingface.co/google/medsiglip-448) · [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)

Install the code with `python -m pip install .` from the repository root. Use a CUDA GPU with BF16 support for the experiment configuration. Authenticate to Hugging Face with access to MedSigLIP.

```python
from tinymedvlm import TinyMedVLM

model = TinyMedVLM()
answer = model.answer("image.png", "Which organ is shown?")
print(answer)
```

Select any released model with `TinyMedVLM(checkpoint="stage1/aligned-512.pt")`. Use the caption prompt “Describe the radiological findings in this image.” for the alignment checkpoints.

## Medical VQA benchmark dataset

Seven models answered the same 7,547 questions from VQA-RAD (375), English SLAKE (1,061), and PathVQA (6,111). The response table contains one row per question with the image ID, reference answer, and all seven model responses. The dataset card documents the project-specific splits, six scoring metrics, and automated semantic judge. [Browse the benchmark dataset](https://huggingface.co/datasets/sabber/tinyMedVlm-vqa-responses)

**tinyMedVLM benchmark results.** Bold scores mark the highest observed value among the seven models for that metric and split, using unrounded scores.

| Split | Strict EM | Normalized EM | Token F1 | Token recall | Closed accuracy | Semantic agreement |
|---|---:|---:|---:|---:|---:|---:|
| Overall | **53.4%** | **53.6%** | **56.0%** | 55.9% | **79.4%** | **54.9%** |
| VQA-RAD | 37.9% | 37.9% | 42.5% | 43.3% | 62.5% | 43.5% |
| English SLAKE | **58.6%** | **59.8%** | **64.0%** | 63.9% | 72.1% | 63.1% |
| PathVQA | **53.5%** | **53.5%** | **55.4%** | **55.3%** | **81.2%** | **54.2%** |

[Download the response table](https://huggingface.co/datasets/sabber/tinyMedVlm-vqa-responses/resolve/cfcb1648a1e3b79ed6546f32b5daf0a38fe4828f/responses.parquet) · [Per-answer metrics](https://huggingface.co/datasets/sabber/tinyMedVlm-vqa-responses/resolve/cfcb1648a1e3b79ed6546f32b5daf0a38fe4828f/per_answer_metrics.parquet) · [Overall and per-dataset scores](https://huggingface.co/datasets/sabber/tinyMedVlm-vqa-responses/blob/cfcb1648a1e3b79ed6546f32b5daf0a38fe4828f/scores.json)

The benchmark code includes the [inference runner](benchmarks/comparison/run.py), [GPU profiler](benchmarks/comparison/profile_gpu.py), and [answer scoring and export script](benchmarks/comparison/score.py).

## Training history

| Stage | Data and objective | What trained | Selection |
|---|---|---|---|
| 1. Projector alignment | Up to one pass over 59,962 ROCOv2 training captions. Caption next-token loss, AdamW at 1e-4, one example per optimizer update. | An independent linear projector for each of 256, 512 and 1,024 visual tokens. The 32×32 patch grid was pooled 2×2, pooled horizontally in pairs, or kept intact. | Best validation steps were 45,000, 22,000 and 41,000 respectively. The 256-token model had the strongest held-out grounding gap. |
| 2. Grounding pilot | All 59,962 positive captions. A used caption loss. B and C added a margin loss on 607 caption anchors with random or caption-mined conflicting images, respectively. | The 256-token projector, starting from Stage 1. AdamW at 1e-5, effective batch eight. | All three arms had 87.5% correct-image preference on the validation silver pairs. The prespecified comparison retained caption-only A. |
| 3A. Joint alignment | ROCOv2 caption loss from Stage 2 A, first on a matched schedule of 46,000 examples, then through two full passes (119,924 examples). | A projector-only control and a projector plus Qwen LoRA arm. Only the joint arm continued through two passes. | Epoch 2 reached validation loss 2.6203 at step 14,992 and was selected for SFT using validation loss and grounding. |
| 3B. Instruction SFT | 24,589 available training questions: 1,688 VQA-RAD, 4,912 English SLAKE and 17,989 PathVQA. Next-token loss on answer tokens including EOS. | Projector and Qwen LoRA. MedSigLIP and base Qwen weights stayed frozen. | Best validation loss 1.8696 at step 2,500. Early stopping ended training at step 2,650 after 21,200 examples. |

The Stage 2 grounding term was `0.25 × max(0, 0.1 + positive_loss − negative_loss)` on matched anchors, with each caption loss averaged over answer tokens. Candidates were selected from captions and lack clinician review. Stage 3 used AdamW at 1e-5, effective batch eight, and rank-16 LoRA on Qwen's query, key, value and output projections (alpha 32, dropout 0.05). SFT monitored 512 fixed validation questions every 50 optimizer steps with patience three. Stage 3A retained the best validation checkpoint throughout the explicitly scheduled two-pass run.

## Held-out results

The Stage 3B checkpoint generated answers by greedy decoding with a 64-token limit. Accuracy is case-insensitive, whitespace-trimmed exact match. The shuffled condition kept the question fixed and permuted distinct image IDs within each dataset with seed 42, with no image mapped to itself.

| Test set | Questions | Correct image | Shuffled image |
|---|---:|---:|---:|
| VQA-RAD | 375 | 141/375 (37.6%) | 127/375 (33.9%) |
| English SLAKE | 1,061 | 627/1,061 (59.1%) | 416/1,061 (39.2%) |
| PathVQA | 6,111 | 3,277/6,111 (53.6%) | 2,716/6,111 (44.4%) |
| PathVQA lesion-worded subset | 541 | 334/541 (61.7%) | 317/541 (58.6%) |

VQA-RAD uses a project-specific split by decoded image because its official question splits share images. SLAKE and PathVQA use the prepared, deduplicated splits. The lesion subset is identified by question wording. The unit of evaluation is the question. These are local research results and do not establish clinical diagnostic reliability.

On 6,000 held-out ROCOv2 caption swaps, Stage 3A preferred the correct image on 88.2% of pairs, with a token-weighted negative-minus-positive loss gap of 0.161. After SFT, preference fell to 78.7% and the gap to 0.121. Stage 3A exact-match accuracy before SFT was zero on the 1,977-question panel (VQA-RAD, English SLAKE and the PathVQA lesion subset).

## Reusing the training pipeline

Create a CUDA Python environment at `.venv` and install `requirements.txt`. Run the Stage 1 preparation and alignment commands in its guide. For the later stages, prepare the ROCO patch caches for all three splits, the English SLAKE test manifest, and the two frozen scoring models. Run the following from the project root after Stage 1.

```sh
(
  cd stage1
  for split in train validation test; do
    ../.venv/bin/python scripts/05_experiment.py cache "datasets/roco/$split.jsonl"
  done
  ../.venv/bin/python scripts/02_prepare_data.py slake
  ../.venv/bin/python scripts/08_negative_pairs.py
  ../.venv/bin/hf download d4data/biomedical-ner-all --local-dir models/clinical-ner
  ../.venv/bin/hf download FacebookAI/roberta-large --local-dir models/roberta-large
)
.venv/bin/python stage2/prepare.py
.venv/bin/python stage2/pilot.py
bash stage2/evaluate.sh
for stage in prepare select control align extend; do
  .venv/bin/python stage3/run.py "$stage"
done
for checkpoint in control align; do
  .venv/bin/python stage3/run.py evaluate --checkpoint "$checkpoint"
done
.venv/bin/python stage3/run.py sft
.venv/bin/python stage3/run.py evaluate --checkpoint sft
```

Stage 3 uses the saved validation-selected Stage 2 arm A. Evaluating the aligned checkpoint also evaluates the extension and records the Stage 3A selection. For a new experiment use a fresh output directory or checkout because trainers resume from existing state. The Stage 1 guide describes step losses, throughput, GPU telemetry, estimated energy and optional rental cost. [Training checklist](TRAINING_CHECKLIST.md)

Recreate the fixed VQA image swaps with `python stage3/shuffle_vqa.py`. From `stage1/`, run `../.venv/bin/python scripts/05_experiment.py evaluate ../stage3/data/test-shuffled.jsonl --online-vision --tokens 256 --checkpoint ../stage3/results/sft.pt` to generate the shuffled answers. For historical pre-SFT VQA, the original panel contained all prepared VQA-RAD and SLAKE test questions plus only the 541 lesion-worded PathVQA questions.

## Contact

For questions about tinyMedVlm, contact Sabber Ahamed at [sabbers@gmail.com](mailto:sabbers@gmail.com) or visit [sabberahamed.com](https://sabberahamed.com).
