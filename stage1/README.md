# tinyMedVlm

Open `04_inspect_models.ipynb` locally or on the GPU to inspect model configs. Weight loading is optional.

## On the GPU

From the stage1 folder, use Python 3.11 or 3.12 with CUDA-enabled PyTorch. Accept access to [MedSigLIP](https://huggingface.co/google/medsiglip-448) and authenticate Hugging Face on that host before downloading.

```sh
python -m pip install -r ../requirements.txt
python scripts/01_download_models.py
python scripts/02_prepare_data.py roco --out datasets
python scripts/02_prepare_data.py roco --out datasets --roco-split validation
python scripts/02_prepare_data.py roco --out datasets --roco-split test
python scripts/02_prepare_data.py vqa
PYTHON=python bash run.sh
```

The preparation script groups VQA-RAD questions by identical decoded images for a reproducible holdout. Patient IDs are unavailable in this release. ROCOv2 alignment uses the published training split. Each cache stores about 2.25 MiB per image and is shared across token budgets. Rebuild it if the vision weights or preprocessing change.

Stage 1 trains one independent projector per budget for up to one ROCO alignment epoch. Each aligned projector generates ROCO test captions (corpus BLEU and chrF) and zero-shot VQA-RAD test answers (exact match). The 256-token arm averages 2×2 patches, the 512-token arm averages horizontal pairs, and the 1,024-token arm retains every patch. Evaluation writes one generated text answer and exact-match flag per question.

## Experiment records

Each cache, training, or evaluation invocation creates a timestamped directory under
`runs/`. The active GPU queue uses `datasets/roco/train.jsonl` and the two manifests
under `data/vqa/`. Its first ROCO epoch uses `--cache-missing`, so its wall-time
throughput includes vision encoding and patch writes. Later arms reuse these files.

- `steps.jsonl` records synchronized step duration, examples and tokens per second,
  visual/prompt/answer token counts, CUDA allocator memory, and the loss or exact-match result.
  Training loss is the mean cross-entropy over answer tokens, including EOS.
- `gpu.csv` samples utilization, memory activity, VRAM, power, temperature, and clocks once per second.
  `pcie.log` records PCIe receive/transmit throughput in MB/s.
- `summary.json` records arguments, environment, source and manifest hashes, and run status.
  At normal exit it adds wall time, GPU-hours, estimated board energy over the sampled interval,
  throughput, peak CUDA allocator usage, and token-weighted loss or exact-match accuracy.
  GPU-hours measure one allocated GPU for the stage duration. Multiply by the rental rate
  in USD/hour for stage cost. Setting `GPU_USD_PER_HOUR` before launch also calculates this
  in the summary. Provider billing may additionally include staging or idle time.
- On this host, `profiling/copy-bandwidth.json` contains a separate device-to-device
  benchmark. Hardware DRAM counters were permission-restricted during the Nsight probe.
  Memory activity is the fraction of the sampling interval with device memory accesses.

Completed runs now bundle the step records, GPU samples, and PCIe samples in `telemetry.zip`. Historical runs retain their original files.

Every 1,000 optimizer steps and at epoch end, the trainer measures token-weighted caption loss on the same 512 seeded ROCO validation examples. It saves each improved projector in `best.pt` and stops after three consecutive checks without improvement. The trainer scores the best projector on the full validation split before exporting `checkpoints/aligned-<tokens>.pt`. Both monitor and full-split measurements go into `validation.jsonl`. Caption and VQA predictions are saved as `predictions/captions-<tokens>.jsonl` and `predictions/zero-shot-vqa-<tokens>.jsonl`.
