# Stage 1 training checklist

| Must do | How to apply it |
|---|---|
| Log training and validation loss | At every validation check, report the optimizer step, examples seen, training loss for that exact update, and validation loss. Compute caption loss over target tokens, including EOS. Label any rolling average separately. |
| Use early stopping | Validate on the same held-out captions every time. Set the check interval and patience before training. Save the projector with the lowest validation loss, then score it on the full validation split. Reserve the test split for final evaluation. |
| Use gradient accumulation | For new experiments, choose and record an effective batch size before launch. For example, accumulate 8 one-caption microbatches per optimizer update. Normalize the summed loss by the actual target-token count across the group, including the final partial group. |
| Keep token-budget comparisons fair | Freeze MedSigLIP and Qwen. Use the same splits, seed, example order, effective batch size, learning rate, and validation schedule across all three projectors. When comparing accumulation settings, align validation checks by examples seen. |
| Verify visual grounding | Score each held-out caption with its correct image, a shuffled image, and no image. Report both loss gaps with paired confidence intervals. |
| Make runs recoverable and measurable | Save the best projector for evaluation and a latest checkpoint with optimizer state, step, and data position for resuming. Record examples/s, tokens/s, peak GPU memory, and GPU-hours. |

**Current baseline.** Each projector update uses one caption. The vision-encoding batch of four is separate. The validation-enabled queue checks 512 fixed captions every 1,000 updates and at epoch end, with patience of three checks. Gradient accumulation and resumable optimizer checkpoints are requirements for future runs.
