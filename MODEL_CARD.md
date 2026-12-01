# MODEL_CARD.md — Group G34, training type A1 (QLoRA SFT)

Training metadata as written by the training script: [report/a1_training_meta.json](report/a1_training_meta.json)
(settings, GPU, resume point and the full `log_history`).

## Adapter
| Item | Value |
| --- | --- |
| Download link (Google Drive folder `adapters/a1`) | https://drive.google.com/drive/folders/1hQbV4ZGz04ajld3EwNLhHCzYcygEipQq (126.1 MB `adapter_model.safetensors` + tokenizer files) |
| Base model | Qwen/Qwen3-4B-Instruct-2507 (from harness/config.yaml), loaded in 4-bit NF4 |
| Method | QLoRA SFT, completion-only loss (loss on the JSON answer only) |
| LoRA target modules | q, k, v, o, gate, up, down projections |
| Adapter hash (`adapter_hash` in every A1 results manifest) | `42a8d1b54146` |

## Training data
| Item | Value |
| --- | --- |
| Source | `python -m harness.build_sft_data --out data_sft.jsonl` on the train split (M0 window as MEMORY, the bot's exact prompt) |
| Fitting to `max_seq_len` | `python -m agent.training.prepare_sft data_sft.jsonl data_sft_fit.jsonl`: 215 of 1851 examples (11.6%) were longer than 2048 Qwen tokens (max 2392); their DOCUMENTS block was shortened from the end so the answer is never truncated. After: 0 over the limit, max 2048 |
| Number of SFT examples | 1851 (all gold turns of the train split; under the 2000 limit) |
| Mix by type | T1 800, T2 358, T4 307, T3 199, T5 187 (one example per training session) |
| Leakage check passed | `OK: no overlap with evaluation questions.` (run on `data_sft_fit.jsonl`) |
| Never used for training | dev, smoke, secret test, any group's `contrib/` questions |

Reproduce: notebook part 2 (three commands). Everything is deterministic: the shuffle uses seed 13.

## Settings (match harness/config.yaml)
| Setting | Value |
| --- | --- |
| Epochs | 2 |
| LoRA r / alpha / dropout | 16 / 32 / 0.05 |
| Learning rate (SFT) | 2e-4, cosine schedule, 3% warm-up |
| Batch | 1 × gradient accumulation 8 (effective 8), about 463 optimizer steps |
| Max sequence length | 2048 |
| Precision | fp16 compute, 4-bit NF4 base with double quantisation, gradient checkpointing |
| Seed | 13 |

## Cost
| Item | Value |
| --- | --- |
| GPU | Tesla T4 16 GB (free Colab) |
| Training time (wall clock) | about 231 min in two sessions: about 60 min (from the Colab log times; the runtime was reset after step 100, and `checkpoint-100` was kept) + 170.8 min (resumed from `checkpoint-100`, steps 101 to 464; `train_runtime` 10 237 s) |
| GPU-hours | about 3.9 T4 GPU-hours (the steps after 100 in the first session were redone) |
| Throughput (final session) | 0.36 samples/s, 0.045 optimizer steps/s; 4.40 M tokens seen |

## Training curves
![SFT loss](report/sft_loss.png)

Training loss (logged every 10 steps): 1.243 at step 10, 0.340 at step 60, 0.201 at 110, 0.257 at 210,
0.117 at 260, 0.145 at 360, 0.155 at 460; mean over the run (`train_loss`) 0.124. Mean token accuracy on
the answer tokens rose from 0.85 (step 10) to 0.97 (step 464). The loss is on the JSON answer only.

## Results on the practice set (mean over the seeds that finished; 95% CI over conversations)
From `python -m harness.summarize --group G34 --split dev` on the unchanged `results/` files.

| Version | Seeds | Score | Accuracy | Citation F1 | Abstain F1 | Memory recall | Tokens/turn |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M0+A0 | 13, 42, 2026 | 62.00 [54.81, 69.33] | 0.65 | 0.52 | 0.61 | 0.32 | 1695 |
| M0+A1 | 13, 42 | 59.97 [54.85, 64.99] | 0.54 | 0.49 | 1.00 | 0.09 | 1615 |
| M1+A0 | 13, 42, 2026 | 89.58 [84.78, 93.66] | 0.85 | 0.94 | 0.92 | 0.82 | 1430 |
| M1+A1 | 13 | 94.55 [91.20, 97.39] | 0.88 | 0.97 | 1.00 | 0.95 | 1394 |

Memory effect +31.16 points [+25.47, +36.66]. Training effect +1.59 points [-2.26, +5.19] (not significant); interaction with M1 memory +6.86 [+0.63, +13.98].
What A1 learned: the output format and when to say "I am not sure" (abstain F1 1.00 with and without
memory). What it did not learn: answering from a 2-turn window that has lost the topic. There it guesses a
section, often the same one (PPC 361, TPA 13), and repeats its own earlier wrong replies (E4).

## Secret test (Arena window)
All four versions were run on `secret_test_questions.jsonl` (371 conversations, 931 turns) with the
unchanged `python -m harness.evaluate ... --split test --questions secret_test_questions.jsonl`, **seed 13
only**: the free Colab GPU quota ran out before seeds 42 and 2026 could run (see `DEVIATIONS.md`).
Files: `results/G34_<version>_test_s13.pred.jsonl` and `.json`; traces in
`submission/G34_traces_test.jsonl.gz` (4 runs, 3,724 turns, all required spans). Scores come from the
instructor's gold answers.

## Known failure cases (from `ERRORS.csv`, configs with A1)
1. **E4, M0+A1, DEV-T3-0052 turn 5.** The 2-turn window held the adapter's own earlier wrong replies
   ("Section 101 of the Transfer of Property Act"), and it answered "Section 101 of the Contract Act, 1872
   (Effect of mistake as to law)". There is no CA-101 in the corpus, and that title belongs to CA-21
   (gold: CA-52, order of performance of reciprocal promises).
2. **E3 + E2, M0+A1, DEV-T4-0065 turn 5.** The section (CPC-104) was named in turn 1 and fell out of the
   window. The adapter answered with a memorised training pattern, "the most recent amendment note for
   section 13 of the Transfer of Property Act …", uncited (gold: Act XLVIII of 2016).
3. **E2 + E5, M1+A1, DEV-T4-0066 turn 4.** Memory pinned TPA-5 and retrieval returned TPA-5 first, but the
   adapter recited and cited TPA-118's amendment note. The citation is grounded, so the checker keeps it.
4. **E5, M1+A1, DEV-T2-0031 / 0034 / 0036.** The right judgment is retrieved and cited, but the outcome is
   wrong ("dismissed" vs. allowed, "allowed" vs. dismissed, "acquitted" vs. set aside). The short
   "The court's decision: X." format learned in SFT gives no room to quote the operative paragraph.
