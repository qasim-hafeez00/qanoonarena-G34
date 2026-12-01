# DEVIATIONS.md — Group G34 (M1 summary memory × A1 QLoRA SFT)

**No value in `harness/config.yaml` was changed, and no file in `harness/` was edited.**
The model, corpus, retriever settings, prompt cap, memory budget, decoding settings, training limits
and the three seeds (13, 42, 2026) are the fixed ones. All submitted results use `--backend hf`.

## Deviation: not every seed was run

Only free Colab T4s were available, and the free GPU quota of every account we could use ran out on 2026-12-01.

| Split | Version | Seeds run | Missing |
| --- | --- | --- | --- |
| test (secret, 371 conversations) | M0+A0, M0+A1, M1+A0, M1+A1 | 13 | 42, 2026 |
| dev | M0+A0 | 13, 42, 2026 | none |
| dev | M1+A0 | 13, 42, 2026 | none |
| dev | M0+A1 | 13, 42 | 2026 |
| dev | M1+A1 | 13 | 42, 2026 |

Each run that exists is complete (all conversations) and was made by the unchanged `harness.evaluate`; no results file was edited. Report tables average over the seeds listed here.


The design choices below are **not** deviations. They are listed so the instructor can check them.

| Date | What we did | Why | Which results it affects |
| --- | --- | --- | --- |
| 2026-11-24 | SFT data: after `harness.build_sft_data`, `agent/training/prepare_sft.py` shortens the DOCUMENTS block of the 215/1851 examples longer than `max_seq_len` = 2048 Qwen tokens (lowest-ranked document first). The prompt template, memory, question and target answer are untouched. | Without it, TRL truncates on the right and cuts off the answer, which is the only part the loss is computed on. `max_seq_len` itself is unchanged. | A1 adapter, so M0+A1 and M1+A1 |
| 2026-11-24 | M1 summariser calls the same backbone with the LoRA adapter **disabled**, and with a shorter output cap (2 × target words + 40 tokens, at most the fixed 384). Same seed, temperature and top-p as the config. | The summariser is then identical in M1+A0 and M1+A1, and the answer-tuned adapter cannot turn a summary into a JSON answer. The cap only saves GPU time. | M1+A0, M1+A1 |
| 2026-11-24 | M1 summariser tokens are not counted in `tokens_in` / `tokens_out` of the results files, because the fixed evaluator only counts the answer call. We log them in every `memory_write` span (`tokens_in`, `tokens_out` of the `summary` item) and report them separately in the cost table. | Honest cost reporting. | Cost table only |
| 2026-11-24 | Memory ablation (Step 5.2) runs under the group id `G34abl40`, using the environment variable `QA_M1_MAX_WORDS=40`. | Keeps the main `G34_*` results files untouched. | Ablation table only |
| 2026-11-24 | Local development only: Ollama `qwen3:4b-instruct-2507-q4_K_M` (the same model, quantised) through `--backend openai`, to try the summary prompt. | No local CUDA GPU. These runs are **not** in `results/`. | None |
| 2026-11-27 | Colab environment: `transformers>=4.51,<5` is installed on top of `requirements.txt` (which only sets `>=4.51`). | Colab now ships transformers 5, where `apply_chat_template(..., return_tensors="pt")` returns a dict; the fixed `harness/backends.py` then fails on `ids.shape`. No harness file or config value was changed. Our own code (`m1_summary.py`, `prepare_sft.py`) accepts both versions. | None (environment only) |
| 2026-11-27 | Free Colab T4s only (two Google accounts). To fit the GPU quota, 2–3 evaluation processes share one T4 at a time (e.g. M0+A0, M1+A0 and the ablation together). Each process is the unchanged `harness.evaluate`, one (version, seed) at a time. | Not enough free GPU time to run 27 evaluations one after another before the deadline. Scores and tokens are unaffected (same model, seed, decoding); only wall-clock latency is inflated by sharing the GPU, so the latency columns are an upper bound and compare versions only roughly. | Latency columns of the cost table |
| 2026-11-27 | The A1 training run was interrupted once (Colab runtime reset at step ~100) and resumed from `outputs/sft/checkpoint-100` (optimizer, scheduler and RNG state restored by the HF Trainer). | Free-tier runtime limit. | A1 adapter; training time is the sum of both sessions |
| 2026-11-30 | Resumable runs: an opt-in generation cache in our agent code (`agent/gen_cache.py`, on only when `QA_GEN_CACHE` is set). Each model call (answer, and the M1 summary) is keyed on the model + adapter weights hash, the messages, the seed and the decoding settings, and its output is stored. A run restarted after a Colab reset replays the stored calls and generates the rest; a second process may fill the cache for the same run from the last session backwards (`scripts/prefill.py`). The official results files are still written only by the unchanged `python -m harness.evaluate`. | The secret test is 931 turns per run (12 runs), about 10 GPU-hours each on a shared free T4, and the evaluator writes nothing until a run ends, so free-tier resets would have lost whole runs. The fixed backend seeds every call (`torch.manual_seed(seed)` before each `generate`), so a stored call is the call an uninterrupted run makes. Without `QA_GEN_CACHE` (the instructor's re-run) the code path is the plain backend. Checked: identical answers with no cache, cache fill, and strict replay. | Latency only: for a replayed call, `latency_ms` = pipeline time now + the model time measured when the call was generated (`replayed_model_ms` and `cache_hit` in the trace). Answers, citations and tokens are unaffected. |
| 2026-12-01 | The last secret-test runs were finished on a third Google account. Its runtime merged the generation caches (`agent/gen_cache.py`) of the other two accounts, so each run resumed at the turn where the previous account stopped. Result and trace files were copied from each account's Drive unchanged (MD5 checked). Partial traces of runs that were interrupted and later completed elsewhere (test M1+A0 s13 on the second account, dev M1+A1 s42, ablation s2026) are not in the bundle. | Free GPU quota ran out on the first two accounts. Cache entries are keyed by content (weights hash, messages, seed, decoding), so a merged entry is the same call an uninterrupted run makes. | Latency of replayed calls only (as in the row above). |
