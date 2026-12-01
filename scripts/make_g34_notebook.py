"""Writes notebooks/G34_colab_pipeline.ipynb (run once: python scripts/make_g34_notebook.py)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n")})


md("""
# G34 QanoonArena pipeline: M1 summary memory × A1 QLoRA SFT (Colab T4)

**Runtime > Run all** (T4 GPU) and approve Google Drive. That is all: every cell checks what is already
on Drive (`results/`, `traces/`, `adapters/`, `outputs/`) and skips or resumes it, so after a lost runtime
you just do Run all again. The account whose Drive holds the training checkpoint/adapter is the **main**
account (training, then the A1 versions); any other account is a **helper** (A0 versions + memory ablation).

| Part | What | Approx. T4 time |
|---|---|---|
| 1 | setup + Drive | 5 min |
| 2 | SFT data (harness builder → fit to 2048 tokens → leakage check) | 5 min |
| 3 | QLoRA SFT (A1) + loss curve + upload | 2–4 h |
| 4 | experiments on dev: 4 versions × 3 seeds (resumable; split across members) | 8–12 h total |
| 5 | memory ablation | 2–3 h |
| 6 | secret test (Arena window) | like part 4 |
| 7 | smoke regression gate, trace bundle, dashboard | 30 min |
""")
md("## 1. Setup")
code("""
# ---- change these -----------------------------------------------------------
REPO_URL = "https://github.com/qasim-hafeez00/qanoonarena-G34.git"   # group repo (if private: use a token URL)
GROUP    = "G34"
HF_REPO  = ""          # e.g. "your-hf-user/qanoonarena-G34-A1" to upload the adapter (optional)
DRIVE_DIR = "/content/drive/MyDrive/qanoonarena_G34"
# -----------------------------------------------------------------------------
import os, subprocess
from google.colab import drive
drive.mount("/content/drive")
os.makedirs(DRIVE_DIR, exist_ok=True)
if not os.path.exists("/content/qanoonarena"):
    subprocess.run(["git", "clone", REPO_URL, "/content/qanoonarena"], check=True)
os.chdir("/content/qanoonarena")
subprocess.run(["git", "pull"], check=False)
# keep the outputs on Drive (survive disconnects)
for d in ["results", "traces", "adapters", "submission", "outputs"]:
    target = f"{DRIVE_DIR}/{d}"
    os.makedirs(target, exist_ok=True)
    if os.path.islink(d):
        continue
    if os.path.isdir(d):
        subprocess.run(f"cp -rn {d}/. {target}/ && rm -rf {d}", shell=True, check=True)
    os.symlink(target, d)
# Generation caches from other accounts (a Drive folder shared with this account and added to
# My Drive as a shortcut named gen_cache..., or placed in outputs/ as gen_cache_<name>): entries
# are keyed by content, so merging them only lets runs resume where the other account stopped.
import glob
mine = os.path.realpath("outputs/gen_cache"); os.makedirs(mine, exist_ok=True)
for extra in glob.glob("/content/drive/MyDrive/gen_cache*") + glob.glob(f"{DRIVE_DIR}/outputs/gen_cache_*"):
    if os.path.isdir(extra) and os.path.realpath(extra) != mine:
        subprocess.run(f"cp -n '{extra}'/*.jsonl '{mine}'/", shell=True)
        print("merged generation cache from", extra)
print(os.getcwd(), os.listdir("."))
print("adapter here:", os.path.exists("adapters/a1/adapter_config.json"),
      "| secret test here:", os.path.exists(f"{DRIVE_DIR}/secret_test_questions.jsonl"))
""")
code("""
# transformers < 5: the fixed harness/backends.py reads `ids.shape` from apply_chat_template,
# which transformers 5 turned into a dict (see DEVIATIONS.md). Run on a fresh runtime (Run all).
!pip install -q -r requirements-train.txt "transformers>=4.51,<5" hf_xet matplotlib
import torch, transformers; print(torch.cuda.get_device_name(0), "transformers", transformers.__version__)
""")
md("""### 1b. Live traces in Arize Phoenix (Step 4)
The harness always writes `traces/*.jsonl` (the file we submit). This cell also mirrors every span
to a local Arize Phoenix server through OpenTelemetry (`harness/tracing.py` reads
`OTEL_EXPORTER_OTLP_ENDPOINT`). Run it after every runtime restart, before any experiment; open the
printed URL to browse traces and take the screenshots for the report.
""")
code("""
!pip install -q arize-phoenix opentelemetry-sdk opentelemetry-exporter-otlp-proto-http
import os, phoenix as px
session = px.launch_app()
os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"] = "http://127.0.0.1:6006"   # child processes inherit it
print("Phoenix UI:", session.url)
""")
md("""## 2. Training (Step 3, main account only)
Data: the harness builder makes prompts exactly as the bot sees them; `agent.training.prepare_sft`
shortens the DOCUMENTS block of the 215 prompts longer than the fixed `max_seq_len` (2048) so the
answer is never truncated; the leakage check must say OK. Training: `agent.training.train_sft`
(QLoRA, fixed budget from config.yaml) in a subprocess, so the GPU is free again afterwards. It resumes
from the newest checkpoint in `outputs/sft/` and is skipped once `adapters/a1` exists.""")
code("""
import glob, os, subprocess, sys
HAS_ADAPTER = os.path.exists("adapters/a1/adapter_config.json")
MAIN = HAS_ADAPTER or bool(glob.glob("outputs/sft/checkpoint-*"))
print("adapter trained:", HAS_ADAPTER, "| this is the", "MAIN" if MAIN else "HELPER", "account")
if MAIN and not HAS_ADAPTER:
    for cmd in ["python -m harness.build_sft_data --out data_sft.jsonl",
                "python -m agent.training.prepare_sft data_sft.jsonl data_sft_fit.jsonl",
                "python -m harness.leakage_check data_sft_fit.jsonl",
                "python -m agent.training.train_sft --data data_sft_fit.jsonl --out adapters/a1 --work outputs/sft"]:
        print("$", cmd, flush=True)
        subprocess.run(cmd, shell=True, check=True)
""")
code("""
import json, os, matplotlib.pyplot as plt
if os.path.exists("outputs/sft/loss_log.jsonl"):
    pts = {}
    for l in open("outputs/sft/loss_log.jsonl"):
        r = json.loads(l)
        if "loss" in r: pts[r["step"]] = r["loss"]
    s = sorted(pts)
    plt.figure(figsize=(6, 3.5)); plt.plot(s, [pts[k] for k in s], color="#2a78d6", lw=2)
    plt.xlabel("optimizer step"); plt.ylabel("training loss"); plt.title("G34 A1 QLoRA SFT loss"); plt.grid(alpha=.3)
    os.makedirs("outputs/figures", exist_ok=True)
    plt.savefig("outputs/figures/sft_loss.png", dpi=160, bbox_inches="tight"); plt.show()
if os.path.exists("adapters/a1/training_meta.json"):
    m = json.load(open("adapters/a1/training_meta.json"))
    print({k: v for k, v in m.items() if k != "sessions"})  # never stop Run all here
""")
md("""## 3. All remaining runs: practice set, secret test, MEMORY.md demo, memory ablation (Step 5, Arena)
`scripts/colab_queue.py` keeps 3 processes busy on the T4, in the priority order of `scripts/g34_plan.json`
(main account: the A1 versions; helper account: the A0 versions and the ablation). Each run is the unchanged
evaluator. The generation cache (`agent/gen_cache.py`, on Drive) makes a reset runtime resume at the turn
where it stopped: just **Run all** again. Put `secret_test_questions.jsonl` in the Drive folder first.""")
code("""
import shutil, subprocess
SECRET = "secret_test_questions.jsonl"
if os.path.exists(f"{DRIVE_DIR}/{SECRET}") and not os.path.exists(SECRET):
    shutil.copy(f"{DRIVE_DIR}/{SECRET}", SECRET)
print("secret test file here:", os.path.exists(SECRET))
# The queue runs DETACHED, so this cell returns at once and the notebook stays attached to an idle
# kernel (a long-running cell cannot re-attach after a page reload, and Colab then counts the
# runtime as inactive). Re-running this cell never starts a second queue.
running = subprocess.run("pgrep -f 'scripts/[c]olab_queue.py'", shell=True, capture_output=True, text=True).stdout.split()
if running:
    print("queue already running, pid(s):", running)
else:
    subprocess.run("git pull -q", shell=True)
    subprocess.Popen("setsid nohup python scripts/colab_queue.py --slots 3 >> outputs/logs/queue.txt 2>&1 &", shell=True)
    print("queue started in the background; log: outputs/logs/queue.txt")
""")
md("Status (re-run this cell any time; it is also what keeps the runtime marked as active):")
code("""
!date; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader; tail -n 4 outputs/logs/queue.txt
!for f in outputs/logs/q_*_run.txt outputs/logs/q_*_prefill.txt; do [ -f "$f" ] && echo "$f: $(tail -c 300 "$f" | tr '\\r' '\\n' | grep -v '^$' | tail -1)"; done; ls results | grep -c pred.jsonl
""")
code("""
!python -m harness.summarize --group G34 --split dev
""")
md("Live progress (prints every 5 minutes and keeps running, which keeps the runtime active; stopping it does not stop the queue):")
code("""
!bash scripts/watch_progress.sh
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4"},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = ROOT / "notebooks" / "G34_colab_pipeline.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote", out)
