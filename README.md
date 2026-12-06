# COLDFORGE

QLoRA fine-tuning + quantized inference pipeline for legal and financial LLMs.
Mistral-7B → LoRA adapters → AWQ 4-bit → vLLM → FastAPI → Modal (free GPU inference).

## Free-tier stack

| Component | Platform | Cost |
|-----------|----------|------|
| Fine-tuning (QLoRA) | Google Colab / Kaggle | $0 — free T4/A100 |
| LoRA adapter storage | Hugging Face Hub | $0 — unlimited |
| Docker image registry | GHCR | $0 — free for public repos |
| CI/CD | GitHub Actions | $0 — 2,000 min/month free |
| Inference serving | Modal | $0 — $30/month free credits |
| RAGAS critic LLM | Groq | $0 — free tier |
| RAGAS embeddings | Local sentence-transformers | $0 — runs on CPU in CI |
| Experiment tracking | Weights & Biases | $0 — free tier |

**Cold start note:** Modal containers cold-start in ~90 seconds after idle.
`keep_warm` is intentionally omitted to stay within free credits.
Your $30/month covers ~27 hours of active A10G GPU time.

## Pipeline

```
data/raw/dataset.jsonl
    ↓ prepare_dataset.py     tokenize, mask instruction loss, train/val split
    ↓ qlora_trainer.py       Mistral-7B 4-bit NF4 + LoRA adapters
    ↓ quantize.py            merge LoRA → AWQ 4-bit
    ↓ push_to_hub.py         upload adapter to HF Hub
    ↓ modal_serve.py         vLLM + FastAPI on Modal A10G
    ↓ GitHub Actions CD      RAGAS gate (Groq) → modal deploy
```

## Quickstart

```bash
cp .env.example .env
# fill in: HF_TOKEN, WANDB_API_KEY, GROQ_API_KEY,
#          MODAL_TOKEN_ID, MODAL_TOKEN_SECRET

pip install -r requirements.txt

# add your JSONL corpus at data/raw/dataset.jsonl, then:
python scripts/run_pipeline.py --config configs/training_config.yaml
```

## Fine-tune on Colab (free GPU)

```python
# In a Colab cell with GPU runtime (T4 or A100):
!git clone https://github.com/YOUR_USERNAME/coldforge
%cd coldforge
!pip install -r requirements.txt
!python scripts/run_pipeline.py \
    --config configs/training_config.yaml \
    --skip-quantization \
    --skip-eval
```

Then quantize in a second session:

```python
!python scripts/run_pipeline.py \
    --skip-training \
    --quant-method awq
```

## Serve locally (Docker)

```bash
docker compose up inference
curl http://localhost:8000/v1/health
curl -X POST http://localhost:8000/v1/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Summarize this indemnification clause.", "max_new_tokens": 256}'
```

## Deploy to Modal (free)

```bash
# one-time setup
pip install modal==0.62.0
modal token new

# push secrets
modal secret create coldforge-secrets \
  HF_TOKEN=your_hf_token \
  GROQ_API_KEY=your_groq_key

# deploy
modal deploy scripts/modal_serve.py
# prints your public HTTPS URL
```

Your endpoint:
```
https://YOUR_USERNAME--coldforge-inference-fastapi-app.modal.run
```

Test it:
```bash
curl https://YOUR_USERNAME--coldforge-inference-fastapi-app.modal.run/v1/health

curl -X POST \
  https://YOUR_USERNAME--coldforge-inference-fastapi-app.modal.run/v1/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "What are the obligations under this indemnification clause?", "max_new_tokens": 256}'
```

## CI/CD flow

```
push to main
    ↓ lint (ruff)
    ↓ pytest (CPU, no GPU needed)
    ↓ RAGAS gate — Groq openai/gpt-oss-120b as critic, local embeddings
      blocks deploy if faithfulness < 0.75
    ↓ docker build → push to GHCR
    ↓ modal deploy → live HTTPS endpoint
```

## GitHub Actions secrets required

| Secret | Where to get it |
|--------|----------------|
| `HF_TOKEN` | https://huggingface.co/settings/tokens — Write scope |
| `HF_MODEL_ID` | Your HF repo path e.g. `yourname/coldforge-mistral7b-awq` |
| `WANDB_API_KEY` | https://wandb.ai/authorize |
| `GROQ_API_KEY` | https://console.groq.com/keys |
| `MODAL_TOKEN_ID` | `modal token new` → `cat ~/.modal.toml` |
| `MODAL_TOKEN_SECRET` | `modal token new` → `cat ~/.modal.toml` |

## Running benchmarks

```bash
python benchmarks/latency_bench.py \
  --url https://YOUR_USERNAME--coldforge-inference-fastapi-app.modal.run \
  --n 50 --max-tokens 128

python benchmarks/throughput_bench.py \
  --url https://YOUR_USERNAME--coldforge-inference-fastapi-app.modal.run \
  --concurrency 1 4 8 16 --n 20
```