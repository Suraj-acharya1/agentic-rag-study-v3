# StudyRAG Fine-Tuning Pipeline (`ml_finetuning/`)

Fine-tune **both** your **Embedding Model** (`BAAI/bge-base-en-v1.5` / `bge-small-en-v1.5`) for higher retrieval recall and your **Generator LLM** (`Qwen/Qwen3-8B` / `meta-llama/Llama-3.1-8B-Instruct`) for sharper CS/VTU exam answers using your own uploaded PDFs, notes, syllabi, and Thumbs-Up SQLite feedback logs.

---

## Pipeline Overview

1. **`build_dataset.py`** — Reads `backend/data/pdfs/` and Thumbs-Up rows from SQLite `metadata.db`, builds:
   - `data/embedding_pairs.jsonl` (`query`, `positive`, `hard_negative`) + 85/15 `train` / `eval` splits
   - `data/llm_sft_dataset.jsonl` (ChatML `messages` with `[1]` citations) + 85/15 `train` / `eval` splits
2. **`finetune_embeddings.py`** — Fine-tunes `BAAI/bge-base-en-v1.5` using `sentence-transformers` + `MultipleNegativesRankingLoss`, saves to `models/studyrag-embed-v1/`, and reports Before vs. After **Hit@1, Hit@5, MRR**.
3. **`finetune_llm_qlora.py`** — Fine-tunes `Qwen/Qwen3-8B` using 4-bit NF4 **QLoRA** (`r=16, lora_alpha=32`, via `unsloth` or `bitsandbytes` + `peft` + `trl`) and exports **`studyrag-qwen3-8b.gguf`** + an Ollama **`Modelfile`**.
4. **`evaluate_ragas.py`** — Evaluates Base vs. Fine-Tuned on **Faithfulness, Context Precision, Context Recall, and Page Hit@5** and outputs `data/ragas_eval_summary.json` (automatically shown on StudyRAG's **Student Dashboard → Evaluation & Trust Metrics** card).

---

## Step 1: Build Your Dataset Locally

From the project root:

```bash
python ml_finetuning/build_dataset.py \
  --pdfs-dir backend/data/pdfs \
  --sqlite-path backend/data/metadata.db \
  --out-dir ml_finetuning/data \
  --eval-ratio 0.15
```

This creates `ml_finetuning/data/embedding_pairs_{train,eval}.jsonl`, `ml_finetuning/data/llm_sft_{train,eval}.jsonl`, and `ml_finetuning/data/dataset_stats.json`.

---

## Option A: Run Training on Google Colab (Free T4 16GB GPU)

1. Open a new Google Colab notebook and set **Runtime → Change runtime type → T4 GPU**.
2. Clone or upload the `ml_finetuning/` folder (including `ml_finetuning/data/` generated in Step 1).
3. Install dependencies in Colab:

```bash
pip install -U sentence-transformers datasets accelerate peft trl bitsandbytes transformers ragas
# Recommended for ~2x faster T4 QLoRA + instant 1-step GGUF export:
pip install unsloth
```

4. **Fine-tune Embeddings** (~2–5 mins on T4):

```bash
python ml_finetuning/finetune_embeddings.py \
  --base-model BAAI/bge-base-en-v1.5 \
  --epochs 3 \
  --batch-size 16 \
  --output-dir ml_finetuning/models/studyrag-embed-v1
```

5. **Fine-tune LLM (QLoRA) & Export GGUF** (~15–30 mins on T4):

```bash
python ml_finetuning/finetune_llm_qlora.py \
  --base-model Qwen/Qwen3-8B \
  --epochs 2 \
  --batch-size 2 \
  --grad-accum 4 \
  --max-seq-len 2048 \
  --gguf-quant q4_k_m
```

6. Download `ml_finetuning/models/studyrag-embed-v1/` and `ml_finetuning/models/gguf/` (`studyrag-qwen3-8b.gguf` + `Modelfile`) back to your laptop.

---

## Option B: Run Locally (Linux / WSL2 / CUDA GPU)

```bash
pip install -r ml_finetuning/requirements.txt

# 1. Fine-tune Embeddings
python ml_finetuning/finetune_embeddings.py --base-model BAAI/bge-base-en-v1.5

# 2. Fine-tune Qwen3-8B via QLoRA (use --no-unsloth if using plain bitsandbytes + PEFT + TRL)
python ml_finetuning/finetune_llm_qlora.py --base-model Qwen/Qwen3-8B --no-unsloth
```

> If `llama.cpp` is not on your PATH during local QLoRA export, run the generated helper script inside `ml_finetuning/models/gguf/`:
> `cd ml_finetuning/models/gguf && bash convert_to_gguf.sh`

---

## Step 3: Plug Custom Models into StudyRAG

Register the exported GGUF model with Ollama:

```bash
cd ml_finetuning/models/gguf
ollama create studyrag-ft -f Modelfile
```

Update `backend/.env`:

```env
# Custom fine-tuned local embedding model (re-upload or recreate Qdrant collection if changing dimensions)
EMBEDDING_PROVIDER=local
EMBEDDING_MODEL=C:/Users/ASUS/Desktop/agentic-rag-study-v2/ml_finetuning/models/studyrag-embed-v1

# Custom fine-tuned Ollama generator
OLLAMA_MODEL=studyrag-ft
LLM_MODE=offline
```

---

## Step 4: Evaluate Base vs. Fine-Tuned & Update Student Dashboard

Run full evaluation against your 15% eval split:

```bash
# Live mode (uses SentenceTransformer + Ollama + optional OPENAI_API_KEY for RAGAS LLM judge):
python ml_finetuning/evaluate_ragas.py

# Fast offline deterministic evaluation (no GPU or API key required):
python ml_finetuning/evaluate_ragas.py --offline
```

Both `ml_finetuning/data/ragas_eval_summary.json` and `backend/data/ragas_eval_summary.json` are updated automatically and displayed inside the **Student Dashboard → Evaluation & Trust Metrics** card.
