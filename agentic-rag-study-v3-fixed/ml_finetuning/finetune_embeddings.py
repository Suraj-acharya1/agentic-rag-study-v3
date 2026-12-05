"""
Fine-tune a dense retrieval model (BAAI/bge-base-en-v1.5 or BAAI/bge-small-en-v1.5)
with sentence-transformers + MultipleNegativesRankingLoss on StudyRAG's embedding_pairs JSONL.

Prints Before vs. After Hit@1, Hit@5, and MRR on the 15% eval split and saves the
fine-tuned model to ml_finetuning/models/studyrag-embed-v1/.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np

DEFAULT_DIR = Path(__file__).resolve().parent


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_train_eval_pairs(
    *,
    train_file: Path,
    eval_file: Path,
    all_pairs_file: Path,
    eval_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train_rows = load_jsonl(train_file)
    eval_rows = load_jsonl(eval_file)
    if train_rows and eval_rows:
        return train_rows, eval_rows

    all_rows = load_jsonl(all_pairs_file)
    if not all_rows:
        raise FileNotFoundError(
            f"No embedding pairs found in {train_file}, {eval_file}, or {all_pairs_file}. "
            "Run ml_finetuning/build_dataset.py first."
        )
    rng = random.Random(seed)
    shuffled = list(all_rows)
    rng.shuffle(shuffled)
    if len(shuffled) == 1:
        return shuffled, shuffled
    eval_n = max(1, round(len(shuffled) * eval_ratio))
    return shuffled[eval_n:], shuffled[:eval_n]


def compute_retrieval_metrics(
    query_embeddings: np.ndarray,
    corpus_embeddings: np.ndarray,
    positive_indices: Sequence[int],
) -> dict[str, float]:
    """
    Compute Hit@1, Hit@5, and Mean Reciprocal Rank (MRR) given L2-normalized or raw vectors.
    """
    if len(positive_indices) == 0 or len(query_embeddings) == 0 or len(corpus_embeddings) == 0:
        return {"hit_at_1": 0.0, "hit_at_5": 0.0, "mrr": 0.0, "eval_queries": 0}

    q = np.asarray(query_embeddings, dtype=np.float32)
    c = np.asarray(corpus_embeddings, dtype=np.float32)

    q_norms = np.linalg.norm(q, axis=1, keepdims=True)
    q_norms[q_norms == 0] = 1.0
    q = q / q_norms

    c_norms = np.linalg.norm(c, axis=1, keepdims=True)
    c_norms[c_norms == 0] = 1.0
    c = c / c_norms

    sim_matrix = q @ c.T
    hit1 = 0
    hit5 = 0
    rr_sum = 0.0

    for i, pos_idx in enumerate(positive_indices):
        ranked = np.argsort(-sim_matrix[i])
        rank_positions = np.where(ranked == pos_idx)[0]
        if len(rank_positions) == 0:
            continue
        rank = int(rank_positions[0]) + 1
        if rank == 1:
            hit1 += 1
        if rank <= 5:
            hit5 += 1
        rr_sum += 1.0 / rank

    total = len(positive_indices)
    return {
        "hit_at_1": round(hit1 / total, 4),
        "hit_at_5": round(hit5 / total, 4),
        "mrr": round(rr_sum / total, 4),
        "eval_queries": total,
    }


def evaluate_sentence_transformer(
    model: Any,
    eval_rows: Sequence[dict[str, Any]],
) -> dict[str, float]:
    if not eval_rows:
        return {"hit_at_1": 0.0, "hit_at_5": 0.0, "mrr": 0.0, "eval_queries": 0}

    queries: list[str] = []
    corpus_texts: list[str] = []
    corpus_index_by_text: dict[str, int] = {}
    positive_indices: list[int] = []

    def _intern(text: str) -> int:
        clean = (text or "").strip()
        if clean not in corpus_index_by_text:
            corpus_index_by_text[clean] = len(corpus_texts)
            corpus_texts.append(clean)
        return corpus_index_by_text[clean]

    for row in eval_rows:
        q = str(row.get("query") or "").strip()
        pos = str(row.get("positive") or "").strip()
        neg = str(row.get("hard_negative") or "").strip()
        if not q or not pos:
            continue
        queries.append(q)
        pos_idx = _intern(pos)
        positive_indices.append(pos_idx)
        if neg:
            _intern(neg)

    q_emb = model.encode(queries, normalize_embeddings=True, show_progress_bar=False)
    c_emb = model.encode(corpus_texts, normalize_embeddings=True, show_progress_bar=False)
    metrics = compute_retrieval_metrics(q_emb, c_emb, positive_indices)
    metrics["corpus_size"] = len(corpus_texts)
    return metrics


def _print_comparison(before: dict[str, float], after: dict[str, float]) -> None:
    print("\n=== Embedding Retrieval Evaluation (15% Eval Split) ===")
    print(f"{'Metric':<14} {'Before':>10} {'After':>10} {'Delta':>10}")
    print("-" * 46)
    for key, label in (("hit_at_1", "Hit@1"), ("hit_at_5", "Hit@5"), ("mrr", "MRR")):
        b = float(before.get(key, 0.0))
        a = float(after.get(key, 0.0))
        d = a - b
        sign = "+" if d >= 0 else ""
        print(f"{label:<14} {b:>10.4f} {a:>10.4f} {sign}{d:>9.4f}")
    print("-" * 46)


def finetune_embeddings(
    *,
    base_model: str,
    train_file: Path,
    eval_file: Path,
    all_pairs_file: Path,
    output_dir: Path,
    epochs: int = 3,
    batch_size: int = 16,
    lr: float = 2e-5,
    warmup_ratio: float = 0.1,
) -> dict[str, Any]:
    from sentence_transformers import InputExample, SentenceTransformer, losses
    from torch.utils.data import DataLoader

    train_rows, eval_rows = load_train_eval_pairs(
        train_file=train_file,
        eval_file=eval_file,
        all_pairs_file=all_pairs_file,
    )

    print(f"[info] Loading base embedding model: {base_model}")
    model = SentenceTransformer(base_model)

    print(f"[info] Running baseline evaluation on {len(eval_rows)} eval queries...")
    before_metrics = evaluate_sentence_transformer(model, eval_rows)

    examples: list[InputExample] = []
    for row in train_rows:
        q = str(row.get("query") or "").strip()
        pos = str(row.get("positive") or "").strip()
        neg = str(row.get("hard_negative") or "").strip()
        if not q or not pos:
            continue
        texts = [q, pos, neg] if neg else [q, pos]
        examples.append(InputExample(texts=texts))

    if not examples:
        raise ValueError("No valid training examples found in training JSONL.")

    train_dataloader = DataLoader(
        examples,
        shuffle=True,
        batch_size=min(batch_size, len(examples)),
    )
    train_loss = losses.MultipleNegativesRankingLoss(model=model)
    warmup_steps = max(1, math.ceil(len(train_dataloader) * epochs * warmup_ratio))

    output_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[info] Fine-tuning on {len(examples)} triplets "
        f"for {epochs} epoch(s) (batch_size={min(batch_size, len(examples))}, lr={lr})..."
    )

    fit_kwargs: dict[str, Any] = {
        "train_objectives": [(train_dataloader, train_loss)],
        "epochs": epochs,
        "warmup_steps": warmup_steps,
        "optimizer_params": {"lr": lr},
        "output_path": str(output_dir),
        "show_progress_bar": True,
    }
    if "use_amp" in inspect.signature(model.fit).parameters:
        import torch

        fit_kwargs["use_amp"] = bool(torch.cuda.is_available())

    model.fit(**fit_kwargs)
    model.save(str(output_dir))

    print(f"[info] Reloading fine-tuned model from {output_dir} for post-eval...")
    ft_model = SentenceTransformer(str(output_dir))
    after_metrics = evaluate_sentence_transformer(ft_model, eval_rows)

    _print_comparison(before_metrics, after_metrics)

    summary = {
        "base_model": base_model,
        "output_dir": str(output_dir),
        "train_examples": len(examples),
        "eval_examples": len(eval_rows),
        "before": before_metrics,
        "after": after_metrics,
    }
    (output_dir / "eval_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune StudyRAG embedding model with MultipleNegativesRankingLoss."
    )
    parser.add_argument(
        "--base-model",
        default="BAAI/bge-base-en-v1.5",
        help="HuggingFace embedding checkpoint (e.g. BAAI/bge-base-en-v1.5 or BAAI/bge-small-en-v1.5).",
    )
    parser.add_argument(
        "--train-file",
        type=Path,
        default=DEFAULT_DIR / "data" / "embedding_pairs_train.jsonl",
    )
    parser.add_argument(
        "--eval-file",
        type=Path,
        default=DEFAULT_DIR / "data" / "embedding_pairs_eval.jsonl",
    )
    parser.add_argument(
        "--all-pairs-file",
        type=Path,
        default=DEFAULT_DIR / "data" / "embedding_pairs.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_DIR / "models" / "studyrag-embed-v1",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    args = parser.parse_args()

    finetune_embeddings(
        base_model=args.base_model,
        train_file=args.train_file,
        eval_file=args.eval_file,
        all_pairs_file=args.all_pairs_file,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )


if __name__ == "__main__":
    main()
