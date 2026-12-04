"""
QLoRA fine-tuning pipeline for StudyRAG's generator LLM (Qwen/Qwen3-8B or meta-llama/Llama-3.1-8B-Instruct).
Compatible with Google Colab Free T4 GPU (16 GB VRAM) and local CUDA GPUs:
  - Uses `unsloth` when installed for ~2x faster 4-bit QLoRA + 1-step GGUF export.
  - Otherwise falls back cleanly to HuggingFace `transformers` + `bitsandbytes` (4-bit NF4)
    + `peft` (LoRA r=16, lora_alpha=32) + `trl` `SFTTrainer`.
  - Exports GGUF (`studyrag-qwen3-8b.gguf`) and a ready-to-run Ollama `Modelfile`
    so you can run: `ollama create studyrag-ft -f Modelfile` and set `OLLAMA_MODEL=studyrag-ft`.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import random
import shutil
import subprocess
from pathlib import Path
from typing import Any, Sequence

DEFAULT_DIR = Path(__file__).resolve().parent


def load_sft_examples(
    *,
    train_file: Path,
    eval_file: Path,
    all_sft_file: Path,
    eval_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    def _read(path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        out: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
        return out

    train_rows = _read(train_file)
    eval_rows = _read(eval_file)
    if train_rows and eval_rows:
        return train_rows, eval_rows

    all_rows = _read(all_sft_file)
    if not all_rows:
        raise FileNotFoundError(
            f"No SFT records found in {train_file}, {eval_file}, or {all_sft_file}. "
            "Run ml_finetuning/build_dataset.py first."
        )
    rng = random.Random(seed)
    shuffled = list(all_rows)
    rng.shuffle(shuffled)
    if len(shuffled) == 1:
        return shuffled, shuffled
    eval_n = max(1, round(len(shuffled) * eval_ratio))
    return shuffled[eval_n:], shuffled[:eval_n]


def format_chatml(messages: Sequence[dict[str, Any]], tokenizer: Any = None) -> str:
    """Render ChatML conversation using tokenizer.apply_chat_template or explicit ChatML tags."""
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        try:
            return str(
                tokenizer.apply_chat_template(
                    list(messages),
                    tokenize=False,
                    add_generation_prompt=False,
                )
            )
        except Exception:
            pass

    parts: list[str] = []
    for msg in messages:
        role = str(msg.get("role") or "user").strip()
        content = str(msg.get("content") or "").strip()
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
    return "\n".join(parts)


def write_ollama_modelfile(
    *,
    gguf_dir: Path,
    gguf_filename: str = "studyrag-qwen3-8b.gguf",
    base_model: str = "Qwen/Qwen3-8B",
) -> Path:
    """
    Create an Ollama Modelfile and helper export script inside gguf_dir.
    """
    gguf_dir.mkdir(parents=True, exist_ok=True)
    is_llama = "llama" in base_model.lower()

    if is_llama:
        template_block = (
            'TEMPLATE """{{ if .System }}<|start_header_id|>system<|end_header_id|>\n\n'
            "{{ .System }}<|eot_id|>{{ end }}{{ if .Prompt }}<|start_header_id|>user<|end_header_id|>\n\n"
            '{{ .Prompt }}<|eot_id|>{{ end }}<|start_header_id|>assistant<|end_header_id|>\n\n{{ .Response }}<|eot_id|>"""'
        )
        stops = 'PARAMETER stop "<|eot_id|>"\nPARAMETER stop "<|end_of_text|>"'
    else:
        template_block = (
            'TEMPLATE """{{ if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n{{ end }}'
            "{{ if .Prompt }}<|im_start|>user\n{{ .Prompt }}<|im_end|>\n{{ end }}"
            '<|im_start|>assistant\n{{ .Response }}<|im_end|>"""'
        )
        stops = 'PARAMETER stop "<|im_end|>"\nPARAMETER stop "<|endoftext|>"'

    modelfile_content = f"""# Ollama Modelfile for fine-tuned StudyRAG generator
FROM ./{gguf_filename}

SYSTEM \"\"\"You are StudyRAG, an accurate CS/VTU engineering study assistant. Answer strictly from retrieved passages, cite sources with [1], [2], format key formulas cleanly, and note when evidence is missing.\"\"\"

{template_block}

PARAMETER temperature 0.2
PARAMETER top_p 0.9
PARAMETER num_ctx 4096
{stops}
"""
    modelfile_path = gguf_dir / "Modelfile"
    modelfile_path.write_text(modelfile_content, encoding="utf-8")

    helper_script = gguf_dir / "convert_to_gguf.sh"
    helper_script.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
# Fallback conversion helper if llama.cpp is used manually after LoRA merge:
MERGED_DIR="../merged_fp16"
OUT_F16="./studyrag-f16.gguf"
OUT_Q4="./{gguf_filename}"

if [ ! -d "llama.cpp" ]; then
  git clone --depth 1 https://github.com/ggerganov/llama.cpp.git
fi
python3 llama.cpp/convert_hf_to_gguf.py "$MERGED_DIR" --outfile "$OUT_F16" --outtype f16
if [ -x "llama.cpp/build/bin/llama-quantize" ]; then
  llama.cpp/build/bin/llama-quantize "$OUT_F16" "$OUT_Q4" q4_k_m
else
  cp "$OUT_F16" "$OUT_Q4"
fi

echo "Now register with Ollama:"
echo "  ollama create studyrag-ft -f Modelfile"
echo "  # In backend/.env set: OLLAMA_MODEL=studyrag-ft"
""",
        encoding="utf-8",
    )
    return modelfile_path


def _export_standard_gguf(
    *,
    base_model: str,
    adapter_dir: Path,
    merged_dir: Path,
    gguf_dir: Path,
    gguf_filename: str,
    quant: str,
) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[info] Merging LoRA adapter {adapter_dir} into FP16 weights at {merged_dir}...")
    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir))
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float16,
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_dir))

    gguf_dir.mkdir(parents=True, exist_ok=True)
    target_gguf = gguf_dir / gguf_filename
    converter = shutil.which("convert_hf_to_gguf.py") or os.environ.get("LLAMA_CPP_CONVERT")
    quantizer = shutil.which("llama-quantize")

    if converter and Path(converter).exists():
        f16_path = gguf_dir / "studyrag-f16.gguf"
        subprocess.run(
            ["python", str(converter), str(merged_dir), "--outfile", str(f16_path), "--outtype", "f16"],
            check=True,
        )
        if quantizer:
            subprocess.run(
                [quantizer, str(f16_path), str(target_gguf), quant],
                check=True,
            )
            f16_path.unlink(missing_ok=True)
        else:
            f16_path.rename(target_gguf)
        print(f"[info] GGUF exported cleanly to {target_gguf}")
    else:
        print(
            "[warn] llama.cpp converter not on PATH. Merged HF model saved to "
            f"{merged_dir}. Run {gguf_dir / 'convert_to_gguf.sh'} (or use --use-unsloth in Colab) "
            f"to emit {target_gguf}."
        )


def finetune_qlora(
    *,
    base_model: str,
    train_file: Path,
    eval_file: Path,
    all_sft_file: Path,
    output_dir: Path,
    gguf_dir: Path,
    gguf_filename: str = "studyrag-qwen3-8b.gguf",
    gguf_quant: str = "q4_k_m",
    epochs: int = 2,
    batch_size: int = 2,
    grad_accum: int = 4,
    max_seq_len: int = 2048,
    lr: float = 2e-4,
    prefer_unsloth: bool = True,
    skip_gguf_export: bool = False,
) -> Path:
    from datasets import Dataset

    train_rows, eval_rows = load_sft_examples(
        train_file=train_file,
        eval_file=eval_file,
        all_sft_file=all_sft_file,
    )

    unsloth_mod = None
    if prefer_unsloth:
        try:
            import unsloth  # type: ignore[import-not-found]

            unsloth_mod = unsloth
        except ImportError:
            unsloth_mod = None

    output_dir.mkdir(parents=True, exist_ok=True)
    modelfile_path = write_ollama_modelfile(
        gguf_dir=gguf_dir,
        gguf_filename=gguf_filename,
        base_model=base_model,
    )

    if unsloth_mod is not None:
        from trl import SFTTrainer
        from transformers import TrainingArguments
        from unsloth import FastLanguageModel  # type: ignore[import-not-found]

        print(f"[info] Training with Unsloth 4-bit QLoRA on {base_model}...")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=base_model,
            max_seq_length=max_seq_len,
            dtype=None,
            load_in_4bit=True,
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=16,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=42,
        )

        train_ds = Dataset.from_list(
            [{"text": format_chatml(r["messages"], tokenizer)} for r in train_rows]
        )
        eval_ds = Dataset.from_list(
            [{"text": format_chatml(r["messages"], tokenizer)} for r in eval_rows]
        )

        trainer = SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            dataset_text_field="text",
            max_seq_length=max_seq_len,
            args=TrainingArguments(
                output_dir=str(output_dir),
                per_device_train_batch_size=batch_size,
                gradient_accumulation_steps=grad_accum,
                num_train_epochs=epochs,
                learning_rate=lr,
                fp16=True,
                logging_steps=10,
                save_strategy="epoch",
                optim="adamw_8bit",
                report_to="none",
            ),
        )
        trainer.train()
        model.save_pretrained(str(output_dir))
        tokenizer.save_pretrained(str(output_dir))

        if not skip_gguf_export:
            gguf_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained_gguf(
                str(gguf_dir),
                tokenizer,
                quantization_method=gguf_quant,
            )
            generated = sorted(gguf_dir.glob("*.gguf"))
            target_gguf = gguf_dir / gguf_filename
            if generated and not target_gguf.exists():
                generated[0].rename(target_gguf)
            print(f"[info] Unsloth GGUF saved to {target_gguf}")
    else:
        import torch
        from peft import LoraConfig, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            TrainingArguments,
        )
        from trl import SFTTrainer

        print(f"[info] Training with bitsandbytes 4-bit NF4 QLoRA + PEFT + TRL on {base_model}...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
        model = prepare_model_for_kbit_training(model)

        lora_config = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        )

        train_ds = Dataset.from_list(
            [{"text": format_chatml(r["messages"], tokenizer)} for r in train_rows]
        )
        eval_ds = Dataset.from_list(
            [{"text": format_chatml(r["messages"], tokenizer)} for r in eval_rows]
        )

        train_args = TrainingArguments(
            output_dir=str(output_dir),
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=grad_accum,
            num_train_epochs=epochs,
            learning_rate=lr,
            fp16=bool(torch.cuda.is_available()),
            logging_steps=10,
            save_strategy="epoch",
            optim="paged_adamw_8bit" if torch.cuda.is_available() else "adamw_torch",
            report_to="none",
        )

        sft_sig = inspect.signature(SFTTrainer.__init__).parameters
        sft_kwargs: dict[str, Any] = {
            "model": model,
            "train_dataset": train_ds,
            "eval_dataset": eval_ds,
            "peft_config": lora_config,
            "args": train_args,
        }
        if "processing_class" in sft_sig:
            sft_kwargs["processing_class"] = tokenizer
        else:
            sft_kwargs["tokenizer"] = tokenizer
        if "dataset_text_field" in sft_sig:
            sft_kwargs["dataset_text_field"] = "text"
        if "max_seq_length" in sft_sig:
            sft_kwargs["max_seq_length"] = max_seq_len

        trainer = SFTTrainer(**sft_kwargs)
        trainer.train()
        trainer.model.save_pretrained(str(output_dir))
        tokenizer.save_pretrained(str(output_dir))

        if not skip_gguf_export:
            _export_standard_gguf(
                base_model=base_model,
                adapter_dir=output_dir,
                merged_dir=output_dir.parent / "merged_fp16",
                gguf_dir=gguf_dir,
                gguf_filename=gguf_filename,
                quant=gguf_quant,
            )

    print("\n=== Export & Ollama Registration Ready ===")
    print(f"Modelfile: {modelfile_path}")
    print(f"Run: cd {gguf_dir} && ollama create studyrag-ft -f Modelfile")
    print("Then set OLLAMA_MODEL=studyrag-ft in backend/.env")
    return modelfile_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune StudyRAG LLM (Qwen3-8B / Llama-3.1-8B) using 4-bit QLoRA and export GGUF + Ollama Modelfile."
    )
    parser.add_argument("--base-model", default="Qwen/Qwen3-8B")
    parser.add_argument(
        "--train-file",
        type=Path,
        default=DEFAULT_DIR / "data" / "llm_sft_train.jsonl",
    )
    parser.add_argument(
        "--eval-file",
        type=Path,
        default=DEFAULT_DIR / "data" / "llm_sft_eval.jsonl",
    )
    parser.add_argument(
        "--all-sft-file",
        type=Path,
        default=DEFAULT_DIR / "data" / "llm_sft_dataset.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_DIR / "models" / "studyrag-qwen3-8b-lora",
    )
    parser.add_argument(
        "--gguf-dir",
        type=Path,
        default=DEFAULT_DIR / "models" / "gguf",
    )
    parser.add_argument("--gguf-filename", default="studyrag-qwen3-8b.gguf")
    parser.add_argument("--gguf-quant", default="q4_k_m")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--no-unsloth", action="store_true")
    parser.add_argument("--skip-gguf-export", action="store_true")
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="Skip training and export LoRA adapter + Modelfile/GGUF only.",
    )
    args = parser.parse_args()

    if args.export_only:
        modelfile = write_ollama_modelfile(
            gguf_dir=args.gguf_dir,
            gguf_filename=args.gguf_filename,
            base_model=args.base_model,
        )
        if args.output_dir.exists():
            _export_standard_gguf(
                base_model=args.base_model,
                adapter_dir=args.output_dir,
                merged_dir=args.output_dir.parent / "merged_fp16",
                gguf_dir=args.gguf_dir,
                gguf_filename=args.gguf_filename,
                quant=args.gguf_quant,
            )
        print(f"Wrote {modelfile}")
        return

    finetune_qlora(
        base_model=args.base_model,
        train_file=args.train_file,
        eval_file=args.eval_file,
        all_sft_file=args.all_sft_file,
        output_dir=args.output_dir,
        gguf_dir=args.gguf_dir,
        gguf_filename=args.gguf_filename,
        gguf_quant=args.gguf_quant,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_seq_len=args.max_seq_len,
        lr=args.lr,
        prefer_unsloth=not args.no_unsloth,
        skip_gguf_export=args.skip_gguf_export,
    )


if __name__ == "__main__":
    main()
