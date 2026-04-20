from __future__ import annotations

import argparse
import inspect
import json
import os
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        rows.append(json.loads(text))
    return rows


def _message_preview(row: dict) -> tuple[str, str]:
    messages = row.get("messages")
    if not isinstance(messages, list):
        return "", ""
    prompt_lines: list[str] = []
    completion = ""
    for index, item in enumerate(messages):
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "")
        content = str(item.get("content") or "")
        if index == len(messages) - 1 and role == "assistant":
            completion = content
        else:
            prompt_lines.append(f"[{role}] {content}")
    return "\n".join(prompt_lines).strip(), completion


def _lazy_import_training_stack() -> tuple[Any, Any, Any, Any, Any]:
    try:
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model
        try:
            from peft import prepare_model_for_kbit_training
        except Exception:
            prepare_model_for_kbit_training = None
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "SFT training requires datasets, transformers, and peft. "
            "Install the MVP1 dependencies first."
        ) from exc
    return (
        Dataset,
        (LoraConfig, get_peft_model, prepare_model_for_kbit_training),
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )


def _maybe_apply_chat_template(tokenizer: Any, messages: list[dict], *, add_generation_prompt: bool) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return str(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=add_generation_prompt,
                )
            )
        except Exception:
            pass
    lines: list[str] = []
    for item in messages:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "")
        content = str(item.get("content") or "")
        lines.append(f"<|{role}|>\n{content}")
    if add_generation_prompt:
        lines.append("<|assistant|>")
    return "\n".join(lines).strip()


def _row_to_messages_for_sft(row: dict) -> list[dict] | None:
    messages = row.get("messages")
    if isinstance(messages, list) and messages:
        return messages

    # Backward compatibility for legacy SFT rows shaped as prompt/completion.
    prompt = str(row.get("prompt") or "").strip()
    completion = str(row.get("completion") or "").strip()
    if prompt and completion:
        return [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": completion},
        ]
    return None


def _rows_to_response_only_dataset(
    rows: list[dict],
    tokenizer: Any,
    dataset_cls: Any,
    *,
    max_seq_length: int,
) -> tuple[Any, dict[str, int]]:
    items: list[dict[str, list[int]]] = []
    stats = {
        "input_rows": 0,
        "used_rows": 0,
        "skipped_invalid_messages": 0,
        "skipped_missing_assistant": 0,
        "skipped_empty_tokens": 0,
        "skipped_full_prompt_mask": 0,
    }
    for row in rows:
        stats["input_rows"] += 1
        messages = _row_to_messages_for_sft(row)
        if not isinstance(messages, list) or not messages:
            stats["skipped_invalid_messages"] += 1
            continue

        assistant_index = -1
        for index in range(len(messages) - 1, -1, -1):
            item = messages[index]
            if isinstance(item, dict) and str(item.get("role") or "").strip().lower() == "assistant":
                assistant_index = index
                break
        if assistant_index <= 0:
            stats["skipped_missing_assistant"] += 1
            continue
        assistant_message = messages[assistant_index]
        assistant_text = str(assistant_message.get("content") or "")
        prompt_messages = messages[:assistant_index]
        prompt_text = _maybe_apply_chat_template(
            tokenizer,
            prompt_messages,
            add_generation_prompt=True,
        )
        max_len = max(32, int(max_seq_length))
        prompt_ids = list(
            tokenizer(
                prompt_text,
                add_special_tokens=False,
                truncation=False,
            ).get("input_ids")
            or []
        )
        response_ids = list(
            tokenizer(
                assistant_text,
                add_special_tokens=False,
                truncation=False,
            ).get("input_ids")
            or []
        )
        if tokenizer.eos_token_id is not None:
            response_ids.append(int(tokenizer.eos_token_id))

        if not response_ids:
            stats["skipped_empty_tokens"] += 1
            continue

        if len(response_ids) >= max_len:
            # Keep response supervision even when prompt is too long.
            response_ids = response_ids[:max_len]
            prompt_ids = []
        else:
            prompt_budget = max_len - len(response_ids)
            if len(prompt_ids) > prompt_budget:
                # Keep the tail of prompt so the model still sees the immediate
                # context right before assistant generation.
                prompt_ids = prompt_ids[-prompt_budget:]

        input_ids = list(prompt_ids) + list(response_ids)
        if not input_ids:
            stats["skipped_empty_tokens"] += 1
            continue
        attention_mask = [1] * len(input_ids)
        prompt_len = len(prompt_ids)
        labels = list(input_ids)
        for idx in range(prompt_len):
            labels[idx] = -100
        if all(value == -100 for value in labels):
            stats["skipped_full_prompt_mask"] += 1
            continue
        items.append(
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask if attention_mask else [1] * len(input_ids),
                "labels": labels,
            }
        )
        stats["used_rows"] += 1
    return dataset_cls.from_list(items), stats


def _build_label_collator(tokenizer: Any):
    import torch

    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    def collate(features: list[dict[str, list[int]]]) -> dict[str, Any]:
        max_len = max(len(feature["input_ids"]) for feature in features)
        batch_input_ids: list[list[int]] = []
        batch_attention_mask: list[list[int]] = []
        batch_labels: list[list[int]] = []
        for feature in features:
            input_ids = list(feature["input_ids"])
            attention_mask = list(feature["attention_mask"])
            labels = list(feature["labels"])
            pad_len = max_len - len(input_ids)
            if pad_len > 0:
                input_ids += [pad_token_id] * pad_len
                attention_mask += [0] * pad_len
                labels += [-100] * pad_len
            batch_input_ids.append(input_ids)
            batch_attention_mask.append(attention_mask)
            batch_labels.append(labels)
        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }

    return collate


def _align_model_and_tokenizer_token_ids(model: Any, tokenizer: Any) -> dict[str, dict[str, int | None]]:
    before = {
        "model_config": {
            "bos_token_id": getattr(model.config, "bos_token_id", None),
            "eos_token_id": getattr(model.config, "eos_token_id", None),
            "pad_token_id": getattr(model.config, "pad_token_id", None),
        },
        "generation_config": {
            "bos_token_id": getattr(model.generation_config, "bos_token_id", None),
            "eos_token_id": getattr(model.generation_config, "eos_token_id", None),
            "pad_token_id": getattr(model.generation_config, "pad_token_id", None),
        },
        "tokenizer": {
            "bos_token_id": getattr(tokenizer, "bos_token_id", None),
            "eos_token_id": getattr(tokenizer, "eos_token_id", None),
            "pad_token_id": getattr(tokenizer, "pad_token_id", None),
        },
    }
    model.config.bos_token_id = tokenizer.bos_token_id
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    model.generation_config.bos_token_id = tokenizer.bos_token_id
    model.generation_config.eos_token_id = tokenizer.eos_token_id
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    after = {
        "model_config": {
            "bos_token_id": getattr(model.config, "bos_token_id", None),
            "eos_token_id": getattr(model.config, "eos_token_id", None),
            "pad_token_id": getattr(model.config, "pad_token_id", None),
        },
        "generation_config": {
            "bos_token_id": getattr(model.generation_config, "bos_token_id", None),
            "eos_token_id": getattr(model.generation_config, "eos_token_id", None),
            "pad_token_id": getattr(model.generation_config, "pad_token_id", None),
        },
        "tokenizer": {
            "bos_token_id": getattr(tokenizer, "bos_token_id", None),
            "eos_token_id": getattr(tokenizer, "eos_token_id", None),
            "pad_token_id": getattr(tokenizer, "pad_token_id", None),
        },
    }
    return {"before": before, "after": after}


def _resolve_resume_checkpoint(*, output_dir: Path, resume_from_checkpoint: str) -> str | None:
    raw = str(resume_from_checkpoint or "").strip()
    if not raw:
        return None
    if raw.lower() != "latest":
        candidate = Path(raw).expanduser().resolve()
        if not candidate.exists():
            raise FileNotFoundError(f"resume checkpoint not found: {candidate}")
        return str(candidate)

    latest: Path | None = None
    latest_step = -1
    for child in output_dir.glob("checkpoint-*"):
        if not child.is_dir():
            continue
        suffix = child.name.split("checkpoint-", 1)[-1]
        if not suffix.isdigit():
            continue
        step = int(suffix)
        if step > latest_step:
            latest_step = step
            latest = child
    if latest is None:
        raise FileNotFoundError(f"no checkpoint-* found in {output_dir}")
    return str(latest.resolve())


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Top-k drafter SFT training entrypoint.")
    parser.add_argument("--train-file", default="training/output/draft_topk_train.sft.jsonl")
    parser.add_argument("--val-file", default="training/output/draft_topk_val.sft.jsonl")
    parser.add_argument("--model-name-or-path", default="", help="Base model path or HF model id")
    parser.add_argument("--output-dir", default="training/output/model_topk_sft")
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument(
        "--resume-from-checkpoint",
        default="",
        help="Resume Trainer state. Use a checkpoint path or 'latest' to auto-pick output_dir/checkpoint-*",
    )
    parser.add_argument("--gradient-checkpointing", action="store_true", help="Enable gradient checkpointing")
    parser.add_argument("--load-in-4bit", action="store_true", help="Load base model in 4-bit (QLoRA)")
    parser.add_argument("--bf16", action="store_true", help="Use bf16 training (if supported by hardware)")
    parser.add_argument("--fp16", action="store_true", help="Use fp16 training")
    parser.add_argument(
        "--deepspeed-config",
        default="",
        help="Optional DeepSpeed config JSON path (e.g. ZeRO-2/3)",
    )
    parser.add_argument(
        "--ddp-find-unused-parameters",
        choices=("true", "false", "auto"),
        default="false",
        help="DDP find_unused_parameters. Use false for LoRA + gradient checkpointing stability.",
    )
    parser.add_argument(
        "--gradient-checkpointing-use-reentrant",
        action="store_true",
        help="Use reentrant checkpointing. Default is non-reentrant for DDP compatibility.",
    )
    parser.add_argument(
        "--eval-strategy",
        choices=("no", "steps", "epoch"),
        default="steps",
        help="Evaluation strategy for Trainer",
    )
    parser.add_argument("--dry-run", action="store_true", help="Inspect dataset and configuration without starting training")
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    train_path = Path(args.train_file).expanduser().resolve()
    val_path = Path(args.val_file).expanduser().resolve()
    train_rows = _load_jsonl(train_path)
    val_rows = _load_jsonl(val_path)

    print("top-k drafter SFT entrypoint")
    print(f"train_file: {train_path}")
    print(f"val_file: {val_path}")
    print(f"train_examples: {len(train_rows)}")
    print(f"val_examples: {len(val_rows)}")
    print(f"model_name_or_path: {args.model_name_or_path or '(unset)'}")
    if train_rows:
        prompt_preview, completion_preview = _message_preview(train_rows[0])
        print("sample_prompt_preview:")
        print(prompt_preview[:600])
        print("sample_completion_preview:")
        print(completion_preview[:300])

    if args.dry_run:
        print("dry-run only; trainer not started")
        return 0

    if not str(args.model_name_or_path or "").strip():
        raise ValueError("--model-name-or-path is required unless --dry-run is used")

    (
        Dataset,
        peft_stack,
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    ) = _lazy_import_training_stack()
    LoraConfig, get_peft_model, prepare_model_for_kbit_training = peft_stack

    if args.bf16 and args.fp16:
        raise ValueError("--bf16 and --fp16 cannot both be enabled")
    ddp_flag_raw = str(args.ddp_find_unused_parameters or "false").strip().lower()
    ddp_find_unused_parameters = None if ddp_flag_raw == "auto" else (ddp_flag_raw == "true")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    train_dataset, train_stats = _rows_to_response_only_dataset(
        train_rows,
        tokenizer,
        Dataset,
        max_seq_length=max(32, int(args.max_seq_length)),
    )
    val_dataset, val_stats = _rows_to_response_only_dataset(
        val_rows,
        tokenizer,
        Dataset,
        max_seq_length=max(32, int(args.max_seq_length)),
    )
    print("response_only_preprocess_train:")
    print(json.dumps(train_stats, ensure_ascii=False, indent=2))
    print("response_only_preprocess_val:")
    print(json.dumps(val_stats, ensure_ascii=False, indent=2))

    if len(train_dataset) == 0:
        raise ValueError(
            "No valid train examples after response-only preprocessing. "
            "Use the printed preprocess stats to diagnose skips (messages/assistant/tokens)."
        )
    if len(val_dataset) == 0:
        raise ValueError("No valid validation examples after response-only preprocessing.")

    output_dir = Path(args.output_dir).expanduser().resolve()
    model_load_kwargs: dict[str, Any] = {}
    if bool(args.load_in_4bit):
        try:
            import torch
        except Exception as exc:
            raise RuntimeError("--load-in-4bit requires torch to be importable") from exc
        model_load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if bool(args.bf16) else torch.float16,
        )
        local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
        if torch.cuda.is_available():
            if local_rank >= 0:
                model_load_kwargs["device_map"] = {"": local_rank}
            else:
                model_load_kwargs["device_map"] = {"": torch.cuda.current_device()}
            print(f"4bit_device_map: {model_load_kwargs['device_map']}")

    base_model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, **model_load_kwargs)
    if bool(args.gradient_checkpointing) and hasattr(base_model, "gradient_checkpointing_enable"):
        try:
            base_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={
                    "use_reentrant": bool(args.gradient_checkpointing_use_reentrant)
                }
            )
        except TypeError:
            base_model.gradient_checkpointing_enable()
        if hasattr(base_model.config, "use_cache"):
            base_model.config.use_cache = False
    if bool(args.load_in_4bit):
        if prepare_model_for_kbit_training is None:
            raise RuntimeError(
                "peft.prepare_model_for_kbit_training is not available. "
                "Please upgrade peft to use --load-in-4bit."
            )
        base_model = prepare_model_for_kbit_training(base_model)
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, peft_config)
    if bool(args.gradient_checkpointing) and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    token_alignment = _align_model_and_tokenizer_token_ids(model, tokenizer)
    print("token_id_alignment:")
    print(json.dumps(token_alignment, ensure_ascii=False, indent=2))

    training_args_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "learning_rate": float(args.learning_rate),
        "num_train_epochs": float(args.num_train_epochs),
        "per_device_train_batch_size": max(1, int(args.per_device_train_batch_size)),
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": max(1, int(args.gradient_accumulation_steps)),
        "logging_steps": max(1, int(args.logging_steps)),
        "save_steps": max(1, int(args.save_steps)),
        "eval_strategy": str(args.eval_strategy or "steps"),
        "eval_steps": max(1, int(args.save_steps)),
        "fp16": bool(args.fp16),
        "bf16": bool(args.bf16),
        "gradient_checkpointing": bool(args.gradient_checkpointing),
        "deepspeed": str(Path(args.deepspeed_config).expanduser().resolve()) if args.deepspeed_config else None,
        "report_to": [],
        "remove_unused_columns": False,
    }
    signature_params = inspect.signature(TrainingArguments.__init__).parameters
    if "ddp_find_unused_parameters" in signature_params:
        training_args_kwargs["ddp_find_unused_parameters"] = ddp_find_unused_parameters
    if "gradient_checkpointing_kwargs" in signature_params:
        training_args_kwargs["gradient_checkpointing_kwargs"] = {
            "use_reentrant": bool(args.gradient_checkpointing_use_reentrant)
        }

    training_args = TrainingArguments(
        **training_args_kwargs
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=_build_label_collator(tokenizer),
    )
    resume_checkpoint = _resolve_resume_checkpoint(
        output_dir=output_dir,
        resume_from_checkpoint=str(args.resume_from_checkpoint or ""),
    )
    if resume_checkpoint:
        print(f"resume_from_checkpoint: {resume_checkpoint}")
    trainer.train(resume_from_checkpoint=resume_checkpoint)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print(f"training completed: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
