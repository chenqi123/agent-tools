from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
import os
import sys
import time
from typing import Any

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    tqdm = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DEFAULT_LLM_MODEL, MODEL_API_BASE_URL, MODEL_API_KEY, TREE_BUILDER_PRESET_PATH
from orchestrator.utils.naming import to_pascal_case
from training.reward_topk import (
    compute_completion_reward,
    compute_line_rewards,
    normalize_group_rewards,
)
from training.rollout_topk import sample_topk_completions_with_model
from training.topk_data import extract_user_query
from training.token_credit import build_token_credit_alignment


@dataclass
class RolloutRecord:
    query_id: str
    completion_text: str
    parsed_ids: list[str]
    reward: float
    advantage: float
    reward_breakdown: dict
    judge_result: dict
    token_rewards: list[float]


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


def _lazy_import_torch_stack() -> tuple[Any, Any, Any]:
    try:
        from accelerate import Accelerator
        try:
            from accelerate import DeepSpeedPlugin
        except Exception:
            DeepSpeedPlugin = None
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        try:
            from peft import prepare_model_for_kbit_training
        except Exception:
            prepare_model_for_kbit_training = None
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "RL training requires accelerate, torch, transformers, and peft. Install MVP1/MVP2 dependencies first."
        ) from exc
    return (
        (Accelerator, DeepSpeedPlugin),
        torch,
        (LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training),
        (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig),
    )


def shard_prompt_rows(rows: list[dict], *, process_index: int, num_processes: int) -> list[dict]:
    if num_processes <= 1:
        return list(rows)
    if process_index < 0 or process_index >= num_processes:
        raise ValueError(
            f"invalid process shard: process_index={process_index} num_processes={num_processes}"
        )
    return list(rows)[process_index::num_processes]


def _resolve_generation_model(model: Any, accelerator: Any) -> Any:
    unwrapped = accelerator.unwrap_model(model)
    if hasattr(unwrapped, "generate"):
        return unwrapped
    module = getattr(model, "module", None)
    if module is not None and hasattr(module, "generate"):
        return module
    return model


def _model_device(model: Any) -> Any:
    device = getattr(model, "device", None)
    if device is not None:
        return device
    module = getattr(model, "module", None)
    if module is not None:
        device = getattr(module, "device", None)
        if device is not None:
            return device
        try:
            return next(module.parameters()).device
        except Exception:
            pass
    try:
        return next(model.parameters()).device
    except Exception:
        return "cpu"


def _apply_chat_template(tokenizer: Any, messages: list[dict], *, add_generation_prompt: bool) -> str:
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
    lines = []
    for item in messages:
        role = str(item.get("role") or "")
        content = str(item.get("content") or "")
        lines.append(f"<|{role}|>\n{content}")
    if add_generation_prompt:
        lines.append("<|assistant|>")
    return "\n".join(lines)


def _unique_trainable_parameters(model: Any) -> list[Any]:
    params: list[Any] = []
    seen: set[int] = set()
    for param in model.parameters():
        if not bool(getattr(param, "requires_grad", False)):
            continue
        pid = id(param)
        if pid in seen:
            continue
        seen.add(pid)
        params.append(param)
    return params


def _disable_duplicate_trainable_aliases(model: Any) -> list[tuple[str, str]]:
    first_name_by_id: dict[int, str] = {}
    disabled: list[tuple[str, str]] = []
    for name, param in model.named_parameters():
        if not bool(getattr(param, "requires_grad", False)):
            continue
        pid = id(param)
        first_name = first_name_by_id.get(pid)
        if first_name is None:
            first_name_by_id[pid] = str(name)
            continue
        param.requires_grad = False
        disabled.append((str(name), first_name))
    return disabled


def _build_trainable_param_debug_report(model: Any) -> dict[str, Any]:
    named = [(str(name), param) for name, param in model.named_parameters() if bool(getattr(param, "requires_grad", False))]
    by_id: dict[int, list[str]] = {}
    by_ptr: dict[int, list[str]] = {}
    lora_names: list[str] = []
    base_names: list[str] = []
    for name, param in named:
        by_id.setdefault(id(param), []).append(name)
        ptr = int(param.data_ptr()) if hasattr(param, "data_ptr") else 0
        by_ptr.setdefault(ptr, []).append(name)
        if ("lora_" in name) or (".lora_" in name):
            lora_names.append(name)
        else:
            base_names.append(name)
    duplicate_id_groups = [names for names in by_id.values() if len(names) > 1]
    duplicate_ptr_groups = [names for ptr, names in by_ptr.items() if ptr != 0 and len(names) > 1]
    return {
        "trainable_named_count": len(named),
        "lora_param_count": len(lora_names),
        "base_param_count": len(base_names),
        "duplicate_param_object_groups": duplicate_id_groups,
        "duplicate_storage_groups": duplicate_ptr_groups,
        "sample_lora_params": lora_names[:20],
        "sample_base_params": base_names[:20],
    }


def _print_trainable_param_debug_report(report: dict[str, Any], *, rank: int) -> None:
    print(
        "[ZERO3-DEBUG] "
        f"rank={rank} trainable_named_count={int(report.get('trainable_named_count', 0))} "
        f"lora_param_count={int(report.get('lora_param_count', 0))} "
        f"base_param_count={int(report.get('base_param_count', 0))} "
        f"duplicate_param_object_groups={len(report.get('duplicate_param_object_groups', []))} "
        f"duplicate_storage_groups={len(report.get('duplicate_storage_groups', []))}"
    )
    duplicate_object_groups = list(report.get("duplicate_param_object_groups", []))
    for idx, names in enumerate(duplicate_object_groups[:10], start=1):
        print(f"[ZERO3-DEBUG] rank={rank} duplicate_object_group#{idx}: {names}")
    duplicate_storage_groups = list(report.get("duplicate_storage_groups", []))
    for idx, names in enumerate(duplicate_storage_groups[:10], start=1):
        print(f"[ZERO3-DEBUG] rank={rank} duplicate_storage_group#{idx}: {names}")


def _compute_completion_logprobs(
    *,
    model: Any,
    tokenizer: Any,
    messages: list[dict],
    completion_text: str,
    token_rewards: list[float] | None = None,
    input_device: Any | None = None,
) -> tuple[Any, Any, list[float]]:
    import torch

    prompt_text = _apply_chat_template(tokenizer, messages, add_generation_prompt=True)
    full_text = prompt_text + str(completion_text or "")
    encoded_full = tokenizer(full_text, return_tensors="pt")
    encoded_prompt = tokenizer(prompt_text, return_tensors="pt")
    model_device = input_device if input_device is not None else _model_device(model)
    input_ids = encoded_full["input_ids"].to(model_device)
    attention_mask = encoded_full["attention_mask"].to(model_device)
    prompt_len = encoded_prompt["input_ids"].shape[1]

    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits[:, :-1, :]
    target_ids = input_ids[:, 1:]
    log_probs = torch.log_softmax(logits, dim=-1)
    token_log_probs = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)

    completion_token_start = max(0, prompt_len - 1)
    completion_log_probs = token_log_probs[:, completion_token_start:]
    if completion_log_probs.shape[1] == 0:
        zero = torch.zeros([], device=model_device, dtype=token_log_probs.dtype)
        return zero, completion_log_probs.squeeze(0), []

    token_values = completion_log_probs.squeeze(0)
    if token_rewards is not None and len(token_rewards) == token_values.shape[0]:
        reward_tensor = torch.tensor(token_rewards, device=model_device, dtype=token_values.dtype)
        normalizer = reward_tensor.abs().sum()
        if float(normalizer) <= 1e-8:
            loss_term = -token_values.mean()
        else:
            loss_term = -(token_values * reward_tensor).sum() / normalizer
    elif token_rewards is not None:
        raise ValueError(
            f"token reward count mismatch: rewards={len(token_rewards)} tokens={token_values.shape[0]}"
        )
    else:
        loss_term = -token_values.mean()
    return loss_term, token_values, [float(item) for item in token_values.detach().cpu().tolist()]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Top-k drafter RL training entrypoint.")
    parser.add_argument("--prompt-file", default="training/output/draft_topk_train.prompts.jsonl")
    parser.add_argument("--model-name-or-path", default="", help="Policy model path or HF model id")
    parser.add_argument(
        "--adapter-path",
        default="",
        help="Optional LoRA adapter path from MVP1. If set, load base model from --model-name-or-path and apply this adapter first.",
    )
    parser.add_argument("--judge-model", default=DEFAULT_LLM_MODEL)
    parser.add_argument("--judge-base-url", default=MODEL_API_BASE_URL)
    parser.add_argument("--judge-api-key", default=MODEL_API_KEY)
    parser.add_argument("--judge-timeout-seconds", type=float, default=120.0, help="Timeout for each judge API request")
    parser.add_argument("--judge-max-retries", type=int, default=2, help="Max retries for judge API client")
    parser.add_argument("--preset", default=str(TREE_BUILDER_PRESET_PATH))
    parser.add_argument("--output-dir", default="training/output/model_topk_rl")
    parser.add_argument("--rollout-count", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--kl-coef", type=float, default=0.02)
    parser.add_argument(
        "--deepspeed-config",
        default="",
        help="Optional DeepSpeed config JSON path for ZeRO training (recommended for multi-GPU RL).",
    )
    parser.add_argument(
        "--save-every-steps",
        type=int,
        default=0,
        help="Periodically save RL checkpoints every N optimizer steps. 0 disables periodic checkpoints.",
    )
    parser.add_argument("--gradient-checkpointing", action="store_true", help="Enable gradient checkpointing for policy model")
    parser.add_argument("--bf16", action="store_true", help="Use bf16 where applicable")
    parser.add_argument("--fp16", action="store_true", help="Use fp16 where applicable")
    parser.add_argument(
        "--policy-device",
        default="auto",
        help="Device for policy model in single-process mode. e.g. cuda:0, cpu, auto",
    )
    parser.add_argument(
        "--reference-device",
        default="auto",
        help="Device for reference model in single-process mode. e.g. cuda:1, cpu, auto",
    )
    parser.add_argument("--load-in-4bit", action="store_true", help="Load policy model in 4-bit (QLoRA style)")
    parser.add_argument(
        "--reference-load-in-4bit",
        action="store_true",
        help="Load reference model in 4-bit to reduce VRAM (recommended when OOM).",
    )
    parser.add_argument(
        "--reference-on-cpu",
        action="store_true",
        help="Place reference model on CPU. Slow but useful to avoid VRAM OOM.",
    )
    parser.add_argument(
        "--credit-assignment",
        choices=("sequence", "line"),
        default="sequence",
        help="Use completion-level reward only or line/token-level credit assignment",
    )
    parser.add_argument("--max-prompts", type=int, default=0, help="Limit the number of prompts for debugging")
    parser.add_argument("--dry-run", action="store_true", help="Run rollout/judge/reward without optimizer updates")
    parser.add_argument(
        "--detailed-log-file",
        default="",
        help="Optional JSONL file path for detailed per-row RL traces (rollout/judge/reward/timing).",
    )
    parser.add_argument(
        "--debug-stage-logs",
        action="store_true",
        help="Print fine-grained stage timing logs for each row (useful when progress bar appears stuck)",
    )
    parser.add_argument(
        "--debug-init-logs",
        action="store_true",
        help="Print initialization stage logs with elapsed time before training loop starts",
    )
    parser.add_argument(
        "--debug-zero3-params",
        action="store_true",
        help="Print detailed trainable parameter alias/storage diagnostics for ZeRO-3 debugging",
    )
    parser.add_argument(
        "--debug-zero3-param-report-file",
        default="",
        help="Optional path to write a JSON debug report for trainable parameter alias diagnostics",
    )
    return parser


def main() -> int:
    from training.judge_topk import TopKJudge, load_skill_cards_from_preset

    parser = build_arg_parser()
    args = parser.parse_args()
    init_started = time.perf_counter()
    init_step = 0
    init_total_steps = 13

    def _init_log(stage: str, detail: str = "", rank: int | None = None) -> None:
        nonlocal init_step
        if not bool(args.debug_init_logs):
            return
        init_step += 1
        elapsed = time.perf_counter() - init_started
        rank_text = f"rank={rank} " if rank is not None else ""
        suffix = f" | {detail}" if detail else ""
        print(
            f"[RL-INIT] step={min(init_step, init_total_steps)}/{init_total_steps} "
            f"elapsed={elapsed:.2f}s {rank_text}{stage}{suffix}",
            flush=True,
        )

    _init_log("load_prompt_rows:start")
    prompt_rows = _load_jsonl(Path(args.prompt_file).expanduser().resolve())
    _init_log("load_prompt_rows:done", f"rows={len(prompt_rows)}")
    if args.max_prompts and int(args.max_prompts) > 0:
        prompt_rows = prompt_rows[: int(args.max_prompts)]
        _init_log("apply_max_prompts", f"rows={len(prompt_rows)}")
    print("top-k drafter RL entrypoint")
    print(f"prompt_file: {Path(args.prompt_file).expanduser().resolve()}")
    print(f"prompt_rows: {len(prompt_rows)}")
    print(f"credit_assignment: {args.credit_assignment}")
    print(f"rollout_count: {args.rollout_count}")
    print(f"top_k: {args.top_k}")
    print(f"adapter_path: {str(args.adapter_path or '').strip() or '(none)'}")
    print(f"policy_device: {str(args.policy_device or 'auto')}")
    print(f"reference_device: {str(args.reference_device or 'auto')}")
    print(f"deepspeed_config: {str(args.deepspeed_config or '').strip() or '(none)'}")

    if not prompt_rows:
        print("no prompt rows found; exiting")
        return 0

    _init_log("lazy_import_torch_stack:start")
    accelerate_stack, torch, peft_stack, transformers_stack = _lazy_import_torch_stack()
    _init_log("lazy_import_torch_stack:done")
    Accelerator, DeepSpeedPlugin = accelerate_stack
    LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training = peft_stack
    AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig = transformers_stack
    if args.bf16 and args.fp16:
        raise ValueError("--bf16 and --fp16 cannot both be enabled")
    deepspeed_cfg = str(args.deepspeed_config or "").strip()
    mixed_precision = "bf16" if bool(args.bf16) else "fp16" if bool(args.fp16) else "no"
    if deepspeed_cfg:
        if DeepSpeedPlugin is None:
            raise RuntimeError("accelerate.DeepSpeedPlugin is unavailable. Please upgrade accelerate.")
        ds_path = str(Path(deepspeed_cfg).expanduser().resolve())
        deepspeed_plugin = DeepSpeedPlugin(hf_ds_config=ds_path)
        _init_log("accelerator:create", f"mode=deepspeed mixed_precision={mixed_precision}")
        accelerator = Accelerator(mixed_precision=mixed_precision, deepspeed_plugin=deepspeed_plugin)
    else:
        _init_log("accelerator:create", f"mode=standard mixed_precision={mixed_precision}")
        accelerator = Accelerator(mixed_precision=mixed_precision)

    _init_log(
        "prompt_rows:shard:start",
        f"world_size={accelerator.num_processes} process_index={accelerator.process_index}",
        rank=int(accelerator.process_index),
    )
    prompt_rows = shard_prompt_rows(
        prompt_rows,
        process_index=int(accelerator.process_index),
        num_processes=max(1, int(accelerator.num_processes)),
    )
    _init_log(
        "prompt_rows:shard:done",
        f"local_rows={len(prompt_rows)}",
        rank=int(accelerator.process_index),
    )
    if accelerator.is_main_process:
        print(f"distributed_world_size: {accelerator.num_processes}")
    print(
        f"rank={accelerator.process_index} local_prompt_rows={len(prompt_rows)} "
        f"device={accelerator.device}"
    )

    if not str(args.model_name_or_path or "").strip():
        raise ValueError("--model-name-or-path is required")
    if bool(args.reference_on_cpu):
        args.reference_device = "cpu"
    adapter_path = str(args.adapter_path or "").strip()
    if adapter_path:
        adapter_path = str(Path(adapter_path).expanduser().resolve())

    policy_device_arg = str(args.policy_device or "auto").strip().lower()
    reference_device_arg = str(args.reference_device or "auto").strip().lower()
    split_devices = (
        accelerator.num_processes == 1
        and policy_device_arg.startswith("cuda")
        and reference_device_arg.startswith("cuda")
        and policy_device_arg != reference_device_arg
    )
    if policy_device_arg != "auto" and accelerator.num_processes > 1:
        raise ValueError(
            "--policy-device custom placement is only supported when --num_processes=1. "
            "Use accelerator default policy placement in distributed mode."
        )

    _init_log("tokenizer:load:start", rank=int(accelerator.process_index))
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    _init_log("tokenizer:load:done", rank=int(accelerator.process_index))

    def _make_quant_config() -> Any:
        compute_dtype = torch.bfloat16 if bool(args.bf16) else torch.float16
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    if policy_device_arg == "auto":
        if accelerator.num_processes > 1:
            policy_device = accelerator.device
        elif torch.cuda.is_available():
            policy_device = torch.device("cuda:0")
        else:
            policy_device = torch.device("cpu")
    else:
        policy_device = torch.device(policy_device_arg)
    if reference_device_arg == "auto":
        if split_devices:
            reference_device = torch.device("cuda:1")
        elif bool(args.reference_on_cpu):
            reference_device = torch.device("cpu")
        else:
            reference_device = policy_device
    else:
        reference_device = torch.device(reference_device_arg)
    if split_devices and (not torch.cuda.is_available() or torch.cuda.device_count() < 2):
        raise RuntimeError("split device mode requires at least 2 visible CUDA devices")
    if deepspeed_cfg and split_devices:
        raise ValueError("DeepSpeed model sharding and --policy-device/--reference-device split mode cannot be used together.")
    dedicated_reference_device = (
        accelerator.num_processes > 1
        and reference_device_arg.startswith("cuda")
        and reference_device_arg != "auto"
    )
    _init_log(
        "resolve_devices:done",
        f"policy={policy_device} reference={reference_device} split_devices={split_devices}",
        rank=int(accelerator.process_index),
    )

    policy_kwargs: dict[str, Any] = {}
    if bool(args.load_in_4bit):
        policy_kwargs["quantization_config"] = _make_quant_config()
        if torch.cuda.is_available() and not deepspeed_cfg:
            if split_devices:
                policy_kwargs["device_map"] = {"": policy_device.index if policy_device.index is not None else 0}
            else:
                policy_kwargs["device_map"] = {"": local_rank if local_rank >= 0 else torch.cuda.current_device()}

    _init_log("policy_model:load:start", rank=int(accelerator.process_index))
    base_model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, **policy_kwargs)
    _init_log("policy_model:load:done", rank=int(accelerator.process_index))
    if not bool(args.load_in_4bit):
        base_model = base_model.to(policy_device)
    if bool(args.gradient_checkpointing) and hasattr(base_model, "gradient_checkpointing_enable"):
        try:
            base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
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
    if adapter_path:
        base_model = PeftModel.from_pretrained(base_model, adapter_path, is_trainable=True)
    _init_log("policy_model:prepare:done", rank=int(accelerator.process_index))
    reference_kwargs: dict[str, Any] = {}
    if bool(args.reference_load_in_4bit):
        reference_kwargs["quantization_config"] = _make_quant_config()
        if torch.cuda.is_available() and not deepspeed_cfg:
            if dedicated_reference_device:
                reference_kwargs["device_map"] = {
                    "": reference_device.index if reference_device.index is not None else 0
                }
            elif split_devices:
                reference_kwargs["device_map"] = {
                    "": reference_device.index if reference_device.index is not None else 1
                }
            else:
                reference_kwargs["device_map"] = {"": local_rank if local_rank >= 0 else torch.cuda.current_device()}
    _init_log("reference_model:load:start", rank=int(accelerator.process_index))
    reference_model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, **reference_kwargs).eval()
    if not bool(args.reference_load_in_4bit):
        reference_model = reference_model.to(reference_device)
    _init_log("reference_model:load:done", rank=int(accelerator.process_index))
    if adapter_path:
        reference_model = PeftModel.from_pretrained(reference_model, adapter_path, is_trainable=False).eval()
        model = base_model
    else:
        peft_config = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base_model, peft_config)
    if hasattr(model, "enable_input_require_grads"):
        try:
            model.enable_input_require_grads()
        except Exception:
            pass
    disabled_aliases = _disable_duplicate_trainable_aliases(model)
    if disabled_aliases:
        print(f"disabled_duplicate_trainable_aliases: {len(disabled_aliases)}")
        for duplicate_name, kept_name in disabled_aliases[:20]:
            print(f"  disable {duplicate_name} (alias of {kept_name})")
        if len(disabled_aliases) > 20:
            print(f"  ... and {len(disabled_aliases) - 20} more")
    if bool(args.debug_zero3_params):
        debug_report = _build_trainable_param_debug_report(model)
        _print_trainable_param_debug_report(debug_report, rank=int(accelerator.process_index))
        report_file_arg = str(args.debug_zero3_param_report_file or "").strip()
        if report_file_arg:
            report_path = Path(report_file_arg).expanduser().resolve()
        else:
            report_path = (
                Path(args.output_dir).expanduser().resolve()
                / f"zero3_param_debug.rank{int(accelerator.process_index)}.json"
            )
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(debug_report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[ZERO3-DEBUG] rank={int(accelerator.process_index)} wrote report: {report_path}")
    for param in reference_model.parameters():
        param.requires_grad = False

    model.train()
    trainable_param_tensors = _unique_trainable_parameters(model)
    trainable_params = 0
    total_params = 0
    for param in model.parameters():
        count = int(param.numel())
        total_params += count
    for param in trainable_param_tensors:
        trainable_params += int(param.numel())
    print(
        f"model_params: trainable={trainable_params} total={total_params} "
        f"ratio={(trainable_params / max(1, total_params)):.6f} "
        f"trainable_tensors={len(trainable_param_tensors)}"
    )
    if trainable_params == 0:
        raise RuntimeError("No trainable parameters found in policy model. Check LoRA adapter loading.")
    if bool(args.debug_zero3_params):
        unique_tensor_ids = {id(param) for param in trainable_param_tensors}
        print(
            "[ZERO3-DEBUG] "
            f"rank={int(accelerator.process_index)} optimizer_unique_trainable_tensors={len(unique_tensor_ids)} "
            f"optimizer_tensor_list_len={len(trainable_param_tensors)}"
        )

    _init_log("judge_optimizer:create:start", rank=int(accelerator.process_index))
    judge = TopKJudge(
        model=args.judge_model,
        base_url=args.judge_base_url,
        api_key=args.judge_api_key,
        preset_path=args.preset,
        cache_dir=Path(args.output_dir).expanduser().resolve() / "judge_cache",
        request_timeout=float(args.judge_timeout_seconds),
        max_retries=int(args.judge_max_retries),
    )
    print(
        f"effective_devices: policy={policy_device} reference={reference_device} "
        f"split_mode={split_devices} world_size={accelerator.num_processes}"
    )
    if dedicated_reference_device and accelerator.is_main_process:
        print(
            "reference placement: dedicated GPU enabled in distributed mode. "
            "Policy models stay on training GPUs; each rank loads its own reference replica "
            f"on {reference_device}."
    )
    allowed_ids = sorted(load_skill_cards_from_preset(args.preset).keys())
    optimizer = torch.optim.AdamW(trainable_param_tensors, lr=float(args.learning_rate))
    _init_log("judge_optimizer:create:done", f"allowed_ids={len(allowed_ids)}", rank=int(accelerator.process_index))
    _init_log("accelerator_prepare:start", rank=int(accelerator.process_index))
    if deepspeed_cfg:
        # DeepSpeed handles sharded policy model/optimizer. Keep reference on GPU by default
        # for faster KL computation unless explicitly overridden by --reference-on-cpu.
        model, optimizer = accelerator.prepare(model, optimizer)
        if bool(args.reference_on_cpu):
            reference_model = reference_model.to("cpu")
        else:
            reference_model = reference_model.to(reference_device)
    elif split_devices:
        model, optimizer = accelerator.prepare(model, optimizer)
        reference_model = reference_model.to(reference_device)
    elif bool(args.reference_on_cpu):
        model, optimizer = accelerator.prepare(model, optimizer)
        reference_model = reference_model.to("cpu")
    else:
        model, reference_model, optimizer = accelerator.prepare(model, reference_model, optimizer)
    if bool(args.debug_zero3_params):
        prepared_report = _build_trainable_param_debug_report(accelerator.unwrap_model(model))
        _print_trainable_param_debug_report(prepared_report, rank=int(accelerator.process_index))
    _init_log("accelerator_prepare:done", rank=int(accelerator.process_index))
    reference_model.eval()
    generation_model = _resolve_generation_model(model, accelerator)
    policy_runtime_device = accelerator.device

    output_dir = Path(args.output_dir).expanduser().resolve()
    if accelerator.is_main_process:
        output_dir.mkdir(parents=True, exist_ok=True)
    accelerator.wait_for_everyone()
    _init_log("output_dir_ready", str(output_dir), rank=int(accelerator.process_index))
    rollout_log_path = output_dir / f"rl_rollout_log.rank{accelerator.process_index}.jsonl"
    detailed_log_path = (
        Path(args.detailed_log_file).expanduser().resolve()
        if str(args.detailed_log_file or "").strip()
        else (output_dir / f"rl_detailed_trace.rank{accelerator.process_index}.log")
    )
    global_step = 0
    rank = int(accelerator.process_index)

    def _stage_log(epoch_idx: int, row_idx: int, row_total: int, query_id: str, stage: str, detail: str = "") -> None:
        if not bool(args.debug_stage_logs):
            return
        suffix = f" {detail}" if detail else ""
        print(
            f"[RL][rank={rank}] epoch={epoch_idx+1} row={row_idx}/{row_total} query_id={query_id} stage={stage}{suffix}",
            flush=True,
        )

    def _append_detailed_event(
        *,
        epoch_idx: int,
        row_idx: int,
        row_total: int,
        query_id: str,
        event: str,
        payload: dict[str, Any],
    ) -> None:
        now = datetime.now()
        ts = now.strftime("%m%d %H:%M:%S")
        micros = f"{now.microsecond:06d}"
        pid = os.getpid()
        header = (
            f"I{ts}.{micros} {pid} train_drafter_rl.py:0] "
            f"[rank={int(accelerator.process_index)}] "
            f"[epoch={int(epoch_idx + 1)}] "
            f"[row={int(row_idx)}/{int(row_total)}] "
            f"[query_id={str(query_id)}] "
            f"[event={str(event)}]"
        )
        body = json.dumps(payload, ensure_ascii=False, indent=2)
        with detailed_log_path.open("a", encoding="utf-8") as handle:
            handle.write(header + "\n")
            handle.write(body + "\n\n")

    def _append_judge_io_log(message: str) -> None:
        now = datetime.now()
        ts = now.strftime("%m%d %H:%M:%S")
        micros = f"{now.microsecond:06d}"
        pid = os.getpid()
        header = (
            f"I{ts}.{micros} {pid} train_drafter_rl.py:0] "
            f"[rank={int(accelerator.process_index)}] [event=judge_io]"
        )
        with detailed_log_path.open("a", encoding="utf-8") as handle:
            handle.write(header + "\n")
            handle.write(str(message) + "\n\n")

    def _save_checkpoint(step: int) -> None:
        if not accelerator.is_main_process:
            return
        checkpoint_dir = output_dir / f"checkpoint-{step}"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        unwrapped = accelerator.unwrap_model(model)
        unwrapped.save_pretrained(checkpoint_dir)
        tokenizer.save_pretrained(checkpoint_dir)
        print(f"saved RL checkpoint: {checkpoint_dir}")

    judge._io_log_fn = _append_judge_io_log

    for epoch in range(max(1, int(args.epochs))):
        progress_bar = None
        if tqdm is not None and accelerator.is_main_process:
            progress_bar = tqdm(
                total=len(prompt_rows),
                desc=f"RL Epoch {epoch + 1}",
                dynamic_ncols=True,
                leave=True,
            )
        for row_index, row in enumerate(prompt_rows, start=1):
            messages = row.get("messages")
            metadata = row.get("metadata") or {}
            if not isinstance(messages, list):
                continue
            query_id = str(metadata.get("query_id") or f"row::{row_index}")
            target_ids = [str(value).strip() for value in metadata.get("target_ids", []) if str(value).strip()]
            user_query = extract_user_query(messages)
            _stage_log(
                epoch,
                row_index,
                len(prompt_rows),
                query_id,
                "start_row",
                f"messages={len(messages)} target_ids={len(target_ids)} query_chars={len(user_query)}",
            )

            rollout_started = time.perf_counter()
            _stage_log(
                epoch,
                row_index,
                len(prompt_rows),
                query_id,
                "rollout_start",
                f"rollout_count={max(1, int(args.rollout_count))} top_k={max(1, int(args.top_k))}",
            )
            rollouts = sample_topk_completions_with_model(
                model=generation_model,
                tokenizer=tokenizer,
                messages=messages,
                rollout_count=max(1, int(args.rollout_count)),
                top_k=max(1, int(args.top_k)),
                allowed_ids=allowed_ids,
                max_new_tokens=max(8, int(args.max_new_tokens)),
                temperature=float(args.temperature),
                top_p=float(args.top_p),
            )
            rollout_elapsed = time.perf_counter() - rollout_started
            _stage_log(
                epoch,
                row_index,
                len(prompt_rows),
                query_id,
                "rollout_done",
                f"seconds={rollout_elapsed:.2f} rollouts={len(rollouts)}",
            )
            _append_detailed_event(
                epoch_idx=epoch,
                row_idx=row_index,
                row_total=len(prompt_rows),
                query_id=query_id,
                event="rollout_done",
                payload={
                    "user_query": str(user_query or ""),
                    "messages": messages,
                    "target_ids": target_ids,
                    "rollout_seconds": float(rollout_elapsed),
                    "rollout_count": int(len(rollouts)),
                    "rollouts": [
                        {
                            "completion_text": str(rollout.text or ""),
                            "parsed": asdict(rollout.parsed),
                        }
                        for rollout in rollouts
                    ],
                },
            )
            reward_breakdowns = []
            judge_started = time.perf_counter()
            _stage_log(
                epoch,
                row_index,
                len(prompt_rows),
                query_id,
                "judge_start",
                f"groups={len(rollouts)}",
            )
            judged_payloads = judge.judge_group(
                query=user_query,
                ranked_id_groups=[rollout.parsed.ids for rollout in rollouts],
            )
            judge_elapsed = time.perf_counter() - judge_started
            _stage_log(
                epoch,
                row_index,
                len(prompt_rows),
                query_id,
                "judge_done",
                f"seconds={judge_elapsed:.2f} results={len(judged_payloads)}",
            )
            _append_detailed_event(
                epoch_idx=epoch,
                row_idx=row_index,
                row_total=len(prompt_rows),
                query_id=query_id,
                event="judge_done",
                payload={
                    "judge_seconds": float(judge_elapsed),
                    "judge_count": int(len(judged_payloads)),
                    "judge_results": [asdict(item) for item in judged_payloads],
                },
            )
            rewards = []
            line_reward_values = []
            reward_started = time.perf_counter()
            for rollout, judge_result in zip(rollouts, judged_payloads):
                breakdown = compute_completion_reward(
                    rollout.parsed,
                    judge_result,
                    target_ids=target_ids,
                    top_k=max(1, int(args.top_k)),
                )
                reward_breakdowns.append(breakdown)
                rewards.append(float(breakdown.total_reward))
                line_reward_values.append(compute_line_rewards(rollout.parsed, judge_result, target_ids=target_ids))
            reward_elapsed = time.perf_counter() - reward_started
            _stage_log(
                epoch,
                row_index,
                len(prompt_rows),
                query_id,
                "reward_done",
                f"seconds={reward_elapsed:.2f}",
            )

            judge_overall_mean = (
                sum(float(item.overall_score) for item in judged_payloads) / len(judged_payloads)
                if judged_payloads
                else 0.0
            )
            judge_item_scores: list[float] = []
            for result in judged_payloads:
                for entry in result.item_scores:
                    judge_item_scores.append(float(entry.score))
            judge_item_mean = (sum(judge_item_scores) / len(judge_item_scores)) if judge_item_scores else 0.0

            advantages = normalize_group_rewards(rewards)
            loss_terms = []
            rollout_records: list[RolloutRecord] = []
            rollout_details: list[dict[str, Any]] = []
            policy_forward_seconds = 0.0
            reference_forward_seconds = 0.0
            reference_runtime_device = _model_device(reference_model)
            _stage_log(
                epoch,
                row_index,
                len(prompt_rows),
                query_id,
                "forward_devices",
                f"policy_device={policy_runtime_device} reference_device={reference_runtime_device}",
            )
            for rollout, breakdown, judge_result, advantage, line_rewards in zip(
                rollouts,
                reward_breakdowns,
                judged_payloads,
                advantages,
                line_reward_values,
            ):
                encoded_completion = tokenizer(
                    str(rollout.text or ""),
                    add_special_tokens=False,
                    return_offsets_mapping=True,
                )
                offsets = [tuple(pair) for pair in encoded_completion.get("offset_mapping", [])]
                token_credit = None
                if args.credit_assignment == "line":
                    token_credit = build_token_credit_alignment(
                        str(rollout.text or ""),
                        token_offsets=offsets,
                        line_rewards=line_rewards,
                    ).token_rewards

                policy_started = time.perf_counter()
                policy_loss_term, policy_token_logprobs, _ = _compute_completion_logprobs(
                    model=model,
                    tokenizer=tokenizer,
                    messages=messages,
                    completion_text=rollout.text,
                    token_rewards=token_credit if args.credit_assignment == "line" else None,
                    input_device=policy_runtime_device,
                )
                policy_forward_seconds += time.perf_counter() - policy_started
                reference_started = time.perf_counter()
                with torch.no_grad():
                    _, ref_token_logprobs, _ = _compute_completion_logprobs(
                        model=reference_model,
                        tokenizer=tokenizer,
                        messages=messages,
                        completion_text=rollout.text,
                        token_rewards=None,
                        input_device=reference_runtime_device,
                    )
                reference_forward_seconds += time.perf_counter() - reference_started
                rl_loss = policy_loss_term * float(advantage)
                ref_aligned = ref_token_logprobs.detach().to(
                    device=policy_token_logprobs.device,
                    dtype=policy_token_logprobs.dtype,
                )
                log_ratio = ref_aligned - policy_token_logprobs
                approx_kl = (torch.exp(log_ratio) - log_ratio - 1.0).mean()
                kl_penalty = float(args.kl_coef) * approx_kl
                loss_terms.append(rl_loss + kl_penalty)
                rollout_details.append(
                    {
                        "completion_text": str(rollout.text or ""),
                        "parsed": asdict(rollout.parsed),
                        "judge_result": asdict(judge_result),
                        "reward_breakdown": asdict(breakdown),
                        "reward": float(breakdown.total_reward),
                        "advantage": float(advantage),
                        "line_rewards": [float(value) for value in line_rewards],
                        "token_rewards": [float(value) for value in (token_credit or [])],
                    }
                )

                rollout_records.append(
                    RolloutRecord(
                        query_id=query_id,
                        completion_text=rollout.text,
                        parsed_ids=list(rollout.parsed.ids),
                        reward=float(breakdown.total_reward),
                        advantage=float(advantage),
                        reward_breakdown=asdict(breakdown),
                        judge_result=asdict(judge_result),
                        token_rewards=list(token_credit or []),
                    )
                )
            _stage_log(
                epoch,
                row_index,
                len(prompt_rows),
                query_id,
                "forward_done",
                (
                    f"policy_seconds={policy_forward_seconds:.2f} "
                    f"reference_seconds={reference_forward_seconds:.2f} "
                    f"loss_terms={len(loss_terms)}"
                ),
            )

            if loss_terms and not args.dry_run:
                optimize_started = time.perf_counter()
                _stage_log(epoch, row_index, len(prompt_rows), query_id, "optimize_start")
                optimizer.zero_grad(set_to_none=True)
                if deepspeed_cfg:
                    # ZeRO-3 can fail with duplicate ds_id assertions when multiple rollout
                    # graphs are merged into one large backward graph. Backprop each rollout
                    # term separately, then step once.
                    _stage_log(
                        epoch,
                        row_index,
                        len(prompt_rows),
                        query_id,
                        "optimize_mode",
                        f"deepspeed_split_backward terms={len(loss_terms)}",
                    )
                    scale = 1.0 / float(len(loss_terms))
                    for term in loss_terms:
                        accelerator.backward(term * scale)
                else:
                    loss = torch.stack(loss_terms).mean()
                    accelerator.backward(loss)
                optimizer.step()
                global_step += 1
                optimize_elapsed = time.perf_counter() - optimize_started
                _stage_log(
                    epoch,
                    row_index,
                    len(prompt_rows),
                    query_id,
                    "optimize_done",
                    f"seconds={optimize_elapsed:.2f} global_step={global_step}",
                )
                if int(args.save_every_steps) > 0 and global_step % int(args.save_every_steps) == 0:
                    accelerator.wait_for_everyone()
                    _save_checkpoint(global_step)

            write_started = time.perf_counter()
            with rollout_log_path.open("a", encoding="utf-8") as handle:
                for record in rollout_records:
                    handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
            detailed_trace = {
                "rank": int(accelerator.process_index),
                "epoch": int(epoch + 1),
                "row_index": int(row_index),
                "row_total": int(len(prompt_rows)),
                "query_id": query_id,
                "global_step": int(global_step),
                "user_query": str(user_query or ""),
                "messages": messages,
                "target_ids": target_ids,
                "rollout_count": int(len(rollouts)),
                "judge_count": int(len(judged_payloads)),
                "reward_mean": float((sum(rewards) / len(rewards)) if rewards else 0.0),
                "judge_overall_mean": float(judge_overall_mean),
                "judge_item_mean": float(judge_item_mean),
                "timings": {
                    "rollout_seconds": float(rollout_elapsed),
                    "judge_seconds": float(judge_elapsed),
                    "reward_seconds": float(reward_elapsed),
                    "policy_forward_seconds": float(policy_forward_seconds),
                    "reference_forward_seconds": float(reference_forward_seconds),
                },
                "rollouts": rollout_details,
                "judge_results": [asdict(item) for item in judged_payloads],
                "reward_breakdowns": [asdict(item) for item in reward_breakdowns],
                "advantages": [float(value) for value in advantages],
            }
            _append_detailed_event(
                epoch_idx=epoch,
                row_idx=row_index,
                row_total=len(prompt_rows),
                query_id=query_id,
                event="row_done",
                payload=detailed_trace,
            )
            write_elapsed = time.perf_counter() - write_started
            _stage_log(
                epoch,
                row_index,
                len(prompt_rows),
                query_id,
                "write_log_done",
                f"seconds={write_elapsed:.2f}",
            )

            reward_mean = (sum(rewards) / len(rewards)) if rewards else 0.0
            if progress_bar is not None:
                progress_bar.update(1)
                progress_bar.set_postfix(
                    {
                        "judge": f"{judge_overall_mean:.4f}",
                        "judge_item": f"{judge_item_mean:.4f}",
                        "reward": f"{reward_mean:.4f}",
                        "t_rollout": f"{rollout_elapsed:.1f}s",
                        "t_judge": f"{judge_elapsed:.1f}s",
                    },
                    refresh=False,
                )
            else:
                print(
                    f"rank={accelerator.process_index} epoch={epoch+1} row={row_index}/{len(prompt_rows)} "
                    f"query_id={query_id} reward_mean={reward_mean:.4f} "
                    f"judge_overall_mean={judge_overall_mean:.4f} judge_item_mean={judge_item_mean:.4f} "
                    f"t_rollout={rollout_elapsed:.2f}s t_judge={judge_elapsed:.2f}s"
                )

        if progress_bar is not None:
            progress_bar.close()

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        unwrapped_model = accelerator.unwrap_model(model)
        unwrapped_model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        print(f"saved RL checkpoint to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
