from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train Stage3 Rank-GRPO for skill retrieval.\n\n"
            "This entrypoint keeps the original Rank-GRPO training structure as much as possible, "
            "while adapting the reward source to an external judge LLM and the dataset format to "
            "our prompt JSONL files."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    core = parser.add_argument_group("Core setup")
    core.add_argument("--prompt-file", required=True, help="JSONL prompt file produced by our training pipeline.")
    core.add_argument("--model-name-or-path", required=True, help="Base model name or path.")
    core.add_argument("--adapter-path", default="", help="Optional LoRA/PEFT adapter to resume from.")
    core.add_argument("--use-lora", action="store_true", help="Create a fresh LoRA adapter when adapter-path is not provided.")
    core.add_argument(
        "--reward-func",
        default="judge_exp_inf",
        choices=["judge_exp_inf", "judge_log_decay"],
        help="Rank-aware reward shaping function backed by the judge model.",
    )
    core.add_argument("--top-k", type=int, default=10, help="Number of skills to generate per rollout.")
    core.add_argument("--output-dir", default="training/output/model_topk_rank_grpo", help="Output directory.")

    judge = parser.add_argument_group("Judge model")
    judge.add_argument("--judge-model", required=True, help="Judge model name.")
    judge.add_argument("--judge-base-url", required=True, help="Judge base URL.")
    judge.add_argument("--judge-api-key", required=True, help="Judge API key.")
    judge.add_argument("--judge-timeout-seconds", type=float, default=120.0, help="Judge request timeout.")
    judge.add_argument("--judge-max-retries", type=int, default=2, help="Judge max retries.")
    judge.add_argument(
        "--judge-cache-dir",
        default="training/output/judge_cache_rank_grpo",
        help="Judge cache directory.",
    )

    opt = parser.add_argument_group("Optimization hyperparameters")
    opt.add_argument("--lr", type=float, default=1e-6, help="Initial learning rate.")
    opt.add_argument("--adam-beta1", type=float, default=0.9, help="Adam beta1.")
    opt.add_argument("--adam-beta2", type=float, default=0.99, help="Adam beta2.")
    opt.add_argument("--kl-beta", type=float, default=1e-3, help="KL penalty coefficient.")
    opt.add_argument("--gradient-accumulation-steps", type=int, default=12, help="Gradient accumulation.")
    opt.add_argument("--optim", default="paged_adamw_8bit", help="Optimizer type.")

    lora = parser.add_argument_group("LoRA")
    lora.add_argument("--lora-r", type=int, default=32, help="LoRA rank.")
    lora.add_argument("--lora-alpha", type=int, default=64, help="LoRA alpha.")
    lora.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout.")
    lora.add_argument(
        "--lora-target-modules",
        default="q_proj,v_proj",
        help="Comma-separated target modules for LoRA.",
    )

    sched = parser.add_argument_group("Training schedule")
    sched.add_argument("--per-device-train-batch-size", type=int, default=8)
    sched.add_argument("--per-device-eval-batch-size", type=int, default=8)
    sched.add_argument("--num-train-epochs", type=int, default=2)
    sched.add_argument("--mu", type=int, default=1, help="Number of GRPO iterations.")

    gen = parser.add_argument_group("Generation parameters")
    gen.add_argument("--max-prompt-length", type=int, default=2048)
    gen.add_argument("--max-completion-length", type=int, default=256)
    gen.add_argument("--num-generations", type=int, default=8)
    gen.add_argument("--gradient-checkpointing", action="store_true")
    gen.add_argument("--temperature", type=float, default=1.0)
    gen.add_argument("--top-p", type=float, default=1.0)

    vllm = parser.add_argument_group("vLLM inference backend")
    vllm.add_argument("--use-vllm", action="store_true")
    vllm.add_argument("--vllm-mode", default="colocate")
    vllm.add_argument("--vllm-gpu-memory-utilization", type=float, default=0.5)
    vllm.add_argument("--vllm-tensor-parallel-size", type=int, default=1)
    vllm.add_argument(
        "--enable-constrained-decoding",
        action="store_true",
        help="Optional enhancement. Disabled by default to keep the first version close to Rank-GRPO.",
    )

    log = parser.add_argument_group("Logging / checkpointing")
    log.add_argument("--wandb-project", default="rank_grpo_stage3")
    log.add_argument("--logging-steps", type=int, default=10)
    log.add_argument("--save-strategy", default="steps")
    log.add_argument("--save-steps", type=int, default=200)
    log.add_argument("--resume-from-checkpoint", default="")

    misc = parser.add_argument_group("Miscellaneous")
    misc.add_argument("--seed", type=int, default=3407)
    misc.add_argument("--bf16", action="store_true")
    misc.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def _load_model_or_adapter(
    *,
    model_name_or_path: str,
    adapter_path: str,
    use_lora: bool,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    lora_target_modules: str,
) -> object:
    adapter_text = str(adapter_path or "").strip()
    if not adapter_text:
        if not use_lora:
            return str(model_name_or_path)
        try:
            from peft import LoraConfig, TaskType, get_peft_model
            from transformers import AutoModelForCausalLM
        except Exception as exc:
            raise RuntimeError("peft and transformers are required when using --use-lora") from exc

        model = AutoModelForCausalLM.from_pretrained(str(model_name_or_path))
        target_modules = [item.strip() for item in str(lora_target_modules or "").split(",") if item.strip()]
        peft_config = LoraConfig(
            r=max(1, int(lora_r)),
            lora_alpha=max(1, int(lora_alpha)),
            lora_dropout=max(0.0, float(lora_dropout)),
            target_modules=target_modules or ["q_proj", "v_proj"],
            task_type=TaskType.CAUSAL_LM,
            bias="none",
        )
        return get_peft_model(model, peft_config)

    try:
        from peft import AutoPeftModelForCausalLM
    except Exception as exc:
        raise RuntimeError("peft is required when using --adapter-path with Rank-GRPO stage3") from exc

    return AutoPeftModelForCausalLM.from_pretrained(
        adapter_text,
        is_trainable=True,
    )


def main() -> int:
    args = parse_args()

    if args.enable_constrained_decoding:
        print(
            "warning: constrained decoding support is not wired into this first Rank-GRPO stage3 entrypoint yet; "
            "continuing with unconstrained decoding to stay aligned with the baseline."
        )

    from accelerate import Accelerator
    from datasets import Dataset
    from trl import GRPOConfig

    from training.judge_topk import TopKJudge
    from training.rank_grpo import RankGRPOTrainer
    from training.rank_grpo_data import build_rank_grpo_dataset
    from training.rank_grpo_reward_funcs import (
        make_judge_reward_func_individual,
        make_judge_reward_func_log_decay,
    )

    accelerator = Accelerator()
    dataset: Dataset = build_rank_grpo_dataset(args.prompt_file)
    judge = TopKJudge(
        model=args.judge_model,
        base_url=args.judge_base_url,
        api_key=args.judge_api_key,
        cache_dir=args.judge_cache_dir,
        request_timeout=args.judge_timeout_seconds,
        max_retries=args.judge_max_retries,
    )

    if args.reward_func == "judge_exp_inf":
        reward_func = make_judge_reward_func_individual(rec_num=args.top_k, judge=judge)
    elif args.reward_func == "judge_log_decay":
        reward_func = make_judge_reward_func_log_decay(rec_num=args.top_k, judge=judge)
    else:
        raise ValueError(f"Unsupported reward func: {args.reward_func}")

    output_dir = str(Path(args.output_dir))
    run_name = f"stage3_rank_grpo_{Path(args.model_name_or_path).name}"

    config = GRPOConfig(
        importance_sampling_level="item",
        adam_beta1=args.adam_beta1,
        adam_beta2=args.adam_beta2,
        beta=args.kl_beta,
        epsilon=0.06,
        epsilon_high=0.08,
        output_dir=output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        num_train_epochs=args.num_train_epochs,
        num_iterations=args.mu,
        save_strategy=args.save_strategy,
        save_steps=args.save_steps,
        logging_steps=args.logging_steps,
        bf16=args.bf16,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.lr,
        optim=args.optim,
        lr_scheduler_type="constant",
        use_vllm=args.use_vllm,
        vllm_mode=args.vllm_mode,
        vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
        vllm_tensor_parallel_size=args.vllm_tensor_parallel_size,
        seed=args.seed,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        num_generations=args.num_generations,
        gradient_checkpointing=args.gradient_checkpointing,
        run_name=run_name,
        temperature=args.temperature,
        top_p=args.top_p,
    )

    model_ref = _load_model_or_adapter(
        model_name_or_path=str(args.model_name_or_path),
        adapter_path=str(args.adapter_path or ""),
        use_lora=bool(args.use_lora),
        lora_r=int(args.lora_r),
        lora_alpha=int(args.lora_alpha),
        lora_dropout=float(args.lora_dropout),
        lora_target_modules=str(args.lora_target_modules or ""),
    )

    trainer = RankGRPOTrainer(
        model=model_ref,
        reward_funcs=reward_func,
        rec_num=int(args.top_k),
        args=config,
        train_dataset=dataset,
        callbacks=[],
    )

    accelerator.print("🚀 Stage3 Rank-GRPO training …")
    trainer.train(resume_from_checkpoint=(args.resume_from_checkpoint or None))
    accelerator.print("✅ Stage3 Rank-GRPO done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
