from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
from torch.optim import RMSprop
from transformers import AutoModelForCausalLM, AutoTokenizer

from cs336_alignment.dpo import compute_dpo_stats_batch, tensor_to_float
from cs336_alignment.hh_data import (
    DEFAULT_HH_FILES,
    load_hh_preference_dataset,
    split_hh_preference_dataset,
)
from cs336_alignment.sft_data import load_sft_prompt_template
from cs336_alignment.train_sft import append_jsonl, save_model_and_tokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "dpo_model"


def choose_device(device_arg: str | None, fallback_cuda_index: int) -> torch.device:
    if device_arg is not None:
        return torch.device(device_arg)
    if torch.cuda.is_available():
        count = torch.cuda.device_count()
        return torch.device(f"cuda:{min(fallback_cuda_index, max(0, count - 1))}")
    return torch.device("cpu")


def load_causal_lm(
    model_name_or_path: str,
    device: torch.device,
    attn_implementation: str,
):
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        attn_implementation=attn_implementation,
    )
    return model.to(device)


def resolve_attn_implementation(requested: str, prefer_flash_attention_2: bool) -> str:
    if not prefer_flash_attention_2:
        return requested
    if requested not in {"auto", "sdpa", "flash_attention_2"}:
        return requested
    if importlib.util.find_spec("flash_attn") is None:
        return requested
    if not torch.cuda.is_available():
        return requested
    return "flash_attention_2"


def set_requires_grad(model: torch.nn.Module, requires_grad: bool) -> None:
    for param in model.parameters():
        param.requires_grad_(requires_grad)


def iter_batches(examples: list[dict[str, Any]], batch_size: int):
    for start in range(0, len(examples), batch_size):
        yield examples[start : start + batch_size]


def should_skip_for_length(
    tokenizer,
    prompt_template: str,
    example: dict[str, Any],
    max_seq_length: int | None,
) -> bool:
    if max_seq_length is None:
        return False
    eos_token_id = tokenizer.eos_token_id
    if eos_token_id is None:
        raise ValueError("Tokenizer must define eos_token_id.")

    for response_key in ("chosen", "rejected"):
        text = prompt_template.format(
            instruction=example["instruction"],
            response=example[response_key],
        ).rstrip()
        token_ids = tokenizer.encode(text) + [eos_token_id]
        if len(token_ids) > max_seq_length:
            return True
    return False


@torch.no_grad()
def evaluate_dpo(
    lm: torch.nn.Module,
    lm_ref: torch.nn.Module,
    tokenizer,
    validation_examples: list[dict[str, Any]],
    beta: float,
    prompt_template: str,
    max_seq_length: int | None,
    max_examples: int | None = None,
    eval_batch_size: int = 1,
) -> dict[str, float]:
    lm.eval()
    lm_ref.eval()
    examples = validation_examples if max_examples is None else validation_examples[:max_examples]

    losses: list[float] = []
    implicit_correct = 0
    policy_correct = 0
    skipped = 0

    for example in examples:
        if should_skip_for_length(tokenizer, prompt_template, example, max_seq_length):
            skipped += 1
            continue

    usable_examples = [
        example
        for example in examples
        if not should_skip_for_length(tokenizer, prompt_template, example, max_seq_length)
    ]
    for batch_examples in iter_batches(usable_examples, eval_batch_size):
        stats = compute_dpo_stats_batch(
            lm=lm,
            lm_ref=lm_ref,
            tokenizer=tokenizer,
            beta=beta,
            examples=batch_examples,
            prompt_template=prompt_template,
            max_length=max_seq_length,
        )
        losses.extend(float(loss) for loss in stats["loss_per_example"].detach().cpu())
        implicit_correct += int((stats["implicit_reward_margin"] > 0.0).sum().detach().cpu().item())
        policy_correct += int((stats["policy_margin"] > 0.0).sum().detach().cpu().item())

    evaluated = len(losses)
    return {
        "val_loss": sum(losses) / evaluated if evaluated else float("nan"),
        "val_accuracy": implicit_correct / evaluated if evaluated else 0.0,
        "val_policy_accuracy": policy_correct / evaluated if evaluated else 0.0,
        "val_examples": float(evaluated),
        "val_skipped": float(skipped),
    }


def save_checkpoint(
    model,
    tokenizer,
    output_dir: Path,
    name: str,
    metadata: dict[str, Any],
) -> None:
    checkpoint_dir = output_dir / name
    save_model_and_tokenizer(model, tokenizer, checkpoint_dir)
    with open(checkpoint_dir / "checkpoint_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)


def train_dpo(args: argparse.Namespace) -> dict[str, Any]:
    if args.gradient_accumulation_steps <= 0:
        raise ValueError("--gradient-accumulation-steps must be positive.")
    if args.train_batch_size <= 0:
        raise ValueError("--train-batch-size must be positive.")
    if args.eval_batch_size <= 0:
        raise ValueError("--eval-batch-size must be positive.")
    if args.beta <= 0:
        raise ValueError("--beta must be positive.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "train_metrics.jsonl"
    if metrics_path.exists() and args.overwrite_metrics:
        metrics_path.unlink()

    torch.set_float32_matmul_precision("high")
    policy_device = choose_device(args.policy_device, 0)
    ref_device = choose_device(args.reference_device, 1)
    attn_implementation = resolve_attn_implementation(
        args.attn_implementation,
        prefer_flash_attention_2=args.prefer_flash_attention_2,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    prompt_template = load_sft_prompt_template()
    lm = load_causal_lm(args.model_name_or_path, policy_device, attn_implementation)
    reference_path = args.reference_model_name_or_path or args.model_name_or_path
    lm_ref = load_causal_lm(reference_path, ref_device, attn_implementation)
    lm_ref.eval()
    set_requires_grad(lm_ref, False)

    if args.gradient_checkpointing:
        lm.gradient_checkpointing_enable()
        lm.config.use_cache = False

    examples = load_hh_preference_dataset(
        paths=tuple(Path(path) for path in args.hh_paths),
        shuffle=True,
        seed=args.seed,
        limit=args.limit,
    )
    train_examples, validation_examples = split_hh_preference_dataset(
        examples,
        validation_size=args.validation_size,
    )
    if args.max_train_examples is not None:
        train_examples = train_examples[: args.max_train_examples]

    optimizer = RMSprop(lm.parameters(), lr=args.learning_rate, alpha=args.rmsprop_alpha, eps=args.rmsprop_eps)
    run_config = {
        "model_name_or_path": args.model_name_or_path,
        "reference_model_name_or_path": reference_path,
        "output_dir": str(output_dir),
        "num_train_examples": len(train_examples),
        "num_validation_examples": len(validation_examples),
        "beta": args.beta,
        "learning_rate": args.learning_rate,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "train_batch_size": args.train_batch_size,
        "eval_batch_size": args.eval_batch_size,
        "effective_batch_size": args.gradient_accumulation_steps,
        "num_epochs": args.num_epochs,
        "max_seq_length": args.max_seq_length,
        "policy_device": str(policy_device),
        "reference_device": str(ref_device),
        "requested_attn_implementation": args.attn_implementation,
        "attn_implementation": attn_implementation,
        "optimizer": "RMSprop",
    }
    with open(output_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2, ensure_ascii=False)
    print(json.dumps({"event": "start", **run_config}, indent=2, ensure_ascii=False))

    best_val_accuracy = -math.inf
    best_update = 0
    global_update = 0
    micro_step = 0
    train_start = time.perf_counter()
    recent_losses: list[float] = []
    skipped_train = 0
    accumulated_examples = 0

    optimizer.zero_grad(set_to_none=True)
    for epoch in range(args.num_epochs):
        lm.train()
        epoch_examples = list(train_examples)
        random.Random(args.seed + epoch).shuffle(epoch_examples)
        usable_epoch_examples = []
        for example in epoch_examples:
            if should_skip_for_length(tokenizer, prompt_template, example, args.max_seq_length):
                skipped_train += 1
            else:
                usable_epoch_examples.append(example)

        for batch_index, batch_examples in enumerate(iter_batches(usable_epoch_examples, args.train_batch_size)):
            stats = compute_dpo_stats_batch(
                lm=lm,
                lm_ref=lm_ref,
                tokenizer=tokenizer,
                beta=args.beta,
                examples=batch_examples,
                prompt_template=prompt_template,
                max_length=args.max_seq_length,
            )
            loss = stats["loss"]
            batch_example_count = len(batch_examples)
            (loss * batch_example_count / args.gradient_accumulation_steps).backward()
            micro_step += batch_example_count
            accumulated_examples += batch_example_count
            recent_losses.extend(float(loss_value) for loss_value in stats["loss_per_example"].detach().cpu())

            should_step = accumulated_examples >= args.gradient_accumulation_steps
            is_last_batch = batch_index == math.ceil(len(usable_epoch_examples) / args.train_batch_size) - 1
            if not should_step and not is_last_batch:
                continue

            grad_norm = None
            if args.max_grad_norm is not None:
                grad_norm_tensor = torch.nn.utils.clip_grad_norm_(lm.parameters(), args.max_grad_norm)
                grad_norm = tensor_to_float(grad_norm_tensor)

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_update += 1
            accumulated_examples = 0

            if global_update % args.logging_steps == 0 or global_update == 1:
                record = {
                    "event": "train",
                    "epoch": epoch,
                    "update": global_update,
                    "micro_step": micro_step,
                    "train_batch_size": args.train_batch_size,
                    "train_loss": sum(recent_losses) / len(recent_losses),
                    "last_loss": recent_losses[-1],
                    "grad_norm": grad_norm,
                    "skipped_train": skipped_train,
                    "elapsed_seconds": time.perf_counter() - train_start,
                }
                print(json.dumps(record, ensure_ascii=False))
                append_jsonl(record, metrics_path)
                recent_losses.clear()

            if args.eval_steps > 0 and global_update % args.eval_steps == 0:
                val_metrics = evaluate_dpo(
                    lm=lm,
                    lm_ref=lm_ref,
                    tokenizer=tokenizer,
                    validation_examples=validation_examples,
                    beta=args.beta,
                    prompt_template=prompt_template,
                    max_seq_length=args.max_seq_length,
                    max_examples=args.max_eval_examples,
                    eval_batch_size=args.eval_batch_size,
                )
                record = {
                    "event": "eval",
                    "epoch": epoch,
                    "update": global_update,
                    **val_metrics,
                    "elapsed_seconds": time.perf_counter() - train_start,
                }
                print(json.dumps(record, ensure_ascii=False))
                append_jsonl(record, metrics_path)

                if val_metrics["val_accuracy"] > best_val_accuracy:
                    best_val_accuracy = val_metrics["val_accuracy"]
                    best_update = global_update
                    save_checkpoint(lm, tokenizer, output_dir, "best", record)
                lm.train()

            if args.save_steps > 0 and global_update % args.save_steps == 0:
                save_checkpoint(
                    lm,
                    tokenizer,
                    output_dir,
                    f"checkpoint-{global_update}",
                    {"event": "checkpoint", "update": global_update},
                )

            if args.max_train_steps is not None and global_update >= args.max_train_steps:
                break

        if args.max_train_steps is not None and global_update >= args.max_train_steps:
            break

    final_val_metrics = evaluate_dpo(
        lm=lm,
        lm_ref=lm_ref,
        tokenizer=tokenizer,
        validation_examples=validation_examples,
        beta=args.beta,
        prompt_template=prompt_template,
        max_seq_length=args.max_seq_length,
        max_examples=args.max_eval_examples,
        eval_batch_size=args.eval_batch_size,
    )
    final_record = {
        "event": "final",
        "update": global_update,
        "best_update": best_update,
        "best_val_accuracy": best_val_accuracy,
        "skipped_train": skipped_train,
        **final_val_metrics,
        "elapsed_seconds": time.perf_counter() - train_start,
    }
    print(json.dumps(final_record, ensure_ascii=False))
    append_jsonl(final_record, metrics_path)

    save_checkpoint(lm, tokenizer, output_dir, "final", final_record)
    if best_update == 0:
        save_checkpoint(lm, tokenizer, output_dir, "best", final_record)

    summary = final_record | run_config
    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an instruction-tuned model with DPO on Anthropic HH.")
    parser.add_argument("--model-name-or-path", required=True)
    parser.add_argument("--reference-model-name-or-path", default=None)
    parser.add_argument("--hh-paths", type=Path, nargs="+", default=list(DEFAULT_HH_FILES))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--validation-size", type=int, default=200)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-train-examples", type=int, default=None)
    parser.add_argument("--max-train-steps", type=int, default=None)
    parser.add_argument("--max-eval-examples", type=int, default=None)
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--num-epochs", type=int, default=1)
    parser.add_argument("--train-batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=64)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--rmsprop-alpha", type=float, default=0.99)
    parser.add_argument("--rmsprop-eps", type=float, default=1e-8)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--logging-steps", type=int, default=1)
    parser.add_argument("--eval-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--policy-device", default=None)
    parser.add_argument("--reference-device", default=None)
    parser.add_argument("--attn-implementation", default="flash_attention_2")
    parser.add_argument("--prefer-flash-attention-2", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--overwrite-metrics", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


if __name__ == "__main__":
    train_dpo(parse_args())
