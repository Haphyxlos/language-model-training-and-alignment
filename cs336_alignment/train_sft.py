from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from transformers import AutoModelForCausalLM, AutoTokenizer

from cs336_alignment.sft_data import PackedSFTDataset, iterate_batches

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "safety_augmented_ultrachat_200k_single_turn"
DEFAULT_TRAIN_PATH = DEFAULT_DATA_DIR / "train.jsonl.gz"
DEFAULT_VAL_PATH = DEFAULT_DATA_DIR / "test.jsonl.gz"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "sft_model"


def make_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
) -> LambdaLR:
    def lr_lambda(current_step: int) -> float:
        if num_training_steps <= 0:
            return 1.0
        if num_warmup_steps > 0 and current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, lr_lambda)


def compute_lm_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]),
        labels.reshape(-1),
    )


@torch.no_grad()
def evaluate_loss(
    model: torch.nn.Module,
    dataloader,
    device: torch.device,
    max_batches: int | None = None,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    total_batches = 0

    for batch_idx, batch in enumerate(dataloader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        logits = model(input_ids=input_ids).logits
        loss = compute_lm_loss(logits, labels)
        num_tokens = labels.numel()
        total_loss += loss.item() * num_tokens
        total_tokens += num_tokens
        total_batches += 1

    mean_loss = total_loss / total_tokens if total_tokens else float("nan")
    return {
        "loss": mean_loss,
        "perplexity": math.exp(mean_loss) if math.isfinite(mean_loss) else float("nan"),
        "num_tokens": float(total_tokens),
        "num_batches": float(total_batches),
    }


def append_jsonl(record: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_model_and_tokenizer(model, tokenizer, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_directory=output_dir)
    tokenizer.save_pretrained(save_directory=output_dir)


def train_sft(args: argparse.Namespace) -> dict[str, Any]:
    if args.train_batch_size <= 0:
        raise ValueError("--train-batch-size must be positive.")
    if args.gradient_accumulation_steps <= 0:
        raise ValueError("--gradient-accumulation-steps must be positive.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "train_metrics.jsonl"
    if metrics_path.exists() and args.overwrite_metrics:
        metrics_path.unlink()

    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device if args.device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        attn_implementation=args.attn_implementation,
    )
    model.to(device)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    train_dataset = PackedSFTDataset(
        tokenizer=tokenizer,
        dataset_path=args.train_path,
        seq_length=args.seq_length,
        shuffle=True,
        seed=args.seed,
    )
    val_dataset = PackedSFTDataset(
        tokenizer=tokenizer,
        dataset_path=args.val_path,
        seq_length=args.seq_length,
        shuffle=False,
        seed=args.seed,
    )

    train_loader = iterate_batches(train_dataset, batch_size=args.train_batch_size, shuffle=True)
    val_loader = iterate_batches(val_dataset, batch_size=args.eval_batch_size, shuffle=False)

    updates_per_epoch = math.ceil(len(train_loader) / args.gradient_accumulation_steps)
    planned_updates = updates_per_epoch * args.num_epochs
    total_updates = min(planned_updates, args.max_train_steps) if args.max_train_steps is not None else planned_updates
    warmup_steps = int(args.warmup_ratio * total_updates)

    optimizer = AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        betas=(args.adam_beta1, args.adam_beta2),
        eps=args.adam_epsilon,
    )
    scheduler = make_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_updates,
    )

    run_config = {
        "model_name_or_path": args.model_name_or_path,
        "train_path": str(args.train_path),
        "val_path": str(args.val_path),
        "output_dir": str(output_dir),
        "seq_length": args.seq_length,
        "train_batch_size": args.train_batch_size,
        "eval_batch_size": args.eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "effective_batch_size": args.train_batch_size * args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "num_epochs": args.num_epochs,
        "max_train_steps": args.max_train_steps,
        "warmup_steps": warmup_steps,
        "total_updates": total_updates,
        "device": str(device),
    }
    with open(output_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2, ensure_ascii=False)

    print(json.dumps({"event": "start", **run_config}, indent=2, ensure_ascii=False))

    optimizer.zero_grad(set_to_none=True)
    global_update = 0
    micro_step = 0
    train_start = time.perf_counter()
    last_loss = float("nan")
    final_val_metrics: dict[str, float] | None = None

    for epoch in range(args.num_epochs):
        model.train()
        for batch_idx, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            logits = model(input_ids=input_ids).logits
            loss = compute_lm_loss(logits, labels)
            (loss / args.gradient_accumulation_steps).backward()
            last_loss = loss.item()
            micro_step += 1

            should_step = micro_step % args.gradient_accumulation_steps == 0
            is_last_batch = batch_idx == len(train_loader) - 1
            if not should_step and not is_last_batch:
                continue

            grad_norm = None
            if args.max_grad_norm is not None:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                grad_norm = float(grad_norm.item())

            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_update += 1

            if global_update % args.logging_steps == 0 or global_update == 1:
                record = {
                    "event": "train",
                    "epoch": epoch,
                    "update": global_update,
                    "micro_step": micro_step,
                    "train_loss": last_loss,
                    "learning_rate": scheduler.get_last_lr()[0],
                    "grad_norm": grad_norm,
                    "elapsed_seconds": time.perf_counter() - train_start,
                }
                print(json.dumps(record, ensure_ascii=False))
                append_jsonl(record, metrics_path)

            if args.eval_steps > 0 and global_update % args.eval_steps == 0:
                val_metrics = evaluate_loss(
                    model=model,
                    dataloader=val_loader,
                    device=device,
                    max_batches=args.max_eval_batches,
                )
                final_val_metrics = val_metrics
                record = {
                    "event": "eval",
                    "epoch": epoch,
                    "update": global_update,
                    **{f"val_{key}": value for key, value in val_metrics.items()},
                    "elapsed_seconds": time.perf_counter() - train_start,
                }
                print(json.dumps(record, ensure_ascii=False))
                append_jsonl(record, metrics_path)
                model.train()

            if args.save_steps > 0 and global_update % args.save_steps == 0:
                save_model_and_tokenizer(model, tokenizer, output_dir / f"checkpoint-{global_update}")

            if global_update >= total_updates:
                break
        if global_update >= total_updates:
            break

    final_val_metrics = evaluate_loss(
        model=model,
        dataloader=val_loader,
        device=device,
        max_batches=args.max_eval_batches,
    )
    final_record = {
        "event": "final",
        "update": global_update,
        "train_loss": last_loss,
        **{f"val_{key}": value for key, value in final_val_metrics.items()},
        "elapsed_seconds": time.perf_counter() - train_start,
    }
    print(json.dumps(final_record, ensure_ascii=False))
    append_jsonl(final_record, metrics_path)

    save_model_and_tokenizer(model, tokenizer, output_dir)

    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(final_record | run_config, f, indent=2, ensure_ascii=False)

    return final_record | run_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run supervised fine-tuning on instruction data.")
    parser.add_argument("--model-name-or-path", required=True)
    parser.add_argument("--train-path", type=Path, default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--val-path", type=Path, default=DEFAULT_VAL_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seq-length", type=int, default=512)
    parser.add_argument("--train-batch-size", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--num-epochs", type=int, default=1)
    parser.add_argument("--max-train-steps", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--adam-beta1", type=float, default=0.9)
    parser.add_argument("--adam-beta2", type=float, default=0.95)
    parser.add_argument("--adam-epsilon", type=float, default=1e-8)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--save-steps", type=int, default=0)
    parser.add_argument("--max-eval-batches", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--attn-implementation", default="flash_attention_2")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--overwrite-metrics", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


if __name__ == "__main__":
    train_sft(parse_args())
