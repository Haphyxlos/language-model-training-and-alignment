import argparse
import csv
import os
import sys
import time
import torch
import numpy as np
from cs336_basics.optimizer import AdamW, get_lr_cosine_schedule
from cs336_basics.serialization import save_checkpoint, load_checkpoint
from cs336_basics.model import TransformerLM
from cs336_basics.nn_utils import clip_gradient_norm, cross_entropy
from cs336_basics.data import get_batch


def write_run_config(args: argparse.Namespace, path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["key", "value"])
        writer.writeheader()
        writer.writerow({"key": "command", "value": " ".join(sys.argv)})
        for key, value in sorted(vars(args).items()):
            writer.writerow({"key": key, "value": value})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--context_length", type=int, default=256)
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--num_heads", type=int, default=16)
    parser.add_argument("--d_ff", type=int, default=1344)
    parser.add_argument("--vocab_size", type=int, default=10000)
    parser.add_argument("--norm_type", choices=["rmsnorm", "none"], default="rmsnorm")
    parser.add_argument("--block_order", choices=["pre_norm", "post_norm"], default="pre_norm")
    parser.add_argument("--positional_encoding", choices=["rope", "none"], default="rope")
    parser.add_argument("--ffn_type", choices=["swiglu", "silu"], default="swiglu")
    parser.add_argument("--silu_d_ff", type=int, default=None)

    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--max_iters", type=int, default=10000)
    parser.add_argument("--warmup_iters", type=int, default=1000)
    parser.add_argument("--min_lr", type=float, default=6e-5)
    parser.add_argument("--max_norm", type=float, default=1.0)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--train_data_path", type=str, required=True)
    parser.add_argument("--valid_data_path", type=str, required=True)
    parser.add_argument("--data_dtype", type=str, default="uint16", choices=["uint16", "uint32", "int64"])
    parser.add_argument("--out_dir", type=str, default="out")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--eval_interval", type=int, default=100)
    parser.add_argument("--eval_batches", type=int, default=1)
    parser.add_argument("--checkpoint_interval", type=int, default=1000)
    parser.add_argument("--log_path", type=str, default=None)

    parser.add_argument("--rope_theta", type=float, default=10000.0)
    parser.add_argument("--wandb_project", type=str, default=None)
    parser.add_argument("--run_name", type=str, default=None)

    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if not os.path.exists(args.train_data_path):
        raise FileNotFoundError(f"Training data not found at {args.train_data_path}")
    if not os.path.exists(args.valid_data_path):
        raise FileNotFoundError(f"Validation data not found at {args.valid_data_path}")

    data_dtype = np.dtype(args.data_dtype)
    train_data = np.memmap(args.train_data_path, dtype=data_dtype, mode="r")
    val_data = np.memmap(args.valid_data_path, dtype=data_dtype, mode="r")

    print(f"Training tokens: {len(train_data)}")
    print(f"Validation tokens: {len(val_data)}")

    model = TransformerLM(
        vocab_size=args.vocab_size,
        max_seq_len=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta,
        norm_type=args.norm_type,
        block_order=args.block_order,
        positional_encoding=args.positional_encoding,
        ffn_type=args.ffn_type,
        silu_d_ff=args.silu_d_ff,
        device=args.device,
    ).to(args.device)

    optimizer = AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(args.beta1, args.beta2),
        weight_decay=args.weight_decay,
    )
    start_iter = 0
    ckpt_path = os.path.join(args.out_dir, "ckpt.pt")
    if os.path.exists(ckpt_path):
        start_iter = load_checkpoint(ckpt_path, model, optimizer)
        print(f"Resuming from iteration {start_iter}")

    wandb_run = None
    if args.wandb_project is not None:
        import wandb

        wandb_run = wandb.init(project=args.wandb_project, name=args.run_name, config=vars(args))

    log_path = args.log_path or os.path.join(args.out_dir, "metrics.csv")
    write_run_config(args, os.path.join(args.out_dir, "run_config.csv"))
    if not os.path.exists(log_path):
        with open(log_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["iter", "elapsed_sec", "tokens_seen", "train_loss", "val_loss", "lr"],
            )
            writer.writeheader()

    start_time = time.time()

    for it in range(start_iter, args.max_iters):
        lr = get_lr_cosine_schedule(it, args.lr, args.min_lr, args.warmup_iters, args.max_iters)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        model.train()
        x, y = get_batch(train_data, args.batch_size, args.context_length, args.device)

        logits = model(x)
        loss = cross_entropy(logits, y)

        optimizer.zero_grad()
        loss.backward()

        clip_gradient_norm(model.parameters(), args.max_norm)

        optimizer.step()

        if it % args.eval_interval == 0 or it == args.max_iters - 1:
            model.eval()
            with torch.no_grad():
                val_losses = []
                for _ in range(args.eval_batches):
                    vx, vy = get_batch(val_data, args.batch_size, args.context_length, args.device)
                    v_logits = model(vx)
                    val_losses.append(cross_entropy(v_logits, vy).item())
                v_loss = sum(val_losses) / len(val_losses)

                elapsed_sec = time.time() - start_time
                tokens_seen = (it + 1) * args.batch_size * args.context_length
                print(f"Iter {it}: train_loss {loss.item():.4f}, val_loss {v_loss:.4f}, lr {lr:.2e}")
                with open(log_path, "a", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(
                        f,
                        fieldnames=["iter", "elapsed_sec", "tokens_seen", "train_loss", "val_loss", "lr"],
                    )
                    writer.writerow(
                        {
                            "iter": it + 1,
                            "elapsed_sec": elapsed_sec,
                            "tokens_seen": tokens_seen,
                            "train_loss": loss.item(),
                            "val_loss": v_loss,
                            "lr": lr,
                        }
                    )
                if wandb_run is not None:
                    wandb_run.log(
                        {
                            "train/loss": loss.item(),
                            "val/loss": v_loss,
                            "lr": lr,
                            "iter": it + 1,
                            "tokens_seen": tokens_seen,
                            "elapsed_sec": elapsed_sec,
                        }
                    )

        if args.checkpoint_interval > 0 and (it + 1) % args.checkpoint_interval == 0:
            save_checkpoint(model, optimizer, it + 1, ckpt_path)

    save_checkpoint(model, optimizer, args.max_iters, os.path.join(args.out_dir, "ckpt_final.pt"))
    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
