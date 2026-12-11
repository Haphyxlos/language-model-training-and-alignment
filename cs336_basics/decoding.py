import argparse
from pathlib import Path

import torch


def softmax_with_temperature(logits: torch.Tensor, temperature: float = 1.0, dim: int = -1) -> torch.Tensor:

    scaled = logits / temperature
    mx = scaled.max(dim=dim, keepdim=True).values
    scaled_shifted = scaled - mx
    exp_scaled = torch.exp(scaled_shifted)
    sum_exp = exp_scaled.sum(dim=dim, keepdim=True)
    return exp_scaled / sum_exp


def top_p_sample(probs: torch.Tensor, p: float = 1.0) -> torch.Tensor:
    if p >= 1.0:
        return torch.multinomial(probs, num_samples=1).squeeze(-1)
    sorted_probs, sorted_indices = torch.sort(probs, descending=True)

    cum_probs = torch.cumsum(sorted_probs, dim=0)

    mask_remove = cum_probs - sorted_probs >= p
    sorted_probs[mask_remove] = 0.0
    total_probs = sorted_probs.sum()
    if total_probs <= 0 or torch.isnan(total_probs):
        return sorted_indices[0]

    if torch.isnan(total_probs).any() or (sorted_probs < 0).any():
        return sorted_indices[0]
    sorted_probs /= total_probs
    sampled_rank = torch.multinomial(sorted_probs, num_samples=1)
    return sorted_indices[sampled_rank].squeeze(-1)


def decode(
    model: torch.nn.Module,
    prompt_tokens: torch.Tensor,
    max_new_tokens: int = 200,
    temperature: float = 1.0,
    top_p: float = 1.0,
    eos_token_id: int | None = None,
    device: torch.device | None = None,
) -> torch.Tensor:

    model.eval()

    if device is None:
        device = next(model.parameters()).device
    if prompt_tokens.dim() == 1:
        tokens = prompt_tokens.unsqueeze(0)
    else:
        tokens = prompt_tokens
    tokens = tokens.to(device)

    context_length = getattr(model, "context_length", getattr(model, "max_seq_len", tokens.shape[1]))

    with torch.no_grad():
        for _ in range(max_new_tokens):
            input_ids = tokens[:, -context_length:]

            logits = model(input_ids)
            next_logits = logits[0, -1, :]

            probs = softmax_with_temperature(next_logits, temperature)

            next_token = top_p_sample(probs, top_p)

            tokens = torch.cat(
                [tokens, next_token.view(1, 1)],
                dim=1,
            )
            if eos_token_id is not None and next_token.item() == eos_token_id:
                break

        return tokens[0]


def generate_text(
    model: torch.nn.Module,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 200,
    temperature: float = 1.0,
    top_p: float = 1.0,
    eos_token_id: int | None = None,
    device: torch.device | None = None,
) -> str:
    if device is None:
        device = next(model.parameters()).device

    prompt_ids = tokenizer.encode(prompt)
    prompt_tensor = torch.tensor(prompt_ids, dtype=torch.long, device=device)

    output_ids = decode(
        model=model,
        prompt_tokens=prompt_tensor,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        eos_token_id=eos_token_id,
        device=device,
    )

    return tokenizer.decode(output_ids.tolist())


def load_model_state(checkpoint_path: str, model: torch.nn.Module, device: torch.device) -> int | None:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        return checkpoint.get("iteration")
    model.load_state_dict(checkpoint)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text from a trained TransformerLM checkpoint.")
    parser.add_argument("--checkpoint_path", required=True)
    parser.add_argument("--vocab_path", required=True)
    parser.add_argument("--merges_path", required=True)
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--output_path", default=None)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--special_token", action="append", dest="special_tokens", default=None)

    parser.add_argument("--vocab_size", type=int, default=10000)
    parser.add_argument("--context_length", type=int, default=256)
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--num_heads", type=int, default=16)
    parser.add_argument("--d_ff", type=int, default=1344)
    parser.add_argument("--rope_theta", type=float, default=10000.0)
    parser.add_argument("--norm_type", choices=["rmsnorm", "none"], default="rmsnorm")
    parser.add_argument("--block_order", choices=["pre_norm", "post_norm"], default="pre_norm")
    parser.add_argument("--positional_encoding", choices=["rope", "none"], default="rope")
    parser.add_argument("--ffn_type", choices=["swiglu", "silu"], default="swiglu")
    parser.add_argument("--silu_d_ff", type=int, default=None)
    args = parser.parse_args()

    if args.temperature <= 0:
        raise ValueError("--temperature must be positive")
    if not 0 < args.top_p <= 1:
        raise ValueError("--top_p must be in (0, 1]")

    from cs336_basics.encode_dataset import load_merges, load_vocab
    from cs336_basics.model import TransformerLM
    from cs336_basics.tokenizer import BPETokenizer

    special_tokens = args.special_tokens if args.special_tokens is not None else ["<|endoftext|>"]
    vocab = load_vocab(args.vocab_path)
    merges = load_merges(args.merges_path)
    tokenizer = BPETokenizer(vocab=vocab, merges=merges, special_tokens=special_tokens)

    device = torch.device(args.device)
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
        device=device,
    ).to(device)
    iteration = load_model_state(args.checkpoint_path, model, device)

    eos_token_id = None
    if special_tokens:
        eos_token_id = tokenizer.byte_to_id.get(special_tokens[0].encode("utf-8"))

    text = generate_text(
        model=model,
        tokenizer=tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        eos_token_id=eos_token_id,
        device=device,
    )

    if iteration is not None:
        print(f"Loaded checkpoint iteration: {iteration}")
    print(text)

    if args.output_path is not None:
        output_path = Path(args.output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
