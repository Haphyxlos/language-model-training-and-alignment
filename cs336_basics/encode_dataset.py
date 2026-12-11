import argparse
import ast
import os
from pathlib import Path

import numpy as np

from cs336_basics.tokenizer import BPETokenizer


def load_vocab(vocab_path: str | os.PathLike) -> dict[int, bytes]:
    vocab: dict[int, bytes] = {}
    with open(vocab_path, encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.rstrip("\n")
            if not line:
                continue
            try:
                idx_text, token_text = line.split("\t", 1)
                idx = int(idx_text)
                token = ast.literal_eval(token_text)
            except (SyntaxError, ValueError) as exc:
                raise ValueError(f"Invalid vocab line {line_number} in {vocab_path!s}: {line!r}") from exc
            if not isinstance(token, bytes):
                raise ValueError(f"Vocab line {line_number} did not parse to bytes: {line!r}")
            vocab[idx] = token
    return vocab


def load_merges(merges_path: str | os.PathLike) -> list[tuple[bytes, bytes]]:
    merges: list[tuple[bytes, bytes]] = []
    with open(merges_path, encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.rstrip("\n")
            if not line:
                continue
            try:
                left_text, right_text = line.split("\t", 1)
                left = ast.literal_eval(left_text)
                right = ast.literal_eval(right_text)
            except (SyntaxError, ValueError) as exc:
                raise ValueError(f"Invalid merge line {line_number} in {merges_path!s}: {line!r}") from exc
            if not isinstance(left, bytes) or not isinstance(right, bytes):
                raise ValueError(f"Merge line {line_number} did not parse to bytes: {line!r}")
            merges.append((left, right))
    return merges


def resolve_dtype(dtype_name: str, vocab: dict[int, bytes]) -> np.dtype:
    max_token_id = max(vocab)
    if dtype_name == "auto":
        return np.dtype(np.uint16 if max_token_id <= np.iinfo(np.uint16).max else np.uint32)

    dtype = np.dtype(dtype_name)
    if not np.issubdtype(dtype, np.integer):
        raise ValueError(f"Token dtype must be an integer dtype, got {dtype}")
    if max_token_id > np.iinfo(dtype).max:
        raise ValueError(f"Vocab max token id {max_token_id} does not fit in {dtype}")
    return dtype


def encode_file(
    input_path: str | os.PathLike,
    output_path: str | os.PathLike,
    tokenizer: BPETokenizer,
    dtype: np.dtype,
    buffer_tokens: int,
    max_tokens: int | None = None,
) -> int:
    token_count = 0
    buffer: list[int] = []
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(input_path, encoding="utf-8", errors="replace") as input_file, open(output_path, "wb") as output_file:
        for token_id in tokenizer.encode_iterable(input_file):
            buffer.append(token_id)
            token_count += 1

            if max_tokens is not None and token_count >= max_tokens:
                break

            if len(buffer) >= buffer_tokens:
                np.asarray(buffer, dtype=dtype).tofile(output_file)
                buffer.clear()

        if buffer:
            np.asarray(buffer, dtype=dtype).tofile(output_file)

    return token_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Encode raw text into token-id binary data for np.memmap training.")
    parser.add_argument("--input_path", required=True, help="Raw UTF-8 text file to encode.")
    parser.add_argument("--vocab_path", required=True, help="Serialized vocab txt produced by train_bpe scripts.")
    parser.add_argument("--merges_path", required=True, help="Serialized merges txt produced by train_bpe scripts.")
    parser.add_argument("--output_path", required=True, help="Output raw binary token-id file.")
    parser.add_argument("--dtype", default="auto", choices=["auto", "uint16", "uint32", "int64"])
    parser.add_argument("--buffer_tokens", type=int, default=1_000_000)
    parser.add_argument("--max_tokens", type=int, default=None, help="Optional debug limit for smoke tests.")
    parser.add_argument(
        "--special_token",
        action="append",
        dest="special_tokens",
        default=None,
        help="Special token to preserve atomically. Repeat for multiple tokens.",
    )
    args = parser.parse_args()

    vocab = load_vocab(args.vocab_path)
    merges = load_merges(args.merges_path)
    dtype = resolve_dtype(args.dtype, vocab)
    special_tokens = args.special_tokens if args.special_tokens is not None else ["<|endoftext|>"]
    tokenizer = BPETokenizer(vocab=vocab, merges=merges, special_tokens=special_tokens)

    token_count = encode_file(
        input_path=args.input_path,
        output_path=args.output_path,
        tokenizer=tokenizer,
        dtype=dtype,
        buffer_tokens=args.buffer_tokens,
        max_tokens=args.max_tokens,
    )

    output_size = Path(args.output_path).stat().st_size
    print(f"Encoded {token_count:,} tokens to {args.output_path}")
    print(f"dtype={dtype}, bytes={output_size:,}, tokens_in_memmap={output_size // dtype.itemsize:,}")


if __name__ == "__main__":
    main()
