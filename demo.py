"""Train a small BPE language model on CPU and sample from its saved checkpoint."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

from cs336_basics.decoding import generate_text, load_model_state
from cs336_basics.encode_dataset import encode_file
from cs336_basics.model import TransformerLM
from cs336_basics.tokenizer import BPETokenizer
from cs336_basics.train_bpe import train_bpe


ROOT = Path(__file__).resolve().parent


def main():
    torch.set_num_threads(1)
    artifacts = ROOT / "artifacts"
    artifacts.mkdir(exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="cpu-", dir=artifacts))
    corpus = ROOT / "examples"
    vocab, merges = train_bpe(corpus / "train.txt", 320)
    tokenizer = BPETokenizer(vocab, merges)
    # Same byte-literal format as the standalone encoding and decoding CLIs.
    (run / "vocab.txt").write_text(
        "".join(f"{i}\t{token!r}\n" for i, token in vocab.items()), encoding="utf-8"
    )
    (run / "merges.txt").write_text(
        "".join(f"{a!r}\t{b!r}\n" for a, b in merges), encoding="utf-8"
    )
    for split in ("train", "valid"):
        encode_file(corpus / f"{split}.txt", run / f"{split}.bin", tokenizer, np.dtype("uint16"), 1024)

    shape = dict(vocab_size=len(vocab), d_model=48, num_heads=4, num_layers=2, d_ff=96)
    context_length = 32
    shape_args = [arg for name, value in shape.items() for arg in (f"--{name}", str(value))]
    subprocess.run(
        [
            sys.executable, "-m", "cs336_basics.train", *shape_args,
            "--context_length", str(context_length), "--device", "cpu",
            "--train_data_path", str(run / "train.bin"), "--valid_data_path", str(run / "valid.bin"),
            "--out_dir", str(run), "--seed", "336", "--batch_size", "8",
            "--max_iters", "200", "--warmup_iters", "10", "--lr", "0.003",
            "--min_lr", "0.0003", "--eval_interval", "50", "--eval_batches", "4",
        ],
        cwd=ROOT, check=True, env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
    )

    device = torch.device("cpu")
    model = TransformerLM(**shape, max_seq_len=context_length, rope_theta=10000.0, device=device)
    step = load_model_state(str(run / "ckpt_final.pt"), model, device)
    torch.manual_seed(336)
    sample = generate_text(model, tokenizer, "The lamp", max_new_tokens=32, temperature=0.7, top_p=0.9)
    (run / "sample.txt").write_text(sample, encoding="utf-8")
    print(f"\nCheckpoint step {step}\n{sample}\n\nArtifacts: {run.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
