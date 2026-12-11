from __future__ import annotations

import gzip
import json
import random
from pathlib import Path
from typing import Iterator

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import PreTrainedTokenizerBase

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SFT_PROMPT_PATH = PROJECT_ROOT / "examples" / "instruction.prompt"


def open_text(path: str | Path):
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def iter_sft_documents(
    dataset_path: str | Path,
    prompt_template: str,
) -> Iterator[str]:
    with open_text(dataset_path) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            yield prompt_template.format(
                instruction=row["prompt"],
                response=row["response"],
            ).rstrip()


def load_sft_prompt_template(prompt_path: str | Path = DEFAULT_SFT_PROMPT_PATH) -> str:
    with open(prompt_path, "r", encoding="utf-8") as f:
        return f.read()


class PackedSFTDataset(Dataset):
    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        dataset_path: str | Path,
        seq_length: int,
        shuffle: bool,
        prompt_path: str | Path = DEFAULT_SFT_PROMPT_PATH,
        seed: int = 0,
    ) -> None:
        if seq_length <= 0:
            raise ValueError("seq_length must be positive.")

        self.tokenizer = tokenizer
        self.dataset_path = Path(dataset_path)
        self.seq_length = seq_length
        self.prompt_template = load_sft_prompt_template(prompt_path)

        documents = list(iter_sft_documents(self.dataset_path, self.prompt_template))
        if shuffle:
            random.Random(seed).shuffle(documents)

        eos_token_id = tokenizer.eos_token_id
        if eos_token_id is None:
            raise ValueError("PackedSFTDataset requires a tokenizer with eos_token_id.")

        token_ids: list[int] = []
        for document in documents:
            token_ids.extend(tokenizer.encode(document))
            token_ids.append(eos_token_id)

        self.tokens = torch.tensor(token_ids, dtype=torch.long)
        self.num_sequences = max(0, (len(self.tokens) - 1) // self.seq_length)

    def __len__(self) -> int:
        return self.num_sequences

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if index < 0 or index >= self.num_sequences:
            raise IndexError(index)

        start = index * self.seq_length
        end = start + self.seq_length
        return {
            "input_ids": self.tokens[start:end].clone(),
            "labels": self.tokens[start + 1 : end + 1].clone(),
        }


def iterate_batches(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
