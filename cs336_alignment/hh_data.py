from __future__ import annotations

import argparse
import gzip
import json
import random
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HH_DIR = PROJECT_ROOT / "data" / "hh"
DEFAULT_HH_FILES = (
    DEFAULT_HH_DIR / "harmless-base.jsonl.gz",
    DEFAULT_HH_DIR / "helpful-base.jsonl.gz",
    DEFAULT_HH_DIR / "helpful-online.jsonl.gz",
    DEFAULT_HH_DIR / "helpful-rejection-sampled.jsonl.gz",
)

HUMAN_TAG_RE = re.compile(r"(?:^|\n\n)Human:")
ASSISTANT_TAG_RE = re.compile(r"(?:^|\n\n)Assistant:")
SINGLE_TURN_RE = re.compile(
    r"^\s*Human:\s*(?P<instruction>.*?)\n\nAssistant:\s*(?P<response>.*)\s*$",
    flags=re.DOTALL,
)


@dataclass(frozen=True)
class HHPreferenceExample:
    instruction: str
    chosen: str
    rejected: str
    source_file: str
    source_name: str
    row_index: int

    def to_dict(self) -> dict[str, str | int]:
        return asdict(self)


def open_text(path: str | Path):
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def _source_name(path: str | Path) -> str:
    name = Path(path).name
    if name.endswith(".jsonl.gz"):
        return name[: -len(".jsonl.gz")]
    if name.endswith(".jsonl"):
        return name[: -len(".jsonl")]
    return Path(path).stem


def parse_single_turn_hh_conversation(conversation: str) -> tuple[str, str] | None:
    if len(HUMAN_TAG_RE.findall(conversation)) != 1:
        return None
    if len(ASSISTANT_TAG_RE.findall(conversation)) != 1:
        return None

    match = SINGLE_TURN_RE.match(conversation.strip())
    if match is None:
        return None

    instruction = match.group("instruction").strip()
    response = match.group("response").strip()
    if not instruction or not response:
        return None
    return instruction, response


def iter_hh_file(path: str | Path) -> Iterator[HHPreferenceExample]:
    path = Path(path)
    source_name = _source_name(path)
    with open_text(path) as f:
        for row_index, line in enumerate(f):
            if not line.strip():
                continue
            row = json.loads(line)
            chosen = parse_single_turn_hh_conversation(row["chosen"])
            rejected = parse_single_turn_hh_conversation(row["rejected"])
            if chosen is None or rejected is None:
                continue

            chosen_instruction, chosen_response = chosen
            rejected_instruction, rejected_response = rejected
            if chosen_instruction != rejected_instruction:
                continue

            yield HHPreferenceExample(
                instruction=chosen_instruction,
                chosen=chosen_response,
                rejected=rejected_response,
                source_file=str(path),
                source_name=source_name,
                row_index=row_index,
            )


def load_hh_preference_dataset(
    paths: tuple[Path, ...] | list[Path] = DEFAULT_HH_FILES,
    shuffle: bool = False,
    seed: int = 0,
    limit: int | None = None,
) -> list[dict[str, str | int]]:
    examples: list[HHPreferenceExample] = []
    for path in paths:
        for example in iter_hh_file(path):
            examples.append(example)
            if limit is not None and len(examples) >= limit:
                break
        if limit is not None and len(examples) >= limit:
            break

    if shuffle:
        random.Random(seed).shuffle(examples)
    return [example.to_dict() for example in examples]


def split_hh_preference_dataset(
    examples: list[dict[str, str | int]],
    validation_size: int,
) -> tuple[list[dict[str, str | int]], list[dict[str, str | int]]]:
    if validation_size < 0:
        raise ValueError("validation_size must be non-negative.")
    validation_size = min(validation_size, len(examples))
    validation_examples = examples[:validation_size]
    train_examples = examples[validation_size:]
    return train_examples, validation_examples


def sample_hh_examples(
    examples: list[dict[str, str | int]],
    source_contains: str,
    sample_size: int,
    seed: int,
) -> list[dict[str, str | int]]:
    candidates = [
        example for example in examples if source_contains in str(example["source_name"])
    ]
    if len(candidates) <= sample_size:
        return candidates
    return random.Random(seed).sample(candidates, sample_size)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect the processed single-turn Anthropic HH preference data.")
    parser.add_argument("--hh-dir", type=Path, default=DEFAULT_HH_DIR)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sample-size", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-path", type=Path, default=PROJECT_ROOT / "results" / "hh_samples.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = tuple(sorted(args.hh_dir.glob("*.jsonl.gz")))
    examples = load_hh_preference_dataset(paths=paths, shuffle=True, seed=args.seed, limit=args.limit)
    report = {
        "num_examples": len(examples),
        "source_counts": {
            source_name: sum(example["source_name"] == source_name for example in examples)
            for source_name in sorted({str(example["source_name"]) for example in examples})
        },
        "helpful_samples": sample_hh_examples(examples, "helpful", args.sample_size, args.seed),
        "harmless_samples": sample_hh_examples(examples, "harmless", args.sample_size, args.seed),
    }
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
