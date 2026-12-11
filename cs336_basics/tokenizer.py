import regex as re
from collections.abc import Iterable


class BPETokenizer:
    def __init__(
        self, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], special_tokens: list[str] | None = None
    ):
        self.vocab = vocab
        self.id_to_byte = vocab
        self.byte_to_id = {v: k for k, v in vocab.items()}

        self.merges = {pair: i for i, pair in enumerate(merges)}
        self.special_tokens = special_tokens or []
        self._pretoken_cache: dict[str, tuple[int, ...]] = {}
        self._pretoken_cache_limit = 200_000

        if self.special_tokens:
            sorted_special = sorted(self.special_tokens, key=len, reverse=True)
            special_pattern = "|".join(re.escape(t) for t in sorted_special)
            self.special_regex = re.compile(special_pattern)
        else:
            self.special_regex = None

        self.gpt2_pat = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

    def encode(self, text: str) -> list[int]:
        if not text:
            return []

        if not self.special_regex:
            return self._encode_text_segment(text)

        tokens = []
        last_pos = 0
        for match in self.special_regex.finditer(text):
            pre_text = text[last_pos : match.start()]
            if pre_text:
                tokens.extend(self._encode_text_segment(pre_text))

            special_tok = match.group()
            tokens.append(self.byte_to_id[special_tok.encode("utf-8")])

            last_pos = match.end()

        remaining_text = text[last_pos:]
        if remaining_text:
            tokens.extend(self._encode_text_segment(remaining_text))
        return tokens

    def _encode_text_segment(self, text: str) -> list[int]:
        ids = []
        pre_tokens = self.gpt2_pat.findall(text)

        for p_tok in pre_tokens:
            cached = self._pretoken_cache.get(p_tok)
            if cached is not None:
                ids.extend(cached)
                continue

            byte_parts = [bytes([b]) for b in p_tok.encode("utf-8")]

            while len(byte_parts) >= 2:
                best_pair = None
                min_rank = float("inf")
                for i in range(len(byte_parts) - 1):
                    pair = (byte_parts[i], byte_parts[i + 1])
                    if pair in self.merges:
                        rank = self.merges[pair]
                        if rank < min_rank:
                            min_rank = rank
                            best_pair = pair
                if best_pair is None:
                    break

                new_byte_parts = []
                i = 0
                while i < len(byte_parts):
                    if i < len(byte_parts) - 1 and (byte_parts[i], byte_parts[i + 1]) == best_pair:
                        new_byte_parts.append(best_pair[0] + best_pair[1])
                        i += 2
                    else:
                        new_byte_parts.append(byte_parts[i])
                        i += 1
                byte_parts = new_byte_parts

            for part in byte_parts:
                ids.append(self.byte_to_id[part])

            if len(self._pretoken_cache) < self._pretoken_cache_limit:
                self._pretoken_cache[p_tok] = tuple(self.byte_to_id[part] for part in byte_parts)

        return ids

    def decode(self, ids: list[int]) -> str:
        byte_segments = [self.id_to_byte[i] for i in ids]
        full_bytes = b"".join(byte_segments)
        return full_bytes.decode("utf-8", errors="replace")

    def encode_iterable(self, iterable: Iterable[str]) -> Iterable[int]:
        for chunk in iterable:
            yield from self.encode(chunk)
