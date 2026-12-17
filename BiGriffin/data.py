from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch
from torch.utils.data import Dataset


LABEL_TO_ID = {"negative": 0, "neutral": 1, "positive": 2, "conflict": 1}
ID_TO_LABEL = {0: "negative", 1: "neutral", 2: "positive"}
TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


@dataclass(frozen=True)
class ABSAExample:
    sentence: str
    aspect: str
    label: int
    aspect_start: int | None = None
    aspect_end: int | None = None
    tokens: list[str] | None = None
    guid: str | None = None


def _coerce_label(label: Any) -> int:
    if isinstance(label, bool):
        raise ValueError("boolean labels are not supported")
    if isinstance(label, int):
        if label in {0, 1, 2}:
            return int(label)
        if label == -1:
            return 0
        raise ValueError(f"unsupported numeric label: {label}")
    text = str(label).strip().lower()
    if text in LABEL_TO_ID:
        return LABEL_TO_ID[text]
    if text in {"0", "1", "2"}:
        return int(text)
    if text == "-1":
        return 0
    raise ValueError(f"unsupported label: {label}")


def _as_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    return int(value)


def _join_term(term: Any) -> str:
    if isinstance(term, list):
        return " ".join(str(x) for x in term)
    return str(term)


def _read_records(path: Path) -> Iterable[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix in {".seg", ".raw", ".txt"}:
        seg_label_map = {
            "-1": "negative",
            "negative": "negative",
            "0": "neutral",
            "neutral": "neutral",
            "1": "positive",
            "positive": "positive",
        }
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        for i in range(0, len(lines) - 2, 3):
            template = lines[i].strip()
            aspect = lines[i + 1].strip()
            raw_pol = lines[i + 2].strip().lower()
            polarity = seg_label_map.get(raw_pol, raw_pol)
            if "$T$" in template:
                left, _, right = template.partition("$T$")
                left = left.strip()
                right = right.strip()
                parts = [p for p in (left, aspect, right) if p]
                sentence = " ".join(parts)
                aspect_start = len(left) + (1 if left else 0)
                aspect_end = aspect_start + len(aspect)
            else:
                sentence = template
                aspect_start = None
                aspect_end = None
            yield {
                "sentence": sentence,
                "aspect": aspect,
                "polarity": polarity,
                "aspect_start": aspect_start,
                "aspect_end": aspect_end,
            }
        return

    if suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as f:
            yield from csv.DictReader(f)
        return

    if suffix in {".jsonl", ".ndjson"}:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)
        return

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        for key in ("data", "examples", "items"):
            if key in data:
                data = data[key]
                break
    if not isinstance(data, list):
        raise ValueError(f"expected a JSON list or JSONL file: {path}")
    yield from data


def _expand_record(record: dict[str, Any], guid_prefix: str) -> list[ABSAExample]:
    tokens = record.get("token") or record.get("tokens")
    sentence = record.get("sentence") or record.get("text")
    if sentence is None and tokens is not None:
        sentence = " ".join(str(tok) for tok in tokens)
    if sentence is None:
        raise ValueError("record is missing sentence/text/token fields")

    if "aspects" in record:
        examples = []
        for idx, aspect in enumerate(record["aspects"]):
            term = _join_term(aspect.get("term") or aspect.get("aspect"))
            label = aspect.get("polarity", aspect.get("sentiment", aspect.get("label")))
            examples.append(
                ABSAExample(
                    sentence=str(sentence),
                    aspect=term,
                    label=_coerce_label(label),
                    aspect_start=_as_int(aspect.get("from", aspect.get("aspect_start"))),
                    aspect_end=_as_int(aspect.get("to", aspect.get("aspect_end"))),
                    tokens=[str(tok) for tok in tokens] if tokens is not None else None,
                    guid=f"{guid_prefix}-{idx}",
                )
            )
        return examples

    aspect = record.get("aspect", record.get("term"))
    label = record.get("label", record.get("sentiment", record.get("polarity")))
    if aspect is None or label is None:
        raise ValueError("record is missing aspect/term or label/sentiment/polarity")
    return [
        ABSAExample(
            sentence=str(sentence),
            aspect=_join_term(aspect),
            label=_coerce_label(label),
            aspect_start=_as_int(record.get("aspect_start", record.get("from"))),
            aspect_end=_as_int(record.get("aspect_end", record.get("to"))),
            tokens=[str(tok) for tok in tokens] if tokens is not None else None,
            guid=guid_prefix,
        )
    ]


def load_absa_examples(path: str | Path, max_examples: int | None = None) -> list[ABSAExample]:
    path = Path(path)
    examples: list[ABSAExample] = []
    for rec_idx, record in enumerate(_read_records(path)):
        examples.extend(_expand_record(record, guid_prefix=f"{path.stem}-{rec_idx}"))
        if max_examples is not None and len(examples) >= max_examples:
            return examples[:max_examples]
    return examples


def split_train_dev(
    examples: list[ABSAExample],
    dev_ratio: float,
    seed: int,
    split_manifest: str | Path | None = None,
    candidates: int = 512,
) -> tuple[list[ABSAExample], list[ABSAExample], dict[str, Any]]:
    """Sentence-grouped, near-stratified train/dev split (or load fixed manifest)."""
    if split_manifest is not None and Path(split_manifest).exists():
        manifest = json.loads(Path(split_manifest).read_text(encoding="utf-8"))
        if int(manifest["dataset_size"]) == len(examples):
            train = [examples[i] for i in manifest["train_indices"]]
            dev = [examples[i] for i in manifest["dev_indices"]]
            return train, dev, manifest

    if not 0.0 < dev_ratio < 1.0:
        raise ValueError("dev_ratio must be in (0, 1)")

    groups: dict[str, list[int]] = {}
    for idx, ex in enumerate(examples):
        key = " ".join(ex.sentence.lower().split())
        groups.setdefault(key, []).append(idx)

    group_list = []
    for indices in groups.values():
        counts = [0, 0, 0]
        for idx in indices:
            counts[int(examples[idx].label)] += 1
        group_list.append((indices, counts))

    total_size = len(examples)
    target_size = max(1, int(round(total_size * dev_ratio)))
    total_counts = [sum(int(ex.label) == c for ex in examples) for c in range(3)]
    target_dist = [c / max(total_size, 1) for c in total_counts]

    rng = random.Random(seed)
    best_sel = None
    best_score = float("inf")
    order = list(range(len(group_list)))
    for _ in range(candidates):
        rng.shuffle(order)
        sel = []
        val_size = 0
        val_counts = [0, 0, 0]
        for g_idx in order:
            if val_size >= target_size:
                break
            indices, counts = group_list[g_idx]
            sel.append(g_idx)
            val_size += len(indices)
            for c in range(3):
                val_counts[c] += counts[c]
        train_counts = [total_counts[c] - val_counts[c] for c in range(3)]
        if val_size == 0 or any(v == 0 for v in val_counts) or any(t == 0 for t in train_counts):
            continue
        dist_err = sum(abs(val_counts[c] / val_size - target_dist[c]) for c in range(3))
        size_err = abs(val_size - target_size) / total_size
        score = dist_err + 8.0 * size_err
        if score < best_score:
            best_score = score
            best_sel = list(sel)

    if best_sel is None:
        raise RuntimeError("Could not build a grouped dev split containing all classes.")

    dev_indices = sorted(i for g_idx in best_sel for i in group_list[g_idx][0])
    dev_set = set(dev_indices)
    train_indices = [i for i in range(total_size) if i not in dev_set]
    metadata = {
        "strategy": "sentence_grouped_near_stratified_random_search",
        "split_seed": int(seed),
        "requested_val_ratio": float(dev_ratio),
        "actual_val_ratio": len(dev_indices) / total_size,
        "dataset_size": total_size,
        "train_indices": train_indices,
        "dev_indices": dev_indices,
    }
    if split_manifest is not None:
        Path(split_manifest).parent.mkdir(parents=True, exist_ok=True)
        Path(split_manifest).write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return [examples[i] for i in train_indices], [examples[i] for i in dev_indices], metadata


class ABSADataset(Dataset[ABSAExample]):
    def __init__(self, examples: list[ABSAExample]) -> None:
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> ABSAExample:
        return self.examples[index]


class WordEncoding(dict):
    def __init__(self, *args: Any, word_ids: list[int | None] | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._word_ids = word_ids or []

    def word_ids(self) -> list[int | None]:
        return self._word_ids


class SimpleWordTokenizer:
    pad_token = "<pad>"
    unk_token = "<unk>"
    pad_token_id = 0
    unk_token_id = 1
    all_special_ids = [pad_token_id]

    def __init__(self, vocab: dict[str, int], lower: bool = True) -> None:
        self.vocab = vocab
        self.lower = lower

    @classmethod
    def from_vocab(cls, vocab: dict[str, int] | list[str], lower: bool = True) -> "SimpleWordTokenizer":
        if isinstance(vocab, dict):
            return cls(vocab=dict(vocab), lower=lower)
        return cls(vocab={token: idx for idx, token in enumerate(vocab)}, lower=lower)

    def __len__(self) -> int:
        return len(self.vocab)

    def _normalize(self, token: str) -> str:
        return token.lower() if self.lower else token

    def _ids(self, tokens: list[str]) -> list[int]:
        return [self.vocab.get(self._normalize(token), self.unk_token_id) for token in tokens]

    def _tokenize_with_offsets(self, text: str) -> tuple[list[str], list[tuple[int, int]]]:
        tokens = []
        offsets = []
        for match in TOKEN_PATTERN.finditer(text):
            tokens.append(match.group(0))
            offsets.append((match.start(), match.end()))
        return tokens, offsets

    def __call__(
        self,
        text: str | list[str],
        is_split_into_words: bool = False,
        truncation: bool = True,
        max_length: int | None = None,
        return_offsets_mapping: bool = False,
        add_special_tokens: bool = True,
        **_: Any,
    ) -> WordEncoding:
        if is_split_into_words:
            tokens = [str(tok) for tok in text]
            offsets: list[tuple[int, int]] = []
        else:
            tokens, offsets = self._tokenize_with_offsets(str(text))

        if truncation and max_length is not None:
            tokens = tokens[:max_length]
            offsets = offsets[:max_length]

        encoding = WordEncoding(
            {
                "input_ids": self._ids(tokens),
                "attention_mask": [1] * len(tokens),
            },
            word_ids=list(range(len(tokens))),
        )
        if return_offsets_mapping:
            encoding["offset_mapping"] = offsets
        return encoding

    def pad(
        self,
        features: list[dict[str, Any]],
        padding: str | bool = "longest",
        max_length: int | None = None,
        return_tensors: str | None = None,
    ) -> dict[str, torch.Tensor]:
        if padding == "max_length" and max_length is not None:
            target_len = max_length
        else:
            target_len = max(len(feature["input_ids"]) for feature in features)

        input_ids = []
        attention_mask = []
        for feature in features:
            ids = list(feature["input_ids"])[:target_len]
            mask = list(feature.get("attention_mask", [1] * len(ids)))[:target_len]
            pad_len = target_len - len(ids)
            input_ids.append(ids + [self.pad_token_id] * pad_len)
            attention_mask.append(mask + [0] * pad_len)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }


def word_tokens_from_text(text: str) -> list[str]:
    return [match.group(0) for match in TOKEN_PATTERN.finditer(text)]


def build_word_vocab(examples: list[ABSAExample], min_freq: int = 1, lower: bool = True) -> list[str]:
    counter: Counter[str] = Counter()
    for example in examples:
        tokens = example.tokens if example.tokens is not None else word_tokens_from_text(example.sentence)
        aspect_tokens = word_tokens_from_text(example.aspect)
        for token in list(tokens) + aspect_tokens:
            token = token.lower() if lower else token
            counter[token] += 1
    return sorted(token for token, freq in counter.items() if freq >= min_freq)


class ABSADataCollator:
    def __init__(
        self,
        tokenizer: Any,
        max_length: int = 128,
        padding: str | bool = "longest",
    ) -> None:
        self.tokenizer = tokenizer
        self.max_length = int(max_length)
        self.padding = padding
        self.special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])

    def __call__(self, examples: list[ABSAExample]) -> dict[str, Any]:
        features: list[dict[str, Any]] = []
        aspect_masks: list[torch.Tensor] = []
        for example in examples:
            feature, aspect_mask = self._encode_example(example)
            features.append(feature)
            aspect_masks.append(aspect_mask)

        batch = self.tokenizer.pad(
            features,
            padding=self.padding,
            max_length=self.max_length if self.padding == "max_length" else None,
            return_tensors="pt",
        )
        max_len = batch["input_ids"].size(1)
        padded_masks = []
        for mask in aspect_masks:
            if mask.numel() < max_len:
                mask = torch.cat([mask, torch.zeros(max_len - mask.numel(), dtype=mask.dtype)], dim=0)
            padded_masks.append(mask[:max_len])
        batch["aspect_mask"] = torch.stack(padded_masks, dim=0).bool()
        batch["labels"] = torch.tensor([ex.label for ex in examples], dtype=torch.long)
        batch["metadata"] = [
            {
                "guid": ex.guid,
                "sentence": ex.sentence,
                "aspect": ex.aspect,
                "label": ex.label,
            }
            for ex in examples
        ]
        return batch

    def _encode_example(self, example: ABSAExample) -> tuple[dict[str, Any], torch.Tensor]:
        if example.tokens is not None:
            encode_kwargs: dict[str, Any] = {
                "is_split_into_words": True,
                "truncation": True,
                "max_length": self.max_length,
            }
            if not getattr(self.tokenizer, "is_fast", False):
                encode_kwargs["return_special_tokens_mask"] = True
            encoding = self.tokenizer(example.tokens, **encode_kwargs)
            positions = self._positions_from_word_span(
                encoding,
                example.aspect_start,
                example.aspect_end,
                example.tokens,
            )
        else:
            encode_kwargs = {
                "truncation": True,
                "max_length": self.max_length,
            }
            if getattr(self.tokenizer, "is_fast", False):
                encode_kwargs["return_offsets_mapping"] = True
            encoding = self.tokenizer(example.sentence, **encode_kwargs)
            offsets = encoding.pop("offset_mapping", None)
            positions = self._positions_from_char_span(example, offsets) if offsets is not None else []

        if not positions:
            positions = self._positions_by_subtoken_search(encoding["input_ids"], example.aspect)
        if not positions:
            positions = self._fallback_content_positions(encoding["input_ids"])

        aspect_mask = torch.zeros(len(encoding["input_ids"]), dtype=torch.bool)
        if positions:
            aspect_mask[torch.tensor(positions, dtype=torch.long)] = True
        return dict(encoding), aspect_mask

    def _positions_from_word_span(
        self,
        encoding: Any,
        start: int | None,
        end: int | None,
        tokens: Sequence[str] | None = None,
    ) -> list[int]:
        if start is None or end is None:
            return []
        if hasattr(encoding, "word_ids"):
            word_ids = encoding.word_ids()
        elif getattr(self.tokenizer, "is_fast", False):
            word_ids = encoding.word_ids()
        elif tokens is not None:
            word_ids = self._slow_word_ids(tokens, encoding)
        else:
            return []
        return [i for i, word_id in enumerate(word_ids) if word_id is not None and start <= word_id < end]

    def _slow_word_ids(self, tokens: Sequence[str], encoding: Any) -> list[int | None]:
        piece_ids: list[int] = []
        piece_word_ids: list[int] = []
        for word_idx, token in enumerate(tokens):
            ids = self.tokenizer.encode(str(token), add_special_tokens=False)
            if not ids:
                unk_id = getattr(self.tokenizer, "unk_token_id", None)
                ids = [unk_id] if unk_id is not None else []
            piece_ids.extend(ids)
            piece_word_ids.extend([word_idx] * len(ids))

        special_count = int(self.tokenizer.num_special_tokens_to_add(pair=False))
        content_limit = max(self.max_length - special_count, 0)
        piece_ids = piece_ids[:content_limit]
        piece_word_ids = piece_word_ids[:content_limit]

        rebuilt_ids = self.tokenizer.build_inputs_with_special_tokens(piece_ids)
        encoded_ids = list(encoding["input_ids"])
        if rebuilt_ids == encoded_ids:
            special_mask = self.tokenizer.get_special_tokens_mask(piece_ids, already_has_special_tokens=False)
        else:
            special_mask = list(encoding.get("special_tokens_mask", []))
            if not special_mask:
                special_mask = [int(token_id in self.special_ids) for token_id in encoded_ids]

        word_ids: list[int | None] = []
        cursor = 0
        for token_id, is_special in zip(encoded_ids, special_mask):
            if is_special or token_id in self.special_ids:
                word_ids.append(None)
                continue
            word_ids.append(piece_word_ids[cursor] if cursor < len(piece_word_ids) else None)
            cursor += 1
        return word_ids

    def _positions_from_char_span(self, example: ABSAExample, offsets: list[tuple[int, int]]) -> list[int]:
        start = example.aspect_start
        end = example.aspect_end
        if start is None or end is None:
            lowered = example.sentence.lower()
            idx = lowered.find(example.aspect.lower())
            if idx < 0:
                return []
            start, end = idx, idx + len(example.aspect)
        positions = []
        for i, (tok_start, tok_end) in enumerate(offsets):
            if tok_start == tok_end:
                continue
            if tok_start < end and tok_end > start:
                positions.append(i)
        return positions

    def _positions_by_subtoken_search(self, input_ids: list[int], aspect: str) -> list[int]:
        candidates = [
            self.tokenizer(aspect, add_special_tokens=False)["input_ids"],
            self.tokenizer(" " + aspect, add_special_tokens=False)["input_ids"],
        ]
        for needle in candidates:
            if not needle:
                continue
            for start in range(0, len(input_ids) - len(needle) + 1):
                if input_ids[start : start + len(needle)] == needle:
                    return list(range(start, start + len(needle)))
        return []

    def _fallback_content_positions(self, input_ids: list[int]) -> list[int]:
        positions = [i for i, token_id in enumerate(input_ids) if token_id not in self.special_ids]
        return positions[:1] if positions else [0]
