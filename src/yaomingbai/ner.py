"""Character-aligned BERT NER with a softmax or BIO-constrained CRF decoder.

Minimal training use::

    sample = encode_characters(text, tokenizer, max_length=256)
    sample['labels'] = character_label_ids[:sample['char_count']]
    batch = collate_character_batch([sample], tokenizer.pad_token_id)
    model = BertCharNER.from_encoder_pretrained(base_model, id2label, decoder='crf')
    output = model(**batch, return_predictions=False)
    output.loss.backward()
    model.save_pretrained(output_dir)  # Also save tokenizer separately there.

The encoder receives WordPiece tokens. The classifier receives exactly one
vector per ORIGINAL character (first subtoken), including whitespace or UNK.
Returned entity offsets can therefore index the original Python string.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from transformers import BertConfig, BertModel


def _label_names(id2label: Mapping[int | str, str] | Sequence[str]) -> list[str]:
    if isinstance(id2label, Mapping):
        labels = [id2label[i] if i in id2label else id2label[str(i)] for i in range(len(id2label))]
    else:
        labels = list(id2label)
    if not labels or len(set(labels)) != len(labels) or "O" not in labels:
        raise ValueError("id2label must contain unique BIO labels including O")
    for label in labels:
        if label != "O" and (len(label) < 3 or label[:2] not in {"B-", "I-"}):
            raise ValueError(f"Invalid BIO label: {label}")
        if label.startswith("I-") and "B-" + label[2:] not in labels:
            raise ValueError(f"{label} requires a corresponding B label")
    return labels


def encode_characters(text: str, tokenizer, max_length: int = 256) -> dict:
    """Encode the largest complete-character prefix fitting ``max_length``.

    Fast BERT tokenizer ``word_ids`` is used to preserve original character
    identity even when a character has several subtokens or normalizes to UNK.
    Characters removed by the tokenizer (e.g. whitespace/control characters)
    receive one UNK token. No original-character positions are silently lost.
    Metadata is plain Python; ``collate_character_batch`` selects tensor fields.
    """
    if not text:
        raise ValueError("Cannot encode an empty string")
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("Character alignment requires a fast BERT tokenizer")
    special_count = tokenizer.num_special_tokens_to_add(pair=False)
    if max_length <= special_count:
        raise ValueError("max_length must leave space for at least one character")
    if tokenizer.unk_token_id is None:
        raise ValueError("Tokenizer must define unk_token_id")
    tokenized = tokenizer(list(text), is_split_into_words=True, add_special_tokens=False)
    pieces: list[list[int]] = [[] for _ in text]
    for token_id, word_id in zip(tokenized["input_ids"], tokenized.word_ids()):
        if word_id is not None:
            pieces[word_id].append(token_id)
    content_ids: list[int] = []
    content_positions: list[int] = []
    for char_pieces in pieces:
        char_pieces = char_pieces or [tokenizer.unk_token_id]
        if len(content_ids) + len(char_pieces) > max_length - special_count:
            break
        content_positions.append(len(content_ids))
        content_ids.extend(char_pieces)
    if not content_positions:
        raise ValueError("The first character does not fit in max_length")
    input_ids = tokenizer.build_inputs_with_special_tokens(content_ids)
    # BertTokenizerFast does not consistently implement
    # get_special_tokens_mask(..., already_has_special_tokens=False).
    # Explicitly verify the BERT template before adding its one-token prefix.
    if input_ids != [tokenizer.cls_token_id] + content_ids + [tokenizer.sep_token_id]:
        raise ValueError("Only the single-sequence BERT [CLS] ... [SEP] template is supported")
    char_positions = [position + 1 for position in content_positions]
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "token_type_ids": tokenizer.create_token_type_ids_from_sequences(content_ids),
        "char_positions": char_positions,
        "char_mask": [True] * len(char_positions),
        "char_count": len(char_positions),
        "truncated": len(char_positions) != len(text),
    }


def collate_character_batch(samples: Sequence[dict], pad_token_id: int = 0) -> dict[str, Tensor]:
    """Right-pad encodings and optional labels; label padding is always -100."""
    if not samples:
        raise ValueError("Cannot collate an empty batch")
    max_tokens = max(len(sample["input_ids"]) for sample in samples)
    max_chars = max(len(sample["char_positions"]) for sample in samples)
    if max_chars == 0:
        raise ValueError("Each sample must contain at least one character")
    batch = {
        "input_ids": torch.full((len(samples), max_tokens), pad_token_id, dtype=torch.long),
        "attention_mask": torch.zeros((len(samples), max_tokens), dtype=torch.long),
        "token_type_ids": torch.zeros((len(samples), max_tokens), dtype=torch.long),
        "char_positions": torch.zeros((len(samples), max_chars), dtype=torch.long),
        "char_mask": torch.zeros((len(samples), max_chars), dtype=torch.bool),
    }
    has_labels = ["labels" in sample for sample in samples]
    if any(has_labels) and not all(has_labels):
        raise ValueError("All samples in a batch must either have labels or have none")
    if all(has_labels):
        batch["labels"] = torch.full((len(samples), max_chars), -100, dtype=torch.long)
    for i, sample in enumerate(samples):
        tokens, chars = len(sample["input_ids"]), len(sample["char_positions"])
        if chars < 1:
            raise ValueError("Each sample must contain at least one character")
        batch["input_ids"][i, :tokens] = torch.tensor(sample["input_ids"])
        batch["attention_mask"][i, :tokens] = torch.tensor(sample["attention_mask"])
        if "token_type_ids" in sample:
            batch["token_type_ids"][i, :tokens] = torch.tensor(sample["token_type_ids"])
        batch["char_positions"][i, :chars] = torch.tensor(sample["char_positions"])
        batch["char_mask"][i, :chars] = True
        if all(has_labels):
            if len(sample["labels"]) != chars:
                raise ValueError("Labels must match encoded character count exactly")
            batch["labels"][i, :chars] = torch.tensor(sample["labels"])
    return batch


class BIOConstrainedCRF(nn.Module):
    """First-order linear-chain CRF with hard BIO transition constraints.

    ``transitions[previous, next]``. Masked positions must form a right-padded
    prefix. Float32 dynamic programming is used under mixed precision. Illegal
    gold sequences are rejected instead of receiving an arbitrary penalty.
    """

    def __init__(self, id2label: Mapping[int | str, str] | Sequence[str]):
        super().__init__()
        self.labels = _label_names(id2label)
        self.num_tags = len(self.labels)
        self.start_transitions = nn.Parameter(torch.zeros(self.num_tags))
        self.end_transitions = nn.Parameter(torch.zeros(self.num_tags))
        self.transitions = nn.Parameter(torch.zeros(self.num_tags, self.num_tags))
        allowed_start = torch.tensor([not name.startswith("I-") for name in self.labels])
        allowed = torch.ones(self.num_tags, self.num_tags, dtype=torch.bool)
        for previous, previous_label in enumerate(self.labels):
            for following, following_label in enumerate(self.labels):
                if following_label.startswith("I-"):
                    entity_type = following_label[2:]
                    allowed[previous, following] = previous_label in {"B-" + entity_type, "I-" + entity_type}
        self.register_buffer("allowed_start", allowed_start)
        self.register_buffer("allowed_transitions", allowed)

    def _validate(self, emissions: Tensor, mask: Tensor, tags: Tensor | None = None) -> Tensor:
        if emissions.ndim != 3 or emissions.shape[-1] != self.num_tags:
            raise ValueError("emissions must have shape [batch, characters, num_tags]")
        if mask.shape != emissions.shape[:2] or mask.dtype != torch.bool:
            raise ValueError("mask must be boolean with shape [batch, characters]")
        if emissions.shape[0] == 0 or emissions.shape[1] == 0 or not mask[:, 0].all():
            raise ValueError("Every CRF sequence must contain at least one character")
        if ((~mask[:, :-1]) & mask[:, 1:]).any():
            raise ValueError("CRF mask must be a right-padded prefix")
        if tags is not None:
            if tags.shape != mask.shape or tags.dtype != torch.long:
                raise ValueError("tags must be long with shape [batch, characters]")
            active = tags[mask]
            if ((active < 0) | (active >= self.num_tags)).any():
                raise ValueError("Active labels are outside the label vocabulary")
            safe_tags = tags.masked_fill(~mask, 0)
            if not self.allowed_start[safe_tags[:, 0]].all():
                raise ValueError("Illegal BIO gold sequence: I tag at sequence start")
            legal_steps = self.allowed_transitions[safe_tags[:, :-1], safe_tags[:, 1:]]
            if ((~legal_steps) & mask[:, 1:]).any():
                raise ValueError("Illegal BIO gold transition")
        # Ignored padding is semantically absent. Mask it BEFORE dynamic
        # programming, otherwise a NaN at an ignored padded timestep can still
        # contaminate backward through torch.where (zero times NaN is NaN).
        if not torch.isfinite(emissions[mask]).all():
            raise FloatingPointError("Active CRF emissions must be finite")
        return emissions.float().masked_fill(~mask.unsqueeze(-1), 0.0)

    def _constrained_parameters(self) -> tuple[Tensor, Tensor, Tensor]:
        start = self.start_transitions.float().masked_fill(~self.allowed_start, -torch.inf)
        transition = self.transitions.float().masked_fill(~self.allowed_transitions, -torch.inf)
        return start, transition, self.end_transitions.float()

    def log_partition(self, emissions: Tensor, mask: Tensor) -> Tensor:
        emissions = self._validate(emissions, mask)
        start, transition, end = self._constrained_parameters()
        alpha = start + emissions[:, 0]
        for step in range(1, emissions.shape[1]):
            scores = alpha.unsqueeze(2) + transition.unsqueeze(0) + emissions[:, step].unsqueeze(1)
            next_alpha = torch.logsumexp(scores, dim=1)
            alpha = torch.where(mask[:, step].unsqueeze(1), next_alpha, alpha)
        return torch.logsumexp(alpha + end, dim=1)

    def gold_score(self, emissions: Tensor, tags: Tensor, mask: Tensor) -> Tensor:
        emissions = self._validate(emissions, mask, tags)
        start, transition, end = self._constrained_parameters()
        safe_tags = tags.masked_fill(~mask, 0)
        selected = emissions.gather(2, safe_tags.unsqueeze(-1)).squeeze(-1)
        score = start[safe_tags[:, 0]] + selected[:, 0]
        for step in range(1, emissions.shape[1]):
            step_score = transition[safe_tags[:, step - 1], safe_tags[:, step]] + selected[:, step]
            score = score + torch.where(mask[:, step], step_score, 0.0)
        final_tags = safe_tags.gather(1, (mask.long().sum(1) - 1).unsqueeze(1)).squeeze(1)
        return score + end[final_tags]

    def forward(self, emissions: Tensor, tags: Tensor, mask: Tensor, reduction: str = "mean") -> Tensor:
        """Negative log likelihood; reduction is mean, sum, token_mean or none."""
        nll = self.log_partition(emissions, mask) - self.gold_score(emissions, tags, mask)
        if reduction == "none":
            return nll
        if reduction == "sum":
            return nll.sum()
        if reduction == "token_mean":
            return nll.sum() / mask.sum()
        if reduction == "mean":
            return nll.mean()
        raise ValueError(f"Unknown reduction: {reduction}")

    @torch.no_grad()
    def decode(self, emissions: Tensor, mask: Tensor) -> list[list[int]]:
        emissions = self._validate(emissions, mask)
        start, transition, end = self._constrained_parameters()
        score = start + emissions[:, 0]
        history = []
        for step in range(1, emissions.shape[1]):
            next_score, previous_tag = (score.unsqueeze(2) + transition.unsqueeze(0)).max(dim=1)
            next_score = next_score + emissions[:, step]
            score = torch.where(mask[:, step].unsqueeze(1), next_score, score)
            history.append(previous_tag)
        best_final_tags = (score + end).argmax(dim=1).tolist()
        lengths = mask.long().sum(1).tolist()
        # Transfer the entire backpointer table once, rather than synchronizing
        # the GPU once per token or per scalar during Python backtracking.
        history_cpu = torch.stack(history).cpu().tolist() if history else []
        paths = []
        for batch_index, (last_tag, length) in enumerate(zip(best_final_tags, lengths)):
            path = [last_tag]
            for previous in reversed(history_cpu[: length - 1]):
                path.append(previous[batch_index][path[-1]])
            paths.append(list(reversed(path)))
        return paths


@dataclass
class NEROutput:
    loss: Tensor | None
    emissions: Tensor
    predictions: list[list[int]] | None


class BertCharNER(nn.Module):
    """BERT + character-first-subtoken pooling + softmax/CRF classifier."""

    def __init__(
        self,
        encoder: BertModel | BertConfig,
        id2label: Mapping[int | str, str] | Sequence[str],
        decoder: str = "crf",
        dropout: float = 0.1,
    ):
        super().__init__()
        if decoder not in {"softmax", "crf"}:
            raise ValueError("decoder must be softmax or crf")
        self.encoder = BertModel(encoder, add_pooling_layer=False) if isinstance(encoder, BertConfig) else encoder
        self.labels = _label_names(id2label)
        self.id2label = dict(enumerate(self.labels))
        self.label2id = {label: index for index, label in self.id2label.items()}
        self.decoder_type = decoder
        self.dropout_probability = dropout
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.encoder.config.hidden_size, len(self.labels))
        self.crf = BIOConstrainedCRF(self.labels) if decoder == "crf" else None
        nn.init.normal_(self.classifier.weight, mean=0.0, std=self.encoder.config.initializer_range)
        nn.init.zeros_(self.classifier.bias)

    @classmethod
    def from_encoder_pretrained(cls, model_path: str | Path, id2label, decoder: str = "crf", dropout: float = 0.1, **kwargs):
        """Initialize from local/cached HF BERT weights; kwargs go to BertModel."""
        encoder = BertModel.from_pretrained(str(model_path), add_pooling_layer=False, **kwargs)
        return cls(encoder, id2label, decoder=decoder, dropout=dropout)

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        char_positions: Tensor,
        char_mask: Tensor,
        labels: Tensor | None = None,
        token_type_ids: Tensor | None = None,
        return_predictions: bool = True,
    ) -> NEROutput:
        if char_positions.ndim != 2 or char_mask.shape != char_positions.shape or char_mask.dtype != torch.bool:
            raise ValueError("char_positions and boolean char_mask must have shape [batch, characters]")
        if char_mask.shape[1] == 0 or not char_mask[:, 0].all() or ((~char_mask[:, :-1]) & char_mask[:, 1:]).any():
            raise ValueError("char_mask must contain nonempty right-padded prefixes")
        if ((char_positions[char_mask] < 0) | (char_positions[char_mask] >= input_ids.shape[1])).any():
            raise ValueError("Character position lies outside encoder input")
        if not attention_mask.gather(1, char_positions.masked_fill(~char_mask, 0))[char_mask].bool().all():
            raise ValueError("A character position points into encoder padding")
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).last_hidden_state
        positions = char_positions.masked_fill(~char_mask, 0).unsqueeze(-1).expand(-1, -1, hidden.shape[-1])
        char_hidden = hidden.gather(1, positions)
        emissions = self.classifier(self.dropout(char_hidden))
        loss = None
        if labels is not None:
            if labels.shape != char_mask.shape or (labels[char_mask] == -100).any():
                raise ValueError("Every active character must have a supervised label")
            if self.crf is not None:
                loss = self.crf(emissions.float(), labels, char_mask, reduction="mean")
            else:
                targets = labels.masked_fill(~char_mask, -100)
                loss = F.cross_entropy(emissions.float().reshape(-1, len(self.labels)), targets.reshape(-1), ignore_index=-100)
        predictions = None
        if return_predictions:
            if self.crf is not None:
                predictions = self.crf.decode(emissions.float(), char_mask)
            else:
                predictions = [row[valid].tolist() for row, valid in zip(emissions.argmax(-1), char_mask)]
        return NEROutput(loss=loss, emissions=emissions, predictions=predictions)

    def save_pretrained(self, directory: str | Path) -> None:
        """Save full encoder/classifier/CRF weights and architecture configuration.

        Resume model fine-tuning with ``from_pretrained``. Optimizer/scheduler/RNG
        state are training-loop concerns and should be checkpointed separately.
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        configuration = {
            "format_version": 1,
            "architecture": "BertCharNER",
            "encoder_config": self.encoder.config.to_dict(),
            "id2label": self.labels,
            "decoder": self.decoder_type,
            "dropout": self.dropout_probability,
            "offset_convention": "python_unicode_character_half_open",
        }
        config_temp = directory / "ner_config.json.tmp"
        config_temp.write_text(json.dumps(configuration, ensure_ascii=False, indent=2), encoding="utf-8")
        config_temp.replace(directory / "ner_config.json")
        weights_temp = directory / "model.pt.tmp"
        torch.save(self.state_dict(), weights_temp)
        weights_temp.replace(directory / "model.pt")

    @classmethod
    def from_pretrained(cls, directory: str | Path, map_location: str | torch.device = "cpu"):
        """Load only local saved weights; no hub requests or remote code."""
        directory = Path(directory)
        configuration = json.loads((directory / "ner_config.json").read_text(encoding="utf-8"))
        if configuration.get("format_version") != 1:
            raise ValueError("Unsupported NER checkpoint format")
        model = cls(
            BertConfig.from_dict(configuration["encoder_config"]),
            configuration["id2label"],
            decoder=configuration["decoder"],
            dropout=configuration["dropout"],
        )
        state = torch.load(directory / "model.pt", map_location=map_location, weights_only=True)
        model.load_state_dict(state, strict=True)
        return model.to(map_location)
