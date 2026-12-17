from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from .data import ABSAExample, build_word_vocab
from .griffin_encoder import BiGriffinEncoder
from .internal_ablations import INTERNAL_ABLATIONS, GriffinInternalAblationEncoder
from .modern_encoders import MambaABSCEncoder, RetNetABSCEncoder, RWKV8ABSCEncoder


PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_MODEL_ALIASES = {
    "bert": "bert_base_uncased",
    "bert-base-uncased": "bert_base_uncased",
}


def _torch_load(path: str | Path, map_location: str = "cpu") -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def resolve_pretrained_model_path(pretrained_model: str | Path) -> str:
    name = str(pretrained_model)
    direct = Path(name)
    if (direct / "config.json").exists():
        return str(direct)

    local = PROJECT_ROOT / name
    if (local / "config.json").exists():
        return str(local)

    alias = LOCAL_MODEL_ALIASES.get(name)
    if alias:
        alias_path = PROJECT_ROOT / alias
        if (alias_path / "config.json").exists():
            return str(alias_path)

    return name


def is_local_pretrained_model(pretrained_model: str | Path) -> bool:
    resolved = Path(resolve_pretrained_model_path(pretrained_model))
    return (resolved / "config.json").exists()


def build_tokenizer(pretrained_model: str | Path) -> Any:
    from transformers import AutoTokenizer

    model_name = resolve_pretrained_model_path(pretrained_model)
    kwargs: dict[str, Any] = {"use_fast": True}
    if is_local_pretrained_model(model_name):
        kwargs["local_files_only"] = True
    return AutoTokenizer.from_pretrained(model_name, **kwargs)


def build_bert_backbone(pretrained_model: str | Path) -> nn.Module:
    from transformers import AutoModel

    model_name = resolve_pretrained_model_path(pretrained_model)
    kwargs: dict[str, Any] = {}
    if is_local_pretrained_model(model_name):
        kwargs["local_files_only"] = True
    return AutoModel.from_pretrained(model_name, **kwargs)


def glove_cache_path(dataset: str, glove_path: str | Path, cache_dir: str | Path = "cache") -> Path:
    tag = Path(glove_path).stem
    if tag.startswith("glove."):
        tag = "glove_" + tag[len("glove.") :]
    tag = tag.replace(".", "_")
    return Path(cache_dir) / f"{dataset}_{tag}.pt"


def _ordered_vocab_from_tokens(tokens: list[str], lower: bool = True) -> list[str]:
    vocab = ["<pad>", "<unk>"]
    seen = set(vocab)
    for token in tokens:
        token = token.lower() if lower else token
        if token not in seen:
            vocab.append(token)
            seen.add(token)
    return vocab


def build_or_load_glove_cache(
    train_examples: list[ABSAExample],
    eval_examples: list[ABSAExample],
    test_examples: list[ABSAExample],
    dataset: str,
    glove_path: str | Path,
    embedding_dim: int,
    cache_dir: str | Path,
    rebuild: bool = False,
    lower: bool = True,
) -> dict[str, Any]:
    cache_path = glove_cache_path(dataset=dataset, glove_path=glove_path, cache_dir=cache_dir)
    if cache_path.exists() and not rebuild:
        cached = _torch_load(cache_path, map_location="cpu")
        cached["embedding_matrix"] = cached["embedding_matrix"].float()
        cached["cache_status"] = "loaded"
        cached["cache_path"] = str(cache_path)
        return cached

    vocab_tokens = build_word_vocab(train_examples + eval_examples + test_examples, lower=lower)
    ordered_vocab = _ordered_vocab_from_tokens(vocab_tokens, lower=lower)
    token_to_id = {token: idx for idx, token in enumerate(ordered_vocab)}
    matrix = torch.empty(len(ordered_vocab), int(embedding_dim)).normal_(mean=0.0, std=0.05)
    matrix[0].zero_()

    needed = {token: idx for token, idx in token_to_id.items() if idx > 1}
    found = 0
    glove_path = Path(glove_path)
    if not glove_path.exists():
        raise FileNotFoundError(
            f"GloVe file not found: {glove_path}. Pass --glove_path or use an existing --glove_cache_dir."
        )

    with glove_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip().split(" ")
            if len(parts) < embedding_dim + 1:
                continue
            token = " ".join(parts[:-embedding_dim])
            token = token.lower() if lower else token
            idx = needed.get(token)
            if idx is None:
                continue
            try:
                vector = torch.tensor([float(x) for x in parts[-embedding_dim:]], dtype=torch.float32)
            except ValueError:
                continue
            matrix[idx] = vector
            found += 1
            if found == len(needed):
                break

    dataset_vocab_size = max(len(ordered_vocab) - 2, 0)
    oov_rate = 0.0 if dataset_vocab_size == 0 else 1.0 - (found / dataset_vocab_size)
    cache = {
        "vocab": ordered_vocab,
        "token_to_id": token_to_id,
        "embedding_dim": int(embedding_dim),
        "embedding_matrix": matrix,
        "raw_glove_path": str(glove_path),
        "dataset_vocab_size": dataset_vocab_size,
        "matched_tokens": found,
        "oov_rate": float(oov_rate),
        "cache_status": "built",
        "cache_path": str(cache_path),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, cache_path)
    return cache


class GloveBackbone(nn.Module):
    def __init__(
        self,
        embedding_matrix: torch.Tensor,
        dropout: float = 0.1,
        freeze_embeddings: bool = True,
    ) -> None:
        super().__init__()
        hidden_size = int(embedding_matrix.size(1))
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.embeddings = nn.Embedding.from_pretrained(
            embedding_matrix.float(),
            freeze=freeze_embeddings,
            padding_idx=0,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
        return_dict: bool = True,
    ) -> SimpleNamespace:
        hidden = self.dropout(self.embeddings(input_ids))
        if attention_mask is not None:
            hidden = hidden * attention_mask.to(hidden.dtype).unsqueeze(-1)
        return SimpleNamespace(last_hidden_state=hidden)


class IdentityEncoder(nn.Module):
    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        if attention_mask is None:
            return hidden_states
        return hidden_states * attention_mask.to(hidden_states.dtype).unsqueeze(-1)


class CNNEncoder(nn.Module):
    def __init__(self, hidden_size: int, kernel_size: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd for same-length CNN encoding")
        self.conv = nn.Conv1d(hidden_size, hidden_size, kernel_size=kernel_size, padding=kernel_size // 2)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = hidden_states.transpose(1, 2)
        x = self.conv(x).transpose(1, 2)
        x = F.gelu(x)
        x = self.norm(hidden_states + self.dropout(x))
        if attention_mask is not None:
            x = x * attention_mask.to(x.dtype).unsqueeze(-1)
        return x


class RNNEncoder(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        cell: str,
        num_layers: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if cell not in {"lstm", "gru"}:
            raise ValueError("cell must be lstm or gru")
        rnn_hidden = max(1, hidden_size // 2)
        rnn_cls = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            input_size=hidden_size,
            hidden_size=rnn_hidden,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        out_size = rnn_hidden * 2
        self.out_proj = nn.Identity() if out_size == hidden_size else nn.Linear(out_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        if attention_mask is None:
            encoded, _ = self.rnn(hidden_states)
            encoded = self.out_proj(encoded)
        else:
            lengths = attention_mask.long().sum(dim=1).clamp_min(1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(
                hidden_states,
                lengths,
                batch_first=True,
                enforce_sorted=False,
            )
            packed_out, _ = self.rnn(packed)
            encoded, _ = nn.utils.rnn.pad_packed_sequence(
                packed_out,
                batch_first=True,
                total_length=hidden_states.size(1),
            )
            encoded = self.out_proj(encoded)
        x = self.norm(hidden_states + self.dropout(encoded))
        if attention_mask is not None:
            x = x * attention_mask.to(x.dtype).unsqueeze(-1)
        return x


def choose_num_heads(hidden_size: int, requested_heads: int) -> int:
    requested_heads = max(1, int(requested_heads))
    for heads in range(min(requested_heads, hidden_size), 0, -1):
        if hidden_size % heads == 0 and (hidden_size // heads) % 2 == 0:
            return heads
    for heads in range(min(requested_heads, hidden_size), 0, -1):
        if hidden_size % heads == 0:
            return heads
    return 1


def _local_disallow_mask(seq_len: int, window_size: int, device: torch.device) -> torch.Tensor:
    idx = torch.arange(seq_len, device=device)
    return torch.abs(idx.unsqueeze(0) - idx.unsqueeze(1)) > int(window_size)


class LocalAttentionLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 8,
        window_size: int = 5,
        dropout: float = 0.1,
        feed_forward: bool = False,
        ffn_multiplier: int = 4,
    ) -> None:
        super().__init__()
        self.window_size = int(window_size)
        self.num_heads = choose_num_heads(hidden_size, num_heads)
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=self.num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(hidden_size)
        self.feed_forward = feed_forward
        if feed_forward:
            ffn_dim = int(hidden_size * ffn_multiplier)
            self.ffn = nn.Sequential(
                nn.Linear(hidden_size, ffn_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(ffn_dim, hidden_size),
            )
            self.norm2 = nn.LayerNorm(hidden_size)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        seq_len = hidden_states.size(1)
        attn_mask = _local_disallow_mask(seq_len, self.window_size, hidden_states.device)
        key_padding_mask = None if attention_mask is None else ~attention_mask.bool()
        attn_out, _ = self.attn(
            hidden_states,
            hidden_states,
            hidden_states,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        if attention_mask is not None:
            query_padding = ~attention_mask.bool().unsqueeze(-1)
            attn_out = attn_out.masked_fill(query_padding, 0.0)
            hidden_states = hidden_states.masked_fill(query_padding, 0.0)
        x = self.norm1(hidden_states + self.dropout(attn_out))
        if self.feed_forward:
            x = self.norm2(x + self.dropout(self.ffn(x)))
        if attention_mask is not None:
            x = x.masked_fill(~attention_mask.bool().unsqueeze(-1), 0.0)
        return x


class LocalTransformerEncoder(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 8,
        window_size: int = 5,
        num_layers: int = 1,
        dropout: float = 0.1,
        ffn_multiplier: int = 4,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                LocalAttentionLayer(
                    hidden_size=hidden_size,
                    num_heads=num_heads,
                    window_size=window_size,
                    dropout=dropout,
                    feed_forward=True,
                    ffn_multiplier=ffn_multiplier,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = hidden_states
        for layer in self.layers:
            x = layer(x, attention_mask)
        return x


class BiGriffinBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 8,
        lru_width: int | None = None,
        window_size: int = 5,
        dropout: float = 0.1,
        ablation: str | None = None,
    ) -> None:
        super().__init__()
        heads = choose_num_heads(hidden_size, num_heads)
        lru_width = int(lru_width or hidden_size)
        if lru_width % heads != 0:
            valid = [
                h
                for h in range(heads, 0, -1)
                if hidden_size % h == 0 and lru_width % h == 0 and (hidden_size // h) % 2 == 0
            ]
            heads = valid[0] if valid else 1
        head_dim = hidden_size // heads
        config = SimpleNamespace(
            hidden_size=hidden_size,
            lru_width=lru_width,
            attention_dropout=dropout,
            num_attention_heads=heads,
            head_dim=head_dim,
            num_key_value_heads=heads,
            partial_rotary_factor=1.0,
            attention_bias=False,
            rope_theta=10000.0,
            attention_window_size=int(window_size),
        )
        if ablation is None:
            self.encoder = BiGriffinEncoder(config)
        else:
            recurrence, attention = INTERNAL_ABLATIONS[ablation]
            self.encoder = GriffinInternalAblationEncoder(config, recurrence, attention)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.shape
        if attention_mask is None:
            attention_mask = torch.ones(batch_size, seq_len, dtype=torch.bool, device=hidden_states.device)
        else:
            attention_mask = attention_mask.bool()
        position_ids = attention_mask.long().cumsum(dim=1).sub(1).clamp_min(0)
        x = self.encoder(hidden_states, position_ids=position_ids, padding_mask=attention_mask)
        x = x * attention_mask.to(x.dtype).unsqueeze(-1)
        return x


def build_context_encoder(
    encoder_name: str,
    hidden_size: int,
    num_heads: int = 8,
    window_size: int = 5,
    dropout: float = 0.1,
    rnn_layers: int = 1,
    transformer_layers: int = 1,
    cnn_kernel_size: int = 3,
    griffin_lru_width: int | None = None,
    modern_layers: int = 1,
    modern_state_size: int = 16,
    modern_expand: int = 2,
    modern_conv_kernel_size: int = 4,
) -> nn.Module:
    key = encoder_name.lower().replace("-", "_")
    if key in {"none", "identity", "mlp", "mlp_only"}:
        return IdentityEncoder()
    if key == "cnn":
        return CNNEncoder(hidden_size=hidden_size, kernel_size=cnn_kernel_size, dropout=dropout)
    if key == "bilstm":
        return RNNEncoder(hidden_size=hidden_size, cell="lstm", num_layers=rnn_layers, dropout=dropout)
    if key == "bigru":
        return RNNEncoder(hidden_size=hidden_size, cell="gru", num_layers=rnn_layers, dropout=dropout)
    if key in {"local_attn", "local_attention"}:
        return LocalAttentionLayer(
            hidden_size=hidden_size,
            num_heads=num_heads,
            window_size=window_size,
            dropout=dropout,
            feed_forward=False,
        )
    if key in {"local_transformer", "local_transformer_encoder"}:
        return LocalTransformerEncoder(
            hidden_size=hidden_size,
            num_heads=num_heads,
            window_size=window_size,
            num_layers=transformer_layers,
            dropout=dropout,
        )
    if key in {"bigriffin", "bi_griffin", "griffin"} or key in INTERNAL_ABLATIONS:
        return BiGriffinBlock(
            hidden_size=hidden_size,
            num_heads=num_heads,
            lru_width=griffin_lru_width,
            window_size=window_size,
            dropout=dropout,
            ablation=key if key in INTERNAL_ABLATIONS else None,
        )
    if key in {"mamba", "mamba_encoder", "modern_mamba"}:
        return MambaABSCEncoder(
            hidden_size=hidden_size,
            num_layers=modern_layers,
            state_size=modern_state_size,
            conv_kernel_size=modern_conv_kernel_size,
            expand=modern_expand,
            dropout=dropout,
        )
    if key in {"retnet", "retention", "modern_retnet"}:
        return RetNetABSCEncoder(
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_layers=modern_layers,
            dropout=dropout,
            ffn_multiplier=modern_expand * 2,
        )
    if key in {"rwkv8", "rwkv_v8", "rwkv-8", "rwkv"}:
        return RWKV8ABSCEncoder(
            hidden_size=hidden_size,
            num_layers=modern_layers,
            dropout=dropout,
            ffn_multiplier=modern_expand * 2,
        )
    raise ValueError(f"unsupported encoder: {encoder_name}")


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.bool().unsqueeze(-1)
    values = values.masked_fill(~mask, 0.0)
    denom = mask.to(values.dtype).sum(dim=1).clamp_min(1.0)
    return values.sum(dim=1) / denom


class MinimalABSCModel(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        context_encoder: nn.Module,
        num_labels: int = 3,
        classifier_hidden_dim: int = 128,
        dropout: float = 0.1,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.context_encoder = context_encoder
        hidden_size = int(getattr(getattr(backbone, "config", None), "hidden_size", 768))
        self.hidden_size = hidden_size
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, int(classifier_hidden_dim)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(classifier_hidden_dim), int(num_labels)),
        )
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        aspect_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
        **_: Any,
    ) -> dict[str, torch.Tensor]:
        kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "return_dict": True,
        }
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        outputs = self.backbone(**kwargs)
        token_hidden = outputs.last_hidden_state
        encoded = self.context_encoder(token_hidden, attention_mask=attention_mask)
        aspect_repr = masked_mean(encoded, aspect_mask.bool())
        logits = self.classifier(aspect_repr)

        loss = logits.new_zeros(())
        if labels is not None:
            loss = F.cross_entropy(logits, labels)
        return {
            "loss": loss,
            "cls_loss": loss,
            "reg_loss": logits.new_zeros(()),
            "logits": logits,
            "aspect_repr": aspect_repr,
        }
