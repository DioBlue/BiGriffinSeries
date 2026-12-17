# -*- coding: utf-8 -*-
"""LCF-BERT variants that replace only the local BiGriffin branch.

This file keeps the original GBL model and griffin_encoder.py untouched.
Each public class below uses the same input columns and final fusion path as
Griffin_LCF_BERT, but swaps the local encoder for one controlled variant:
- local attention
- local transformer
- BiLSTM
- BiGRU
- bidirectional Mamba-style selective SSM
- bidirectional RetNet
- bidirectional RWKV-8-style recurrent mixer
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import Griffin_LCF_BERT


def _choose_num_heads(hidden_size, requested_heads):
    requested_heads = max(1, int(requested_heads))
    for heads in range(min(requested_heads, hidden_size), 0, -1):
        if hidden_size % heads == 0:
            return heads
    return 1


def _local_allowed_mask(seq_len, window_size, device):
    positions = torch.arange(seq_len, device=device)
    distance = torch.abs(positions.unsqueeze(0) - positions.unsqueeze(1))
    return distance <= int(window_size)


def _build_attention_mask(hidden_states, attention_mask, window_size, num_heads):
    seq_len = hidden_states.size(1)
    local_allowed = _local_allowed_mask(seq_len, window_size, hidden_states.device)

    if attention_mask is None:
        disallowed = ~local_allowed
        attn_mask = hidden_states.new_zeros((seq_len, seq_len))
        return attn_mask.masked_fill(disallowed, -10000.0)

    valid_tokens = attention_mask.bool()
    batch_size = valid_tokens.size(0)
    allowed = local_allowed.unsqueeze(0) & valid_tokens.unsqueeze(1)

    # Padded query rows are zeroed after attention, but they still need at
    # least one legal source position to avoid all-masked softmax rows.
    diagonal = torch.eye(seq_len, dtype=torch.bool, device=hidden_states.device).unsqueeze(0)
    padded_queries = ~valid_tokens.unsqueeze(-1)
    allowed = torch.where(padded_queries, diagonal.expand(batch_size, -1, -1), allowed)

    attn_mask = hidden_states.new_zeros((batch_size, seq_len, seq_len))
    attn_mask = attn_mask.masked_fill(~allowed, -10000.0)
    return attn_mask.repeat_interleave(num_heads, dim=0)


class LocalAttentionLayer(nn.Module):
    """Single local self-attention layer used as a BiGriffin replacement."""

    def __init__(
        self,
        hidden_size,
        num_heads=8,
        window_size=5,
        dropout=0.1,
        feed_forward=False,
        ffn_multiplier=4,
    ):
        super().__init__()
        self.window_size = max(0, int(window_size))
        self.num_heads = _choose_num_heads(hidden_size, num_heads)
        self.attention = nn.MultiheadAttention(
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

    def forward(self, hidden_states, attention_mask=None):
        attn_mask = _build_attention_mask(
            hidden_states,
            attention_mask,
            self.window_size,
            self.num_heads,
        )
        attn_out, _ = self.attention(
            hidden_states,
            hidden_states,
            hidden_states,
            attn_mask=attn_mask,
            need_weights=False,
        )

        if attention_mask is not None:
            pad_mask = ~attention_mask.bool().unsqueeze(-1)
            attn_out = attn_out.masked_fill(pad_mask, 0.0)
            hidden_states = hidden_states.masked_fill(pad_mask, 0.0)

        x = self.norm1(hidden_states + self.dropout(attn_out))
        if self.feed_forward:
            x = self.norm2(x + self.dropout(self.ffn(x)))

        if attention_mask is not None:
            x = x.masked_fill(~attention_mask.bool().unsqueeze(-1), 0.0)
        return x


class LocalTransformerEncoder(nn.Module):
    """Stacked local attention layers with feed-forward blocks."""

    def __init__(
        self,
        hidden_size,
        num_heads=8,
        window_size=5,
        num_layers=1,
        dropout=0.1,
        ffn_multiplier=4,
    ):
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
                for _ in range(int(num_layers))
            ]
        )

    def forward(self, hidden_states, attention_mask=None):
        x = hidden_states
        for layer in self.layers:
            x = layer(x, attention_mask)
        return x


class RNNLocalEncoder(nn.Module):
    """Bidirectional LSTM/GRU local encoder projected back to BERT width."""

    def __init__(self, hidden_size, cell, num_layers=1, dropout=0.1):
        super().__init__()
        if cell not in {'lstm', 'gru'}:
            raise ValueError("cell must be 'lstm' or 'gru'")

        rnn_hidden = max(1, hidden_size // 2)
        rnn_cls = nn.LSTM if cell == 'lstm' else nn.GRU
        self.rnn = rnn_cls(
            input_size=hidden_size,
            hidden_size=rnn_hidden,
            num_layers=int(num_layers),
            batch_first=True,
            bidirectional=True,
            dropout=dropout if int(num_layers) > 1 else 0.0,
        )
        out_size = rnn_hidden * 2
        self.out_proj = nn.Identity() if out_size == hidden_size else nn.Linear(out_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, hidden_states, attention_mask=None):
        if attention_mask is None:
            encoded, _ = self.rnn(hidden_states)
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
            x = x.masked_fill(~attention_mask.bool().unsqueeze(-1), 0.0)
        return x


def _make_norm(hidden_size):
    rms_norm = getattr(nn, 'RMSNorm', None)
    if rms_norm is not None:
        return rms_norm(hidden_size)
    return nn.LayerNorm(hidden_size)


def _apply_sequence_mask(hidden_states, attention_mask):
    if attention_mask is None:
        return hidden_states
    return hidden_states * attention_mask.to(hidden_states.dtype).unsqueeze(-1)


def _flip_mask(attention_mask):
    if attention_mask is None:
        return None
    return torch.flip(attention_mask, dims=[1])


class GatedFFN(nn.Module):
    def __init__(self, hidden_size, multiplier=4, dropout=0.1):
        super().__init__()
        inner_size = int(hidden_size * multiplier)
        self.gate_proj = nn.Linear(hidden_size, inner_size)
        self.value_proj = nn.Linear(hidden_size, inner_size)
        self.out_proj = nn.Linear(inner_size, hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden_states):
        hidden_states = F.silu(self.gate_proj(hidden_states)) * self.value_proj(hidden_states)
        return self.out_proj(self.dropout(hidden_states))


class SimpleMambaScan(nn.Module):
    """Pure PyTorch Mamba-style selective SSM mixer for short ABSC sequences."""

    def __init__(self, hidden_size, state_size=16, conv_kernel_size=4, expand=2):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.state_size = int(state_size)
        self.conv_kernel_size = int(conv_kernel_size)
        self.inner_size = int(hidden_size * expand)
        self.dt_rank = max(1, math.ceil(hidden_size / 16))

        self.in_proj = nn.Linear(hidden_size, self.inner_size * 2, bias=False)
        self.conv1d = nn.Conv1d(
            self.inner_size,
            self.inner_size,
            kernel_size=self.conv_kernel_size,
            groups=self.inner_size,
            padding=self.conv_kernel_size - 1,
        )
        self.x_proj = nn.Linear(self.inner_size, self.dt_rank + self.state_size * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.inner_size)

        dt = torch.exp(torch.empty(self.inner_size).uniform_(math.log(0.001), math.log(0.1)))
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)

        state_indices = torch.arange(1, self.state_size + 1, dtype=torch.float32)
        self.A_log = nn.Parameter(torch.log(state_indices).repeat(self.inner_size, 1))
        self.D = nn.Parameter(torch.ones(self.inner_size))
        self.out_proj = nn.Linear(self.inner_size, hidden_size, bias=False)

    def forward(self, hidden_states, attention_mask=None):
        batch_size, seq_len, _ = hidden_states.shape
        x, z = self.in_proj(hidden_states).chunk(2, dim=-1)

        x_conv = self.conv1d(x.transpose(1, 2))[..., :seq_len].transpose(1, 2)
        x_conv = F.silu(x_conv)

        params = self.x_proj(x_conv)
        dt_raw, b_param, c_param = torch.split(
            params,
            [self.dt_rank, self.state_size, self.state_size],
            dim=-1,
        )
        dt = F.softplus(self.dt_proj(dt_raw))
        a = -torch.exp(self.A_log.float()).to(dtype=x_conv.dtype, device=x_conv.device)

        state = x_conv.new_zeros(batch_size, self.inner_size, self.state_size)
        outputs = []
        mask = attention_mask.bool() if attention_mask is not None else None
        for idx in range(seq_len):
            x_t = x_conv[:, idx]
            dt_t = dt[:, idx]
            b_t = b_param[:, idx]
            c_t = c_param[:, idx]

            d_a = torch.exp(torch.clamp(dt_t.unsqueeze(-1) * a.unsqueeze(0), min=-30.0, max=0.0))
            d_b = dt_t.unsqueeze(-1) * b_t.unsqueeze(1)
            new_state = state * d_a + x_t.unsqueeze(-1) * d_b
            if mask is not None:
                valid = mask[:, idx].view(batch_size, 1, 1)
                state = torch.where(valid, new_state, state)
            else:
                state = new_state

            y_t = (state * c_t.unsqueeze(1)).sum(dim=-1) + self.D.to(x_t.dtype) * x_t
            y_t = y_t * F.silu(z[:, idx])
            if mask is not None:
                y_t = y_t * mask[:, idx].to(y_t.dtype).unsqueeze(-1)
            outputs.append(y_t)

        return self.out_proj(torch.stack(outputs, dim=1))


class MambaEncoderLayer(nn.Module):
    def __init__(
        self,
        hidden_size,
        state_size=16,
        conv_kernel_size=4,
        expand=2,
        dropout=0.1,
    ):
        super().__init__()
        self.norm = _make_norm(hidden_size)
        self.forward_mixer = SimpleMambaScan(hidden_size, state_size, conv_kernel_size, expand)
        self.backward_mixer = SimpleMambaScan(hidden_size, state_size, conv_kernel_size, expand)
        self.merge = nn.Linear(hidden_size * 2, hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden_states, attention_mask=None):
        residual = hidden_states
        normalized = self.norm(hidden_states)
        forward_out = self.forward_mixer(normalized, attention_mask)
        backward_out = torch.flip(
            self.backward_mixer(torch.flip(normalized, dims=[1]), _flip_mask(attention_mask)),
            dims=[1],
        )
        merged = self.merge(torch.cat([forward_out, backward_out], dim=-1))
        return _apply_sequence_mask(residual + self.dropout(merged), attention_mask)


class MambaLocalEncoder(nn.Module):
    def __init__(
        self,
        hidden_size,
        num_layers=1,
        state_size=16,
        conv_kernel_size=4,
        expand=2,
        dropout=0.1,
    ):
        super().__init__()
        self.preserve_initialization = True
        self.layers = nn.ModuleList(
            [
                MambaEncoderLayer(
                    hidden_size=hidden_size,
                    state_size=state_size,
                    conv_kernel_size=conv_kernel_size,
                    expand=expand,
                    dropout=dropout,
                )
                for _ in range(int(num_layers))
            ]
        )

    def forward(self, hidden_states, attention_mask=None):
        encoded = hidden_states
        for layer in self.layers:
            encoded = layer(encoded, attention_mask)
        return _apply_sequence_mask(encoded, attention_mask)


def _apply_rope(hidden_states):
    head_dim = hidden_states.size(-1)
    if head_dim % 2 != 0:
        return hidden_states
    seq_len = hidden_states.size(-2)
    inv_freq = 1.0 / (
        10000
        ** (
            torch.arange(0, head_dim, 2, device=hidden_states.device, dtype=torch.float32)
            / head_dim
        )
    )
    positions = torch.arange(seq_len, device=hidden_states.device, dtype=torch.float32)
    frequencies = torch.einsum('t,d->td', positions, inv_freq)
    cos = torch.repeat_interleave(frequencies.cos(), repeats=2, dim=-1).to(hidden_states.dtype)
    sin = torch.repeat_interleave(frequencies.sin(), repeats=2, dim=-1).to(hidden_states.dtype)
    first_half = hidden_states[..., :head_dim // 2]
    second_half = hidden_states[..., head_dim // 2:]
    rotated = torch.cat([-second_half, first_half], dim=-1)
    return (
        hidden_states * cos.view(1, 1, seq_len, head_dim)
        + rotated * sin.view(1, 1, seq_len, head_dim)
    )


class MultiScaleRetention(nn.Module):
    def __init__(self, hidden_size, num_heads=8, dropout=0.1):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_heads = _choose_num_heads(hidden_size, num_heads)
        self.head_dim = hidden_size // self.num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.g_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.head_norm = _make_norm(self.head_dim)
        self.dropout = nn.Dropout(dropout)

        decay = torch.log(1 - 2 ** (-5 - torch.arange(self.num_heads, dtype=torch.float32)))
        self.register_buffer('decay', decay, persistent=False)

    def _split_heads(self, hidden_states):
        batch_size, seq_len, _ = hidden_states.shape
        return hidden_states.view(
            batch_size,
            seq_len,
            self.num_heads,
            self.head_dim,
        ).transpose(1, 2)

    def _decay_mask(self, seq_len, device, dtype):
        indices = torch.arange(seq_len, device=device)
        distance = indices.view(seq_len, 1) - indices.view(1, seq_len)
        causal = distance >= 0
        gamma = self.decay.exp().to(device=device, dtype=dtype).view(1, self.num_heads, 1, 1)
        mask = torch.pow(
            gamma,
            distance.clamp_min(0).to(dtype).view(1, 1, seq_len, seq_len),
        )
        return mask * causal.view(1, 1, seq_len, seq_len).to(dtype)

    def forward(self, hidden_states, attention_mask=None):
        batch_size, seq_len, _ = hidden_states.shape
        query = _apply_rope(self._split_heads(self.q_proj(hidden_states)))
        key = _apply_rope(self._split_heads(self.k_proj(hidden_states))) * self.scale
        value = self._split_heads(self.v_proj(hidden_states))
        gate = self.g_proj(hidden_states)

        retention = torch.matmul(query, key.transpose(-1, -2))
        retention = retention * self._decay_mask(seq_len, hidden_states.device, retention.dtype)
        if attention_mask is not None:
            key_mask = attention_mask.bool().view(batch_size, 1, 1, seq_len)
            query_mask = attention_mask.bool().view(batch_size, 1, seq_len, 1)
            retention = retention.masked_fill(~key_mask, 0.0)
            retention = retention.masked_fill(~query_mask, 0.0)

        denominator = retention.detach().abs().sum(dim=-1, keepdim=True).clamp_min(1.0)
        retention = retention / denominator
        encoded = torch.matmul(retention, value).transpose(1, 2).contiguous()
        encoded = self.head_norm(encoded).view(batch_size, seq_len, self.hidden_size)
        encoded = F.silu(gate) * encoded
        encoded = self.out_proj(self.dropout(encoded))
        return _apply_sequence_mask(encoded, attention_mask)


class RetNetEncoderLayer(nn.Module):
    def __init__(self, hidden_size, num_heads=8, dropout=0.1, ffn_multiplier=4):
        super().__init__()
        self.norm1 = _make_norm(hidden_size)
        self.forward_retention = MultiScaleRetention(hidden_size, num_heads=num_heads, dropout=dropout)
        self.backward_retention = MultiScaleRetention(hidden_size, num_heads=num_heads, dropout=dropout)
        self.merge = nn.Linear(hidden_size * 2, hidden_size)
        self.norm2 = _make_norm(hidden_size)
        self.ffn = GatedFFN(hidden_size, multiplier=ffn_multiplier, dropout=dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden_states, attention_mask=None):
        residual = hidden_states
        normalized = self.norm1(hidden_states)
        forward_out = self.forward_retention(normalized, attention_mask)
        backward_out = torch.flip(
            self.backward_retention(torch.flip(normalized, dims=[1]), _flip_mask(attention_mask)),
            dims=[1],
        )
        encoded = residual + self.dropout(
            self.merge(torch.cat([forward_out, backward_out], dim=-1))
        )
        encoded = _apply_sequence_mask(encoded, attention_mask)
        encoded = encoded + self.dropout(self.ffn(self.norm2(encoded)))
        return _apply_sequence_mask(encoded, attention_mask)


class RetNetLocalEncoder(nn.Module):
    def __init__(
        self,
        hidden_size,
        num_heads=8,
        num_layers=1,
        dropout=0.1,
        ffn_multiplier=4,
    ):
        super().__init__()
        self.preserve_initialization = True
        self.layers = nn.ModuleList(
            [
                RetNetEncoderLayer(
                    hidden_size=hidden_size,
                    num_heads=num_heads,
                    dropout=dropout,
                    ffn_multiplier=ffn_multiplier,
                )
                for _ in range(int(num_layers))
            ]
        )

    def forward(self, hidden_states, attention_mask=None):
        encoded = hidden_states
        for layer in self.layers:
            encoded = layer(encoded, attention_mask)
        return _apply_sequence_mask(encoded, attention_mask)


class TimeShift(nn.Module):
    def forward(self, hidden_states):
        shifted = torch.zeros_like(hidden_states)
        shifted[:, 1:] = hidden_states[:, :-1]
        return shifted - hidden_states


class RWKV8RosaScan(nn.Module):
    """Differentiable RWKV-8 Heron/ROSA-style recurrent QKV mixer."""

    def __init__(self, hidden_size):
        super().__init__()
        self.time_shift = TimeShift()
        self.x_q = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.x_k = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.x_v = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.o_proj = nn.Linear(hidden_size, hidden_size)
        self.time_decay = nn.Parameter(torch.empty(hidden_size).uniform_(-2.2, -0.7))

    def forward(self, hidden_states, attention_mask=None):
        batch_size, seq_len, hidden_size = hidden_states.shape
        delta = self.time_shift(hidden_states)
        query = self.q_proj(hidden_states + delta * self.x_q)
        key = self.k_proj(hidden_states + delta * self.x_k)
        value = self.v_proj(hidden_states + delta * self.x_v)

        decay = torch.sigmoid(self.time_decay).to(
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        state = hidden_states.new_zeros(batch_size, hidden_size)
        outputs = []
        mask = attention_mask.bool() if attention_mask is not None else None
        for idx in range(seq_len):
            query_t = query[:, idx]
            key_t = key[:, idx]
            value_t = value[:, idx]
            update = torch.sigmoid(query_t + key_t)
            candidate = torch.tanh(key_t) * value_t
            new_state = state * decay + update * candidate
            if mask is not None:
                valid = mask[:, idx].unsqueeze(-1)
                state = torch.where(valid, new_state, state)
            else:
                state = new_state
            output_t = torch.sigmoid(query_t) * state
            if mask is not None:
                output_t = output_t * mask[:, idx].to(output_t.dtype).unsqueeze(-1)
            outputs.append(output_t)
        return self.o_proj(torch.stack(outputs, dim=1))


class RWKVChannelMix(nn.Module):
    def __init__(self, hidden_size, multiplier=4):
        super().__init__()
        self.time_shift = TimeShift()
        self.x_k = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.key = nn.Linear(hidden_size, hidden_size * multiplier, bias=False)
        self.value = nn.Linear(hidden_size * multiplier, hidden_size, bias=False)

    def forward(self, hidden_states):
        delta = self.time_shift(hidden_states)
        key = hidden_states + delta * self.x_k
        return self.value(torch.relu(self.key(key)).square())


class RWKV8EncoderLayer(nn.Module):
    def __init__(self, hidden_size, dropout=0.1, ffn_multiplier=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size)
        self.forward_rosa = RWKV8RosaScan(hidden_size)
        self.backward_rosa = RWKV8RosaScan(hidden_size)
        self.merge = nn.Linear(hidden_size * 2, hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.channel_mix = RWKVChannelMix(hidden_size, multiplier=ffn_multiplier)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden_states, attention_mask=None):
        residual = hidden_states
        normalized = self.norm1(hidden_states)
        forward_out = self.forward_rosa(normalized, attention_mask)
        backward_out = torch.flip(
            self.backward_rosa(torch.flip(normalized, dims=[1]), _flip_mask(attention_mask)),
            dims=[1],
        )
        encoded = residual + self.dropout(
            self.merge(torch.cat([forward_out, backward_out], dim=-1))
        )
        encoded = _apply_sequence_mask(encoded, attention_mask)
        encoded = encoded + self.dropout(self.channel_mix(self.norm2(encoded)))
        return _apply_sequence_mask(encoded, attention_mask)


class RWKV8LocalEncoder(nn.Module):
    def __init__(self, hidden_size, num_layers=1, dropout=0.1, ffn_multiplier=4):
        super().__init__()
        self.preserve_initialization = True
        self.layers = nn.ModuleList(
            [
                RWKV8EncoderLayer(
                    hidden_size=hidden_size,
                    dropout=dropout,
                    ffn_multiplier=ffn_multiplier,
                )
                for _ in range(int(num_layers))
            ]
        )

    def forward(self, hidden_states, attention_mask=None):
        encoded = hidden_states
        for layer in self.layers:
            encoded = layer(encoded, attention_mask)
        return _apply_sequence_mask(encoded, attention_mask)


class Variants_LCF_BERT_Base(Griffin_LCF_BERT):
    """Base class for local-encoder replacement experiments."""

    variant_name = None

    def __init__(self, bert, opt):
        super().__init__(bert, opt)
        self.griffin_dim = opt.bert_dim
        self.griffin_local = self._build_local_encoder(opt)

    def _build_local_encoder(self, opt):
        raise NotImplementedError

    def _encode_local(self, local_emb, padding_mask):
        return self.griffin_local(local_emb, padding_mask)

    def forward(self, inputs):
        text_bert_indices = inputs[0]
        bert_segments_ids = inputs[1]
        text_local_indices = inputs[2]
        aspect_indices = inputs[3]

        bert_outputs = self.bert(text_bert_indices, token_type_ids=bert_segments_ids)
        bert_spc_out = getattr(bert_outputs, 'last_hidden_state', bert_outputs[0])
        bert_spc_out = self.dropout(bert_spc_out)

        local_emb = self.bert.embeddings(text_local_indices)
        local_emb = self.dropout(local_emb)
        padding_mask = (text_local_indices != 0)

        local_out = self._encode_local(local_emb, padding_mask)

        if self.opt.local_context_focus == 'cdm':
            masked_local_text_vec = self.feature_dynamic_mask(text_local_indices, aspect_indices)
            local_out = torch.mul(local_out, masked_local_text_vec)
        elif self.opt.local_context_focus == 'cdw':
            weighted_text_local_features = self.feature_dynamic_weighted(text_local_indices, aspect_indices)
            local_out = torch.mul(local_out, weighted_text_local_features)

        out_cat = torch.cat((local_out, bert_spc_out), dim=-1)
        mean_pool = self.linear_double(out_cat)
        mean_pool = self.fusion_norm(mean_pool)
        self_attention_out = self.bert_SA(mean_pool)
        pooled_out = self.bert_pooler(self_attention_out)
        dense_out = self.dense(pooled_out)
        return dense_out


class Variants_LCF_BERT_LocalAttention(Variants_LCF_BERT_Base):
    variant_name = 'local_attention'

    def _build_local_encoder(self, opt):
        return LocalAttentionLayer(
            hidden_size=opt.bert_dim,
            num_heads=8,
            window_size=getattr(opt, 'window_size', 5),
            dropout=opt.dropout,
            feed_forward=False,
        )


class Variants_LCF_BERT_LocalTransformer(Variants_LCF_BERT_Base):
    variant_name = 'local_transformer'

    def _build_local_encoder(self, opt):
        return LocalTransformerEncoder(
            hidden_size=opt.bert_dim,
            num_heads=8,
            window_size=getattr(opt, 'window_size', 5),
            num_layers=1,
            dropout=opt.dropout,
        )


class Variants_LCF_BERT_BiLSTM(Variants_LCF_BERT_Base):
    variant_name = 'bilstm'

    def _build_local_encoder(self, opt):
        return RNNLocalEncoder(
            hidden_size=opt.bert_dim,
            cell='lstm',
            num_layers=1,
            dropout=opt.dropout,
        )


class Variants_LCF_BERT_BiGRU(Variants_LCF_BERT_Base):
    variant_name = 'bigru'

    def _build_local_encoder(self, opt):
        return RNNLocalEncoder(
            hidden_size=opt.bert_dim,
            cell='gru',
            num_layers=1,
            dropout=opt.dropout,
        )


class Variants_LCF_BERT_Mamba(Variants_LCF_BERT_Base):
    variant_name = 'mamba'

    def _build_local_encoder(self, opt):
        return MambaLocalEncoder(
            hidden_size=opt.bert_dim,
            num_layers=1,
            state_size=16,
            conv_kernel_size=4,
            expand=2,
            dropout=opt.dropout,
        )


class Variants_LCF_BERT_RetNet(Variants_LCF_BERT_Base):
    variant_name = 'retnet'

    def _build_local_encoder(self, opt):
        return RetNetLocalEncoder(
            hidden_size=opt.bert_dim,
            num_heads=8,
            num_layers=1,
            dropout=opt.dropout,
            ffn_multiplier=4,
        )


class Variants_LCF_BERT_RWKV(Variants_LCF_BERT_Base):
    variant_name = 'rwkv'

    def _build_local_encoder(self, opt):
        return RWKV8LocalEncoder(
            hidden_size=opt.bert_dim,
            num_layers=1,
            dropout=opt.dropout,
            ffn_multiplier=4,
        )
