from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


def _make_norm(hidden_size: int) -> nn.Module:
    rms_norm = getattr(nn, "RMSNorm", None)
    if rms_norm is not None:
        return rms_norm(hidden_size)
    return nn.LayerNorm(hidden_size)


def _apply_mask(x: torch.Tensor, attention_mask: torch.Tensor | None) -> torch.Tensor:
    if attention_mask is None:
        return x
    return x * attention_mask.to(x.dtype).unsqueeze(-1)


def _flip_mask(attention_mask: torch.Tensor | None) -> torch.Tensor | None:
    if attention_mask is None:
        return None
    return torch.flip(attention_mask, dims=[1])


def _choose_heads(hidden_size: int, requested_heads: int) -> int:
    requested_heads = max(1, int(requested_heads))
    for heads in range(min(requested_heads, hidden_size), 0, -1):
        if hidden_size % heads == 0 and (hidden_size // heads) % 2 == 0:
            return heads
    for heads in range(min(requested_heads, hidden_size), 0, -1):
        if hidden_size % heads == 0:
            return heads
    return 1


class GatedFFN(nn.Module):
    def __init__(self, hidden_size: int, multiplier: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        inner_size = int(hidden_size * multiplier)
        self.gate_proj = nn.Linear(hidden_size, inner_size)
        self.value_proj = nn.Linear(hidden_size, inner_size)
        self.out_proj = nn.Linear(inner_size, hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.gate_proj(x)) * self.value_proj(x)
        return self.out_proj(self.dropout(x))


class SimpleMambaScan(nn.Module):
    """Pure PyTorch Mamba-style selective SSM mixer for short ABSC sequences."""

    def __init__(
        self,
        hidden_size: int,
        state_size: int = 16,
        conv_kernel_size: int = 4,
        expand: int = 2,
    ) -> None:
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

        a = torch.arange(1, self.state_size + 1, dtype=torch.float32)
        self.A_log = nn.Parameter(torch.log(a).repeat(self.inner_size, 1))
        self.D = nn.Parameter(torch.ones(self.inner_size))
        self.out_proj = nn.Linear(self.inner_size, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.shape
        xz = self.in_proj(hidden_states)
        x, z = xz.chunk(2, dim=-1)

        x_conv = x.transpose(1, 2)
        x_conv = self.conv1d(x_conv)[..., :seq_len].transpose(1, 2)
        x_conv = F.silu(x_conv)

        params = self.x_proj(x_conv)
        dt_raw, b_param, c_param = torch.split(params, [self.dt_rank, self.state_size, self.state_size], dim=-1)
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

        y = torch.stack(outputs, dim=1)
        return self.out_proj(y)


class MambaEncoderLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        state_size: int = 16,
        conv_kernel_size: int = 4,
        expand: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm = _make_norm(hidden_size)
        self.forward_mixer = SimpleMambaScan(hidden_size, state_size, conv_kernel_size, expand)
        self.backward_mixer = SimpleMambaScan(hidden_size, state_size, conv_kernel_size, expand)
        self.merge = nn.Linear(hidden_size * 2, hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        residual = hidden_states
        x = self.norm(hidden_states)
        y_fwd = self.forward_mixer(x, attention_mask)
        y_bwd = torch.flip(
            self.backward_mixer(torch.flip(x, dims=[1]), _flip_mask(attention_mask)),
            dims=[1],
        )
        y = self.merge(torch.cat([y_fwd, y_bwd], dim=-1))
        return _apply_mask(residual + self.dropout(y), attention_mask)


class MambaABSCEncoder(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_layers: int = 1,
        state_size: int = 16,
        conv_kernel_size: int = 4,
        expand: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                MambaEncoderLayer(
                    hidden_size=hidden_size,
                    state_size=state_size,
                    conv_kernel_size=conv_kernel_size,
                    expand=expand,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = hidden_states
        for layer in self.layers:
            x = layer(x, attention_mask)
        return _apply_mask(x, attention_mask)


def _rope(x: torch.Tensor) -> torch.Tensor:
    head_dim = x.size(-1)
    if head_dim % 2 != 0:
        return x
    seq_len = x.size(-2)
    device = x.device
    dtype = x.dtype
    inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.einsum("t,d->td", positions, inv_freq)
    cos = torch.repeat_interleave(freqs.cos(), repeats=2, dim=-1).to(dtype)
    sin = torch.repeat_interleave(freqs.sin(), repeats=2, dim=-1).to(dtype)
    x1 = x[..., : head_dim // 2]
    x2 = x[..., head_dim // 2 :]
    rotated = torch.cat([-x2, x1], dim=-1)
    return x * cos.view(1, 1, seq_len, head_dim) + rotated * sin.view(1, 1, seq_len, head_dim)


class MultiScaleRetention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_heads = _choose_heads(hidden_size, num_heads)
        self.head_dim = hidden_size // self.num_heads
        self.scale = self.head_dim**-0.5

        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.g_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.head_norm = _make_norm(self.head_dim)
        self.dropout = nn.Dropout(dropout)

        decay = torch.log(1 - 2 ** (-5 - torch.arange(self.num_heads, dtype=torch.float32)))
        self.register_buffer("decay", decay, persistent=False)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        return x.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

    def _decay_mask(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        idx = torch.arange(seq_len, device=device)
        dist = idx.view(seq_len, 1) - idx.view(1, seq_len)
        causal = dist >= 0
        gamma = self.decay.exp().to(device=device, dtype=dtype).view(1, self.num_heads, 1, 1)
        mask = torch.pow(gamma, dist.clamp_min(0).to(dtype).view(1, 1, seq_len, seq_len))
        return mask * causal.view(1, 1, seq_len, seq_len).to(dtype)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.shape
        q = self._split_heads(self.q_proj(hidden_states))
        k = self._split_heads(self.k_proj(hidden_states)) * self.scale
        v = self._split_heads(self.v_proj(hidden_states))
        g = self.g_proj(hidden_states)

        q = _rope(q)
        k = _rope(k)
        retention = torch.matmul(q, k.transpose(-1, -2))
        retention = retention * self._decay_mask(seq_len, hidden_states.device, retention.dtype)
        if attention_mask is not None:
            key_mask = attention_mask.bool().view(batch_size, 1, 1, seq_len)
            query_mask = attention_mask.bool().view(batch_size, 1, seq_len, 1)
            retention = retention.masked_fill(~key_mask, 0.0)
            retention = retention.masked_fill(~query_mask, 0.0)

        denom = retention.detach().abs().sum(dim=-1, keepdim=True).clamp_min(1.0)
        retention = retention / denom
        y = torch.matmul(retention, v).transpose(1, 2).contiguous()
        y = self.head_norm(y).view(batch_size, seq_len, self.hidden_size)
        y = F.silu(g) * y
        y = self.out_proj(self.dropout(y))
        return _apply_mask(y, attention_mask)


class RetNetEncoderLayer(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int = 8, dropout: float = 0.1, ffn_multiplier: int = 4) -> None:
        super().__init__()
        self.norm1 = _make_norm(hidden_size)
        self.forward_retention = MultiScaleRetention(hidden_size, num_heads=num_heads, dropout=dropout)
        self.backward_retention = MultiScaleRetention(hidden_size, num_heads=num_heads, dropout=dropout)
        self.merge = nn.Linear(hidden_size * 2, hidden_size)
        self.norm2 = _make_norm(hidden_size)
        self.ffn = GatedFFN(hidden_size, multiplier=ffn_multiplier, dropout=dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        residual = hidden_states
        x = self.norm1(hidden_states)
        y_fwd = self.forward_retention(x, attention_mask)
        y_bwd = torch.flip(
            self.backward_retention(torch.flip(x, dims=[1]), _flip_mask(attention_mask)),
            dims=[1],
        )
        x = residual + self.dropout(self.merge(torch.cat([y_fwd, y_bwd], dim=-1)))
        x = _apply_mask(x, attention_mask)
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return _apply_mask(x, attention_mask)


class RetNetABSCEncoder(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 8,
        num_layers: int = 1,
        dropout: float = 0.1,
        ffn_multiplier: int = 4,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                RetNetEncoderLayer(
                    hidden_size=hidden_size,
                    num_heads=num_heads,
                    dropout=dropout,
                    ffn_multiplier=ffn_multiplier,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = hidden_states
        for layer in self.layers:
            x = layer(x, attention_mask)
        return _apply_mask(x, attention_mask)


class TimeShift(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shifted = torch.zeros_like(x)
        shifted[:, 1:] = x[:, :-1]
        return shifted - x


class RWKV8RosaScan(nn.Module):
    """Differentiable RWKV-8 Heron/ROSA-style QKV recurrent mixer."""

    def __init__(self, hidden_size: int) -> None:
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

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        batch_size, seq_len, hidden_size = hidden_states.shape
        delta = self.time_shift(hidden_states)
        q = self.q_proj(hidden_states + delta * self.x_q)
        k = self.k_proj(hidden_states + delta * self.x_k)
        v = self.v_proj(hidden_states + delta * self.x_v)

        decay = torch.sigmoid(self.time_decay).to(dtype=hidden_states.dtype, device=hidden_states.device)
        state = hidden_states.new_zeros(batch_size, hidden_size)
        outputs = []
        mask = attention_mask.bool() if attention_mask is not None else None
        for idx in range(seq_len):
            q_t = q[:, idx]
            k_t = k[:, idx]
            v_t = v[:, idx]
            update = torch.sigmoid(q_t + k_t)
            candidate = torch.tanh(k_t) * v_t
            new_state = state * decay + update * candidate
            if mask is not None:
                valid = mask[:, idx].to(torch.bool).unsqueeze(-1)
                state = torch.where(valid, new_state, state)
            else:
                state = new_state
            y_t = torch.sigmoid(q_t) * state
            if mask is not None:
                y_t = y_t * mask[:, idx].to(y_t.dtype).unsqueeze(-1)
            outputs.append(y_t)
        y = torch.stack(outputs, dim=1)
        return self.o_proj(y)


class RWKVChannelMix(nn.Module):
    def __init__(self, hidden_size: int, multiplier: int = 4) -> None:
        super().__init__()
        self.time_shift = TimeShift()
        self.x_k = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.key = nn.Linear(hidden_size, hidden_size * multiplier, bias=False)
        self.value = nn.Linear(hidden_size * multiplier, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        delta = self.time_shift(x)
        k = x + delta * self.x_k
        return self.value(torch.relu(self.key(k)).square())


class RWKV8EncoderLayer(nn.Module):
    def __init__(self, hidden_size: int, dropout: float = 0.1, ffn_multiplier: int = 4) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size)
        self.forward_rosa = RWKV8RosaScan(hidden_size)
        self.backward_rosa = RWKV8RosaScan(hidden_size)
        self.merge = nn.Linear(hidden_size * 2, hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.channel_mix = RWKVChannelMix(hidden_size, multiplier=ffn_multiplier)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        residual = hidden_states
        x = self.norm1(hidden_states)
        y_fwd = self.forward_rosa(x, attention_mask)
        y_bwd = torch.flip(
            self.backward_rosa(torch.flip(x, dims=[1]), _flip_mask(attention_mask)),
            dims=[1],
        )
        x = residual + self.dropout(self.merge(torch.cat([y_fwd, y_bwd], dim=-1)))
        x = _apply_mask(x, attention_mask)
        x = x + self.dropout(self.channel_mix(self.norm2(x)))
        return _apply_mask(x, attention_mask)


class RWKV8ABSCEncoder(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_layers: int = 1,
        dropout: float = 0.1,
        ffn_multiplier: int = 4,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                RWKV8EncoderLayer(
                    hidden_size=hidden_size,
                    dropout=dropout,
                    ffn_multiplier=ffn_multiplier,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = hidden_states
        for layer in self.layers:
            x = layer(x, attention_mask)
        return _apply_mask(x, attention_mask)
