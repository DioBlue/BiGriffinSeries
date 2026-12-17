# -*- coding: utf-8 -*-
from __future__ import annotations

"""Standalone PyTorch Bidirectional Griffin Encoder for ASC Tasks"""

import math
import torch
from torch import nn

_MAX_SQRT_GRADIENT = 1000.0

class BiGriffinEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.lru_width = config.lru_width

        # 投影层：将外部特征维度对齐到内部 LRU 维度
        self.proj_in = nn.Linear(self.hidden_size, self.lru_width)

        # 一层双向Hawk接一层双向Attention
        self.temporal_block = BiRecurrentGemmaRglru(config) # 双向递归块，全局时序建模
        self.attention_block = BiRecurrentGemmaSdpaAttention(config) # 双向滑动窗口attention，局部邻域建模

        # 使用标准的 RMSNorm 预归一化，而非 RecurrentGemmaRMSNorm
        self.norm1 = nn.RMSNorm(self.hidden_size)
        self.norm2 = nn.RMSNorm(self.hidden_size)

        # 双向 RNN 拼接后维度是 lru_width * 2，投影回 hidden_size
        self.proj_out = nn.Linear(self.lru_width * 2, self.hidden_size)

    def forward(self, hidden_states, position_ids, padding_mask):
        # 1. 通过双向Hawk模块抓取全局时序特征
        residual = hidden_states
        x = self.norm1(hidden_states)
        x = self.proj_in(x) # [bsz, seq_len, hidden_size] -> [bsz, seq_len, lru_width]
        x = self.temporal_block(x, position_ids, padding_mask) # -> [bsz, seq_len, lru_width * 2]
        x = self.proj_out(x) # -> [bsz, seq_len, hidden_size]
        hidden_states = residual + x

        # 2. 通过双向滑动窗口Attention抓取局部Aspect邻域特征
        residual = hidden_states
        x = self.norm2(hidden_states)
        x = self.attention_block(x, position_ids, padding_mask)
        hidden_states = residual + x

        return hidden_states # Shape: [batch_size, seq_len, hidden_size]

# 原版 RecurrentGemmaRMSNorm ，经测试，对于双引导策略，使用标准的 RMSNorm 预归一化更好
# class RecurrentGemmaRMSNorm(nn.Module):
#     def __init__(self, dim: int, eps: float = 1e-6):
#         super().__init__()
#         self.eps = eps
#         self.weight = nn.Parameter(torch.zeros(dim))

#     def _norm(self, x):
#         return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

#     def forward(self, x):
#         output = self._norm(x.float())
#         output = output * (1.0 + self.weight.float())
#         return output.type_as(x)


class RecurrentGemmaRotaryEmbedding(nn.Module):
    def __init__(self, config, device=None):
        super().__init__()
        self.config = config
        
        base = getattr(config, "rope_theta", 10000.0) # 兼容配置
        partial_rotary_factor = getattr(config, "partial_rotary_factor", 1.0)
        head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        dim = int(head_dim * partial_rotary_factor)

        self.attention_scaling = 1.0
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim)
        )

        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x, position_ids):
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        position_ids_expanded = position_ids[:, None, :].float()

        # 移除 maybe_autocast 依赖，直接强制 float32 计算
        freqs = (inv_freq_expanded @ position_ids_expanded).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos() * self.attention_scaling
        sin = emb.sin() * self.attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


class BiRecurrentGemmaSdpaAttention(nn.Module):
    def __init__(self, config, causal=False):
        super().__init__()
        self.config = config
        self.causal = causal
        self.attention_dropout = config.attention_dropout
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_attention_heads // self.num_key_value_heads
        self.partial_rotary_factor = config.partial_rotary_factor

        self.window_size = getattr(config, "attention_window_size", 5)

        # 使用 num_key_value_heads 以支持 MQA
        self.q_proj = nn.Linear(self.hidden_size, self.num_attention_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.num_attention_heads * self.head_dim, self.hidden_size, bias=True)
        self.rotary_emb = RecurrentGemmaRotaryEmbedding(config=config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.LongTensor | None = None,
        padding_mask: torch.Tensor | None = None, 
    ) -> torch.Tensor:
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_attention_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        cos, sin = self.rotary_emb(value_states, position_ids)

        if self.partial_rotary_factor < 1.0:
            query_rot, query_pass = torch.chunk(query_states, int(1 / self.partial_rotary_factor), dim=-1)
            key_rot, key_pass = torch.chunk(key_states, int(1 / self.partial_rotary_factor), dim=-1)
            query_rot, key_rot = apply_rotary_pos_emb(query_rot, key_rot, cos, sin)
            query_states = torch.cat((query_rot, query_pass), dim=-1)
            key_states = torch.cat((key_rot, key_pass), dim=-1)
        else:
            # 当factor为1.0时，全量应用旋转位置编码，不需要chunk
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        # 构建双向滑动窗口 Mask
        seq_idx = torch.arange(q_len, device=hidden_states.device)
        if self.causal:
            # Rows are queries i, columns are keys j: 0 <= i-j <= w.
            distances = seq_idx.unsqueeze(1) - seq_idx.unsqueeze(0)
            local_window_mask = (distances >= 0) & (distances <= self.window_size)
        else:
            dist_matrix = torch.abs(seq_idx.unsqueeze(0) - seq_idx.unsqueeze(1))
            local_window_mask = dist_matrix <= self.window_size
        local_window_mask = local_window_mask.unsqueeze(0).unsqueeze(0) 

        if padding_mask is not None:
            pad_mask = padding_mask.unsqueeze(1).unsqueeze(2).bool()
            final_mask = local_window_mask & pad_mask
        else:
            final_mask = local_window_mask

        attn_output = torch.nn.functional.scaled_dot_product_attention(
            query_states.contiguous(),
            key_states.contiguous(),
            value_states.contiguous(),
            attn_mask=final_mask,  
            dropout_p=self.attention_dropout if self.training else 0.0,
            scale=self.head_dim**-0.5,
        )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(bsz, q_len, self.hidden_size)
        attn_output = self.o_proj(attn_output)
        return attn_output


class SqrtBoundDerivative(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x)
        return torch.sqrt(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        (x,) = ctx.saved_tensors
        clipped_x_times_4 = torch.clip(4.0 * x, min=1 / (_MAX_SQRT_GRADIENT**2))
        return grad_output / torch.sqrt(clipped_x_times_4)


class RecurrentGemmaRglru(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_attention_heads = config.num_attention_heads
        self.block_width = config.lru_width // self.num_attention_heads

        self.recurrent_param = nn.Parameter(torch.empty([config.lru_width]))
        # 初始化参数避免前向传播报错
        nn.init.uniform_(self.recurrent_param, 0.9**2 + 1e-8, 0.999**2 + 1e-8)
        # self.recurrent_param.data = torch.log(-0.5 * torch.log(self.recurrent_param.data)).expm1().log()
        self.recurrent_param.data = torch.log(torch.expm1(-0.5 * torch.log(self.recurrent_param.data)))

        self.input_gate_weight = nn.Parameter(torch.randn([self.num_attention_heads, self.block_width, self.block_width]) * 0.02)
        self.input_gate_bias = nn.Parameter(torch.zeros([self.num_attention_heads, self.block_width]))

        self.recurrent_gate_weight = nn.Parameter(torch.randn([self.num_attention_heads, self.block_width, self.block_width]) * 0.02)
        self.recurrent_gate_bias = nn.Parameter(torch.zeros([self.num_attention_heads, self.block_width]))
        self.recurrent_states = None

    def forward(
        self,
        activations: torch.Tensor,
        position_ids: torch.Tensor,
        padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        batch_size, seq_len, lru_width = activations.shape
        reset = position_ids[:, :, None] == 0

        if padding_mask is None:
            padding_mask = torch.ones(
                batch_size, seq_len,
                dtype=torch.bool,
                device=activations.device
            )
        else:
            padding_mask = padding_mask.bool()

        reshape_act = activations.reshape(batch_size * seq_len, self.num_attention_heads, self.block_width)
        reshape_act = reshape_act.permute(1, 0, 2)

        res = torch.baddbmm(self.input_gate_bias[:, None, :], reshape_act, self.input_gate_weight)
        input_gate = torch.sigmoid(res.transpose(0, 1).reshape(batch_size, seq_len, lru_width))

        res = torch.baddbmm(self.recurrent_gate_bias[:, None, :], reshape_act, self.recurrent_gate_weight)
        recurrent_gate = torch.sigmoid(res.transpose(0, 1).reshape(batch_size, seq_len, lru_width))

        log_recurrent_gate = -8.0 * recurrent_gate * nn.functional.softplus(self.recurrent_param)
        recurrent_gate = torch.exp(log_recurrent_gate)
        a_square = torch.exp(2 * log_recurrent_gate)

        gated_inputs = activations * input_gate

        # 关键：PAD 位不参与输入注入
        gated_inputs = gated_inputs * padding_mask.unsqueeze(-1).to(gated_inputs.dtype)

        multiplier = SqrtBoundDerivative.apply(1 - a_square)
        multiplier = reset + ~reset * multiplier
        normalized_x = gated_inputs * multiplier.type(activations.dtype)

        hidden_states, recurrent_states = self._rnn_scan(
            hidden_states=normalized_x,
            recurrent_gate=recurrent_gate,
            reset=reset,
            recurrent_states=None,  # 确保每个Batch从零初始化
            padding_mask=padding_mask,
        )

        return hidden_states

    def _rnn_scan(
        self,
        hidden_states,
        recurrent_gate,
        reset,
        recurrent_states,
        padding_mask,
        acc_dtype=torch.float32
    ):
        recurrent_gate = recurrent_gate * ~reset

        if recurrent_states is None:
            recurrent_states = torch.zeros(
                hidden_states[:, 0].shape,
                dtype=acc_dtype,
                device=hidden_states.device
            )

        contextualized_states = torch.zeros_like(hidden_states)

        for t in range(hidden_states.shape[1]):
            valid_t = padding_mask[:, t].unsqueeze(-1)  # [bs, 1]

            next_state = recurrent_gate[:, t].type(acc_dtype) * recurrent_states.to(recurrent_gate.device)
            next_state = next_state + hidden_states[:, t].type(acc_dtype)

            # 关键：PAD 位不更新状态
            recurrent_states = torch.where(valid_t, next_state, recurrent_states)

            # 关键：PAD 位输出清零，不把无效信息写回
            contextualized_states[:, t] = torch.where(
                valid_t,
                recurrent_states.type(hidden_states.dtype),
                torch.zeros_like(contextualized_states[:, t])
            )

        return contextualized_states, recurrent_states


class BiRecurrentGemmaRglru(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.fwd_lru = RecurrentGemmaRglru(config)
        self.bwd_lru = RecurrentGemmaRglru(config)

    @staticmethod
    def _reverse_valid_tokens(x: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        """
        只翻转有效 token 区间，右侧 PAD 保持在右侧不动。
        假设当前 batch 采用右侧 padding。
        """
        out = x.clone()
        lengths = padding_mask.long().sum(dim=1)

        for b in range(x.size(0)):
            valid_len = int(lengths[b].item())
            if valid_len > 0:
                out[b, :valid_len] = torch.flip(x[b, :valid_len], dims=[0])

        return out

    def forward(
        self,
        activations: torch.Tensor,
        position_ids: torch.Tensor,
        padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        if padding_mask is None:
            padding_mask = torch.ones(
                activations.size(0),
                activations.size(1),
                dtype=torch.bool,
                device=activations.device
            )
        else:
            padding_mask = padding_mask.bool()

        # forward 分支保持原逻辑
        fwd_hidden = self.fwd_lru(activations, position_ids, padding_mask)

        # backward 分支：只翻有效 token，不翻整个 padded sequence
        rev_activations = self._reverse_valid_tokens(activations, padding_mask)

        # 这里不要再 flip position_ids
        # 仍然使用原来的顺序 position_ids，让 reversed 后的第一个有效 token 对应 reset 起点
        bwd_hidden = self.bwd_lru(rev_activations, position_ids, padding_mask)

        # 再翻转回来对齐原序列
        bwd_hidden = self._reverse_valid_tokens(bwd_hidden, padding_mask)

        combined_hidden = torch.cat([fwd_hidden, bwd_hidden], dim=-1)
        return combined_hidden
