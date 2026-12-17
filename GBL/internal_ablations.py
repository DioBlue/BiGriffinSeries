"""Mechanism ablations of the original BiGriffin block inside GBL.

All variants inherit GBL's forward path, including BERT embedding reuse,
CDM/CDW, fusion and classification. Only the local encoder is replaced.
The retained blocks use the same RGLRU, RoPE attention and pre-norm residual
structure as BiGriffin; this is distinct from the generic encoder replacements.
"""

from torch import nn

from .griffin_encoder import (
    BiRecurrentGemmaRglru,
    BiRecurrentGemmaSdpaAttention,
    RecurrentGemmaRglru,
)
from .model import GriffinConfgiAdapterLCF, Griffin_LCF_BERT


class GriffinInternalAblationEncoder(nn.Module):
    """Retain selected recurrent/attention stages, without inactive parameters.

    ``lru_width`` is the width PER recurrent direction, as in the full model.
    A unidirectional encoder projects d_r -> d; a bidirectional one projects
    2*d_r -> d. These are structural ablations, not parameter-matched models.
    Padding behavior is inherited from the original blocks and residual path.
    """

    def __init__(self, config, recurrence, attention):
        super().__init__()
        if recurrence not in {'none', 'unidirectional', 'bidirectional'}:
            raise ValueError(f'Unknown recurrence mode: {recurrence}')
        if attention not in {'none', 'causal', 'bidirectional'}:
            raise ValueError(f'Unknown attention mode: {attention}')
        if recurrence == 'none' and attention == 'none':
            raise ValueError('Use the existing no_griffin model to remove both stages.')

        self.hidden_size = config.hidden_size
        self.lru_width = config.lru_width
        self.recurrence = recurrence
        self.attention = attention

        if recurrence != 'none':
            self.proj_in = nn.Linear(self.hidden_size, self.lru_width)
            if recurrence == 'bidirectional':
                self.temporal_block = BiRecurrentGemmaRglru(config)
                recurrent_output_width = 2 * self.lru_width
            else:
                self.temporal_block = RecurrentGemmaRglru(config)
                recurrent_output_width = self.lru_width
            self.norm1 = nn.RMSNorm(self.hidden_size)
            self.proj_out = nn.Linear(recurrent_output_width, self.hidden_size)

        if attention != 'none':
            self.attention_block = BiRecurrentGemmaSdpaAttention(
                config, causal=attention == 'causal',
            )
            self.norm2 = nn.RMSNorm(self.hidden_size)

    def forward(self, hidden_states, position_ids, padding_mask):
        if self.recurrence != 'none':
            residual = hidden_states
            x = self.proj_in(self.norm1(hidden_states))
            x = self.temporal_block(x, position_ids, padding_mask)
            hidden_states = residual + self.proj_out(x)

        if self.attention != 'none':
            residual = hidden_states
            x = self.attention_block(self.norm2(hidden_states), position_ids, padding_mask)
            hidden_states = residual + x

        return hidden_states


class Griffin_LCF_BERT_InternalAblation(Griffin_LCF_BERT):
    recurrence = None
    attention = None

    def __init__(self, bert, opt):
        super().__init__(bert, opt)
        config = GriffinConfgiAdapterLCF(opt)
        # Replacing the registered module removes the original encoder's
        # parameters from state_dict() and the optimizer's parameter traversal.
        self.griffin_local = GriffinInternalAblationEncoder(
            config, recurrence=self.recurrence, attention=self.attention,
        )


class Griffin_LCF_BERT_UniRGLRUOnly(Griffin_LCF_BERT_InternalAblation):
    """Left-to-right RGLRU with its projection/residual, without attention."""

    recurrence = 'unidirectional'
    attention = 'none'


class Griffin_LCF_BERT_BiRGLRUOnly(Griffin_LCF_BERT_InternalAblation):
    """Original bidirectional RGLRU stage, without local attention."""

    recurrence = 'bidirectional'
    attention = 'none'


class Griffin_LCF_BERT_LocalAttentionOnly(Griffin_LCF_BERT_InternalAblation):
    """Original non-causal RoPE local attention stage, without recurrence."""

    recurrence = 'none'
    attention = 'bidirectional'


class Griffin_LCF_BERT_Unidirectional(Griffin_LCF_BERT_InternalAblation):
    """Left-to-right RGLRU plus causal local attention (0 <= i-j <= w).

    Only the local encoder is causal. GBL's global BERT and fusion stay
    bidirectional; this is not a reproduction of the full Griffin language model.
    """

    recurrence = 'unidirectional'
    attention = 'causal'


class Griffin_LCF_BERT_UniRGLRUBiAttention(Griffin_LCF_BERT_InternalAblation):
    """Left-to-right RGLRU plus original non-causal local attention."""

    recurrence = 'unidirectional'
    attention = 'bidirectional'


class Griffin_LCF_BERT_BiRGLRUCausalAttention(Griffin_LCF_BERT_InternalAblation):
    """Bidirectional RGLRU plus causal local attention (0 <= i-j <= w).

    The backward recurrence still supplies right-context information, so only
    the attention mask is causal; the local encoder as a whole is non-causal.
    Together with the full model, this isolates the attention direction while
    keeping bidirectional recurrence and parameter shapes unchanged.
    """

    recurrence = 'bidirectional'
    attention = 'causal'


INTERNAL_ABLATION_MODELS = {
    'griffin_lcf_bert_uni_rglru_only': Griffin_LCF_BERT_UniRGLRUOnly,
    'griffin_lcf_bert_bi_rglru_only': Griffin_LCF_BERT_BiRGLRUOnly,
    'griffin_lcf_bert_local_attention_only': Griffin_LCF_BERT_LocalAttentionOnly,
    'griffin_lcf_bert_unidirectional': Griffin_LCF_BERT_Unidirectional,
    'griffin_lcf_bert_uni_rglru_bi_attention': Griffin_LCF_BERT_UniRGLRUBiAttention,
    'griffin_lcf_bert_bi_rglru_causal_attention': Griffin_LCF_BERT_BiRGLRUCausalAttention,
}
