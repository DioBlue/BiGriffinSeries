"""Internal ablations using the standalone BiGriffin's original stages."""

from torch import nn

from .griffin_encoder import (
    BiRecurrentGemmaRglru,
    BiRecurrentGemmaSdpaAttention,
    RecurrentGemmaRglru,
)


# The six rows correspond one-to-one to GBL's internal ablations.
INTERNAL_ABLATIONS = {
    "bigriffin_uni_rglru_only": ("unidirectional", "none"),
    "bigriffin_bi_rglru_only": ("bidirectional", "none"),
    "bigriffin_local_attention_only": ("none", "bidirectional"),
    "bigriffin_unidirectional": ("unidirectional", "causal"),
    "bigriffin_uni_rglru_bi_attention": ("unidirectional", "bidirectional"),
    "bigriffin_bi_rglru_causal_attention": ("bidirectional", "causal"),
}

INTERNAL_ABLATION_DISPLAY = {
    "bigriffin_uni_rglru_only": "Uni-RGLRU only",
    "bigriffin_bi_rglru_only": "Bi-RGLRU only",
    "bigriffin_local_attention_only": "BiGriffin local attention only",
    "bigriffin_unidirectional": "Uni-RGLRU + causal attention",
    "bigriffin_uni_rglru_bi_attention": "Uni-RGLRU + bidirectional attention",
    "bigriffin_bi_rglru_causal_attention": "Bi-RGLRU + causal attention",
}


class GriffinInternalAblationEncoder(nn.Module):
    """Remove stages or change direction, retaining native initialization.

    Width is per recurrent direction; these are structural, not parameter-
    matched ablations. Removed stages register no parameters. Keeping both
    bidirectional stages gives the same state keys and forward as BiGriffin.
    """

    def __init__(self, config, recurrence, attention):
        super().__init__()
        if recurrence not in {"none", "unidirectional", "bidirectional"}:
            raise ValueError(f"Unknown recurrence mode: {recurrence}")
        if attention not in {"none", "causal", "bidirectional"}:
            raise ValueError(f"Unknown attention mode: {attention}")
        if recurrence == attention == "none":
            raise ValueError("Use mlp_only to remove the entire encoder.")
        self.hidden_size = config.hidden_size
        self.lru_width = config.lru_width
        self.recurrence = recurrence
        self.attention = attention

        # Match the full encoder's creation order when both stages are kept.
        if recurrence != "none":
            self.proj_in = nn.Linear(self.hidden_size, self.lru_width)
            if recurrence == "bidirectional":
                self.temporal_block = BiRecurrentGemmaRglru(config)
                recurrent_width = 2 * self.lru_width
            else:
                self.temporal_block = RecurrentGemmaRglru(config)
                recurrent_width = self.lru_width
        if attention != "none":
            self.attention_block = BiRecurrentGemmaSdpaAttention(
                config, causal=attention == "causal",
            )
        if recurrence != "none":
            self.norm1 = nn.RMSNorm(self.hidden_size)
        if attention != "none":
            self.norm2 = nn.RMSNorm(self.hidden_size)
        if recurrence != "none":
            self.proj_out = nn.Linear(recurrent_width, self.hidden_size)

    def forward(self, hidden_states, position_ids, padding_mask):
        if self.recurrence != "none":
            residual = hidden_states
            x = self.proj_in(self.norm1(hidden_states))
            x = self.temporal_block(x, position_ids, padding_mask)
            hidden_states = residual + self.proj_out(x)
        if self.attention != "none":
            residual = hidden_states
            x = self.attention_block(self.norm2(hidden_states), position_ids, padding_mask)
            hidden_states = residual + x
        return hidden_states
