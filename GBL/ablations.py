# -*- coding: utf-8 -*-
"""GBL ablation models.

Keep the original full model file untouched.
Only add three new classes for ablations:
- Griffin_LCF_BERT_NoGriffin
- Griffin_LCF_BERT_NoBERT
- Griffin_LCF_BERT_NoLCF
- Griffin_LCF_BERT_NoLocalBERTBase
"""

import torch
import torch.nn as nn

from .model import Griffin_LCF_BERT


class Griffin_LCF_BERT_NoGriffin(Griffin_LCF_BERT):
    """w/o Griffin: local branch does not pass through Griffin encoder.

    Important:
    - keep the original constructor untouched via inheritance;
    - keep all original modules registered, including linear_single,
      so that the full model remains a separate untouched class and
      this ablation only changes forward behavior.
    """

    def __init__(self, bert, opt):
        super().__init__(bert, opt)

    def forward(self, inputs):
        text_bert_indices = inputs[0]
        bert_segments_ids = inputs[1]
        text_local_indices = inputs[2]
        aspect_indices = inputs[3]

        # global branch: identical to the original model
        bert_outputs = self.bert(text_bert_indices, token_type_ids=bert_segments_ids)
        bert_spc_out = getattr(bert_outputs, 'last_hidden_state', bert_outputs[0])
        bert_spc_out = self.dropout(bert_spc_out)

        # local branch: directly use local BERT embeddings, bypass Griffin
        local_out = self.bert.embeddings(text_local_indices)
        local_out = self.dropout(local_out)

        # keep LCF in this ablation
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


class Griffin_LCF_BERT_NoLCF(Griffin_LCF_BERT):
    """w/o LCF: keep BERT and Griffin, remove LCF masking/weighting."""

    def __init__(self, bert, opt):
        super().__init__(bert, opt)

    def forward(self, inputs):
        text_bert_indices = inputs[0]
        bert_segments_ids = inputs[1]
        text_local_indices = inputs[2]
        aspect_indices = inputs[3]  # kept for interface compatibility

        bert_outputs = self.bert(text_bert_indices, token_type_ids=bert_segments_ids)
        bert_spc_out = getattr(bert_outputs, 'last_hidden_state', bert_outputs[0])
        bert_spc_out = self.dropout(bert_spc_out)

        local_emb = self.bert.embeddings(text_local_indices)
        local_emb = self.dropout(local_emb)

        seq_length = text_local_indices.size(1)
        position_ids = torch.arange(seq_length, dtype=torch.long, device=text_local_indices.device)
        position_ids = position_ids.unsqueeze(0).expand(text_local_indices.size(0), -1)
        padding_mask = (text_local_indices != 0)

        griffin_local_out = self.griffin_local(local_emb, position_ids, padding_mask)

        # remove LCF here
        out_cat = torch.cat((griffin_local_out, bert_spc_out), dim=-1)
        mean_pool = self.linear_double(out_cat)
        mean_pool = self.fusion_norm(mean_pool)
        self_attention_out = self.bert_SA(mean_pool)
        pooled_out = self.bert_pooler(self_attention_out)
        dense_out = self.dense(pooled_out)
        return dense_out


class Griffin_LCF_BERT_NoBERT(Griffin_LCF_BERT):
    """w/o BERT: do not use pretrained BERT representations in forward.

    Design choice:
    - keep the BertModel object only to remain compatible with the existing
      train.py constructor/optimizer path for BERT-tokenized datasets;
    - freeze all BertModel parameters and never use them in forward;
    - replace both global and local BERT representations with a trainable
      random embedding table indexed by BERT tokenizer ids.
    """

    def __init__(self, bert, opt):
        super().__init__(bert, opt)

        # Freeze pretrained BERT completely; it stays only for compatibility.
        for p in self.bert.parameters():
            p.requires_grad = False

        # Random token embedding over the same BERT vocab.
        self.random_embeddings = nn.Embedding(
            num_embeddings=bert.config.vocab_size,
            embedding_dim=opt.bert_dim,
            padding_idx=0,
        )

    def forward(self, inputs):
        text_bert_indices = inputs[0]
        bert_segments_ids = inputs[1]  # kept for interface compatibility
        text_local_indices = inputs[2]
        aspect_indices = inputs[3]

        # global branch: random token embeddings instead of pretrained BERT
        global_out = self.random_embeddings(text_bert_indices)
        global_out = self.dropout(global_out)

        # local branch: random token embeddings + Griffin
        local_emb = self.random_embeddings(text_local_indices)
        local_emb = self.dropout(local_emb)

        seq_length = text_local_indices.size(1)
        position_ids = torch.arange(seq_length, dtype=torch.long, device=text_local_indices.device)
        position_ids = position_ids.unsqueeze(0).expand(text_local_indices.size(0), -1)
        padding_mask = (text_local_indices != 0)

        griffin_local_out = self.griffin_local(local_emb, position_ids, padding_mask)

        # keep LCF in this ablation
        if self.opt.local_context_focus == 'cdm':
            masked_local_text_vec = self.feature_dynamic_mask(text_local_indices, aspect_indices)
            griffin_local_out = torch.mul(griffin_local_out, masked_local_text_vec)
        elif self.opt.local_context_focus == 'cdw':
            weighted_text_local_features = self.feature_dynamic_weighted(text_local_indices, aspect_indices)
            griffin_local_out = torch.mul(griffin_local_out, weighted_text_local_features)

        out_cat = torch.cat((griffin_local_out, global_out), dim=-1)
        mean_pool = self.linear_double(out_cat)
        mean_pool = self.fusion_norm(mean_pool)
        self_attention_out = self.bert_SA(mean_pool)
        pooled_out = self.bert_pooler(self_attention_out)
        dense_out = self.dense(pooled_out)
        return dense_out


class Griffin_LCF_BERT_NoLocalBERTBase(Griffin_LCF_BERT):
    """Keep the global BERT branch unchanged, but replace local BERT embeddings.

    This isolates the contribution of BERT as the semantic initialization
    for the local Griffin+LCF branch.
    """

    def __init__(self, bert, opt):
        super().__init__(bert, opt)

        self.local_embedding = nn.Embedding(
            num_embeddings=bert.config.vocab_size,
            embedding_dim=opt.bert_dim,
            padding_idx=0,
        )
        nn.init.normal_(self.local_embedding.weight, mean=0.0, std=0.02)

    def forward(self, inputs):
        text_bert_indices = inputs[0]
        bert_segments_ids = inputs[1]
        text_local_indices = inputs[2]
        aspect_indices = inputs[3]

        # global branch: keep identical to the original model
        bert_outputs = self.bert(text_bert_indices, token_type_ids=bert_segments_ids)
        bert_spc_out = getattr(bert_outputs, 'last_hidden_state', bert_outputs[0])
        bert_spc_out = self.dropout(bert_spc_out)

        # local branch: replace only the local BERT semantic base
        local_emb = self.local_embedding(text_local_indices)
        local_emb = self.dropout(local_emb)

        seq_length = text_local_indices.size(1)
        position_ids = torch.arange(seq_length, dtype=torch.long, device=text_local_indices.device)
        position_ids = position_ids.unsqueeze(0).expand(text_local_indices.size(0), -1)
        padding_mask = (text_local_indices != 0)

        griffin_local_out = self.griffin_local(local_emb, position_ids, padding_mask)

        # keep LCF in this ablation
        if self.opt.local_context_focus == 'cdm':
            masked_local_text_vec = self.feature_dynamic_mask(text_local_indices, aspect_indices)
            griffin_local_out = torch.mul(griffin_local_out, masked_local_text_vec)
        elif self.opt.local_context_focus == 'cdw':
            weighted_text_local_features = self.feature_dynamic_weighted(text_local_indices, aspect_indices)
            griffin_local_out = torch.mul(griffin_local_out, weighted_text_local_features)

        out_cat = torch.cat((griffin_local_out, bert_spc_out), dim=-1)
        mean_pool = self.linear_double(out_cat)
        mean_pool = self.fusion_norm(mean_pool)
        self_attention_out = self.bert_SA(mean_pool)
        pooled_out = self.bert_pooler(self_attention_out)
        dense_out = self.dense(pooled_out)
        return dense_out
